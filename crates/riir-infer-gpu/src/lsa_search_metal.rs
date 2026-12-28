//! Plan 627 / Issue 1387 — the LSA flat threshold top-k search on Metal,
//! batched over queries.
//!
//! The GPU arm of riir-infer-core `lsa_bucket::search_pooled_into`: it
//! reads the same [`BucketCache`] and pooled-key matrix and returns, per
//! query, the same ids in the same order and the same fallback flag. The
//! dot products fold sequentially with contraction off, so the selection is
//! bit-identical to the CPU oracle.
//!
//! The index is uploaded once ([`MetalLsaIndex`]); each call records two
//! passes (centroid scores, select) into one compute encoder.

#![cfg(all(feature = "lsa_metal_search", target_os = "macos"))]

use metal::foreign_types::ForeignTypeRef;
use metal::{
    Buffer, BufferRef, CommandQueue, CompileOptions, ComputeCommandEncoderRef,
    ComputePipelineState, Device, DeviceRef, MTLResourceOptions, MTLSize,
};
use riir_infer_core::lsa_bucket::{BucketCache, LsaBucketConfig};

const MSL_SOURCE: &str = include_str!("lsa_search_metal.metal");
const SCORE_KERNEL: &str = "lsa_centroid_scores";
const SELECT_KERNEL: &str = "lsa_select";
const SCORE_THREADS: usize = 256;
const QUERY_BLOCK: usize = 8;
const SELECT_THREADS: usize = 1024;

/// Largest index dimension (the query is staged in threadgroup memory).
pub const LSA_SEARCH_MAX_DIM: usize = 256;
/// Largest `top_k` (the selection is sorted in threadgroup memory).
pub const LSA_SEARCH_MAX_TOP_K: usize = 2048;

/// Mirrors `LsaParams` in the MSL source.
#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    dim: u32,
    n_buckets: u32,
    n_pooled: u32,
    n_queries: u32,
    top_k: u32,
    candidate_stride: u32,
    floor: f32,
    pad: u32,
}

/// Per-query verdict, mirroring `LsaMeta` in the MSL source and the CPU
/// oracle's `SearchResult`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LsaSearchMeta {
    pub n_selected: u32,
    /// 1 when the shortlist under-filled `top_k` and every bucket was scanned.
    pub fallback: u32,
}

/// The bucket index and pooled keys resident on the device.
pub struct MetalLsaIndex {
    dim: usize,
    n_buckets: usize,
    n_pooled: usize,
    centroids: Buffer,
    offsets: Buffer,
    members: Buffer,
    pooled: Buffer,
}

impl MetalLsaIndex {
    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn n_buckets(&self) -> usize {
        self.n_buckets
    }

    pub fn n_pooled(&self) -> usize {
        self.n_pooled
    }
}

impl std::fmt::Debug for MetalLsaIndex {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("MetalLsaIndex")
            .field("dim", &self.dim)
            .field("n_buckets", &self.n_buckets)
            .field("n_pooled", &self.n_pooled)
            .finish_non_exhaustive()
    }
}

/// Per-call device buffers for [`MetalLsaSearch::encode`].
pub struct LsaSearchBuffers<'a> {
    /// `[n_queries][dim]` f32 queries.
    pub queries: &'a BufferRef,
    /// `[n_queries][n_buckets]` f32 centroid-score scratch.
    pub scores: &'a BufferRef,
    /// `[n_queries][n_pooled]` u64 candidate scratch.
    pub candidates: &'a BufferRef,
    /// `[n_queries][top_k]` u32 selected ids, best-first; entries past a
    /// query's `n_selected` are left untouched.
    pub out_ids: &'a BufferRef,
    /// `[n_queries]` [`LsaSearchMeta`].
    pub meta: &'a BufferRef,
}

/// The host-side result of [`MetalLsaSearch::search`].
#[derive(Debug, Clone, PartialEq)]
pub struct LsaBatchResult {
    pub top_k: usize,
    /// `[n_queries][top_k]`; a query's ids past its `n_selected` are 0.
    pub ids: Vec<u32>,
    pub meta: Vec<LsaSearchMeta>,
}

impl LsaBatchResult {
    /// Query `index`'s selected ids, best-first.
    pub fn ids_of(&self, index: usize) -> &[u32] {
        let start = index * self.top_k;
        &self.ids[start..start + self.meta[index].n_selected as usize]
    }
}

pub struct MetalLsaSearch {
    device: Device,
    queue: CommandQueue,
    score: ComputePipelineState,
    select: ComputePipelineState,
}

// SAFETY: Metal device, queue and pipeline-state objects are thread-safe;
// this type holds no interior mutability of its own.
unsafe impl Send for MetalLsaSearch {}
unsafe impl Sync for MetalLsaSearch {}

impl MetalLsaSearch {
    /// Compile on the system default Metal device.
    pub fn new() -> Result<Self, String> {
        let device = Device::system_default().ok_or("no Metal device")?;
        Self::with_device(device)
    }

    /// Compile on an explicit raw Metal device (a lane sharing its device).
    pub fn new_with_device(device_ptr: usize) -> Result<Self, String> {
        if device_ptr == 0 {
            return Err("null Metal device pointer".into());
        }
        let device_ref: &DeviceRef =
            unsafe { DeviceRef::from_ptr(device_ptr as *mut metal::MTLDevice) };
        Self::with_device(device_ref.to_owned())
    }

    fn with_device(device: Device) -> Result<Self, String> {
        let options = CompileOptions::new();
        // The selection compares exact scores against the CPU oracle.
        options.set_fast_math_enabled(false);
        let library = device
            .new_library_with_source(MSL_SOURCE, &options)
            .map_err(|error| format!("LSA search MSL compilation failed: {error}"))?;
        let pipeline = |name: &str, threads: usize| -> Result<ComputePipelineState, String> {
            let function = library
                .get_function(name, None)
                .map_err(|error| format!("function '{name}' not found: {error}"))?;
            let pipeline = device
                .new_compute_pipeline_state_with_function(&function)
                .map_err(|error| format!("{name} pipeline creation failed: {error}"))?;
            if pipeline.max_total_threads_per_threadgroup() < threads as u64 {
                return Err(format!(
                    "{name} admits {} threads/threadgroup, kernel needs {threads}",
                    pipeline.max_total_threads_per_threadgroup()
                ));
            }
            Ok(pipeline)
        };
        let score = pipeline(SCORE_KERNEL, SCORE_THREADS)?;
        let select = pipeline(SELECT_KERNEL, SELECT_THREADS)?;
        let queue = device.new_command_queue();
        Ok(Self {
            device,
            queue,
            score,
            select,
        })
    }

    /// Validate and upload a bucket index and its pooled keys
    /// (`[n_pooled][dim]`, the rows the cache was built from). The CSR is
    /// checked in full, since the select kernel indexes by it.
    pub fn upload_index(&self, cache: &BucketCache, pooled: &[f32]) -> Result<MetalLsaIndex, String> {
        let BucketCache {
            dim,
            n_buckets,
            n_pooled,
            ..
        } = *cache;
        if dim == 0 || n_buckets == 0 || n_pooled == 0 {
            return Err(format!("degenerate index dim {dim} buckets {n_buckets} pooled {n_pooled}"));
        }
        if dim > LSA_SEARCH_MAX_DIM {
            return Err(format!("dim {dim} exceeds {LSA_SEARCH_MAX_DIM}"));
        }
        let fits = n_pooled
            .checked_mul(dim)
            .is_some_and(|elements| u32::try_from(elements).is_ok())
            && n_buckets
                .checked_mul(dim)
                .is_some_and(|elements| u32::try_from(elements).is_ok());
        if !fits {
            return Err(format!("index of {n_pooled} pooled × {dim} overflows u32 offsets"));
        }
        for (name, actual, expected) in [
            ("centroids", cache.centroids.len(), n_buckets * dim),
            ("offsets", cache.offsets.len(), n_buckets + 1),
            ("members", cache.members.len(), n_pooled),
            ("pooled", pooled.len(), n_pooled * dim),
        ] {
            if actual != expected {
                return Err(format!("{name} has {actual} elements, the index needs {expected}"));
            }
        }
        let csr_ok = cache.offsets.first() == Some(&0)
            && cache.offsets.last().is_some_and(|&last| last as usize == n_pooled)
            && cache.offsets.windows(2).all(|pair| pair[0] <= pair[1]);
        if !csr_ok {
            return Err("bucket offsets are not a monotone CSR over the pooled keys".into());
        }
        let mut seen = vec![false; n_pooled];
        for &member in &cache.members {
            match seen.get_mut(member as usize) {
                Some(slot) if !*slot => *slot = true,
                _ => return Err(format!("member {member} is out of range or repeated")),
            }
        }
        Ok(MetalLsaIndex {
            dim,
            n_buckets,
            n_pooled,
            centroids: self.upload(&cache.centroids),
            offsets: self.upload(&cache.offsets),
            members: self.upload(&cache.members),
            pooled: self.upload(pooled),
        })
    }

    /// Bytes of each per-call buffer for `n_queries` queries:
    /// (queries, scores, candidates, out_ids, meta).
    pub fn buffer_bytes(
        index: &MetalLsaIndex,
        n_queries: usize,
        top_k: usize,
    ) -> [usize; 5] {
        [
            n_queries * index.dim * std::mem::size_of::<f32>(),
            n_queries * index.n_buckets * std::mem::size_of::<f32>(),
            n_queries * index.n_pooled * std::mem::size_of::<u64>(),
            n_queries * top_k * std::mem::size_of::<u32>(),
            n_queries * std::mem::size_of::<LsaSearchMeta>(),
        ]
    }

    /// Record the two passes for `n_queries` queries into `encoder` (the
    /// default serial dispatch type orders them).
    pub fn encode(
        &self,
        encoder: &ComputeCommandEncoderRef,
        index: &MetalLsaIndex,
        buffers: &LsaSearchBuffers<'_>,
        n_queries: usize,
        theta: f32,
        config: &LsaBucketConfig,
    ) -> Result<(), String> {
        let top_k = config.top_k;
        if top_k == 0 || top_k > LSA_SEARCH_MAX_TOP_K {
            return Err(format!("top_k {top_k} outside 1..={LSA_SEARCH_MAX_TOP_K}"));
        }
        let floor = theta - config.theta_delta;
        if !floor.is_finite() {
            return Err(format!("non-finite threshold θ {theta} − δ {}", config.theta_delta));
        }
        let fits = n_queries
            .checked_mul(index.n_pooled.max(index.n_buckets).max(top_k))
            .is_some_and(|elements| u32::try_from(elements).is_ok());
        if n_queries == 0 || !fits {
            return Err(format!("n_queries {n_queries} is zero or overflows u32 offsets"));
        }
        let names = ["queries", "scores", "candidates", "out_ids", "meta"];
        let actual = [
            buffers.queries,
            buffers.scores,
            buffers.candidates,
            buffers.out_ids,
            buffers.meta,
        ];
        for ((name, buffer), bytes) in names
            .iter()
            .zip(actual)
            .zip(Self::buffer_bytes(index, n_queries, top_k))
        {
            if buffer.length() < bytes as u64 {
                return Err(format!(
                    "{name} buffer holds {} bytes, {n_queries} queries need {bytes}",
                    buffer.length()
                ));
            }
        }
        // `upload_index` and the checks above bound every value below u32.
        let params = Params {
            dim: index.dim as u32,
            n_buckets: index.n_buckets as u32,
            n_pooled: index.n_pooled as u32,
            n_queries: n_queries as u32,
            top_k: top_k as u32,
            candidate_stride: index.n_pooled as u32,
            floor,
            pad: 0,
        };
        // Indices: queries 0, centroids 1, offsets 2, members 3, pooled 4,
        // scores 5, candidates 6, out_ids 7, params 8, meta 9.
        for (slot, buffer) in [
            (0u64, buffers.queries),
            (1, &index.centroids),
            (2, &index.offsets),
            (3, &index.members),
            (4, &index.pooled),
            (5, buffers.scores),
            (6, buffers.candidates),
            (7, buffers.out_ids),
            (9, buffers.meta),
        ] {
            encoder.set_buffer(slot, Some(buffer), 0);
        }
        encoder.set_bytes(
            8,
            std::mem::size_of::<Params>() as u64,
            &params as *const Params as *const _,
        );
        encoder.set_compute_pipeline_state(&self.score);
        encoder.dispatch_thread_groups(
            size(index.n_buckets.div_ceil(SCORE_THREADS), n_queries.div_ceil(QUERY_BLOCK)),
            size(SCORE_THREADS, 1),
        );
        encoder.set_compute_pipeline_state(&self.select);
        encoder.dispatch_thread_groups(size(n_queries, 1), size(SELECT_THREADS, 1));
        Ok(())
    }

    /// Allocate, search `queries` (`[n_queries][dim]`), wait, and return the
    /// per-query ids and verdicts.
    pub fn search(
        &self,
        index: &MetalLsaIndex,
        queries: &[f32],
        theta: f32,
        config: &LsaBucketConfig,
    ) -> Result<LsaBatchResult, String> {
        if queries.is_empty() || !queries.len().is_multiple_of(index.dim) {
            return Err(format!(
                "queries hold {} elements, not a positive multiple of dim {}",
                queries.len(),
                index.dim
            ));
        }
        if queries.iter().any(|value| !value.is_finite()) {
            return Err("non-finite query value".into());
        }
        let n_queries = queries.len() / index.dim;
        let top_k = config.top_k;
        let [_, scores_bytes, candidate_bytes, ids_bytes, meta_bytes] =
            Self::buffer_bytes(index, n_queries, top_k);
        let query_buffer = self.upload(queries);
        let scores = self.scratch(scores_bytes);
        let candidates = self.scratch(candidate_bytes);
        let out_ids = self.scratch(ids_bytes);
        let meta = self.scratch(meta_bytes);
        let buffers = LsaSearchBuffers {
            queries: &query_buffer,
            scores: &scores,
            candidates: &candidates,
            out_ids: &out_ids,
            meta: &meta,
        };
        let command_buffer = self.queue.new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();
        let encoded = self.encode(encoder, index, &buffers, n_queries, theta, config);
        encoder.end_encoding();
        encoded?;
        command_buffer.commit();
        command_buffer.wait_until_completed();
        match command_buffer.status() {
            metal::MTLCommandBufferStatus::Completed => {}
            status => return Err(format!("LSA search command buffer ended {status:?}")),
        }
        // SAFETY: shared-storage buffers sized above; the command buffer
        // that wrote them has completed.
        let device_ids = unsafe {
            std::slice::from_raw_parts(out_ids.contents() as *const u32, n_queries * top_k)
        };
        let meta = unsafe {
            std::slice::from_raw_parts(meta.contents() as *const LsaSearchMeta, n_queries)
        }
        .to_vec();
        // The kernel leaves ids past n_selected unwritten; report them as 0.
        let mut ids = vec![0u32; n_queries * top_k];
        for (query, verdict) in meta.iter().enumerate() {
            let start = query * top_k;
            let filled = (verdict.n_selected as usize).min(top_k);
            ids[start..start + filled].copy_from_slice(&device_ids[start..start + filled]);
        }
        Ok(LsaBatchResult { top_k, ids, meta })
    }

    fn upload<T: Copy>(&self, data: &[T]) -> Buffer {
        self.device.new_buffer_with_data(
            data.as_ptr() as *const _,
            std::mem::size_of_val(data).max(4) as u64,
            MTLResourceOptions::StorageModeShared,
        )
    }

    fn scratch(&self, bytes: usize) -> Buffer {
        self.device
            .new_buffer(bytes.max(4) as u64, MTLResourceOptions::StorageModeShared)
    }
}

fn size(width: usize, height: usize) -> MTLSize {
    MTLSize {
        width: width as u64,
        height: height as u64,
        depth: 1,
    }
}
