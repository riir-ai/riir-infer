//! LSA bucket indexer substrate (Plan 627 Phase 4; riir-infer Research 020 distill).
//!
//! The CPU transcription of the flat LSA index: a RoPE-free index space (unit
//! rows), 4:1 key pooling, Ward-agglomerative content buckets from the Gram
//! identity, a unit-norm centroid cache in a CSR/mmap-friendly layout, and the
//! App. F flat search — sample-calibrated threshold, scan-and-compact, fp32
//! rescore, packed `score‖inverted-id` total-order top-k.
//!
//! Attribution: Prefrontal-AI/latent-sparse-attention @
//! `906be195c1052aaa74f95852ad1917ce1926ba64` (Apache-2.0). `pool_keys`,
//! `ward_rounds`/`ward_merge` and the unit-row normalization are transcribed
//! from `src/lsa/core/ward.py` + `src/lsa/core/index_space.py` at that pin —
//! their own code names ward.py "the design's algorithm and the kernels'
//! oracle", so a CPU oracle is the design-faithful arm; the vendor's CuTeDSL
//! kernels are the scale arm for a future GPU lane and are NOT transcribed.
//! Divergences, all disclosed in-line: (a) ties resolve to the lower index by
//! a stable (cost, index) order where the vendor's torch `argsort` leaves tie
//! order unspecified (the Issue-940 law pins ours); (b) the flat top-k selects
//! via a total-order sort of unique u64 packed keys where the vendor's kernel
//! runs an LSD radix — the ORDER is identical (radix is the linear-time arm
//! of the same total order), the constant differs; (c) `calibrate_theta`
//! aggregates the sample's n-th-best scores by mean — the vendor's exact
//! threshold kernel aggregation is not in the pinned oracle files.
//!
//! Zero production call sites: the seat wiring is weights-gated (Plan 627
//! Phase 1 real captures). Feature `lsa_bucket`, opt-in, zero new deps.

/// Index dims the plan pins (the trained/PCA projection's output width).
pub const INDEX_DIM_DEFAULT: usize = 64;
/// Pool ratio the plan pins (GLM's own `index_kpool 4`).
pub const POOL_DEFAULT: usize = 4;
/// Norm floor: a zero row stays zero instead of producing NaN.
const NORM_EPS: f32 = 1e-12;
/// Merge rounds the vendor's oracle allows (ward.py default).
const MAX_ROUNDS: u32 = 256;

/// Bucket construction + search policy (the plan's n̄b ≈ 8 defaults).
#[derive(Clone, Debug)]
pub struct LsaBucketConfig {
    /// Average keys per bucket the agglomeration drives toward (n̄b ≈ 8).
    pub target_bucket_size: u32,
    /// Most KEYS a merged bucket may hold; the vendor's convergence law
    /// requires `cap >= 2 * total_keys / bucket_count` (ward.py docstring:
    /// "Ward never stops short at a cap of twice the bucket size").
    pub bucket_cap: u32,
    /// Most keys the flat search returns.
    pub top_k: usize,
    /// Calibration sample size for the threshold (queries seen at build time).
    pub calib_samples: usize,
    /// Which-best score per sample query sets θ (the paper's nθ).
    pub theta_ordinal: usize,
    /// Scan margin below θ (the paper's θ − δ).
    pub theta_delta: f32,
}

impl Default for LsaBucketConfig {
    fn default() -> Self {
        Self {
            target_bucket_size: 8,
            bucket_cap: 16,
            top_k: 512,
            calib_samples: 64,
            theta_ordinal: 8,
            theta_delta: 1e-3,
        }
    }
}

impl LsaBucketConfig {
    /// The load-bearing refusals, fail-loud before any build or search.
    pub fn validate(&self, total_keys: usize, bucket_count: usize) -> Result<(), LsaBucketError> {
        if self.target_bucket_size == 0 || self.bucket_cap == 0 {
            return Err(LsaBucketError::ZeroCap);
        }
        if self.top_k == 0 {
            return Err(LsaBucketError::ZeroTopK);
        }
        if self.theta_ordinal == 0 {
            return Err(LsaBucketError::ZeroThetaOrdinal);
        }
        if bucket_count == 0 {
            return Err(LsaBucketError::ZeroBuckets);
        }
        let avg = total_keys as f64 / bucket_count as f64;
        if (self.bucket_cap as f64) < 2.0 * avg {
            return Err(LsaBucketError::CapUnderTwiceAverage {
                cap: self.bucket_cap,
                min: (2.0 * avg).ceil() as u32,
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LsaBucketError {
    /// Empty key set, empty pool sizes, or a zero dim.
    EmptyInput,
    /// `sum(pool_sizes) != key_count` — the sizes must account for every key.
    PoolSizeSumMismatch {
        stated: usize,
        actual: usize,
    },
    /// Slice length disagrees with the declared rows × dim.
    ShapeMismatch {
        expected: usize,
        actual: usize,
    },
    /// `bucket_cap == 0`, `top_k == 0`, or a zero policy field.
    ZeroCap,
    ZeroTopK,
    ZeroThetaOrdinal,
    ZeroBuckets,
    /// The vendor's convergence law fired: the cap is under twice the average
    /// bucket size, so agglomeration can stall above `bucket_count`.
    CapUnderTwiceAverage {
        cap: u32,
        min: u32,
    },
    /// Agglomeration stopped short of `bucket_count` under the cap
    /// (ward_merge refuses instead of returning a short partition).
    StoppedShort {
        reached: usize,
        wanted: usize,
    },
    /// A pooled or query row was non-finite.
    NonFiniteInput,
}

impl core::fmt::Display for LsaBucketError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "empty lsa-bucket input"),
            Self::PoolSizeSumMismatch { stated, actual } => {
                write!(
                    f,
                    "pool sizes state {stated} keys but {actual} rows were given"
                )
            }
            Self::ShapeMismatch { expected, actual } => {
                write!(f, "slice holds {actual} floats, rows*dim needs {expected}")
            }
            Self::ZeroCap => write!(f, "bucket cap must be positive"),
            Self::ZeroTopK => write!(f, "top_k must be positive"),
            Self::ZeroThetaOrdinal => write!(f, "theta ordinal must be positive"),
            Self::ZeroBuckets => write!(f, "bucket count must be positive"),
            Self::CapUnderTwiceAverage { cap, min } => {
                write!(
                    f,
                    "bucket cap {cap} is under twice the average bucket size {min} - agglomeration would stall"
                )
            }
            Self::StoppedShort { reached, wanted } => {
                write!(
                    f,
                    "agglomeration stopped at {reached} buckets, wanted {wanted}"
                )
            }
            Self::NonFiniteInput => write!(f, "non-finite lsa-bucket input row"),
        }
    }
}

impl std::error::Error for LsaBucketError {}

/// Unit-normalize `dim`-wide rows in place; a zero row stays zero (the
/// index_space.py contract — the only sane reading of a key with no
/// direction is one that scores 0 against everything).
fn rownorm_into(rows: &mut [f32], dim: usize) -> Result<(), LsaBucketError> {
    for row in rows.chunks_exact_mut(dim) {
        let mut sq = 0.0f32;
        for v in row.iter_mut() {
            if !v.is_finite() {
                return Err(LsaBucketError::NonFiniteInput);
            }
            sq += *v * *v;
        }
        let norm = sq.max(0.0).sqrt();
        if norm > NORM_EPS {
            for v in row.iter_mut() {
                *v /= norm;
            }
        }
    }
    Ok(())
}

/// Sum each run of `pool_sizes[b]` consecutive index-key rows into one pooled
/// row (ward.py `pool_keys`; the sizes generalize its exact-multiple reshape
/// so a ragged context tail pools its remainder instead of refusing).
/// `out` receives `pool_sizes.len()` rows of `dim`. Key rows are consumed as
/// given (the caller normalizes first — the index-space contract owns the
/// unit-row law; see [`project_rows_into`]).
pub fn pool_keys_into(
    index_keys: &[f32],
    pool_sizes: &[u32],
    dim: usize,
    out: &mut [f32],
) -> Result<(), LsaBucketError> {
    check_pool_shape(index_keys, pool_sizes, dim, out)?;
    let mut cursor = 0usize;
    for (b, size) in pool_sizes.iter().enumerate() {
        let row = &mut out[b * dim..(b + 1) * dim];
        for v in row.iter_mut() {
            *v = 0.0;
        }
        for _ in 0..*size {
            let key = &index_keys[cursor * dim..(cursor + 1) * dim];
            for (o, k) in row.iter_mut().zip(key.iter()) {
                *o += *k;
            }
            cursor += 1;
        }
    }
    Ok(())
}

fn check_pool_shape(
    index_keys: &[f32],
    pool_sizes: &[u32],
    dim: usize,
    out: &[f32],
) -> Result<(), LsaBucketError> {
    if dim == 0 || pool_sizes.is_empty() || index_keys.is_empty() {
        return Err(LsaBucketError::EmptyInput);
    }
    let key_count = index_keys.len() / dim;
    if index_keys.len() != key_count * dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: key_count * dim,
            actual: index_keys.len(),
        });
    }
    if out.len() != pool_sizes.len() * dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: pool_sizes.len() * dim,
            actual: out.len(),
        });
    }
    let stated: usize = pool_sizes.iter().map(|s| *s as usize).sum();
    if stated != key_count {
        return Err(LsaBucketError::PoolSizeSumMismatch {
            stated,
            actual: key_count,
        });
    }
    Ok(())
}

#[cfg(all(test, feature = "lsa_query_pool"))]
mod probe;

/// The Ward partition: `labels[p]` names pool `p`'s bucket, numbered from 0
/// in the order of its first pool (the vendor's numbering law), plus the
/// bucket count actually reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WardPartition {
    pub labels: Vec<u32>,
    pub bucket_count: usize,
}

/// Agglomerate pools down to exactly `bucket_count` buckets or refuse — the
/// `ward_merge` form (the stopping form is the vendor's debug arm; our seat
/// contract is the strict one).
///
/// A bucket IS its key sum; merging costs `align_i + align_j − align_union`
/// (the alignment the union loses), evaluated from the Gram identity
/// `align = ‖sum‖` over f32 sequential folds (Issue 940). Each round every
/// alive bucket finds its cheapest allowed partner (ties → lower index), and
/// every pair that is each other's cheapest merges — the cheapest
/// `merges_left` pairs first in the round that reaches the count. No seed, no
/// assignment pass: the merges are the partition.
pub fn ward_labels(
    pooled: &[f32],
    pool_sizes: &[u32],
    dim: usize,
    bucket_count: usize,
    config: &LsaBucketConfig,
) -> Result<WardPartition, LsaBucketError> {
    if pooled.is_empty() || pool_sizes.is_empty() || dim == 0 {
        return Err(LsaBucketError::EmptyInput);
    }
    let pools = pool_sizes.len();
    if pooled.len() != pools * dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: pools * dim,
            actual: pooled.len(),
        });
    }
    // Fail-loud BEFORE the merge loop: a NaN row would poison its bucket's
    // costs and silently stall the round loop into the StoppedShort arm —
    // the loud input contract keeps that arm defensive-only (under a legal
    // cap the vendor's convergence law makes a stall unreachable).
    for v in pooled {
        if !v.is_finite() {
            return Err(LsaBucketError::NonFiniteInput);
        }
    }
    let total_keys: usize = pool_sizes.iter().map(|s| *s as usize).sum();
    config.validate(total_keys, bucket_count)?;
    if bucket_count >= pools {
        // Already at or under the count: every pool its own bucket.
        let labels = (0..pools as u32).collect();
        return Ok(WardPartition {
            labels,
            bucket_count: pools,
        });
    }

    // Bucket state: the sum row, the key count, liveness, and the merge tree.
    let mut sums = pooled.to_vec();
    let mut sizes: Vec<f32> = pool_sizes.iter().map(|s| *s as f32).collect();
    let mut alive = vec![true; pools];
    let mut parent: Vec<usize> = (0..pools).collect();

    let mut buf_a = vec![0.0f32; dim];
    let mut buf_b = vec![0.0f32; dim];
    // The round's accepted merges: (cost, keeper, absorbed) in stable order.
    let mut candidates: Vec<(f32, usize, usize)> = Vec::with_capacity(pools / 2 + 1);

    for _ in 0..MAX_ROUNDS {
        let merges_left = alive
            .iter()
            .filter(|a| **a)
            .count()
            .saturating_sub(bucket_count);
        if merges_left == 0 {
            break;
        }
        // alignments + the cheapest allowed partner per alive bucket.
        let mut best_cost = vec![f32::INFINITY; pools];
        let mut best_idx = vec![usize::MAX; pools];
        for i in 0..pools {
            if !alive[i] {
                continue;
            }
            align_and_cross(&sums[i * dim..(i + 1) * dim], dim, &mut buf_a);
            let align_i = buf_a[0];
            for j in (i + 1)..pools {
                if !alive[j] {
                    continue;
                }
                if sizes[i] + sizes[j] > config.bucket_cap as f32 {
                    continue;
                }
                align_and_cross(&sums[j * dim..(j + 1) * dim], dim, &mut buf_b);
                let align_j = buf_b[0];
                // ‖s_i + s_j‖ from the expanded form, clamped at 0 before the
                // sqrt exactly as the oracle does.
                let mut dot = 0.0f32;
                for d in 0..dim {
                    dot += sums[i * dim + d] * sums[j * dim + d];
                }
                let sq_i = align_i * align_i;
                let sq_j = align_j * align_j;
                let merged = (sq_i + sq_j + 2.0 * dot).max(0.0).sqrt();
                let cost = align_i + align_j - merged;
                if cost < best_cost[i] {
                    best_cost[i] = cost;
                    best_idx[i] = j;
                }
                if cost < best_cost[j] {
                    best_cost[j] = cost;
                    best_idx[j] = i;
                }
            }
        }
        candidates.clear();
        for i in 0..pools {
            if !alive[i] {
                continue;
            }
            let j = best_idx[i];
            if j == usize::MAX {
                continue;
            }
            // Mutual-cheapest, counted once at the lower index; a pair that
            // is each other's cheapest merges into its lower pool.
            if i < j && best_idx[j] == i {
                candidates.push((best_cost[i], i, j));
            }
        }
        if candidates.is_empty() {
            break;
        }
        // The block merges no further than its count, its cheapest pairs
        // first; equal costs settle to the lower keeper (stable order — the
        // disclosed divergence from the vendor's unspecified argsort ties).
        candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap().then(a.1.cmp(&b.1)));
        for (_, keeper, absorbed) in candidates.iter().take(merges_left) {
            let (k, a) = (*keeper, *absorbed);
            for d in 0..dim {
                sums[k * dim + d] += sums[a * dim + d];
            }
            sizes[k] += sizes[a];
            alive[a] = false;
            parent[a] = k;
        }
    }

    // Follow absorbed chains to the surviving pool (the oracle's gather loop).
    for p in 0..pools {
        let mut root = p;
        while parent[root] != root {
            root = parent[root];
        }
        parent[p] = root;
    }
    // Number the survivors in pool order; label every pool by its root's
    // number.
    let mut number_of_root = vec![u32::MAX; pools];
    let mut next = 0u32;
    for p in 0..pools {
        if alive[p] {
            number_of_root[p] = next;
            next += 1;
        }
    }
    let labels: Vec<u32> = (0..pools)
        .map(|p| {
            debug_assert_ne!(number_of_root[parent[p]], u32::MAX);
            number_of_root[parent[p]]
        })
        .collect();
    let reached = next as usize;
    if reached > bucket_count {
        return Err(LsaBucketError::StoppedShort {
            reached,
            wanted: bucket_count,
        });
    }
    Ok(WardPartition {
        labels,
        bucket_count: reached,
    })
}

/// `align_and_cross` fills `align_out[0]` with the row's ‖·‖ and recomputes
/// the working copy used for the next partner (a fold-order pin: sequential
/// ascending, one buffer pair per round, never a re-typed dot).
fn align_and_cross(row: &[f32], dim: usize, align_out: &mut [f32]) {
    let _ = dim;
    let mut sq = 0.0f32;
    for v in row.iter() {
        sq += *v * *v;
    }
    align_out[0] = sq.max(0.0).sqrt();
}

/// The mmap-friendly cache: unit-norm bucket centroids, and members as CSR
/// (`offsets[b]..offsets[b+1]` into `members`, position order within a
/// bucket — the vendor's `members_from_labels` law).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BucketCache {
    pub dim: usize,
    pub n_buckets: usize,
    pub n_pooled: usize,
    pub centroids: Vec<f32>,
    pub members: Vec<u32>,
    pub offsets: Vec<u32>,
}

impl BucketCache {
    /// Canonical bytes: the four headers (u64 LE) then the payloads as raw
    /// LE — fixed-stride, self-describing, mmap-friendly.
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            32 + self.centroids.len() * 4 + self.members.len() * 4 + self.offsets.len() * 4,
        );
        out.extend_from_slice(&(self.dim as u64).to_le_bytes());
        out.extend_from_slice(&(self.n_buckets as u64).to_le_bytes());
        out.extend_from_slice(&(self.n_pooled as u64).to_le_bytes());
        out.extend_from_slice(&(self.offsets.len() as u64).to_le_bytes());
        for v in &self.centroids {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.members {
            out.extend_from_slice(&(*v as u64).to_le_bytes());
        }
        for v in &self.offsets {
            out.extend_from_slice(&(*v as u64).to_le_bytes());
        }
        out
    }

    /// Decode the canonical bytes; refuses a torn or shape-inconsistent
    /// payload loud (the freeze/thaw reader law).
    pub fn decode(bytes: &[u8]) -> Result<Self, LsaBucketError> {
        if bytes.len() < 32 {
            return Err(LsaBucketError::ShapeMismatch {
                expected: 32,
                actual: bytes.len(),
            });
        }
        let rd_u64 = |o: usize| -> u64 {
            u64::from_le_bytes(bytes[o..o + 8].try_into().expect("len checked above"))
        };
        let dim = rd_u64(0) as usize;
        let n_buckets = rd_u64(8) as usize;
        let n_pooled = rd_u64(16) as usize;
        let offsets_len = rd_u64(24) as usize;
        let mut cursor = 32usize;
        let take_f32 = |c: &mut usize, n: usize| -> Result<Vec<f32>, LsaBucketError> {
            let end = *c + n * 4;
            if end > bytes.len() {
                return Err(LsaBucketError::ShapeMismatch {
                    expected: end,
                    actual: bytes.len(),
                });
            }
            let mut out = Vec::with_capacity(n);
            for chunk in bytes[*c..end].as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*chunk));
            }
            *c = end;
            Ok(out)
        };
        let take_u32 = |c: &mut usize, n: usize| -> Result<Vec<u32>, LsaBucketError> {
            let end = *c + n * 8;
            if end > bytes.len() {
                return Err(LsaBucketError::ShapeMismatch {
                    expected: end,
                    actual: bytes.len(),
                });
            }
            let mut out = Vec::with_capacity(n);
            for chunk in bytes[*c..end].as_chunks::<8>().0 {
                let v = u64::from_le_bytes(*chunk);
                out.push(u32::try_from(v).map_err(|_| LsaBucketError::ShapeMismatch {
                    expected: u32::MAX as usize,
                    actual: v as usize,
                })?);
            }
            *c = end;
            Ok(out)
        };
        let centroids = take_f32(&mut cursor, n_buckets * dim)?;
        let members = take_u32(&mut cursor, n_pooled)?;
        let offsets = take_u32(&mut cursor, offsets_len)?;
        if offsets.len() != n_buckets + 1 || *offsets.last().unwrap_or(&0) as usize != n_pooled {
            return Err(LsaBucketError::ShapeMismatch {
                expected: n_buckets + 1,
                actual: offsets.len(),
            });
        }
        Ok(Self {
            dim,
            n_buckets,
            n_pooled,
            centroids,
            members,
            offsets,
        })
    }

    /// Pool `p`'s bucket and its position inside that bucket's member run.
    pub fn locate(&self, pooled_id: u32) -> Option<(usize, usize)> {
        for b in 0..self.n_buckets {
            let run = &self.members[self.offsets[b] as usize..self.offsets[b + 1] as usize];
            if let Some(pos) = run.iter().position(|m| *m == pooled_id) {
                return Some((b, pos));
            }
        }
        None
    }
}

/// Build the cache from a Ward partition: unit-norm bucket centroids (a
/// zero-sum bucket stays a zero row), CSR members in position order.
pub fn build_bucket_cache_into(
    pooled: &[f32],
    dim: usize,
    labels: &[u32],
    bucket_count: usize,
    cache: &mut BucketCache,
) -> Result<(), LsaBucketError> {
    if pooled.is_empty() || dim == 0 || bucket_count == 0 {
        return Err(LsaBucketError::EmptyInput);
    }
    let pools = labels.len();
    if pooled.len() != pools * dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: pools * dim,
            actual: pooled.len(),
        });
    }
    cache.dim = dim;
    cache.n_buckets = bucket_count;
    cache.n_pooled = pools;
    cache.centroids = vec![0.0f32; bucket_count * dim];
    // Members in position order per bucket: one counting pass then one fill.
    let mut counts = vec![0u32; bucket_count];
    for l in labels {
        let b = *l as usize;
        if b >= bucket_count {
            return Err(LsaBucketError::ShapeMismatch {
                expected: bucket_count,
                actual: b,
            });
        }
        counts[b] += 1;
    }
    cache.offsets = Vec::with_capacity(bucket_count + 1);
    let mut run = 0u32;
    for c in &counts {
        cache.offsets.push(run);
        run += *c;
    }
    cache.offsets.push(run);
    cache.members = vec![0u32; pools];
    let mut fill = cache.offsets[..bucket_count].to_vec();
    for (p, l) in labels.iter().enumerate() {
        let b = *l as usize;
        let slot = fill[b] as usize;
        cache.members[slot] = p as u32;
        fill[b] += 1;
        let (src, dst) = (
            &pooled[p * dim..(p + 1) * dim],
            &mut cache.centroids[b * dim..(b + 1) * dim],
        );
        for (o, s) in dst.iter_mut().zip(src) {
            *o += *s;
        }
    }
    rownorm_into(&mut cache.centroids, dim)?;
    Ok(())
}

/// Project raw index rows (the caller's RoPE-free space — for an MLA layer
/// the compressed latent through `L^T`, the metric factor; for a GQA model
/// the head-concatenated position-free rows) into the index space and
/// normalize to unit rows. `w_idx` is column-major `[d_in × index_dim]`
/// (out-dim-major), matching the checkpoint's `[d, kappa]` map layout.
/// Zero rows stay zero.
pub fn project_rows_into(
    rows: &[f32],
    n_rows: usize,
    d_in: usize,
    w_idx: &[f32],
    index_dim: usize,
    out: &mut [f32],
) -> Result<(), LsaBucketError> {
    if rows.is_empty() || d_in == 0 || index_dim == 0 || w_idx.is_empty() {
        return Err(LsaBucketError::EmptyInput);
    }
    if rows.len() != n_rows * d_in {
        return Err(LsaBucketError::ShapeMismatch {
            expected: n_rows * d_in,
            actual: rows.len(),
        });
    }
    if w_idx.len() != d_in * index_dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: d_in * index_dim,
            actual: w_idx.len(),
        });
    }
    if out.len() != n_rows * index_dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: n_rows * index_dim,
            actual: out.len(),
        });
    }
    for r in 0..n_rows {
        let src = &rows[r * d_in..(r + 1) * d_in];
        let dst = &mut out[r * index_dim..(r + 1) * index_dim];
        for (k, o) in dst.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (d, s) in src.iter().enumerate() {
                acc += *s * w_idx[d * index_dim + k];
            }
            *o = acc;
        }
    }
    rownorm_into(out, index_dim)?;
    Ok(())
}

/// Per-query search state; sized once per context, never reallocated.
#[derive(Clone, Debug, Default)]
pub struct SearchScratch {
    centroid_scores: Vec<f32>,
    shortlist: Vec<u32>,
    packed: Vec<u64>,
}

/// The search verdict: the selected pooled ids (best-first) and whether the
/// threshold shortlist under-filled `top_k` and the scan widened to every
/// bucket (the paper's fallback class, ~5e-5 @1M — always counted, never
/// silent).
#[derive(Clone, Debug, PartialEq)]
pub struct SearchResult {
    pub n_selected: usize,
    pub fallback_full_scan: bool,
}

/// Map an f32 to a u32 that preserves its total order (sign-magnitude →
/// biased): larger score → larger bits.
fn ordered_bits(s: f32) -> u32 {
    let b = s.to_bits();
    if b & 0x8000_0000 == 0 {
        b | 0x8000_0000
    } else {
        !b
    }
}

/// The flat threshold top-k search over the bucket index. `pooled` is the
/// build-time pooled-key matrix (`[n_pooled × dim]`, the same rows the cache
/// was built from) — the per-member fp32 rescore needs them, and they are
/// build inputs, not cache state, so the alloc-free hot path takes them as a
/// slice reference. App. F shape: score every bucket centroid (f32
/// sequential fold), scan-and-compact at `θ − δ`, rescore the shortlist's
/// members against the query, pack `(score_bits ‖ inverted_id)` and select
/// the top `k` of the packed total order — equal scores settle to the lower
/// pooled id (first-index, the Issue-940 tie law; the inverted id is the
/// vendor's own device). Alloc-free on a pre-sized scratch.
pub fn search_pooled_into(
    query: &[f32],
    pooled: &[f32],
    cache: &BucketCache,
    theta: f32,
    config: &LsaBucketConfig,
    scratch: &mut SearchScratch,
    out_ids: &mut [u32],
) -> Result<SearchResult, LsaBucketError> {
    if query.is_empty() || cache.n_buckets == 0 || pooled.is_empty() {
        return Err(LsaBucketError::EmptyInput);
    }
    if query.len() != cache.dim || pooled.len() != cache.n_pooled * cache.dim {
        return Err(LsaBucketError::ShapeMismatch {
            expected: cache.n_pooled * cache.dim,
            actual: pooled.len().max(query.len()),
        });
    }
    if out_ids.len() != config.top_k {
        return Err(LsaBucketError::ShapeMismatch {
            expected: config.top_k,
            actual: out_ids.len(),
        });
    }
    for v in query {
        if !v.is_finite() {
            return Err(LsaBucketError::NonFiniteInput);
        }
    }
    scratch.centroid_scores.clear();
    scratch.centroid_scores.resize(cache.n_buckets, 0.0);
    for b in 0..cache.n_buckets {
        let c = &cache.centroids[b * cache.dim..(b + 1) * cache.dim];
        let mut acc = 0.0f32;
        for (q, w) in query.iter().zip(c) {
            acc += *q * *w;
        }
        scratch.centroid_scores[b] = acc;
    }
    let floor = theta - config.theta_delta;
    scratch.shortlist.clear();
    for (b, s) in scratch.centroid_scores.iter().enumerate() {
        if *s >= floor {
            scratch.shortlist.push(b as u32);
        }
    }
    let mut shortlist_members = 0usize;
    for b in &scratch.shortlist {
        shortlist_members += (cache.offsets[*b as usize + 1] - cache.offsets[*b as usize]) as usize;
    }
    let mut fallback = false;
    if shortlist_members < config.top_k {
        fallback = true;
        scratch.shortlist.clear();
        scratch.shortlist.extend(0..cache.n_buckets as u32);
    }
    scratch.packed.clear();
    for b in &scratch.shortlist {
        let run = &cache.members
            [cache.offsets[*b as usize] as usize..cache.offsets[*b as usize + 1] as usize];
        for p in run {
            let row = &pooled[*p as usize * cache.dim..(*p as usize + 1) * cache.dim];
            let mut acc = 0.0f32;
            for (q, w) in query.iter().zip(row) {
                acc += *q * *w;
            }
            let word = ((ordered_bits(acc) as u64) << 32) | ((u32::MAX - *p) as u64);
            scratch.packed.push(word);
        }
    }
    let n = scratch.packed.len().min(config.top_k);
    if n == 0 {
        return Ok(SearchResult {
            n_selected: 0,
            fallback_full_scan: fallback,
        });
    }
    // Descending by the packed total order; unique keys (id is unique) make
    // the unstable sort deterministic.
    scratch.packed.sort_unstable_by(|a, b| b.cmp(a));
    for (o, w) in out_ids.iter_mut().zip(scratch.packed.iter().take(n)) {
        *o = u32::MAX - (*w & 0xFFFF_FFFF) as u32;
    }
    Ok(SearchResult {
        n_selected: n,
        fallback_full_scan: fallback,
    })
}

/// Calibrate θ from a sample of queries: per query score every centroid,
/// take that query's `theta_ordinal`-th best, and mean the ordinals (the
/// disclosed aggregation). Returns 0.0 when the sample is empty — a caller
/// that cannot calibrate must not silently arm a degenerate threshold.
pub fn calibrate_theta(
    sample: &[&[f32]],
    cache: &BucketCache,
    config: &LsaBucketConfig,
) -> Result<f32, LsaBucketError> {
    if sample.is_empty() {
        return Err(LsaBucketError::EmptyInput);
    }
    let mut acc = 0.0f32;
    let mut used = 0usize;
    let mut scores = vec![0.0f32; cache.n_buckets];
    for q in sample {
        if q.len() != cache.dim {
            return Err(LsaBucketError::ShapeMismatch {
                expected: cache.dim,
                actual: q.len(),
            });
        }
        for (b, slot) in scores.iter_mut().enumerate().take(cache.n_buckets) {
            let c = &cache.centroids[b * cache.dim..(b + 1) * cache.dim];
            let mut s = 0.0f32;
            for (v, w) in q.iter().zip(c.iter()) {
                s += *v * *w;
            }
            *slot = s;
        }
        // Descending; take the ordinal-th (1-based) best, clamped to the
        // bucket count. Selection on a copy keeps the sample loop alloc-free
        // at the search path (calibration is build-time, one small Vec).
        scores.sort_unstable_by(|a, b| b.partial_cmp(a).unwrap());
        let ord = config.theta_ordinal.min(cache.n_buckets);
        acc += scores[ord - 1];
        used += 1;
    }
    Ok(acc / used as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    const D: usize = 4;

    fn unit(vals: &[f32]) -> Vec<f32> {
        let sq: f32 = vals.iter().map(|v| v * v).sum();
        let n = sq.sqrt();
        vals.iter().map(|v| v / n).collect()
    }

    fn cluster_fixture() -> Vec<f32> {
        // Two tight clusters along e0 and e1, interleaved positions so the
        // content buckets must NOT be contiguous ranges.
        let mut rows = Vec::new();
        for i in 0..8 {
            let a = if i % 2 == 0 { 1.0 } else { 0.1 };
            let b = if i % 2 == 0 { 0.1 } else { 1.0 };
            let mut row = vec![a, b, (i as f32) * 0.01, 0.0];
            rows.append(&mut row);
        }
        let mut out = Vec::new();
        for r in rows.as_chunks::<D>().0 {
            out.extend(unit(r));
        }
        out
    }

    /// Plan 627 pre-arrival control. Treat the nonnegative scalar scores as
    /// exact masses. This isolates selection from model scoring and GPU rounding.
    /// The envelope admits the whole threshold tie, whereas top-p takes the
    /// shortest ranked prefix. Count sink blocks 0 and 1 on every arm.
    #[test]
    fn retention_controls_count_boundary_ties_and_sinks() {
        fn masks(mass: [u8; 6]) -> [u32; 3] {
            const SINKS: u32 = 0b11;
            let scores = mass.map(f32::from);
            let mut cache = BucketCache::default();
            build_bucket_cache_into(&scores, 1, &[0; 6], 1, &mut cache).unwrap();
            let mut scratch = SearchScratch::default();
            let rank = |top_k: usize, ids: &mut [u32], scratch: &mut SearchScratch| {
                let cfg = LsaBucketConfig {
                    top_k,
                    ..Default::default()
                };
                let result =
                    search_pooled_into(&[1.0], &scores, &cache, 0.0, &cfg, scratch, ids).unwrap();
                assert_eq!(result.n_selected, top_k);
                assert!(!result.fallback_full_scan);
            };
            let mut ids = [0; 6];
            let mut fixed = [0; 2];
            rank(6, &mut ids, &mut scratch);
            rank(2, &mut fixed, &mut scratch);
            assert_eq!(fixed, ids[..2]);
            let top_k = fixed.into_iter().fold(SINKS, |mask, id| mask | (1 << id));

            // All cases have mass eight. At p = τ = 3/4 the exact target
            // is six. Use integer arithmetic to avoid a rounding tie.
            assert_eq!(mass.iter().copied().sum::<u8>(), 8);
            let mut top_p = SINKS;
            let mut remaining = 6_u8;
            for id in ids {
                top_p |= 1 << id;
                remaining = remaining.saturating_sub(mass[id as usize]);
                if remaining == 0 {
                    break;
                }
            }
            // Independent reference for the envelope's inclusive cutoff.
            let cutoff = (1..=8)
                .rev()
                .find(|&level| mass.iter().copied().filter(|&x| x >= level).sum::<u8>() >= 6)
                .unwrap();
            let envelope = mass.iter().enumerate().fold(SINKS, |mask, (id, &x)| {
                if x >= cutoff { mask | (1 << id) } else { mask }
            });
            [top_k, top_p, envelope]
        }

        // Untied cutoff, cutoff tie, concentrated row and overlap with sinks.
        assert_eq!(masks([0, 0, 5, 2, 1, 0]), [0b1111; 3]);
        assert_eq!(masks([0, 0, 4, 2, 2, 0]), [0b1111, 0b1111, 0b11111]);
        assert_eq!(masks([0, 0, 2, 0, 2, 4]), [0b100111, 0b100111, 0b110111]);
        assert_eq!(masks([0, 0, 6, 1, 1, 0]), [0b1111, 0b111, 0b111]);
        assert_eq!(masks([6, 0, 1, 0, 1, 0]), [0b111, 0b11, 0b11]);
    }

    #[test]
    fn pool_sums_and_ragged_tail() {
        let keys = cluster_fixture();
        let mut pooled = vec![0.0f32; 5 * D];
        pool_keys_into(&keys, &[2, 1, 3, 1, 1], D, &mut pooled).unwrap();
        // Pool 0 = rows 0+1 summed, pool 1 = row 2, pool 2 = rows 3+4+5, ...
        let mut expect = vec![0.0f32; 5 * D];
        for (b, span) in [(0usize, 0..2), (1, 2..3), (2, 3..6), (3, 6..7), (4, 7..8)] {
            for p in span {
                for d in 0..D {
                    expect[b * D + d] += keys[p * D + d];
                }
            }
        }
        assert_eq!(pooled, expect);
        assert!(matches!(
            pool_keys_into(&keys, &[2, 2], D, &mut [0.0; 2 * D]),
            Err(LsaBucketError::PoolSizeSumMismatch {
                stated: 4,
                actual: 8
            })
        ));
    }

    #[test]
    fn ward_splits_content_clusters_and_is_deterministic() {
        let keys = cluster_fixture();
        let pool_sizes = vec![1u32; 8];
        let cfg = LsaBucketConfig {
            target_bucket_size: 4,
            bucket_cap: 8,
            ..Default::default()
        };
        let p1 = ward_labels(&keys, &pool_sizes, D, 2, &cfg).unwrap();
        let p2 = ward_labels(&keys, &pool_sizes, D, 2, &cfg).unwrap();
        assert_eq!(p1, p2, "bit-identical reruns");
        assert_eq!(p1.bucket_count, 2);
        // Same-direction rows share a bucket despite interleaved positions.
        for i in (0..8).step_by(2) {
            for j in (0..8).step_by(2) {
                assert_eq!(p1.labels[i], p1.labels[j], "even rows cluster together");
            }
        }
        for i in (1..8).step_by(2) {
            assert_eq!(p1.labels[1], p1.labels[i], "odd rows cluster together");
        }
        assert_ne!(p1.labels[0], p1.labels[1]);
    }

    #[test]
    fn ward_refuses_cap_under_twice_average_and_stops_short_loudly() {
        let keys = cluster_fixture();
        let sizes = vec![1u32; 8];
        let bad = LsaBucketConfig {
            target_bucket_size: 2,
            bucket_cap: 3,
            ..Default::default()
        };
        // avg = 8/4 = 2 → cap must be ≥ 4; 3 refuses at validate.
        assert!(matches!(
            ward_labels(&keys, &sizes, D, 4, &bad),
            Err(LsaBucketError::CapUnderTwiceAverage { cap: 3, min: 4 })
        ));
        // A cap that passes validate but starves the count is impossible
        // (the vendor's convergence law — the CapUnderTwiceAverage arm above
        // is its enforcement), so the StoppedShort arm stays
        // defensive-only. The reachable silent-stall path is a non-finite
        // row poisoning the merge costs: refused loud at entry.
        let cfg = LsaBucketConfig {
            target_bucket_size: 4,
            bucket_cap: 16,
            ..Default::default()
        };
        let mut poisoned = keys.clone();
        poisoned[0] = f32::NAN;
        assert!(matches!(
            ward_labels(&poisoned, &sizes, D, 2, &cfg),
            Err(LsaBucketError::NonFiniteInput)
        ));
    }

    #[test]
    fn cache_centroids_unit_norm_and_csr_layout() {
        let keys = cluster_fixture();
        let sizes = vec![1u32; 8];
        let cfg = LsaBucketConfig {
            target_bucket_size: 4,
            bucket_cap: 16,
            ..Default::default()
        };
        let part = ward_labels(&keys, &sizes, D, 2, &cfg).unwrap();
        let mut cache = BucketCache::default();
        build_bucket_cache_into(&keys, D, &part.labels, part.bucket_count, &mut cache).unwrap();
        assert_eq!(cache.n_buckets, 2);
        assert_eq!(*cache.offsets.last().unwrap(), 8);
        assert_eq!(cache.members.len(), 8);
        for b in 0..2 {
            let row = &cache.centroids[b * D..(b + 1) * D];
            let n: f32 = row.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!((n - 1.0).abs() < 1e-5, "centroid {b} unit-norm, got {n}");
            for p in &cache.members[cache.offsets[b] as usize..cache.offsets[b + 1] as usize] {
                assert_eq!(part.labels[*p as usize] as usize, b);
            }
        }
        // Roundtrip through the canonical bytes.
        let bytes = cache.canonical_bytes();
        let back = BucketCache::decode(&bytes).unwrap();
        assert_eq!(back, cache);
    }

    #[test]
    fn flat_search_recovers_dense_topk_on_clusters() {
        let keys = cluster_fixture();
        let sizes = vec![1u32; 8];
        let cfg = LsaBucketConfig {
            target_bucket_size: 4,
            bucket_cap: 16,
            top_k: 4,
            calib_samples: 4,
            theta_ordinal: 1,
            theta_delta: 1e-3,
        };
        let part = ward_labels(&keys, &sizes, D, 2, &cfg).unwrap();
        let mut cache = BucketCache::default();
        build_bucket_cache_into(&keys, D, &part.labels, part.bucket_count, &mut cache).unwrap();
        let query = unit(&[1.0, 0.05, 0.0, 0.0]);
        let theta = calibrate_theta(&[&query, &unit(&[0.9, 0.1, 0.1, 0.0])], &cache, &cfg).unwrap();
        let mut scratch = SearchScratch::default();
        let mut ids = vec![0u32; cfg.top_k];
        let res =
            search_pooled_into(&query, &keys, &cache, theta, &cfg, &mut scratch, &mut ids).unwrap();
        // Dense oracle: score every pooled row, take top-4.
        let mut dense: Vec<(f32, u32)> = (0..8)
            .map(|p| {
                let row = &keys[p * D..(p + 1) * D];
                let s: f32 = query.iter().zip(row).map(|(q, w)| q * w).sum();
                (s, p as u32)
            })
            .collect();
        dense.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let oracle: Vec<u32> = dense.iter().take(4).map(|(_, id)| *id).collect();
        assert_eq!(
            &ids[..res.n_selected],
            &oracle[..],
            "index top-k == dense oracle"
        );
        assert!(!res.fallback_full_scan);
    }

    #[test]
    fn tie_rule_first_index_and_fallback_counted() {
        // Four identical rows → every score equal; ids must come back in
        // ascending order (the inverted-id packing's tie law).
        let row = unit(&[1.0, 0.0, 0.0, 0.0]);
        let keys: Vec<f32> = row.repeat(4);
        let sizes = vec![1u32; 4];
        let cfg = LsaBucketConfig {
            target_bucket_size: 2,
            bucket_cap: 4,
            top_k: 3,
            calib_samples: 2,
            theta_ordinal: 1,
            theta_delta: 0.0,
        };
        let part = ward_labels(&keys, &sizes, D, 2, &cfg).unwrap();
        let mut cache = BucketCache::default();
        build_bucket_cache_into(&keys, D, &part.labels, part.bucket_count, &mut cache).unwrap();
        let theta = calibrate_theta(&[&row], &cache, &cfg).unwrap();
        let mut scratch = SearchScratch::default();
        let mut ids = vec![0u32; 3];
        let res =
            search_pooled_into(&row, &keys, &cache, theta, &cfg, &mut scratch, &mut ids).unwrap();
        assert_eq!(ids, vec![0, 1, 2], "equal scores settle to ascending ids");
        // top_k 3 with θ−δ admitting everything → no fallback; force one by
        // asking for more keys than exist in the shortlist under a high θ.
        let res2 =
            search_pooled_into(&row, &keys, &cache, 2.0, &cfg, &mut scratch, &mut ids).unwrap();
        assert!(
            res2.fallback_full_scan,
            "under-filled shortlist widens and counts"
        );
        assert_eq!(res2.n_selected, 3);
        assert_eq!(
            res,
            SearchResult {
                n_selected: 3,
                fallback_full_scan: false
            }
        );
    }

    #[test]
    fn project_rows_matches_hand_product_and_zero_row_stays_zero() {
        let rows = [1.0, 0.0, 0.0, 2.0]; // 2 rows × d_in 2
        let w = [1.0, 0.0, 1.0, 0.0, 2.0, 2.0]; // [2 × 3] col-major: w[d*3+k]
        let mut out = vec![0.0f32; 2 * 3];
        project_rows_into(&rows, 2, 2, &w, 3, &mut out).unwrap();
        // Row 0 (1,0): out[k] = Σ_d rows[d]·w[d*3+k] = [w00, w01, w02] =
        // [1, 0, 1] → normalized [1,0,1]/√2. Row 1 (0,2): [w10, w11, w12] × 2
        // = [0, 2, 2] → [0, 2, 2]/√8.
        let s = 2.0f32.sqrt();
        assert!(
            (out[0] - 1.0 / s).abs() < 1e-6
                && out[1].abs() < 1e-6
                && (out[2] - 1.0 / s).abs() < 1e-6
        );
        let t = 8.0f32.sqrt();
        assert!(
            out[3].abs() < 1e-6
                && (out[4] - 2.0 / t).abs() < 1e-6
                && (out[5] - 2.0 / t).abs() < 1e-6
        );
        // A zero input row stays zero (no NaN from the eps floor).
        let zeros = [0.0, 0.0];
        let mut zout = vec![0.0f32; 3];
        project_rows_into(&zeros, 1, 2, &w, 3, &mut zout).unwrap();
        assert!(zout.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn refusal_battery() {
        let cfg = LsaBucketConfig::default();
        let keys = cluster_fixture();
        let sizes = vec![1u32; 8];
        // Empty inputs.
        assert!(matches!(
            ward_labels(&[], &[], D, 2, &cfg),
            Err(LsaBucketError::EmptyInput)
        ));
        // Shape mismatch.
        assert!(matches!(
            ward_labels(&keys[..3], &sizes, D, 2, &cfg),
            Err(LsaBucketError::ShapeMismatch { .. })
        ));
        // k = 0 refuses at validate.
        let zero_k = LsaBucketConfig {
            top_k: 0,
            ..Default::default()
        };
        assert!(matches!(
            ward_labels(&keys, &sizes, D, 2, &zero_k),
            Err(LsaBucketError::ZeroTopK)
        ));
        // calibrate on an empty sample refuses.
        let mut cache = BucketCache::default();
        let part = ward_labels(&keys, &sizes, D, 2, &cfg).unwrap();
        build_bucket_cache_into(&keys, D, &part.labels, part.bucket_count, &mut cache).unwrap();
        assert!(matches!(
            calibrate_theta(&[], &cache, &cfg),
            Err(LsaBucketError::EmptyInput)
        ));
        // Torn canonical bytes refuse at decode.
        let bytes = cache.canonical_bytes();
        assert!(BucketCache::decode(&bytes[..bytes.len() - 4]).is_err());
        // Ordered-bits total order: 1.0 > 0.5 > -0.5 > -1.0.
        let o = |v: f32| ordered_bits(v);
        assert!(o(1.0) > o(0.5) && o(0.5) > o(-0.5) && o(-0.5) > o(-1.0));
    }
}

#[cfg(test)]
#[test]
fn sum_pool_byte_pin() {
    let mut digest = blake3::Hasher::new();
    let mut seed = 173_u32;
    for dim in [1, 3, 16, 64] {
        let keys: Vec<_> = (0..257 * dim)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32 as f32) / 2147483648.0
            })
            .collect();
        for width in [1, 2, 4, 7, 32] {
            let sizes: Vec<_> = (0..257)
                .step_by(width)
                .map(|start| (257 - start).min(width) as u32)
                .collect();
            let mut out = vec![f32::NAN; dim * sizes.len()];
            pool_keys_into(&keys, &sizes, dim, &mut out).unwrap();
            for value in out {
                digest.update(&value.to_le_bytes());
            }
        }
    }
    assert_eq!(
        digest.finalize().to_hex().as_str(),
        "f59b2641a8ab063ac427cf38349feb435008d3b10312db76463633b4e19fce07"
    );
}
