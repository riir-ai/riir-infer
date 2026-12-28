//! Plan 627 / Issue 1387 — perf cell for the batched Metal LSA flat search
//! against the CPU oracle (`lsa_bucket::search_pooled_into`) run across all
//! cores (rayon over queries, one scratch per worker).
//!
//! Default shape = the pp1M index: 262,144 pooled keys (1M tokens at pool
//! 4), 32,768 buckets (~8 keys each), dim 64, top_k 512, a batch of 512
//! queries. θ comes from the oracle's `calibrate_theta` at
//! `--theta-ordinal` (default 96, so ~96 × 8 shortlisted members cover
//! top_k and the shortlist path is the common one); the cell prints the
//! fallback fraction. Every timed GPU batch is checked id-for-id against the
//! CPU result once.
//!
//! ```sh
//! cargo build -p riir-infer-gpu --release --features lsa_metal_search \
//!   --example plan627_lsa_search_bench
//! plan627_lsa_search_bench --queries 512 --reps 10
//! ```

#[cfg(all(feature = "lsa_metal_search", target_os = "macos"))]
fn main() -> Result<(), String> {
    bench::run()
}

#[cfg(not(all(feature = "lsa_metal_search", target_os = "macos")))]
fn main() {
    eprintln!("plan627_lsa_search_bench needs --features lsa_metal_search on macOS");
    std::process::exit(2);
}

#[cfg(all(feature = "lsa_metal_search", target_os = "macos"))]
mod bench {
    use std::time::Instant;

    use metal::foreign_types::ForeignType;
    use metal::{Device, MTLResourceOptions};
    use rayon::prelude::*;
    use riir_infer_core::lsa_bucket::{
        BucketCache, LsaBucketConfig, SearchScratch, build_bucket_cache_into, calibrate_theta,
        search_pooled_into,
    };
    use riir_infer_gpu::{LsaSearchBuffers, LsaSearchMeta, MetalLsaSearch};

    const WARMUP: usize = 3;

    fn fill(n: usize, seed: u64, amp: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                ((x >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * amp
            })
            .collect()
    }

    fn median(mut times: Vec<f64>) -> f64 {
        times.sort_by(f64::total_cmp);
        times[times.len() / 2]
    }

    fn parse(value: &str, flag: &str) -> Result<usize, String> {
        value.parse().map_err(|error| format!("{flag}: {error}"))
    }

    pub fn run() -> Result<(), String> {
        let mut n_pooled = 262_144usize;
        let mut n_buckets = 32_768usize;
        let mut dim = 64usize;
        let mut n_queries = 512usize;
        let mut top_k = 512usize;
        let mut theta_ordinal = 96usize;
        let mut reps = 10usize;
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next().ok_or(format!("{flag} needs a value"))?;
            match flag.as_str() {
                "--pooled" => n_pooled = parse(&value, &flag)?,
                "--buckets" => n_buckets = parse(&value, &flag)?,
                "--dim" => dim = parse(&value, &flag)?,
                "--queries" => n_queries = parse(&value, &flag)?,
                "--top-k" => top_k = parse(&value, &flag)?,
                "--theta-ordinal" => theta_ordinal = parse(&value, &flag)?,
                "--reps" => reps = parse(&value, &flag)?,
                other => return Err(format!("unknown flag {other}")),
            }
        }
        if reps == 0 || n_queries == 0 || n_buckets == 0 || n_pooled < n_buckets || dim == 0 {
            return Err("need --reps, --queries, --buckets, --dim > 0 and --pooled ≥ --buckets".into());
        }

        // Clustered keys: bucket b's members sit around centre b (members
        // interleave by position, as content buckets do).
        let centres = fill(n_buckets * dim, 1, 1.0);
        let noise = fill(n_pooled * dim, 2, 0.3);
        let labels: Vec<u32> = (0..n_pooled)
            .map(|id| ((id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) % n_buckets as u64) as u32)
            .collect();
        let mut pooled = vec![0.0f32; n_pooled * dim];
        for (id, label) in labels.iter().enumerate() {
            let bucket = *label as usize;
            for d in 0..dim {
                pooled[id * dim + d] = centres[bucket * dim + d] + noise[id * dim + d];
            }
        }
        let mut cache = BucketCache::default();
        build_bucket_cache_into(&pooled, dim, &labels, n_buckets, &mut cache)
            .map_err(|error| format!("build cache: {error:?}"))?;
        let config = LsaBucketConfig {
            top_k,
            theta_ordinal,
            ..LsaBucketConfig::default()
        };
        let sample = fill(config.calib_samples * dim, 3, 1.0);
        let rows: Vec<&[f32]> = sample.chunks_exact(dim).collect();
        let theta = calibrate_theta(&rows, &cache, &config).map_err(|error| format!("calibrate: {error:?}"))?;
        let queries = fill(n_queries * dim, 4, 1.0);

        // CPU oracle across all cores.
        let mut cpu_ids = vec![0u32; n_queries * top_k];
        let mut cpu_meta = vec![(0usize, false); n_queries];
        let cpu_pass = |ids: &mut [u32], meta: &mut [(usize, bool)]| -> Result<(), String> {
            ids.par_chunks_mut(top_k)
                .zip(meta.par_iter_mut())
                .zip(queries.par_chunks(dim))
                .try_for_each_init(SearchScratch::default, |scratch, ((out, verdict), query)| {
                    let result = search_pooled_into(query, &pooled, &cache, theta, &config, scratch, out)
                        .map_err(|error| format!("cpu search: {error:?}"))?;
                    *verdict = (result.n_selected, result.fallback_full_scan);
                    Ok(())
                })
        };
        for _ in 0..WARMUP {
            cpu_pass(&mut cpu_ids, &mut cpu_meta)?;
        }
        let cpu_times = (0..reps)
            .map(|_| {
                let started = Instant::now();
                cpu_pass(&mut cpu_ids, &mut cpu_meta).map(|()| started.elapsed().as_secs_f64())
            })
            .collect::<Result<Vec<f64>, String>>()?;
        let cpu_median = median(cpu_times);
        let fallback = cpu_meta.iter().filter(|(_, fell)| *fell).count();

        // GPU, buffers allocated once.
        let device = Device::system_default().ok_or("no Metal device")?;
        let search = MetalLsaSearch::new_with_device(device.as_ptr() as usize)?;
        let queue = device.new_command_queue();
        let index = search.upload_index(&cache, &pooled)?;
        let shared = MTLResourceOptions::StorageModeShared;
        let [_, scores_bytes, candidate_bytes, ids_bytes, meta_bytes] =
            MetalLsaSearch::buffer_bytes(&index, n_queries, top_k);
        let query_buffer = device.new_buffer_with_data(
            queries.as_ptr() as *const _,
            std::mem::size_of_val(queries.as_slice()) as u64,
            shared,
        );
        let scores = device.new_buffer(scores_bytes as u64, shared);
        let candidates = device.new_buffer(candidate_bytes as u64, shared);
        let out_ids = device.new_buffer(ids_bytes as u64, shared);
        let meta = device.new_buffer(meta_bytes as u64, shared);
        let buffers = LsaSearchBuffers {
            queries: &query_buffer,
            scores: &scores,
            candidates: &candidates,
            out_ids: &out_ids,
            meta: &meta,
        };
        let gpu_pass = || -> Result<f64, String> {
            let started = Instant::now();
            let command_buffer = queue.new_command_buffer();
            let encoder = command_buffer.new_compute_command_encoder();
            let encoded = search.encode(encoder, &index, &buffers, n_queries, theta, &config);
            encoder.end_encoding();
            encoded?;
            command_buffer.commit();
            command_buffer.wait_until_completed();
            match command_buffer.status() {
                metal::MTLCommandBufferStatus::Completed => Ok(started.elapsed().as_secs_f64()),
                status => Err(format!("command buffer ended {status:?}")),
            }
        };
        for _ in 0..WARMUP {
            gpu_pass()?;
        }
        let gpu_median = median((0..reps).map(|_| gpu_pass()).collect::<Result<Vec<f64>, String>>()?);

        // SAFETY: shared-storage buffers sized for n_queries, read after the
        // last command buffer completed.
        let gpu_ids = unsafe { std::slice::from_raw_parts(out_ids.contents() as *const u32, n_queries * top_k) };
        let gpu_meta = unsafe { std::slice::from_raw_parts(meta.contents() as *const LsaSearchMeta, n_queries) };
        let mismatched = (0..n_queries)
            .filter(|&query| {
                let (n, fell) = cpu_meta[query];
                let start = query * top_k;
                gpu_meta[query].n_selected as usize != n
                    || (gpu_meta[query].fallback == 1) != fell
                    || gpu_ids[start..start + n] != cpu_ids[start..start + n]
            })
            .count();

        println!(
            "P627_LSA_BENCH device={} pooled={n_pooled} buckets={n_buckets} dim={dim} queries={n_queries} top_k={top_k} theta_ordinal={theta_ordinal} theta={theta:.5} fallback={fallback}/{n_queries} cpu_threads={}",
            device.name(),
            rayon::current_num_threads(),
        );
        println!(
            "P627_LSA_BENCH cpu_ms={:.3} gpu_ms={:.3} cpu_q_per_s={:.0} gpu_q_per_s={:.0} gpu_over_cpu={:.2}x mismatched_queries={mismatched}",
            cpu_median * 1e3,
            gpu_median * 1e3,
            n_queries as f64 / cpu_median,
            n_queries as f64 / gpu_median,
            cpu_median / gpu_median,
        );
        if mismatched > 0 {
            return Err(format!("{mismatched} queries differ from the CPU oracle"));
        }
        Ok(())
    }
}
