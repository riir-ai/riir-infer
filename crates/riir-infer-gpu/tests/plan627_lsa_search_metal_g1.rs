//! Plan 627 / Issue 1387 — G1 of the batched Metal LSA flat search
//! (`MetalLsaSearch`) against the CPU oracle it ports, riir-infer-core
//! `lsa_bucket::search_pooled_into`, on indexes built by the substrate's own
//! `build_bucket_cache_into`.
//!
//! The kernel folds dot products in the oracle's order with contraction
//! off, so the bar is exact: per query the same ids in the same order, the
//! same `n_selected`, and the same fallback flag.
//!
//! ```sh
//! CARGO_TARGET_DIR=/tmp/p1387-target cargo test -p riir-infer-gpu --release \
//!   --features lsa_metal_search --test plan627_lsa_search_metal_g1 \
//!   -- --include-ignored --nocapture
//! ```

#![cfg(all(feature = "lsa_metal_search", target_os = "macos"))]

use riir_infer_core::lsa_bucket::{
    BucketCache, LsaBucketConfig, SearchScratch, build_bucket_cache_into, calibrate_theta,
    search_pooled_into,
};
use riir_infer_gpu::MetalLsaSearch;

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

struct Fixture {
    cache: BucketCache,
    pooled: Vec<f32>,
}

/// `n_pooled` keys around `n_buckets` cluster centres with ragged cluster
/// sizes (bucket = id hashed, so members interleave). `duplicates` copies
/// key 0 onto the last few ids, giving exact score ties for the
/// lower-id-first rule.
fn fixture(n_pooled: usize, n_buckets: usize, dim: usize, seed: u64, duplicates: usize) -> Fixture {
    let centres = fill(n_buckets * dim, seed, 1.0);
    let noise = fill(n_pooled * dim, seed + 1, 0.3);
    let mut labels = vec![0u32; n_pooled];
    let mut pooled = vec![0.0f32; n_pooled * dim];
    for (id, label) in labels.iter_mut().enumerate() {
        // Ragged: a skewed hash so buckets range from empty-ish to large.
        let hashed = (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17);
        let bucket = ((hashed % (n_buckets as u64 * 3)) as usize).min(n_buckets * 3 - 1) % n_buckets;
        *label = bucket as u32;
        for d in 0..dim {
            pooled[id * dim + d] = centres[bucket * dim + d] + noise[id * dim + d];
        }
    }
    for copy in 0..duplicates {
        let id = n_pooled - 1 - copy;
        let (head, tail) = pooled.split_at_mut(id * dim);
        tail[..dim].copy_from_slice(&head[..dim]);
        labels[id] = labels[0];
    }
    let mut cache = BucketCache::default();
    build_bucket_cache_into(&pooled, dim, &labels, n_buckets, &mut cache).expect("build cache");
    Fixture { cache, pooled }
}

/// Searches every query on both arms and requires identical verdicts.
/// Returns (shortlist-path queries, fallback-path queries).
fn check(
    search: &MetalLsaSearch,
    fixture: &Fixture,
    queries: &[f32],
    theta: f32,
    config: &LsaBucketConfig,
    label: &str,
) -> (usize, usize) {
    let dim = fixture.cache.dim;
    let index = search.upload_index(&fixture.cache, &fixture.pooled).expect("upload");
    let gpu = search.search(&index, queries, theta, config).expect("gpu search");
    let mut scratch = SearchScratch::default();
    let mut cpu_ids = vec![0u32; config.top_k];
    let mut paths = (0usize, 0usize);
    for (query, row) in queries.chunks_exact(dim).enumerate() {
        let cpu = search_pooled_into(row, &fixture.pooled, &fixture.cache, theta, config, &mut scratch, &mut cpu_ids)
            .expect("cpu search");
        let meta = gpu.meta[query];
        assert_eq!(meta.fallback == 1, cpu.fallback_full_scan, "{label} query {query}: fallback");
        assert_eq!(meta.n_selected as usize, cpu.n_selected, "{label} query {query}: n_selected");
        assert_eq!(gpu.ids_of(query), &cpu_ids[..cpu.n_selected], "{label} query {query}: ids");
        if cpu.fallback_full_scan {
            paths.1 += 1;
        } else {
            paths.0 += 1;
        }
    }
    println!("P627_LSA_G1 {label} queries={} shortlist={} fallback={}", queries.len() / dim, paths.0, paths.1);
    paths
}

fn calibrated(fixture: &Fixture, config: &LsaBucketConfig, seed: u64) -> f32 {
    let dim = fixture.cache.dim;
    let sample = fill(config.calib_samples * dim, seed, 1.0);
    let rows: Vec<&[f32]> = sample.chunks_exact(dim).collect();
    calibrate_theta(&rows, &fixture.cache, config).expect("calibrate")
}

#[test]
#[ignore = "needs a Metal device"]
fn matches_the_oracle_on_both_paths() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    // θ from the oracle's own calibration; with ordinal 24 most queries
    // shortlist ≥ top_k members, the rest fall back — both paths run.
    let fixture = fixture(4096, 512, 64, 11, 6);
    let config = LsaBucketConfig {
        top_k: 64,
        theta_ordinal: 24,
        ..LsaBucketConfig::default()
    };
    let theta = calibrated(&fixture, &config, 12);
    let queries = fill(256 * 64, 13, 1.0);
    let (shortlist, fallback) = check(&search, &fixture, &queries, theta, &config, "calibrated");
    assert!(shortlist > 0 && fallback > 0, "fixture must exercise both paths");
}

#[test]
#[ignore = "needs a Metal device"]
fn forced_fallback_and_large_top_k() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    // θ above any score: every query scans every bucket, the radix select
    // runs over all 4096 candidates at top_k 2048 (the kernel maximum).
    let fixture = fixture(4096, 512, 48, 21, 4);
    let config = LsaBucketConfig {
        top_k: 2048,
        ..LsaBucketConfig::default()
    };
    let queries = fill(32 * 48, 23, 1.0);
    let (_, fallback) = check(&search, &fixture, &queries, 1e9, &config, "fallback-k2048");
    assert_eq!(fallback, 32);
}

#[test]
#[ignore = "needs a Metal device"]
fn top_k_above_the_pool_selects_everything() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    // 100 keys, top_k 256: no radix select, n_selected = 100, sorted.
    let fixture = fixture(100, 16, 32, 31, 3);
    let config = LsaBucketConfig {
        top_k: 256,
        ..LsaBucketConfig::default()
    };
    let queries = fill(8 * 32, 33, 1.0);
    check(&search, &fixture, &queries, 0.0, &config, "k-above-pool");
}

#[test]
#[ignore = "needs a Metal device"]
fn odd_shapes_and_a_partial_query_block() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    // dim 17, 300 buckets (a partial 256-bucket block), 13 queries (a
    // partial 8-query block), top_k 100.
    let fixture = fixture(2500, 300, 17, 41, 5);
    let config = LsaBucketConfig {
        top_k: 100,
        theta_ordinal: 32,
        ..LsaBucketConfig::default()
    };
    let theta = calibrated(&fixture, &config, 42);
    let queries = fill(13 * 17, 43, 1.0);
    check(&search, &fixture, &queries, theta, &config, "odd-shapes");
}

#[test]
#[ignore = "needs a Metal device"]
fn is_bitwise_deterministic() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    // Candidate slots are claimed with atomics, so their order varies run to
    // run; the selection must not.
    let fixture = fixture(4096, 512, 64, 51, 8);
    let config = LsaBucketConfig {
        top_k: 512,
        ..LsaBucketConfig::default()
    };
    let index = search.upload_index(&fixture.cache, &fixture.pooled).expect("upload");
    let queries = fill(64 * 64, 53, 1.0);
    let first = search.search(&index, &queries, 0.0, &config).expect("first");
    for _ in 0..4 {
        assert_eq!(search.search(&index, &queries, 0.0, &config).expect("again"), first);
    }
}

#[test]
#[ignore = "needs a Metal device"]
fn malformed_calls_are_refused() {
    let search = MetalLsaSearch::new().expect("Metal LSA search");
    let fixture = fixture(256, 32, 16, 61, 0);
    let index = search.upload_index(&fixture.cache, &fixture.pooled).expect("upload");
    let config = LsaBucketConfig::default();
    let queries = fill(2 * 16, 63, 1.0);

    let zero_k = LsaBucketConfig { top_k: 0, ..config.clone() };
    assert!(search.search(&index, &queries, 0.0, &zero_k).is_err());
    let huge_k = LsaBucketConfig { top_k: 2049, ..config.clone() };
    assert!(search.search(&index, &queries, 0.0, &huge_k).is_err());
    assert!(search.search(&index, &queries[..15], 0.0, &config).is_err());
    assert!(search.search(&index, &[], 0.0, &config).is_err());
    let mut bad_query = queries.clone();
    bad_query[3] = f32::NAN;
    assert!(search.search(&index, &bad_query, 0.0, &config).is_err());
    assert!(search.search(&index, &queries, f32::INFINITY, &config).is_err());

    assert!(search.upload_index(&fixture.cache, &fixture.pooled[1..]).is_err());
    let mut repeated = fixture.cache.clone();
    repeated.members[1] = repeated.members[0];
    assert!(search.upload_index(&repeated, &fixture.pooled).is_err());
    let mut out_of_range = fixture.cache.clone();
    out_of_range.members[0] = 256;
    assert!(search.upload_index(&out_of_range, &fixture.pooled).is_err());
    let mut torn = fixture.cache.clone();
    torn.offsets[5] = torn.offsets[6] + 1;
    assert!(search.upload_index(&torn, &fixture.pooled).is_err());
}
