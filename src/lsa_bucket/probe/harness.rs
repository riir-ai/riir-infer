use super::{PoolWeight, QueryProbe};
use crate::lsa_bucket::{
    BucketCache, LsaBucketConfig, SearchScratch, build_bucket_cache_into, calibrate_theta,
    pool_keys_into, rownorm_into, search_pooled_into, ward_labels,
};

const D: usize = 16;
const KEYS: usize = 128;
const QUERIES: usize = 64;
const BUCKETS: usize = 16;
const RAW_BUDGET: usize = 16;
const K: usize = 4;

fn fixture(mut seed: u32, count: usize, axis: usize, bias: f32) -> Vec<f32> {
    let mut rows = vec![0.0; count * D];
    for row in rows.as_chunks_mut::<D>().0 {
        for value in row.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *value = (seed >> 16) as f32 / 32768.0 - 1.0;
        }
        row[axis] += bias;
    }
    rownorm_into(&mut rows, D).unwrap();
    rows
}

fn exact_top(query: &[f32], keys: &[f32], ids: impl Iterator<Item = usize>) -> [usize; K] {
    let mut scores: Vec<_> = ids
        .map(|id| {
            let row = &keys[id * D..(id + 1) * D];
            let score = query.iter().zip(row).fold(0.0f32, |s, (q, k)| s + q * k);
            assert!(score.is_finite());
            (score, id)
        })
        .collect();
    scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    std::array::from_fn(|i| scores[i].1)
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Counts {
    hits: usize,
    ranks: usize,
    fallbacks: usize,
    query_dots: usize,
}

fn evaluate(
    keys: &[f32],
    calibration: &[f32],
    held_out: &[f32],
    pooled: &[f32],
    width: usize,
) -> Counts {
    let cfg = LsaBucketConfig {
        top_k: RAW_BUDGET / width,
        theta_ordinal: 4,
        ..Default::default()
    };
    let sizes = vec![width as u32; KEYS / width];
    let part = ward_labels(pooled, &sizes, D, BUCKETS, &cfg).unwrap();
    assert_eq!(part.bucket_count, BUCKETS);
    let mut cache = BucketCache::default();
    build_bucket_cache_into(pooled, D, &part.labels, BUCKETS, &mut cache).unwrap();
    let sample: Vec<_> = calibration
        .as_chunks::<D>()
        .0
        .iter()
        .map(|q| q.as_slice())
        .collect();
    let theta = calibrate_theta(&sample, &cache, &cfg).unwrap();
    let mut scratch = SearchScratch::default();
    let mut selected = vec![0; cfg.top_k];
    let mut totals = Counts::default();
    for query in held_out.as_chunks::<D>().0 {
        let result = search_pooled_into(
            query,
            pooled,
            &cache,
            theta,
            &cfg,
            &mut scratch,
            &mut selected,
        )
        .unwrap();
        assert_eq!(result.n_selected * width, RAW_BUDGET);
        totals.fallbacks += usize::from(result.fallback_full_scan);
        // The unpooled search already scores each candidate exactly.
        let actual = if width == 1 {
            std::array::from_fn(|i| selected[i] as usize)
        } else {
            totals.query_dots += RAW_BUDGET;
            let expanded = selected.iter().flat_map(|&id| {
                let start = id as usize * width;
                start..start + width
            });
            exact_top(query, keys, expanded)
        };
        totals.query_dots += BUCKETS + scratch.packed.len();
        let truth = exact_top(query, keys, 0..KEYS);
        totals.hits += actual.iter().filter(|id| truth.contains(id)).count();
        totals.ranks += actual
            .iter()
            .zip(truth)
            .filter(|(id, target)| **id == *target)
            .count();
    }
    assert!(totals.query_dots >= QUERIES * BUCKETS);
    assert!(totals.ranks <= totals.hits && totals.hits <= QUERIES * K);
    totals
}

#[test]
fn held_out_pooling_recall() {
    let keys = fixture(1354, KEYS, 0, 0.0);
    let calibration = fixture(627, QUERIES, 0, 2.0);
    let probe = QueryProbe::calibrate(&calibration, D).unwrap();
    let sizes = [4; KEYS / 4];
    let mut sum = vec![0.0; sizes.len() * D];
    pool_keys_into(&keys, &sizes, D, &mut sum).unwrap();
    let weighted = |weight| {
        let mut out = vec![0.0; sum.len()];
        probe.pool_into(&keys, &sizes, weight, &mut out).unwrap();
        out
    };
    let sigmoid = weighted(PoolWeight::Sigmoid);
    let paper = weighted(PoolWeight::Paper);
    for (family, axis, bias) in [
        ("aligned", 0, 2.0),
        ("orthogonal", 1, 2.0),
        ("reversed", 0, -2.0),
    ] {
        // Matched held-out noise isolates the change of query direction.
        let held_out = fixture(941, QUERIES, axis, bias);
        let cell = |name: &str, rows: &[f32], width, probe_rows| {
            let counts = evaluate(&keys, &calibration, &held_out, rows, width);
            // Build counts are inputs to Ward and logical dots for weighting
            // and theta. Ward merge work and exponential costs are excluded.
            eprintln!(
                "{family} {name} {counts:?} denominator={} ward_rows={} probe_rows={probe_rows} theta_dots={}",
                QUERIES * K,
                KEYS / width,
                QUERIES * BUCKETS
            );
            counts
        };
        let floor = cell("unpooled", &keys, 1, 0);
        let control = cell("sum", &sum, 4, 0);
        for (name, rows) in [("sigmoid", &sigmoid), ("paper", &paper)] {
            let arm = cell(name, rows, 4, KEYS);
            let pass = arm.hits > control.hits
                && arm.hits * 10 + QUERIES * K >= floor.hits * 10
                && arm.ranks * 10 + QUERIES * K >= floor.ranks * 10
                && arm.hits * control.query_dots > control.hits * arm.query_dots;
            eprintln!("{family} {name} synthetic_screen={pass}");
        }
    }
}
