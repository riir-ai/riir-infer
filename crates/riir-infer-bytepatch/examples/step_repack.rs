//! Issue 1334 T0. Per-call timings for the batch-one shapes in Cpd::step_generate
//! and Mega::forward_cached. The replay isolates the GEMMs from the rest of each step.
//! Run on Apple Silicon with cargo run --release -p riir-infer-bytepatch --example step_repack.
use riir_infer_bytepatch::{
    cpd::{CPD_CLASSES, CpdConfig},
    gemm::{PackedNt16, gemm_nt, gemm_nt_packed},
    megabyte::{MEGA_CLASSES, MegaConfig},
};
use std::{hint::black_box, time::Instant};

const PAIRS: usize = 15;
const CALLS: usize = 128;

fn sample(mut call: impl FnMut()) -> f64 {
    let start = Instant::now();
    for _ in 0..CALLS {
        call();
    }
    let dt = start.elapsed().as_nanos();
    assert!(dt > 0);
    dt as f64 / CALLS as f64
}

fn median(mut values: [f64; PAIRS]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[PAIRS / 2]
}

// calls per patch and unique matrices are distinct: CPD reuses each block
// across two advance widths and Mega uses each qkv twice.
fn measure(site: &str, m: usize, k: usize, n: usize, calls: usize, matrices: usize) {
    let data = |len| {
        (0..len)
            .map(|i: usize| ((17 * i + 3) % 127) as f32 / 64.0 - 1.0)
            .collect::<Vec<_>>()
    };
    let a = data(m * k);
    let w = data(k * n);
    let pack = PackedNt16::pack(&w, k, n);
    let mut result = vec![0.; m * n];
    let mut reference = result.clone();
    // par_ranges never shards these m < 64 rows.
    let th = riir_infer_bytepatch::threads();
    gemm_nt(&a, &w, m, k, n, &mut reference, th);
    gemm_nt_packed(&a, &w, &pack, m, k, n, &mut result, th);
    assert!(reference.iter().any(|x| *x != 0.0));
    assert!(
        reference
            .iter()
            .zip(&result)
            .all(|(x, y)| x.to_bits() == y.to_bits()),
        "{site}"
    );
    let mut samples = [[0.; 3]; PAIRS];
    for (round, row) in samples.iter_mut().enumerate() {
        // Rotate the plain, prepacked and pack-only batches through every slot.
        for offset in 0..3 {
            let arm = (round + offset) % 3;
            row[arm] = match arm {
                0 => sample(|| {
                    result.fill(0.);
                    gemm_nt(black_box(&a), black_box(&w), m, k, n, &mut result, th);
                    black_box(&result);
                }),
                1 => sample(|| {
                    result.fill(0.);
                    gemm_nt_packed(
                        black_box(&a),
                        black_box(&w),
                        black_box(&pack),
                        m,
                        k,
                        n,
                        &mut result,
                        th,
                    );
                    black_box(&result);
                }),
                _ => sample(|| {
                    black_box(PackedNt16::pack(black_box(&w), k, n));
                }),
            };
        }
    }
    let [plain, reused, build] = [0, 1, 2].map(|arm| samples.map(|row| row[arm]));
    let saved = median(std::array::from_fn(|i| {
        100.0 * (1.0 - reused[i] / plain[i])
    }));
    let bytes = matrices * (n / 16) * 16 * k * size_of::<f32>();
    println!(
        "{site},{m},{k},{n},{calls},{matrices},{bytes},{:.1},{:.1},{:.1},{saved:.2}",
        median(plain),
        median(reused),
        median(build)
    );
}

fn block(
    prefix: &str,
    m: usize,
    d: usize,
    ff: usize,
    layers: usize,
    qkv_calls: usize,
    matrices: usize,
) {
    for (name, k, n, calls, count) in [
        ("qkv", d, 3 * d, qkv_calls, 1),
        ("proj", d, d, 1, 1),
        ("gate_up", d, ff, 2, 2),
        ("down", ff, d, 1, 1),
    ] {
        measure(
            &format!("{prefix}.{name}"),
            m,
            k,
            n,
            layers * calls,
            matrices * count,
        );
    }
}

fn main() {
    if !cfg!(target_arch = "aarch64") || cfg!(debug_assertions) {
        panic!("requires the release aarch64 pack_nt16 implementation");
    }
    let c = CpdConfig::default();
    let g = MegaConfig::default();
    assert_eq!(c.patch_size, 3);
    println!(
        "site,m,k,n,calls_per_patch,additional_matrices,additional_bytes,plain_ns,reused_ns,pack_drop_ns,paired_saved_pct"
    );
    measure("cpd.r", 1, c.d_model, CPD_CLASSES, 1, 1);
    measure("cpd.gb", 1, c.d_dec, CPD_CLASSES, 2, 2);
    measure("cpd.slot", 1, c.d_model, c.d_dec, 3, 3);
    block("cpd.first", 2, c.d_dec, c.d_ff, c.n_layers, 1, c.n_layers);
    block("cpd.later", 1, c.d_dec, c.d_ff, c.n_layers, 1, 0);
    measure("mega.slot", g.k, g.d_model / g.k, g.d_l, 1, 1);
    block("mega.block", g.k, g.d_l, g.d_ff, g.n_layers, 2, g.n_layers);
    measure("mega.logits", g.k, g.d_l, MEGA_CLASSES, 1, 1);
}
