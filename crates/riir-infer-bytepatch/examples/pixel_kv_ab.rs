//! The pixel-LM true-KV arm's A/B cell (Issue 1330, Rgb unit): the
//! incremental K/V draw chain (`generate_pixels`) vs the frozen pre-KV
//! full-re-encode reference, per-draw walls within the position window +
//! the end-to-end generation, string identity asserted per pair.
//!
//! Run (release; quote scripts/bench_preflight.sh PROVENANCE beside it):
//!   cargo run --release -p riir-infer-bytepatch \
//!     --example pixel_kv_ab -- --pixels 48 --pairs 3
use riir_infer_bytepatch::gemm::gemm_nt;
use riir_infer_bytepatch::kernels::bias_rows;
use riir_infer_bytepatch::layout::{Kind, Layout};
use riir_infer_bytepatch::omni::model::{GenOptions, PixelModel, sample_row};
use riir_infer_bytepatch::rng::Rng;
use std::time::Instant;

const MAX_POS: usize = 64;

fn head_row(model: &PixelModel, c: usize, x: &[f32]) -> Vec<f32> {
    let h = model.layout.h;
    let head_base = 5 + model.layout.layers * 12;
    let hwi = model.layout.off(head_base + c * 2);
    let hbi = model.layout.off(head_base + c * 2 + 1);
    let mut lg = vec![0.0f32; 256];
    gemm_nt(x, &model.params[hwi..hwi + 256 * h], 1, h, 256, &mut lg, 1);
    bias_rows(&mut lg, 256, &model.params[hbi..hbi + 256]);
    lg
}

/// The frozen pre-KV reference: a full `encode_pixels` re-encode per draw.
fn reference_generate(
    model: &PixelModel,
    prompt: &[u8],
    steps: usize,
    rng: &mut Rng,
) -> Vec<u8> {
    let opts = GenOptions::new(steps, 1.0, 12, false);
    let h = model.layout.h;
    let mut out = prompt.to_vec();
    for _ in 0..opts.max_new_pixels {
        let t = out.len() / 3;
        let t_keep = t.min(MAX_POS);
        let ctx = &out[(t - t_keep) * 3..];
        let mut x3 = vec![0.0f32; t_keep * 3];
        for (i, &b) in ctx.iter().enumerate() {
            x3[i] = b as f32 / 127.5 - 1.0;
        }
        let xn = model
            .layout
            .encode_pixels(&model.params, &x3, t_keep, riir_infer_bytepatch::threads());
        let hlast = xn[(t_keep - 1) * h..t_keep * h].to_vec();
        let lg = head_row(model, 0, &hlast);
        let r = sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng);
        let mut hh = hlast.clone();
        let er = model.layout.off(5 + model.layout.layers * 12 + 6);
        for (hh_j, p_j) in hh.iter_mut().zip(&model.params[er + r * h..er + (r + 1) * h]) {
            *hh_j += *p_j;
        }
        let lg = head_row(model, 1, &hh);
        let g = sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng);
        let eg = model.layout.off(5 + model.layout.layers * 12 + 7);
        for (hh_j, p_j) in hh.iter_mut().zip(&model.params[eg + g * h..eg + (g + 1) * h]) {
            *hh_j += *p_j;
        }
        let lg = head_row(model, 2, &hh);
        let b = sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng);
        out.extend_from_slice(&[r as u8, g as u8, b as u8]);
    }
    out
}

fn flag(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let pixels: usize = flag("--pixels").and_then(|v| v.parse().ok()).unwrap_or(48);
    let pairs: usize = flag("--pairs").and_then(|v| v.parse().ok()).unwrap_or(3);
    let layout = Layout::with_layers(Kind::Rgb, 0, 384, MAX_POS, 4, 384, false);
    let mut rng = Rng::new(7);
    let model = PixelModel::new(layout, &mut rng);
    let prompt_px = 4usize;
    let prompt: Vec<u8> = (0..prompt_px * 3).map(|i| (i * 37 % 251) as u8).collect();
    let in_window = pixels.min(MAX_POS - prompt_px);
    println!(
        "pixel LM h={} layers={} max_pos={MAX_POS} · prompt {prompt_px}px · generated {pixels}px ({} in-window)",
        model.layout.h,
        model.layout.layers,
        in_window
    );

    // correctness once
    let a = reference_generate(&model, &prompt, pixels, &mut Rng::new(5));
    let c = model.generate_pixels(
        &prompt,
        &GenOptions::new(pixels, 1.0, 12, false),
        &mut Rng::new(5),
    );
    assert_eq!(a, c, "string identity");

    let mut ref_us: Vec<f64> = Vec::new();
    let mut kv_us: Vec<f64> = Vec::new();
    for pair in 0..pairs {
        let t0 = Instant::now();
        let s = reference_generate(&model, &prompt, pixels, &mut Rng::new(5));
        let d_ref = t0.elapsed().as_secs_f64() * 1e6;
        let t1 = Instant::now();
        let c = model.generate_pixels(
            &prompt,
            &GenOptions::new(pixels, 1.0, 12, false),
            &mut Rng::new(5),
        );
        let d_kv = t1.elapsed().as_secs_f64() * 1e6;
        assert_eq!(s, c, "pair {pair}: string identity");
        ref_us.push(d_ref);
        kv_us.push(d_kv);
        println!(
            "pair {pair}: ref {d_ref:.0} us · kv {d_kv:.0} us · ratio {:#.3}",
            d_kv / d_ref
        );
    }
    ref_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
    kv_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let rmed = ref_us[ref_us.len() / 2];
    let kmed = kv_us[kv_us.len() / 2];
    println!(
        "PIXELS={pixels} MAX_POS={MAX_POS} PAIRS={pairs} · ref_median {rmed:.0} us · kv_median {kmed:.0} us · speedup {:#.2}x · per_draw kv {:#.1} us",
        rmed / kmed,
        kmed / pixels as f64
    );
}
