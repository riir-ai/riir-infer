//! The pixel-LM true-KV arm's parity gates (Issue 1330's lane, Rgb unit):
//! `generate_pixels` / `generate_text`'s incremental K/V draw vs the frozen
//! pre-KV loop (a full `encode_pixels` re-forward per draw, rebuilt here
//! from the pub pieces — the incumbent draw path verbatim).
//!
//! Same bar as the omni half — never a bit claim (the incumbent recomputed
//! every prefix row per draw, so its cached-row bits were recompute-path
//! dependent): (a) per-draw hidden deltas within 1e-4, walked through the
//! window edge and across slides, (b) greedy byte identity for both entry
//! points, (c) sampled divergence only at near-ties (the first divergent
//! pick's reference top-2 gap below 1e-3).

use riir_infer_bytepatch::eval::KvCache;
use riir_infer_bytepatch::gemm::gemm_nt;
use riir_infer_bytepatch::kernels::bias_rows;
use riir_infer_bytepatch::layout::{Kind, Layout};
use riir_infer_bytepatch::omni::model::{GenOptions, PixelModel, sample_row};
use riir_infer_bytepatch::rng::Rng;

const MAX_POS: usize = 12;

fn fixture() -> PixelModel {
    let layout = Layout::with_layers(Kind::Rgb, 0, 96, MAX_POS, 2, 48, false);
    let mut rng = Rng::new(9);
    PixelModel::new(layout, &mut rng)
}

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

/// The incumbent draw chain (the pre-KV `draw_pixel` head phase over a full
/// `encode_pixels`), recording each pick's top-2 legal-score gap beside it.
/// `known` carries the already-determined leading channels (text remainder).
#[allow(clippy::too_many_arguments)]
fn reference_draw(
    model: &PixelModel,
    context_bytes: &[u8],
    opts: &GenOptions,
    rng: &mut Rng,
    known: &[u8],
    gaps: &mut Vec<f32>,
) -> [u8; 3] {
    let h = model.layout.h;
    let t = context_bytes.len() / 3;
    let t_keep = t.min(MAX_POS);
    let ctx = &context_bytes[(t - t_keep) * 3..];
    let mut x3 = vec![0.0f32; t_keep * 3];
    for (i, &b) in ctx.iter().enumerate() {
        x3[i] = b as f32 / 127.5 - 1.0;
    }
    let xn =
        model
            .layout
            .encode_pixels(&model.params, &x3, t_keep, riir_infer_bytepatch::threads());
    let hlast = &xn[(t_keep - 1) * h..t_keep * h];
    let k = known.len();
    let r = if k > 0 {
        known[0] as usize
    } else {
        let lg = head_row(model, 0, hlast);
        gaps.push(top2_gap(&lg));
        sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
    };
    let mut hh = hlast.to_vec();
    let er = model.layout.off(5 + model.layout.layers * 12 + 6);
    for (hh_j, p_j) in hh
        .iter_mut()
        .zip(&model.params[er + r * h..er + (r + 1) * h])
    {
        *hh_j += *p_j;
    }
    let g = if k >= 2 {
        known[1] as usize
    } else {
        let lg = head_row(model, 1, &hh);
        gaps.push(top2_gap(&lg));
        sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
    };
    let eg = model.layout.off(5 + model.layout.layers * 12 + 7);
    for (hh_j, p_j) in hh
        .iter_mut()
        .zip(&model.params[eg + g * h..eg + (g + 1) * h])
    {
        *hh_j += *p_j;
    }
    let b = {
        let lg = head_row(model, 2, &hh);
        gaps.push(top2_gap(&lg));
        sample_row(&lg, opts.temperature, opts.top_k, opts.do_sample, rng)
    };
    [r as u8, g as u8, b as u8]
}

fn top2_gap(lg: &[f32]) -> f32 {
    let mut v = lg.to_vec();
    v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
    v[0] - v[1]
}

/// The frozen pre-KV `generate_pixels` (full re-encode per draw). ONE rng
/// through the whole run — the real entry point's contract.
fn reference_pixels(
    model: &PixelModel,
    prompt: &[u8],
    steps: usize,
    do_sample: bool,
    rng: &mut Rng,
) -> (Vec<u8>, Vec<f32>) {
    let opts = GenOptions::new(steps, 1.0, 12, do_sample);
    let mut out = prompt.to_vec();
    let mut gaps = Vec::new();
    for _ in 0..opts.max_new_pixels {
        let px = reference_draw(model, &out, &opts, rng, &[], &mut gaps);
        out.extend_from_slice(&px);
    }
    (out, gaps)
}

fn prompt_bytes(n_px: usize) -> Vec<u8> {
    (0..n_px * 3).map(|i| (i * 37 % 251) as u8).collect()
}

/// Greedy byte identity for `generate_pixels`: within the window, at the
/// window edge, and across slides.
#[test]
fn pixel_kv_matches_full_reencode_greedy() {
    let model = fixture();
    for (prompt_px, new_px) in [(1usize, 4usize), (2, 10), (3, 9), (2, 14), (1, 20)] {
        let prompt = prompt_bytes(prompt_px);
        let want = reference_pixels(&model, &prompt, new_px, false, &mut Rng::new(5)).0;
        let got = model.generate_pixels(
            &prompt,
            &GenOptions::new(new_px, 1.0, 12, false),
            &mut Rng::new(5),
        );
        assert_eq!(
            got, want,
            "greedy pixels prompt={prompt_px} new={new_px} (window {MAX_POS})"
        );
    }
}

/// The text entry point (partial-pixel remainder + the trim path).
#[test]
fn pixel_kv_text_matches_reference() {
    let model = fixture();
    let prompt = "The hero hid the coin".to_string();
    let opts = GenOptions::new(6, 1.0, 12, true);
    let raw = prompt.as_bytes();
    let split = raw.len() / 3 * 3;
    let remainder = raw.len() - split;
    let mut context: Vec<u8> = if split == 0 {
        vec![0, 0, 0]
    } else {
        raw[..split].to_vec()
    };
    let known: Vec<u8> = raw[split..].to_vec();
    let mut generated: Vec<u8> = Vec::new();
    let steps_total = opts.max_new_pixels + usize::from(remainder > 0);
    let mut rng = Rng::new(11);
    for step in 0..steps_total {
        let px = reference_draw(
            &model,
            &context,
            &opts,
            &mut rng,
            if step == 0 && remainder > 0 {
                &known
            } else {
                &[]
            },
            &mut Vec::new(),
        );
        generated.extend_from_slice(&px);
        context.extend_from_slice(&px);
    }
    let cont = &generated[remainder..remainder + 3 * opts.max_new_pixels];
    let mut tail = cont.to_vec();
    let end = tail.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
    tail.truncate(end);
    let want = format!("{prompt}{}", String::from_utf8_lossy(&tail));
    let text_got = model.generate_text(
        &prompt,
        &GenOptions::new(6, 1.0, 12, true),
        &mut Rng::new(11),
        true,
    );
    assert_eq!(text_got, want, "text entry point identity");
}

/// Sampled streams diverge only at near-ties: at the FIRST divergent byte,
/// the reference's top-2 gap for that pick sits below 1e-3.
#[test]
fn pixel_kv_sampled_diverges_only_at_near_ties() {
    for seed in [3u64, 17] {
        let model = fixture();
        let prompt = prompt_bytes(2);
        // reference chain with the gap census (ONE rng — the entry point's
        // contract)
        let opts = GenOptions::new(9, 1.0, 12, true);
        let mut out = prompt.clone();
        let mut gaps = Vec::new();
        let mut rng = Rng::new(seed);
        for _ in 0..opts.max_new_pixels {
            let px = reference_draw(&model, &out, &opts, &mut rng, &[], &mut gaps);
            out.extend_from_slice(&px);
        }
        // the kv arm through the real entry point (same seed)
        let got = model.generate_pixels(
            &prompt,
            &GenOptions::new(9, 1.0, 12, true),
            &mut Rng::new(seed),
        );
        let first = out.iter().zip(&got).position(|(a, b)| a != b);
        match first {
            None => println!("seed={seed}: sampled streams identical"),
            Some(idx) => {
                let gap = gaps
                    .get(idx)
                    .copied()
                    .expect("gap census parallel to picks");
                println!(
                    "seed={seed}: first divergent byte at {idx} (ref {} kv {}), ref gap {gap:.2e}",
                    out[idx], got[idx]
                );
                assert!(
                    gap < 1e-3,
                    "sampled divergence at a non-near-tie pick: gap {gap}"
                );
            }
        }
    }
}

/// Per-draw hidden deltas within 1e-4, walked through the window edge and
/// across slides (max_pos 12, history 16 pixels — the last draws exercise
/// the slide fallback, which is the incumbent's own encode: exact there).
#[test]
fn pixel_kv_step_hidden_within_1e4() {
    let model = fixture();
    let history: Vec<u8> = (0..48).map(|i| (i * 53 % 251) as u8).collect();
    let mut st: Option<(KvCache, usize)> = None;
    for t in 1..=16usize {
        let ctx = &history[..t * 3];
        // reference hidden row (the incumbent's full re-encode)
        let t_keep = t.min(MAX_POS);
        let w = &ctx[(t - t_keep) * 3..];
        let mut x3 = vec![0.0f32; t_keep * 3];
        for (i, &b) in w.iter().enumerate() {
            x3[i] = b as f32 / 127.5 - 1.0;
        }
        let xn =
            model
                .layout
                .encode_pixels(&model.params, &x3, t_keep, riir_infer_bytepatch::threads());
        let want = &xn[(t_keep - 1) * model.layout.h..t_keep * model.layout.h];
        // kv arm
        let got = model.draw_hidden_kv(ctx, &mut st);
        let dmax = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("t={t}: max hidden delta {dmax:.3e}");
        assert!(dmax < 1e-4, "t={t}: hidden delta {dmax}");
    }
}
