//! The omni true-KV decode lane's parity gates (Issue 1330's named future
//! lane): `generate_text`'s incremental K/V step vs the frozen pre-KV
//! reference loop (a full `decode(.., true)` re-forward per pixel).
//!
//! Parity bar — never a bit claim: the incumbent recomputed every prefix row
//! at every iteration, so its own cached-row bits were recompute-path
//! dependent (a row's tile/scalar GEMM path flips as the context grows); a
//! cache freezes one bit-set per row. The gates: (a) per-step hidden deltas
//! within 1e-4 on a fixed byte history, (b) greedy pick identity end to end
//! (the committed omni golden replays through the same bar), (c) sampled
//! streams may diverge only at near-ties — the first divergent pick's top-2
//! score gap must sit below 1e-3 on BOTH engines.

use riir_infer_bytepatch::eval::KvCache;
use riir_infer_bytepatch::omni::model::{GenOptions, sample_row};
use riir_infer_bytepatch::omni::{Omni, OmniConfig};
use riir_infer_bytepatch::rng::Rng;
use riir_infer_bytepatch::{EOS, Transitions, utf8};

/// One generation driven through pub seams, recording every pick's top-2
/// score gap beside it. `kv=false` is the frozen pre-KV reference (full
/// `decode(.., true)` re-forward per pixel, verbatim loop shape);
/// `kv=true` the incremental `decode_step_row` engine. Returns the picked
/// stream per batch row + the parallel gap list.
#[allow(clippy::too_many_arguments)]
fn run_stream(
    model: &Omni,
    sv: &[u8],
    meta: &[i32],
    b: usize,
    n: usize,
    budget: usize,
    do_sample: bool,
    top_k: usize,
    seed: u64,
    kv: bool,
) -> (Vec<Vec<i32>>, Vec<f32>) {
    let l = &model.layout;
    let h = l.h;
    let opts = GenOptions::new(budget, 1.0, top_k.min(257), do_sample);
    let (memory, _src) = model.encode_source(sv, meta, b, n);
    let trans = Transitions::new();
    let mut rng = Rng::new(seed);
    let mut states = vec![0usize; b];
    let mut finished = vec![false; b];
    let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
    let mut gaps: Vec<f32> = Vec::new();
    let mut budget_left = budget;
    // engine state
    let mut previous: Vec<u8> = vec![0u8; b * 3];
    let tmax = budget / 3 + 2;
    let mut cache = KvCache {
        k: vec![vec![0.0f32; b * tmax * h]; l.dec.layers],
        v: vec![vec![0.0f32; b * tmax * h]; l.dec.layers],
        tmax,
    };
    let mut cur = vec![0u8; b * 3];
    let mut pos = 0usize;
    'outer: loop {
        let mut hrow: Vec<f32> = if kv {
            model.decode_step_row(&cur, pos, &mut cache, &memory)
        } else {
            model.decode(&previous, &memory, true).2.h_out
        };
        for c in 0..3 {
            let dense = model.score_channel(c, &hrow);
            let mut choice = vec![EOS; b];
            for i in 0..b {
                let trow = trans.row(states[i]);
                let mut masked = [f32::NEG_INFINITY; 257];
                masked.copy_from_slice(&dense[i * 257..(i + 1) * 257]);
                for (score, &next) in masked.iter_mut().zip(trow) {
                    if next < 0 {
                        *score = f32::NEG_INFINITY;
                    }
                }
                let mut legal: Vec<f32> =
                    masked.iter().copied().filter(|v| v.is_finite()).collect();
                legal.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                if legal.len() >= 2 {
                    gaps.push(legal[0] - legal[1]);
                }
                let picked = if opts.do_sample {
                    sample_row(&masked, opts.temperature, opts.top_k, true, &mut rng)
                } else {
                    riir_infer_bytepatch::kernels::argmax_row(&masked)
                };
                let picked = if finished[i] { EOS as usize } else { picked };
                choice[i] = picked as i32;
                let next = trans.next(states[i], picked);
                states[i] = if next < 0 { 0 } else { next as usize };
                if picked == EOS as usize {
                    finished[i] = true;
                }
                outputs[i].push(picked as i32);
            }
            budget_left -= 1;
            if finished.iter().all(|&f| f) || budget_left == 0 {
                break 'outer;
            }
            if c < 2 {
                let cond = if c == 0 {
                    l.cond_r_off()
                } else {
                    l.cond_g_off()
                };
                for i in 0..b {
                    let e = cond + choice[i].clamp(0, 255) as usize * h;
                    for j in 0..h {
                        hrow[i * h + j] += model.dec_p[e + j];
                    }
                }
            }
        }
        if kv {
            let last = outputs[0].len();
            for i in 0..b {
                for cch in 0..3 {
                    cur[i * 3 + cch] = outputs[i][last - 3 + cch].clamp(0, 255) as u8;
                }
            }
            pos += 1;
        } else {
            let t1 = previous.len() / 3 / b;
            let mut np = vec![0u8; (t1 + 1) * 3 * b];
            for i in 0..b {
                np[i * (t1 + 1) * 3..i * (t1 + 1) * 3 + t1 * 3]
                    .copy_from_slice(&previous[i * t1 * 3..(i + 1) * t1 * 3]);
                for cch in 0..3 {
                    np[(i * (t1 + 1) + t1) * 3 + cch] =
                        outputs[i][outputs[i].len() - 3 + cch].clamp(0, 255) as u8;
                }
            }
            previous = np;
        }
    }
    (outputs, gaps)
}

fn fixture_for(b: usize) -> (Omni, Vec<u8>, Vec<i32>, usize) {
    let cfg = OmniConfig::default();
    let mut rng = Rng::new(7);
    let model = Omni::new(cfg.clone(), &mut rng);
    let processor = riir_infer_bytepatch::processor::OmniProcessor::new(cfg);
    let texts: Vec<&str> = if b == 1 {
        vec!["The hero hid the coin."]
    } else {
        vec!["The hero hid the coin.", "a wolf saw a lamp"]
    };
    let (sv, meta, n) = processor.pack_text(&texts).unwrap();
    (model, sv, meta, n)
}

/// Greedy pick identity end to end, both batch sizes, whole-pixel and
/// mid-pixel budgets.
#[test]
fn omni_kv_matches_full_reforward_greedy() {
    for (b, budget) in [(1usize, 32usize), (2, 32), (1, 16), (2, 7)] {
        let (model, sv, meta, n) = fixture_for(b);
        let (want, _) = run_stream(&model, &sv, &meta, b, n, budget, false, 1, 99, false);
        let (got, _) = run_stream(&model, &sv, &meta, b, n, budget, false, 1, 99, true);
        assert_eq!(got, want, "greedy picks b={b} budget={budget}");
        // the real entry point agrees with the reference loop's strings
        let want_s = reference_generate_strings(
            &model,
            &sv,
            &meta,
            b,
            n,
            Some(budget),
            false,
            1.0,
            1,
            &mut Rng::new(99),
        );
        let got_s = model.generate_text(
            &sv,
            &meta,
            b,
            n,
            Some(budget),
            false,
            1.0,
            1,
            &mut Rng::new(99),
        );
        assert_eq!(got_s, want_s, "greedy strings b={b} budget={budget}");
    }
}

/// Sampled streams may diverge only at near-ties: at the FIRST divergent
/// pick, both engines' top-2 score gaps sit below 1e-3.
#[test]
fn omni_kv_sampled_diverges_only_at_near_ties() {
    for seed in [3u64, 17] {
        for b in [1usize, 2] {
            let (model, sv, meta, n) = fixture_for(b);
            let (want, want_gaps) = run_stream(&model, &sv, &meta, b, n, 32, true, 12, seed, false);
            let (got, got_gaps) = run_stream(&model, &sv, &meta, b, n, 32, true, 12, seed, true);
            let flat_w: Vec<i32> = want.iter().flatten().copied().collect();
            let flat_g: Vec<i32> = got.iter().flatten().copied().collect();
            let first = flat_w.iter().zip(&flat_g).position(|(a, c)| a != c);
            if let Some(idx) = first {
                println!(
                    "seed={seed} b={b}: first divergence at pick {idx} (ref {} kv {}), ref gap {:.2e} kv gap {:.2e}",
                    flat_w[idx], flat_g[idx], want_gaps[idx], got_gaps[idx]
                );
                assert!(
                    want_gaps[idx] < 1e-3 && got_gaps[idx] < 1e-3,
                    "sampled divergence at a non-near-tie step: gaps {:.3e}/{:.3e}",
                    want_gaps[idx],
                    got_gaps[idx]
                );
            } else {
                println!(
                    "seed={seed} b={b}: streams identical ({} picks)",
                    flat_w.len()
                );
            }
        }
    }
}

/// The incremental step's hidden rows agree with the reference's within
/// 1e-4 at every position of a fixed deterministic byte history (arithmetic
/// isolation — no model picks in the loop).
#[test]
fn omni_kv_step_hidden_within_1e4() {
    let (model, sv, meta, n) = fixture_for(2);
    let b = 2usize;
    let budget = 48;
    let (memory, _src) = model.encode_source(&sv, &meta, b, n);
    let l = &model.layout;
    let h = l.h;
    let tmax = budget / 3 + 2;
    let mut cache = KvCache {
        k: vec![vec![0.0f32; b * tmax * h]; l.dec.layers],
        v: vec![vec![0.0f32; b * tmax * h]; l.dec.layers],
        tmax,
    };
    let mut previous: Vec<u8> = vec![0u8; b * 3];
    let mut cur = vec![0u8; b * 3];
    for pos in 0..12usize {
        // derive cur = the last context row per batch row
        let t1 = previous.len() / 3 / b;
        for i in 0..b {
            cur[i * 3..i * 3 + 3]
                .copy_from_slice(&previous[(i * t1 + t1 - 1) * 3..(i * t1 + t1) * 3]);
        }
        let got = model.decode_step_row(&cur, pos, &mut cache, &memory);
        let (_blocks, _xf, cross) = model.decode(&previous, &memory, true);
        let want = cross.h_out;
        let dmax = got
            .iter()
            .zip(&want)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        println!("pos={pos}: max hidden delta {dmax:.3e}");
        assert!(dmax < 1e-4, "pos={pos}: hidden delta {dmax}");
        // append a deterministic pixel to every row
        let t1n = t1 + 1;
        let mut np = vec![0u8; t1n * 3 * b];
        for i in 0..b {
            np[i * t1n * 3..i * t1n * 3 + t1 * 3]
                .copy_from_slice(&previous[i * t1 * 3..(i + 1) * t1 * 3]);
            for cch in 0..3 {
                np[(i * t1n + t1) * 3 + cch] = ((pos * 7 + i * 3 + cch) % 251) as u8;
            }
        }
        previous = np;
    }
}

/// The frozen pre-KV reference loop (verbatim shape from the pre-rewrite
/// `generate_impl`), returning the decoded strings — the end-to-end identity
/// bar for the real entry point.
#[allow(clippy::too_many_arguments)]
fn reference_generate_strings(
    model: &Omni,
    sv: &[u8],
    meta: &[i32],
    b: usize,
    n: usize,
    max_new_bytes: Option<usize>,
    do_sample: bool,
    temperature: f32,
    top_k: usize,
    rng: &mut Rng,
) -> Vec<String> {
    let l = &model.layout;
    let limit = 3 * l.cfg.max_position_embeddings;
    let budget = max_new_bytes.unwrap_or_else(|| limit.min(128));
    let opts = GenOptions::new(budget, temperature, top_k.min(257), do_sample);
    if budget == 0 {
        return vec![String::new(); b];
    }
    let (memory, _src) = model.encode_source(sv, meta, b, n);
    let trans = Transitions::new();
    let mut states = vec![0usize; b];
    let mut finished = vec![false; b];
    let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
    let mut previous: Vec<u8> = vec![0u8; b * 3];
    let mut budget_left = budget;
    'outer: loop {
        let (_blocks, _xf, cross) = model.decode(&previous, &memory, true);
        let mut hrow: Vec<f32> = cross.h_out.clone();
        for c in 0..3 {
            let dense = model.score_channel(c, &hrow);
            let mut choice = vec![EOS; b];
            for i in 0..b {
                let trow = trans.row(states[i]);
                let mut masked = [f32::NEG_INFINITY; 257];
                masked.copy_from_slice(&dense[i * 257..(i + 1) * 257]);
                for (score, &next) in masked.iter_mut().zip(trow) {
                    if next < 0 {
                        *score = f32::NEG_INFINITY;
                    }
                }
                let picked = if opts.do_sample {
                    sample_row(&masked, opts.temperature, opts.top_k, true, rng)
                } else {
                    riir_infer_bytepatch::kernels::argmax_row(&masked)
                };
                let picked = if finished[i] { EOS as usize } else { picked };
                choice[i] = picked as i32;
                let next = trans.next(states[i], picked);
                states[i] = if next < 0 { 0 } else { next as usize };
                if picked == EOS as usize {
                    finished[i] = true;
                }
                outputs[i].push(picked as i32);
            }
            budget_left -= 1;
            if finished.iter().all(|&f| f) || budget_left == 0 {
                break 'outer;
            }
            if c < 2 {
                let cond = if c == 0 {
                    l.cond_r_off()
                } else {
                    l.cond_g_off()
                };
                let h = l.h;
                for i in 0..b {
                    let e = cond + choice[i].clamp(0, 255) as usize * h;
                    for j in 0..h {
                        hrow[i * h + j] += model.dec_p[e + j];
                    }
                }
            }
        }
        let t1 = previous.len() / 3 / b;
        let mut np = vec![0u8; (t1 + 1) * 3 * b];
        for i in 0..b {
            np[i * (t1 + 1) * 3..i * (t1 + 1) * 3 + t1 * 3]
                .copy_from_slice(&previous[i * t1 * 3..(i + 1) * t1 * 3]);
            for cch in 0..3 {
                np[(i * (t1 + 1) + t1) * 3 + cch] =
                    outputs[i][outputs[i].len() - 3 + cch].clamp(0, 255) as u8;
            }
        }
        previous = np;
    }
    outputs
        .iter()
        .map(|row| {
            let end = row.iter().position(|&v| v == EOS).unwrap_or(row.len());
            let bytes: Vec<u8> = row[..end].iter().map(|&v| v as u8).collect();
            utf8::decode_stream(&bytes)
        })
        .collect()
}
