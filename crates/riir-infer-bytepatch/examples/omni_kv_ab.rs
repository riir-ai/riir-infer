//! The omni true-KV decode lane's A/B cell (Issue 1330): the incremental
//! K/V generation (`generate_text`) vs the frozen pre-KV reference loop (a
//! full `decode(.., true)` re-forward per pixel), interleaved pairs, string
//! identity asserted per pair.
//!
//! Run (release; quote scripts/bench_preflight.sh PROVENANCE beside it):
//!   cargo run --release -p riir-infer-bytepatch \
//!     --example omni_kv_ab -- --pixels 64 --pairs 3
use riir_infer_bytepatch::omni::model::{GenOptions, sample_row};
use riir_infer_bytepatch::omni::{Omni, OmniConfig};
use riir_infer_bytepatch::rng::Rng;
use riir_infer_bytepatch::{EOS, Transitions, utf8};
use std::time::Instant;

/// The frozen pre-KV reference loop (the pre-rewrite `generate_impl` body,
/// encode hoisted out): a full decoder re-forward per pixel. The comparator
/// arm — its wall is the number the K/V engine is judged against.
#[allow(clippy::too_many_arguments)]
fn reference_generate(
    model: &Omni,
    memory: &riir_infer_bytepatch::omni::Memory,
    b: usize,
    budget: usize,
    rng: &mut Rng,
) -> Vec<String> {
    let l = &model.layout;
    let opts = GenOptions::new(budget, 1.0, 1, false);
    let trans = Transitions::new();
    let mut states = vec![0usize; b];
    let mut finished = vec![false; b];
    let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
    let mut previous: Vec<u8> = vec![0u8; b * 3];
    let mut budget_left = budget;
    'outer: loop {
        let (_blocks, _xf, cross) = model.decode(&previous, memory, true);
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
                    for (hj, pj) in hrow[i * h..i * h + h]
                        .iter_mut()
                        .zip(&model.dec_p[e..e + h])
                    {
                        *hj += *pj;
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

fn flag(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter()
        .position(|x| x == name)
        .and_then(|i| a.get(i + 1).cloned())
}

fn main() {
    let pixels: usize = flag("--pixels").and_then(|v| v.parse().ok()).unwrap_or(64);
    let pairs: usize = flag("--pairs").and_then(|v| v.parse().ok()).unwrap_or(3);
    let b: usize = flag("--batch").and_then(|v| v.parse().ok()).unwrap_or(1);
    let budget = pixels * 3;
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
    println!("source patches n={n} batch={b}");
    let (memory, _src) = model.encode_source(&sv, &meta, b, n);
    let h = model.layout.h;
    let tmax = budget / 3 + 2;

    // ── CELL A: per-position decode walls over a fixed byte history. The
    // kv step attends t keys; the reference re-forwards all t rows — the
    // O(t) vs O(t^2) shape, isolated from the EOS-terminated stream.
    println!("── cell A: per-position walls (fixed history, b={b})");
    let mut prev = vec![0u8; b * 3];
    let mut cache = riir_infer_bytepatch::eval::KvCache {
        k: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        tmax,
    };
    // the decode arms' session pack (Issue 1333): built once outside the
    // per-position walls; its one-time cost is disclosed beside the cells.
    let tp = Instant::now();
    let pack = riir_infer_bytepatch::decode_pack::OmniDecodePack::build(
        &model.layout,
        &model.dec_p,
        &model.om,
    );
    println!(
        "  session pack built in {:.1} ms (paid once per decode session)",
        tp.elapsed().as_secs_f64() * 1e3
    );
    let positions = pixels.min(tmax - 1);
    let mut kv_walls: Vec<f64> = Vec::new();
    let mut ref_walls: Vec<f64> = Vec::new();
    for pos in 0..positions {
        let t1 = prev.len() / 3 / b;
        let mut cur = vec![0u8; b * 3];
        for i in 0..b {
            cur[i * 3..i * 3 + 3].copy_from_slice(&prev[(i * t1 + t1 - 1) * 3..(i * t1 + t1) * 3]);
        }
        let t0 = Instant::now();
        let got = model.decode_step_row_with(&pack, &cur, pos, &mut cache, &memory);
        let d_kv = t0.elapsed().as_secs_f64() * 1e6;
        let t1c = Instant::now();
        let (_bl, _xf, cross) = model.decode(&prev, &memory, true);
        let d_ref = t1c.elapsed().as_secs_f64() * 1e6;
        let want = cross.h_out;
        let dmax = got
            .iter()
            .zip(&want)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(dmax < 1e-4, "pos={pos}: hidden delta {dmax}");
        kv_walls.push(d_kv);
        ref_walls.push(d_ref);
        println!(
            "  pos {pos:3}: kv {d_kv:8.0} us · ref {d_ref:8.0} us · ratio {:#.3}",
            d_kv / d_ref
        );
        // append a deterministic pixel per row
        let t1n = t1 + 1;
        let mut np = vec![0u8; t1n * 3 * b];
        for i in 0..b {
            np[i * t1n * 3..i * t1n * 3 + t1 * 3]
                .copy_from_slice(&prev[i * t1 * 3..(i + 1) * t1 * 3]);
            for cch in 0..3 {
                np[(i * t1n + t1) * 3 + cch] = ((pos * 7 + i * 3 + cch) % 251) as u8;
            }
        }
        prev = np;
    }
    let kv_sum: f64 = kv_walls.iter().sum();
    let ref_sum: f64 = ref_walls.iter().sum();
    let last_ratio = ref_walls[ref_walls.len() - 1] / kv_walls[kv_walls.len() - 1];
    println!(
        "CELL A · sum {positions} positions: ref {ref_sum:.0} us · kv {kv_sum:.0} us · speedup {:#.2}x · last-position ratio {last_ratio:#.2}x",
        ref_sum / kv_sum
    );

    // ── CELL B: the real generation (EOS-terminated — the actual length is
    // the model's own; the shared encode stays outside the walls).
    println!("── cell B: generation (EOS-terminated, greedy)");
    let a = reference_generate(&model, &memory, b, budget, &mut Rng::new(99));
    let c = model.generate_text(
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
    assert_eq!(a, c, "string identity");
    let mut ref_us: Vec<f64> = Vec::new();
    let mut kv_us: Vec<f64> = Vec::new();
    let mut gen_pixels = 0usize;
    for pair in 0..pairs {
        let t0 = Instant::now();
        let s = reference_generate(&model, &memory, b, budget, &mut Rng::new(99));
        let d_ref = t0.elapsed().as_secs_f64() * 1e6;
        let t1 = Instant::now();
        let (end, px) = kv_generate(&model, &memory, b, budget);
        let d_kv_wall = t1.elapsed().as_secs_f64() * 1e6;
        assert_eq!(s, end, "pair {pair}: decode-loop string identity");
        gen_pixels = px;
        ref_us.push(d_ref);
        kv_us.push(d_kv_wall);
        println!(
            "pair {pair}: ref {d_ref:.0} us · kv {d_kv_wall:.0} us · ratio {:#.3}",
            d_kv_wall / d_ref
        );
    }
    ref_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
    kv_us.sort_by(|x, y| x.partial_cmp(y).unwrap());
    let rmed = ref_us[ref_us.len() / 2];
    let kmed = kv_us[kv_us.len() / 2];
    println!(
        "CELL B · generated_pixels={gen_pixels} PAIRS={pairs} · ref_median {rmed:.0} us · kv_median {kmed:.0} us · speedup {:#.2}x",
        rmed / kmed
    );
}

/// `generate_text`'s own decode loop driven through the same seams (encode
/// pre-built outside the timed region), returning the wall and the actual
/// generated pixel count.
fn kv_generate(
    model: &Omni,
    memory: &riir_infer_bytepatch::omni::Memory,
    b: usize,
    budget: usize,
) -> (Vec<String>, usize) {
    let h = model.layout.h;
    let tmax = budget / 3 + 2;
    let trans = Transitions::new();
    let mut cache = riir_infer_bytepatch::eval::KvCache {
        k: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        v: vec![vec![0.0f32; b * tmax * h]; model.layout.dec.layers],
        tmax,
    };
    let mut cur = vec![0u8; b * 3];
    let mut pos = 0usize;
    let mut states = vec![0usize; b];
    let mut finished = vec![false; b];
    let mut outputs: Vec<Vec<i32>> = vec![Vec::new(); b];
    let mut budget_left = budget;
    // the decode arms' session pack (Issue 1333) — one build inside the
    // generation wall (a real session pays it once), cached steps after.
    let pack = riir_infer_bytepatch::decode_pack::OmniDecodePack::build(
        &model.layout,
        &model.dec_p,
        &model.om,
    );
    loop {
        let mut hrow = model.decode_step_row_with(&pack, &cur, pos, &mut cache, memory);
        for ch in 0..3 {
            let dense = model.score_channel_with(&pack, ch, &hrow);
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
                let picked = riir_infer_bytepatch::kernels::argmax_row(&masked);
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
                let strings = outputs_strings_from(&outputs);
                let px = outputs[0].len() / 3;
                return (strings, px);
            }
            if ch < 2 {
                let cond = if ch == 0 {
                    model.layout.cond_r_off()
                } else {
                    model.layout.cond_g_off()
                };
                for i in 0..b {
                    let e = cond + choice[i].clamp(0, 255) as usize * h;
                    for (hj, pj) in hrow[i * h..i * h + h]
                        .iter_mut()
                        .zip(&model.dec_p[e..e + h])
                    {
                        *hj += *pj;
                    }
                }
            }
        }
        let last = outputs[0].len();
        for i in 0..b {
            for cch in 0..3 {
                cur[i * 3 + cch] = outputs[i][last - 3 + cch].clamp(0, 255) as u8;
            }
        }
        pos += 1;
    }
}

fn outputs_strings_from(outputs: &[Vec<i32>]) -> Vec<String> {
    outputs
        .iter()
        .map(|row| {
            let e = row.iter().position(|&v| v == EOS).unwrap_or(row.len());
            utf8::decode_stream(&row[..e].iter().map(|&v| v as u8).collect::<Vec<u8>>())
        })
        .collect()
}
