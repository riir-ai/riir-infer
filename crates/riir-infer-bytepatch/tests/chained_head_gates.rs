//! The fused chained conditional head's gates (katgpt-rs plan 644 T9
//! scoring-scoped rescue; riir-ai Issue 1329 row 1) — the correctness half
//! of the GOAT cell, on this crate's own frozen numeric surface.
//!
//! Pre-registered bars (Bench 1006's scoring legs, re-derived at the crate):
//! 1. G1 band: fused vs staged head logits within the ROW-MAX-normalized
//!    1e-5 relative band at scoring shapes (the band spelling plan 644's
//!    battery pins — pure per-logit relative error is ill-posed at
//!    cancellation zeros), batch ≥ 4 rows;
//! 2. greedy argmax agreement on teacher-forced forwards, near-tie flips
//!    (top-2 gap < 1e-3) counted and disclosed — never silently pooled;
//! 3. the Omni `greedy_conditioning` posture: same band + same agreement bar;
//! 4. Token kinds untouched: the staged Token head is byte-identical with
//!    the fused module linked in (nothing in the Token arm reads it);
//! 5. determinism ×2: same params + input → bit-identical logits across runs
//!    AND across the THREADS postures 1/2/4 (GEMM row sharding must keep
//!    per-row results unchanged — the crate's parity posture);
//! 6. the table digest: derive → verify round-trip green; a perturbed params
//!    vector refuses (verified-adopt law).
//!
//! The fused arm is an ADDITIVE surface: the incumbent `forward` /
//! `forward_eval` / decode paths are not edited (decode stays staged —
//! Bench 1006 demoted the decode gate FINAL).

use riir_infer_bytepatch::chained_head::{
    ChainedTables, fused_chained_head, picks_greedy, picks_teacher_forced, tables_within_bound,
};
use riir_infer_bytepatch::eval::forward_eval;
use riir_infer_bytepatch::layout::{Kind, Layout};
use riir_infer_bytepatch::rng::Rng;

const BAND: f32 = 1e-5;
const NEAR_TIE: f32 = 1e-3;

fn scoring_layout(layers: usize, h: usize) -> Layout {
    Layout::with_layers(Kind::Rgb, 0, 96, 48, layers, h, false)
}

/// Seeded params + a teacher-forced input batch: b rows × t pixels, byte
/// stream normalized exactly like the eval lane (`byte/127.5 - 1.0`).
fn fixture(l: &Layout, seed: u64, b: usize, t: usize) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let mut rng = Rng::new(seed);
    let p = riir_infer_bytepatch::layout::init_params(l, &mut rng);
    let mut raw = vec![0u8; b * t * 3];
    for v in raw.iter_mut() {
        *v = rng.next_u64() as u8;
    }
    let mut x3 = vec![0.0f32; b * t * 3];
    for (i, &by) in raw.iter().enumerate() {
        x3[i] = by as f32 / 127.5 - 1.0;
    }
    (p, x3, raw)
}

/// Row-max-normalized per-logit relative deviation between two logit sets.
/// Returns (max_rel, argmax_flips, near_tie_flips).
fn band_and_agreement(
    a: &[Vec<f32>; 3],
    b: &[Vec<f32>; 3],
    m: usize,
    rsel_a: &[u8],
    gsel_a: &[u8],
    rsel_b: &[u8],
    gsel_b: &[u8],
) -> (f32, usize, usize, Vec<usize>) {
    let mut max_rel = 0.0f32;
    let mut flips = 0usize;
    let mut near_tie_flips = 0usize;
    let mut flip_rows = Vec::new();
    // per channel, per row: normalize by row-max, then band; picks compared
    // exactly (a pick flip is a finding even inside band)
    for c in 0..3usize {
        let (la, lb) = (&a[c], &b[c]);
        for row in 0..m {
            let xa = &la[row * 256..(row + 1) * 256];
            let xb = &lb[row * 256..(row + 1) * 256];
            let ma = xa
                .iter()
                .fold(f32::NEG_INFINITY, |acc, &v: &f32| acc.max(v));
            let mb = xb
                .iter()
                .fold(f32::NEG_INFINITY, |acc, &v: &f32| acc.max(v));
            let scale = ma.abs().max(mb.abs()).max(1.0);
            for i in 0..256 {
                let rel = ((xa[i] - xb[i]) / scale).abs();
                if rel > max_rel {
                    max_rel = rel;
                }
            }
            let ga = argmax_local(xa);
            let gb = argmax_local(xb);
            if ga != gb {
                flips += 1;
                flip_rows.push(c * 1_000_000 + row);
                let mut top = [f32::NEG_INFINITY; 2];
                for &v in xa {
                    if v > top[0] {
                        top[1] = top[0];
                        top[0] = v;
                    } else if v > top[1] {
                        top[1] = v;
                    }
                }
                if top[0] - top[1] < NEAR_TIE {
                    near_tie_flips += 1;
                }
            }
        }
    }
    let _ = (rsel_a, gsel_a, rsel_b, gsel_b);
    (max_rel, flips, near_tie_flips, flip_rows)
}

fn argmax_local(row: &[f32]) -> usize {
    let mut am = 0usize;
    for (i, &v) in row.iter().enumerate() {
        if v > row[am] {
            am = i;
        }
    }
    am
}

/// The staged head's logits over the same post-trunk hidden — run through
/// the incumbent `pixel::forward` and its cached `xn` + picks (the direct
/// forward records rsel/gsel in the Fwd cache; `forward_eval`'s assembled
/// cache leaves them empty). This IS the staged reference the fused arm
/// gates against — the crate's own staged spelling.
fn staged_head(
    l: &Layout,
    p: &[f32],
    x3: &[f32],
    b: usize,
    t: usize,
    th: usize,
) -> ([Vec<f32>; 3], Vec<f32>, Vec<u8>, Vec<u8>) {
    let fw = riir_infer_bytepatch::pixel::forward(l, p, x3, &[], b, t, th);
    let m = b * t;
    let rsel: Vec<u8> = fw.cache.rsel.clone();
    let gsel: Vec<u8> = fw.cache.gsel.clone();
    assert_eq!(rsel.len(), m, "staged forward records its picks");
    (fw.lg3, fw.cache.xn.clone(), rsel, gsel)
}

#[allow(clippy::too_many_arguments)] // gate helper: band + both pick vectors are load-bearing
fn assert_band(
    label: &str,
    fused: &[Vec<f32>; 3],
    staged: &[Vec<f32>; 3],
    m: usize,
    rf: &[u8],
    gf: &[u8],
    rs: &[u8],
    gs: &[u8],
) {
    // The caller owns the EXACTNESS claim (fused on the staged picks vs
    // staged logits, band-asserted there). This half owns AGREEMENT: the
    // arm's own picks vs the staged arm's — flips allowed ONLY at near-ties
    // (top-2 gap < NEAR_TIE on the reference logits), counted and disclosed;
    // a comfortable-margin flip is a defect. The own-picks band is printed
    // informationally — flip rows legitimately read different conditioning,
    // so it is not a defect axis.
    let (own_band, _, _, _) = band_and_agreement(fused, staged, m, rf, gf, rs, gs);
    let mut flips = 0usize;
    let mut near_tie_flips = 0usize;
    let mut bad_flips: Vec<(usize, usize, f32)> = Vec::new();
    for (c, (pf, ps)) in [(0usize, (rf, rs)), (1usize, (gf, gs))] {
        for (row, (&f, &s)) in pf.iter().zip(ps.iter()).enumerate() {
            if f != s {
                flips += 1;
                let ref_row = &staged[c][row * 256..(row + 1) * 256];
                let mut top = [f32::NEG_INFINITY; 2];
                for &v in ref_row {
                    if v > top[0] {
                        top[1] = top[0];
                        top[0] = v;
                    } else if v > top[1] {
                        top[1] = v;
                    }
                }
                let gap = top[0] - top[1];
                if gap < NEAR_TIE {
                    near_tie_flips += 1;
                } else {
                    bad_flips.push((c, row, gap));
                }
            }
        }
    }
    println!(
        "{label}: own-picks band {own_band:.3e} (flip rows differ by conditioning — not a defect axis) · pick flips {flips} (near-tie {near_tie_flips}, comfortable-margin {:?})",
        bad_flips.len()
    );
    assert!(
        bad_flips.is_empty(),
        "{label}: comfortable-margin pick flips {bad_flips:?}"
    );
}

#[test]
fn g1_band_teacher_forced_scoring_shapes() {
    for (layers, h, b, t, label) in [
        (2usize, 64usize, 4usize, 8usize, "pixel h64 b4t8"),
        (2, 48, 4, 8, "kv-parity h48 b4t8"),
        (3, 128, 8, 6, "wider h128 b8t6"),
        (2, 64, 6, 8, "odd-batch b6t8"),
    ] {
        let l = scoring_layout(layers, h);
        let (p, x3, _raw) = fixture(&l, 0xAB1E, b, t);
        let tabs = ChainedTables::build(&l, &p);
        assert!(tables_within_bound(&tabs));
        let (staged, xn, rs, gs) = staged_head(&l, &p, &x3, b, t, 2);
        let m = b * t;
        // (1) EXACTNESS first: fused on the STAGED picks vs staged logits.
        let base = base_of(&l, &p, &tabs, &xn, m, 2);
        let fused_ref = fused_chained_head(&l, &p, &tabs, &xn, &rs, &gs, m, 2);
        let (band_ref, _, _, _) = band_and_agreement(&fused_ref, &staged, m, &rs, &gs, &rs, &gs);
        assert!(
            band_ref <= BAND,
            "{label}: forced-picks band {band_ref:.3e} > {BAND:.0e}"
        );
        // (2) AGREEMENT: the arm's own picks (last-position argmax over its
        // own base) vs the staged arm's — near-tie flips disclosed.
        let (rf, gf) = picks_teacher_forced(&x3, &base, &tabs, b, t);
        let fused = fused_chained_head(&l, &p, &tabs, &xn, &rf, &gf, m, 2);
        assert_band(label, &fused, &staged, m, &rf, &gf, &rs, &gs);
    }
}

#[test]
fn g1_band_omni_greedy_posture() {
    let (layers, h, b, t) = (2usize, 64usize, 4usize, 8usize);
    let l = scoring_layout(layers, h);
    let (p, x3, _raw) = fixture(&l, 0x6001, b, t);
    let tabs = ChainedTables::build(&l, &p);
    let fw = riir_infer_bytepatch::omni::model::forward(&l, &p, &x3, &[], b, t, 2, true);
    let m = b * t;
    // like-for-like: the fused arm consumes the OMNI trunk's own hidden
    let xn_omni = fw.cache.xn.clone();
    let base_omni = base_of(&l, &p, &tabs, &xn_omni, m, 2);
    let (rf, gf) = picks_greedy(&base_omni, &tabs.tables, b, t);
    let fused = fused_chained_head(&l, &p, &tabs, &xn_omni, &rf, &gf, m, 2);
    let (max_rel, flips, near_tie, rows) =
        band_and_agreement(&fused, &fw.lg3, m, &rf, &gf, &fw.cache.rsel, &fw.cache.gsel);
    assert!(max_rel <= BAND, "omni greedy band {max_rel:.3e}");
    println!("omni greedy: band {max_rel:.3e} · flips {flips} (near-tie {near_tie}) {rows:?}");
    assert_eq!(
        rf, fw.cache.rsel,
        "greedy R picks must match the staged arm"
    );
    assert_eq!(
        gf, fw.cache.gsel,
        "greedy G picks must match the staged arm"
    );
}

#[test]
fn token_kind_untouched_and_refusal() {
    let l = Layout::pixel(Kind::Token, 256, 96, 48, false);
    let mut rng = Rng::new(11);
    let p = riir_infer_bytepatch::layout::init_params(&l, &mut rng);
    let ids: Vec<u32> = (0..4 * 16).map(|i| (i * 7 % 256) as u32).collect();
    let fw1 = forward_eval(&l, &p, &[], &ids, 4, 16, 2, false);
    let fw2 = forward_eval(&l, &p, &[], &ids, 4, 16, 2, false);
    assert_eq!(
        fw1.lg1.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        fw2.lg1.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    // RGB-only refusal is a typed loud failure, never a silent answer
    let tabs = ChainedTables::build(&scoring_layout(2, 64), &{
        let mut r = Rng::new(3);
        riir_infer_bytepatch::layout::init_params(&scoring_layout(2, 64), &mut r)
    });
    let l_tok = Layout::pixel(Kind::Token, 256, 96, 48, false);
    let result = std::panic::catch_unwind(|| {
        let _ = fused_chained_head(
            &l_tok,
            &p,
            &tabs,
            &[0.0f32; 4 * 64],
            &[0u8; 4],
            &[0u8; 4],
            4,
            1,
        );
    });
    assert!(result.is_err(), "Token kind must refuse loud");
}

#[test]
fn determinism_x2_and_thread_postures() {
    let (layers, h, b, t) = (2usize, 64usize, 4usize, 8usize);
    let l = scoring_layout(layers, h);
    let (p, x3, _raw) = fixture(&l, 0xD5, b, t);
    let tabs = ChainedTables::build(&l, &p);
    let (_, xn, rs, gs) = staged_head(&l, &p, &x3, b, t, 2);
    let m = b * t;
    let bits =
        |lg: &[Vec<f32>; 3]| -> Vec<u32> { lg.iter().flatten().map(|v| v.to_bits()).collect() };
    let a = fused_chained_head(&l, &p, &tabs, &xn, &rs, &gs, m, 2);
    let b2 = fused_chained_head(&l, &p, &tabs, &xn, &rs, &gs, m, 2);
    assert_eq!(bits(&a), bits(&b2), "run-twice bit identity");
    for th in [1usize, 4] {
        let c = fused_chained_head(&l, &p, &tabs, &xn, &rs, &gs, m, th);
        assert_eq!(bits(&a), bits(&c), "THREADS={th} row-shard neutrality");
    }
}

#[test]
fn table_digest_roundtrip_and_refusal() {
    let (layers, h, b, t) = (2usize, 64usize, 4usize, 8usize);
    let l = scoring_layout(layers, h);
    let (p, _x3, _raw) = fixture(&l, 0x71AB, b, t);
    let tabs = ChainedTables::build(&l, &p);
    assert!(tabs.verify_digest(&p, &l), "digest round-trip");
    let mut q = p.clone();
    let head_base = 5 + l.layers * 12;
    q[l.off(head_base)] += 1e-6;
    assert!(!tabs.verify_digest(&q, &l), "perturbed params must refuse");
}

/// The staged path's own stacked-GEMM prefix (the fused arm's base block)
/// — exposed for the pick computation only; the arithmetic is the crate's
/// `gemm_nt` + per-block bias, i.e. exactly the head body minus conditioning.
fn base_of(
    l: &Layout,
    p: &[f32],
    tabs: &ChainedTables,
    xn: &[f32],
    m: usize,
    th: usize,
) -> Vec<f32> {
    use riir_infer_bytepatch::gemm::gemm_nt;
    let h = l.h;
    let head_base = 5 + l.layers * 12;
    let mut base = vec![0.0f32; m * 768];
    gemm_nt(xn, &tabs.stacked_w, m, h, 768, &mut base, th);
    for c in 0..3usize {
        let hbi = l.off(head_base + c * 2 + 1);
        for row in 0..m {
            let blk = &mut base[row * 768 + c * 256..row * 768 + (c + 1) * 256];
            for (v, &b) in blk.iter_mut().zip(&p[hbi..hbi + 256]) {
                *v += b;
            }
        }
    }
    base
}

#[test]
fn probe_h48_r_head_first() {
    let l = scoring_layout(2, 48);
    let (p, x3, _raw) = fixture(&l, 0xAB1E, 4, 8);
    let tabs = ChainedTables::build(&l, &p);
    let (staged, xn, rs, _gs) = staged_head(&l, &p, &x3, 4, 8, 2);
    let m = 32;
    let (rf, _gf) = picks_teacher_forced(&x3, &base_of(&l, &p, &tabs, &xn, m, 2), &tabs, 4, 8);
    println!("h48 picks equal: r={}", rf == rs);
    let b = base_of(&l, &p, &tabs, &xn, m, 2);
    let mut max_rel = 0.0f32;
    for row in 0..m {
        let xa = &staged[0][row * 256..(row + 1) * 256];
        let xb = &b[row * 768..row * 768 + 256];
        let scale = xa
            .iter()
            .chain(xb.iter())
            .fold(1.0f32, |acc, &v| acc.max(v.abs()));
        for i in 0..256 {
            max_rel = max_rel.max((xa[i] - xb[i]).abs() / scale);
        }
    }
    println!("h48 R-head band: {max_rel:.3e}");
}

#[test]
fn probe_h48_per_channel_forced() {
    let l = scoring_layout(2, 48);
    let (p, x3, _raw) = fixture(&l, 0xAB1E, 4, 8);
    let tabs = ChainedTables::build(&l, &p);
    let (staged, xn, rs, gs) = staged_head(&l, &p, &x3, 4, 8, 2);
    let m = 32;
    let fused = fused_chained_head(&l, &p, &tabs, &xn, &rs, &gs, m, 2);
    for c in 0..3usize {
        let mut max_rel = 0.0f32;
        let mut worst = (0usize, 0usize);
        for row in 0..m {
            let xa = &staged[c][row * 256..(row + 1) * 256];
            let xb = &fused[c][row * 256..(row + 1) * 256];
            let scale = xa
                .iter()
                .chain(xb.iter())
                .fold(1.0f32, |a, &v| a.max(v.abs()));
            for i in 0..256 {
                let r = (xa[i] - xb[i]).abs() / scale;
                if r > max_rel {
                    max_rel = r;
                    worst = (row, i);
                }
            }
        }
        println!("h48 ch{c}: band {max_rel:.3e} worst {worst:?}");
    }
    // row scale at the worst row: how cancellation-prone is it?
    let mut lmax = 0.0f32;
    for row in 0..m {
        lmax = lmax.max(
            staged[1][row * 256..(row + 1) * 256]
                .iter()
                .fold(0.0f32, |a, &v| a.max(v.abs())),
        );
    }
    println!("h48 ch1 max|logit| {lmax:.3e}");
}

/// A byte prior can change an earlier pick. Applying it after gathering
/// conditional rows leaves the next channel conditioned on the wrong byte.
#[test]
fn contextual_lift_must_precede_greedy_conditioning() {
    let mut base = vec![0.0_f32; 768];
    base[0] = 0.5;
    let mut rg = vec![0.0_f32; 256 * 256];
    rg[2] = 1.0;
    rg[256 + 3] = 1.0;
    let tables = [rg];
    let (old_r, old_g) = picks_greedy(&base, &tables, 1, 1);
    assert_eq!((old_r[0], old_g[0]), (0, 2));

    // Synthetic context doubles byte 1's probability relative to its marginal.
    base[1] += 2.0_f32.ln();
    let (r, g) = picks_greedy(&base, &tables, 1, 1);
    assert_eq!((r[0], g[0]), (1, 3));
    assert_ne!(old_g, g);
}
