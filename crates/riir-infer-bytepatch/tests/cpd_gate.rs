//! The CPD head's structural gates (Issue 1332 T1) — the upstream test
//! rows at its pin `76f78a64`, re-expressed on the runtime crate:
//!
//! - `test_forward_shape` → [`forward_shape_and_finite`],
//! - `test_no_future_leakage` → [`no_future_leakage`] (the upstream's own
//!   EXACT `0.0` bar — byte, future-patch and future-hidden arms),
//! - `test_teacher_forcing_vs_incremental_cache` →
//!   [`teacher_forcing_vs_incremental_cache`] (`< 1e-4`, the upstream bar;
//!   the rolling-KV regrouping is tolerance-class by design),
//! - `test_utf8_mask_state_machine` → [`utf8_allowed_set_matches_upstream`]
//!   and [`utf8_masked_generation_is_valid_utf8`] (the crate's Transitions
//!   table against the upstream two-tuple semantics).
//!
//!
//! The python/torch parity goldens live in the `cpd_golden_*` tests
//! (fixtures recorded from the upstream AT its pin; the generator is
//! committed next to the fixture).

use riir_infer_bytepatch::cpd::{Cpd, CpdConfig, CPD_CLASSES};
use riir_infer_bytepatch::rng::Rng;
use riir_infer_bytepatch::utf8::Transitions;

/// The toy shape: small enough for exhaustive gates, wide enough to
/// exercise multi-head attention + both gb columns + the band mask
/// (window < stream length).
fn toy_cfg() -> CpdConfig {
    CpdConfig {
        d_model: 16,
        d_dec: 16,
        patch_size: 3,
        n_layers: 2,
        window: 4,
        n_heads: 4,
        d_ff: 26, // the upstream default: int(round(1.6 * 16))
        theta: 10000.0,
        max_pos: 64,
        utf8_mask_default: false,
    }
}

fn toy_model() -> Cpd {
    let mut rng = Rng::new(7);
    Cpd::new(toy_cfg(), &mut rng)
}

/// Deterministic inputs (upstream `rand_inputs`: generator seed 7).
fn toy_inputs(b: usize, l: usize) -> (Vec<f32>, Vec<u8>) {
    let mut rng = Rng::new(7);
    let hidden: Vec<f32> = rng.normal_vec(b * l * 16, 1.0);
    let mut target = vec![0u8; b * l * 3];
    for t in target.iter_mut() {
        *t = rng.below(256) as u8;
    }
    (hidden, target)
}

fn row_max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn forward_shape_and_finite() {
    let m = toy_model();
    let (hidden, target) = toy_inputs(2, 9);
    let fwd = m.forward(&hidden, 2, 9, &target);
    assert_eq!(fwd.logits.len(), 2 * 8 * 3 * CPD_CLASSES);
    assert!(fwd.logits.iter().all(|v| v.is_finite()));
    assert_eq!(m.num_params(), m.l.offs.total);
}

/// The upstream EXACT bar: changing later bytes / future patches / future
/// hidden states must not change earlier predictions — diffs are 0.0.
#[test]
fn no_future_leakage() {
    let m = toy_model();
    let b = 2;
    let l = 10;
    let (hidden, target) = toy_inputs(b, l);
    let t = 4; // logits[:, t] predicts patch t+1
    let base = m.forward(&hidden, b, l, &target).logits;

    // (i) later bytes of the target patch itself: byte c's logits must
    // not depend on target bytes > c of the same patch
    for c in 0..2usize {
        let mut p2 = target.clone();
        for bi in 0..b {
            for cc in c + 1..3 {
                let idx = (bi * l + t + 1) * 3 + cc;
                p2[idx] = p2[idx].wrapping_add(37);
            }
        }
        let out = m.forward(&hidden, b, l, &p2).logits;
        for bi in 0..b {
            for cc in 0..=c {
                let slot = ((bi * (l - 1) + t) * 3 + cc) * CPD_CLASSES;
                let diff = row_max_abs_diff(
                    &base[slot..slot + CPD_CLASSES],
                    &out[slot..slot + CPD_CLASSES],
                );
                assert_eq!(diff, 0.0, "leakage into byte {cc} (bi {bi})");
            }
        }
    }

    // (ii) future patches: changing patches after t+1 must not change the
    // prediction of patch t+1 (or anything earlier)
    let mut p3 = target.clone();
    for bi in 0..b {
        let tail = &mut p3[(bi * l + t + 2) * 3..(bi + 1) * l * 3];
        for byte in tail.iter_mut() {
            *byte = byte.wrapping_add(91);
        }
    }
    #[allow(clippy::needless_range_loop)]
    let out = m.forward(&hidden, b, l, &p3).logits;
    for bi in 0..b {
        for tt in 0..=t {
            for cc in 0..3 {
                let slot = ((bi * (l - 1) + tt) * 3 + cc) * CPD_CLASSES;
                let diff = row_max_abs_diff(
                    &base[slot..slot + CPD_CLASSES],
                    &out[slot..slot + CPD_CLASSES],
                );
                assert_eq!(diff, 0.0, "future-patch leakage (bi {bi}, t {tt}, c {cc})");
            }
        }
    }

    // (iii) future hidden states: changing h_{t+1..} must not change
    // logits rows of patches ≤ t
    let mut h2 = hidden.clone();
    for bi in 0..b {
        let tail = &mut h2[(bi * l + t + 1) * 16..(bi + 1) * l * 16];
        for v in tail.iter_mut() {
            *v += 3.0;
        }
    }
    let out = m.forward(&h2, b, l, &target).logits;
    for bi in 0..b {
        for tt in 0..=t {
            for cc in 0..3 {
                let slot = ((bi * (l - 1) + tt) * 3 + cc) * CPD_CLASSES;
                let diff = row_max_abs_diff(
                    &base[slot..slot + CPD_CLASSES],
                    &out[slot..slot + CPD_CLASSES],
                );
                assert_eq!(diff, 0.0, "future-H leakage (bi {bi}, t {tt}, c {cc})");
            }
        }
    }
}

/// The upstream bar: teacher-forced forward vs the incremental cache path
/// agree within 1e-4.
#[test]
fn teacher_forcing_vs_incremental_cache() {
    let m = toy_model();
    let b = 2;
    let l = 12;
    let (hidden, target) = toy_inputs(b, l);
    let tf = m.forward(&hidden, b, l, &target).logits;
    let inc = m.forward_incremental(&hidden, b, l, &target);
    assert_eq!(tf.len(), inc.len());
    let diff = row_max_abs_diff(&tf, &inc);
    assert!(diff < 1e-4, "cache consistency diff {diff}");
}

/// The crate's 8-state table carries the upstream `utf8_mask` semantics
/// state-for-state (ground ↔ 0, continuations ↔ 1..3, the E0/ED/F0/F4
/// restricted second bytes ↔ 4..7).
#[test]
fn utf8_allowed_set_matches_upstream() {
    let t = Transitions::new();
    let allowed = |state: usize| -> Vec<usize> {
        (0..256).filter(|&b| t.row(state)[b] != -1).collect()
    };
    // ground: ASCII + C2..DF + E0..EF + F0..F4; never continuations,
    // overlong leads (C0/C1) or out-of-range leads (F5..FF)
    let ground = allowed(0);
    assert_eq!(ground.first(), Some(&0));
    assert!(ground.contains(&0x7F));
    assert!(ground.contains(&0xC2));
    assert!(ground.contains(&0xF4));
    for b in [0x80u8, 0xBF, 0xC0, 0xC1, 0xF5, 0xFF] {
        assert_eq!(t.row(0)[b as usize], -1, "ground refuses {b:#x}");
    }
    // continuations: 80..BF
    let cont = allowed(1);
    assert_eq!(cont, (0x80..=0xBF).collect::<Vec<_>>());
    // E0 → A0..BF (no overlong), ED → 80..9F (no surrogates),
    // F0 → 90..BF, F4 → 80..8F (≤ U+10FFFF)
    assert_eq!(allowed(4), (0xA0..=0xBF).collect::<Vec<_>>());
    assert_eq!(allowed(5), (0x80..=0x9F).collect::<Vec<_>>());
    assert_eq!(allowed(6), (0x90..=0xBF).collect::<Vec<_>>());
    assert_eq!(allowed(7), (0x80..=0x8F).collect::<Vec<_>>());
    // the machine walks a full 3-byte sequence back into ground
    let mut st = 0usize;
    for b in [0xE3u8, 0x81, 0x82] {
        st = t.next(st, b as usize) as usize;
    }
    assert_eq!(st, 0);
}

/// Masked greedy generation only emits bytes the RFC-3629 machine accepts
/// from the row's pre-pick state; the folded state tracks the walk.
#[test]
fn utf8_masked_generation_is_valid_utf8() {
    let m = toy_model();
    let b = 1;
    let dm = m.cfg.d_model;
    let k = m.cfg.patch_size;
    let t_table = Transitions::new();
    let mut rng = Rng::new(11);
    let hidden: Vec<f32> = rng.normal_vec(b * 2 * dm, 1.0);
    let mut target = vec![0u8; b * 2 * k];
    for byte in target.iter_mut() {
        *byte = rng.below(256) as u8;
    }
    let mut cache = m.new_cache();
    let prompt: Vec<f32> = hidden[..b * 2 * dm].to_vec();
    m.prime(&mut cache, &prompt, &target, b, 2);
    let mut generated = Vec::new();
    let mut h_t = hidden[..dm].to_vec();
    let mut prev_last = vec![target[k - 1]];
    for _ in 0..8 {
        let pre = cache.utf8_states.as_ref().unwrap()[0];
        let (patch, _) = m.step_generate(
            &mut cache,
            &h_t,
            &prev_last,
            0.0,
            0,
            &mut rng,
            Some(true),
            None,
        );
        let mut st = pre;
        for &byte in &patch[..k] {
            let next = t_table.next(st, byte as usize);
            assert!(
                next >= 0,
                "masked generation emitted invalid byte {byte:#x} in state {st}"
            );
            st = next as usize;
            generated.push(byte);
        }
        assert_eq!(cache.utf8_states.as_ref().unwrap()[0], st);
        prev_last = vec![patch[k - 1]];
        for v in h_t.iter_mut() {
            *v = *v * 1.0001 + 0.001;
        }
    }
    assert_eq!(generated.len(), 8 * k);
    let decoded = riir_infer_bytepatch::utf8::decode_stream(&generated);
    assert!(!decoded.is_empty());
}

/// d_model < d_dec and d_model > d_dec both connect (the upstream
/// `test_mismatched_dims` shapes, toy-scaled).
#[test]
fn mismatched_dims_forward() {
    for (dm, dd) in [(8usize, 24usize), (24usize, 8usize)] {
        let cfg = CpdConfig {
            d_model: dm,
            d_dec: dd,
            patch_size: 3,
            n_layers: 2,
            window: 6,
            n_heads: 4,
            d_ff: 12,
            theta: 10000.0,
            max_pos: 64,
            utf8_mask_default: false,
        };
        let mut rng = Rng::new(3);
        let m = Cpd::new(cfg, &mut rng);
        let hidden: Vec<f32> = rng.normal_vec(2 * 6 * dm, 1.0);
        let mut target = vec![0u8; 2 * 6 * 3];
        for byte in target.iter_mut() {
            *byte = rng.below(256) as u8;
        }
        let fwd = m.forward(&hidden, 2, 6, &target);
        assert_eq!(fwd.logits.len(), 2 * 5 * 3 * CPD_CLASSES);
        assert!(fwd.logits.iter().all(|v| v.is_finite()));
    }
}

// ───────── python/torch parity goldens (the 1330 gate class, tolerance
// posture — see the cpd.rs module docs and the generator's provenance) ──

struct Golden {
    cfg: CpdConfig,
    b: usize,
    l: usize,
    hidden: Vec<f32>,
    target: Vec<u8>,
    params: Vec<f32>,
    logits_tf: Vec<f32>,
    logits_inc: Vec<f32>,
    patch_greedy: Vec<u8>,
    logits_greedy: Vec<f32>,
}

fn read_u32(r: &mut &[u8]) -> usize {
    let (v, rest) = r.split_at(4);
    *r = rest;
    u32::from_le_bytes([v[0], v[1], v[2], v[3]]) as usize
}

fn read_f32s(r: &mut &[u8], n: usize) -> Vec<f32> {
    let (v, rest) = r.split_at(n * 4);
    *r = rest;
    v.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn load_golden() -> Golden {
    let data = include_bytes!("fixtures/cpd_golden.bin");
    let mut r = &data[..];
    assert_eq!(&r[..8], b"CPDGOLD1");
    r = &r[8..];
    let d_model = read_u32(&mut r);
    let d_dec = read_u32(&mut r);
    let patch_size = read_u32(&mut r);
    let n_layers = read_u32(&mut r);
    let window = read_u32(&mut r);
    let n_heads = read_u32(&mut r);
    let d_ff = read_u32(&mut r);
    let max_pos = read_u32(&mut r);
    let b = read_u32(&mut r);
    let l = read_u32(&mut r);
    let theta = read_f32s(&mut r, 1)[0];
    let utf8_default = r[0] != 0;
    r = &r[1..];
    let hidden = read_f32s(&mut r, b * l * d_model);
    let k = patch_size;
    let mut target = vec![0u8; b * l * k];
    target.copy_from_slice(&r[..b * l * k]);
    r = &r[b * l * k..];
    let dh = d_dec / n_heads;
    // the runtime's CpdOffs total
    let total = 257 * d_dec
        + d_model
        + k * d_model * d_dec
        + n_layers
            * (dd_of(d_dec, d_ff)
                + dh * 2)
        + d_dec
        + CPD_CLASSES * d_model
        + CPD_CLASSES
        + (k - 1) * (CPD_CLASSES * d_dec + CPD_CLASSES);
    let params = read_f32s(&mut r, total);
    let n_log = b * (l - 1) * k * CPD_CLASSES;
    let logits_tf = read_f32s(&mut r, n_log);
    let logits_inc = read_f32s(&mut r, n_log);
    let mut patch_greedy = vec![0u8; b * k];
    patch_greedy.copy_from_slice(&r[..b * k]);
    r = &r[b * k..];
    let logits_greedy = read_f32s(&mut r, b * k * CPD_CLASSES);
    assert!(r.is_empty(), "fixture has {} trailing bytes", r.len());
    Golden {
        cfg: CpdConfig {
            d_model,
            d_dec,
            patch_size,
            n_layers,
            window,
            n_heads,
            d_ff,
            theta,
            max_pos,
            utf8_mask_default: utf8_default,
        },
        b,
        l,
        hidden,
        target,
        params,
        logits_tf,
        logits_inc,
        patch_greedy,
        logits_greedy,
    }
}

/// One CPD block's parameter count minus the q/k-norm rows (those ride
/// the separate `dh * 2` term in the total): n1, qkv_w, qkv_b, proj_w,
/// proj_b, n2, gate_w, gate_b, up_w, up_b, down_w, down_b.
fn dd_of(dd: usize, dff: usize) -> usize {
    dd + 3 * dd * dd
        + 3 * dd
        + dd * dd
        + dd
        + dd
        + dff * dd
        + dff
        + dff * dd
        + dff
        + dd * dff
        + dd
}

/// The torch-drawn weights reproduce the upstream's teacher-forced logits
/// within the documented tolerance (the torch/BLAS reduction orders
/// differ; the fixture's provenance is the generator script).
#[test]
fn cpd_golden_teacher_forced() {
    let golden = load_golden();
    let m = Cpd::from_params(golden.cfg.clone(), golden.params.clone()).expect("fixture params");
    let fwd = m.forward(&golden.hidden, golden.b, golden.l, &golden.target);
    let diff = row_max_abs_diff(&fwd.logits, &golden.logits_tf);
    assert!(
        diff < 1e-4,
        "tf logits vs torch golden: max abs diff {diff}"
    );
}

/// The incremental path against the upstream's own forward_incremental.
#[test]
fn cpd_golden_incremental() {
    let golden = load_golden();
    let m = Cpd::from_params(golden.cfg.clone(), golden.params.clone()).expect("fixture params");
    let inc = m.forward_incremental(&golden.hidden, golden.b, golden.l, &golden.target);
    let diff = row_max_abs_diff(&inc, &golden.logits_inc);
    assert!(
        diff < 1e-4,
        "incremental logits vs torch golden: max abs diff {diff}"
    );
}

/// Greedy masked generation: the model's own logits for the first patch
/// under the mask, and the argmax bytes (discrete — must match exactly
/// unless a near-tie flips; the recorded bytes are the upstream's).
#[test]
fn cpd_golden_greedy_masked() {
    let golden = load_golden();
    let m = Cpd::from_params(golden.cfg.clone(), golden.params.clone()).expect("fixture params");
    let b = golden.b;
    let k = golden.cfg.patch_size;
    let dm = golden.cfg.d_model;
    let mut rng = Rng::new(0);
    let mut cache = m.new_cache();
    m.prime(
        &mut cache,
        &golden.hidden[..b * dm],
        &golden.target[..b * k],
        b,
        1,
    );
    // h_t for patch 0 is the per-batch rows (bi, 0) — NOT the first b*dm
    // floats (that would read bi=1's row as (0, 1) of batch 0)
    let l_patches = golden.l;
    let mut h_t = Vec::with_capacity(b * dm);
    for bi in 0..b {
        h_t.extend_from_slice(&golden.hidden[(bi * l_patches) * dm..(bi * l_patches + 1) * dm]);
    }
    let prev_last: Vec<u8> = (0..b)
        .map(|bi| golden.target[(bi * l_patches) * k + k - 1])
        .collect();
    let (patch, logits) = m.step_generate(
        &mut cache,
        &h_t,
        &prev_last,
        0.0,
        0,
        &mut rng,
        Some(true),
        None,
    );
    // our step logits are (c, bi)-major; the fixture's are [B, K, 256]
    // (bi, c)-major — compare per (bi, c)
    let mut diff = 0.0f32;
    for bi in 0..b {
        for c in 0..k {
            let ours = &logits[(c * b + bi) * CPD_CLASSES..(c * b + bi + 1) * CPD_CLASSES];
            let gold = &golden.logits_greedy[(bi * k + c) * CPD_CLASSES
                ..(bi * k + c + 1) * CPD_CLASSES];
            diff = diff
                .max(
                    ours.iter()
                        .zip(gold)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0.0f32, f32::max),
                );
        }
    }
    assert!(
        diff < 1e-4,
        "greedy masked logits vs torch golden: max abs diff {diff}"
    );
    assert_eq!(patch, golden.patch_greedy, "greedy bytes differ");
}
