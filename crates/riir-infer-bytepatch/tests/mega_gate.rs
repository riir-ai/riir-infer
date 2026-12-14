//! The MegaByte-style arm's gates (riir-ai Issue 1332 T2, arm C): the
//! python/torch parity golden (the committed generator IS the spec — no
//! upstream implementation exists) + the layout pins. Tolerance posture =
//! the CPD gate's (tf logits < 1e-4 against torch 2.15.0 f32).

use riir_infer_bytepatch::megabyte::{Mega, MegaConfig, MegaLayout};

struct Golden {
    cfg: MegaConfig,
    b: usize,
    p: usize,
    hidden: Vec<f32>,
    target: Vec<u8>,
    params: Vec<f32>,
    logits_tf: Vec<f32>,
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

/// The MegaOffs total in the fixture's header order (the layout arithmetic,
/// restated so a length mismatch refuses loud at parse, not deep in forward).
fn mega_total(d_model: usize, k: usize, d_l: usize, d_ff: usize, layers: usize, heads: usize) -> usize {
    let dh = d_l / heads;
    let block = d_l
        + 3 * d_l * d_l
        + 3 * d_l
        + dh * 2
        + d_l * d_l
        + d_l
        + d_l
        + d_ff * d_l
        + d_ff
        + d_ff * d_l
        + d_ff
        + d_l * d_ff
        + d_l;
    256 * d_l * 2 + (d_model / k) * d_l + d_l + layers * block + d_l
}

fn load_golden() -> Golden {
    let data = include_bytes!("fixtures/mega_golden.bin");
    let mut r = &data[..];
    assert_eq!(&r[..8], b"MEGAGLD1");
    r = &r[8..];
    let d_model = read_u32(&mut r);
    let k = read_u32(&mut r);
    let d_g = read_u32(&mut r);
    let d_l = read_u32(&mut r);
    let d_ff = read_u32(&mut r);
    let n_layers = read_u32(&mut r);
    let n_heads = read_u32(&mut r);
    let b = read_u32(&mut r);
    let p = read_u32(&mut r);
    let _theta = read_f32s(&mut r, 1)[0];
    assert_eq!(d_g, d_model / k, "d_g = d_model / k (the slice law)");
    let hidden = read_f32s(&mut r, b * p * d_model);
    let mut target = vec![0u8; b * p * k];
    target.copy_from_slice(&r[..b * p * k]);
    r = &r[b * p * k..];
    let total = mega_total(d_model, k, d_l, d_ff, n_layers, n_heads);
    let params = read_f32s(&mut r, total);
    let logits_tf = read_f32s(&mut r, b * (p - 1) * k * 256);
    assert!(
        r.is_empty(),
        "trailing fixture bytes: the layout drifted from the generator"
    );
    Golden {
        cfg: MegaConfig {
            d_model,
            k,
            d_l,
            d_ff,
            n_layers,
            n_heads,
            max_pos: 8192,
        },
        b,
        p,
        hidden,
        target,
        params,
        logits_tf,
    }
}

#[test]
fn mega_tf_logits_match_the_torch_golden() {
    let g = load_golden();
    let m = Mega::from_params(g.cfg.clone(), g.params).expect("fixture params");
    let got = m.forward(&g.hidden, g.b, g.p, &g.target);
    assert_eq!(got.len(), g.logits_tf.len(), "logit count");
    let mut diff = 0.0f32;
    for (a, b2) in got.iter().zip(&g.logits_tf) {
        diff = diff.max((a - b2).abs());
    }
    assert!(
        diff < 1e-4,
        "tf logits vs torch golden: max abs diff {diff}"
    );
}

#[test]
fn mega_triage_stepwise_diff() {
    let g = load_golden();
    let m = Mega::from_params(g.cfg.clone(), g.params).expect("fixture params");
    let got = m.forward(&g.hidden, g.b, g.p, &g.target);
    let per_step = g.b * g.cfg.k * 256;
    let steps = g.p - 1;
    for t in 0..steps {
        let mut d = 0.0f32;
        for i in 0..per_step {
            d = d.max((got[t * per_step + i] - g.logits_tf[t * per_step + i]).abs());
        }
        println!("step {t}: max diff {d}");
    }
}

#[test]
fn mega_layout_count_pin() {
    // the toy fixture's own count, restated: the generator's meta records
    // 23,080 (d_model 18, k 3, d_l 24, d_ff 38, 2 layers, 3 heads)
    let l = MegaLayout::new(MegaConfig {
        d_model: 18,
        k: 3,
        d_l: 24,
        d_ff: 38,
        n_layers: 2,
        n_heads: 3,
        max_pos: 8192,
    });
    assert_eq!(l.offs.total, 23_080, "the toy head count (the fixture meta)");
    // the default (10M-family) config's count, restated for the prep record:
    // pad+emb 2·256·32 = 16,384; proj 32·21+32 = 704; block 9,334 × 10 =
    // 93,340; final norm 32 → 110,460
    let def = MegaLayout::new(MegaConfig::default());
    assert_eq!(def.offs.total, 110_460, "the default-config head count");
}

#[test]
fn mega_causality_slots_depend_only_on_past() {
    // slot (t, c) must not move when a LATER patch's target bytes change
    // (teacher forcing is per-past-patch only). Patch t+1's logits depend on
    // target[t+1] (its own bytes as inputs) — so perturb patch t+2's bytes
    // and assert patch t+1's logits are unchanged... they legitimately are
    // NOT (patch t+1's logits feed nothing from t+2) — the right check:
    // perturbing target[t+2] must leave logits of slots (t, c) unchanged for
    // ALL t (patch t+2's bytes enter at step t+1 as slot inputs, affecting
    // logits from t+1 onward only).
    let g = load_golden();
    let m = Mega::from_params(g.cfg.clone(), g.params).expect("fixture params");
    let mut target2 = g.target.clone();
    let mid = g.p / 2; // perturb patch mid+1's first byte
    target2[(mid + 1) * g.cfg.k] ^= 0xFF;
    let got_a = m.forward(&g.hidden, g.b, g.p, &g.target);
    let got_b = m.forward(&g.hidden, g.b, g.p, &target2);
    // steps BEFORE mid-1 must be identical (their inputs never touch the
    // perturbed bytes)
    let per_step = g.b * g.cfg.k * 256;
    for t in 0..mid.saturating_sub(1) {
        let a = &got_a[t * per_step..(t + 1) * per_step];
        let b2 = &got_b[t * per_step..(t + 1) * per_step];
        for (x, y) in a.iter().zip(b2) {
            assert_eq!(x, y, "step {t} logits moved on a future-byte change");
        }
    }
    // and the step that CONSUMES the perturbed bytes must move
    if mid + 1 < g.p - 1 {
        let a = &got_a[(mid) * per_step..(mid + 1) * per_step];
        let b2 = &got_b[(mid) * per_step..(mid + 1) * per_step];
        let moved = a.iter().zip(b2).any(|(x, y)| (x - y).abs() > 0.0);
        assert!(moved, "perturbed teacher bytes must move their own step");
    }
}
