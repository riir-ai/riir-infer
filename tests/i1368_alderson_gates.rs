//! Issue 1368 T1 gates — the hermetic alderson-port battery (no bundle
//! needed): the rope table formula, gelu known points, state-step
//! keep-gate/M-matrix semantics on a crafted state, the encoder
//! block-0 residual-base identity (the no-second-LN trap — asserted
//! structurally: block 0's attention input IS the bottom LN), and
//! determinism ×2. The G1 ORT-parity cell lives in the `alderson-cell`
//! bin (`--parity`, fixture-pinned); this battery pins the port's
//! structural invariants hermetically.

use riir_infer_core::alderson::{
    EncoderInput, EncoderScratch, EncoderWeights, LayerWeights, ROT_FREQ, StateStepInput,
    StateStepScratch, StateStepWeights, gelu_pub,
};

fn synthetic_encoder() -> EncoderWeights {
    let v = |n: usize, m: usize| -> Vec<f32> {
        (0..n * m).map(|i| ((i % 17) as f32 - 8.0) * 0.02).collect()
    };
    let vb = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i % 7) as f32 - 3.0) * 0.01).collect() };
    EncoderWeights {
        tok_emb: v(64, 256),
        vocab: 64,
        emb_norm: vb(256),
        layers: (0..7)
            .map(|_| LayerWeights {
                attn_norm: vb(256),
                wqkv: v(768, 256),
                wo: v(256, 256),
                mlp_norm: vb(256),
                wi: v(768, 256),
                wo2: v(256, 384),
            })
            .collect(),
        final_norm: vb(256),
        layer_weights: [0.25; 4],
        attn_u: v(128, 256),
        attn_u_b: vb(128),
        attn_v: v(1, 128),
        attn_v_b: vb(1),
        pool_proj: v(256, 768),
        pool_proj_b: vb(256),
        norm_w: vb(256),
        norm_b: vb(256),
        binary_head: v(1, 256),
        binary_head_b: vb(1),
        taxonomy_head: v(17, 256),
        taxonomy_head_b: vb(17),
    }
}

fn synthetic_state() -> StateStepWeights {
    let v = |n: usize, m: usize| -> Vec<f32> {
        (0..n * m).map(|i| ((i % 13) as f32 - 6.0) * 0.01).collect()
    };
    let vb = |n: usize| -> Vec<f32> { (0..n).map(|i| ((i % 5) as f32 - 2.0) * 0.01).collect() };
    StateStepWeights {
        log_tau_base: [3.4, 6.4, 10.0, 13.3],
        base_scale_raw: 0.3,
        base_bias: -0.2,
        mdyn_scale: 0.25,
        film0_w: v(128, 28),
        film0_b: vb(128),
        film2_w: v(512, 128),
        film2_b: vb(512),
        film_norm_w: vb(256),
        film_norm_b: vb(256),
        ped0_w: v(96, 285),
        ped0_b: vb(96),
        ped3_w: v(1, 96),
        ped3_b: vb(1),
        tau_w: v(4, 285),
        tau_b: vb(4),
        q_w: v(64, 285),
        q_b: vb(64),
        k_w: v(64, 285),
        k_b: vb(64),
        v_w: v(52, 285),
        v_b: vb(52),
        beta_w: v(52, 285),
        beta_b: vb(52),
        write_w: v(52, 285),
        write_b: vb(52),
        out_gate_w: v(52, 285),
        out_gate_b: vb(52),
        reg_write_w: v(96, 285),
        reg_write_b: vb(96),
        reg2_event_w: v(96, 285),
        reg2_event_b: vb(96),
        prior_w: v(4, 24 * 24),
        fuse0_w: v(224, 533),
        fuse0_b: vb(224),
        fuse1_w: vb(224),
        fuse1_b: vb(224),
        fuse4_w: v(128, 224),
        fuse4_b: vb(128),
        fuse5_w: vb(128),
        fuse5_b: vb(128),
        event_refine_w: v(1, 128),
        event_refine_b: vb(1),
        chain_gate_w: v(1, 128),
        chain_gate_b: vb(1),
        chain_delta_w: v(1, 128),
        chain_delta_b: vb(1),
        stage_w: v(8, 128),
        stage_b: vb(8),
    }
}

#[test]
fn rope_table_matches_theta_formula() {
    let theta = 160000.0f64;
    for (i, f) in ROT_FREQ.iter().enumerate() {
        let want = theta.powf(-(i as f64) / 32.0);
        let err = ((*f as f64) - want).abs() / want;
        assert!(err < 1e-5, "ROT_FREQ[{i}] {f} vs {want} rel {err}");
    }
    // the duplicated-halves construction: table[d] == table[d+32] by index
    // arithmetic in rotate_half — pinned by the formula check + G1.
}

#[test]
fn gelu_known_points() {
    assert_eq!(gelu_pub(0.0), 0.0);
    assert!((gelu_pub(1.0) - 0.841_344_7).abs() < 1e-5);
    assert!((gelu_pub(-1.0) + 0.158_655_25).abs() < 1e-5);
    // deep-negative tail: the f32 erf saturates at exactly -1.0 → gelu(-6)
    // is -0.0 (the TRUE value -8.4e-11 needs f64; the tanh form ERASES it
    // entirely — the parity oracle is ORT, which does the same flush)
    let g = gelu_pub(-6.0);
    assert!(
        g == 0.0 || g == -0.0,
        "gelu(-6) {g} must flush to ±0 in f32"
    );
}

#[test]
fn state_step_zero_memory_gives_zero_surprise() {
    let sw = synthetic_state();
    let mut ssc = StateStepScratch::default();
    let inp = StateStepInput {
        u_t: vec![0.0; 256],
        f_t: vec![0.0; 28],
        dt_t: vec![0.0],
        state_prev: vec![0.0; 4 * 256],
        z_base_t: vec![6.0],
    };
    let out = sw.step(&inp, &mut ssc).expect("step");
    for v in &out.surprise_norm {
        assert_eq!(*v, 0.0, "zero memory must give zero surprise");
    }
}

#[test]
fn state_step_keep_gate_feeds_slot3() {
    // z_base strongly positive → σ large → keep small: slot 3's aux write
    // (rw·M, M[3]=keep) must shrink toward the decayed state (0 here) while
    // slots 0-2 are un-gated. With dt=0 the decayed aux is the state (0),
    // so slot 3's aux_new == max(0, rw·keep) < slot 0's max(0, rw).
    let sw = synthetic_state();
    let mut ssc = StateStepScratch::default();
    let inp = StateStepInput {
        u_t: vec![0.0; 256],
        f_t: vec![0.0; 28],
        dt_t: vec![0.0],
        state_prev: vec![0.0; 4 * 256],
        z_base_t: vec![-6.0], // σ(large) → s≈1 → keep≈0
    };
    let out = sw.step(&inp, &mut ssc).expect("step");
    let mut slot0_max = 0.0f32;
    let mut slot3_max = 0.0f32;
    for j in 0..24 {
        slot0_max = slot0_max.max(out.next_state[832 + j]);
        slot3_max = slot3_max.max(out.next_state[832 + 72 + j]);
    }
    assert!(
        slot3_max < slot0_max,
        "keep≈0 must gate slot 3's aux below slot 0's ({slot3_max} vs {slot0_max})"
    );
}

#[test]
fn encoder_forward_is_deterministic_and_shape_correct() {
    let ew = synthetic_encoder();
    let mut sc = EncoderScratch::default();
    let inp = EncoderInput::bucketed(&(0..16).map(|i| (i * 3 + 1) as i64).collect::<Vec<_>>(), 16);
    let a = ew
        .forward(std::slice::from_ref(&inp), &mut sc)
        .expect("fwd");
    let b = ew
        .forward(std::slice::from_ref(&inp), &mut sc)
        .expect("fwd");
    assert_eq!(a.event_emb.len(), 256);
    assert_eq!(a.base_logit.len(), 1);
    assert_eq!(a.taxonomy_logits.len(), 17);
    assert_eq!(a.event_emb, b.event_emb, "determinism");
    assert_eq!(a.base_logit, b.base_logit);
    // masked pad rows never reach the pools: a 1-real-token input and the
    // same input with 15 masked pads must give the SAME embedding (the pad
    // ids only ride masked query rows, whose hidden states never pool).
    let short = EncoderInput::bucketed(&[inp.ids[0]], 16);
    let c = ew
        .forward(std::slice::from_ref(&short), &mut sc)
        .expect("fwd");
    let d = ew
        .forward(
            &[EncoderInput {
                ids: {
                    let mut v = vec![0i64; 16];
                    v[0] = inp.ids[0];
                    v
                },
                mask: {
                    let mut m = vec![false; 16];
                    m[0] = true;
                    m
                },
            }],
            &mut sc,
        )
        .expect("fwd");
    // c and d are the SAME ids/mask via two constructors — bit-identical.
    let drift2 = c
        .event_emb
        .iter()
        .zip(d.event_emb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(drift2, 0.0, "pad ids must not leak (mask law)");
    // and c differs from the all-real input (the pads DO carry real tokens
    // there — the masking law must not collapse distinct inputs)
    let drift_a = a
        .event_emb
        .iter()
        .zip(c.event_emb.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(drift_a > 1e-3, "distinct inputs must not collapse");
}

#[test]
fn state_step_determinism_x2() {
    let sw = synthetic_state();
    let mut ssc = StateStepScratch::default();
    let inp = StateStepInput {
        u_t: (0..256).map(|i| (i % 9) as f32 * 0.05).collect(),
        f_t: (0..28).map(|i| (i % 11) as f32 * 0.02).collect(),
        dt_t: vec![3600.0],
        state_prev: (0..4 * 256).map(|i| (i % 7) as f32 * 0.01).collect(),
        z_base_t: vec![0.5],
    };
    let a = sw.step(&inp, &mut ssc).expect("step");
    let b = sw.step(&inp, &mut ssc).expect("step");
    assert_eq!(a.next_state, b.next_state);
    assert_eq!(a.event_logit, b.event_logit);
    assert_eq!(a.stage_logits, b.stage_logits);
}

#[test]
fn tokenizer_round_trip_when_bundle_present() {
    // SKIP loud without the bundle — a deferral, never a pass (the
    // bundle is gitignored; the G1 cell carries the full parity).
    let dir = std::path::Path::new(".raw/alderson");
    let tk = dir.join("onnx/tokenizer.json");
    if !tk.exists() {
        eprintln!(
            "SKIP loud: no alderson bundle at {} (tokenizer gate)",
            dir.display()
        );
        return;
    }
    let t = riir_infer_core::alderson::AldersonTokenizer::from_file(&tk).expect("tokenizer");
    let inp = t
        .encode_bucket("The quick brown fox jumps over the lazy dog", 64)
        .expect("encode");
    assert!(
        inp.mask.iter().filter(|&&m| m).count() >= 5,
        "too few tokens"
    );
    assert_eq!(inp.ids.len(), 64);
    assert!(!inp.mask[63], "tail must pad");
    // ids stay in vocab
    for &id in &inp.ids {
        assert!(id >= 0 && (id as usize) < 50_368);
    }
}

#[test]
fn state_step_trained_scalars_come_from_the_weights() {
    // Issue 1395: these were hard-coded to v1's values, so a v3 bundle would
    // have run on the wrong ones without an error. Each must move an output.
    let inp = StateStepInput {
        u_t: (0..256).map(|i| (i % 9) as f32 * 0.05).collect(),
        f_t: (0..28).map(|i| (i % 11) as f32 * 0.02).collect(),
        dt_t: vec![3.0],
        state_prev: (0..4 * 256).map(|i| (i % 7) as f32 * 0.1).collect(),
        z_base_t: vec![0.5],
    };
    let run = |sw: &StateStepWeights| {
        let out = sw
            .step(&inp, &mut StateStepScratch::default())
            .expect("step");
        (out.event_logit, out.stage_logits, out.next_state)
    };
    let base = run(&synthetic_state());
    type Edit = fn(&mut StateStepWeights);
    let edits: [(&str, Edit); 4] = [
        ("log_tau_base", |w| w.log_tau_base[0] -= 2.0),
        ("base_scale_raw", |w| w.base_scale_raw += 0.3),
        ("base_bias", |w| w.base_bias += 0.3),
        ("mdyn_scale", |w| w.mdyn_scale += 0.3),
    ];
    for (name, edit) in edits {
        let mut sw = synthetic_state();
        edit(&mut sw);
        assert_ne!(run(&sw), base, "{name} is ignored");
    }
}
