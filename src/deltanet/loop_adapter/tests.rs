use super::*;
use crate::deltanet::forward::{effective_rotary_dim, prefill_qwen_deltanet_into};
use crate::types::DeltaNetLayerType::{Attention, DeltaNet};

/// The pinned `v3.1/ckpt_200.json` (sha256 `01e3d097…61fb`), verbatim.
const CKPT_200_JSON: &str = r#"{
  "version": 2,
  "loop_config": {
    "core_start": 24, "core_end": 40, "num_passes": 4, "mode": "gated_workspace",
    "mixer_rank": 128, "entry_rank": 128, "lora_rank": 16, "lora_alpha": 32.0,
    "lora_targets": "routing_and_out", "coda_lora_rank": 16, "coda_lora_layers": 12,
    "per_pass_conditioning": true, "fp32_lora_eval": false,
    "enable_dflash_bridges": false, "deep_supervision": true, "grad_checkpoint": true,
    "max_passes": 8
  },
  "step": 200,
  "T_max": 4
}"#;

fn lcg(seed: u64) -> impl FnMut() -> f32 {
    let mut s = seed | 1;
    move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
    }
}

/// The qwen3.8 cadence: attention every 4th layer.
fn qwen38_types(n: usize) -> Vec<DeltaNetLayerType> {
    (0..n)
        .map(|i| {
            if (i + 1) % 4 == 0 {
                Attention
            } else {
                DeltaNet
            }
        })
        .collect()
}

#[test]
fn config_parses_the_pinned_ckpt_json() {
    let c = LoopConfig::from_ckpt_json(CKPT_200_JSON).unwrap();
    assert_eq!((c.core_start, c.core_end, c.max_passes), (24, 40, 8));
    assert_eq!(c.t_max, Some(4));
    assert_eq!(c.max_extra(), 7, "tables are [max_passes - 1] rows");
    assert_eq!(c.max_trained_slot(), Some(2), "T_max - 2");
    assert_eq!(c.slot(0), 0);
    assert_eq!(
        c.slot(6),
        2,
        "untrained rows clamp to the last trained slot"
    );
    assert_eq!(c.pass_slots(1, 3), (0, 1));
    assert_eq!(c.pass_slots(2, 3), (1, 0));
    assert_eq!(c.pass_slots(1, 2), (0, 0));
}

#[test]
fn config_refuses_out_of_scope_layouts() {
    for (from, to) in [
        ("\"version\": 2", "\"version\": 1"),
        ("gated_workspace", "anchor_reset"),
        ("routing_and_out", "out_only"),
        (
            "\"enable_dflash_bridges\": false",
            "\"enable_dflash_bridges\": true",
        ),
    ] {
        let bad = CKPT_200_JSON.replace(from, to);
        assert!(
            LoopConfig::from_ckpt_json(&bad).is_err(),
            "{to} must refuse"
        );
    }
}

/// The hermetic inventory pin: the loader's name set over a 64-layer
/// qwen3.8 stack at the 27B geometry reproduces the artifact's header
/// counts (682 tensors, 62,853,632 params) with no download.
#[test]
fn inventory_reproduces_the_artifact_header_counts() {
    let c = LoopConfig::from_ckpt_json(CKPT_200_JSON).unwrap();
    let inv = expected_inventory(&c, &qwen38_types(64), &HybridDims::QWEN38_27B).unwrap();
    assert_eq!(inv.len(), 682);
    let params: usize = inv.values().map(|s| s.iter().product::<usize>()).sum();
    assert_eq!(params, 62_853_632);
    assert_eq!(inv["workspace_entry.g_state_pass"], vec![7, 5120]);
    assert_eq!(
        inv["core_steps.3.layer.self_attn.q_proj.lora_b"],
        vec![12288, 16],
        "core layer 27 is attention"
    );
    assert_eq!(
        inv["coda.11.self_attn.o_proj.lora_a"],
        vec![16, 6144],
        "coda[11] = layer 51, attention"
    );
    assert!(!inv.contains_key("coda.0.linear_attn.in_proj_qkv.pass_delta"));
}

fn random_lora(i: usize, o: usize, r: usize, extra: usize, seed: u64) -> PassLora {
    let mut g = lcg(seed);
    let mut v = |n: usize| (0..n).map(|_| g()).collect::<Vec<f32>>();
    PassLora {
        in_dim: i,
        out_dim: o,
        rank: r,
        scale: 2.0,
        a: v(r * i),
        b: v(o * r),
        pass_delta: v(extra * r),
        rem_delta: v(extra * r),
    }
}

#[test]
fn pass_lora_matches_the_naive_formula() {
    let (i, o, r, x) = (7, 5, 3, 4);
    let l = random_lora(i, o, r, x, 9);
    let mut g = lcg(3);
    let input: Vec<f32> = (0..i).map(|_| g()).collect();
    let base: Vec<f32> = (0..o).map(|_| g()).collect();
    for slots in [None, Some((2usize, 1usize))] {
        let mut y = base.clone();
        let mut h = vec![0.0; r];
        l.add_into(&input, slots, &mut h, &mut y);
        for (oi, &yv) in y.iter().enumerate() {
            let mut want = base[oi] as f64;
            for k in 0..r {
                let mut hk = 0.0f64;
                for (j, &xv) in input.iter().enumerate() {
                    hk += (l.a[k * i + j] * xv) as f64;
                }
                if let Some((pi, ri)) = slots {
                    hk *= (1.0 + l.pass_delta[pi * r + k] + l.rem_delta[ri * r + k]) as f64;
                }
                want += 2.0 * l.b[oi * r + k] as f64 * hk;
            }
            assert!((yv as f64 - want).abs() < 1e-5, "{slots:?} row {oi}");
        }
    }
}

/// A 6-layer hybrid `[D, D, D, A, D, A]`, core = layers 2..4 (one GDN, one
/// attention), random weights (zero weights would pass every pin vacuously).
fn small_model(seed: u64) -> (Config, QwenDeltaNetWeights) {
    let types = vec![DeltaNet, DeltaNet, DeltaNet, Attention, DeltaNet, Attention];
    let config = crate::deltanet::unit_test_config(6, types);
    let mut w = QwenDeltaNetWeights::zeros(&config);
    crate::deltanet::fill_random_weights(&mut w, seed);
    (config, w)
}

const CORE: std::ops::Range<usize> = 2..4;

fn tiny_cfg() -> LoopConfig {
    LoopConfig {
        core_start: CORE.start,
        core_end: CORE.end,
        max_passes: 4,
        t_max: Some(3),
        mixer_rank: 8,
        entry_rank: 8,
        lora_rank: 4,
        lora_alpha: 8.0,
        coda_lora_rank: 4,
        coda_lora_layers: 1,
        per_pass_conditioning: true,
    }
}

/// The adapter wraps the base projections exactly (the forward hook slices
/// rows by these dims, so the geometry guard demands it).
fn tiny_dims(config: &Config) -> HybridDims {
    HybridDims::from_config(config)
}

/// `live_gates`: random entry/mixer gates (else zero-init); `live_lora`:
/// random LoRA B (else zero). Norm weights are 1 + noise, projections random.
fn tiny_adapter(
    config: &Config,
    w: &QwenDeltaNetWeights,
    live_gates: bool,
    live_lora: bool,
) -> LoopAdapter {
    let mut g = lcg(77);
    let gate_keys = [
        "g_state",
        "g_mix",
        "gamma",
        "delta_kappa",
        "dkappa_",
        "_pass",
        "_rem",
    ];
    LoopAdapter::from_source(
        tiny_cfg(),
        &w.layer_types,
        &tiny_dims(config),
        |k, shape| {
            let n: usize = shape.iter().product();
            let is_gate = gate_keys.iter().any(|p| k.contains(p)) && !k.contains("lora");
            let is_norm = k.ends_with("norm.weight")
                || k.ends_with("norm_s.weight")
                || k.ends_with("norm_a.weight");
            (0..n)
                .map(|_| {
                    let v = g();
                    if is_norm {
                        1.0 + v
                    } else if is_gate {
                        if live_gates { v * 5.0 } else { 0.0 }
                    } else if k.ends_with("lora_b") {
                        if live_lora { v } else { 0.0 }
                    } else {
                        v
                    }
                })
                .collect()
        },
    )
    .unwrap()
}

fn stock_logits(config: &Config, w: &QwenDeltaNetWeights, prompt: &[usize]) -> Vec<f32> {
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(config));
    let mut scratch = HybridForwardScratch::new(config);
    let seq = prompt.len();
    let mut cache = HybridCache::with_layer_types_bounded(config, &w.layer_types, seq);
    let mut ctx = PrefillContext::new(config, seq);
    let mut logits = vec![0.0f32; config.vocab_size];
    prefill_qwen_deltanet_into(
        w,
        config,
        &mut cache,
        prompt,
        &mut scratch,
        &rope,
        &mut ctx,
        &mut logits,
        None,
    );
    logits
}

fn looped(
    config: &Config,
    w: &QwenDeltaNetWeights,
    ad: Option<&LoopAdapter>,
    prompt: &[usize],
    t: usize,
) -> Result<Vec<f32>, LoopAdapterError> {
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(config));
    let mut scratch = HybridForwardScratch::new(config);
    looped_prefill_logits(w, config, ad, CORE, prompt, t, &mut scratch, &rope)
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const PROMPT: [usize; 5] = [1, 100, 200, 300, 41];

/// Gate 1, structural half: T = 1 is the stock graph even with a LIVE
/// adapter (non-zero gates AND non-zero LoRA).
#[test]
fn t1_with_a_live_adapter_is_stock_bit_identical() {
    let (config, w) = small_model(11);
    let stock = stock_logits(&config, &w, &PROMPT);
    let ad = tiny_adapter(&config, &w, true, true);
    let t1 = looped(&config, &w, Some(&ad), &PROMPT, 1).unwrap();
    assert_eq!(bits(&t1), bits(&stock));
    let bare = looped(&config, &w, None, &PROMPT, 1).unwrap();
    assert_eq!(bits(&bare), bits(&stock));
}

/// Gate 1, zero-init half: a zero-init adapter reproduces the stock logits
/// at every T (the entry returns the anchor exactly, the mixers are the
/// identity, each pass re-runs the stock core on fresh caches). This also
/// pins per-layer core splitting == one range call, bit for bit.
#[test]
fn a_zero_init_adapter_is_stock_bit_identical_at_every_t() {
    let (config, w) = small_model(13);
    let stock = stock_logits(&config, &w, &PROMPT);
    let ad = tiny_adapter(&config, &w, false, false);
    assert!(ad.gates_zero() && ad.lora_inert());
    for t in 2..=4 {
        let lg = looped(&config, &w, Some(&ad), &PROMPT, t).unwrap();
        assert_eq!(bits(&lg), bits(&stock), "T={t}");
    }
}

/// Anti-vacuity: live gates move the logits at T = 2, and T = 2 ≠ T = 3
/// (the identities above are not a driver that ignores the adapter).
#[test]
fn live_gates_move_the_logits_and_t_matters() {
    let (config, w) = small_model(17);
    let stock = stock_logits(&config, &w, &PROMPT);
    let ad = tiny_adapter(&config, &w, true, false);
    let t2 = looped(&config, &w, Some(&ad), &PROMPT, 2).unwrap();
    let t3 = looped(&config, &w, Some(&ad), &PROMPT, 3).unwrap();
    let dist = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    assert!(dist(&t2, &stock) > 1e-4, "T=2 must differ from stock");
    assert!(dist(&t3, &t2) > 1e-4, "T=3 must differ from T=2");
    assert!(t2.iter().chain(&t3).all(|x| x.is_finite()));
    // determinism: a re-run is bit-identical
    let again = looped(&config, &w, Some(&ad), &PROMPT, 2).unwrap();
    assert_eq!(bits(&again), bits(&t2));
}

#[test]
fn refusals_are_loud() {
    let (config, w) = small_model(19);
    let inert = tiny_adapter(&config, &w, true, false);
    let live = tiny_adapter(&config, &w, true, true);
    let refused = |r: Result<Vec<f32>, LoopAdapterError>, why: &str| match r {
        Err(LoopAdapterError::Refused(m)) => assert!(m.contains(why), "{m}"),
        other => panic!(
            "expected a refusal naming {why:?}, got {:?}",
            other.map(|v| v.len())
        ),
    };
    refused(looped(&config, &w, None, &PROMPT, 2), "SMELT");
    assert!(
        looped(&config, &w, Some(&live), &PROMPT, 2).is_ok(),
        "T0b hook lifts the refusal"
    );
    refused(looped(&config, &w, Some(&inert), &PROMPT, 5), "max_passes");
    refused(looped(&config, &w, Some(&inert), &PROMPT, 0), "T must be");
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut scratch = HybridForwardScratch::new(&config);
    refused(
        looped_prefill_logits(
            &w,
            &config,
            Some(&inert),
            1..4,
            &PROMPT,
            2,
            &mut scratch,
            &rope,
        ),
        "adapter core",
    );
}

/// The geometry guard: a LoRA that does not wrap the base projection's
/// exact `(in, out)` refuses (the hook would slice the wrong rows).
#[test]
fn a_mismatched_lora_geometry_refuses() {
    let (config, w) = small_model(23);
    let mut ad = tiny_adapter(&config, &w, false, true);
    let mut coda: Vec<LayerLoras> = ad.coda_loras.to_vec();
    coda[0].slots[0].1.out_dim += 1;
    ad.coda_loras = coda.into();
    match looped(&config, &w, Some(&ad), &PROMPT, 2) {
        Err(LoopAdapterError::Refused(m)) => assert!(m.contains("base projection"), "{m}"),
        other => panic!(
            "expected a geometry refusal, got {:?}",
            other.map(|v| v.len())
        ),
    }
}

/// `HybridDims::from_config` names the shapes the weights actually carry.
#[test]
fn from_config_matches_the_built_projections() {
    let (config, w) = small_model(29);
    let d = HybridDims::from_config(&config);
    for (l, layer) in w.layers.iter().enumerate() {
        for &t in LoraTarget::for_layer(w.layer_types[l]) {
            let p = base_proj(layer, t);
            assert_eq!((p.cols(), p.rows()), t.dims(&d), "layer {l} {}", t.key());
        }
    }
}

fn base_proj(layer: &DeltaNetLayerWeights, t: LoraTarget) -> &crate::deltanet::weights::Proj {
    match t {
        LoraTarget::GdnInProjQkv => &layer.in_proj_qkv,
        LoraTarget::GdnInProjA => &layer.in_proj_a,
        LoraTarget::GdnInProjB => &layer.in_proj_b,
        LoraTarget::GdnOutProj => &layer.out_proj,
        LoraTarget::AttnQ => &layer.attn_wq,
        LoraTarget::AttnK => &layer.attn_wk,
        LoraTarget::AttnV => &layer.attn_wv,
        LoraTarget::AttnO => &layer.attn_wo,
        LoraTarget::MlpUp => &layer.up_proj,
        LoraTarget::MlpDown => &layer.down_proj,
    }
}

fn base_proj_mut(
    layer: &mut DeltaNetLayerWeights,
    t: LoraTarget,
) -> &mut crate::deltanet::weights::Proj {
    match t {
        LoraTarget::GdnInProjQkv => &mut layer.in_proj_qkv,
        LoraTarget::GdnInProjA => &mut layer.in_proj_a,
        LoraTarget::GdnInProjB => &mut layer.in_proj_b,
        LoraTarget::GdnOutProj => &mut layer.out_proj,
        LoraTarget::AttnQ => &mut layer.attn_wq,
        LoraTarget::AttnK => &mut layer.attn_wk,
        LoraTarget::AttnV => &mut layer.attn_wv,
        LoraTarget::AttnO => &mut layer.attn_wo,
        LoraTarget::MlpUp => &mut layer.up_proj,
        LoraTarget::MlpDown => &mut layer.down_proj,
    }
}

/// `W += scale · B · diag(gate) · A` — the merged-weight twin of
/// `PassLora::add_into` (f64 accumulation, rounded once).
fn merge_into(w: &mut crate::deltanet::weights::Proj, l: &PassLora, slots: Option<(usize, usize)>) {
    let r = l.rank;
    let gate: Vec<f64> = (0..r)
        .map(|k| match (slots, l.pass_delta.is_empty()) {
            (Some((pi, ri)), false) => {
                1.0 + l.pass_delta[pi * r + k] as f64 + l.rem_delta[ri * r + k] as f64
            }
            _ => 1.0,
        })
        .collect();
    let data = w.dense_data_mut();
    for o in 0..l.out_dim {
        for i in 0..l.in_dim {
            let mut acc = 0.0f64;
            for (k, &g) in gate.iter().enumerate() {
                acc += l.b[o * r + k] as f64 * g * l.a[k * l.in_dim + i] as f64;
            }
            data[o * l.in_dim + i] += (l.scale as f64 * acc) as f32;
        }
    }
}

/// T0b correctness: with identity gates, a T = 2 run reduces to
/// `coda'(core'(prelude(x)))` where `'` = the LoRA merged into the base
/// weights (core at pass 1's slots, coda unconditioned). The hook
/// (`Wx + lora(x)`) must match the merged-weight stock forward
/// (`(W + ΔW)x`) to f32 rounding, on every wrapped projection kind
/// (the fixture's core and coda hold both GDN and attention layers).
#[test]
fn the_hooked_forward_matches_merged_weights() {
    let (config, w) = small_model(31);
    let ad = tiny_adapter(&config, &w, false, true);
    assert!(ad.gates_zero() && !ad.lora_inert());
    let hooked = looped(&config, &w, Some(&ad), &PROMPT, 2).unwrap();

    let (_, mut merged) = small_model(31);
    let slots = Some(ad.cfg.pass_slots(1, 2));
    for (i, ls) in ad.core_loras.iter().enumerate() {
        for (t, l) in &ls.slots {
            merge_into(
                base_proj_mut(&mut merged.layers[CORE.start + i], *t),
                l,
                slots,
            );
        }
    }
    for (i, ls) in ad.coda_loras.iter().enumerate() {
        for (t, l) in &ls.slots {
            merge_into(base_proj_mut(&mut merged.layers[CORE.end + i], *t), l, None);
        }
    }
    let want = stock_logits(&config, &merged, &PROMPT);
    let stock = stock_logits(&config, &w, &PROMPT);
    let max_abs = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    };
    let moved = max_abs(&want, &stock);
    let err = max_abs(&hooked, &want);
    assert!(
        moved > 1e-3,
        "the LoRA must move the logits (moved {moved})"
    );
    assert!(
        err < moved * 1e-3,
        "hooked vs merged err {err} (moved {moved})"
    );
    assert!(hooked.iter().all(|x| x.is_finite()));
}

/// Anti-vacuity for the hook's arming law: the core LoRA is pass-conditioned
/// (T = 2 ≠ T = 3 with zero gates), and an inert LoRA is skipped bit-exactly.
#[test]
fn the_core_lora_is_pass_conditioned() {
    let (config, w) = small_model(37);
    let ad = tiny_adapter(&config, &w, false, true);
    let t2 = looped(&config, &w, Some(&ad), &PROMPT, 2).unwrap();
    let t3 = looped(&config, &w, Some(&ad), &PROMPT, 3).unwrap();
    assert_ne!(bits(&t2), bits(&t3), "slots differ between T=2 and T=3");
    let again = looped(&config, &w, Some(&ad), &PROMPT, 3).unwrap();
    assert_eq!(bits(&again), bits(&t3), "deterministic");
}

const SEQ: [usize; 8] = [1, 100, 200, 300, 41, 7, 450, 13];

/// Run `SEQ` through one session as a `head`-token prompt chunk followed by
/// one-token decode steps; returns the logits after every step.
fn stepped(
    config: &Config,
    w: &QwenDeltaNetWeights,
    ad: Option<&LoopAdapter>,
    t: usize,
    head: usize,
) -> Vec<Vec<f32>> {
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(config));
    let mut scratch = HybridForwardScratch::new(config);
    let mut s = LoopedSession::new(w, config, ad, CORE, t, head, SEQ.len()).unwrap();
    let mut out = vec![s.step(&SEQ[..head], &mut scratch, &rope).unwrap().to_vec()];
    for &tok in &SEQ[head..] {
        out.push(s.step(&[tok], &mut scratch, &rope).unwrap().to_vec());
    }
    assert_eq!(s.pos(), SEQ.len());
    out
}

/// T0c gate: a prompt chunk + one-token decode steps ≡ one whole-sequence
/// looped prefill, bit for bit, at every T with a LIVE adapter (gates AND
/// LoRA) — per-pass caches continue across steps, and every adapter op is
/// row-local. Every intermediate step also equals the whole prefill of its
/// prefix (the decode logits are the looped model's, not a drift).
#[test]
fn looped_decode_steps_equal_the_whole_sequence_prefill() {
    let (config, w) = small_model(41);
    let ad = tiny_adapter(&config, &w, true, true);
    for t in 1..=3 {
        let steps = stepped(&config, &w, Some(&ad), t, 3);
        for (k, got) in steps.iter().enumerate() {
            let want = looped(&config, &w, Some(&ad), &SEQ[..3 + k], t).unwrap();
            assert_eq!(bits(got), bits(&want), "T={t} prefix {}", 3 + k);
        }
    }
}

/// T = 1 stepping is the stock model: the stock prefill over each prefix,
/// and the stock per-token decode body after a stock prompt prefill.
#[test]
fn t1_stepping_is_the_stock_decode() {
    let (config, w) = small_model(43);
    let steps = stepped(&config, &w, None, 1, 4);
    for (k, got) in steps.iter().enumerate() {
        let want = stock_logits(&config, &w, &SEQ[..4 + k]);
        assert_eq!(bits(got), bits(&want), "prefix {}", 4 + k);
    }
    // the incumbent decode body after a stock prefill of SEQ[..4]
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut scratch = HybridForwardScratch::new(&config);
    let mut cache = HybridCache::with_layer_types_bounded(&config, &w.layer_types, SEQ.len());
    let mut ctx = PrefillContext::new(&config, 4);
    let mut logits = vec![0.0f32; config.vocab_size];
    prefill_qwen_deltanet_into(
        &w,
        &config,
        &mut cache,
        &SEQ[..4],
        &mut scratch,
        &rope,
        &mut ctx,
        &mut logits,
        None,
    );
    let mut x = vec![0.0f32; config.vocab_size.max(config.n_embd)];
    for (k, &tok) in SEQ[4..].iter().enumerate() {
        let got = crate::deltanet::forward_qwen_deltanet(
            &mut x,
            &w,
            &mut cache,
            tok,
            4 + k,
            &config,
            &mut scratch,
            &rope,
        )
        .to_vec();
        let d = got
            .iter()
            .zip(&steps[1 + k])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(d < 1e-5, "decode step {k}: max |Δ| {d}");
    }
}

/// Step capacity is enforced loudly.
#[test]
fn session_capacity_refuses() {
    let (config, w) = small_model(47);
    let rope = RopeFreqTable::new(config.rope_theta, effective_rotary_dim(&config));
    let mut scratch = HybridForwardScratch::new(&config);
    let mut s = LoopedSession::new(&w, &config, None, CORE, 1, 2, 3).unwrap();
    assert!(
        s.step(&SEQ[..3], &mut scratch, &rope).is_err(),
        "chunk > capacity"
    );
    s.step(&SEQ[..2], &mut scratch, &rope).unwrap();
    s.step(&SEQ[2..3], &mut scratch, &rope).unwrap();
    assert!(
        s.step(&SEQ[3..4], &mut scratch, &rope).is_err(),
        "positions full"
    );
    assert!(LoopedSession::new(&w, &config, None, CORE, 1, 4, 3).is_err());
}

/// The load-time re-lay follows OUR forward's V-head order: grouped V head
/// `k·rep + r` (MLX/HF `repeat`) becomes tiled head `r·n_k + k`
/// (`expand_heads_into`). Checked on the LoRA OUTPUTS, not the storage: the
/// remapped `in_proj_qkv`/`a`/`b` LoRAs emit the grouped outputs in tiled
/// row order (Q/K rows untouched), and the remapped `out_proj` LoRA fed the
/// tiled input equals the original fed the grouped input.
#[test]
fn tiled_remap_follows_the_forward_v_head_order() {
    let (nk, nv, hd) = (2usize, 6usize, 3usize);
    let rep = nv / nk;
    let dims = HybridDims {
        hidden: 5,
        gdn_qkv_out: 2 * nk * hd + nv * hd,
        gdn_ab_out: nv,
        gdn_value_dim: nv * hd,
        attn_q_out: 8,
        attn_kv_out: 4,
        attn_o_in: 4,
        mlp_hidden: 6,
        gdn_k_heads: nk,
        gdn_v_heads: nv,
    };
    let (_, w) = small_model(53);
    let mut g = lcg(5);
    let grouped = LoopAdapter::from_source(tiny_cfg(), &w.layer_types, &dims, |_, shape| {
        (0..shape.iter().product::<usize>()).map(|_| g()).collect()
    })
    .unwrap();
    let before: Vec<LayerLoras> = grouped.core_loras.to_vec();
    let tiled = grouped.into_tiled_v_heads(&dims);
    let tiled_head = |gh: usize| (gh % rep) * nk + gh / rep;
    let run = |l: &PassLora, x: &[f32]| {
        let mut y = vec![0.0f32; l.out_dim];
        l.add_into(x, Some((1, 0)), &mut vec![0.0; l.rank], &mut y);
        y
    };
    let mut seen = 0;
    for (lg, lt) in before.iter().zip(tiled.core_loras.iter()) {
        for ((t, pg), (_, pt)) in lg.slots.iter().zip(&lt.slots) {
            let x: Vec<f32> = (0..pg.in_dim).map(|_| g()).collect();
            match t {
                LoraTarget::GdnInProjQkv | LoraTarget::GdnInProjA | LoraTarget::GdnInProjB => {
                    let (yg, yt) = (run(pg, &x), run(pt, &x));
                    let (off, seg) = match t {
                        LoraTarget::GdnInProjQkv => (2 * nk * hd, hd),
                        _ => (0, 1),
                    };
                    assert_eq!(bits(&yg[..off]), bits(&yt[..off]), "Q/K rows untouched");
                    for gh in 0..nv {
                        let (a, b) = (off + gh * seg, off + tiled_head(gh) * seg);
                        assert_eq!(
                            bits(&yg[a..a + seg]),
                            bits(&yt[b..b + seg]),
                            "{t:?} head {gh}"
                        );
                    }
                    seen += 1;
                }
                LoraTarget::GdnOutProj => {
                    let mut xt = vec![0.0f32; x.len()];
                    for gh in 0..nv {
                        let b = tiled_head(gh) * hd;
                        xt[b..b + hd].copy_from_slice(&x[gh * hd..(gh + 1) * hd]);
                    }
                    let (yg, yt) = (run(pg, &x), run(pt, &xt));
                    for (a, b) in yg.iter().zip(&yt) {
                        assert!((a - b).abs() < 1e-6, "out_proj {a} vs {b}");
                    }
                    seen += 1;
                }
                _ => assert_eq!(bits(&pg.b), bits(&pt.b), "{t:?} is layout-free"),
            }
        }
    }
    assert_eq!(
        seen, 4,
        "the fixture core holds one GDN layer (4 wrapped V-indexed LoRAs)"
    );
}

/// The real artifact: inventory, param count and the TRAINED state (gates
/// and LoRA moved off zero-init). Needs the 240 MB checkpoint, so it is
/// ignored by default. Run it with:
/// `RIIR_LOOP_ADAPTER_DIR=~/uzu27b/models/looped-qwen38-v3.1 cargo test --features loop_adapter --lib loop_adapter -- --ignored`
#[test]
#[ignore = "needs the 240 MB ckpt_200 artifact (RIIR_LOOP_ADAPTER_DIR)"]
fn the_real_ckpt_200_loads_and_is_trained() {
    let dir = std::env::var("RIIR_LOOP_ADAPTER_DIR")
        .expect("RIIR_LOOP_ADAPTER_DIR must name the artifact dir");
    let dir = Path::new(&dir);
    let json = std::fs::read_to_string(dir.join("ckpt_200.json")).unwrap();
    let cfg = LoopConfig::from_ckpt_json(&json).unwrap();
    assert_eq!(cfg, LoopConfig::from_ckpt_json(CKPT_200_JSON).unwrap());
    let ad = LoopAdapter::load(
        &dir.join("ckpt_200.safetensors"),
        cfg,
        &qwen38_types(64),
        &HybridDims::QWEN38_27B,
    )
    .unwrap();
    assert_eq!(ad.num_params(), 62_853_632);
    assert_eq!(ad.mixers.len(), 16);
    assert_eq!(ad.coda_loras.len(), 12);
    assert!(!ad.gates_zero(), "a trained checkpoint has moved gates");
    assert!(!ad.lora_inert(), "a trained checkpoint has non-zero LoRA B");
    assert!(ad.entry.entry_a.iter().all(|x| x.is_finite()));
}
