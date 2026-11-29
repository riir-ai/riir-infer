#![cfg(all(feature = "i1254_fit", feature = "deltanet_ternary_inference"))]
//! Issue 1254 A2 — the ternary mutate seam + the ternary swap-forward
//! gates (synthetic Bonsai-2 contract, 4 layers / n_embd 1024, unfolded).
//!
//! 1. **G1 identity**: the replace seam
//!    (`forward_qwen_deltanet_ternary_with_replace`) armed with the
//!    layer's OWN captured post-layer residual is BIT-IDENTICAL to the
//!    plain forward — the armed token's logits AND the whole greedy
//!    window (the stage-split parity law: same body code, two legs).
//! 2. **Engagement** (the Issue-1124 lesson — prove the arm is reached
//!    before any A/B): a perturbed replace state moves the armed token's
//!    logits.
//! 3. **Arm law** (`TernarySwapForward`): armed at a position that never
//!    fires is token-identical to the unarmed window; armed with the own
//!    state reproduces the unarmed window (full-path identity); armed
//!    with a perturbed state diverges.
//! 4. **Refusals**: a replace at the last layer refuses loud (the
//!    continue-through leg would be empty); a short replace state
//!    refuses loud.

#[path = "common/synth_bonsai2.rs"]
mod synth;

use std::sync::OnceLock;

use synth::*;

use riir_infer_core::deltanet::QwenDeltaNetTernaryWeights;
use riir_infer_core::deltanet::forward::{HybridCache, HybridForwardScratch};
use riir_infer_core::deltanet::ternary_forward::{
    forward_qwen_deltanet_ternary, forward_qwen_deltanet_ternary_with_capture,
    forward_qwen_deltanet_ternary_with_replace,
};
use riir_infer_core::gguf_loader::{GgufFile, load_qwen_deltanet_ternary_weights_gguf};
use riir_infer_core::i1254_capture::depth_band;
use riir_infer_core::i1254_eval::{SwapForward, TernarySwapForward};
use riir_infer_core::rope::RopeFreqTable;
use riir_infer_core::tokenizer::BpeTokenizer;
use riir_infer_core::types::Config;

/// depth_band(4) = [1, 2] — the synthetic model's 22–38% band.
const BAND_LAYER: usize = 1;

struct Synth {
    config: Config,
    weights: QwenDeltaNetTernaryWeights,
    tok: BpeTokenizer,
}

static SYNTH: OnceLock<Synth> = OnceLock::new();

fn synth_model() -> &'static Synth {
    SYNTH.get_or_init(|| {
        let mut meta = synth_metadata(false);
        // A minimal tokenizer so the swap forward's eos law is real (the
        // gates never encode text — token ids are hand-picked below; the
        // eos id only shapes the greedy window's stop).
        meta.push((
            "tokenizer.ggml.model".to_string(),
            Val::Str("gpt2".to_string()),
        ));
        meta.push((
            "tokenizer.ggml.tokens".to_string(),
            Val::ArrStr(vec![
                "<unk>".to_string(),
                "<eos>".to_string(),
                " t0".to_string(),
                " t1".to_string(),
                " t2".to_string(),
                " t3".to_string(),
                " t4".to_string(),
            ]),
        ));
        meta.push((
            "tokenizer.ggml.merges".to_string(),
            Val::ArrStr(vec!["t 0".to_string()]),
        ));
        meta.push(("tokenizer.ggml.eos_token_id".to_string(), Val::U64(1)));
        let bytes = build_gguf(&meta, &synth_tensors_bonsai2());
        let path = write_tmp("i1254_a2_synth", &bytes);
        let (mut config, weights) =
            load_qwen_deltanet_ternary_weights_gguf(&path).expect("load synth ternary");
        // The Issue-929 clamp law, same as the run plane.
        config.block_size = 512;
        let gguf = GgufFile::open(&path).expect("reopen synth");
        let tok = BpeTokenizer::from_gguf(&gguf).expect("synth tokenizer");
        Synth {
            config,
            weights,
            tok,
        }
    })
}

/// The prompt + greedy decode loop, one of three postures: plain
/// (capture optional, armed only at `subj_pos` — the P3 capture shape)
/// or the replace seam armed at `subj_pos`.
enum Arm<'a> {
    Plain {
        band_keys: Option<&'a mut [Vec<f32>]>,
    },
    Replace {
        layer: usize,
        state: &'a [f32],
    },
}

fn run_prompt_window(m: &Synth, tokens: &[usize], subj_pos: usize, arm: Arm<'_>) -> Vec<usize> {
    run_prompt(m, tokens, subj_pos, arm).0
}

fn run_prompt(
    m: &Synth,
    tokens: &[usize],
    subj_pos: usize,
    mut arm: Arm<'_>,
) -> (Vec<usize>, Vec<f32>) {
    let layer_types = m.weights.layer_types.clone();
    let cache =
        &mut HybridCache::with_layer_types_bounded(&m.config, &layer_types, m.config.block_size);
    let scratch = &mut HybridForwardScratch::new(&m.config);
    let rope = RopeFreqTable::new(
        m.config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&m.config),
    );
    let mut buf = vec![0.0f32; m.config.vocab_size.max(m.config.n_embd)];
    let mut out_len = buf.len();
    for (pos, &t) in tokens.iter().enumerate() {
        let out = match &mut arm {
            Arm::Plain { band_keys } => {
                let capture = if pos == subj_pos {
                    band_keys.as_deref_mut()
                } else {
                    None
                };
                forward_qwen_deltanet_ternary_with_capture(
                    &mut buf, &m.weights, cache, t, pos, &m.config, scratch, &rope, capture,
                )
            }
            Arm::Replace { layer, state } => {
                let layer = *layer;
                let state: &[f32] = state;
                if pos == subj_pos {
                    forward_qwen_deltanet_ternary_with_replace(
                        &mut buf, &m.weights, cache, t, pos, &m.config, scratch, &rope, layer,
                        state,
                    )
                } else {
                    forward_qwen_deltanet_ternary(
                        &mut buf, &m.weights, cache, t, pos, &m.config, scratch, &rope,
                    )
                }
            }
        };
        out_len = out.len();
    }
    let last_logits = buf[..out_len].to_vec();
    let mut gen_toks: Vec<usize> = Vec::with_capacity(8);
    let mut next = argmax(&last_logits);
    for _ in 0..8 {
        if next == m.tok.eos_id() {
            break;
        }
        gen_toks.push(next);
        let pos = tokens.len() + gen_toks.len() - 1;
        let out = forward_qwen_deltanet_ternary(
            &mut buf, &m.weights, cache, next, pos, &m.config, scratch, &rope,
        );
        next = argmax(out);
    }
    (gen_toks, last_logits)
}

fn argmax(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best
}

/// The band-shaped capture buffer (the P3 capture call's shape).
fn empty_band(m: &Synth) -> Vec<Vec<f32>> {
    let band = depth_band(m.config.n_layer);
    vec![vec![0.0f32; m.config.n_embd]; band.len()]
}

// ── gate 1: the replace seam's identity (bit-exact) ─────────────────────

#[test]
fn a2_replace_identity_own_state_bit_identical() {
    let m = synth_model();
    let tokens = vec![10usize, 20, 30, 40];
    let subj = tokens.len() - 1;
    let mut band = empty_band(m);
    let plain_win = run_prompt_window(
        m,
        &tokens,
        subj,
        Arm::Plain {
            band_keys: Some(&mut band),
        },
    );
    let band_idx = depth_band(m.config.n_layer)
        .iter()
        .position(|&l| l == BAND_LAYER)
        .expect("BAND_LAYER in band");
    let captured = band[band_idx].clone();
    // Armed with the layer's OWN captured residual — the stage split must
    // compose back into the plain forward, bit-exact, window included.
    let own_win = run_prompt_window(
        m,
        &tokens,
        subj,
        Arm::Replace {
            layer: BAND_LAYER,
            state: &captured,
        },
    );
    assert_eq!(
        plain_win, own_win,
        "the replace seam armed with the own captured state diverged from the plain \
         forward — the stage split is not composition-exact"
    );
}

// ── gate 2: engagement (the arm is reached) ─────────────────────────────

#[test]
fn a2_replace_perturbed_state_engages() {
    let m = synth_model();
    let tokens = vec![10usize, 20, 30, 40];
    let subj = tokens.len() - 1;
    let (_plain_last, plain_logits) = run_prompt(m, &tokens, subj, Arm::Plain { band_keys: None });
    let mut swapped_logits: Option<Vec<f32>> = None;
    for scale in [17.0f32, 64.0, 256.0, 1024.0] {
        let mut perturbed = vec![0.0f32; m.config.n_embd];
        perturbed[0] += scale;
        let (_win, logits) = run_prompt(
            m,
            &tokens,
            subj,
            Arm::Replace {
                layer: BAND_LAYER,
                state: &perturbed,
            },
        );
        if logits != plain_logits {
            swapped_logits = Some(logits);
            break;
        }
    }
    let swapped_logits = swapped_logits.expect(
        "no perturbation in the swept ladder moved the window — the seam was never \
         reached (the Issue-1124 engagement law)",
    );
    assert_ne!(
        plain_logits, swapped_logits,
        "a perturbed replace state produced the plain window — the seam was never reached \
         (the Issue-1124 engagement law)"
    );
}

// ── gate 3: the swap forward's arm law ──────────────────────────────────

#[test]
fn a2_swap_forward_arm_law() {
    let m = synth_model();
    let fwd = TernarySwapForward {
        config: &m.config,
        weights: &m.weights,
        tok: &m.tok,
    };
    // Deterministic variant scan: the first prompt whose unarmed window is
    // non-empty AND whose zeros-replaced armed window diverges. A fixture
    // pathology (every arm argmaxing straight to eos) refuses loud, never
    // silently passes.
    let mut chosen: Option<(Vec<usize>, Vec<usize>)> = None;
    for v in 0..16usize {
        let tokens = vec![10 + v, 20, 30, 40 + v];
        let subj = tokens.len() - 1;
        let plain = fwd.generate_window_plain(&tokens);
        if plain.is_empty() {
            continue;
        }
        let zeros = vec![0.0f32; m.config.n_embd];
        let armed = fwd.generate_window(&tokens, subj, Some(BAND_LAYER), Some(&zeros));
        if armed != plain {
            chosen = Some((tokens, plain));
            break;
        }
    }
    let Some((tokens, plain)) = chosen else {
        panic!(
            "no non-degenerate prompt variant in 16 — the synth fixture's windows are \
                degenerate (every arm hits eos); the gate refuses, never silently passes"
        )
    };
    let subj = tokens.len() - 1;

    // (a) armed-but-never-firing is token-identical to the unarmed window.
    let zeros = vec![0.0f32; m.config.n_embd];
    let never = fwd.generate_window(&tokens, usize::MAX, Some(BAND_LAYER), Some(&zeros));
    assert_eq!(
        plain, never,
        "an armed-but-never-firing swap diverged from the unarmed window — the arm law"
    );

    // (b) armed with the layer's OWN captured state reproduces the plain
    // window (the full-path identity through the swap forward).
    let mut band = empty_band(m);
    let _ = run_prompt_window(
        m,
        &tokens,
        subj,
        Arm::Plain {
            band_keys: Some(&mut band),
        },
    );
    let band_idx = depth_band(m.config.n_layer)
        .iter()
        .position(|&l| l == BAND_LAYER)
        .expect("BAND_LAYER in band");
    let captured = band[band_idx].clone();
    let own = fwd.generate_window(&tokens, subj, Some(BAND_LAYER), Some(&captured));
    assert_eq!(
        plain, own,
        "the swap forward armed with the own state diverged from the plain window"
    );
}

// ── gate 4: the refusals ────────────────────────────────────────────────

#[test]
#[should_panic(expected = "replace_layer")]
fn a2_replace_at_last_layer_refuses() {
    let m = synth_model();
    let layer_types = m.weights.layer_types.clone();
    let cache =
        &mut HybridCache::with_layer_types_bounded(&m.config, &layer_types, m.config.block_size);
    let scratch = &mut HybridForwardScratch::new(&m.config);
    let rope = RopeFreqTable::new(
        m.config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&m.config),
    );
    let mut buf = vec![0.0f32; m.config.vocab_size.max(m.config.n_embd)];
    let state = vec![0.0f32; m.config.n_embd];
    let _ = forward_qwen_deltanet_ternary_with_replace(
        &mut buf,
        &m.weights,
        cache,
        3,
        0,
        &m.config,
        scratch,
        &rope,
        m.config.n_layer - 1,
        &state,
    );
}

#[test]
#[should_panic(expected = "replace_state len")]
fn a2_replace_short_state_refuses() {
    let m = synth_model();
    let layer_types = m.weights.layer_types.clone();
    let cache =
        &mut HybridCache::with_layer_types_bounded(&m.config, &layer_types, m.config.block_size);
    let scratch = &mut HybridForwardScratch::new(&m.config);
    let rope = RopeFreqTable::new(
        m.config.rope_theta,
        riir_infer_core::deltanet::forward::effective_rotary_dim(&m.config),
    );
    let mut buf = vec![0.0f32; m.config.vocab_size.max(m.config.n_embd)];
    let state = vec![0.0f32; 8];
    let _ = forward_qwen_deltanet_ternary_with_replace(
        &mut buf, &m.weights, cache, 3, 0, &m.config, scratch, &rope, BAND_LAYER, &state,
    );
}
