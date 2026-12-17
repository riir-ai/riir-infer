//! The shift-census fixture battery (Issue 1324 T1a, `shift_census`).
//!
//! Hermetic gates over a tiny seeded hybrid model — the whole swap machinery
//! proven without any checkpoint: determinism ×2, fresh/consumed bit-identity,
//! the score-pass recomputation, disarm-inert, the DeltaNet-arm refusal, and
//! the shift actually MOVING logits (the non-vacuity guard — zero weights or
//! a broken swap would read all-equal and these gates must catch that).
//!
//! Determinism law: integer LCG fill (no RNG crate), teacher-forced fixed
//! token stream, sequential folds. Same seed → same bits on every platform.
//!
//! Instrument-grade — never a serving path; feature-off compiles this module
//! out entirely.

use crate::deltanet::shift_census::{
    consumed_matches_shifted_of, fa_layers, run_census, run_posture, NeedleSet, PostureResult,
    ShiftCensusState, SuiteTokens,
};
use crate::deltanet::weights::{Proj, QwenDeltaNetWeights};
use crate::rope::RopeFreqTable;
use crate::types::{Config, DeltaNetLayerType};

/// One gate's verdict: the name plus whether it passed (a false fails the
/// battery loudly — the count floors read the length, the verdicts the truth).
#[derive(Debug, Clone)]
pub struct GateResult {
    pub name: &'static str,
    pub ok: bool,
    pub detail: String,
}

/// The tiny hybrid config: [DeltaNet, Attention, DeltaNet, Attention] with
/// shrunk dims (the `deltanet::unit_test_config` shape, mirrored here because
/// that helper is `#[cfg(test)]` and this module is feature-gated).
pub fn fixture_config() -> Config {
    let mut config = Config::qwen_deltanet(
        4,
        vec![
            DeltaNetLayerType::DeltaNet,
            DeltaNetLayerType::Attention,
            DeltaNetLayerType::DeltaNet,
            DeltaNetLayerType::Attention,
        ],
    );
    config.vocab_size = 256;
    config.block_size = 64;
    config.n_embd = 64;
    config.n_head = 4;
    config.head_dim = 16;
    config.n_kv_head = 2;
    config.mlp_hidden = 128;
    config.bos_token = 1;
    config.deltanet_linear_head_dim = 8;
    config.deltanet_linear_n_heads = 2;
    config.deltanet_linear_n_value_heads = 2;
    config.deltanet_conv_kernel_size = 4;
    config
}

/// Deterministic weight fill (the `fill_random_weights` convention mirrored:
/// near-zero projections, gamma ≈ 0.5–1.0, `a_log` ≈ −1). Zero weights make
/// every forward degenerate (all-zero logits through zero norm gammas) and
/// every canary vacuous — the fill is load-bearing.
pub fn fill_weights(weights: &mut QwenDeltaNetWeights, seed: u64) {
    fn fill_proj(proj: &mut Proj, next: &mut impl FnMut() -> f32) {
        for v in proj.dense_data_mut() {
            *v = next();
        }
    }
    let mut s = seed | 1;
    let mut next = move || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 40) as f32 / (1u64 << 24) as f32) * 0.04 - 0.02
    };
    for v in weights.wte.iter_mut() {
        *v = next();
    }
    for v in weights.final_norm.iter_mut() {
        *v = 0.5 + 0.5 * next().abs();
    }
    fill_proj(&mut weights.lm_head, &mut next);
    for layer in &mut weights.layers {
        for proj in [
            &mut layer.attn_wq,
            &mut layer.attn_wk,
            &mut layer.attn_wv,
            &mut layer.attn_wo,
            &mut layer.in_proj_qkv,
            &mut layer.in_proj_a,
            &mut layer.in_proj_b,
            &mut layer.in_proj_z,
            &mut layer.out_proj,
            &mut layer.gate_proj,
            &mut layer.up_proj,
            &mut layer.down_proj,
        ] {
            fill_proj(proj, &mut next);
        }
        for norms in [
            layer.attn_q_norm.as_mut_slice(),
            layer.attn_k_norm.as_mut_slice(),
            layer.linear_norm.as_mut_slice(),
            layer.input_norm.as_mut_slice(),
            layer.post_attn_norm.as_mut_slice(),
        ] {
            for x in norms.iter_mut() {
                *x = 0.5 + 0.5 * next().abs();
            }
        }
        for x in layer.conv1d_weight.iter_mut() {
            *x = next();
        }
        for x in layer.a_log.iter_mut() {
            *x = -1.0 + next();
        }
        for x in layer.dt_bias.iter_mut() {
            *x = next();
        }
    }
}

/// The fixture's synthetic teacher-forced token stream (deterministic walk
/// over the shrunk vocab — no tokenizer dependency in the battery).
fn fixture_tokens(len: usize, vocab: usize) -> Vec<usize> {
    let mut s = 0x5eed_1324_u64;
    (0..len)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as usize) % vocab
        })
        .collect()
}

fn fixture_rope(config: &Config) -> RopeFreqTable {
    RopeFreqTable::new(
        config.rope_theta,
        crate::deltanet::forward::effective_rotary_dim(config),
    )
}

/// A fixture posture result bundle for one battery scenario.
struct FixtureRun {
    base: PostureResult,
    repeat: PostureResult,
    shifted: Vec<PostureResult>,
    unarmed: PostureResult,
}

fn fixture_runs(
    weights: &QwenDeltaNetWeights,
    config: &Config,
    rope: &RopeFreqTable,
    tokens: &[usize],
) -> Result<FixtureRun, String> {
    let layer_types = &weights.layer_types;
    let fa = fa_layers(layer_types);
    let suites = SuiteTokens {
        corpus: tokens,
        needles: &[],
    };
    let base = run_posture(
        weights,
        config,
        layer_types,
        rope,
        &suites,
        &fa,
        false,
        true,
    )?;
    let repeat = run_posture(
        weights,
        config,
        layer_types,
        rope,
        &suites,
        &fa,
        false,
        true,
    )?;
    let mut shifted = Vec::with_capacity(fa.len());
    for &l in &fa {
        shifted.push(run_posture(
            weights,
            config,
            layer_types,
            rope,
            &suites,
            &[l],
            true,
            true,
        )?);
    }
    let unarmed = run_posture(
        weights,
        config,
        layer_types,
        rope,
        &suites,
        &[],
        false,
        false,
    )?;
    Ok(FixtureRun {
        base,
        repeat,
        shifted,
        unarmed,
    })
}

/// The full battery. Every gate must pass — a false is a loud failure.
pub fn run_all() -> Result<Vec<GateResult>, String> {
    let config = fixture_config();
    let rope = fixture_rope(&config);
    let mut weights = QwenDeltaNetWeights::zeros(&config);
    fill_weights(&mut weights, 0x1324);
    let layer_types = weights.layer_types.clone();
    let fa = fa_layers(&layer_types);
    let tokens = fixture_tokens(48, config.vocab_size);
    let runs = fixture_runs(&weights, &config, &rope, &tokens)?;
    let mut gates: Vec<GateResult> = Vec::new();

    // --- gate 1: determinism ×2 (records + logits digest + NLL bits) ---
    {
        let ok = runs.repeat.corpus_pooled_nll.to_bits() == runs.base.corpus_pooled_nll.to_bits()
            && runs.repeat.logits_digest == runs.base.logits_digest
            && runs.repeat.records.len() == runs.base.records.len()
            && runs
                .repeat
                .records
                .iter()
                .zip(runs.base.records.iter())
                .all(|(a, b)| a.bits_eq(b));
        gates.push(GateResult {
            name: "determinism_double_run",
            ok,
            detail: format!(
                "nll_bits_eq={} digest_eq={} records_eq={}",
                runs.repeat.corpus_pooled_nll.to_bits() == runs.base.corpus_pooled_nll.to_bits(),
                runs.repeat.logits_digest == runs.base.logits_digest,
                runs.repeat
                    .records
                    .iter()
                    .zip(runs.base.records.iter())
                    .all(|(a, b)| a.bits_eq(b))
            ),
        });
    }

    // --- gate 2: fresh bit-identity (capture vs shift, every FA layer) ---
    {
        let mut all_ok = runs.shifted.len() == fa.len();
        for (slot, shift_run) in runs.shifted.iter().enumerate() {
            let a = &runs.base.records[slot];
            let b = shift_run
                .records
                .first()
                .ok_or("fixture: shift run missing record")?;
            let q = config.n_head * config.head_dim;
            let ok = a.fresh.len() == b.fresh.len()
                && b.fresh.len() == q * tokens.len()
                && a.fresh
                    .iter()
                    .zip(b.fresh.iter())
                    .all(|(x, y)| x.to_bits() == y.to_bits());
            all_ok &= ok;
        }
        gates.push(GateResult {
            name: "fresh_shift_invariance",
            ok: all_ok,
            detail: format!("fa_layers={} rows_per_layer={}", fa.len(), tokens.len()),
        });
    }

    // --- gate 3: consumed == previous step's consumed (register law) —
    //     THE shared helper home (run_census calls the same fn) ---
    {
        let q = config.n_head * config.head_dim;
        let mut all_ok = runs.shifted.len() == fa.len();
        for (slot, shift_run) in runs.shifted.iter().enumerate() {
            let cap = &runs.base.records[slot];
            let sh = shift_run
                .records
                .first()
                .ok_or("fixture: shift run missing record")?;
            all_ok &= consumed_matches_shifted_of(sh, cap, q);
        }
        gates.push(GateResult {
            name: "consumed_is_previous",
            ok: all_ok,
            detail: format!(
                "consumed[0]==capture.consumed[0] and consumed[t]==capture.consumed[t-1] for {} FA layers",
                fa.len()
            ),
        });
    }

    // --- gate 4: score-pass recomputation (the Q-capture cross-check) ---
    {
        let ok = runs.base.score_pass_ok.len() == fa.len()
            && runs.base.score_pass_ok.iter().all(|&ok| ok);
        gates.push(GateResult {
            name: "score_pass_recompute",
            ok,
            detail: format!("per-layer recompute ok: {:?}", runs.base.score_pass_ok),
        });
    }

    // --- gate 5: disarm-inert (armed-unshifted == unarmed, bit-identical) ---
    {
        let ok = runs.unarmed.logits_digest == runs.base.logits_digest
            && runs.unarmed.corpus_pooled_nll.to_bits() == runs.base.corpus_pooled_nll.to_bits();
        gates.push(GateResult {
            name: "disarm_inert",
            ok,
            detail: format!(
                "digest_eq={} nll_bits_eq={}",
                runs.unarmed.logits_digest == runs.base.logits_digest,
                runs.unarmed.corpus_pooled_nll.to_bits() == runs.base.corpus_pooled_nll.to_bits()
            ),
        });
    }

    // --- gate 6: DeltaNet-arm refuses typed ---
    {
        let err = ShiftCensusState::new_armed(
            &config,
            &layer_types,
            tokens.len(),
            true,
            &[0], // layer 0 is a DeltaNet layer in the fixture layout
        );
        let ok = err.is_err()
            && err
                .as_ref()
                .err()
                .map(|e| e.contains("DeltaNet"))
                .unwrap_or(false);
        gates.push(GateResult {
            name: "deltanet_arm_refuses",
            ok,
            detail: err.err().unwrap_or_else(|| "no refusal — BUG".to_string()),
        });
    }

    // --- gate 7: the shift actually moves logits (non-vacuity guard) ---
    //     A broken swap or degenerate weights would read all-equal digests;
    //     the fixture fill is non-degenerate by construction, so at least one
    //     FA layer's shift must change the step logits.
    {
        let any_moved = runs
            .shifted
            .iter()
            .any(|r| r.logits_digest != runs.base.logits_digest);
        gates.push(GateResult {
            name: "shift_moves_logits",
            ok: any_moved,
            detail: format!(
                "{}/{} shifted postures changed the logits digest",
                runs.shifted
                    .iter()
                    .filter(|r| r.logits_digest != runs.base.logits_digest)
                    .count(),
                fa.len()
            ),
        });
    }

    // --- gate 8: the shift changes the pooled NLL somewhere (quality axis
    //     is live — not exact zero damage on every layer) ---
    {
        let any_nll_move = runs
            .shifted
            .iter()
            .any(|r| r.corpus_pooled_nll.to_bits() != runs.base.corpus_pooled_nll.to_bits());
        gates.push(GateResult {
            name: "nll_axis_live",
            ok: any_nll_move,
            detail: "at least one shifted layer moved the pooled corpus NLL".to_string(),
        });
    }

    // --- gate 9: run_census END-TO-END on the fixture model — the census
    //     driver's own canary floor + verdict assembly, exercised hermetically
    //     (the real cell is the only other caller; this gate is why a driver
    //     bug can never again hide behind the fixture/driver split) ---
    {
        let suites = SuiteTokens {
            corpus: &tokens,
            needles: &[],
        };
        let meta = crate::deltanet::shift_census::CensusMeta {
            model_path: "fixture".to_string(),
            model_digest: "fixture".to_string(),
            corpus_digest: "fixture".to_string(),
            needle_digest: "fixture".to_string(),
            config_digest: "fixture".to_string(),
            window: tokens.len(),
            body: "fixture-dense",
        };
        let census = run_census(&weights, &config, &rope, &suites, meta);
        match census {
            Ok(c) => {
                let canaries_ok = c.canaries.determinism_x2
                    && c.canaries.score_pass
                    && c.canaries.fresh_bit_identity
                    && c.canaries.consumed_is_previous
                    && c.canaries.disarm_inert;
                let rows_ok = c.rows.len() == fa.len()
                    && c.rows.iter().map(|r| r.layer_idx).collect::<Vec<_>>() == fa;
                gates.push(GateResult {
                    name: "run_census_end_to_end",
                    ok: canaries_ok && rows_ok,
                    detail: format!(
                        "canaries all-true={} rows={} (fa={fa:?}) base_exact={:.4}",
                        canaries_ok,
                        c.rows.len(),
                        c.base.needle_exact
                    ),
                });
            }
            Err(e) => gates.push(GateResult {
                name: "run_census_end_to_end",
                ok: false,
                detail: format!("census refused: {e}"),
            }),
        }
    }

    Ok(gates)
}

/// The fixture needle round-trip: build twice with the same seed → identical
/// digests; different seeds → different digests. Runs against a real BPE
/// tokenizer (the caller supplies one — the battery stays tokenizer-free).
pub fn needle_builder_deterministic(
    tokenizer: &crate::tokenizer::BpeTokenizer,
) -> Result<Vec<GateResult>, String> {
    let a: NeedleSet = crate::deltanet::shift_census::build_needles(tokenizer, 4, 0x1324);
    let b = crate::deltanet::shift_census::build_needles(tokenizer, 4, 0x1324);
    let c = crate::deltanet::shift_census::build_needles(tokenizer, 4, 0x1325);
    Ok(vec![
        GateResult {
            name: "needle_builder_same_seed_identical",
            ok: a.digest == b.digest && a.instances.len() == b.instances.len(),
            detail: format!(
                "instances={} digest_eq={}",
                a.instances.len(),
                a.digest == b.digest
            ),
        },
        GateResult {
            name: "needle_builder_different_seed_differs",
            ok: a.digest != c.digest,
            detail: format!("digest_a==digest_c: {}", a.digest == c.digest),
        },
    ])
}
