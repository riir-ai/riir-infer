//! Issue 1301 T0 — the forward-level legs (the T2-leg pattern of
//! `i1208_mask_apply_llama`, synthetic-weights, no model file): the
//! MSALLOC1 artifact executed through the REAL apply lanes
//! (pack → decode → plan → [`switch_sections`] → RIMSK pack → decode →
//! `apply_mask_at_load_llama`) against the tiny llama forward.
//!
//! - **(a) the identity arm** — an empty mask, and a mask whose only
//!   tier rows restate each tensor's current type, plan ZERO edits and
//!   the executed pipeline leaves the walk digest byte-identical to the
//!   pristine base.
//! - **the wiring complement** — a Switch mask moves the walk (the
//!   executor is not a no-op) and matches the independent elementwise
//!   zeroing reference byte-for-byte.
//! - **(b) the measured-probe anti-leak arms** — a corrupted-objective
//!   search (flipped marginals, rotated assignment) MEASURED through the
//!   forward must not beat base, while the true-objective search's mask
//!   does; the failure-feedback oracle contains the flipped greedy
//!   (every damaging pick vetoed → the empty mask). The fixture is
//!   MEASURED, not hand-typed: labels come from the pristine forward,
//!   marginals from single-switch probes, the seed searched until the
//!   construction conditions hold (exactly one fixer, ≥ 3 damaged
//!   rows) — every seed pinned by the constant below (the global-RNG
//!   law).
#![cfg(feature = "deletion_mask")]

use std::collections::BTreeMap;

use katgpt_transformer::MultiLayerKVCache;
use riir_infer_core::adapter::f32_apply::{
    MaskApplicationReport, apply_mask_at_load_llama, gate_tensor_name,
};
use riir_infer_core::adapter::mask_codec::{self, MaskManifest};
use riir_infer_core::adapter::mask_search::{
    AllocKind, AllocMask, AllocRow, Candidate, TensorIndexEntry, decode, plan, search_greedy,
    search_surrogate, switch_sections,
};
use riir_infer_core::llama_layer::{LlamaLayerWeights, LlamaTransformerWeights};
use riir_infer_core::transformer::{ForwardContext, forward_llama};
use riir_infer_core::types::Config;

const BASE: [u8; 32] = [0x13u8; 32];
/// The fixture seed the construction conditions hold at (searched
/// once, then pinned — the loop below re-derives the same fixture on
/// every run because every draw is seeded).
const FIXTURE_SEED: u64 = 0x1301_0000_00B5u64;
/// The parasite row: layer 0, gate row 2, scaled ×30 in the fixture
/// model itself — silencing it flips one probe's argmax (measured).
const PARASITE: (usize, usize) = (0, 2);
const PARASITE_SCALE: f32 = 30.0;
const MAX_SEED_ATTEMPTS: usize = 256;

fn tiny_config() -> Config {
    Config {
        n_layer: 2,
        n_head: 2,
        n_kv_head: 1,
        head_dim: 4,
        n_embd: 8,
        mlp_hidden: 16,
        vocab_size: 8,
        block_size: 64,
        ..Config::default()
    }
}

/// Deterministic synthetic weights (seeded LCG; every matrix filled
/// row-major — the layout law the switch rows' weight spans ride).
fn synthetic_weights(config: &Config, seed: u64) -> LlamaTransformerWeights {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 33) as f32 / (u32::MAX as f32) - 0.5
    };
    let mut vec_of = |rows: usize, cols: usize| -> Vec<f32> {
        (0..rows * cols).map(|_| next()).collect::<Vec<f32>>()
    };
    let mut weights = LlamaTransformerWeights {
        wte: vec_of(config.vocab_size, config.n_embd),
        lm_head: vec_of(config.vocab_size, config.n_embd),
        final_norm: vec_of(config.n_embd, 1),
        rope_freq_weights: None,
        layers: (0..config.n_layer)
            .map(|_| LlamaLayerWeights {
                attn_wq: vec_of(config.n_head * config.head_dim, config.n_embd),
                attn_wk: vec_of(config.n_kv_head * config.head_dim, config.n_embd),
                attn_wv: vec_of(config.n_kv_head * config.head_dim, config.n_embd),
                attn_wo: vec_of(config.n_embd, config.n_head * config.head_dim),
                gate_proj: vec_of(config.mlp_hidden, config.n_embd),
                up_proj: vec_of(config.mlp_hidden, config.n_embd),
                down_proj: vec_of(config.n_embd, config.mlp_hidden),
                input_norm: vec_of(config.n_embd, 1),
                post_attn_norm: vec_of(config.n_embd, 1),
            })
            .collect(),
    };
    // The parasite row lives IN the fixture model — the mask's switch
    // operates on these bytes.
    let (pl, pr) = PARASITE;
    let cols = config.n_embd;
    for w in pr * cols..(pr + 1) * cols {
        weights.layers[pl].gate_proj[w] *= PARASITE_SCALE;
    }
    weights
}

fn argmax_of(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate().skip(1) {
        if x > v[best] {
            best = i;
        }
    }
    best
}

fn fnv(bytes: impl Iterator<Item = u8>) -> u64 {
    bytes.fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ b as u64).wrapping_mul(0x100000001b3)
    })
}

fn walk_digest(config: &Config, weights: &LlamaTransformerWeights, steps: usize) -> u64 {
    let mut cache = MultiLayerKVCache::new(config);
    let mut ctx = ForwardContext::new(config);
    let mut digests = Vec::new();
    for step in 0..steps {
        let logits = forward_llama(
            &mut ctx,
            weights,
            &mut cache,
            step % config.vocab_size,
            step,
            config,
        );
        digests.extend(
            logits[..config.vocab_size]
                .iter()
                .map(|v| v.to_bits().to_le_bytes()),
        );
    }
    fnv(digests.into_iter().flatten())
}

/// The synthetic tensor index + geometry (gate tensors only — the
/// switch address space this fixture arms). Groups = rows exactly, so
/// the tier/drop/switch address spaces coincide; the fixture only
/// exercises Switch rows (the zero-byte class the apply lanes own).
struct Model {
    config: Config,
    weights: LlamaTransformerWeights,
    index: BTreeMap<String, TensorIndexEntry>,
    shapes: BTreeMap<String, (u32, u32)>,
}

fn model(seed: u64) -> Model {
    let config = tiny_config();
    let weights = synthetic_weights(&config, seed);
    let mut index = BTreeMap::new();
    let mut shapes = BTreeMap::new();
    for l in 0..config.n_layer {
        let name = gate_tensor_name(l);
        index.insert(
            name.clone(),
            TensorIndexEntry {
                group_count: config.mlp_hidden as u32,
                row_count: config.mlp_hidden as u32,
                ggml_type: 8, // Q8_0 — the noop-tier restatement target
            },
        );
        shapes.insert(name, (config.mlp_hidden as u32, config.n_embd as u32));
    }
    Model {
        config,
        weights,
        index,
        shapes,
    }
}

fn switch_row(layer: usize, r: usize) -> AllocRow {
    AllocRow::new(gate_tensor_name(layer), AllocKind::Switch, r as u32, 0)
        .expect("valid switch row")
}

fn tier_row(layer: usize) -> AllocRow {
    AllocRow::new(gate_tensor_name(layer), AllocKind::Tier, 0, 8).expect("valid noop tier row")
}

/// The full MSALLOC1 → RIMSK → apply-at-load pipeline over the real
/// lanes: pack + decode + plan + switch_sections + RIMSK pack + decode
/// + `apply_mask_at_load_llama`.
///
/// Every arm of this file executes
/// through THIS path — no measurement shortcut.
fn apply_alloc(
    m: &Model,
    weights: &mut LlamaTransformerWeights,
    mask: &AllocMask,
) -> Vec<MaskApplicationReport> {
    let packed = mask.pack(None).expect("canonical mask packs");
    let decoded = decode(&packed, &BASE, None).expect("self-packed artifact decodes");
    let planned = plan(&decoded, &m.index).expect("fixture-valid plan");
    let switch = switch_sections(&planned, &m.shapes).expect("switch-only plan");
    let mut bits = vec![0xFFu8; switch.total_bits.div_ceil(8) as usize];
    for (start, len) in &switch.cleared {
        for p in *start..(*start + *len) {
            bits[(p / 8) as usize] &= !(1 << (p % 8));
        }
    }
    let manifest = MaskManifest::new(BASE, switch.sections).expect("valid RIMSK sections");
    let artifact = manifest.pack(&bits, None).expect("RIMSK packs");
    let decoded_rimsk = mask_codec::decode(&artifact, Some(&BASE), None).expect("RIMSK decodes");
    apply_mask_at_load_llama(weights, &decoded_rimsk).expect("apply-at-load binds")
}

/// The single-switch probe: one model, one candidate, the measured
/// per-token argmaxes (the fixture's measurement oracle).
fn probe_argmaxes(config: &Config, weights: &LlamaTransformerWeights) -> Vec<usize> {
    (0..config.vocab_size)
        .map(|t| {
            let mut cache = MultiLayerKVCache::new(config);
            let mut ctx = ForwardContext::new(config);
            let logits = forward_llama(&mut ctx, weights, &mut cache, t, 0, config);
            argmax_of(&logits[..config.vocab_size])
        })
        .collect()
}

fn accuracy(argmaxes: &[usize], labels: &[usize]) -> f64 {
    argmaxes
        .iter()
        .zip(labels.iter())
        .filter(|(a, l)| a == l)
        .count() as f64
        / labels.len() as f64
}

struct ProbeFixture {
    m: Model,
    labels: Vec<usize>,
    /// Canonical candidate order: (layer, row) — `blk.0` rows then
    /// `blk.1` rows, group ascending (matches the artifact's canonical
    /// row order, so the marginal vec IS the canonical order).
    cands: Vec<AllocRow>,
    /// MEASURED marginals: single-switch probe accuracy minus base.
    marginals: Vec<f64>,
    /// Canonical indices with strictly negative marginal.
    damaged: Vec<usize>,
    base_match: f64,
}

fn build_probe_fixture() -> ProbeFixture {
    for attempt in 0..MAX_SEED_ATTEMPTS {
        let seed = FIXTURE_SEED + attempt as u64;
        let m = model(seed);
        let pristine = probe_argmaxes(&m.config, &m.weights);

        // The candidate switch that silences the parasite row must flip
        // EXACTLY one probe's argmax (the fixture's designed defect).
        let (pl, pr) = PARASITE;
        let mut silenced = m.weights.clone();
        let cols = m.config.n_embd;
        for w in pr * cols..(pr + 1) * cols {
            silenced.layers[pl].gate_proj[w] = 0.0;
        }
        let flipped_argmaxes = probe_argmaxes(&m.config, &silenced);
        let flipped: Vec<usize> = (0..m.config.vocab_size)
            .filter(|&t| flipped_argmaxes[t] != pristine[t])
            .collect();
        if flipped.len() != 1 {
            continue;
        }
        let p_star = flipped[0];

        // Labels: the pristine argmax everywhere, the silenced model's
        // argmax at the flipped probe — base scores K−1/K, the parasite
        // switch scores K/K.
        let mut labels = pristine.clone();
        labels[p_star] = flipped_argmaxes[p_star];

        // MEASURED marginals: every single-switch candidate through the
        // full pipeline, canonical order.
        let cands: Vec<AllocRow> = (0..m.config.n_layer)
            .flat_map(|l| (0..m.config.mlp_hidden).map(move |r| (l, r)))
            .map(|(l, r)| switch_row(l, r))
            .collect();
        let base_match = accuracy(&pristine, &labels);
        debug_assert!((base_match - (labels.len() - 1) as f64 / labels.len() as f64).abs() < 1e-12);
        let mut marginals = Vec::with_capacity(cands.len());
        let mut damaged = Vec::new();
        let mut fixers = Vec::new();
        for (idx, cand) in cands.iter().enumerate() {
            let mask =
                AllocMask::new(BASE, 0, vec![cand.clone()]).expect("single-row mask constructs");
            let mut w = m.weights.clone();
            apply_alloc(&m, &mut w, &mask);
            let acc = accuracy(&probe_argmaxes(&m.config, &w), &labels);
            let marginal = acc - base_match;
            if marginal > 1e-12 {
                fixers.push(idx);
            }
            if marginal < -1e-12 {
                damaged.push(idx);
            }
            marginals.push(marginal);
        }
        // Construction conditions: the parasite is the ONLY fixer, and
        // the corrupted surrogate has enough damaging picks to bite.
        let parasite_idx = cands
            .iter()
            .position(|c| c.tensor_name == gate_tensor_name(pl) && c.group_index == pr as u32)
            .expect("the parasite row is a candidate");
        if fixers != vec![parasite_idx] || damaged.len() < 3 {
            continue;
        }
        return ProbeFixture {
            m,
            labels,
            cands,
            marginals,
            damaged,
            base_match,
        };
    }
    panic!(
        "no fixture seed satisfied the construction conditions within {MAX_SEED_ATTEMPTS} attempts \
         (the fixture design is broken — never the assertion)"
    );
}

/// The probe oracle: the mask must not regress the measured probe
/// accuracy below base. Stateless (a function of the mask) — the
/// resume/kill law's oracle contract.
fn probe_oracle(fx: &ProbeFixture, mask: &AllocMask) -> Result<(), String> {
    let mut w = fx.m.weights.clone();
    apply_alloc(&fx.m, &mut w, mask);
    let acc = accuracy(&probe_argmaxes(&fx.m.config, &w), &fx.labels);
    if acc + 1e-12 >= fx.base_match {
        Ok(())
    } else {
        Err(format!("probe accuracy regressed to {acc}"))
    }
}

/// (a) The identity arm: an empty mask, and a mask whose only tier rows
/// restate each tensor's current type, plan ZERO edits and the executed
/// pipeline leaves the walk digest byte-identical to the pristine base.
#[test]
fn forward_identity_empty_switch_set() {
    let m = model(0x1301A);
    let base_digest = walk_digest(&m.config, &m.weights, 6);

    let empty = AllocMask::new(BASE, 0, vec![]).expect("empty mask");
    assert!(empty.is_identity());
    let restating = AllocMask::new(BASE, 0, (0..m.config.n_layer).map(tier_row).collect())
        .expect("noop-tier mask");

    for (label, mask) in [("empty", &empty), ("noop-tier", &restating)] {
        let mut applied = m.weights.clone();
        let reports = apply_alloc(&m, &mut applied, mask);
        assert!(reports.is_empty(), "{label}: a noop plan must bind nothing");
        assert_eq!(
            walk_digest(&m.config, &applied, 6),
            base_digest,
            "{label}: the executed identity moved the walk — the pipeline corrupts kept weights"
        );
    }
}

/// The wiring complement: a Switch mask moves the walk (the executor is
/// not a no-op that would make the identity arm vacuous) and matches
/// the independent elementwise zeroing reference byte-for-byte.
#[test]
fn forward_switch_pipeline_parity() {
    let m = model(0x1301B);
    let base_digest = walk_digest(&m.config, &m.weights, 6);
    let cols = m.config.n_embd;

    let mask =
        AllocMask::new(BASE, 0, vec![switch_row(0, 3), switch_row(1, 5)]).expect("switch mask");
    let mut applied = m.weights.clone();
    let reports = apply_alloc(&m, &mut applied, &mask);
    assert_eq!(reports.len(), 2, "every switch section must bind");
    let zeroed: usize = reports.iter().map(|r| r.weights_zeroed).sum();
    assert_eq!(zeroed, 2 * cols, "one output row silenced per section");

    let applied_digest = walk_digest(&m.config, &applied, 6);
    assert_ne!(
        applied_digest, base_digest,
        "the mask did not move the walk — the executor is not wired to the forward"
    );

    // The independent reference: zero straight off the struct (not
    // through any mask lane).
    let mut reference = m.weights.clone();
    for w in 3 * cols..(3 + 1) * cols {
        reference.layers[0].gate_proj[w] = 0.0;
    }
    for w in 5 * cols..(5 + 1) * cols {
        reference.layers[1].gate_proj[w] = 0.0;
    }
    assert_eq!(
        walk_digest(&m.config, &reference, 6),
        applied_digest,
        "pipeline application != elementwise zeroing — a bit-span/layout defect"
    );
}

/// (b) The measured-probe anti-leak arms. The corrupted-objective
/// searches (flipped marginals, rotated assignment) are MEASURED through
/// the forward and must not beat base; the true-objective search's mask
/// must; the failure-feedback oracle contains the flipped greedy.
#[test]
fn forward_measured_probe_anti_leak() {
    let fx = build_probe_fixture();
    let candidates: Vec<Candidate> = fx
        .cands
        .iter()
        .zip(fx.marginals.iter())
        .map(|(row, &marginal)| Candidate::new(row.clone(), 0, marginal).expect("candidate"))
        .collect();

    // TRUE: greedy with the probe oracle. The fixer is the only
    // positive-marginal candidate, so the enabler law stops the loop
    // after it lands.
    let (mask_true, _) =
        search_greedy(BASE, 0, &candidates, |mask| probe_oracle(&fx, mask)).expect("true search");
    assert_eq!(
        mask_true.rows.len(),
        1,
        "the true search takes exactly the fixer"
    );
    let (pl, pr) = PARASITE;
    assert_eq!(mask_true.rows[0].tensor_name, gate_tensor_name(pl));
    assert_eq!(mask_true.rows[0].group_index, pr as u32);
    let mut w = fx.m.weights.clone();
    apply_alloc(&fx.m, &mut w, &mask_true);
    let true_acc = accuracy(&probe_argmaxes(&fx.m.config, &w), &fx.labels);
    assert!(
        true_acc > fx.base_match,
        "the true-objective mask must beat base on the measured forward \
         (got {true_acc}, base {})",
        fx.base_match
    );

    // FLIPPED (surrogate — the no-oracle poison posture): every
    // damaging row outranks its own harm; the mask regresses hard.
    let flipped: Vec<Candidate> = candidates
        .iter()
        .map(|c| Candidate::new(c.row.clone(), c.delta_bytes, -c.marginal).expect("candidate"))
        .collect();
    let (mask_flip, _) = search_surrogate(BASE, 0, &flipped).expect("flipped search");
    assert!(
        !mask_flip.rows.is_empty(),
        "the flipped surrogate must bite"
    );
    let mut w = fx.m.weights.clone();
    apply_alloc(&fx.m, &mut w, &mask_flip);
    let flip_acc = accuracy(&probe_argmaxes(&fx.m.config, &w), &fx.labels);
    assert!(
        flip_acc < fx.base_match,
        "the flipped-objective mask measured {flip_acc} — it must NOT beat base (anti-leak)"
    );

    // SHUFFLED (surrogate): rotate the marginals by one in canonical
    // order — the sensor labelled the wrong rows. The fixer's gain
    // lands on a harmless or damaged neighbor; the fixer itself is
    // never picked, so the measured mask cannot beat base.
    let n = candidates.len();
    let shuffled: Vec<Candidate> = candidates
        .iter()
        .enumerate()
        .map(|(i, c)| {
            Candidate::new(c.row.clone(), c.delta_bytes, fx.marginals[(i + 1) % n])
                .expect("candidate")
        })
        .collect();
    let (mask_shuf, _) = search_surrogate(BASE, 0, &shuffled).expect("shuffled search");
    let mut w = fx.m.weights.clone();
    apply_alloc(&fx.m, &mut w, &mask_shuf);
    let shuf_acc = accuracy(&probe_argmaxes(&fx.m.config, &w), &fx.labels);
    assert!(
        shuf_acc <= fx.base_match,
        "the shuffled-assignment mask measured {shuf_acc} — it must NOT beat base (anti-leak)"
    );
    let fixer_name = gate_tensor_name(pl);
    assert!(
        !mask_shuf
            .rows
            .iter()
            .any(|r| r.tensor_name == fixer_name && r.group_index == pr as u32),
        "the corrupted assignment landed on the true winner — the measurement is leaking"
    );

    // FLIPPED + oracle (greedy): the failure feedback contains the
    // corrupted objective — every damaging pick is vetoed and
    // blacklisted, and the loop dies with the empty mask at base.
    let (mask_contained, ledger_contained) =
        search_greedy(BASE, 0, &flipped, |mask| probe_oracle(&fx, mask)).expect("contained search");
    assert!(
        mask_contained.rows.is_empty(),
        "the oracle must veto every damaging pick (got {} accepted)",
        mask_contained.rows.len()
    );
    assert_eq!(
        fx.damaged.len(),
        ledger_contained
            .episodes
            .iter()
            .filter(|ep| matches!(
                ep.outcome,
                riir_infer_core::adapter::mask_search::EpisodeOutcome::Vetoed(_)
            ))
            .count(),
        "every damaged row must appear as exactly one veto episode"
    );
    let mut w = fx.m.weights.clone();
    apply_alloc(&fx.m, &mut w, &mask_contained);
    let contained_acc = accuracy(&probe_argmaxes(&fx.m.config, &w), &fx.labels);
    assert!((contained_acc - fx.base_match).abs() < 1e-12);
}
