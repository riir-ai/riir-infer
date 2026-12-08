//! Issue 1254 (Plato's Key cell) — the P4 DRIVER + P5 EVAL ARMS
//! (`i1254_eval`).
//!
//! The fit math is the LANDED [`crate::i1254_fit`]; the capture stores are
//! the LANDED [`crate::i1254_capture`] plane. This module is the run
//! plane's library half (the bin is `src/bin/i1254_eval.rs`):
//!
//! - **Combo flattening** — one (ℓA, ℓB) layer pair at a time, the paired
//!   band captures flattened into the row-major key matrices the fit
//!   plane consumes.
//! - **Rank adaptation** — the pre-registered protocol is the paper's
//!   compression arm r = 256; the fit plane's min-anchor law (n ≥ 2r)
//!   adapts the rank DOWN to the paired pool the capture actually
//!   produced (Bench 1279's disclosure: "the fit runs on whatever the
//!   paired pool is and reports its size"), never silently — the
//!   effective rank rides every artifact header, result row and the
//!   report.
//! - **The variants** — transfer (primary), identity control (the STRONG
//!   control: the same fit's PCs/means/scale with an identity rotation),
//!   Haar-random rotation control (seeded), shuffled-donor-key control
//!   (cyclic shift-by-one), and the self-swap machinery ceiling (the
//!   recipient→recipient fit at ℓB).
//! - **The eval driver** — the swap-armed recipient forward: the donor
//!   key (from the capture store) mapped through the variant's fit,
//!   written into the recipient's post-layer residual at the subject
//!   position via the Issue-395 [`crate::i1254_capture::ReplaceHook`],
//!   then the greedy window + the corpus recall decision — the exact
//!   loop shape the capture phase ran, with the replace hook in place of
//!   the capture hook.
//! - **The A2 ternary recipient** — the same-architecture in-range
//!   control (Bonsai-2 recipient × Bonsai-2.5 donor, same d, the same
//!   PC-space fit machinery) rides the SAME eval driver over the qwen35
//!   GDN-hybrid body: [`TernarySwapForward`] writes the mapped donor key
//!   into the post-ℓB residual via the stage-split mutate seam
//!   (`forward_qwen_deltanet_ternary_with_replace`), armed only at the
//!   subject position. The A2 mode's G1 arithmetic is REPORTED (the
//!   same pre-registered rules); the verdict of record stays A1's
//!   cross-arch adjudication.
//! - **The G1 arithmetic** — the pre-registered verdict rules, computed
//!   from measured rates and never from a claim.
//!
//! # Pre-registered reading rules (pinned BEFORE any run; issue 1254 +
//! this module's landing commit are the record)
//!
//! - **G1 PASS** (issue text verbatim): test-transfer ≥ 15% absolute AND
//!   ≥ 3× the random-rotation rate AND ≥ 2× the identity-control rate.
//! - **G1 NEGATIVE** (issue text verbatim): transfer ≤ random-rotation
//!   rate + [`G1_NOISE_PP`] (pinned 1.0 pp).
//! - **Controls clean** (this landing's pin — the issue says "controls
//!   clean" without a formula): `random < identity` AND
//!   `shuffled ≤ identity` — the geometry-destruction control orders
//!   strictly below the machinery-damage control, and wrong donor keys
//!   never beat the machinery.
//! - **In between** is [`G1Outcome::Intermediate`] — the issue defines
//!   exactly two verdicts; a result above random+noise but below the
//!   pass bars is neither, and is reported as such (no demote, no
//!   promote).
//! - **Layer selection**: argmax val-split transfer rate over the
//!   22–38% band combos, first-max under the (ℓA asc, ℓB asc) scan
//!   order (strict `>` replaces — ties keep the earlier combo).
//! - **Wilson 95% LCB** rides every reported rate (the rate alone is
//!   never the claim).
//!
//! # Arms beside the gates (report-only, no verdict weight)
//!
//! - self-swap ceiling at ℓB (the machinery's destructive floor),
//! - scale-law arm: spread-match scale vs least-squares scale on the
//!   selected combo (the issue: "if LS ≈ spread, record the divergence,
//!   no demote"),
//! - mKNN-style contrast: mean-cosine layer selection (no forward pass)
//!   evaluated on test beside the val-transfer selection,
//! - chained round-trip (the A1 two-model adaptation of the paper's
//!   rotation-composition triple: forward fit then reverse fit ≈ the
//!   donor key again, mean cosine reported),
//! - dark-memory arm (A1 only, REPORT-ONLY, capped): donor-recalls /
//!   recipient-misses test facts under ICL and rank-1-of-≤50 checks.
//!   The paper's paraphrase check is NAMED-UNAVAILABLE here — the corpus
//!   carries no paraphrase registry (disclosed, never silently dropped).
//!
//! # Determinism
//!
//! Per-fact fresh KV cache + forward context (the capture loop's shape),
//! greedy argmax with the first-index tie rule, rayon fan-out where the
//! per-fact work is independent (results collected in fact order —
//! parallel schedule cannot reorder the outputs). The random-rotation
//! seed is pinned ([`RANDOM_SEED`]); the shuffled pairing is the pinned
//! cyclic shift-by-one.
//!
//! # Posture
//!
//! OFFLINE by construction — never a serving path. The eval consumes the
//! frozen capture stores and the recipient checkpoint on local hardware;
//! nothing here syncs, trains, or writes weights.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use rayon::prelude::*;

use crate::i1254_capture::{
    PairedKeys, ReplaceHook, argmax_first, recall_decision, subject_tokens,
};
use crate::i1254_corpus::{
    Fact, MATCH_WINDOW_TOKENS, Relation, Split, build_prompt, prompt_parts, relation_of, split_of,
};
use crate::i1254_fit::{
    ApplyScratch, DEFAULT_RANK, FitMeta, PcSpaceFit, fit_pc_space_procrustes, haar_random_rotation,
    identity_rotation,
};
use crate::tokenizer::BpeTokenizer;
use crate::transformer::{ForwardContext, MultiLayerKVCache, forward_llama, forward_llama_hooked};

/// The paper's compression arm, adapted down by the min-anchor law when
/// the paired pool is short (`n_train ≥ 2 × rank`); below [`MIN_RANK`]
/// the PC-space fit is underdetermined-by-pool and the cell refuses
/// (the corpus-expansion follow-up is the named remedy, never a silent
/// fit).
pub const MIN_RANK: usize = 32;

/// The G1 adjudication refuses to read a test pool below this (binomial
/// noise at p=0.15, n=60: σ ≈ 4.6 pp — the 15% bar sits > 3σ above 0).
pub const MIN_TEST_PAIRS: usize = 60;

/// The recipient's own baseline must clear this on the TRAIN split
/// before any transfer number (the verdict round-1 gate: a near-zero
/// baseline is a broken tokenizer / mis-applied rope, and is a REFUSAL
/// naming the phase).
pub const MIN_BASELINE_TRAIN: f64 = 0.25;

/// The random-rotation control's seed (pinned; SplitMix64 via
/// [`haar_random_rotation`]).
pub const RANDOM_SEED: u64 = 0x1254_0000_0000_0001;

/// The G1-negative noise band (percentage points) — issue text:
/// "transfer ≤ random-rotation control + noise".
pub const G1_NOISE_PP: f64 = 1.0;

/// Dark-memory arm cap (report-only; first N dark facts in corpus
/// order, deterministic).
pub const DARK_MAX_FACTS: usize = 64;

/// Rank-1-of-≤50: the dark arm's candidate cap per relation.
pub const DARK_MAX_CANDIDATES: usize = 50;

// ── combo flattening ────────────────────────────────────────────────────

/// Flatten ONE (ℓA, ℓB) combo out of a paired set: donor keys at band
/// slot `slot_a` and recipient keys at band slot `slot_b`, row-major
/// (`n × d`), the fit plane's input shape. Returns
/// `(donor, recipient, n, d_a, d_b)`.
/// (The tuple is the fit plane's own input contract — spelled out once
/// in [`ComboFlattened`] instead.)
pub type ComboFlattened = (Vec<f32>, Vec<f32>, usize, usize, usize);

pub fn flatten_combo(
    paired: &[PairedKeys],
    slot_a: usize,
    slot_b: usize,
) -> Result<ComboFlattened> {
    let Some(first) = paired.first() else {
        bail!("flatten_combo: empty paired set");
    };
    let d_a = first
        .don_keys
        .get(slot_a)
        .map(|p| p.len())
        .with_context(|| format!("donor band slot {slot_a} missing"))?;
    let d_b = first
        .rec_keys
        .get(slot_b)
        .map(|p| p.len())
        .with_context(|| format!("recipient band slot {slot_b} missing"))?;
    let n = paired.len();
    let mut don = Vec::with_capacity(n * d_a);
    let mut rec = Vec::with_capacity(n * d_b);
    for p in paired {
        let dk = p
            .don_keys
            .get(slot_a)
            .with_context(|| format!("fact {}: donor band slot {slot_a} missing", p.fact))?;
        let rk = p
            .rec_keys
            .get(slot_b)
            .with_context(|| format!("fact {}: recipient band slot {slot_b} missing", p.fact))?;
        if dk.len() != d_a || rk.len() != d_b {
            bail!(
                "fact {}: band plane dims drifted (donor {} != {d_a}, recipient {} != {d_b}) — the stores are inconsistent",
                p.fact,
                dk.len(),
                rk.len()
            );
        }
        don.extend_from_slice(dk);
        rec.extend_from_slice(rk);
    }
    Ok((don, rec, n, d_a, d_b))
}

/// The effective rank for a train pool: the paper's 256 adapted down to
/// the min-anchor law (`n ≥ 2r`); refuses below [`MIN_RANK`].
pub fn effective_rank(n_train: usize) -> Result<usize> {
    let rank = DEFAULT_RANK.min(n_train / 2);
    if rank < MIN_RANK {
        bail!(
            "paired train pool n={n_train} too small for the PC-space fit \
             (effective rank {rank} < MIN_RANK {MIN_RANK}) — the corpus \
             expansion follow-up is the named remedy, never a silent fit"
        );
    }
    Ok(rank)
}

/// Fit one (ℓA, ℓB) combo on the TRAIN paired set (the leak law: this
/// consumes exactly the train bucket; the caller passes the train set).
pub fn fit_combo(
    donor_band: usize,
    recipient_band: usize,
    slot_a: usize,
    slot_b: usize,
    train: &[PairedKeys],
) -> Result<PcSpaceFit> {
    let rank = effective_rank(train.len())?;
    let (don, rec, n, _d_a, _d_b) = flatten_combo(train, slot_a, slot_b)?;
    fit_pc_space_procrustes(
        // The i1259 re-capture found this latent on first real execution:
        // every meta.layer_a/b consumer treats the field as a BAND-RELATIVE
        // slot (donor_key, apply_at, the swap-forward slot reads), so the
        // meta must carry slot_a/slot_b — the caller's first two params are
        // the ABSOLUTE layers (artifact-path keys only), never indices.
        FitMeta {
            layer_a: slot_a as u32,
            layer_b: slot_b as u32,
        },
        &don,
        &rec,
        n,
        rank,
    )
    .map_err(|e| anyhow::anyhow!("fit (ℓA {donor_band}, ℓB {recipient_band}): {e}"))
}

// ── the variants ────────────────────────────────────────────────────────

/// One eval variant: a fit (whose rotation/scale decide the map) applied
/// to donor keys from a pairing rule.
#[derive(Debug, Clone)]
pub struct Variant {
    pub name: &'static str,
    pub fit: PcSpaceFit,
    /// `Some(shift)` = the shuffled pairing (fact i consumes the donor
    /// key of paired[(i + shift) % n]); `None` = the fact's own key.
    pub donor_shift: Option<usize>,
}

impl Variant {
    /// The primary transfer arm.
    pub fn transfer(fit: PcSpaceFit) -> Self {
        Self {
            name: "transfer",
            fit,
            donor_shift: None,
        }
    }

    /// The STRONG identity control: the same fit's PCs/means/scale, the
    /// identity rotation. The reconstruction damage applies to it too —
    /// that is exactly what makes the issue's 2× law meaningful.
    pub fn identity(fit: &PcSpaceFit) -> Self {
        let mut f = fit.clone();
        f.rotation = identity_rotation(fit.rank);
        Self {
            name: "identity",
            fit: f,
            donor_shift: None,
        }
    }

    /// The Haar-random rotation control (pinned seed).
    pub fn random_rotation(fit: &PcSpaceFit) -> Result<Self> {
        let mut f = fit.clone();
        f.rotation = haar_random_rotation(fit.rank, RANDOM_SEED)
            .map_err(|e| anyhow::anyhow!("haar control: {e}"))?;
        Ok(Self {
            name: "random_rotation",
            fit: f,
            donor_shift: None,
        })
    }

    /// The shuffled-donor-key control: right facts, wrong keys (cyclic
    /// shift-by-one — a pinned, deterministic pairing).
    pub fn shuffled(fit: PcSpaceFit) -> Self {
        Self {
            name: "shuffled",
            fit,
            donor_shift: Some(1),
        }
    }

    fn donor_key<'a>(&self, paired: &'a [PairedKeys], i: usize) -> &'a [f32] {
        let n = paired.len();
        let j = match self.donor_shift {
            Some(shift) => (i + shift) % n,
            None => i,
        };
        let slot = self.fit.meta.layer_a as usize;
        // The caller built the variant from this set's band shape; a
        // missing slot here is a constructor bug, not a data condition —
        // panic with the context, never a silent fallback.
        &paired[j].don_keys[slot]
    }

    /// Map the donor key at paired index `i` into the recipient frame
    /// (zero-alloc apply; `state` is caller-owned `d_b` storage).
    pub fn apply_at(
        &self,
        paired: &[PairedKeys],
        i: usize,
        state: &mut [f32],
        scratch: &mut ApplyScratch,
    ) -> Result<()> {
        let key = self.donor_key(paired, i);
        self.fit
            .apply_key_into(key, state, scratch)
            .map_err(|e| anyhow::anyhow!("variant {}: apply: {e}", self.name))
    }
}

// ── the recipient-side swap forward, architecture-abstracted ───────────

/// The recipient-side swap forward, abstracted so ONE eval driver runs
/// either architecture: the A1 llama body (the Issue-395 replace hook)
/// and the A2 qwen35 ternary body (the stage-split mutate seam). The
/// generate_window contract is the capture loop's shape: one paired
/// fact per call, a fresh cache, the replace armed ONLY while the
/// subject position's token is processed, then the greedy window with
/// the first-index argmax. `Send + Sync` so the rayon fan-out in
/// [`eval_variant`] can hold `&dyn SwapForward`.
pub trait SwapForward: Send + Sync {
    /// Run one fact's prompt + greedy window. `tokens`/`subj_pos` are
    /// the corpus-rendered prompt and its subject boundary (recomputed
    /// from the corpus at eval time, never read from the rows). The
    /// replace arms only when both `replace_layer` and `state` are
    /// `Some` AND at `pos == subj_pos` — armed-but-never-firing is
    /// byte-identical to unarmed (the arm law, gate-tested for both
    /// architectures).
    fn generate_window(
        &self,
        tokens: &[usize],
        subj_pos: usize,
        replace_layer: Option<usize>,
        state: Option<&[f32]>,
    ) -> Vec<usize>;

    /// The unarmed window (the dark arm's ICL reads).
    fn generate_window_plain(&self, tokens: &[usize]) -> Vec<usize> {
        self.generate_window(tokens, usize::MAX, None, None)
    }

    /// Teacher-forced sum log-prob of `cont` after `tokens` (the rank-1
    /// scorer; sequential ascending folds, f64).
    fn teacher_forced_logprob(&self, tokens: &[usize], cont: &[usize]) -> f64;
}

// ── the swap-armed recipient forward (the llama body) ───────────────────

/// The recipient-side generation driver: one paired fact per call, a
/// fresh KV cache + forward context, the replace hook armed ONLY while
/// the subject position's token is processed. The greedy window +
/// recall decision mirror the capture loop exactly (the same
/// [`MATCH_WINDOW_TOKENS`] window, the same eos break, the same
/// first-index argmax).
pub struct LlamaSwapForward<'a> {
    pub config: &'a crate::types::Config,
    pub weights: &'a crate::llama_layer::LlamaTransformerWeights,
    pub tok: &'a BpeTokenizer,
}

impl<'a> LlamaSwapForward<'a> {
    /// Run one fact. `tokens`/`subj_pos` are the corpus-rendered prompt
    /// and its subject boundary (the capture store's own law — recomputed
    /// here, never read from the rows). Returns the greedy window.
    pub fn generate_window(
        &self,
        tokens: &[usize],
        subj_pos: usize,
        replace_layer: Option<usize>,
        state: Option<&[f32]>,
    ) -> Vec<usize> {
        let cache = &mut MultiLayerKVCache::new(self.config);
        let mut fctx = ForwardContext::new(self.config);
        fctx.rope_freq_table = self.weights.build_rope_freq_table(self.config);
        let armed = replace_layer.is_some() && state.is_some();
        let mut hook = ReplaceHook {
            layer: replace_layer.unwrap_or(0),
            state: state.unwrap_or(&[]).to_vec(),
        };
        let mut logits: Vec<f32> = Vec::new();
        for (pos, &t) in tokens.iter().enumerate() {
            let out = if armed && pos == subj_pos {
                forward_llama_hooked(
                    &mut fctx,
                    self.weights,
                    cache,
                    t,
                    pos,
                    self.config,
                    &mut hook,
                )
                .to_vec()
            } else {
                forward_llama(&mut fctx, self.weights, cache, t, pos, self.config).to_vec()
            };
            logits = out;
        }
        let mut gen_toks: Vec<usize> = Vec::with_capacity(MATCH_WINDOW_TOKENS);
        let mut next = argmax_first(&logits);
        for _ in 0..MATCH_WINDOW_TOKENS {
            if next == self.tok.eos_id() {
                break;
            }
            gen_toks.push(next);
            let pos = tokens.len() + gen_toks.len() - 1;
            let out =
                forward_llama(&mut fctx, self.weights, cache, next, pos, self.config).to_vec();
            next = argmax_first(&out);
        }
        gen_toks
    }

    /// The unarmed window (the dark arm's ICL / direct reads).
    pub fn generate_window_plain(&self, tokens: &[usize]) -> Vec<usize> {
        self.generate_window(tokens, usize::MAX, None, None)
    }

    /// Teacher-forced sum log-prob of `cont` after `tokens` (the rank-1
    /// scorer; sequential ascending folds, f64).
    pub fn teacher_forced_logprob(&self, tokens: &[usize], cont: &[usize]) -> f64 {
        let cache = &mut MultiLayerKVCache::new(self.config);
        let mut fctx = ForwardContext::new(self.config);
        fctx.rope_freq_table = self.weights.build_rope_freq_table(self.config);
        let mut logits: Vec<f32> = Vec::new();
        let mut pos = 0usize;
        for &t in tokens {
            let out = forward_llama(&mut fctx, self.weights, cache, t, pos, self.config).to_vec();
            logits = out;
            pos += 1;
        }
        let mut acc = 0.0f64;
        for &t in cont {
            let lse = log_sum_exp(&logits);
            acc += f64::from(logits[t]) - lse;
            let out = forward_llama(&mut fctx, self.weights, cache, t, pos, self.config).to_vec();
            logits = out;
            pos += 1;
        }
        acc
    }
}

impl SwapForward for LlamaSwapForward<'_> {
    fn generate_window(
        &self,
        tokens: &[usize],
        subj_pos: usize,
        replace_layer: Option<usize>,
        state: Option<&[f32]>,
    ) -> Vec<usize> {
        LlamaSwapForward::generate_window(self, tokens, subj_pos, replace_layer, state)
    }

    fn teacher_forced_logprob(&self, tokens: &[usize], cont: &[usize]) -> f64 {
        LlamaSwapForward::teacher_forced_logprob(self, tokens, cont)
    }
}

/// The A2 ternary recipient: the same driver contract over the qwen35
/// GDN-hybrid body. The replace rides
/// [`crate::deltanet::ternary_forward::forward_qwen_deltanet_ternary_with_replace`]
/// (the stage-split mutate seam — same body code, no loop copy); the
/// unarmed path is the plain ternary forward. The cache is bounded by
/// the ctx-clamped `config.block_size` (the Issue-929 clamp law — the
/// checkpoint's 128k-class context_length never sizes it).
#[cfg(feature = "deltanet_ternary_inference")]
pub struct TernarySwapForward<'a> {
    pub config: &'a crate::types::Config,
    pub weights: &'a crate::deltanet::QwenDeltaNetTernaryWeights,
    pub tok: &'a BpeTokenizer,
}

#[cfg(feature = "deltanet_ternary_inference")]
impl SwapForward for TernarySwapForward<'_> {
    fn generate_window(
        &self,
        tokens: &[usize],
        subj_pos: usize,
        replace_layer: Option<usize>,
        state: Option<&[f32]>,
    ) -> Vec<usize> {
        use crate::deltanet::forward::{HybridCache, HybridForwardScratch};
        use crate::deltanet::ternary_forward::{
            forward_qwen_deltanet_ternary, forward_qwen_deltanet_ternary_with_replace,
        };
        use crate::rope::RopeFreqTable;

        let cache = &mut HybridCache::with_layer_types_bounded(
            self.config,
            &self.weights.layer_types,
            self.config.block_size,
        );
        let scratch = &mut HybridForwardScratch::new(self.config);
        let rope = RopeFreqTable::new(
            self.config.rope_theta,
            crate::deltanet::forward::effective_rotary_dim(self.config),
        );
        let armed = replace_layer.is_some() && state.is_some();
        let layer = replace_layer.unwrap_or(0);
        let state = state.unwrap_or(&[]).to_vec();
        // The forward writes logits into the caller buffer's prefix on
        // the last stage; vocab > n_embd in practice, and the replace
        // leg reads n_embd — size for the max (the capture loop's shape).
        let mut buf = vec![0.0f32; self.config.vocab_size.max(self.config.n_embd)];
        let mut out_len = buf.len();
        for (pos, &t) in tokens.iter().enumerate() {
            let out = if armed && pos == subj_pos {
                forward_qwen_deltanet_ternary_with_replace(
                    &mut buf,
                    self.weights,
                    cache,
                    t,
                    pos,
                    self.config,
                    scratch,
                    &rope,
                    layer,
                    &state,
                )
            } else {
                forward_qwen_deltanet_ternary(
                    &mut buf,
                    self.weights,
                    cache,
                    t,
                    pos,
                    self.config,
                    scratch,
                    &rope,
                )
            };
            out_len = out.len();
        }
        let mut gen_toks: Vec<usize> = Vec::with_capacity(MATCH_WINDOW_TOKENS);
        let mut next = argmax_first(&buf[..out_len]);
        for _ in 0..MATCH_WINDOW_TOKENS {
            if next == self.tok.eos_id() {
                break;
            }
            gen_toks.push(next);
            let pos = tokens.len() + gen_toks.len() - 1;
            let out = forward_qwen_deltanet_ternary(
                &mut buf,
                self.weights,
                cache,
                next,
                pos,
                self.config,
                scratch,
                &rope,
            );
            next = argmax_first(out);
        }
        gen_toks
    }

    fn teacher_forced_logprob(&self, tokens: &[usize], cont: &[usize]) -> f64 {
        use crate::deltanet::forward::{HybridCache, HybridForwardScratch};
        use crate::deltanet::ternary_forward::forward_qwen_deltanet_ternary;
        use crate::rope::RopeFreqTable;

        let cache = &mut HybridCache::with_layer_types_bounded(
            self.config,
            &self.weights.layer_types,
            self.config.block_size,
        );
        let scratch = &mut HybridForwardScratch::new(self.config);
        let rope = RopeFreqTable::new(
            self.config.rope_theta,
            crate::deltanet::forward::effective_rotary_dim(self.config),
        );
        let mut buf = vec![0.0f32; self.config.vocab_size.max(self.config.n_embd)];
        let mut logits: Vec<f32> = Vec::new();
        let mut pos = 0usize;
        for &t in tokens {
            let out = forward_qwen_deltanet_ternary(
                &mut buf,
                self.weights,
                cache,
                t,
                pos,
                self.config,
                scratch,
                &rope,
            );
            logits = out.to_vec();
            pos += 1;
        }
        let mut acc = 0.0f64;
        for &t in cont {
            let lse = log_sum_exp(&logits);
            acc += f64::from(logits[t]) - lse;
            let out = forward_qwen_deltanet_ternary(
                &mut buf,
                self.weights,
                cache,
                t,
                pos,
                self.config,
                scratch,
                &rope,
            );
            logits = out.to_vec();
            pos += 1;
        }
        acc
    }
}

// ── the eval driver ─────────────────────────────────────────────────────

/// One paired fact resolved for evaluation: the prompt + subject span
/// recomputed from the corpus (the boundary law applies at eval time
/// too — a fact whose span broke at capture is filtered by the join
/// already, so a recompute failure here is a corpus/store mismatch and
/// refuses).
pub struct EvalFact {
    pub fact_idx: usize,
    pub tokens: Vec<usize>,
    pub subj_pos: usize,
}

/// Resolve a paired set into eval facts (corpus recompute, sequential —
/// the tokenizer is not Sync).
pub fn resolve_eval_facts(
    paired: &[PairedKeys],
    facts: &[Fact],
    tok: &BpeTokenizer,
) -> Result<Vec<EvalFact>> {
    let mut out = Vec::with_capacity(paired.len());
    for p in paired {
        let fact = &facts[p.fact];
        let rel = relation_of(fact.rel).map_err(|e| anyhow::anyhow!("fact {}: {e}", p.fact))?;
        let prompt = build_prompt(rel, &fact.subj);
        let (prefix, _suffix) = prompt_parts(rel, &fact.subj);
        let (tokens, subj_pos) = subject_tokens(tok, &prompt, &prefix).map_err(|e| {
            anyhow::anyhow!(
                "fact {}: boundary law failed at eval time but the capture row passed it — \
                 corpus/store mismatch: {e}",
                p.fact
            )
        })?;
        out.push(EvalFact {
            fact_idx: p.fact,
            tokens,
            subj_pos,
        });
    }
    Ok(out)
}

/// Evaluate one variant over one paired set: rate = hits / n (the hits
/// counted under the corpus recall decision). The forward fan-out is
/// rayon (facts are independent); the hit booleans are collected back
/// into fact order before the fold, so the parallel schedule cannot
/// reorder the outputs.
pub fn eval_variant(
    variant: &Variant,
    paired: &[PairedKeys],
    eval_facts: &[EvalFact],
    facts: &[Fact],
    tok: &BpeTokenizer,
    fwd: &dyn SwapForward,
) -> Result<(f64, usize, usize)> {
    let (rate, hits, n, _) = eval_variant_items(variant, paired, eval_facts, facts, tok, fwd)?;
    Ok((rate, hits, n))
}

/// [`eval_variant`] plus the per-item hit outcomes in paired order — the
/// paired shuffled-vs-identity offline re-read needs item-level
/// agreement, not just the aggregate (Bench 1298's feasibility census:
/// aggregates-only persistence made that re-read rig-dependent).
pub fn eval_variant_items(
    variant: &Variant,
    paired: &[PairedKeys],
    eval_facts: &[EvalFact],
    facts: &[Fact],
    tok: &BpeTokenizer,
    fwd: &dyn SwapForward,
) -> Result<(f64, usize, usize, Vec<bool>)> {
    if paired.len() != eval_facts.len() {
        bail!(
            "paired set {} != eval facts {} — resolve_eval_facts must run on the same set",
            paired.len(),
            eval_facts.len()
        );
    }
    let n = paired.len();
    if n == 0 {
        bail!("eval_variant: empty paired set");
    }
    let layer_b = variant.fit.meta.layer_b as usize;
    let hits_vec: Vec<bool> = paired
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let mut state = vec![0.0f32; variant.fit.d_b];
            let mut scratch = ApplyScratch::new(variant.fit.rank);
            variant.apply_at(paired, i, &mut state, &mut scratch)?;
            let ef = &eval_facts[i];
            let gen_toks =
                fwd.generate_window(&ef.tokens, ef.subj_pos, Some(layer_b), Some(&state));
            let fact = &facts[p.fact];
            let rel = relation_of(fact.rel).map_err(|e| anyhow::anyhow!("fact {}: {e}", p.fact))?;
            Ok::<bool, anyhow::Error>(recall_decision(&gen_toks, tok, fact, rel))
        })
        .collect::<Result<Vec<bool>>>()?;
    let hits = hits_vec.iter().filter(|hit| **hit).count();
    Ok((hits as f64 / n as f64, hits, n, hits_vec))
}

/// One arm's per-item outcomes over one paired set, keyed by corpus fact
/// index so arms re-align offline by fact, never by position alone.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ArmItems {
    pub arm: String,
    pub n: usize,
    pub items: Vec<ItemOutcome>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ItemOutcome {
    pub fact_idx: usize,
    pub hit: bool,
}

/// The paired offline re-read of two arms' per-item outcomes: exact
/// McNemar on the discordant pairs (Bench 1298's named diagnostic — the
/// 2 pp shuffled/identity inversion is real structure only if the
/// discordant wins are not a coin flip on n=102). Arms must carry the
/// SAME fact-index set; alignment is by fact, never by position.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct PairedRead {
    pub a_arm: String,
    pub b_arm: String,
    pub n: usize,
    pub a_hits: usize,
    pub b_hits: usize,
    pub both_hit: usize,
    pub both_miss: usize,
    /// Discordant: a hit, b miss.
    pub a_only_hit: usize,
    /// Discordant: b hit, a miss.
    pub b_only_hit: usize,
    pub mcnemar_p_two_sided: f64,
}

/// Exact two-sided McNemar p on the discordant table (b, c): under
/// X ~ Bin(b+c, 0.5), p = 2 · P(X ≤ min(b, c)), clamped to 1. The
/// binomial-coefficient sum runs scaled — C(nd, nd/2) overflows bare
/// f64 past nd ≈ 1030, and paired pools grow with the corpus bar.
pub fn mcnemar_exact(b: usize, c: usize) -> f64 {
    let nd = b + c;
    if nd == 0 {
        return 1.0;
    }
    let k = b.min(c);
    let mut term = 1.0f64; // C(nd, 0)
    let mut sum = 1.0f64;
    let mut scale_exp: i32 = 0;
    for j in 1..=k {
        term *= (nd - j + 1) as f64 / j as f64;
        sum += term;
        if sum > 1e250 {
            sum /= 1e250;
            term /= 1e250;
            scale_exp += 250;
        }
    }
    // p = 2 · sum_true / 2^nd with sum_true = sum · 2^scale_exp.
    let e = 2 * scale_exp - nd as i32;
    let p = if e >= 0 {
        2.0 * sum * 2f64.powi(e)
    } else {
        2.0 * sum / 2f64.powi(-e)
    };
    p.min(1.0)
}

/// Pair two arms' dumps into a [`PairedRead`]; refuses loudly on any
/// fact-set divergence — a silent positional misread is the exact
/// failure mode the fact-keyed dump exists to prevent.
pub fn paired_read(a: &ArmItems, b: &ArmItems) -> Result<PairedRead> {
    let mut ai = a.items.clone();
    let mut bi = b.items.clone();
    ai.sort_by_key(|it| it.fact_idx);
    bi.sort_by_key(|it| it.fact_idx);
    if ai.len() != bi.len() {
        bail!(
            "paired_read: {} has {} items, {} has {} — different paired sets",
            a.arm,
            ai.len(),
            b.arm,
            bi.len()
        );
    }
    let mut a_hits = 0usize;
    let mut b_hits = 0usize;
    let mut both_hit = 0usize;
    let mut both_miss = 0usize;
    let mut a_only = 0usize;
    let mut b_only = 0usize;
    for (x, y) in ai.iter().zip(bi.iter()) {
        if x.fact_idx != y.fact_idx {
            bail!(
                "paired_read: fact sets diverge ({} has fact {}, {} has fact {}) — alignment is the point",
                a.arm,
                x.fact_idx,
                b.arm,
                y.fact_idx
            );
        }
        if x.hit {
            a_hits += 1;
        }
        if y.hit {
            b_hits += 1;
        }
        match (x.hit, y.hit) {
            (true, true) => both_hit += 1,
            (false, false) => both_miss += 1,
            (true, false) => a_only += 1,
            (false, true) => b_only += 1,
        }
    }
    Ok(PairedRead {
        a_arm: a.arm.clone(),
        b_arm: b.arm.clone(),
        n: ai.len(),
        a_hits,
        b_hits,
        both_hit,
        both_miss,
        a_only_hit: a_only,
        b_only_hit: b_only,
        mcnemar_p_two_sided: mcnemar_exact(a_only, b_only),
    })
}

// ── layer selection + the report-only contrasts ─────────────────────────

/// One combo's val-transfer result (the selection input).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ComboVal {
    pub layer_a: usize,
    pub layer_b: usize,
    pub rank: usize,
    pub n_train: usize,
    pub n_val: usize,
    pub transfer_rate: f64,
    pub procrustes_scaled_residual: f32,
    pub pc_energy_a: f64,
    pub pc_energy_b: f64,
    pub scale: f64,
}

/// Select the (ℓA, ℓB) combo: argmax val transfer rate, first-max under
/// the (ℓA asc, ℓB asc) scan (strict `>` replaces — ties keep the
/// earlier combo).
pub fn select_combo(vals: &[ComboVal]) -> Result<usize> {
    let mut best: Option<usize> = None;
    for (i, v) in vals.iter().enumerate() {
        match best {
            None => best = Some(i),
            Some(b) => {
                if v.transfer_rate > vals[b].transfer_rate {
                    best = Some(i);
                }
            }
        }
    }
    best.with_context(|| "select_combo: empty val table")
}

/// The mKNN-style contrast: mean cosine similarity between the TRAIN
/// donor keys and recipient keys at (ℓA, ℓB) — geometric alignment with
/// no forward pass. Mean over facts of `cos(don[ℓA], rec[ℓB])`;
/// sequential ascending folds, f64. Same-architecture only (a raw
/// cosine between 3072-dim and 5120-dim keys does not exist).
pub fn mean_cosine_combo(train: &[PairedKeys], slot_a: usize, slot_b: usize) -> Result<f64> {
    if train.is_empty() {
        bail!("mean_cosine_combo: empty train set");
    }
    let mut acc = 0.0f64;
    let mut count = 0usize;
    for p in train {
        let a = p
            .don_keys
            .get(slot_a)
            .with_context(|| format!("fact {}: donor slot {slot_a}", p.fact))?;
        let b = p
            .rec_keys
            .get(slot_b)
            .with_context(|| format!("fact {}: recipient slot {slot_b}", p.fact))?;
        if a.len() != b.len() {
            bail!(
                "fact {}: cosine dims differ ({} vs {}) — cross-arch combos have no raw cosine; \
                 the mKNN contrast is same-architecture only",
                p.fact,
                a.len(),
                b.len()
            );
        }
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..a.len() {
            let x = f64::from(a[i]);
            let y = f64::from(b[i]);
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let den = na.sqrt() * nb.sqrt();
        if den > 1e-300 {
            acc += dot / den;
            count += 1;
        }
    }
    if count == 0 {
        bail!("mean_cosine_combo: all-zero key pairs (degenerate cosine)");
    }
    Ok(acc / count as f64)
}

/// The scale-law arm: the least-squares global scale on the TRAIN
/// projections of the fitted rotation,
/// `s_LS = ⟨A_pc·Rᵀ, B_pc⟩ / ‖A_pc·Rᵀ‖²_F` (f64 sequential folds).
pub fn least_squares_scale(fit: &PcSpaceFit, train: &[PairedKeys]) -> Result<f64> {
    let slot_a = fit.meta.layer_a as usize;
    let slot_b = fit.meta.layer_b as usize;
    let rank = fit.rank;
    let (don, rec, n, d_a, d_b) = flatten_combo(train, slot_a, slot_b)?;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut p = vec![0.0f32; rank];
    let mut q = vec![0.0f32; rank];
    for i in 0..n {
        // p = V_Aᵀ (h − μ_A) — the apply path's projection, re-done here
        // so the LS scale reads the same projections the map applies.
        p.fill(0.0);
        for c in 0..d_a {
            let hc = don[i * d_a + c] - fit.mean_a[c];
            let pcrow = &fit.pc_a[c * rank..(c + 1) * rank];
            for (pv, &pw) in p.iter_mut().zip(pcrow.iter()) {
                *pv += hc * pw;
            }
        }
        // q = R·p
        for (qv, rrow) in q.iter_mut().zip(fit.rotation.chunks_exact(rank)) {
            let mut acc = 0.0f32;
            for (rv, &pj) in rrow.iter().zip(p.iter()) {
                acc += rv * pj;
            }
            *qv = acc;
        }
        // B-side projection b_k = v_{B,k}·(h_B − μ_B) — q's lanes are
        // also the fold accumulator's index (element-wise products with
        // pc_b's k-lane strided reads).
        let row = &rec[i * d_b..(i + 1) * d_b];
        for (k, &qk) in q.iter().enumerate().take(rank) {
            let mut bp = 0.0f64;
            for (c, &v) in row.iter().enumerate() {
                bp += f64::from(v - fit.mean_b[c]) * f64::from(fit.pc_b[c * rank + k]);
            }
            num += f64::from(qk) * bp;
            den += f64::from(qk) * f64::from(qk);
        }
    }
    if den <= 1e-300 {
        bail!("least_squares_scale: ‖A_pc·Rᵀ‖² is zero — degenerate projections");
    }
    Ok(num / den)
}

/// The chained round-trip (the A1 two-model adaptation of the paper's
/// composition triple): fit the reverse map (recipient ℓB → donor ℓA)
/// on the same train pairs, apply forward then reverse to each TRAIN
/// donor key, report the mean cosine against the original key.
pub fn chained_roundtrip_cosine(
    forward: &PcSpaceFit,
    reverse: &PcSpaceFit,
    train: &[PairedKeys],
) -> Result<f64> {
    let slot_a = forward.meta.layer_a as usize;
    if forward.d_a != reverse.d_b || forward.d_b != reverse.d_a {
        bail!(
            "chained round-trip: fit dims do not compose (fwd {}→{}, rev {}→{})",
            forward.d_a,
            forward.d_b,
            reverse.d_a,
            reverse.d_b
        );
    }
    let mut acc = 0.0f64;
    let mut count = 0usize;
    let mut scratch_f = ApplyScratch::new(forward.rank);
    let mut scratch_r = ApplyScratch::new(reverse.rank);
    let mut mapped = vec![0.0f32; forward.d_b];
    let mut back = vec![0.0f32; forward.d_a];
    for p in train {
        let h = p
            .don_keys
            .get(slot_a)
            .with_context(|| format!("fact {}: donor slot {slot_a}", p.fact))?;
        forward
            .apply_key_into(h, &mut mapped, &mut scratch_f)
            .map_err(|e| anyhow::anyhow!("forward apply: {e}"))?;
        reverse
            .apply_key_into(&mapped, &mut back, &mut scratch_r)
            .map_err(|e| anyhow::anyhow!("reverse apply: {e}"))?;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for i in 0..h.len() {
            let x = f64::from(h[i]);
            let y = f64::from(back[i]);
            dot += x * y;
            na += x * x;
            nb += y * y;
        }
        let den = na.sqrt() * nb.sqrt();
        if den > 1e-300 {
            acc += dot / den;
            count += 1;
        }
    }
    if count == 0 {
        bail!("chained round-trip: all-zero keys (degenerate cosine)");
    }
    Ok(acc / count as f64)
}

// ── the G1 arithmetic ───────────────────────────────────────────────────

/// The measured rates the G1 verdict reads.
#[derive(Debug, Clone, Copy)]
pub struct G1Inputs {
    pub transfer: f64,
    pub identity: f64,
    pub random: f64,
    pub shuffled: f64,
    pub n_test: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum G1Outcome {
    /// All bars cleared, controls clean.
    Pass,
    /// transfer ≤ random + noise — the cross-arch negative extends.
    Negative,
    /// Controls not clean — the gate structure refuses the PASS.
    ControlsUnclean,
    /// Above random+noise, below the pass bars — neither issue verdict.
    Intermediate,
    /// Test pool below [`MIN_TEST_PAIRS`] — no verdict is readable.
    InsufficientPool,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct G1Verdict {
    pub outcome: G1Outcome,
    pub transfer: f64,
    pub identity: f64,
    pub random: f64,
    pub shuffled: f64,
    pub n_test: usize,
    /// Each pre-registered check with its measured margin.
    pub checks: Vec<G1Check>,
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct G1Check {
    pub name: String,
    pub passed: bool,
    pub detail: String,
}

/// The pre-registered G1 verdict (the rules are pinned in the module
/// doc; this fn is the ONLY place they are computed).
pub fn g1_verdict(inputs: &G1Inputs) -> G1Verdict {
    let mut checks = Vec::new();
    if inputs.n_test < MIN_TEST_PAIRS {
        checks.push(G1Check {
            name: "test_pool_floor".to_string(),
            passed: false,
            detail: format!("n_test {} < MIN_TEST_PAIRS {MIN_TEST_PAIRS}", inputs.n_test),
        });
        return G1Verdict {
            outcome: G1Outcome::InsufficientPool,
            transfer: inputs.transfer,
            identity: inputs.identity,
            random: inputs.random,
            shuffled: inputs.shuffled,
            n_test: inputs.n_test,
            checks,
        };
    }
    checks.push(G1Check {
        name: "test_pool_floor".to_string(),
        passed: true,
        detail: format!("n_test {} ≥ {MIN_TEST_PAIRS}", inputs.n_test),
    });

    // NEGATIVE first: the issue's negative branch outranks the controls
    // reading (a transfer at-or-below the random control is the
    // extension of the 424–427 negative whatever the controls did).
    let negative = inputs.transfer <= inputs.random + G1_NOISE_PP / 100.0;
    checks.push(G1Check {
        name: "negative_fired".to_string(),
        passed: negative,
        detail: format!(
            "transfer {:.4} vs random {:.4} + noise {:.2}pp",
            inputs.transfer, inputs.random, G1_NOISE_PP
        ),
    });
    if negative {
        return G1Verdict {
            outcome: G1Outcome::Negative,
            transfer: inputs.transfer,
            identity: inputs.identity,
            random: inputs.random,
            shuffled: inputs.shuffled,
            n_test: inputs.n_test,
            checks,
        };
    }

    // Controls clean (the landing pin): random < identity AND
    // shuffled ≤ identity.
    let controls_clean = inputs.random < inputs.identity && inputs.shuffled <= inputs.identity;
    checks.push(G1Check {
        name: "controls_clean".to_string(),
        passed: controls_clean,
        detail: format!(
            "random {:.4} < identity {:.4}: {} · shuffled {:.4} ≤ identity: {}",
            inputs.random,
            inputs.identity,
            inputs.random < inputs.identity,
            inputs.shuffled,
            inputs.shuffled <= inputs.identity
        ),
    });

    let bar_abs = inputs.transfer >= 0.15;
    checks.push(G1Check {
        name: "absolute_15pp".to_string(),
        passed: bar_abs,
        detail: format!("transfer {:.4} ≥ 0.15", inputs.transfer),
    });
    let bar_random = inputs.transfer >= 3.0 * inputs.random;
    checks.push(G1Check {
        name: "three_x_random".to_string(),
        passed: bar_random,
        detail: format!(
            "transfer {:.4} ≥ 3 × random {:.4}",
            inputs.transfer, inputs.random
        ),
    });
    let bar_identity = inputs.transfer >= 2.0 * inputs.identity;
    checks.push(G1Check {
        name: "two_x_identity".to_string(),
        passed: bar_identity,
        detail: format!(
            "transfer {:.4} ≥ 2 × identity {:.4}",
            inputs.transfer, inputs.identity
        ),
    });

    let outcome = if !controls_clean {
        G1Outcome::ControlsUnclean
    } else if bar_abs && bar_random && bar_identity {
        G1Outcome::Pass
    } else {
        G1Outcome::Intermediate
    };
    G1Verdict {
        outcome,
        transfer: inputs.transfer,
        identity: inputs.identity,
        random: inputs.random,
        shuffled: inputs.shuffled,
        n_test: inputs.n_test,
        checks,
    }
}

// ── stats ───────────────────────────────────────────────────────────────

/// Wilson 95% score interval lower bound (the fleet's stats discipline:
/// a rate alone is never the claim). n=0 → 0.0.
pub fn wilson_lcb(hits: usize, n: usize) -> f64 {
    if n == 0 || hits == 0 {
        return 0.0;
    }
    let z = 1.959963984540054f64; // 95% two-sided
    let p = hits as f64 / n as f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n as f64;
    let center = p + z2 / (2.0 * n as f64);
    let rad = z * (p * (1.0 - p) / n as f64 + z2 / (4.0 * n as f64 * n as f64)).sqrt();
    ((center - rad) / denom).clamp(0.0, 1.0)
}

// ── artifact persistence (the frozen-map claim) ─────────────────────────

/// Encode + write the fit artifact; returns the BLAKE3 digest (the
/// report pin). Layout: `<out>/fits/<la>_<lb>.i1254ft`.
pub fn write_fit_artifact(fit: &PcSpaceFit, out_dir: &Path) -> Result<String> {
    let dir = out_dir.join("fits");
    std::fs::create_dir_all(&dir)?;
    let bytes =
        crate::i1254_fit::encode_artifact(fit).map_err(|e| anyhow::anyhow!("encode: {e}"))?;
    let path = fit_artifact_path(
        out_dir,
        fit.meta.layer_a as usize,
        fit.meta.layer_b as usize,
    );
    let tmp = path.with_extension("i1254ft.tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        use std::io::Write;
        f.write_all(&bytes)?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp, &path)?;
    Ok(crate::i1254_fit::artifact_digest(&bytes))
}

/// Read a stored fit artifact back (resume path).
pub fn read_fit_artifact(out_dir: &Path, layer_a: usize, layer_b: usize) -> Result<PcSpaceFit> {
    let path = fit_artifact_path(out_dir, layer_a, layer_b);
    let bytes = std::fs::read(&path).with_context(|| format!("artifact {}", path.display()))?;
    crate::i1254_fit::decode_artifact(&bytes)
        .map_err(|e| anyhow::anyhow!("decode {}: {e}", path.display()))
}

pub fn fit_artifact_path(out_dir: &Path, layer_a: usize, layer_b: usize) -> PathBuf {
    out_dir
        .join("fits")
        .join(format!("{layer_a}_{layer_b}.i1254ft"))
}

/// Atomic JSON write (tmp + rename + fsync) — the store discipline.
pub fn write_json_atomic<T: serde::Serialize>(path: &Path, value: &T) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension("json.tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        use std::io::Write;
        f.write_all(serde_json::to_string_pretty(value)?.as_bytes())?;
        f.write_all(b"\n")?;
        f.sync_data()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

// ── the dark-memory arm (report-only) ───────────────────────────────────

/// The dark set: donor recalls, recipient misses (boundary-ok, test
/// split) — the facts a serving swap would have to be worth anything
/// on. Resolved from the capture stores' ROWS (the recall booleans
/// captured at capture time), never re-derived.
pub fn dark_fact_indices(
    donor_rows: &[crate::i1254_capture::CaptureRow],
    recipient_rows: &[crate::i1254_capture::CaptureRow],
    facts: &[Fact],
) -> Vec<usize> {
    let rec_by_fact: std::collections::HashMap<usize, bool> = recipient_rows
        .iter()
        .filter(|r| r.boundary_ok)
        .map(|r| (r.fact, r.recall))
        .collect();
    let mut dark = Vec::new();
    for dr in donor_rows {
        if !dr.boundary_ok || !dr.recall {
            continue;
        }
        let Some(&rec_recall) = rec_by_fact.get(&dr.fact) else {
            continue;
        };
        if rec_recall {
            continue;
        }
        // test split only (the report-only arm reads the held-out set)
        if matches!(split_of(&facts[dr.fact].subj), Split::Test) {
            dark.push(dr.fact);
        }
    }
    dark.sort_unstable();
    dark.truncate(DARK_MAX_FACTS);
    dark
}

/// Rank-1-of-≤50: teacher-force each candidate object after the prompt,
/// score by SUM token log-prob, report the true object's rank (1-based;
/// None = the true object is not among the candidates). Tie rule: on
/// equal score the earlier candidate wins.
pub fn rank1_rank(
    fwd: &dyn SwapForward,
    tokens: &[usize],
    candidates: &[Vec<usize>],
    true_tokens: &[usize],
) -> Result<Option<usize>> {
    let mut scored: Vec<(f64, usize)> = Vec::with_capacity(candidates.len());
    for (ci, cand) in candidates.iter().enumerate() {
        let score = fwd.teacher_forced_logprob(tokens, cand);
        scored.push((score, ci));
    }
    scored.sort_by(|a, b| {
        b.0.partial_cmp(&a.0)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.1.cmp(&b.1))
    });
    Ok(scored
        .iter()
        .position(|(_, ci)| candidates[*ci].as_slice() == true_tokens)
        .map(|rank| rank + 1))
}

fn log_sum_exp(logits: &[f32]) -> f64 {
    let mut max = f64::NEG_INFINITY;
    for &v in logits {
        let v = f64::from(v);
        if v > max {
            max = v;
        }
    }
    if !max.is_finite() {
        return max;
    }
    let mut acc = 0.0f64;
    for &v in logits {
        acc += (f64::from(v) - max).exp();
    }
    max + acc.ln()
}

/// Build the rank-1 candidate token lists for a relation: the distinct
/// first-surface objects over the whole corpus (corpus order, dedup by
/// the object's first entry), each tokenized as the generation
/// continuation shape (`" " + obj`), capped at [`DARK_MAX_CANDIDATES`].
pub fn rank1_candidates(rel: &Relation, facts: &[Fact], tok: &BpeTokenizer) -> Vec<Vec<usize>> {
    let mut seen = std::collections::HashSet::new();
    let mut cands = Vec::new();
    for f in facts {
        if f.rel != rel.code {
            continue;
        }
        let Some(obj) = f.obj.first() else {
            continue;
        };
        if !seen.insert(obj.clone()) {
            continue;
        }
        let text = format!(" {obj}");
        cands.push(tok.encode(&text));
        if cands.len() >= DARK_MAX_CANDIDATES {
            break;
        }
    }
    cands
}

/// The ICL prompt shape: `k` solved exemplars (same relation, TRAIN
/// split, subjects ≠ the query's, corpus order) then the query prompt.
/// Returns (full_prompt, prefix_ending_at_query_subject) for
/// [`subject_tokens`].
pub fn icl_prompt(
    rel: &Relation,
    query_fact: &Fact,
    facts: &[Fact],
    k: usize,
) -> Result<(String, String)> {
    let mut exemplars = Vec::new();
    for f in facts {
        if f.rel != rel.code || f.subj == query_fact.subj {
            continue;
        }
        if !matches!(split_of(&f.subj), Split::Train) {
            continue;
        }
        let obj = f
            .obj
            .first()
            .with_context(|| format!("relation {}: empty obj", rel.code))?;
        exemplars.push(format!("{}{}", build_prompt(rel, &f.subj), obj));
        if exemplars.len() >= k {
            break;
        }
    }
    if exemplars.len() < k {
        bail!(
            "ICL: relation {} has only {} train exemplars (< {k})",
            rel.code,
            exemplars.len()
        );
    }
    let (prefix, _suffix) = prompt_parts(rel, &query_fact.subj);
    let mut full = String::new();
    for ex in &exemplars {
        full.push_str(ex);
        full.push('\n');
    }
    let query = build_prompt(rel, &query_fact.subj);
    let icl_prefix = format!("{full}{prefix}");
    full.push_str(&query);
    Ok((full, icl_prefix))
}

// ── tests ───────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fa_posterior::SplitMix64;
    use crate::i1254_capture::CaptureRow;

    /// A deterministic synthetic paired set with a known exact-linear
    /// map: rec_key = σ · don_key · Mᵀ (+ mean offset) inside an
    /// orthogonal rotation. Both sides share the ambient dim `d` so one
    /// fixture serves the driver plumbing (the closed-form solve's own
    /// exactness is the fit plane's tests).
    fn synthetic_paired(n: usize, d: usize, sigma: f32, seed: u64) -> Vec<PairedKeys> {
        let mut rng = SplitMix64::new(seed);
        let mut rot = vec![0.0f32; d * d];
        for i in 0..d {
            let j = (i + 1) % d;
            rot[(i * d + j)] = if i % 2 == 0 { 1.0 } else { -1.0 };
        }
        let mut paired = Vec::with_capacity(n);
        for i in 0..n {
            let mut don = vec![0.0f32; d];
            for c in 0..d {
                don[c] = (rng.next_u64() >> 40) as f32 / 16777216.0 - 128.0;
            }
            let mut rec = vec![0.0f32; d];
            for r in 0..d {
                let mut acc = 0.0f32;
                for c in 0..d {
                    acc += don[c] * rot[(r * d + c)];
                }
                rec[r] = sigma * acc + 3.0;
            }
            paired.push(PairedKeys {
                fact: i,
                don_keys: vec![don, vec![0.0; d]],
                rec_keys: vec![rec, vec![0.0; d]],
            });
        }
        paired
    }

    fn fit_fixture(n: usize, d: usize) -> (Vec<PairedKeys>, PcSpaceFit) {
        let paired = synthetic_paired(n, d, 1.7, 42);
        let (don, rec, n_out, _, _) = flatten_combo(&paired, 0, 0).unwrap();
        let rank = effective_rank(n_out).unwrap();
        let fit = fit_pc_space_procrustes(
            FitMeta {
                layer_a: 0,
                layer_b: 0,
            },
            &don,
            &rec,
            n_out,
            rank,
        )
        .unwrap();
        (paired, fit)
    }

    #[test]
    fn flatten_and_fit_recover_the_synthetic_map() {
        let (n, d, sigma) = (128usize, 96usize, 1.7f32);
        let paired = synthetic_paired(n, d, sigma, 42);
        let (don, rec, n_out, d_a, d_b) = flatten_combo(&paired, 0, 0).unwrap();
        assert_eq!(n_out, n);
        assert_eq!((d_a, d_b), (d, d));
        let rank = effective_rank(n).unwrap();
        assert!(rank <= DEFAULT_RANK && rank <= n / 2);
        let fit = fit_pc_space_procrustes(
            FitMeta {
                layer_a: 0,
                layer_b: 0,
            },
            &don,
            &rec,
            n,
            rank,
        )
        .unwrap();
        // The scaled residual is ~0 on this exact fixture (rotation ×
        // spread-scale absorbs σ AND the mean offset).
        assert!(
            fit.procrustes_scaled_residual < 1e-4,
            "scaled residual {} not ~0 on the exact-linear fixture",
            fit.procrustes_scaled_residual
        );
        // Apply path: the variant's map reconstructs the recipient key.
        let variant = Variant::transfer(fit);
        let mut state = vec![0.0f32; d];
        let mut scratch = ApplyScratch::new(variant.fit.rank);
        variant
            .apply_at(&paired, 0, &mut state, &mut scratch)
            .unwrap();
        let truth = &paired[0].rec_keys[0];
        let err: f64 = state
            .iter()
            .zip(truth)
            .map(|(a, b)| ((*a - *b) as f64).powi(2))
            .sum();
        let norm: f64 = truth.iter().map(|v| (*v as f64).powi(2)).sum();
        assert!(
            err / norm.max(1e-300) < 1e-4,
            "apply path relative error {} too high",
            err / norm.max(1e-300)
        );
    }

    #[test]
    fn variant_builders_substitute_rotation_only() {
        let (paired, fit) = fit_fixture(96, 64);
        let rank = fit.rank;
        let id = Variant::identity(&fit);
        assert_eq!(id.fit.rank, fit.rank);
        assert_eq!(id.fit.scale, fit.scale, "identity keeps the spread scale");
        assert_eq!(id.fit.pc_a, fit.pc_a);
        assert_eq!(
            id.fit.rotation,
            identity_rotation(rank),
            "identity variant carries the identity rotation"
        );
        let rnd = Variant::random_rotation(&fit).unwrap();
        assert_ne!(rnd.fit.rotation, identity_rotation(rank));
        let rnd2 = Variant::random_rotation(&fit).unwrap();
        assert_eq!(
            rnd.fit.rotation, rnd2.fit.rotation,
            "haar seed pins the draw"
        );
        let sh = Variant::shuffled(fit.clone());
        assert_eq!(sh.donor_shift, Some(1));
        let k0 = sh.donor_key(&paired, 0);
        let k1 = sh.donor_key(&paired, 1);
        assert_eq!(
            k0, &paired[1].don_keys[0],
            "shift-by-one: fact 0 gets fact 1's key"
        );
        assert_eq!(k1, &paired[2].don_keys[0]);
    }

    #[test]
    fn rank_adaptation_laws() {
        assert_eq!(effective_rank(4096).unwrap(), DEFAULT_RANK);
        assert_eq!(effective_rank(200).unwrap(), 100);
        let err = format!("{}", effective_rank(63).unwrap_err());
        assert!(
            err.contains("MIN_RANK"),
            "refusal must name the floor: {err}"
        );
        assert_eq!(effective_rank(64).unwrap(), MIN_RANK);
    }

    #[test]
    fn g1_verdict_table() {
        let v = g1_verdict(&G1Inputs {
            transfer: 0.42,
            identity: 0.18,
            random: 0.03,
            shuffled: 0.15,
            n_test: 140,
        });
        assert_eq!(v.outcome, G1Outcome::Pass, "checks: {:?}", v.checks);

        let v = g1_verdict(&G1Inputs {
            transfer: 0.03,
            identity: 0.02,
            random: 0.025,
            shuffled: 0.02,
            n_test: 140,
        });
        assert_eq!(v.outcome, G1Outcome::Negative);

        let v = g1_verdict(&G1Inputs {
            transfer: 0.50,
            identity: 0.05,
            random: 0.08,
            shuffled: 0.04,
            n_test: 140,
        });
        assert_eq!(v.outcome, G1Outcome::ControlsUnclean);

        let v = g1_verdict(&G1Inputs {
            transfer: 0.20,
            identity: 0.15,
            random: 0.02,
            shuffled: 0.10,
            n_test: 140,
        });
        assert_eq!(v.outcome, G1Outcome::Intermediate);

        let v = g1_verdict(&G1Inputs {
            transfer: 0.90,
            identity: 0.10,
            random: 0.01,
            shuffled: 0.02,
            n_test: 59,
        });
        assert_eq!(v.outcome, G1Outcome::InsufficientPool);
    }

    #[test]
    fn mcnemar_exact_known_values() {
        // 2 * (C(11,0) + C(11,1)) / 2^11
        let p = mcnemar_exact(10, 1);
        assert!((p - 24.0 / 2048.0).abs() < 1e-12, "mcnemar(10,1) = {p}");
        assert_eq!(mcnemar_exact(0, 0), 1.0);
        // 2 * (1 + 7 + 21 + 35) / 128 = 1.0 exactly (all integer-valued)
        assert_eq!(mcnemar_exact(3, 4), 1.0);
        let p = mcnemar_exact(0, 8);
        assert!((p - 2.0 / 256.0).abs() < 1e-12, "mcnemar(0,8) = {p}");
        // the scaled path (bare f64 would overflow C(1000, 400))
        let p = mcnemar_exact(600, 400);
        assert!(p > 0.0 && p < 1.0, "mcnemar(600,400) = {p}");
    }

    #[test]
    fn paired_read_counts_and_refuses_misalignment() {
        let a = ArmItems {
            arm: "identity".into(),
            n: 4,
            items: vec![
                ItemOutcome {
                    fact_idx: 1,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 2,
                    hit: false,
                },
                ItemOutcome {
                    fact_idx: 3,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 5,
                    hit: false,
                },
            ],
        };
        let b = ArmItems {
            arm: "shuffled".into(),
            n: 4,
            items: vec![
                ItemOutcome {
                    fact_idx: 1,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 2,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 3,
                    hit: false,
                },
                ItemOutcome {
                    fact_idx: 5,
                    hit: false,
                },
            ],
        };
        let r = paired_read(&a, &b).unwrap();
        assert_eq!(r.n, 4);
        assert_eq!(r.a_hits, 2);
        assert_eq!(r.b_hits, 2);
        assert_eq!(r.both_hit, 1);
        assert_eq!(r.both_miss, 1);
        assert_eq!(r.a_only_hit, 1);
        assert_eq!(r.b_only_hit, 1);
        assert_eq!(r.mcnemar_p_two_sided, mcnemar_exact(1, 1));
        let bad = ArmItems {
            arm: "x".into(),
            n: 4,
            items: vec![
                ItemOutcome {
                    fact_idx: 1,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 2,
                    hit: false,
                },
                ItemOutcome {
                    fact_idx: 3,
                    hit: true,
                },
                ItemOutcome {
                    fact_idx: 9,
                    hit: false,
                },
            ],
        };
        let err = format!("{}", paired_read(&a, &bad).unwrap_err());
        assert!(
            err.contains("diverge"),
            "refusal must name the defect: {err}"
        );
        let short = ArmItems {
            arm: "y".into(),
            n: 2,
            items: vec![ItemOutcome {
                fact_idx: 1,
                hit: true,
            }],
        };
        let err = format!("{}", paired_read(&a, &short).unwrap_err());
        assert!(err.contains("different paired sets"), "refusal: {err}");
    }

    #[test]
    fn wilson_lcb_known_values() {
        assert_eq!(wilson_lcb(0, 140), 0.0);
        let lcb = wilson_lcb(42, 140);
        assert!(
            (0.22..=0.24).contains(&lcb),
            "wilson lcb(42/140) = {lcb} outside the sanity band"
        );
        assert!(wilson_lcb(30, 140) < wilson_lcb(31, 140));
    }

    #[test]
    fn select_combo_first_max_scan_order() {
        let mk = |la: usize, lb: usize, rate: f64| ComboVal {
            layer_a: la,
            layer_b: lb,
            rank: 32,
            n_train: 100,
            n_val: 40,
            transfer_rate: rate,
            procrustes_scaled_residual: 0.5,
            pc_energy_a: 0.8,
            pc_energy_b: 0.8,
            scale: 1.2,
        };
        let vals = vec![
            mk(6, 14, 0.30),
            mk(6, 15, 0.50),
            mk(7, 14, 0.50),
            mk(7, 15, 0.20),
        ];
        let idx = select_combo(&vals).unwrap();
        assert_eq!(
            (vals[idx].layer_a, vals[idx].layer_b),
            (6, 15),
            "tie must keep the earlier (ℓA, ℓB)"
        );
    }

    #[test]
    fn least_squares_scale_matches_spread_on_exact_fixture() {
        let (paired, fit) = fit_fixture(128, 96);
        let s_ls = least_squares_scale(&fit, &paired).unwrap();
        let rel_dev = (s_ls - fit.scale).abs() / fit.scale;
        assert!(
            rel_dev < 0.05,
            "LS scale {s_ls} vs spread {} diverges {rel_dev} on the exact fixture",
            fit.scale
        );
    }

    #[test]
    fn chained_roundtrip_recovers_on_exact_fixture() {
        let (n, d) = (128usize, 96usize);
        let paired = synthetic_paired(n, d, 1.7, 42);
        let (don, rec, n_out, _, _) = flatten_combo(&paired, 0, 0).unwrap();
        let rank = effective_rank(n_out).unwrap();
        let fwd = fit_pc_space_procrustes(
            FitMeta {
                layer_a: 0,
                layer_b: 0,
            },
            &don,
            &rec,
            n_out,
            rank,
        )
        .unwrap();
        let rev = fit_pc_space_procrustes(
            FitMeta {
                layer_a: 0,
                layer_b: 0,
            },
            &rec,
            &don,
            n_out,
            rank,
        )
        .unwrap();
        let cos = chained_roundtrip_cosine(&fwd, &rev, &paired).unwrap();
        assert!(
            cos > 0.99,
            "round-trip cosine {cos} too low on the exact fixture"
        );
    }

    #[test]
    fn dark_set_reads_rows_not_claims() {
        let mk_row = |fact: usize, recall: bool| CaptureRow {
            fact,
            rel: "c".into(),
            split: 'S',
            subj_pos: 5,
            n_tokens: 10,
            recall,
            boundary_ok: true,
            note: String::new(),
        };
        let facts = vec![
            Fact {
                rel: "c",
                subj: "France".into(), // pinned Test bucket
                obj: vec!["Paris".into()],
            },
            Fact {
                rel: "c",
                subj: "Io".into(), // pinned Train bucket
                obj: vec!["Jupiter".into()],
            },
            Fact {
                rel: "c",
                subj: "Sherlock Holmes".into(), // pinned Train bucket
                obj: vec!["Arthur Conan Doyle".into()],
            },
        ];
        let donor_rows: Vec<CaptureRow> = (0..3usize).map(|i| mk_row(i, true)).collect();
        let recipient_rows: Vec<CaptureRow> = (0..3usize).map(|i| mk_row(i, false)).collect();
        let dark = dark_fact_indices(&donor_rows, &recipient_rows, &facts);
        assert_eq!(
            dark,
            vec![0usize],
            "only the Test-bucket dark fact qualifies"
        );
    }

    #[test]
    fn artifact_roundtrip_preserves_the_fit() {
        let (_paired, fit) = fit_fixture(96, 64);
        let bytes = crate::i1254_fit::encode_artifact(&fit).unwrap();
        let back = crate::i1254_fit::decode_artifact(&bytes).unwrap();
        assert_eq!(back.rank, fit.rank);
        assert_eq!(back.rotation, fit.rotation);
        assert_eq!(back.scale.to_bits(), fit.scale.to_bits());
    }
}
