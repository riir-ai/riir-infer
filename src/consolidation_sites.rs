//! Training-free consolidation write-site selection + the sequential
//! retention ledger (riir-infer Issue 1339 — the SCoL distill, Research
//! 060). Everything here rides the [`crate::closed_form_write`] feature; no
//! new feature key (the PoC posture is the write lane's own flag).
//!
//! **VERDICT (Bench 1362, 2026-12-24): REPORT-ONLY — the T3 pre-registered
//! falsifier fired.** No training-free arm reaches the authored arm's
//! acquisition on the 5-fact same-frame battle corpus (every bar fails;
//! fit=0.000 on every fact; the installed pairs flood the probe family and
//! fractional retention goes 0-to-negative). The extraction is refuted for
//! this lane at the current write-capacity premise: the site choice is not
//! the binding constraint, the write envelope is. The arms stay compiled as
//! the MEASUREMENT INSTRUMENT (flag-off byte-identical; re-run costs
//! ~11 h/arm and the corpus recipe is committed at
//! `examples/i1339_t3_facts.json`) — no promotion path is claimed, no
//! default/production routing. Re-open: a NEW signal family (never a
//! threshold retune) AND a corpus inside the write lane's envelope (fit > 0
//! is the premise gate). The retention ledger below is NOT demoted by this
//! verdict — it measured the collapse correctly.
//!
//! Two selector arms, ordered by the claim they test (the issue's T1.1):
//!
//! - **Arm A — `FisherFD` (PRIMARY)**: the paper's premise. Per-layer
//!   loss-sensitivity = mean over R fixed probe draws of `(ΔL/ε)²` where
//!   `ΔL := (L(+ε·v) − L(−ε·v))/2` — the SYMMETRIC squared-difference form
//!   (sign-robust; even-order contamination cancels; the determinism bar
//!   names this form). This is a squared-difference estimator, NOT a
//!   one-sided derivative. Probe directions are rank-1 overlay pairs
//!   `(a: key-side unit vec, b: out-side unit vec)` drawn from SplitMix64
//!   keyed on `(weights digest, layer index, draw index)` — stateless, the
//!   census seed law. Loss `L` = the answer-token negative log-likelihood at
//!   a pinned position (the corpus rows carry `(seq, pos)`); one prefill per
//!   evaluation, 2·R·L cheap prefills per fact — priced for the 0.8B Cell A
//!   posture only ([`FD_FISHER_MAX_LAYERS`] refuses larger checkpoints loud).
//!   Documented alternative estimator (NOT shipped): central second
//!   difference `[L(+ε)+L(−ε)−2L]/ε²` along the candidate write direction.
//! - **Arm B — `WandaLayer` (cheap CONTROL — claim-scope test, not the
//!   premise)**: the WANDA forward saliency law `Σ |W_ij|·‖x_j‖` at the
//!   down_proj write site, the matrix this lane actually edits. Divergence
//!   from the issue text, recorded: the issue names the
//!   `WandaGateCapture` posture (`src/adapter/wanda.rs`), but that capture
//!   site is `#[cfg(feature = "deletion_mask")]`-gated in the forward — a
//!   coupling this PoC posture refuses. Arm B instead reads `x` from the
//!   write lane's OWN capture sink ([`crate::closed_form_write::CaptureSink`],
//!   the down-proj input rows — the TRUE wanda input at the write site),
//!   feature-clean under `closed_form_write` alone. An Arm B win claims
//!   nothing about loss-sensitivity selection (the issue's wording).

use katgpt_core::quant_error_lora::QuantErrorLora;

/// Which selector arm produced an [`LayerImportance`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SelectorArm {
    /// FD-Fisher proxy — the primary arm (the paper's premise).
    FisherFD,
    /// WANDA-layer forward saliency at the write site — the cheap control.
    WandaLayer,
}

impl SelectorArm {
    /// Lower-case name for the manifest echo.
    pub fn name(self) -> &'static str {
        match self {
            SelectorArm::FisherFD => "fisher-fd",
            SelectorArm::WandaLayer => "wanda-layer",
        }
    }
}

/// Provenance echoed beside every [`LayerImportance`] — the manifest rows
/// pin the arm, the base digest, and (Fisher only) the estimator knobs.
#[derive(Clone, Debug)]
pub struct ImportanceProvenance {
    pub arm: SelectorArm,
    /// The weights digest the scores were measured over (the probe seed's
    /// key basis for Fisher; the saliency's checkpoint for Wanda).
    pub weights_digest: [u8; 32],
    /// Fisher only: the pinned perturbation magnitude.
    pub eps: Option<f32>,
    /// Fisher only: probe draws per layer (R).
    pub probe_draws: Option<usize>,
    /// Captured token rows feeding the norms (Wanda only).
    pub captured_rows: Option<usize>,
}

/// Per-layer importance scores, index = layer id `0..n_layers` (dense).
#[derive(Clone, Debug)]
pub struct LayerImportance {
    pub scores: Vec<f64>,
    pub provenance: ImportanceProvenance,
}

impl LayerImportance {
    /// Number of scored layers.
    pub fn n_layers(&self) -> usize {
        self.scores.len()
    }
}

/// The minimal surface the scorers drive — implemented by
/// [`crate::closed_form_write::QwenFactWriteModel`] (real model) and by the
/// fixture's toy (known-answer). Keeping it a trait makes the fixture
/// hermetic: no checkpoint, no tokenizer.
pub trait ImportanceSurface {
    /// Layer count the surface arms (probes outside `0..n_layers` refuse).
    fn n_layers(&self) -> usize;
    /// `(key_dim, out_dim)` — the rank-1 probe pair's two widths.
    fn probe_dims(&self) -> (usize, usize);
    /// The base weights digest — the Fisher probe seed's key basis.
    fn surface_digest(&self) -> [u8; 32];
    /// The loss `L` under a ±ε rank-1 overlay `(a, sign·ε·b)` mounted at
    /// `layer`, teacher-forced over `(seq, pos)`. Implementations mount the
    /// probe ALONE (a clean perturbation, any prior table set aside and
    /// restored) and MUST refuse a layer outside their armed set loud.
    fn loss_with_probe(
        &mut self,
        layer: usize,
        dir: &ProbeDir,
        sign: i8,
        eps: f32,
        seq: &[u32],
        pos: usize,
    ) -> Result<f64, String>;
    /// Arm B half: per-layer column RMS norms of the down_proj INPUT rows
    /// captured over `seq` (the write lane's own capture sink), plus the
    /// captured row count. Layers the surface cannot capture refuse.
    fn capture_input_norms(&mut self, seq: &[u32]) -> Result<(Vec<Vec<f32>>, usize), String>;
}

/// One rank-1 probe direction: `a` over the key dim (`mlp`), `b` over the
/// out dim (`n_embd`). Both unit-norm. The overlay pair is
/// `QuantErrorLora { a, b: sign·ε·b, rank: 1, .. }`.
#[derive(Clone, Debug)]
pub struct ProbeDir {
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

// ── the census seed law: SplitMix64 keyed on (digest, layer, draw) ──────

/// Deterministic SplitMix64 stream step (the canonical gamma constants).
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Derive the rank-1 probe direction for `(digest, layer, draw)` — unit
/// vectors sampled from the uniform cube and L2-normalized (direction
/// sampling needs no Gaussian; the law is DETERMINISM, the distribution is
/// disclosed here). Two calls with the same key are bit-identical.
pub fn derive_probe(
    digest: &[u8; 32],
    layer: usize,
    draw: usize,
    key_dim: usize,
    out_dim: usize,
) -> ProbeDir {
    let mut h = blake3::Hasher::new();
    h.update(digest);
    h.update(&(layer as u64).to_le_bytes());
    h.update(&(draw as u64).to_le_bytes());
    let seed = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().expect("8 bytes"));
    let mut sm = seed;
    let sample_unit = |sm: &mut u64, n: usize| -> Vec<f32> {
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            let u = (splitmix64(sm) >> 11) as f64 * (1.0 / (1u64 << 53) as f64); // [0,1)
            v.push((u * 2.0 - 1.0) as f32);
        }
        let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for x in &mut v {
                *x /= norm;
            }
        } else {
            v[0] = 1.0; // degenerate draw — axis vector, still deterministic
        }
        v
    };
    ProbeDir {
        a: sample_unit(&mut sm, key_dim),
        b: sample_unit(&mut sm, out_dim),
    }
}

// ── Arm A: the FD-Fisher layer scorer ───────────────────────────────────

/// Priced for the 0.8B Cell A posture only — the arm refuses larger
/// checkpoints loud (the issue's feasibility bound; the cell echoes it).
pub const FD_FISHER_MAX_LAYERS: usize = 32;
/// Probe draws per layer (R) — the issue's pinned value.
pub const FISHER_DRAW_R: usize = 4;
/// Pinned perturbation magnitude ε — echoed in the provenance.
pub const FD_PROBE_EPS: f32 = 0.01;

/// Arm A: per-layer `(ΔL/ε)²` mean over R draws and corpus rows, ΔL the
/// symmetric `(L(+ε) − L(−ε))/2`. Cost:
/// `2·draws·n_layers·corpus.len()` loss evaluations.
pub fn fisher_fd_scores<S: ImportanceSurface>(
    m: &mut S,
    corpus: &[(Vec<u32>, usize)],
    eps: f32,
    draws: usize,
) -> Result<LayerImportance, String> {
    let n_layers = m.n_layers();
    if n_layers > FD_FISHER_MAX_LAYERS {
        return Err(format!(
            "fisher-fd: {} layers exceeds the FD_FISHER_MAX_LAYERS={FD_FISHER_MAX_LAYERS} bound — the arm is priced for the 0.8B Cell A posture only",
            n_layers
        ));
    }
    if corpus.is_empty() {
        return Err("fisher-fd: empty loss corpus".to_string());
    }
    assert!(draws >= 1, "fisher-fd: draws must be >= 1");
    let digest = m.surface_digest();
    let (key_dim, out_dim) = m.probe_dims();
    let mut scores = vec![0.0f64; n_layers];
    for (layer, score) in scores.iter_mut().enumerate() {
        let mut acc = 0.0f64;
        for draw in 0..draws {
            let dir = derive_probe(&digest, layer, draw, key_dim, out_dim);
            for (seq, pos) in corpus {
                let lp = m.loss_with_probe(layer, &dir, 1, eps, seq, *pos)?;
                let lm = m.loss_with_probe(layer, &dir, -1, eps, seq, *pos)?;
                let dl = (lp - lm) / 2.0;
                let dle = dl / f64::from(eps);
                acc += dle * dle;
            }
        }
        *score = acc / (draws * corpus.len()) as f64;
    }
    Ok(LayerImportance {
        scores,
        provenance: ImportanceProvenance {
            arm: SelectorArm::FisherFD,
            weights_digest: digest,
            eps: Some(eps),
            probe_draws: Some(draws),
            captured_rows: None,
        },
    })
}

// ── Arm B: the WANDA-layer control ─────────────────────────────────

/// Arm B: per-layer WANDA saliency `Σ |W_ij|·‖x_j‖` over the layer's
/// down_proj (the write site — the matrix this lane edits; `x` = the
/// captured down-proj input rows, the TRUE wanda input there). `norms[l]`
/// is the per-column RMS from [`ImportanceSurface::capture_input_norms`].
/// Refuses a norms/weights width mismatch and a non-dense down_proj loud.
pub fn wanda_layer_scores_from_norms(
    weights: &crate::deltanet::weights::QwenDeltaNetWeights,
    norms: &[Vec<f32>],
    captured_rows: usize,
    weights_digest: [u8; 32],
) -> Result<LayerImportance, String> {
    if norms.len() != weights.layers.len() {
        return Err(format!(
            "wanda-layer: {} norm vectors for {} layers",
            norms.len(),
            weights.layers.len()
        ));
    }
    let mut scores = Vec::with_capacity(norms.len());
    for (l, (layer, norms_l)) in weights.layers.iter().zip(norms.iter()).enumerate() {
        let cols = norms_l.len();
        let sum: f64 = match &layer.down_proj {
            crate::deltanet::weights::Proj::Dense { data, .. } => {
                if !data.len().is_multiple_of(cols) {
                    return Err(format!(
                        "wanda-layer: layer {l} down_proj len {} not divisible by {cols} columns",
                        data.len()
                    ));
                }
                // saliency law at the write site: Σ |W_ij|·norm_j (Issue-940
                // fold order: sequential over the row-major buffer).
                let mut acc = 0.0f64;
                for (idx, w) in data.iter().enumerate() {
                    acc += f64::from(w.abs()) * f64::from(norms_l[idx % cols]);
                }
                acc
            }
            #[cfg(feature = "deltanet_ternary_inference")]
            crate::deltanet::weights::Proj::Ternary(_) => {
                return Err(format!(
                    "wanda-layer: layer {l} down_proj is ternary — the dense lane only"
                ));
            }
        };
        scores.push(sum);
    }
    Ok(LayerImportance {
        scores,
        provenance: ImportanceProvenance {
            arm: SelectorArm::WandaLayer,
            weights_digest,
            eps: None,
            probe_draws: None,
            captured_rows: Some(captured_rows),
        },
    })
}

// ── the real-model surface impl (Qwen35-hybrid dense, Cell A posture) ──

impl ImportanceSurface for crate::closed_form_write::QwenFactWriteModel<'_> {
    fn n_layers(&self) -> usize {
        self.config.n_layer
    }

    fn probe_dims(&self) -> (usize, usize) {
        (self.config.mlp_hidden, self.config.n_embd)
    }

    fn surface_digest(&self) -> [u8; 32] {
        crate::closed_form_write::weights_digest(self.weights)
    }

    fn loss_with_probe(
        &mut self,
        layer: usize,
        dir: &ProbeDir,
        sign: i8,
        eps: f32,
        seq: &[u32],
        pos: usize,
    ) -> Result<f64, String> {
        if layer >= self.config.n_layer {
            return Err(format!(
                "loss_with_probe: layer {layer} outside the armed set (n_layer={})",
                self.config.n_layer
            ));
        }
        if sign != 1 && sign != -1 {
            return Err(format!("loss_with_probe: sign must be ±1, got {sign}"));
        }
        let (mlp, n) = (self.config.mlp_hidden, self.config.n_embd);
        if dir.a.len() != mlp || dir.b.len() != n {
            return Err(format!(
                "loss_with_probe: probe widths a={} b={} vs dims ({mlp}, {n})",
                dir.a.len(),
                dir.b.len()
            ));
        }
        let pair = QuantErrorLora {
            a: dir.a.clone(),
            b: dir.b.iter().map(|x| x * (eps * sign as f32)).collect(),
            alpha: 1.0,
            rank: 1,
            in_dim: mlp,
            out_dim: n,
        };
        // Mount the probe ALONE (a clean perturbation): any prior overlay
        // table is set aside and restored byte-exact — the probe never
        // leaves state behind.
        let saved = self.weights.closed_form_overlays.take();
        katgpt_core::closed_form_weight_write::FactWriteModel::set_layer_overlays(
            self,
            layer,
            &[pair],
        );
        // One prefill: −ln p(seq[pos] | seq[..pos]) — the pinned loss (the
        // answer token under its ask; the write lane's acquisition site).
        let loss =
            -katgpt_core::closed_form_weight_write::FactWriteModel::token_logprob(self, seq, pos);
        self.weights.closed_form_overlays = saved;
        Ok(loss)
    }

    fn capture_input_norms(&mut self, seq: &[u32]) -> Result<(Vec<Vec<f32>>, usize), String> {
        use katgpt_core::closed_form_weight_write::FactWriteModel as FWM;
        let n_layers = self.config.n_layer;
        // Capture ALL layers: the adapter's edited set is widened to the
        // whole stack — the probe session owns its adapter (the cell binds
        // one per importance run and discards it; a constructor session is
        // never shared with a probe session).
        self.edited = (0..n_layers).collect();
        let positions: Vec<usize> = (0..seq.len()).collect();
        let caps = FWM::capture_at(self, seq, &positions);
        if caps.len() != n_layers {
            return Err(format!(
                "capture_input_norms: {} captures for {n_layers} layers",
                caps.len()
            ));
        }
        let mut norms = Vec::with_capacity(n_layers);
        let mut rows = usize::MAX;
        for (l, cap) in caps.iter().enumerate() {
            if cap.n_pos == 0 {
                return Err(format!("capture_input_norms: layer {l} captured no rows"));
            }
            rows = rows.min(cap.n_pos);
            if cap.keys.len() != cap.n_pos * self.config.mlp_hidden {
                return Err(format!(
                    "capture_input_norms: layer {l} keys {} for {} rows × {}",
                    cap.keys.len(),
                    cap.n_pos,
                    self.config.mlp_hidden
                ));
            }
            // Per-column RMS over the captured rows (the wanda norm law:
            // sqrt of the mean square — sequential f64 fold, Issue-940).
            let mlp = self.config.mlp_hidden;
            let mut col_sq = vec![0.0f64; mlp];
            for r in 0..cap.n_pos {
                for (c, v) in cap.keys[r * mlp..(r + 1) * mlp].iter().enumerate() {
                    col_sq[c] += f64::from(*v) * f64::from(*v);
                }
            }
            norms.push(
                col_sq
                    .iter()
                    .map(|s| (s / cap.n_pos as f64).sqrt() as f32)
                    .collect(),
            );
        }
        let rows = if rows == usize::MAX { 0 } else { rows };
        Ok((norms, rows))
    }
}

// ── T1.2: the selector ──────────────────────────────────────────────────

/// Deterministic top-k by score, DESCENDING score with FIRST-INDEX ties
/// (the Issue-940 tie law: at equal scores the lower layer id wins),
/// output ASCENDING by layer id. Refuses `k > n_layers` and any NaN score
/// loud. Allocation: the returned Vec only — the selection is an in-place
/// partial selection sort over the returned buffer (the issue's alloc law).
pub fn select_sites(imp: &LayerImportance, k: usize) -> Result<Vec<usize>, String> {
    let n = imp.scores.len();
    if k > n {
        return Err(format!("select_sites: k={k} exceeds the {n} scored layers"));
    }
    for (i, s) in imp.scores.iter().enumerate() {
        if s.is_nan() {
            return Err(format!("select_sites: NaN score at layer {i}"));
        }
    }
    if k == 0 {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..n).collect();
    // Partial selection sort, strict `>` so the earlier index holds ties.
    for i in 0..k {
        let mut best = i;
        for j in (i + 1)..n {
            if imp.scores[order[j]] > imp.scores[order[best]] {
                best = j;
            }
        }
        order.swap(i, best);
    }
    order.truncate(k);
    order.sort_unstable();
    Ok(order)
}

// ── Phase 2: the sequential retention ledger (pure math half) ───────────

/// The M[i][j] margin matrix: `M[i][j]` = fact j's battle margin measured
/// under the write state that has facts `0..=i` installed. `None` = the
/// fact had no measurable battle at that state (excluded from the means,
/// counted in the echo). Diagonal `M[j][j]` = the acquisition margin.
#[derive(Clone, Debug, Default)]
pub struct RetentionLedger {
    /// Row-major `[states × facts]`, `states == facts == N`.
    pub m: Vec<Vec<Option<f64>>>,
    /// The facts digest the J-sample keyed on (echo).
    pub facts_digest: [u8; 32],
}

impl RetentionLedger {
    /// (a) final-row retention: mean over j of `M[N-1][j]` (Some cells only;
    /// None when no cell measured).
    pub fn retention_raw(&self) -> Option<f64> {
        self.row_mean(self.m.len().saturating_sub(1))
    }

    /// (b) the fractional variant: per-fact final drop normalized by the
    /// fact's own acquisition margin —
    /// `frac_j = (M[N-1][j] − M[j][j]) / max(|M[j][j]|, ε)` — so a
    /// large-margin fact cannot dominate the retention signal (the paper's
    /// fractional-degradation law adapted from LL units to margin units;
    /// ε = 1e-6 pins the degenerate-diagonal arm). Mean over the scored
    /// cells; NEGATIVE = material lost.
    pub fn retention_fractional(&self) -> Option<f64> {
        let last = self.m.len().saturating_sub(1);
        let eps = 1e-6f64;
        let mut acc = 0.0f64;
        let mut n = 0usize;
        for j in 0..self.m.len() {
            if let (Some(final_m), Some(acq)) = (self.m[last][j], self.m[j][j]) {
                acc += (final_m - acq) / acq.abs().max(eps);
                n += 1;
            }
        }
        (n > 0).then(|| acc / n as f64)
    }

    /// Mean of row `i` over Some cells.
    fn row_mean(&self, i: usize) -> Option<f64> {
        let row = self.m.get(i)?;
        let (sum, n) = row.iter().fold((0.0f64, 0usize), |(s, n), v| match v {
            Some(x) => (s + x, n + 1),
            None => (s, n),
        });
        (n > 0).then(|| sum / n as f64)
    }
}

/// The T2.1 cost law: for N > [`LEDGER_FULL_MATRIX_MAX`] facts, each state
/// re-measures a seeded sample of [`LEDGER_SAMPLE_J`] earlier facts instead
/// of the full row — SplitMix64 keyed on the facts digest (stateless,
/// replay-stable), disclosed as `sampled_j` in the manifest echo.
pub const LEDGER_FULL_MATRIX_MAX: usize = 8;
pub const LEDGER_SAMPLE_J: usize = 8;

/// The j-columns state `i` measures: the full `0..=i` window, or — past the
/// full-matrix bound — the seeded J-sample UNION the diagonal (the diagonal
/// is always measured: the fractional variant reads it).
pub fn ledger_sample_columns(facts_digest: &[u8; 32], n_facts: usize, state: usize) -> Vec<usize> {
    let mut cols: Vec<usize> = (0..=state).collect();
    if n_facts > LEDGER_FULL_MATRIX_MAX && cols.len() > LEDGER_SAMPLE_J {
        let mut h = blake3::Hasher::new();
        h.update(facts_digest);
        h.update(&(state as u64).to_le_bytes());
        let seed = u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().expect("8 bytes"));
        let mut sm = seed;
        // Rejection-sample distinct j in 0..=state until J columns.
        let mut sampled: Vec<usize> = Vec::with_capacity(LEDGER_SAMPLE_J);
        let mut guard = 0usize;
        while sampled.len() < LEDGER_SAMPLE_J && guard < 4096 {
            guard += 1;
            let j = (splitmix64(&mut sm) as usize) % (state + 1);
            if !sampled.contains(&j) {
                sampled.push(j);
            }
        }
        sampled.sort_unstable();
        if !sampled.contains(&state) {
            sampled.push(state);
            sampled.sort_unstable();
        }
        cols = sampled;
    }
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOY_DIGEST: [u8; 32] = [7u8; 32];

    /// 4-layer toy: layer 2 answers probes with sensitivity 3.0, layer 0
    /// with 1.0, layers 1/3 dead. The response is `sign·ε·10·s·b[0]` — the
    /// expected scores re-derive from the SAME [`derive_probe`] law.
    struct ToySurface {
        armed: usize,
        mlp: usize,
        n: usize,
    }
    impl ImportanceSurface for ToySurface {
        fn n_layers(&self) -> usize {
            self.armed
        }
        fn probe_dims(&self) -> (usize, usize) {
            (self.mlp, self.n)
        }
        fn surface_digest(&self) -> [u8; 32] {
            TOY_DIGEST
        }
        fn loss_with_probe(
            &mut self,
            layer: usize,
            dir: &ProbeDir,
            sign: i8,
            eps: f32,
            _seq: &[u32],
            _pos: usize,
        ) -> Result<f64, String> {
            if layer >= self.armed {
                return Err(format!("toy: layer {layer} outside the armed set"));
            }
            let s: f64 = match layer {
                0 => 1.0,
                2 => 3.0,
                _ => 0.0,
            };
            let resp = f64::from(sign) * f64::from(eps) * 10.0 * f64::from(dir.b[0]);
            Ok(2.0 + resp * s)
        }
        fn capture_input_norms(&mut self, _seq: &[u32]) -> Result<(Vec<Vec<f32>>, usize), String> {
            Err("toy: capture not armed".to_string())
        }
    }

    fn corpus() -> Vec<(Vec<u32>, usize)> {
        vec![(vec![1, 2, 3], 2)]
    }

    #[test]
    fn t13_known_answer_ordering_and_tie_pin() {
        let mut toy = ToySurface {
            armed: 4,
            mlp: 3,
            n: 2,
        };
        let imp =
            fisher_fd_scores(&mut toy, &corpus(), FD_PROBE_EPS, FISHER_DRAW_R).expect("toy scores");
        // Known answer re-derived from the same public seed law. The toy
        // response is L± = 2 ± ε·10·s·b[0], so ΔL/ε = 10·s·b[0] — the ε
        // cancels (the response carries it).
        let mut expected = [0.0f64; 4];
        for (layer, exp) in expected.iter_mut().enumerate() {
            let s: f64 = match layer {
                0 => 1.0,
                2 => 3.0,
                _ => 0.0,
            };
            let mut acc = 0.0;
            for draw in 0..FISHER_DRAW_R {
                let dir = derive_probe(&TOY_DIGEST, layer, draw, 3, 2);
                let dle = 10.0 * s * f64::from(dir.b[0]);
                acc += dle * dle;
            }
            *exp = acc / FISHER_DRAW_R as f64;
        }
        for (l, (got, exp)) in imp.scores.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() < 1e-9,
                "layer {l}: {got} vs expected {exp}"
            );
        }
        assert!(imp.scores[2] > imp.scores[0]);
        assert_eq!(imp.scores[1], 0.0);
        assert_eq!(imp.scores[3], 0.0);
        // Tie pin: layers 1/3 both zero — k=3 must take {0,1,2}, never {3}.
        let sel = select_sites(&imp, 3).expect("select");
        assert_eq!(sel, vec![0, 1, 2], "first-index tie law");
        // Top-1 is the strong layer.
        assert_eq!(select_sites(&imp, 1).expect("select"), vec![2]);
    }

    #[test]
    fn t12_refusals_and_alloc_free_shape() {
        let mut toy = ToySurface {
            armed: 4,
            mlp: 3,
            n: 2,
        };
        let imp = fisher_fd_scores(&mut toy, &corpus(), FD_PROBE_EPS, FISHER_DRAW_R).unwrap();
        assert!(select_sites(&imp, 5).is_err(), "k > n refuses");
        assert!(select_sites(&imp, 0).unwrap().is_empty());
        // NaN refusal loud.
        let mut bad = imp.clone();
        bad.scores[1] = f64::NAN;
        assert!(select_sites(&bad, 1).is_err());
    }

    #[test]
    fn t13_negative_arm_layer_outside_armed_set_refuses() {
        let mut toy = ToySurface {
            armed: 4,
            mlp: 3,
            n: 2,
        };
        let dir = derive_probe(&TOY_DIGEST, 0, 0, 3, 2);
        let err = toy
            .loss_with_probe(7, &dir, 1, FD_PROBE_EPS, &[1, 2, 3], 2)
            .expect_err("layer outside the armed set refuses");
        assert!(err.contains("outside the armed set"), "{err}");
    }

    #[test]
    fn derive_probe_deterministic_and_unit() {
        let d1 = derive_probe(&TOY_DIGEST, 2, 1, 8, 5);
        let d2 = derive_probe(&TOY_DIGEST, 2, 1, 8, 5);
        assert_eq!(d1.a, d2.a);
        assert_eq!(d1.b, d2.b);
        let nrm: f32 = d1.a.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((nrm - 1.0).abs() < 1e-5, "a not unit: {nrm}");
        let nrm_b: f32 = d1.b.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((nrm_b - 1.0).abs() < 1e-5, "b not unit: {nrm_b}");
        // Different keys derive different directions.
        let d3 = derive_probe(&TOY_DIGEST, 3, 1, 8, 5);
        assert_ne!(d1.a, d3.a);
    }

    #[test]
    fn fisher_fd_refuses_oversized_checkpoint_loud() {
        let mut toy = ToySurface {
            armed: FD_FISHER_MAX_LAYERS + 1,
            mlp: 3,
            n: 2,
        };
        let err = fisher_fd_scores(&mut toy, &corpus(), FD_PROBE_EPS, FISHER_DRAW_R)
            .expect_err("oversized checkpoint refuses");
        assert!(err.contains("priced for the 0.8B Cell A posture"), "{err}");
    }

    #[test]
    fn t23_ledger_red_green_pair() {
        // GREEN arm: a later write damages fact 0 — the fractional variant
        // must read NEGATIVE and the raw variant below the acquisition.
        let ledger = RetentionLedger {
            m: vec![vec![Some(1.0)], vec![Some(0.2), Some(0.8)]],
            facts_digest: [0u8; 32],
        };
        let raw = ledger.retention_raw().expect("raw");
        let frac = ledger.retention_fractional().expect("frac");
        // Raw mean over BOTH facts: (0.2 + 0.8)/2 = 0.5.
        assert!((raw - 0.5).abs() < 1e-12, "raw {raw}");
        // Fractional: fact0 (0.2−1.0)/1.0 = −0.8; fact1 (0.8−0.8)/0.8 = 0.0
        // → mean −0.4 — the normalization doing its job (the big-margin
        // fact's loss is not diluted, the untouched fact contributes 0).
        assert!((frac - (-0.4)).abs() < 1e-12, "frac {frac}");
        assert!(frac < 0.0, "interference detected (negative fractional)");
        // RED arm (the false-positive check): no interference — every later
        // state preserves fact 0's margin — the fractional reads ~0.
        let clean = RetentionLedger {
            m: vec![vec![Some(1.0)], vec![Some(1.0), Some(0.8)]],
            facts_digest: [0u8; 32],
        };
        let frac_clean = clean.retention_fractional().expect("frac");
        assert!(
            frac_clean.abs() < 1e-12,
            "no-interference reads ~0, got {frac_clean}"
        );
        // None cells excluded: a fact with no measurable battle never
        // dominates the mean. 3 facts, fact 0 battle-less (None at every
        // state); fact 1 degrades 1.0 → 0.5 under fact 2's write; fact 2
        // acquires 0.9 and holds. Cells past the diagonal are None (a fact
        // is never measured before its own install).
        let partial = RetentionLedger {
            m: vec![
                vec![None, None, None],
                vec![None, Some(1.0), None],
                vec![None, Some(0.5), Some(0.9)],
            ],
            facts_digest: [0u8; 32],
        };
        // Raw final row: mean(0.5, 0.9) = 0.7 — the None never enters.
        assert!((partial.retention_raw().unwrap() - 0.7).abs() < 1e-12);
        // Fractional: j=1 → (0.5−1.0)/1.0 = −0.5; j=2 → 0.0; mean −0.25.
        assert!((partial.retention_fractional().unwrap() - (-0.25)).abs() < 1e-12);
    }

    #[test]
    fn t21_sample_columns_full_window_under_bound_and_seeded_past_it() {
        // N ≤ 8: every state measures its full 0..=i window.
        let cols = ledger_sample_columns(&[1u8; 32], 4, 2);
        assert_eq!(cols, vec![0, 1, 2]);
        // N > 8 past the bound: at most J columns, always including the
        // diagonal, deterministic ×2.
        let a = ledger_sample_columns(&[9u8; 32], 12, 10);
        let b = ledger_sample_columns(&[9u8; 32], 12, 10);
        assert_eq!(a, b, "replay-stable");
        assert!(a.len() <= LEDGER_SAMPLE_J + 1, "len {}", a.len());
        assert!(a.contains(&10), "diagonal always measured");
        assert!(a.windows(2).all(|w| w[0] < w[1]), "ascending distinct");
    }
}
