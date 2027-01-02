//! The Weave-8B forward: the `eltokh7/weave-8b-v0.1` backbone + relational
//! head as a Rust transcription over the pinned safetensors.
//!
//! Contract of record: rethink plan 024 (the serving-posture
//! pre-registration; addendum A = the T0 census) + this repo's plan 645
//! (the implementation plan).
//!
//! Submodule layout (plan 645 P4c slice 3 — keeps every `.rs` file under the
//! ~2048-line discipline):
//! - [`types`]: pinned digest/geometry constants, error enum, weight structs,
//!   batch & output bundles.
//! - [`loader`]: streaming sha256 verification, backbone + full 655-row head
//!   safetensors mapping (P11 strict census enforcement), calibration JSON.
//! - [`backbone`]: dense Qwen3-Embedding-8B prefill + layer-20 evoformer
//!   pair-grid bias + layer-16 intrinsic pre-upper split capture.
//! - [`feedback`]: `IntrinsicPairBranch`, `PhrasePairCrossScorer`,
//!   `EvoformerPairFeedback`, and `RecurrentLoopBridge` transcriptions.
//! - [`pairformer`]: 3-layer `MiniPairformer` (triangles + selective witness +
//!   axial attention + hint machinery + `extra_z0` + post-layer `fuse`).
//! - [`heads`]: 9 relation heads composition (`_finalize_heads`), DEC curl
//!   diagnostic, and `calibrate_link_nm_logit`.
//!
//! License wall (plan 024 T4): CC-BY-NC-4.0 — measurement/research ONLY;
//! never a product surface, never a commercial distillation teacher.
//! OFFLINE measurement lane, NATIVE-ONLY, opt-in `weave8b`.

pub mod backbone;
pub mod feedback;
pub mod heads;
pub mod loader;
pub mod pairformer;
pub mod types;

pub use backbone::{BackboneFeedback, BackboneOutput, forward_backbone, forward_backbone_with_feedback};
pub use feedback::{
    compute_evo_feedback, compute_intrinsic_local, compute_loop_latent_delta,
    compute_loop_pair_recycle, intrinsic_compute_signed_deltas, intrinsic_fuse,
    intrinsic_project_z0, run_phrase_scorer,
};
pub use heads::{
    calibrate_link_nm_logit, compose_pair_scores, compose_pair_scores_with_extras,
};
pub use loader::{
    WeaveHeadFile, WeaveLayerDeltas, load_backbone, load_backbone_from_source, load_calibration,
    load_checkpoint, load_full_checkpoint, load_full_checkpoint_with_geometry, load_head_file,
    open_verified, verify_sha256,
};
pub use pairformer::{run_pairformer, run_pairformer_with_extras};
pub use types::{
    CALIBRATION_FILE, CALIBRATION_SHA256, CHOO_SIOW_ITERS, CONFIG_SHA256, EVO_DIM, EVO_LAYER,
    HEAD_DIM, HEAD_FILE, HEAD_SHA256, HF_COMMIT, HIDDEN, HINT_ASYMDIM, HINT_SYMDIM,
    INT_PROJ_DIM, IntrinsicOutput, LOOP_LATENT_DIM, MLP_HIDDEN, N_HEADS, N_KV_HEADS, N_SUBSPACES,
    NUM_LAYERS, PAIR_DIM, PF_HEADS, PHRASE_DIM, PHRASE_HEADS, PHRASE_MAX_BINS, PHRASE_VAL_DIM,
    PINNED_GEOMETRY, PINNED_HEAD_TENSOR_COUNT, PAIR_DIM as WEAVE_PAIR_DIM, PairScores,
    PairformerExtras, PairformerInput, PairformerOutput, PhraseOutput, RMS_EPS, ROPE_THETA,
    SHARD_NAMES, SHARD_SHA256, SPLIT_LAYER, SUBSPACE_DIM, VOCAB, Weave8bError,
    WeaveBackboneWeights, WeaveBatch, WeaveCheckpoint, WeaveCosMod, WeaveEvoFeedback,
    WeaveFilmRow, WeaveGeometry, WeaveHeadWeights, WeaveIntrinsicFuse, WeaveIntrinsicMlp,
    WeaveLayerWeights, WeavePairBias, WeavePairformerLayer, WeavePhraseCmpMlp, WeaveTriPath,
    WeaveTriPathD64, CalibrationRow,
};

// ── P1 scaffold seam (kept for existing P1/P2 refusal tests) ──────────

/// Scaffold refusal seam retained until P6's serve bin wraps [`WeaveCheckpoint`].
#[allow(dead_code)]
#[derive(Debug)]
pub struct Weave8b;

#[allow(dead_code)]
impl Weave8b {
    /// Refuses until P6's serve bin lands (use [`load_full_checkpoint`] for
    /// direct offline forward passes).
    pub fn new() -> Result<Self, Weave8bError> {
        Err(Weave8bError::MissingArtifact {
            path: "P2 loader not landed (plan 645)".to_string(),
        })
    }
}

// ── P4a self-contained pieces: Choo-Siow + calibration + pooling ──────

/// The Choo-Siow log-matching solver (`keltokhy/weave` @ `e7641e6f`,
/// `model.py` L1378-1451, f64 throughout): 4 warm IPFP iterations, then
/// `n_iters` damped-Newton steps on the `(la, lb)` potentials with diagonal +
/// cross Hessian and `1e-6` damping, step capped at `2 / max(|step|)`,
/// early-stop when both marginals are within `1e-6` from iter 2 on even iters.
/// Returns `(log_p_ij, log_p_i0, log_p_0j, max_residual)` — the residual is
/// REPORTED, never silenced.
pub fn choo_siow_log_matching(
    logw: &[Vec<f64>],
    n_iters: usize,
) -> (Vec<Vec<f64>>, Vec<f64>, Vec<f64>, f64) {
    let nl = logw.len();
    let nr = if nl == 0 { 0 } else { logw[0].len() };

    let upd = |ls: f64| -> f64 {
        if ls > 20.0 {
            -ls
        } else {
            -((0.5 * ls.clamp(-f64::INFINITY, 20.0)).exp()).asinh()
        }
    };

    // Stable logsumexp over a slice (avoids underflow when all entries << -90).
    let lse = |vals: &[f64]| -> f64 {
        let m = vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        if !m.is_finite() {
            return m;
        }
        let s: f64 = vals.iter().map(|&v| (v - m).exp()).sum();
        m + s.ln()
    };

    // Warm-up: 4 plain IPFP rounds (exact model.py L1390-1396).
    let mut lb = vec![0.0f64; nr];
    let mut la = vec![0.0f64; nl];
    let mut tmp = Vec::with_capacity(nl.max(nr));
    for _ in 0..4 {
        for (i, row) in logw.iter().enumerate() {
            tmp.clear();
            for (j, &w) in row.iter().enumerate() {
                tmp.push(w + lb[j]);
            }
            la[i] = upd(lse(&tmp));
        }
        for j in 0..nr {
            tmp.clear();
            for (i, row) in logw.iter().enumerate() {
                tmp.push(row[j] + la[i]);
            }
            lb[j] = upd(lse(&tmp));
        }
    }

    // Newton refinement (exact model.py L1399-1421).
    for it in 0..n_iters {
        let mut p = vec![vec![0.0f64; nr]; nl];
        for i in 0..nl {
            for j in 0..nr {
                p[i][j] = (logw[i][j] + la[i] + lb[j]).exp();
            }
        }
        let p_i0: Vec<f64> = la.iter().map(|a| (2.0 * a).exp()).collect();
        let p_0j: Vec<f64> = lb.iter().map(|b| (2.0 * b).exp()).collect();
        let mut ga = vec![0.0f64; nl];
        let mut gb = vec![0.0f64; nr];
        for i in 0..nl {
            ga[i] = p[i].iter().sum::<f64>() + p_i0[i] - 1.0;
        }
        for j in 0..nr {
            gb[j] = (0..nl).map(|i| p[i][j]).sum::<f64>() + p_0j[j] - 1.0;
        }
        if it >= 2 && (it & 1) == 0 {
            let m = ga
                .iter()
                .fold(0.0f64, |a, b| a.max(b.abs()))
                .max(gb.iter().fold(0.0f64, |a, b| a.max(b.abs())));
            if m < 1e-6 {
                break;
            }
        }
        let dim = nl + nr;
        let mut hess = vec![vec![0.0f64; dim]; dim];
        for i in 0..nl {
            hess[i][i] = p[i].iter().sum::<f64>() + 2.0 * p_i0[i];
        }
        for j in 0..nr {
            hess[nl + j][nl + j] = (0..nl).map(|i| p[i][j]).sum::<f64>() + 2.0 * p_0j[j];
        }
        for i in 0..nl {
            for j in 0..nr {
                hess[i][nl + j] = p[i][j];
                hess[nl + j][i] = p[i][j];
            }
        }
        for (i, r) in hess.iter_mut().enumerate() {
            r[i] += 1e-6;
        }
        let g: Vec<f64> = ga.iter().chain(gb.iter()).copied().collect();
        let neg_g: Vec<f64> = g.iter().map(|x| -x).collect();
        let mut step = solve_dense(&hess, &neg_g);
        // Exact model.py L1419: step * (2.0 / max(|step|).max(2.0)).
        let max_abs = step.iter().map(|v| v.abs()).fold(0.0f64, f64::max).max(2.0);
        let cap = 2.0 / max_abs;
        for v in step.iter_mut() {
            *v *= cap;
        }
        for i in 0..nl {
            la[i] += step[i];
        }
        for j in 0..nr {
            lb[j] += step[nl + j];
        }
    }

    let mut log_p_ij = vec![vec![0.0f64; nr]; nl];
    for i in 0..nl {
        for j in 0..nr {
            log_p_ij[i][j] = logw[i][j] + la[i] + lb[j];
        }
    }
    let log_p_i0: Vec<f64> = la.iter().map(|a| 2.0 * a).collect();
    let log_p_0j: Vec<f64> = lb.iter().map(|b| 2.0 * b).collect();
    let mut max_residual = 0.0f64;
    for i in 0..nl {
        let row: f64 = log_p_ij[i].iter().map(|l| l.exp()).sum::<f64>() + log_p_i0[i].exp();
        max_residual = max_residual.max((row - 1.0).abs());
    }
    for j in 0..nr {
        let col: f64 = (0..nl).map(|i| log_p_ij[i][j].exp()).sum::<f64>() + log_p_0j[j].exp();
        max_residual = max_residual.max((col - 1.0).abs());
    }
    (log_p_ij, log_p_i0, log_p_0j, max_residual)
}

fn solve_dense(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut m = a.to_vec();
    let mut rhs = b.to_vec();
    for col in 0..n {
        let mut piv = col;
        let mut best = m[col][col].abs();
        for (r, row) in m.iter().enumerate().skip(col + 1) {
            let v = row[col].abs();
            if v > best {
                best = v;
                piv = r;
            }
        }
        if piv != col {
            m.swap(col, piv);
            rhs.swap(col, piv);
        }
        let diag = m[col][col];
        if diag.abs() < 1e-18 {
            continue;
        }
        // The elimination vector, read-only; the mutable borrow replaces it
        // with its updated self (m[col][k] for k > col is untouched below `col`).
        let pivot_vals: Vec<f64> = m[col][col..n].to_vec();
        for r in (col + 1)..n {
            let f = m[r][col] / diag;
            if f == 0.0 {
                continue;
            }
            for (k, mrc) in m[r][col..n].iter_mut().enumerate() {
                *mrc -= f * pivot_vals[k];
            }
            rhs[r] -= f * rhs[col];
        }
    }
    let mut x = vec![0.0f64; n];
    for i in (0..n).rev() {
        let mut s = rhs[i];
        for k in (i + 1)..n {
            s -= m[i][k] * x[k];
        }
        let diag = m[i][i];
        x[i] = if diag.abs() < 1e-18 { 0.0 } else { s / diag };
    }
    x
}

/// Signed calibration (`engine.py` `_apply_signed_calibration`):
/// `logit / temp + bias` in f64, then `sigmoid(clamp(±30))` →
/// `[support, against, none]` per pair.
pub fn apply_signed_calibration(
    pres_logits: &[Vec<f64>],
    sign_logits: &[Vec<f64>],
    n: usize,
    cal_graph: &CalibrationRow,
    cal_n2: &CalibrationRow,
) -> Vec<[f64; 3]> {
    let cfg = if n == 2 { cal_n2 } else { cal_graph };
    let mut out = Vec::with_capacity(pres_logits.len() * pres_logits[0].len());
    for i in 0..pres_logits.len() {
        for j in 0..pres_logits[i].len() {
            let pl = pres_logits[i][j] / cfg.pres_temp + cfg.pres_bias;
            let sl = sign_logits[i][j] / cfg.sign_temp + cfg.sign_bias;
            let p_edge = 1.0 / (1.0 + (-pl.clamp(-30.0, 30.0)).exp());
            let p_pos = 1.0 / (1.0 + (-sl.clamp(-30.0, 30.0)).exp());
            out.push([p_edge * p_pos, p_edge * (1.0 - p_pos), 1.0 - p_edge]);
        }
    }
    out
}

/// Pool the backbone output: the header's LAST-token state + each item's
/// last-token state (`_encode_pair_init` pooling at batch=1).
pub fn pool_states(hidden: &[Vec<f32>], batch: &WeaveBatch) -> (Vec<f32>, Vec<Vec<f32>>) {
    let hdr_idx = batch.header_pos().min(hidden.len().saturating_sub(1));
    let header_state = hidden[hdr_idx].clone();
    let items = batch
        .item_pool_positions
        .iter()
        .map(|&p| hidden[p].clone())
        .collect();
    (header_state, items)
}

/// End-to-end single-block Weave-8B forward (loop_steps = 1, pinned lane
/// default): backbone prefill with layer-16 intrinsic + layer-20 evoformer
/// feedback → pooling → phrase cross-scorer → pairformer (with `phrase_to_pair`
/// + intrinsic `project_z0` / `fuse`) → 9 relation heads + signed calibration.
#[allow(clippy::too_many_arguments)]
pub fn forward_weave_block(
    ckpt: &WeaveCheckpoint,
    batch: &WeaveBatch,
    geo: &WeaveGeometry,
    pair_hints: &[Vec<i32>],
    mode_id: usize,
    item_sides: &[i32],
    item_mask: Option<&[bool]>,
    split_layer: usize,
    evo_layer: usize,
) -> (PairScores, BackboneOutput, PhraseOutput, PairformerOutput) {
    let fb = BackboneFeedback {
        evo: Some(&ckpt.head.evo),
        mode_id,
        item_mask,
        loop_bias: None,
        split_layer,
        evo_layer,
        run_intrinsic: true,
    };
    let bb_out = forward_backbone_with_feedback(&ckpt.backbone, Some(&ckpt.head), batch, geo, &fb);
    let (header_state, item_states) = pool_states(&bb_out.hidden, batch);
    let mask_vec: Vec<bool> = match item_mask {
        Some(m) => m.to_vec(),
        None => vec![true; batch.n_items()],
    };
    let phrase_out = run_phrase_scorer(&ckpt.head, &bb_out.hidden, batch, &mask_vec, geo.hidden);
    let pf_inp = PairformerInput {
        w: &ckpt.head,
        header_state: &header_state,
        item_states: &item_states,
        hidden: geo.hidden,
        pair_hints,
        mode_id,
        item_sides,
        item_mask,
    };
    let extras = PairformerExtras {
        phrase_to_pair: Some(&phrase_out.phrase_to_pair),
        intrinsic: bb_out.intrinsic_out.as_ref(),
        recycle_z0: None,
    };
    let pf_out = run_pairformer_with_extras(&pf_inp, Some(&extras));
    let scores = compose_pair_scores_with_extras(
        &ckpt.head,
        &pf_out,
        &header_state,
        &item_states,
        pair_hints,
        geo.hidden,
        Some(&phrase_out),
        bb_out.intrinsic_out.as_ref(),
        item_mask,
    );
    (scores, bb_out, phrase_out, pf_out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trigger_vote_safetensors::StShardSet;

    #[test]
    fn the_scaffold_refuses_until_the_loader_lands() {
        let err = Weave8b::new().unwrap_err();
        assert!(matches!(err, Weave8bError::MissingArtifact { .. }));
        assert!(err.to_string().contains("P2 loader"));
    }

    #[test]
    fn a_digest_mismatch_refuses_loud() {
        let dir = std::env::temp_dir().join(format!("weave8b_p1_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("probe.bin");
        std::fs::write(&f, b"not the pinned bytes").unwrap();
        let err = verify_sha256(&f, HEAD_SHA256).unwrap_err();
        match err {
            Weave8bError::DigestMismatch { file, expected } => {
                assert!(file.ends_with("probe.bin"));
                assert_eq!(expected, HEAD_SHA256);
            }
            other => panic!("wrong variant: {other:?}"),
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pinned_calibration_digest_verifies_clean() {
        let url = format!(
            "https://huggingface.co/eltokh7/weave-8b-v0.1/resolve/{HF_COMMIT}/signed_calibration.json"
        );
        let dir = std::env::temp_dir().join(format!("weave8b_p1_net_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("signed_calibration.json");
        let status = std::process::Command::new("curl")
            .args(["-sfL", &url, "-o"])
            .arg(&f)
            .status()
            .expect("curl present on the dev box");
        if !status.success() {
            std::fs::remove_dir_all(&dir).ok();
            eprintln!(
                "SKIP LOUD: the HF fetch failed (offline box / token roll) — deferral, never a pass"
            );
            return;
        }
        verify_sha256(&f, CALIBRATION_SHA256).expect("the pinned artifact must verify");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_pins_are_sha256_hex_shapes() {
        for (name, pin) in SHARD_NAMES.iter().zip(SHARD_SHA256.iter()) {
            assert!(name.starts_with("backbone/model-0000"));
            assert_eq!(pin.len(), 64);
            assert!(pin.chars().all(|c| c.is_ascii_hexdigit()));
        }
        assert_eq!(HEAD_SHA256.len(), 64);
        assert_eq!(CALIBRATION_SHA256.len(), 64);
    }

    #[test]
    fn the_safetensors_substrate_is_reachable() {
        let _consumer: Option<&crate::trigger_vote_safetensors::StFile> = None;
        let _shards: Option<&StShardSet> = None;
    }
}
