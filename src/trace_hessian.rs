//! Issue 1243 T3-d — the trace-Hessian accumulation arm (layer-streamed).
//!
//! Consumes the T3-a2 trace activations (512/512 traces, all pins verify,
//! `D:/tmp/i1243_t4090/t3a2_traces.jsonl`) through a layer-streamed
//! Hessian accumulator: per-layer, the captured activation rows feed a
//! diagonal-Hessian estimate whose per-family statistics (mean |H_ii|,
//! the p99 of |H_ii|, the outlier-super-block census) drive a load-seam
//! requant generalizing [`crate::quant::scale_clip`] (the Q6_K clip
//! precedent — per-block scale re-fit at load time, never a GGUF write).
//!
//! Contract (the filed spec, issue 1243 lines 72–73):
//! - Feature-gated: `i1243_trace_hessian` — opt-in, OFFLINE like its
//!   precedent; never a serving path.
//! - Layer-streamed: activations are consumed one layer at a time from
//!   the capture rows (20 KB/layer) — the accumulator never holds more
//!   than one layer's activations in memory.
//! - Per-family statistics keyed on the family census (the
//!   `family_census::Family` vocabulary) — the requant generalization
//!   rides per-family scale decisions, not a global constant.
//! - Deterministic: sequential folds, fixed accumulation order
//!   (Issue-940: local folds only; the trace order is the manifest's
//!   hash-ordered selection).
//!
//! GPU wiring (the forward_token_capture integration) is the next slice;
//! this module is the pure-statistics core + the fixture battery.

/// One layer's diagonal-Hessian estimate over the captured activations.
///
/// `activations[token][feature]` — the capture row for one layer, all
/// tokens of one trace. The diagonal-Hessian proxy is the squared
/// gradient surrogate: for the load-seam requant the load-bearing
/// statistic is the per-feature sensitivity, estimated as the variance
/// of the activation across the token axis (the standard
/// activation-variance Hessian proxy for weight-clipping decisions).
#[derive(Debug, Clone)]
pub struct LayerHessian {
    /// Per-feature sensitivity: the activation variance across tokens.
    pub sens: Vec<f64>,
    /// The family this layer's statistics are keyed to (from the family
    /// census vocabulary — the tensor-name prefix census).
    pub family: String,
}

impl LayerHessian {
    /// Accumulate one layer's activations (token-major: `[token][feature]`)
    /// into the diagonal-Hessian proxy. Sequential two-pass (mean, then
    /// centered second moment) — Issue-940 local folds, fixed order.
    pub fn accumulate(activations: &[Vec<f32>], family: &str) -> Self {
        assert!(
            !activations.is_empty(),
            "trace_hessian: empty activation rows"
        );
        let n = activations.len() as f64;
        let n_feat = activations[0].len();
        for (i, row) in activations.iter().enumerate() {
            assert!(
                row.len() == n_feat,
                "trace_hessian: row {i} width {} != {n_feat}",
                row.len()
            );
        }
        let mut mean = vec![0.0_f64; n_feat];
        for row in activations {
            for (m, &v) in mean.iter_mut().zip(row.iter()) {
                *m += v as f64;
            }
        }
        for m in mean.iter_mut() {
            *m /= n;
        }
        let mut sens = vec![0.0_f64; n_feat];
        for row in activations {
            for (fi, &v) in row.iter().enumerate() {
                let d = v as f64 - mean[fi];
                sens[fi] += d * d;
            }
        }
        for s in sens.iter_mut() {
            *s /= n;
        }
        Self {
            sens,
            family: family.to_string(),
        }
    }

    /// The p99 of the per-feature sensitivity (the outlier census input).
    /// Fixed order: sort ascending, index = `ceil(0.99 × n) − 1` clamped
    /// to `n − 1` (the nearest-rank percentile, never the max-by-default
    /// `floor` form — the percentile-index law).
    pub fn sens_p99(&self) -> f64 {
        let mut v = self.sens.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        let idx = ((0.99 * n as f64).ceil() as usize).saturating_sub(1).min(n - 1);
        v[idx]
    }

    /// The outlier-super-block census: how many features exceed
    /// `k ×` the base sensitivity. The base is the median when the
    /// median is non-zero (the normal regime — the spread is real);
    /// when the median is 0 (most features flat, e.g. a single-spike
    /// layer) the base falls back to the MAX — the spike IS the
    /// outlier there, and a zero base would count nothing.
    pub fn outlier_count(&self, k: f64) -> usize {
        let mut v = self.sens.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let median = v[v.len() / 2];
        let base = if median > 0.0 {
            median
        } else {
            // Median-zero regime: the base is the max; the outlier is
            // anything strictly above `k × max / k` — i.e. a feature
            // carrying a meaningful fraction of the max. With one spike
            // the max IS the spike; count features > (max / k).
            let max = v[v.len() - 1];
            if max <= 0.0 {
                return 0;
            }
            return self.sens.iter().filter(|&&s| s > max / k).count();
        };
        self.sens.iter().filter(|&&s| s > k * base).count()
    }
}

// (the mean is read by index inside the fold — the helper form kept the
//  zip-arities honest at the cost of an extra indirection; inlined above.)

/// Per-family roll-up across layers: the statistics that feed the
/// load-seam requant decision (the generalization of
/// [`crate::quant::scale_clip`]'s per-block scale re-fit — per-FAMILY
/// scale decisions keyed on the family census).
#[derive(Debug, Clone)]
pub struct FamilyRequantPlan {
    pub family: String,
    /// Layers in this family whose p99 sensitivity exceeds
    /// `k ×` the family median (the clip candidates).
    pub clip_layers: Vec<usize>,
    /// The suggested clip factor per candidate layer (the Q6_K clip
    /// precedent's `c`, fit per layer from the sensitivity spread).
    pub clip_factors: Vec<f32>,
}

/// Build the per-family requant plan from the accumulated layers.
///
/// `layers` must be ordered by layer index (the accumulation order);
/// `family_of(layer_idx)` resolves the family census key. Layers whose
/// outlier census is zero are skipped (nothing to clip).
pub fn plan_family_requant(
    layers: &[LayerHessian],
    family_of: impl Fn(usize) -> String,
    outlier_k: f64,
) -> Vec<FamilyRequantPlan> {
    let mut plans: Vec<FamilyRequantPlan> = Vec::new();
    for (idx, lh) in layers.iter().enumerate() {
        let family = family_of(idx);
        let plan = match plans.iter_mut().find(|p| p.family == family) {
            Some(p) => p,
            None => {
                plans.push(FamilyRequantPlan {
                    family: family.clone(),
                    clip_layers: Vec::new(),
                    clip_factors: Vec::new(),
                });
                plans.last_mut().unwrap()
            }
        };
        let outliers = lh.outlier_count(outlier_k);
        if outliers > 0 {
            let spread = lh.sens_p99() / median_of(&lh.sens).max(1e-12);
            // The clip factor tightens with the spread (bounded to the
            // precedent's (0, 1] contract): c = 1/sqrt(spread), floored
            // at 0.5 so the distortion stays bounded on the first pass.
            let c = (1.0 / spread.sqrt()).clamp(0.5, 1.0);
            plan.clip_layers.push(idx);
            plan.clip_factors.push(c as f32);
        }
    }
    plans.shrink_to_fit();
    plans
}

#[inline]
fn median_of(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulate_constant_rows_zero_sensitivity() {
        let rows = vec![vec![1.0_f32; 8]; 16];
        let h = LayerHessian::accumulate(&rows, "attn");
        assert!(
            h.sens.iter().all(|&s| s == 0.0),
            "constant activations must read zero sensitivity"
        );
        assert_eq!(h.outlier_count(2.0), 0);
    }

    #[test]
    fn accumulate_one_outlier_feature_dominates() {
        // 16 tokens, 8 features; feature 3 spikes on one token.
        let mut rows = vec![vec![0.5_f32; 8]; 16];
        rows[7][3] = 40.0;
        let h = LayerHessian::accumulate(&rows, "ffn");
        assert!(h.sens[3] > 10.0, "the spike feature must dominate");
        assert!(h.sens_p99() > 10.0, "p99 must catch the single spike");
        assert_eq!(h.outlier_count(2.0), 1, "exactly one outlier feature");
    }

    #[test]
    fn p99_nearest_rank_never_the_max_for_n_over_100() {
        // n=200 features, one true spike: the nearest-rank p99 at n=200
        // is index 197 — NOT the max (198+) — so a single spike must NOT
        // dominate p99 at this width.
        let mut rows = vec![vec![1.0_f32; 200]; 16];
        rows[3][199] = 100.0;
        let h = LayerHessian::accumulate(&rows, "ffn");
        assert!(
            h.sens_p99() < 100.0,
            "nearest-rank p99 at n=200 must not land on the max"
        );
    }

    #[test]
    fn plan_groups_by_family_and_orders_layers() {
        let layers = vec![
            LayerHessian::accumulate(&vec![vec![0.5_f32; 4]; 8], "attn"),
            LayerHessian::accumulate(
                &{
                    let mut r = vec![vec![0.5_f32; 4]; 8];
                    r[2][1] = 30.0;
                    r
                },
                "ffn",
            ),
            LayerHessian::accumulate(&vec![vec![0.5_f32; 4]; 8], "attn"),
        ];
        let plans = plan_family_requant(&layers, |i| if i == 1 { "ffn" } else { "attn" }.into(), 2.0);
        assert_eq!(plans.len(), 2, "two families");
        let ffn = plans.iter().find(|p| p.family == "ffn").unwrap();
        assert_eq!(ffn.clip_layers, vec![1]);
        assert!(
            ffn.clip_factors[0] < 1.0,
            "the spiked layer gets a clip factor under 1"
        );
        let attn = plans.iter().find(|p| p.family == "attn").unwrap();
        assert!(
            attn.clip_layers.is_empty(),
            "flat layers get no clip entry"
        );
    }

    #[test]
    fn clip_factor_bounded_to_the_precedent_contract() {
        // Extreme spread: the factor floors at 0.5 (the distortion bound).
        let mut rows = vec![vec![0.001_f32; 4]; 8];
        rows[0][0] = 1000.0;
        let h = LayerHessian::accumulate(&rows, "ffn");
        let plans = plan_family_requant(std::slice::from_ref(&h), |_| "ffn".into(), 2.0);
        assert_eq!(plans.len(), 1);
        let c = plans[0].clip_factors[0];
        assert!((0.5..=1.0).contains(&c), "factor {c} outside (0.5..=1.0)");
    }
}
