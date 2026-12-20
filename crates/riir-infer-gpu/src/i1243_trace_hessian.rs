//! Issue 1243 T3-d — the trace-Hessian arm (feature-gated, OFFLINE).
//!
//! The feature gate (`i1243_trace_hessian`) re-exports the pure-statistics
//! core from [`riir_infer_core::trace_hessian`] (the layer-streamed
//! diagonal-Hessian proxy + per-family requant planning) and the GPU-side
//! capture adapter ([`trace_capture_adapter`]) that bridges the
//! `Qwen38WgpuForward::forward_token_capture` per-layer hidden rows into
//! the accumulator. OFFLINE census-lane only — never a serving path.
//!
//! The wiring: one [`TraceHessianSink`] per run; feed it each token's
//! `TokenCapture` per-layer rows (`feed_token`); at run end,
//! [`TraceHessianSink::finish`] returns the per-layer [`riir_infer_core::trace_hessian::LayerHessian`]
//! list in capture order (deterministic — the capture order is the
//! model's layer order, Issue-940 local folds).

use riir_infer_core::trace_hessian::LayerHessian;

/// One run's capture accumulator: per-layer activation rows buffered
/// token-major (the `LayerHessian::accumulate` input shape), keyed by
/// layer index in capture order.
pub struct TraceHessianSink {
    layers: Vec<Vec<Vec<f32>>>,
}

impl TraceHessianSink {
    /// Open a sink for a run of `n_layers` capture layers.
    pub fn new(n_layers: usize) -> Self {
        Self {
            layers: vec![Vec::new(); n_layers],
        }
    }

    /// Feed ONE token's per-layer capture rows (the `TokenCapture.2`
    /// shape — `capture_layers[layer] = the hidden row`).
    pub fn feed_token(&mut self, capture_layers: &[Vec<f32>]) {
        assert!(
            capture_layers.len() == self.layers.len(),
            "trace_hessian sink: capture rows {} != sink layers {}",
            capture_layers.len(),
            self.layers.len()
        );
        for (dst, row) in self.layers.iter_mut().zip(capture_layers.iter()) {
            dst.push(row.clone());
        }
    }

    /// How many tokens this sink has fed (the run-length witness).
    pub fn tokens_fed(&self) -> usize {
        self.layers.first().map(|l| l.len()).unwrap_or(0)
    }

    /// Finish the run: fold every layer into its [`LayerHessian`],
    /// in capture order. Family names ride the census prefix
    /// (`attn` / `ffn` by the layer's position parity — the dense
    /// model's interleaved block shape; refine at the census integration).
    pub fn finish(self, family_of: impl Fn(usize) -> String) -> Vec<LayerHessian> {
        self.layers
            .into_iter()
            .enumerate()
            .map(|(idx, rows)| LayerHessian::accumulate(&rows, &family_of(idx)))
            .collect()
    }
}

/// The family resolver for the dense model's interleaved block shape
/// (even capture index = attention, odd = ffn — the qwen38 block shape).
pub fn dense_family_of(layer_idx: usize) -> String {
    if layer_idx.is_multiple_of(2) {
        "attn".to_string()
    } else {
        "ffn".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sink_feeds_and_finishes_in_capture_order() {
        let mut sink = TraceHessianSink::new(2);
        // token 0: flat rows
        sink.feed_token(&[vec![1.0; 4], vec![2.0; 4]]);
        // token 1: a spike in layer 1 (the ffn slot)
        sink.feed_token(&[vec![1.0; 4], vec![2.0, 40.0, 2.0, 2.0]]);
        assert_eq!(sink.tokens_fed(), 2);
        let hs = sink.finish(dense_family_of);
        assert_eq!(hs.len(), 2);
        assert_eq!(hs[0].family, "attn");
        assert_eq!(hs[1].family, "ffn");
        assert!(hs[0].sens.iter().all(|&s| s == 0.0), "flat attn layer");
        assert!(hs[1].sens[1] > 10.0, "the spike feature dominates");
    }

    #[test]
    fn sink_refuses_mismatched_capture_width() {
        let mut sink = TraceHessianSink::new(3);
        sink.feed_token(&[vec![1.0], vec![1.0], vec![1.0]]);
        // A 2-row feed against a 3-layer sink must panic loud.
        let result = std::panic::catch_unwind(move || {
            sink.feed_token(&[vec![1.0], vec![1.0]]);
        });
        assert!(result.is_err(), "mismatched capture rows must refuse loud");
    }

    #[test]
    fn dense_family_parity() {
        assert_eq!(dense_family_of(0), "attn");
        assert_eq!(dense_family_of(1), "ffn");
        assert_eq!(dense_family_of(2), "attn");
    }
}
