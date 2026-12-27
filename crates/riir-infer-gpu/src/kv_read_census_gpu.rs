//! Issue 1356: the KV layer-reading census on the resident GPU decoder.
//!
//! The sweeps, controls and payloads stay in `riir_infer_core`; this is only
//! the pass engine. Each change is a KV buffer operation:
//!
//! - **reach**: append one replacement row before the token.
//! - **lesion**: append the replacement row in place of the computed one.
//! - **depth**: attention binds the kept level's cache.

use std::cell::Cell;

use cubecl::prelude::*;
use cubecl::server::Handle;
use riir_infer_core::deltanet::sink_audit::SinkAuditKVCapture;
use riir_infer_core::deltanet::ternary_weights::QwenDeltaNetTernaryWeights;
use riir_infer_core::golden_nll::GoldenNllScratch;
use riir_infer_core::kv_read_census::{ReachArm, corruption_target, fa_layers};
use riir_infer_core::kv_read_engine::{CensusEngine, PassOutcome, PassPlan};
use riir_infer_core::types::{Config, DeltaNetLayerType};

use crate::cubecl_runtime::{ActiveRuntime, CubeCLContext};
use crate::elementwise_cubecl::FillZerosCubeCL;
use crate::qwen_attention_cubecl::QwenKvCacheAppendCombinedCubeCL;
use crate::ternary_deltanet_gpu_forward::TernaryDeltanetGpuForward;

/// The changes the attention step looks up. Empty means the plain forward.
#[derive(Default)]
pub(crate) struct KvReadArm {
    /// `(layer, kept level)`.
    read_from: Vec<(usize, usize)>,
    /// `(layer, K row then V row)`.
    store: Vec<(usize, Handle)>,
    events: Cell<u64>,
}

impl KvReadArm {
    pub(crate) fn stored_row(&self, layer: usize) -> Option<Handle> {
        let (_, row) = self.store.iter().find(|(l, _)| *l == layer)?;
        self.events.set(self.events.get() + 1);
        Some(row.clone())
    }

    pub(crate) fn read_level(&self, layer: usize) -> Option<usize> {
        let (_, kept) = self.read_from.iter().find(|(l, _)| *l == layer)?;
        self.events.set(self.events.get() + 1);
        Some(*kept)
    }
}

/// Runs census passes on one resident decoder.
pub struct GpuCensusEngine<'a> {
    fwd: TernaryDeltanetGpuForward,
    weights: &'a QwenDeltaNetTernaryWeights,
    fa_slots: Vec<usize>,
    config: Config,
}

impl<'a> GpuCensusEngine<'a> {
    /// `max_positions` bounds every later pass; the KV caches are sized to it.
    pub fn new(
        ctx: &CubeCLContext,
        config: &Config,
        weights: &'a QwenDeltaNetTernaryWeights,
        max_positions: usize,
    ) -> Self {
        let mut config = config.clone();
        config.block_size = max_positions;
        Self {
            fwd: TernaryDeltanetGpuForward::new(ctx, &config, weights),
            weights,
            fa_slots: fa_layers(&weights.layer_types),
            config,
        }
    }

    fn kvd(&self) -> usize {
        self.config.n_kv_head * self.config.head_dim
    }

    /// A fresh sequence with nothing armed. `reset_state` keeps old KV rows
    /// because a plain decode never reads past its own; a depth read of a
    /// later level does, so the caches are zeroed too.
    fn begin(&mut self, n_positions: usize) -> Result<(), String> {
        if n_positions > self.config.block_size {
            return Err(format!(
                "pass of {n_positions} positions exceeds the engine's {}",
                self.config.block_size
            ));
        }
        self.fwd.kv_read = KvReadArm::default();
        self.fwd.reset_state();
        let len = self.config.block_size * self.kvd();
        for &layer in &self.fa_slots {
            for cache in [
                &self.fwd.kv_key_caches[layer],
                &self.fwd.kv_value_caches[layer],
            ] {
                let cache = cache.as_ref().expect("full-attention layer has a cache");
                unsafe {
                    FillZerosCubeCL::launch::<ActiveRuntime>(&self.fwd.client, cache.clone(), len);
                }
            }
        }
        Ok(())
    }

    fn upload_row(&self, k: &[f32], v: &[f32]) -> Result<Handle, String> {
        let kvd = self.kvd();
        if k.len() != kvd || v.len() != kvd {
            return Err(format!(
                "replacement rows {} / {} != kv_dim {kvd}",
                k.len(),
                v.len()
            ));
        }
        let row = [k, v].concat();
        Ok(self.fwd.client.create_from_slice(f32::as_bytes(&row)))
    }

    /// The first `rows` stored K and V rows of one layer.
    fn read_rows(&self, layer: usize, rows: usize) -> (Vec<f32>, Vec<f32>) {
        let want = rows * self.kvd();
        let read = |cache: &Option<Handle>| {
            let cache = cache.as_ref().expect("full-attention layer has a cache");
            let bytes = self
                .fwd
                .client
                .read_one(cache.clone())
                .expect("read KV cache");
            f32::from_bytes(&bytes)[..want].to_vec()
        };
        (
            read(&self.fwd.kv_key_caches[layer]),
            read(&self.fwd.kv_value_caches[layer]),
        )
    }

    /// Row `pos` of `layer` holds exactly these bits.
    fn row_holds(&self, layer: usize, pos: usize, k: &[f32], v: &[f32]) -> bool {
        let kvd = self.kvd();
        let same = |rows: &[f32], want: &[f32]| {
            rows[pos * kvd..]
                .iter()
                .zip(want)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        };
        let (rk, rv) = self.read_rows(layer, pos + 1);
        same(&rk, k) && same(&rv, v)
    }
}

impl CensusEngine for GpuCensusEngine<'_> {
    fn config(&self) -> &Config {
        &self.config
    }

    fn layer_types(&self) -> &[DeltaNetLayerType] {
        &self.weights.layer_types
    }

    fn pass(
        &mut self,
        tokens: &[usize],
        n: usize,
        plan: PassPlan<'_>,
    ) -> Result<PassOutcome, String> {
        if n == 0 || tokens.len() < n + 1 {
            return Err(format!(
                "pass needs {} tokens over a non-empty window, got {}",
                n + 1,
                tokens.len()
            ));
        }
        self.begin(n)?;
        let kvd = self.kvd();
        let zero = vec![0.0f32; kvd];

        // Reach: one replacement row per full-attention slot, and what each
        // must read back as.
        let mut reach_rows: Option<(usize, Vec<Handle>)> = None;
        // `(layer, position, K row, V row)` to verify after the pass.
        let mut expect: Vec<(usize, usize, &[f32], &[f32])> = Vec::new();
        let lesions;
        match plan {
            PassPlan::Plain => {}
            PassPlan::Reach {
                reach,
                arm,
                calibration,
            } => {
                let mut handles = Vec::with_capacity(self.fa_slots.len());
                for (slot, &layer) in self.fa_slots.iter().enumerate() {
                    let (k, v): (&[f32], &[f32]) = match arm {
                        ReachArm::MaskZero => (&zero, &zero),
                        ReachArm::MeanReplace => (
                            calibration.rows_k.get(slot).ok_or("calibration K slot")?,
                            calibration.rows_v.get(slot).ok_or("calibration V slot")?,
                        ),
                    };
                    handles.push(self.upload_row(k, v)?);
                    if let Some(last) = corruption_target(n - 1, reach) {
                        expect.push((layer, last, k, v));
                    }
                }
                reach_rows = Some((reach, handles));
            }
            PassPlan::Depth(map) => {
                for (layer, kept) in map.iter().enumerate() {
                    let Some(kept) = *kept else { continue };
                    if !self.fa_slots.contains(&layer) || !self.fa_slots.contains(&kept) {
                        return Err(format!(
                            "read-depth pair ({layer} reads {kept}) is not full attention"
                        ));
                    }
                    self.fwd.kv_read.read_from.push((layer, kept));
                }
            }
            PassPlan::Lesion(entries) => {
                lesions = entries;
                for e in &lesions {
                    if !self.fa_slots.contains(&e.layer) {
                        return Err(format!("lesion target {} is not full attention", e.layer));
                    }
                    let (k, v): (&[f32], &[f32]) = if e.zero {
                        (&zero, &zero)
                    } else {
                        (&e.mean_k, &e.mean_v)
                    };
                    let row = self.upload_row(k, v)?;
                    self.fwd.kv_read.store.push((e.layer, row));
                    expect.push((e.layer, n - 1, k, v));
                }
            }
        }

        let mut golden = GoldenNllScratch::with_vocab(self.config.vocab_size);
        let mut nlls = Vec::with_capacity(n);
        for pos in 0..n {
            if let Some((reach, rows)) = &reach_rows
                && let Some(j) = corruption_target(pos, *reach)
            {
                for (&layer, row) in self.fa_slots.iter().zip(rows) {
                    let cache = |c: &Option<Handle>| c.clone().expect("full-attention cache");
                    unsafe {
                        QwenKvCacheAppendCombinedCubeCL::launch::<ActiveRuntime>(
                            &self.fwd.client,
                            row.clone(),
                            cache(&self.fwd.kv_key_caches[layer]),
                            cache(&self.fwd.kv_value_caches[layer]),
                            kvd,
                            j,
                        );
                    }
                }
            }
            self.fwd.set_input_token(self.weights, tokens[pos]);
            let logits = self.fwd.forward_token();
            nlls.push(golden.read_target(&logits, tokens[pos + 1]).nll);
        }

        let mut readback_ok = expect
            .iter()
            .all(|&(layer, pos, k, v)| self.row_holds(layer, pos, k, v));
        // A lesion must leave the other layers' stores alive.
        if !self.fwd.kv_read.store.is_empty()
            && let Some(&other) = self
                .fa_slots
                .iter()
                .find(|&&s| self.fwd.kv_read.store.iter().all(|(l, _)| *l != s))
        {
            readback_ok &= !self.row_holds(other, n - 1, &zero, &zero);
        }
        let events = self.fwd.kv_read.events.get();
        self.fwd.kv_read = KvReadArm::default();
        Ok(PassOutcome {
            nlls,
            events,
            readback_ok,
        })
    }

    fn capture_rows(&mut self, tokens: &[usize]) -> Result<SinkAuditKVCapture, String> {
        let rows = tokens.len();
        self.begin(rows)?;
        for &tok in tokens {
            self.fwd.set_input_token(self.weights, tok);
            self.fwd.forward_token();
        }
        let (key_rows, value_rows) = self
            .fa_slots
            .iter()
            .map(|&layer| self.read_rows(layer, rows))
            .unzip();
        Ok(SinkAuditKVCapture {
            key_rows,
            value_rows,
            attn_layers: self.fa_slots.clone(),
            n_positions: rows,
            kv_dim: self.kvd(),
            n_kv_head: self.config.n_kv_head,
            head_dim: self.config.head_dim,
        })
    }
}
