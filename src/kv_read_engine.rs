//! The pass engine behind the Issue 1356 sweeps: one teacher-forced pass with
//! one change to what attention reads or stores.
//!
//! The sweeps in [`crate::kv_read_census`] own the arms, controls and
//! payloads. An engine only runs passes, so the CPU walk here and the GPU
//! decoder (`riir-infer-gpu`, `kv_read_census_gpu`) answer the same sweeps.

use crate::deltanet::forward::{HybridCache, HybridForwardScratch};
use crate::deltanet::sink_audit::SinkAuditKVCapture;
use crate::kv_read_census::{
    CalibrationMean, LesionEntry, ReachArm, ReadCensusBody, census_pass, depth_pass, fa_layers,
    lesion_pass,
};
use crate::rope::RopeFreqTable;
use crate::types::{Config, DeltaNetLayerType, kv_dim};

/// What one pass changes relative to the plain forward.
pub enum PassPlan<'a> {
    Plain,
    /// Only the nearest `reach` rows keep their content.
    Reach {
        reach: usize,
        arm: ReachArm,
        calibration: &'a CalibrationMean,
    },
    /// Per layer, the level whose rows it reads. `None` reads its own.
    Depth(Vec<Option<usize>>),
    /// Layers whose K/V rows are replaced before the store.
    Lesion(Vec<LesionEntry>),
}

pub struct PassOutcome {
    /// Per-token NLL, `n_positions` long.
    pub nlls: Vec<f64>,
    /// Layer-steps the plan changed (depth and lesion; 0 otherwise).
    pub events: u64,
    /// The replaced rows still held their replacement after the pass.
    pub readback_ok: bool,
}

pub trait CensusEngine {
    fn config(&self) -> &Config;
    fn layer_types(&self) -> &[DeltaNetLayerType];
    /// One pass over `tokens[..n_positions]`, scored against the next token.
    /// Every pass starts from an all-zero cache.
    fn pass(
        &mut self,
        tokens: &[usize],
        n_positions: usize,
        plan: PassPlan<'_>,
    ) -> Result<PassOutcome, String>;
    /// The K/V rows a plain, unscored pass over `tokens` stores.
    fn capture_rows(&mut self, tokens: &[usize]) -> Result<SinkAuditKVCapture, String>;
}

/// The CPU walk over a dense or packed ternary body.
pub struct CpuCensusEngine<'a> {
    pub body: ReadCensusBody<'a>,
    pub config: &'a Config,
    pub rope_freq: &'a RopeFreqTable,
}

impl CensusEngine for CpuCensusEngine<'_> {
    fn config(&self) -> &Config {
        self.config
    }

    fn layer_types(&self) -> &[DeltaNetLayerType] {
        self.body.layer_types()
    }

    fn pass(
        &mut self,
        tokens: &[usize],
        n: usize,
        plan: PassPlan<'_>,
    ) -> Result<PassOutcome, String> {
        let (body, config, rope) = (&self.body, self.config, self.rope_freq);
        let fa_slots = fa_layers(body.layer_types());
        let kvd = kv_dim(config);
        let reach = |restrict| census_pass(body, config, rope, tokens, n, restrict, &fa_slots, kvd);
        let (nlls, events, readback_ok) = match plan {
            PassPlan::Plain => {
                let (nlls, ok) = reach(None)?;
                (nlls, 0, ok)
            }
            PassPlan::Reach {
                reach: r,
                arm,
                calibration,
            } => {
                let (nlls, ok) = reach(Some((r, arm, calibration)))?;
                (nlls, 0, ok)
            }
            PassPlan::Depth(map) => {
                let (nlls, events) = depth_pass(body, config, rope, tokens, n, Some(map))?;
                (nlls, events, true)
            }
            PassPlan::Lesion(lesions) => {
                lesion_pass(body, config, rope, tokens, n, Some(lesions), &fa_slots, kvd)?
            }
        };
        Ok(PassOutcome {
            nlls,
            events,
            readback_ok,
        })
    }

    fn capture_rows(&mut self, tokens: &[usize]) -> Result<SinkAuditKVCapture, String> {
        let rows = tokens.len();
        let layer_types = self.body.layer_types();
        let fa_slots = fa_layers(layer_types);
        let mut config = self.config.clone();
        config.block_size = rows;
        let mut cache = HybridCache::with_layer_types_bounded(&config, layer_types, rows);
        let mut scratch = HybridForwardScratch::new(&config);
        let mut logits = vec![0.0f32; config.vocab_size];
        for (pos, &tok) in tokens.iter().enumerate() {
            self.body.forward_step(
                &mut logits,
                &mut cache,
                tok,
                pos,
                &config,
                &mut scratch,
                self.rope_freq,
            );
        }
        Ok(SinkAuditKVCapture::extract(
            &fa_slots,
            |slot| {
                let layer = &cache.kv_cache.layers[fa_slots[slot]];
                (layer.key.as_slice(), layer.value.as_slice())
            },
            rows,
            kv_dim(&config),
            config.n_kv_head,
            config.head_dim,
        ))
    }
}
