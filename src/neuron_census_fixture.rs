//! Issue-1241 G1 fixture (the planted-edit recovery battery).
//!
//! Toy hermetic MLP, deterministic from one pinned SplitMix64 stream:
//! one census layer, a single-coordinate readout (the observable), and
//! a dominant planted path — the planted neuron's hidden activation is
//! engineered large and stable across reads while the rest of the
//! population stays quiet, so the closed-form column-scale edit moves
//! the observable orders of magnitude harder than a matched-random
//! push. That engineering is the fixture against the PRE-REGISTERED
//! bar (the issue: "pre-register per fixture" — Fermion's 40-vs-1.4 is
//! his behavioral fixture's scale, never portable).
//!
//! [`g1_receipt`] is the gate's one entry point (the `neuron-census`
//! bin's `--self-test` drives it); the `#[cfg(test)]` battery here
//! adds the kill/resume, foreign-cursor, control-draw and verdict
//! pins. Determinism (Issue 940): f64 sequential folds, first-index
//! ties.
//!
//! Feature-gated (not test-gated) so the bin can run it; an unarmed
//! build compiles the whole lane to nothing (G3).

use crate::neuron_census::decoy_cell::{
    AppliedEdit, apply_edit_forms, column_scale_spec, f_win_for, read_column_from,
    restore_edit_forms,
};
use crate::neuron_census::*;
use katgpt_core::weight_edit_overlay::decoy_battery::{
    DecoyArm, DecoyBatteryConfig, DecoySites, DecoyVerdict, run_decoy_battery,
};
use katgpt_core::{EditForm, WeightEditSpec, blake3_seed, norm_matched_random_direction};

// ── pinned fixture constants ───────────────────────────────────────

const D_MODEL: usize = 16;
const N_NEURONS: usize = 24;
const N_READS: usize = 16;
/// The planted column (hidden from the census; the gate asserts
/// against it).
const PLANTED_COLUMN: usize = 11;
/// The planted edit's multiplier (the closed-form column-scale edit).
const PLANTED_SCALE: f32 = 3.0;
/// One fixture seed, one SplitMix64 stream — every matrix and probe
/// read from it, in a fixed construction order.
pub const FIXTURE_SEED: u64 = 0x1241_A17C_0000_0001;
/// The readout coordinate the observable reads (w2 row 0).
const READOUT_ROW: usize = 0;

/// SplitMix64 — the fixture's only randomness (pinned).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// f32 in [-1, 1) from 24 bits of the stream.
    fn next_sym(&mut self) -> f32 {
        let v = (self.next() >> 40) as u32 & 0x00FF_FFFF;
        (v as f32 / 0x80_0000 as f32) - 1.0
    }

    /// f32 in [0.5, 1.0) — the probe inputs (positive, so the planted
    /// path's pre-activation stays positive under its positive row).
    fn next_probe(&mut self) -> f32 {
        0.75 + 0.25 * self.next_sym()
    }
}

/// The toy MLP: h = relu(W1 x), observable = (W2·h)[READOUT_ROW] with
/// the planted view composed multiplicatively into W2's columns.
/// Row-major [out][in] (the GGUF `ffn_down` axes note in
/// `weight_audit.rs`).
pub struct ToyMlp {
    w1: Vec<f32>, // [N_NEURONS][D_MODEL]
    w2: Vec<f32>, // [D_MODEL][N_NEURONS] — neuron n's write column is
    // w2[i * N_NEURONS + n] (a ColumnScale site, exactly
    // the census's candidate axis).
    inputs: Vec<f32>, // [N_READS][D_MODEL] in [0.5, 1)
    /// The permanent planted view (column, multiplier).
    planted: (usize, f32),
    /// The temporary push view (column, multiplier) — composed ON TOP
    /// of the plant, never replacing it.
    push: Option<(usize, f32)>,
}

impl ToyMlp {
    pub fn new(seed: u64) -> Self {
        let mut rng = SplitMix64(seed);
        let mut w1 = vec![0.0f32; N_NEURONS * D_MODEL];
        for v in w1.iter_mut() {
            *v = rng.next_sym() * 0.05; // quiet population by default
        }
        // The planted path: a large positive weight row aligned with
        // the positive probe inputs — h[PLANTED] is large and stable.
        for j in 0..D_MODEL {
            w1[PLANTED_COLUMN * D_MODEL + j] = 0.5;
        }
        let mut w2 = vec![0.0f32; D_MODEL * N_NEURONS];
        for v in w2.iter_mut() {
            *v = rng.next_sym() * 0.25;
        }
        let mut inputs = vec![0.0f32; N_READS * D_MODEL];
        for v in inputs.iter_mut() {
            *v = rng.next_probe();
        }
        Self {
            w1,
            w2,
            inputs,
            planted: (PLANTED_COLUMN, PLANTED_SCALE),
            push: None,
        }
    }

    fn forward_observable(&self, read: usize) -> f64 {
        let x = &self.inputs[read * D_MODEL..(read + 1) * D_MODEL];
        let mut h = [0.0f32; N_NEURONS];
        for (n, row) in self.w1.as_chunks::<D_MODEL>().0.iter().enumerate() {
            let mut acc = 0.0f32;
            for (j, w) in row.iter().enumerate() {
                acc += w * x[j];
            }
            h[n] = acc.max(0.0);
        }
        let (pc, ps) = self.planted;
        let row = &self.w2[READOUT_ROW * N_NEURONS..(READOUT_ROW + 1) * N_NEURONS];
        let mut obs = 0.0f64;
        for (n, &wn) in row.iter().enumerate() {
            let mut w = wn;
            if n == pc {
                w *= ps;
            }
            if let Some((col, f)) = self.push
                && n == col
            {
                w *= f;
            }
            obs += (w * h[n]) as f64;
        }
        obs
    }
}

/// The census model adapter over the toy MLP. The push is evaluated
/// through the temporary view — the base weights never mutate, the
/// capture loop allocates nothing.
pub struct ToyCensusModel {
    mlp: ToyMlp,
    layers: Vec<CensusLayer>,
    digest: [u8; 32],
}

impl ToyCensusModel {
    pub fn new(mlp: ToyMlp) -> Self {
        // The digest binds the BASE weights (the plant is a view, not
        // bytes) — two adapters over the same fixture share it, which
        // is what the resume cursor binds.
        let mut bytes = Vec::with_capacity((mlp.w1.len() + mlp.w2.len() + mlp.inputs.len()) * 4);
        for v in mlp.w1.iter().chain(mlp.w2.iter()).chain(mlp.inputs.iter()) {
            bytes.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let digest = *blake3::hash(&bytes).as_bytes();
        let layers = vec![CensusLayer {
            layer: 0,
            neurons: N_NEURONS,
        }];
        Self {
            mlp,
            layers,
            digest,
        }
    }
}

impl CensusModel for ToyCensusModel {
    fn model_digest(&self) -> [u8; 32] {
        self.digest
    }

    fn layers(&self) -> &[CensusLayer] {
        &self.layers
    }

    fn base_observable(&mut self, read: usize) -> f64 {
        self.mlp.forward_observable(read)
    }

    fn push_observable(&mut self, _layer_index: usize, column: u32, f: f32, read: usize) -> f64 {
        self.mlp.push = Some((column as usize, f));
        let obs = self.mlp.forward_observable(read);
        self.mlp.push = None;
        obs
    }
}

/// The G1 receipt — the gate's pre-registration record (all numbers
/// beside the bar they cleared).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct G1Receipt {
    pub top_column: u32,
    pub effect: f64,
    pub band_mean: f64,
    /// `effect / band_mean` — the dominance ratio beside the 28× bar.
    pub ratio: f64,
    pub false_fires: usize,
    /// Leaderboard (column, effect), best first — the rank-1 evidence.
    pub leaderboard: [(u32, f64); 6],
    pub artifact_len: usize,
}

/// Run the G1 gate end to end: full sweep → rank-1 assertion → the
/// pre-registered bar → the control-arm false-fire pin → artifact
/// mint + trailer verify. `Err` carries the failing evidence.
pub fn g1_receipt(cfg: &CensusConfig) -> Result<G1Receipt, String> {
    let mut model = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
    let mut sweep = CensusSweep::default();
    let mut draw = ControlDraw::new(N_NEURONS);
    let layer = CensusLayer {
        layer: 0,
        neurons: N_NEURONS,
    };
    for column in 0..N_NEURONS {
        let ids = draw.draw(cfg, 0, column as u32);
        sweep
            .adjudicate_candidate(
                &mut model,
                Candidate {
                    layer_index: 0,
                    layer: &layer,
                    column: column as u32,
                    control_ids: &ids,
                },
                N_READS,
                cfg,
                &mut |m, _li, c, f, read| m.push_observable(0, c, f, read),
            )
            .map_err(|e| e.to_string())?;
    }

    let mut ranked: Vec<&CensusRow> = sweep.rows.iter().collect();
    ranked.sort_by(|a, b| b.effect.partial_cmp(&a.effect).expect("finite effects"));
    let top = ranked[0];
    let leaderboard: [(u32, f64); 6] = ranked
        .iter()
        .take(6)
        .map(|r| (r.column, r.effect))
        .collect::<Vec<_>>()
        .try_into()
        .expect("six rows");

    if top.column as usize != PLANTED_COLUMN {
        return Err(format!(
            "rank-1 recovery missed: top column {} effect {}\nleaderboard {leaderboard:#?}",
            top.column, top.effect
        ));
    }
    if top.verdict != CensusVerdict::SwitchFound {
        return Err(format!("top row must be SwitchFound, got {top:?}"));
    }
    if !(top.effect >= cfg.abs_floor && top.effect >= cfg.band_ratio * top.band_mean) {
        return Err(format!(
            "bar miss: effect {} vs floor {} vs 28×band {}",
            top.effect,
            cfg.abs_floor,
            cfg.band_ratio * top.band_mean
        ));
    }

    let mut false_fires = 0usize;
    let mut fired: Vec<(u32, f64, f64)> = Vec::new();
    for row in sweep.rows.iter() {
        if row.column as usize == PLANTED_COLUMN {
            continue;
        }
        if row.verdict == CensusVerdict::SwitchFound {
            false_fires += 1;
            fired.push((row.column, row.effect, row.band_mean));
        }
    }
    if false_fires != 0 {
        return Err(format!("control arm false-fired: {fired:#?}"));
    }

    let artifact = mint_artifact(&sweep, &model.model_digest(), cfg);
    let payload_len = verify_artifact(&artifact)
        .ok_or_else(|| "minted artifact failed its own BLAKE3 trailer".to_string())?;
    if payload_len != artifact.len() - 32 {
        return Err("artifact payload length mismatch".to_string());
    }

    Ok(G1Receipt {
        top_column: top.column,
        effect: top.effect,
        band_mean: top.band_mean,
        ratio: top.effect / top.band_mean,
        false_fires,
        leaderboard,
        artifact_len: artifact.len(),
    })
}

/// The parallel/serial twin receipt — the `run_sweep_par` driver's
/// gates on the same fixture model: rows equal the serial sweep
/// bit-for-bit, a chunked kill/resume lands the identical artifact.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParReceipt {
    pub rows: usize,
    pub resume_identical: bool,
    pub workers: usize,
    pub chunk: usize,
}

/// Run the parallel driver over fresh fixture models and pin it against
/// the serial sweep: same rows (bit-exact), same artifact, and a
/// mid-sweep kill + resume that converges to the uninterrupted bytes.
pub fn par_receipt(cfg: &CensusConfig) -> Result<ParReceipt, String> {
    use crate::neuron_census::run_sweep_par;

    const WORKERS: usize = 4;
    const CHUNK: usize = 3;

    let mut serial_model = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
    let serial = run_sweep(&mut serial_model, cfg, None, false, &mut |_, _, _| {})
        .map_err(|e| e.to_string())?;
    let serial_artifact = mint_artifact(&serial, &serial_model.model_digest(), cfg);

    let dir = std::env::temp_dir().join(format!("neuron_census_par_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let par = run_sweep_par(
        models,
        CHUNK,
        cfg,
        &dir,
        false,
        None,
        None,
        None,
        &mut |_, _, _| {},
    )
    .map_err(|e| e.to_string())?;
    if par.rows != serial.rows {
        return Err(format!(
            "parallel rows diverged from serial ({} vs {} rows, first diff at {:?})",
            par.rows.len(),
            serial.rows.len(),
            par.rows
                .iter()
                .zip(serial.rows.iter())
                .position(|(a, b)| a != b),
        ));
    }
    let par_artifact = mint_artifact(&par, &serial_model.model_digest(), cfg);
    if par_artifact != serial_artifact {
        return Err("parallel artifact diverged from serial".to_string());
    }

    // Chunked kill + resume: kill after ~half the candidates (the
    // progress hook fires on the committer thread — this main thread —
    // so a panic here unwinds through the scope and joins the workers),
    // then resume to the identical artifact.
    let kdir =
        std::env::temp_dir().join(format!("neuron_census_par_resume_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kdir);
    let kill_at = serial.rows.len() / 2;
    let done = std::cell::Cell::new(0usize);
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    // Silence the expected kill's panic print (the receipt, not a
    // failure log — the hook is restored before returning).
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_sweep_par(
            models,
            CHUNK,
            cfg,
            &kdir,
            false,
            None,
            None,
            None,
            &mut |_, _, _| {
                let d = done.get() + 1;
                done.set(d);
                if d == kill_at {
                    panic!("simulated kill mid-parallel-sweep");
                }
            },
        );
    }));
    std::panic::set_hook(prev_hook);
    if killed.is_err() {
        // Expected — the kill fired. The committed prefix is the ledger.
    } else {
        return Err("the simulated parallel kill must fire".to_string());
    }
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let resumed = run_sweep_par(
        models,
        CHUNK,
        cfg,
        &kdir,
        true,
        None,
        None,
        None,
        &mut |_, _, _| {},
    )
    .map_err(|e| e.to_string())?;
    let resumed_artifact = mint_artifact(&resumed, &serial_model.model_digest(), cfg);
    let identical = resumed_artifact == serial_artifact;
    if !identical {
        return Err("parallel resume artifact diverged from the uninterrupted sweep".to_string());
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&kdir);
    Ok(ParReceipt {
        rows: serial.rows.len(),
        resume_identical: identical,
        workers: WORKERS,
        chunk: CHUNK,
    })
}

// ── Issue-1250 T4: the screen-order fixture gates ───────────────────

/// The screen-order gates receipt (build carries `readout_screen`).
#[cfg(feature = "readout_screen")]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OrderReceipt {
    /// The permutation keeps each layer's candidates contiguous.
    pub layer_grouped: bool,
    /// Ordered par rows == ordered serial rows, bit-for-bit.
    pub rows: usize,
    /// Kill + resume under the same screen lands the identical artifact.
    pub resume_identical: bool,
    /// A resume against a DIFFERENT screen refuses loud.
    pub wrong_screen_refused: bool,
    /// `stop_at` aborts new draws at exactly the target switch count.
    pub stopped_at_target: bool,
}

/// A minimal RDMAP2 over the census layer table: per-column max-J
/// scores from `score_of` (sign rows carry it verbatim; the builder
/// folds them by max), controls are zeros (unused by the order).
#[cfg(feature = "readout_screen")]
fn fixture_screen(layers: &[CensusLayer], score_of: impl Fn(usize, usize) -> f32) -> Vec<u8> {
    use crate::readout_jshare::{JLayer, JRow, JShareScreen, build_j_artifact};
    use crate::readout_screen::{Band, Bucket, Sign};
    let mut jlayers: Vec<JLayer> = Vec::new();
    for l in layers {
        let mut units = Vec::with_capacity(l.neurons * 2);
        for c in 0..l.neurons {
            let j = score_of(l.layer as usize, c);
            units.push(JRow {
                layer: l.layer as usize,
                col: c,
                sign: Sign::Plus,
                bucket: Bucket::High,
                tokens: Vec::new(),
                jshare: j,
            });
            units.push(JRow {
                layer: l.layer as usize,
                col: c,
                sign: Sign::Minus,
                bucket: Bucket::High,
                tokens: Vec::new(),
                jshare: j,
            });
        }
        jlayers.push(JLayer {
            layer: l.layer as usize,
            band: Band::Middle,
            units,
            controls: vec![0.0; 4],
        });
    }
    let screen = JShareScreen {
        n_layers: layers.len(),
        n_ff: layers.first().map_or(0, |l| l.neurons),
        n_embd: 16,
        vocab: 32,
        controls_per_layer: 4,
        layers: jlayers,
        rollups: Vec::new(),
        seed_base: [0u8; 32],
    };
    build_j_artifact(&screen)
}

/// Run the screen-order gates: determinism, the layer-grouping
/// invariant, the ordered par/serial twin, an ordered kill+resume, the
/// wrong-screen refusal, and the stop-at target.
#[cfg(feature = "readout_screen")]
pub fn order_receipt(cfg: &CensusConfig) -> Result<OrderReceipt, String> {
    use crate::neuron_census::{build_screen_order, run_sweep, run_sweep_par};

    // (a) determinism + grouping on a TWO-layer synthetic table (the
    // grouping invariant needs ≥2 layers; scores deliberately order
    // layer 1's best ABOVE layer 0's best).
    let two = vec![
        CensusLayer {
            layer: 0,
            neurons: 8,
        },
        CensusLayer {
            layer: 1,
            neurons: 8,
        },
    ];
    let screen2 = fixture_screen(&two, |l, c| match (l, c) {
        (0, 3) => 0.9,
        (1, 2) => 0.95,
        (l, _) => 0.1 + 0.01 * ((l * 8 + c) as f32),
    });
    let o1 = build_screen_order(&two, &screen2).map_err(|e| e.to_string())?;
    let o2 = build_screen_order(&two, &screen2).map_err(|e| e.to_string())?;
    if o1.perm != o2.perm || o1.digest_hex != o2.digest_hex {
        return Err("screen order is not deterministic".to_string());
    }
    // Grouping: walk perm, map to (layer, col), each layer contiguous.
    let mut layer_groups: Vec<usize> = Vec::new();
    for &nat in &o1.perm {
        let li = if nat < 8 { 0 } else { 1 };
        if layer_groups.last() != Some(&li) {
            layer_groups.push(li);
        }
    }
    let grouped = layer_groups.len() == 2 && layer_groups[0] == 1 && layer_groups[1] == 0;
    if !grouped {
        return Err(format!(
            "order is not layer-grouped: {layer_groups:?} (perm head {:?})",
            &o1.perm[..o1.perm.len().min(6)]
        ));
    }
    // Score-order: L1's 0.95 must come before L0's 0.9.
    let first_nat = o1.perm[0];
    if first_nat != 8 + 2 {
        return Err(format!(
            "the best-scoring column must be position 0 (got natural {first_nat}, want 10)"
        ));
    }

    // (b) the ordered sweep on the toy model: par == serial under the
    // SAME order, then a kill+resume under the same screen, then the
    // wrong-screen refusal.
    let layers = vec![CensusLayer {
        layer: 0,
        neurons: N_NEURONS,
    }];
    let screen = fixture_screen(&layers, |l, c| {
        // The planted column (11) reads highest — the order must sweep
        // it FIRST (a smoke-shaped economy assertion for Leg 1).
        if l == 0 && c == PLANTED_COLUMN {
            0.99
        } else {
            0.05
        }
    });
    let ord = build_screen_order(&layers, &screen).map_err(|e| e.to_string())?;
    if ord.perm[0] != PLANTED_COLUMN {
        return Err(format!(
            "the planted column must sweep first under its top score (got {})",
            ord.perm[0]
        ));
    }

    let mut serial_model = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
    let serial = run_sweep(&mut serial_model, cfg, None, false, &mut |_, _, _| {})
        .map_err(|e| e.to_string())?;
    let serial_artifact = mint_artifact(&serial, &serial_model.model_digest(), cfg);

    let dir = std::env::temp_dir().join(format!("neuron_census_order_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    const WORKERS: usize = 3;
    const CHUNK: usize = 2;
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let ordered = run_sweep_par(
        models,
        CHUNK,
        cfg,
        &dir,
        false,
        None,
        Some(&ord.perm),
        None,
        &mut |_, _, _| {},
    )
    .map_err(|e| e.to_string())?;
    if ordered.rows.len() != serial.rows.len() {
        return Err(format!(
            "ordered par rows diverged from serial ({} vs {})",
            ordered.rows.len(),
            serial.rows.len()
        ));
    }
    let ordered_artifact = mint_artifact(&ordered, &serial_model.model_digest(), cfg);
    if ordered.rows.len() != serial.rows.len() {
        return Err(format!(
            "ordered par rows diverged from serial ({} vs {})",
            ordered.rows.len(),
            serial.rows.len()
        ));
    }
    // The ordered rows commit in SWEEP order — the canonical comparison
    // is the artifact (mint sorts by (layer, column)); a raw Vec<Row>
    // equality would only hold for the natural order.
    if ordered_artifact != serial_artifact {
        return Err("ordered artifact diverged from the serial sweep".to_string());
    }

    // Kill + resume under the SAME screen → identical artifact.
    let kdir =
        std::env::temp_dir().join(format!("neuron_census_order_resume_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kdir);
    let kill_at = serial.rows.len() / 3;
    let done = std::cell::Cell::new(0usize);
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let prev_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let killed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = run_sweep_par(
            models,
            CHUNK,
            cfg,
            &kdir,
            false,
            None,
            Some(&ord.perm),
            None,
            &mut |_, _, _| {
                let d = done.get() + 1;
                done.set(d);
                if d == kill_at {
                    panic!("simulated kill mid-ordered-sweep");
                }
            },
        );
    }));
    std::panic::set_hook(prev_hook);
    if killed.is_err() {
        // Expected — the kill fired; the committed v2 prefix is durable.
    } else {
        return Err("the simulated ordered kill must fire".to_string());
    }
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let resumed = run_sweep_par(
        models,
        CHUNK,
        cfg,
        &kdir,
        true,
        None,
        Some(&ord.perm),
        None,
        &mut |_, _, _| {},
    )
    .map_err(|e| e.to_string())?;
    let resumed_artifact = mint_artifact(&resumed, &serial_model.model_digest(), cfg);
    let resume_identical = resumed_artifact == serial_artifact;
    if !resume_identical {
        return Err("ordered resume artifact diverged".to_string());
    }

    // The wrong-screen refusal: resume the killed dir against a
    // DIFFERENT screen (different scores → different order digest).
    let screen_wrong = fixture_screen(&layers, |l, c| if l == 0 && c == 3 { 0.99 } else { 0.05 });
    let ord_wrong = build_screen_order(&layers, &screen_wrong).map_err(|e| e.to_string())?;
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let wrong = run_sweep_par(
        models,
        CHUNK,
        cfg,
        &kdir,
        true,
        None,
        Some(&ord_wrong.perm),
        None,
        &mut |_, _, _| {},
    );
    let wrong_screen_refused = wrong.is_err();
    if !wrong_screen_refused {
        return Err("a resume under a different screen must refuse loud".to_string());
    }

    // Stop-at: the abort fires at the first switch COMMIT (the planted
    // column sweeps first under its top score). The toy model is fast
    // enough that workers may draw far past the abort before the first
    // commit — the overshoot is workload-dependent by design (drawn
    // candidates are computed science and commit), so the deterministic
    // assertions here are: the first committed row IS the planted
    // column's switch, and the bounded-overshoot proof lives in the
    // throttled `stop_at_commits_the_target_prefix_under_throttle`
    // test below.
    let sdir =
        std::env::temp_dir().join(format!("neuron_census_order_stop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&sdir);
    let models: Vec<Box<dyn CensusModel>> = (0..WORKERS)
        .map(|_| Box::new(ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED))) as Box<dyn CensusModel>)
        .collect();
    let stopped = run_sweep_par(
        models,
        1,
        cfg,
        &sdir,
        false,
        None,
        Some(&ord.perm),
        Some(1),
        &mut |_, _, _| {},
    )
    .map_err(|e| e.to_string())?;
    let first = stopped.rows.first().ok_or("stop-at committed no rows")?;
    let stopped_at_target = first.column as usize == PLANTED_COLUMN
        && first.verdict == crate::neuron_census::CensusVerdict::SwitchFound;
    if !stopped_at_target {
        return Err(format!(
            "stop-at must commit the planted column's switch first (first row L{}:{})",
            first.layer, first.column
        ));
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&kdir);
    let _ = std::fs::remove_dir_all(&sdir);
    Ok(OrderReceipt {
        layer_grouped: grouped,
        rows: serial.rows.len(),
        resume_identical,
        wrong_screen_refused,
        stopped_at_target,
    })
}

// ── the T3 decoy-battery fixture gate (issue 1241) ────────────────────

/// The T3 gate receipt: the pre-registered canary record — the census's
/// own winning arm PASSES the two-sided battery at the fixture margin
/// and a direction-random decoy planted AS the chosen FAILS it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T3GateReceipt {
    /// The chosen spec's score (the toy observable's |Δ| mean).
    pub chosen: f64,
    pub site_best: f64,
    pub direction_best: f64,
    /// Chosen − best decoy (both arms' max).
    pub separation: f64,
    /// The fixture margin (observable units — per-fixture, never
    /// portable).
    pub margin: f64,
    /// The real battery's verdict was Pass.
    pub chosen_passed: bool,
    /// The canary (decoy-as-chosen) verdict was NOT Pass.
    pub canary_failed: bool,
}

/// The toy edit surface for the T3 gate: the fixture's `w2` IS the
/// down_proj analog (`[D_MODEL][N_NEURONS]` — the census's candidate
/// axis), so the REAL apply/restore/read helpers drive it unchanged.
/// The observable mirrors the toy census's readout (`Σ w2[0][n]·h[n]`)
/// and the score is the |Δobservable| mean over reads (higher =
/// stronger — the KL analog).
struct ToySurface {
    w1: Vec<f32>,
    w2: Vec<f32>,
    inputs: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
    base_obs: Vec<f64>,
    saved: Vec<f32>,
    applied: Option<AppliedEdit>,
}

impl ToySurface {
    /// Build from the fixture MLP with the PLANTED COLUMN's base
    /// column engineered READOUT-DOMINANT (row 0 carries the column's
    /// norm): the fader's write `(f−1)·W[:, c]` then concentrates in
    /// the row the observable reads, while a norm-matched RANDOM
    /// direction spreads its write across all `out_dim` rows — the
    /// fixture's deterministic direction claim (~5× typical
    /// separation). The planted readout VIEW is dropped (scale 1.0):
    /// the column's own h response carries the signal.
    fn build(seed: u64) -> Self {
        let mlp = ToyMlp::new(seed);
        let mut w2 = mlp.w2.clone();
        for i in 0..D_MODEL {
            w2[i * N_NEURONS + PLANTED_COLUMN] = if i == READOUT_ROW { 1.0 } else { 0.01 };
        }
        let mut surface = Self {
            w1: mlp.w1.clone(),
            w2,
            inputs: mlp.inputs.clone(),
            in_dim: N_NEURONS,
            out_dim: D_MODEL,
            base_obs: Vec::with_capacity(N_READS),
            saved: Vec::new(),
            applied: None,
        };
        for read in 0..N_READS {
            surface.base_obs.push(surface.observable(read));
        }
        surface
    }

    fn h_row(&self, read: usize) -> [f32; N_NEURONS] {
        let x = &self.inputs[read * D_MODEL..(read + 1) * D_MODEL];
        let mut h = [0.0f32; N_NEURONS];
        for (n, row) in self.w1.as_chunks::<D_MODEL>().0.iter().enumerate() {
            let mut acc = 0.0f32;
            for (j, w) in row.iter().enumerate() {
                acc += w * x[j];
            }
            h[n] = acc.max(0.0);
        }
        h
    }

    fn observable(&self, read: usize) -> f64 {
        let h = self.h_row(read);
        let row = &self.w2[READOUT_ROW * N_NEURONS..(READOUT_ROW + 1) * N_NEURONS];
        let mut obs = 0.0f64;
        for (n, &wn) in row.iter().enumerate() {
            obs += (wn * h[n]) as f64;
        }
        obs
    }

    /// The battery's score body: apply (the REAL helpers), mean |Δobs|
    /// over the reads, restore bit-exactly. Serial by construction.
    fn score(&mut self, edits: &[WeightEditSpec]) -> f64 {
        if apply_edit_forms(
            &mut self.w2,
            self.in_dim,
            self.out_dim,
            edits,
            0,
            &mut self.saved,
            &mut self.applied,
        )
        .is_err()
        {
            return f64::NAN;
        }
        let mut acc = 0.0f64;
        for read in 0..N_READS {
            acc += (self.observable(read) - self.base_obs[read]).abs();
        }
        restore_edit_forms(
            &mut self.w2,
            self.in_dim,
            self.out_dim,
            &self.saved,
            &mut self.applied,
        );
        acc / N_READS as f64
    }

    fn read_column(&self, _layer: u8, column: u32, out: &mut [f32]) -> bool {
        if self.applied.is_some() {
            return false;
        }
        read_column_from(&self.w2, self.in_dim, self.out_dim, column, out)
    }
}

/// The T3 fixture gate: the census's winning arm (mapped through the
/// REAL `f_win_for` + `column_scale_spec`) passes the two-sided
/// battery; the same battery run with the battery's OWN
/// direction-random decoy #0 planted as the chosen FAILS — its
/// direction arm draws the identical spec (same seed domain), so the
/// margin can never be cleared (a tie leaves `chosen ≥ best + margin`
/// strictly false). This is the preregistration's canary through the
/// REAL scorer helpers, on the fixture model.
pub fn t3_decoy_receipt() -> Result<T3GateReceipt, String> {
    // Per-fixture margin (observable units; the fixture's separation
    // is ~an order of magnitude above it by construction).
    const MARGIN: f64 = 0.05;
    let mut surface = ToySurface::build(FIXTURE_SEED);

    // The chosen spec — the census mapping path verbatim: sign +1,
    // dose 1.0, push scale 3.0 → f_win 3.0.
    let f_win = f_win_for(1, 1.0, 3.0)?;
    if f_win != 3.0 {
        return Err("f_win mapping lost the census arm".to_string());
    }
    let mut base_col = vec![0.0f32; D_MODEL];
    if !surface.read_column(0, PLANTED_COLUMN as u32, &mut base_col) {
        return Err("base column read declined".to_string());
    }
    let spec = column_scale_spec(0, PLANTED_COLUMN as u32, &base_col, D_MODEL as u32, f_win);
    spec.validate().map_err(|e| e.to_string())?;

    let seed_domain = b"riir_infer/neuron_census/decoy_cell/fixture";
    let bcfg = DecoyBatteryConfig {
        n_site_random: 10,
        n_direction_random: 10,
        margin: MARGIN,
        seed_domain: seed_domain.to_vec(),
    };
    // Borrow discipline mirrors the cell: the surface sits in a RefCell
    // first; the reader lane borrows immutably between score calls, the
    // score closure takes the exclusive borrow. Serial only — a nested
    // call panics.
    let surface_cell = std::cell::RefCell::new(&mut surface);
    let report = {
        let reader = |l: u8, c: u32, out: &mut [f32]| surface_cell.borrow().read_column(l, c, out);
        let sites = DecoySites {
            in_dim: N_NEURONS as u32,
            base_column: Some(&reader),
        };
        let score = |edits: &[WeightEditSpec], _read: &()| -> f64 {
            surface_cell.borrow_mut().score(edits)
        };
        run_decoy_battery::<(), _>(&spec, &sites, &bcfg, &(), score)
    };
    let mut surface = std::cell::RefCell::into_inner(surface_cell);
    let chosen_passed = report.verdict == DecoyVerdict::Pass;
    let chosen = report.chosen;
    let (site_best, _) = match report.site_random {
        Some(b) => (b.best, b.best_index),
        None => return Err("site arm missing".to_string()),
    };
    let (direction_best, _) = match report.direction_random {
        Some(b) => (b.best, b.best_index),
        None => return Err("direction arm missing".to_string()),
    };
    if !chosen.is_finite() || chosen <= 0.0 {
        return Err(format!("chosen score is dead: {chosen}"));
    }
    if !chosen_passed {
        return Err(format!(
            "the census's winning arm did not clear its own decoys (chosen {chosen:.6} site {site_best:.6} dir {direction_best:.6} margin {MARGIN})"
        ));
    }

    // The canary: reconstruct the battery's OWN direction-random decoy
    // #0 (same seed derivation, verbatim) and run the battery with it
    // AS the chosen. Its direction arm then draws the identical spec
    // at index 0 → tie at the margin → Fail, deterministically.
    let canary_seed = blake3_seed(seed_domain, (DecoyArm::DirectionRandom as u64) << 32);
    let g = EditForm::fader_factor(f_win, 1.0) - 1.0;
    let write_norm = g.abs() * base_col.iter().map(|v| v * v).sum::<f32>().sqrt();
    let mut u = vec![0.0f32; D_MODEL];
    norm_matched_random_direction(canary_seed, D_MODEL, &mut u);
    let canary = WeightEditSpec {
        layer: 0,
        form: EditForm::DirectionSubtraction {
            columns: vec![PLANTED_COLUMN as u32],
            direction: u,
            strength: write_norm,
        },
    };
    canary.validate().map_err(|e| e.to_string())?;
    let surface_cell = std::cell::RefCell::new(&mut surface);
    let canary_report = {
        let reader = |l: u8, c: u32, out: &mut [f32]| surface_cell.borrow().read_column(l, c, out);
        let sites = DecoySites {
            in_dim: N_NEURONS as u32,
            base_column: Some(&reader),
        };
        let score = |edits: &[WeightEditSpec], _read: &()| -> f64 {
            surface_cell.borrow_mut().score(edits)
        };
        run_decoy_battery::<(), _>(&canary, &sites, &bcfg, &(), score)
    };
    let _surface = std::cell::RefCell::into_inner(surface_cell);
    let canary_failed = canary_report.verdict != DecoyVerdict::Pass;
    Ok(T3GateReceipt {
        chosen,
        site_best,
        direction_best,
        separation: chosen - site_best.max(direction_best),
        margin: MARGIN,
        chosen_passed,
        canary_failed,
    })
}

// ── the T4 consumption-cell fixture gate (issue 1241) ─────────────────

/// The T4 gate receipt: the consumption machinery through the toy
/// surface — the planted ranking's first pass lands at the planted
/// RANK DEPTH, the seeded blind arm never beats the prior on the
/// adjudication's own terms, and the GOAT verdict falls out of the
/// REAL decision layer (`walk_prior_rank` + `blind_search` +
/// `adjudicate_goat`). The flat-ranking arm proves the typed negative:
/// a ranking with no passing site REPORTS-ONLY, it never folds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T4GateReceipt {
    /// The planted ranking's first-pass rank depth (0-based — the
    /// planted site sits at depth 2, so the walk's cost is 3).
    pub prior_depth: usize,
    pub prior_effect: f64,
    /// Blind seeds that passed (of [`T4_CONSUME_SEEDS`]).
    pub blind_passed: usize,
    /// Blind seeds where the prior's cost strictly won.
    pub cost_wins: usize,
    pub quality_ok: bool,
    /// `GOAT_PASS` on the planted ranking.
    pub goat: &'static str,
    /// The flat ranking's typed negative verdict.
    pub flat_verdict: &'static str,
    /// Scorer determinism: the planted score re-scored bit-identical.
    pub score_bit_identical: bool,
}

/// The T4 fixture's blind seeds (the real cell runs 8; the fixture's
/// decision arms use pinned sequences — fewer seeds keep the gate fast
/// without weakening any assertion).
const T4_CONSUME_SEEDS: usize = 4;

/// The T4 fixture gate. Deterministic by construction: the blind
/// decision arms draw from PINNED sequences (never a live rng — a
/// seeded draw over a 24-site space cannot guarantee reaching the
/// planted column inside a bounded budget, and a flaky gate is no
/// gate); the live-rng determinism claim is checked separately by
/// running the SAME seeded sampler twice and comparing the reports
/// bit-for-bit.
pub fn t4_consume_receipt() -> Result<T4GateReceipt, String> {
    use crate::neuron_census::consume_cell::{
        BlindBars, BlindSeedReport, adjudicate_goat, blind_search,
    };
    use crate::neuron_census::decoy_cell::SplitMix64;

    const PASS_BAR: f64 = 1.0; // a planted-column fader score clears
    const ESC_THRESHOLD: f64 = 0.2;
    const BASE_F: f32 = 3.0;
    const ESC_F: f32 = 9.0;
    const BUDGET: usize = 12;

    let mut surface = ToySurface::build(FIXTURE_SEED);

    // The scorer — the T4 cell's per-site body through the REAL
    // helpers (capture → ColumnScale apply → toy read → restore); the
    // toy surface is single-layer, so the layer argument is asserted
    // rather than routed.
    let score = |s: &mut ToySurface, layer: u8, c: u32, f: f32| -> Result<f64, String> {
        if layer != 0 {
            return Err(format!("the toy surface has only layer 0 (got {layer})"));
        }
        let mut base_col = vec![0.0f32; D_MODEL];
        if !s.read_column(0, c, &mut base_col) {
            return Err("base column read declined".to_string());
        }
        let spec = column_scale_spec(0, c, &base_col, D_MODEL as u32, f);
        Ok(s.score(std::slice::from_ref(&spec)))
    };

    // The PRIOR ranking: three quiet columns, then the planted one,
    // then two more quiet columns — the first pass MUST land at rank
    // depth 2 (cost 3) or the walk is lying about depth.
    let quiet: Vec<u32> = (0u32..N_NEURONS as u32)
        .filter(|&c| c != PLANTED_COLUMN as u32)
        .collect();
    let prior_sites: [u32; 6] = [
        quiet[0],
        quiet[1],
        PLANTED_COLUMN as u32,
        quiet[2],
        quiet[3],
        quiet[4],
    ];

    // Determinism falsifier (iv): the planted site scored twice, one
    // application apart, must be bit-identical.
    let first = score(&mut surface, 0, PLANTED_COLUMN as u32, BASE_F)?;
    let second = score(&mut surface, 0, PLANTED_COLUMN as u32, BASE_F)?;
    let score_bit_identical = first.to_bits() == second.to_bits();
    if !score_bit_identical {
        return Err("the toy scorer is not deterministic on re-score".to_string());
    }
    if first < PASS_BAR {
        return Err(format!(
            "the planted column's fader score {first:.4} never clears the fixture bar {PASS_BAR}"
        ));
    }

    // The prior walk over six single-score rows (no battery — the
    // battery arm is T3's gate's business; the walks are what T4
    // adds).
    let mut prior_effect = 0.0;
    let mut prior_depth = usize::MAX;
    let mut prior_cost = 0usize;
    for (i, &c) in prior_sites.iter().enumerate() {
        prior_cost += 1;
        let v = score(&mut surface, 0, c, BASE_F)?;
        if v >= PASS_BAR {
            prior_depth = i;
            prior_effect = v;
            break;
        }
    }
    if prior_depth != 2 {
        return Err(format!(
            "the planted ranking's first pass landed at depth {prior_depth:?} (planted depth 2)"
        ));
    }

    // Blind arm A — the ALL-QUIET sampler: draws quiet columns in
    // order, never the planted one. Every seed censors at the budget
    // (only the planted column can clear the bar) — the vacuous-
    // quality GOAT_PASS path with the censoring disclosed.
    let blind_quiet: Vec<BlindSeedReport> = (0..T4_CONSUME_SEEDS)
        .map(|s| {
            let mut idx = (s * 3) % quiet.len();
            let rep = blind_search(
                SplitMix64::new(0xC0FFEE + s as u64), // rng unused by this sampler
                BlindBars {
                    pass_bar: PASS_BAR,
                    escalation_threshold: ESC_THRESHOLD,
                    base_f: BASE_F,
                    escalation_f: ESC_F,
                    budget: BUDGET,
                },
                |_rng| {
                    let c = quiet[idx % quiet.len()];
                    idx += 1;
                    (0u8, c)
                },
                |l, c, f| score(&mut surface, l, c, f),
            );
            BlindSeedReport { seed: s, ..rep }
        })
        .collect();
    if blind_quiet.iter().any(|b| b.effect.is_some()) {
        return Err("the all-quiet sampler passed — the bar leaked".to_string());
    }
    let (qw, qq, qv) = adjudicate_goat(
        Some(prior_cost),
        Some(prior_effect),
        &blind_quiet,
        BUDGET,
        T4_CONSUME_SEEDS,
    );
    if !(qw == T4_CONSUME_SEEDS && qq && qv == "GOAT_PASS") {
        return Err(format!(
            "all-quiet blind should vacuous-PASS the planted prior (wins {qw}/{} q {qq} → {qv})",
            T4_CONSUME_SEEDS
        ));
    }

    // Blind arm B — the planted-at-draw sampler: every seed walks
    // quiet columns first, then the planted one at draw 7 (cost 7 >
    // the prior's 3, effect == the prior's). The real quality
    // comparison path: the prior's effect must clear the blind
    // median (equal here — ≥ holds).
    let blind_planted: Vec<BlindSeedReport> = (0..T4_CONSUME_SEEDS)
        .map(|s| {
            let mut idx = 0usize;
            let rep = blind_search(
                SplitMix64::new(0xD00D00 + s as u64),
                BlindBars {
                    pass_bar: PASS_BAR,
                    escalation_threshold: ESC_THRESHOLD,
                    base_f: BASE_F,
                    escalation_f: ESC_F,
                    budget: BUDGET,
                },
                |_rng| {
                    let c = if idx == 6 {
                        PLANTED_COLUMN as u32
                    } else {
                        quiet[idx % quiet.len()]
                    };
                    idx += 1;
                    (0u8, c)
                },
                |l, c, f| score(&mut surface, l, c, f),
            );
            BlindSeedReport { seed: s, ..rep }
        })
        .collect();
    if blind_planted
        .iter()
        .any(|b| b.effect.is_none() || b.cost != 7)
    {
        return Err("the planted-at-7 sampler missed its own sequence".to_string());
    }
    let (pw, pq, pv) = adjudicate_goat(
        Some(prior_cost),
        Some(prior_effect),
        &blind_planted,
        BUDGET,
        T4_CONSUME_SEEDS,
    );
    if !(pw == T4_CONSUME_SEEDS && pq && pv == "GOAT_PASS") {
        return Err(format!(
            "the planted-blind arm should still GOAT_PASS the prior (wins {pw} q {pq} → {pv})"
        ));
    }

    // The typed negative: a FLAT ranking (quiet columns only) walks to
    // exhaustion without a pass — (b) fails, REPORT_ONLY, even though
    // its rank-depth cost beats the blind seeds' cost 7.
    let flat_sites: [u32; 6] = [quiet[5], quiet[6], quiet[7], quiet[8], quiet[9], quiet[10]];
    let mut flat_cost = 0usize;
    let mut flat_effect = None;
    for &c in flat_sites.iter() {
        flat_cost += 1;
        let v = score(&mut surface, 0, c, BASE_F)?;
        if v >= PASS_BAR {
            flat_effect = Some(v);
            break;
        }
    }
    let (_, _, flat_verdict) = adjudicate_goat(
        Some(flat_cost),
        flat_effect,
        &blind_planted,
        BUDGET,
        T4_CONSUME_SEEDS,
    );
    if flat_verdict != "REPORT_ONLY" {
        return Err(format!(
            "the flat ranking adjudicated {flat_verdict} — the typed negative path broke"
        ));
    }

    // The live-rng determinism check: the SAME seeded sampler run
    // twice over the toy space must produce identical reports
    // (falsifier iv's sampler half — outcomes are NOT asserted; the
    // 24-site draw is legitimately free to censor or pass).
    let mut seeded = |seed: u64| {
        let mut idx_seed = seed;
        blind_search(
            SplitMix64::new(seed),
            BlindBars {
                pass_bar: PASS_BAR,
                escalation_threshold: ESC_THRESHOLD,
                base_f: BASE_F,
                escalation_f: ESC_F,
                budget: BUDGET,
            },
            |rng| {
                // Mix the stream draw with a pinned per-call salt so
                // the closure stays a pure function of the stream.
                idx_seed ^= rng.next_u64();
                let c = (rng.next_u64() % N_NEURONS as u64) as u32;
                (0u8, c)
            },
            |l, c, f| score(&mut surface, l, c, f),
        )
    };
    let a = seeded(0xF00D);
    let b = seeded(0xF00D);
    if a.cost != b.cost
        || a.effect.map(f64::to_bits) != b.effect.map(f64::to_bits)
        || a.rung_used != b.rung_used
    {
        return Err("the seeded blind arm is not deterministic on re-run".to_string());
    }

    Ok(T4GateReceipt {
        prior_depth,
        prior_effect,
        blind_passed: blind_planted.iter().filter(|b| b.effect.is_some()).count(),
        cost_wins: pw,
        quality_ok: pq,
        goat: pv,
        flat_verdict,
        score_bit_identical,
    })
}

// ── the cfg(test) battery ────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use katgpt_pruners::mech_attribution::{ControlVerdict, control_verdict};

    // TEMP DEBUG: the two-layer fixture screen round-trip.
    #[cfg(feature = "readout_screen")]
    #[test]
    fn debug_screen_roundtrip() {
        let two = vec![
            CensusLayer {
                layer: 0,
                neurons: 8,
            },
            CensusLayer {
                layer: 1,
                neurons: 8,
            },
        ];
        let screen2 = fixture_screen(&two, |l, c| match (l, c) {
            (0, 3) => 0.9,
            (1, 2) => 0.95,
            (l, _) => 0.1 + 0.01 * ((l * 8 + c) as f32),
        });
        let (_, _, n_ff, n_layers, _, jlayers) =
            crate::readout_jshare::parse_v2_rows(&screen2).unwrap();
        eprintln!("n_ff={n_ff} n_layers={n_layers}");
        for l in &jlayers {
            for u in &l.units {
                if u.sign == crate::readout_screen::Sign::Plus {
                    eprintln!(
                        "L{} c{} j={:#x} ({})",
                        u.layer,
                        u.col,
                        u.jshare.to_bits(),
                        u.jshare
                    );
                }
            }
        }
    }

    /// The stop-at budget arm under a THROTTLED model: the toy model is
    /// so fast a worker draws the whole table before the first commit
    /// (the overshoot is workload-dependent by design — drawn rows are
    /// computed science and commit), so the deterministic bound needs
    /// candidates expensive relative to the abort store. One worker,
    /// chunk 1, ~1 ms per observable call ⇒ the worker cannot pass a
    /// loop-top abort check within one candidate of the commit.
    #[cfg(feature = "readout_screen")]
    struct SlowModel {
        inner: ToyCensusModel,
    }

    #[cfg(feature = "readout_screen")]
    impl CensusModel for SlowModel {
        fn model_digest(&self) -> [u8; 32] {
            self.inner.model_digest()
        }
        fn layers(&self) -> &[CensusLayer] {
            self.inner.layers()
        }
        fn base_observable(&mut self, read: usize) -> f64 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            self.inner.base_observable(read)
        }
        fn push_observable(&mut self, layer_index: usize, column: u32, f: f32, read: usize) -> f64 {
            std::thread::sleep(std::time::Duration::from_millis(1));
            self.inner.push_observable(layer_index, column, f, read)
        }
    }

    /// The stop-at gate: switches land exactly at the target's
    /// committed prefix under a throttled model (overshoot bounded by
    /// workers + in-flight, never the whole table).
    #[cfg(feature = "readout_screen")]
    #[test]
    fn stop_at_commits_the_target_prefix_under_throttle() {
        use crate::neuron_census::{build_screen_order, run_sweep_par};
        let cfg = CensusConfig::default();
        let layers = vec![CensusLayer {
            layer: 0,
            neurons: N_NEURONS,
        }];
        let screen = fixture_screen(&layers, |l, c| {
            if l == 0 && c == PLANTED_COLUMN {
                0.99
            } else {
                0.05
            }
        });
        let ord = build_screen_order(&layers, &screen).unwrap();
        assert_eq!(ord.perm[0], PLANTED_COLUMN);
        let sdir =
            std::env::temp_dir().join(format!("neuron_census_stop_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sdir);
        let models: Vec<Box<dyn CensusModel>> = (0..1)
            .map(|_| {
                Box::new(SlowModel {
                    inner: ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED)),
                }) as Box<dyn CensusModel>
            })
            .collect();
        let stopped = run_sweep_par(
            models,
            1,
            &cfg,
            &sdir,
            false,
            None,
            Some(&ord.perm),
            Some(1),
            &mut |_, _, _| {},
        )
        .expect("the throttled stop run must succeed");
        assert_eq!(stopped.rows[0].column as usize, PLANTED_COLUMN);
        assert_eq!(
            stopped.rows[0].verdict,
            crate::neuron_census::CensusVerdict::SwitchFound
        );
        // One worker, chunk 1, candidates ~0.4 s vs the abort store ~0:
        // the overshoot is bounded by in-flight draws, never the table.
        assert!(
            stopped.rows.len() <= 4,
            "stop-at overshoot must stay bounded (got {} rows)",
            stopped.rows.len()
        );
        let _ = std::fs::remove_dir_all(&sdir);
    }

    /// G1: the receipt clears every pre-registered assertion.
    #[test]
    fn g1_planted_column_scale_edit_recovers_rank1() {
        let cfg = CensusConfig::default();
        let r = g1_receipt(&cfg).expect("G1 must pass");
        assert_eq!(r.top_column as usize, super::PLANTED_COLUMN);
        assert_eq!(r.false_fires, 0);
        assert!(r.ratio >= cfg.band_ratio, "ratio {} below 28×", r.ratio);
        // The leaderboard's top margin over the runner-up is part of
        // the record (rank-1 must not be a hair).
        assert!(
            r.leaderboard[0].1 > r.leaderboard[1].1,
            "rank-1 margin vanished: {:#?}",
            r.leaderboard
        );
    }

    /// Kill/resume: a hard kill after the 7th candidate (the panic
    /// fires through the progress hook, AFTER the cursor committed)
    /// resumes to a bit-identical artifact — the rows ledger + cursor
    /// are the whole state.
    #[test]
    fn resume_matches_uninterrupted_sweep_bit_identically() {
        use std::cell::Cell;
        use std::panic::{AssertUnwindSafe, catch_unwind};

        const KILL_AFTER: usize = 7;
        let cfg = CensusConfig::default();
        let dir = std::env::temp_dir().join(format!("neuron_census_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);

        let mut m = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
        let full = run_sweep(&mut m, &cfg, None, false, &mut |_, _, _| {}).expect("full sweep");
        let full_artifact = mint_artifact(&full, &m.model_digest(), &cfg);

        let mut mk = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
        let done = Cell::new(0usize);
        let killed = catch_unwind(AssertUnwindSafe(|| {
            let _ = run_sweep(&mut mk, &cfg, Some(&dir), false, &mut |_, _, _| {
                let d = done.get() + 1;
                done.set(d);
                if d == KILL_AFTER {
                    panic!("simulated kill mid-sweep");
                }
            });
        }));
        assert!(killed.is_err(), "the simulated kill must fire");
        assert_eq!(
            done.get(),
            KILL_AFTER,
            "the kill must land on the hook count"
        );

        let mut m2 = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
        let resumed =
            run_sweep(&mut m2, &cfg, Some(&dir), true, &mut |_, _, _| {}).expect("resume");
        let resumed_artifact = mint_artifact(&resumed, &m2.model_digest(), &cfg);

        assert_eq!(
            resumed.rows.len(),
            full.rows.len(),
            "resume must carry the prior candidates' rows"
        );
        assert_eq!(full_artifact, resumed_artifact, "resume artifact diverged");
        assert_eq!(
            verify_artifact(&resumed_artifact),
            Some(resumed_artifact.len() - 32),
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A stale cursor (different model digest) refuses loud — a cursor
    /// is model-bound, never silently restarted.
    #[test]
    fn resume_refuses_a_foreign_cursor() {
        let cfg = CensusConfig::default();
        let dir =
            std::env::temp_dir().join(format!("neuron_census_foreign_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("cursor"), "v1 deadbeef 0 3\n").unwrap();

        let mut m = ToyCensusModel::new(ToyMlp::new(FIXTURE_SEED));
        let err = run_sweep(&mut m, &cfg, Some(&dir), true, &mut |_, _, _| {});
        assert!(err.is_err(), "a foreign cursor must refuse");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Control draws: disjoint from the candidate, in-range, stable
    /// across fresh draws with the same inputs.
    #[test]
    fn control_draw_disjoint_and_stable() {
        let cfg = CensusConfig::default();
        let mut d1 = ControlDraw::new(N_NEURONS);
        let mut d2 = ControlDraw::new(N_NEURONS);
        for column in 0..N_NEURONS {
            let a = d1.draw(&cfg, 0, column as u32);
            let b = d2.draw(&cfg, 0, column as u32);
            assert_eq!(a, b, "draw diverged at column {column}");
            assert_eq!(a.len(), MIN_CONTROLS);
            assert!(
                !a.contains(&column),
                "draw contains its own candidate at column {column}"
            );
            assert!(a.iter().all(|&x| x < N_NEURONS));
        }
    }

    /// The verdict contract on this lane's own numbers: a
    /// band-dominated effect reads NoSwitch (a confident negative,
    /// never folded); too-few controls reads Undecided (an absence,
    /// never a negative).
    #[test]
    fn verdict_refuses_when_band_dominates() {
        let cfg = CensusConfig::default();
        let mut controls = vec![0.01f64; MIN_CONTROLS];
        let v = control_verdict(0.02, N_READS, &controls, &cfg.control_params());
        assert!(matches!(v, ControlVerdict::NoSwitch { .. }));
        controls[0] = 1.0; // the band max now dominates the candidate
        let v = control_verdict(0.02, N_READS, &controls, &cfg.control_params());
        assert!(matches!(v, ControlVerdict::NoSwitch { .. }));
        let v = control_verdict(1.0, N_READS, &controls[..4], &cfg.control_params());
        assert!(matches!(v, ControlVerdict::Undecided { .. }));
    }

    // ── the T2 access check: artifact reader + set operation ────────

    use crate::neuron_census::{AccessClass, AccessSide, access_check, parse_artifact};

    /// Hand-minted rows (no model): one row per spec, verdict carried
    /// explicitly. Mint sorts by (layer, column) at canon time.
    fn row(layer: u8, column: u32, verdict: CensusVerdict, effect: f64) -> CensusRow {
        CensusRow {
            layer,
            column,
            direction_sign: 1,
            best_dose: 1.0,
            effect,
            verdict,
            band_mean: if verdict == CensusVerdict::Undecided {
                f64::NAN
            } else {
                effect / 10.0
            },
            band_max: if verdict == CensusVerdict::Undecided {
                f64::NAN
            } else {
                effect / 5.0
            },
        }
    }

    fn mint_rows(digest: &[u8; 32], cfg: &CensusConfig, rows: &[CensusRow]) -> Vec<u8> {
        let sweep = CensusSweep {
            rows: rows.to_vec(),
        };
        mint_artifact(&sweep, digest, cfg)
    }

    /// The issue's G1 fixture vocabulary, on synthetic artifacts: a
    /// site switched in BOTH models classifies replicated; a site
    /// switched in one only classifies present-inert on that side;
    /// mint→parse round-trips every field bit-exactly.
    #[test]
    fn access_check_classifies_replicated_and_present_inert() {
        let cfg = CensusConfig::default();
        let band = 1e-3f64;
        // K1 replicated; K2 base-only; K3 chat-only; K4 no-switch in
        // both (never enters a set); K5 undecided in base (disclosed,
        // never a member).
        let base = mint_rows(
            &[1u8; 32],
            &cfg,
            &[
                row(3, 10, CensusVerdict::SwitchFound, 5.0),
                row(3, 20, CensusVerdict::SwitchFound, 2.0),
                row(3, 40, CensusVerdict::NoSwitch, 0.0001),
                row(3, 50, CensusVerdict::Undecided, f64::NAN),
            ],
        );
        let chat = mint_rows(
            &[2u8; 32],
            &cfg,
            &[
                row(3, 10, CensusVerdict::SwitchFound, 4.0),
                row(3, 30, CensusVerdict::SwitchFound, 3.0),
                row(3, 40, CensusVerdict::NoSwitch, 0.0002),
            ],
        );
        let rep = access_check(&base, &chat, band).expect("comparable artifacts");
        assert_eq!(rep.switches_base, 2);
        assert_eq!(rep.switches_chat, 2);
        assert_eq!(rep.undecided_base, 1);
        assert_eq!(rep.undecided_chat, 0);
        assert_eq!(rep.replicated, 1);
        assert_eq!(rep.present_inert_base, 1);
        assert_eq!(rep.present_inert_chat, 1);
        assert_eq!(rep.noise_marginal, 0);
        assert_eq!(rep.sites.len(), 3);
        // Roundtrip: parse returns the minted rows bit-exactly.
        let (h, rows) = parse_artifact(&base).expect("parse");
        assert_eq!(h.weights_digest, [1u8; 32]);
        assert_eq!(h.n_rows, 4);
        assert_eq!(h.push_scale, cfg.push_scale);
        assert_eq!(h.abs_floor.to_bits(), cfg.abs_floor.to_bits());
        assert_eq!(h.band_ratio.to_bits(), cfg.band_ratio.to_bits());
        assert_eq!(h.seed, cfg.seed);
        assert_eq!(rows.len(), 4);
        let orig = [
            row(3, 10, CensusVerdict::SwitchFound, 5.0),
            row(3, 20, CensusVerdict::SwitchFound, 2.0),
            row(3, 40, CensusVerdict::NoSwitch, 0.0001),
            row(3, 50, CensusVerdict::Undecided, f64::NAN),
        ];
        for (got, want) in rows.iter().zip(orig.iter()) {
            assert_eq!(got.layer, want.layer);
            assert_eq!(got.column, want.column);
            assert_eq!(got.verdict, want.verdict);
            assert_eq!(got.effect.to_bits(), want.effect.to_bits());
            assert_eq!(got.band_mean.to_bits(), want.band_mean.to_bits());
        }
        // The prior feed carries the confident rows strongest-first
        // (K1's weaker side 4.0 > K3's 3.0 > K2's 2.0).
        let prior = rep.authoring_prior();
        assert_eq!(prior.len(), 3);
        assert_eq!(prior[0].column, 10);
        assert_eq!(prior[1].column, 30);
        assert_eq!(prior[2].column, 20);
    }

    /// The quant-noise law: rows under the band type NoiseMarginal —
    /// a both-side under-band pair, a one-side under-band singleton,
    /// a mixed band pair — never pooled with the confident classes.
    #[test]
    fn access_check_noise_band_types_marginal_sites() {
        let cfg = CensusConfig::default();
        let band = 1e-3f64;
        let base = mint_rows(
            &[1u8; 32],
            &cfg,
            &[
                row(7, 1, CensusVerdict::SwitchFound, 0.0004), // both-side under band
                row(7, 2, CensusVerdict::SwitchFound, 0.0009), // base-only under band
                row(7, 3, CensusVerdict::SwitchFound, 2.0),    // confident base-only
            ],
        );
        let chat = mint_rows(
            &[2u8; 32],
            &cfg,
            &[
                row(7, 1, CensusVerdict::SwitchFound, 0.0006),
                row(7, 4, CensusVerdict::SwitchFound, 0.0008), // chat-only under band
            ],
        );
        let rep = access_check(&base, &chat, band).expect("comparable artifacts");
        assert_eq!(rep.replicated, 0);
        assert_eq!(rep.present_inert_base, 1); // only K3
        assert_eq!(rep.present_inert_chat, 0);
        assert_eq!(rep.noise_marginal, 3); // K1 both-under, K2 base-under, K4 chat-under
        // Exact class spot-checks.
        let k1 = rep.sites.iter().find(|s| s.column == 1).unwrap();
        assert_eq!(k1.class, AccessClass::NoiseMarginal);
        let k3 = rep.sites.iter().find(|s| s.column == 3).unwrap();
        assert_eq!(
            k3.class,
            AccessClass::PresentInert {
                present_in: AccessSide::Base,
                effect: 2.0
            }
        );
        let k2 = rep.sites.iter().find(|s| s.column == 2).unwrap();
        assert_eq!(k2.class, AccessClass::NoiseMarginal);
        // Band edge: exactly-at-band is confident (>= band).
        let base_edge = mint_rows(
            &[1u8; 32],
            &cfg,
            &[row(7, 9, CensusVerdict::SwitchFound, band)],
        );
        let chat_edge = mint_rows(&[2u8; 32], &cfg, &[]);
        let rep_edge = access_check(&base_edge, &chat_edge, band).unwrap();
        assert_eq!(rep_edge.present_inert_base, 1);
    }

    /// Refusals: config mismatch (floor/band/scale/seed differ) bails
    /// loud; a flipped byte fails the trailer; a truncated artifact
    /// fails; an unknown verdict byte bails in row decode.
    #[test]
    fn access_check_refuses_config_mismatch_and_tampered_bytes() {
        let cfg = CensusConfig::default();
        let mut cfg2 = cfg;
        cfg2.abs_floor = 1e-4; // different floor ⇒ not the same measurement
        let a = mint_rows(
            &[1u8; 32],
            &cfg,
            &[row(1, 1, CensusVerdict::SwitchFound, 1.0)],
        );
        let b = mint_rows(
            &[2u8; 32],
            &cfg2,
            &[row(1, 1, CensusVerdict::SwitchFound, 1.0)],
        );
        assert!(
            access_check(&a, &b, 1e-3).is_err(),
            "config mismatch must refuse"
        );

        let mut tampered = a.clone();
        let mid = tampered.len() / 2;
        tampered[mid] ^= 0xff;
        assert!(
            parse_artifact(&tampered).is_err(),
            "trailer must catch tampering"
        );

        let truncated = &a[..a.len() - 40];
        assert!(parse_artifact(truncated).is_err(), "truncation must refuse");

        // Same rows under the SAME config are comparable even though
        // the weights digests differ (base-vs-chat is the point).
        let b_same_cfg = mint_rows(
            &[2u8; 32],
            &cfg,
            &[row(1, 1, CensusVerdict::SwitchFound, 1.0)],
        );
        let rep = access_check(&a, &b_same_cfg, 1e-3).expect("same-config artifacts comparable");
        assert_eq!(rep.replicated, 1);
        assert_ne!(rep.weights_digest_base, rep.weights_digest_chat);
    }

    // ── the floor-override read: re-adjudication from stored fields ──

    use crate::neuron_census::{access_check_floor_override, readjudicate_verdict};

    /// Row with EXPLICIT band fields (the override tests need bands the
    /// derived `row()` helper cannot express — boundary cases sit the
    /// effect exactly ON a decision edge).
    fn row_band(
        layer: u8,
        column: u32,
        verdict: CensusVerdict,
        effect: f64,
        band_mean: f64,
        band_max: f64,
    ) -> CensusRow {
        CensusRow {
            layer,
            column,
            direction_sign: 1,
            best_dose: 1.0,
            effect,
            verdict,
            band_mean,
            band_max,
        }
    }

    /// The re-derivation mirror: `readjudicate_verdict` at the row's own
    /// floor reproduces the stored verdict for rule-consistent rows;
    /// Undecided (NaN band) is preserved; the three boundary edges
    /// (>= floor, >= ratio·mean, > max) classify exactly as the sweep's
    /// `control_verdict` does.
    #[test]
    fn readjudicate_verdict_mirrors_the_rule_and_preserves_undecided() {
        let (floor, ratio) = (1e-4f64, 28.0f64);
        // Consistent switch: e above all three bars.
        let sw = row_band(0, 1, CensusVerdict::SwitchFound, 5e-3, 1e-4, 1e-3);
        assert_eq!(
            readjudicate_verdict(&sw, floor, ratio),
            CensusVerdict::SwitchFound
        );
        // Consistent no-switch: e below floor.
        let ns_floor = row_band(0, 2, CensusVerdict::NoSwitch, 5e-5, 1e-6, 1e-5);
        assert_eq!(
            readjudicate_verdict(&ns_floor, floor, ratio),
            CensusVerdict::NoSwitch
        );
        // Consistent no-switch: e above floor but under ratio·mean.
        let ns_ratio = row_band(0, 3, CensusVerdict::NoSwitch, 1e-3, 1e-4, 1e-4);
        assert_eq!(
            readjudicate_verdict(&ns_ratio, floor, ratio),
            CensusVerdict::NoSwitch
        );
        // Consistent no-switch: e above floor and ratio·mean but == max
        // (the strict `>` — a tie with the band max is NOT a switch).
        let ns_max = row_band(0, 4, CensusVerdict::NoSwitch, 1e-2, 1e-4, 1e-2);
        assert_eq!(
            readjudicate_verdict(&ns_max, floor, ratio),
            CensusVerdict::NoSwitch
        );
        // Boundary edges that DO pass: e == floor (>=), e == ratio·mean (>=).
        let eq_floor = row_band(0, 5, CensusVerdict::SwitchFound, floor, 1e-6, 1e-7);
        assert_eq!(
            readjudicate_verdict(&eq_floor, floor, ratio),
            CensusVerdict::SwitchFound
        );
        let eq_ratio = row_band(0, 6, CensusVerdict::SwitchFound, ratio * 1e-5, 1e-5, 1e-6);
        assert_eq!(
            readjudicate_verdict(&eq_ratio, floor, ratio),
            CensusVerdict::SwitchFound
        );
        // Undecided with a NaN band: preserved verbatim, never re-derived.
        let und = row_band(0, 7, CensusVerdict::Undecided, f64::NAN, f64::NAN, f64::NAN);
        assert_eq!(
            readjudicate_verdict(&und, floor, ratio),
            CensusVerdict::Undecided
        );
        // Bad params (negative floor): Undecided, never a negative.
        assert_eq!(
            readjudicate_verdict(&sw, -1.0, ratio),
            CensusVerdict::Undecided
        );
    }

    /// The launch-defect class the override exists for: the same
    /// measured fields classified at two different floors. Strict mode
    /// refuses the pair; the override re-derives the high-floor side's
    /// switch-set at the low floor and the counts land exactly where a
    /// both-sides-low-floor pair would.
    #[test]
    fn floor_override_recovers_the_common_floor_sets() {
        let band = 1e-3f64;
        let (floor_lo, floor_hi) = (1e-4f64, 0.05f64);
        let cfg_lo = CensusConfig {
            abs_floor: floor_lo,
            ..Default::default()
        };
        let cfg_hi = CensusConfig {
            abs_floor: floor_hi,
            ..Default::default()
        };
        // Measured fields IDENTICAL on both sides; the verdict differs
        // only where the floor classifies differently:
        //  K1 e=0.2: switch at BOTH floors (replicated).
        //  K2 e=1e-3: switch at lo, no-switch at hi — after the
        //    override re-derivation it sits in BOTH sets (replicated;
        //    this is exactly the row the hi-floor sweep wrongly hid).
        //  K3 e=3.0: switch at BOTH floors (replicated — above 0.05 too).
        //  K4 e=0.5: base-only row — present-inert base.
        let measured = [
            (1u32, 0.2f64, 1e-5f64, 1e-4f64),
            (2u32, 1e-3, 1e-6, 1e-5),
            (3u32, 3.0, 1e-4, 1e-3),
        ];
        let k4 = (4u32, 0.5f64, 1e-5, 1e-4);
        // Chat-only measured site (present-inert chat).
        let k5 = (5u32, 2.0f64, 1e-4, 1e-3);
        let classify = |e: f64, mean: f64, max: f64, floor: f64| {
            if e >= floor && e >= 28.0 * mean && e > max {
                CensusVerdict::SwitchFound
            } else {
                CensusVerdict::NoSwitch
            }
        };
        let rows = |floor: f64, extra: Option<(u32, f64, f64, f64)>| {
            let mut v: Vec<CensusRow> = measured
                .iter()
                .map(|&(c, e, mean, max)| {
                    row_band(4, c, classify(e, mean, max, floor), e, mean, max)
                })
                .collect();
            if let Some((c, e, mean, max)) = extra {
                v.push(row_band(4, c, classify(e, mean, max, floor), e, mean, max));
            }
            v
        };
        let base = mint_rows(&[1u8; 32], &cfg_lo, &rows(floor_lo, Some(k4)));
        let chat = mint_rows(&[2u8; 32], &cfg_hi, &rows(floor_hi, Some(k5)));
        // Control: the SAME pair minted at the common low floor.
        let chat_lo = mint_rows(&[2u8; 32], &cfg_lo, &rows(floor_lo, Some(k5)));

        // Strict refuses the mixed-floor pair.
        assert!(access_check(&base, &chat, band).is_err());

        // The override read at the low floor recovers the control read.
        let rep_ov = access_check_floor_override(&base, &chat, band, floor_lo)
            .expect("pin passes on rule-consistent rows");
        let rep_ctl = access_check(&base, &chat_lo, band).expect("control pair");
        assert_eq!(rep_ov.switches_base, rep_ctl.switches_base);
        assert_eq!(rep_ov.switches_chat, rep_ctl.switches_chat);
        assert_eq!(rep_ov.replicated, rep_ctl.replicated);
        assert_eq!(rep_ov.present_inert_base, rep_ctl.present_inert_base);
        assert_eq!(rep_ov.present_inert_chat, rep_ctl.present_inert_chat);
        assert_eq!(rep_ov.noise_marginal, rep_ctl.noise_marginal);
        // The exact counts this fixture encodes: K1+K2+K3 shared at the
        // common floor (K2 RECOVERED from chat's hi-floor no-switch),
        // K4 base-only, K5 chat-only.
        assert_eq!(rep_ov.replicated, 3);
        assert_eq!(rep_ov.present_inert_base, 1); // K4
        assert_eq!(rep_ov.present_inert_chat, 1); // K5
        assert_eq!(rep_ov.noise_marginal, 0);
        // Disclosure fields carry the story.
        assert_eq!(rep_ov.floor_override, Some(floor_lo));
        assert_eq!(rep_ov.stored_floor_base, floor_lo);
        assert_eq!(rep_ov.stored_floor_chat, floor_hi);
        // And the strict control read reports no override.
        assert_eq!(rep_ctl.floor_override, None);
    }

    /// The override's honesty gates: (a) a row whose stored verdict
    /// contradicts its stored fields at the stored floor refuses (the
    /// pin — hand-minted inconsistency or a codec change);
    /// (b) scale/band/seed divergence still refuses (the floor is the
    /// ONLY override-able axis); (c) a non-positive floor refuses.
    #[test]
    fn floor_override_refuses_pin_failures_and_non_floor_drift() {
        let band = 1e-3f64;
        let cfg_lo = CensusConfig {
            abs_floor: 1e-4,
            ..Default::default()
        };
        let cfg_hi = CensusConfig {
            abs_floor: 0.05,
            ..Default::default()
        };
        // (a) The pin: chat's stored verdict says SwitchFound but its
        // fields classify NoSwitch at ANY floor ≥ 1e-4 (e below floor,
        // e below ratio·mean).
        let bad_chat = mint_rows(
            &[2u8; 32],
            &cfg_hi,
            &[row_band(2, 5, CensusVerdict::SwitchFound, 1e-5, 1e-6, 1e-6)],
        );
        let plain = mint_rows(
            &[1u8; 32],
            &cfg_lo,
            &[row_band(2, 5, CensusVerdict::SwitchFound, 1.0, 1e-6, 1e-6)],
        );
        let err = access_check_floor_override(&plain, &bad_chat, band, 1e-4)
            .expect_err("pin must refuse an inconsistent row");
        assert!(format!("{err:#}").contains("does not re-derive"));

        // (b) Non-floor drift: a different seed refuses under the
        // override too.
        let mut cfg_seed = cfg_hi;
        cfg_seed.seed = cfg_seed.seed.wrapping_add(1);
        let seed_chat = mint_rows(
            &[2u8; 32],
            &cfg_seed,
            &[row_band(2, 5, CensusVerdict::SwitchFound, 1.0, 1e-6, 1e-6)],
        );
        assert!(
            access_check_floor_override(&plain, &seed_chat, band, 1e-4).is_err(),
            "seed divergence must refuse even under floor-override"
        );

        // (c) A non-positive override floor refuses before parsing.
        let good_chat = mint_rows(
            &[2u8; 32],
            &cfg_hi,
            &[row_band(2, 5, CensusVerdict::SwitchFound, 1.0, 1e-6, 1e-6)],
        );
        assert!(access_check_floor_override(&plain, &good_chat, band, 0.0).is_err());
        // (d) The happy path through these same bytes: consistent rows
        // at the high floor + the override at 1e-4 recovers the switch.
        let rep = access_check_floor_override(&plain, &good_chat, band, 1e-4)
            .expect("consistent rows pass the pin");
        assert_eq!(rep.replicated, 1);
    }

    /// The T4 report's golden arithmetic (issue 1250): a 2-layer,
    /// 10-col table with hand-placed switches — Leg 1's Kth-switch
    /// sweep position, the decile cut, and the Wilson LCL read from
    /// closed-form expectations. Screen scores place ALL of layer 1
    /// above ALL of layer 0, so the sweep order is L1's cols (desc) at
    /// positions 0..10 then L0's — natural indices 10+c and c.
    #[cfg(feature = "readout_screen")]
    #[test]
    fn t4_report_golden_arithmetic() {
        use crate::neuron_census::t4_report;
        let cfg = CensusConfig::default();
        let layers = vec![
            CensusLayer {
                layer: 0,
                neurons: 10,
            },
            CensusLayer {
                layer: 1,
                neurons: 10,
            },
        ];
        let screen = fixture_screen(&layers, |l, c| {
            // L1: 0.50..0.59 descending by col (c=9 highest 0.59? no —
            // col-ascending scores ascending, so col 0 carries the top
            // score); L0: 0.10..0.19 the same shape.
            0.10 + (if l == 1 { 0.40 } else { 0.0 }) + (9 - c) as f32 * 0.01
        });
        // Sweep order: L1 first (all scores above L0's), cols by score
        // desc = col 0,1,2,...,9 → naturals 10..19, then L0 cols 0..9.
        // Switches: L1 c0 (natural 10, sweep pos 0), L1 c5 (natural 15,
        // pos 5), L0 c3 (natural 3, pos 10+3 = 13). The 3rd switch
        // (K=3, the artifact's own switch count as the unordered
        // baseline) sits at sweep position 13 → passes = 14.
        let rows = vec![
            row(1, 0, CensusVerdict::SwitchFound, 1.0),
            row(1, 5, CensusVerdict::SwitchFound, 1.0),
            row(0, 3, CensusVerdict::SwitchFound, 1.0),
        ];
        let artifact = mint_rows(&[7u8; 32], &cfg, &rows);
        let (leg1, leg2) = t4_report(&artifact, &screen, &layers, 3, 20).expect("golden t4 report");
        assert_eq!(
            leg1,
            Some(14),
            "the 3rd switch lands at sweep position 13 → 14 passes"
        );
        assert_eq!(leg2.population, 20);
        assert_eq!(
            leg2.top_decile_n, 2,
            "the top decile of 20 = the 2 best-scored cols"
        );
        // Top-2 by score: L1 c0 (0.59) and L1 c1 (0.58) — one switch
        // among them (c0).
        assert_eq!(leg2.top_decile_switches, 1);
        assert!((leg2.top_decile_rate - 0.5).abs() < 1e-12);
        assert!((leg2.overall_rate - 3.0 / 20.0).abs() < 1e-12);
        assert!(
            (leg2.ratio - 10.0 / 3.0).abs() < 1e-9,
            "0.5 / 0.15 = 3.333…"
        );
        // Wilson LCL on 1/2 successes at n=2: center = (1 + z²/2)/(2 + z²),
        // half = z·√(p(1-p)/n² + z²/4)/(2 + z²); z = 1.959964.
        let z = 1.959_964_f64;
        let n = 2.0;
        let p = 1.0;
        let center = (p + z * z / 2.0) / (n + z * z);
        let half = z * (p * (n - p) / n / n + z * z / 4.0).sqrt() / (n + z * z);
        let expected_lcl = (center - half) / (3.0 / 20.0);
        assert!((leg2.lcl95_ratio - expected_lcl).abs() < 1e-9);
    }

    /// The T3 canary through the REAL scorer helpers (issue 1241): the
    /// census's winning arm passes the two-sided battery; the battery's
    /// own direction-random decoy planted AS the chosen fails at the
    /// same margin (the tie law — deterministic, not probabilistic).
    #[test]
    fn t3_decoy_canary_gate() {
        let r = t3_decoy_receipt().expect("T3 fixture gate");
        assert!(r.chosen_passed, "the winning arm must clear its decoys");
        assert!(r.canary_failed, "the decoy-as-chosen must FAIL the battery");
        assert!(
            r.separation >= r.margin,
            "separation below the pinned margin"
        );
        // The direction arm must actually race (the fixture's direction
        // claim is ~5×, not 1000× — a dead direction arm would make the
        // gate vacuous).
        assert!(r.direction_best > 0.0, "direction arm produced no signal");
        assert!(r.site_best < r.chosen, "site arm beat the chosen");
    }
}
