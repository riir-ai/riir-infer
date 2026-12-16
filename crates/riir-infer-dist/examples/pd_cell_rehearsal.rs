//! `pd_cell_rehearsal` — the Issue-1327 PD-topology cell's hermetic
//! rehearsal (the booking instrument's wiring validation). The FULL
//! driver runs over the synthetic Bonsai-2 fixture on loopback: the pin
//! legs, arms (a)/(c)/(d) at the offered rate, the goodput sweeps, the
//! in-process G1 identity, and the four-bar verdict.
//!
//! ```text
//! cargo run -p riir-infer-dist --example pd_cell_rehearsal -- [flags]
//! ```
//!
//! This validates the INSTRUMENT (the driver's code paths, the census,
//! the sweep, the verdict). It is a wiring gate, never a timing row —
//! the rehearsal's numbers are synthetic-fixture noise. The real cell
//! runs the `pd_topology_cell` bin's roles on the exclusive window.

use std::io::Write;
use std::time::Duration;

use riir_infer_dist::multi::MultiRequest;
use riir_infer_dist::pd_cell::{ColocatedRecord, PhaseSplitOpts};
use riir_infer_dist::pd_driver::{
    self, ArmParams, ArmSample, ClassShape, CpuPlant, REHEARSAL_D, REHEARSAL_P, StagePlant,
    StageRole, adjudicate, run_arm_phase_split, run_arm_replicas, run_arm_wire, solo_legs,
    sweep_goodput,
};
use riir_infer_dist::runner::HeadOptions;
use riir_infer_dist::stage::TernaryCpuStage;

#[path = "../../../tests/common/synth_bonsai2.rs"]
mod synth;

struct Args {
    ctx: usize,
    slots: usize,
    rate: f64,
    horizon: usize,
    seed: u64,
    rounds: usize,
    lo: f64,
    hi: f64,
    busy_ms: u64,
    chunk: usize,
    min_batched: usize,
    handoff_chunk_bytes: usize,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            ctx: 2048, // the fixture's position capacity
            slots: 4,
            rate: 50.0,
            horizon: 4,
            seed: 1327,
            rounds: 3,
            lo: 5.0,
            hi: 200.0,
            busy_ms: 1,
            chunk: 16,
            min_batched: 2,
            handoff_chunk_bytes: 64 << 10,
        }
    }
}

fn main() -> std::process::ExitCode {
    let mut a = Args::default();
    let pos: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let val = |pos: &Vec<String>, i: &mut usize, flag: &str| -> Result<String, String> {
        *i += 1;
        pos.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag}: missing value"))
    };
    let res = (|| -> Result<(), String> {
        while i < pos.len() {
            let flag = pos[i].clone();
            match flag.as_str() {
                "--ctx" => {
                    a.ctx = val(&pos, &mut i, "--ctx")?
                        .parse()
                        .map_err(|e| format!("--ctx: {e}"))?
                }
                "--slots" => {
                    a.slots = val(&pos, &mut i, "--slots")?
                        .parse()
                        .map_err(|e| format!("--slots: {e}"))?
                }
                "--rate" => {
                    a.rate = val(&pos, &mut i, "--rate")?
                        .parse()
                        .map_err(|e| format!("--rate: {e}"))?
                }
                "--horizon" => {
                    a.horizon = val(&pos, &mut i, "--horizon")?
                        .parse()
                        .map_err(|e| format!("--horizon: {e}"))?
                }
                "--seed" => {
                    a.seed = val(&pos, &mut i, "--seed")?
                        .parse()
                        .map_err(|e| format!("--seed: {e}"))?
                }
                "--rounds" => {
                    a.rounds = val(&pos, &mut i, "--rounds")?
                        .parse()
                        .map_err(|e| format!("--rounds: {e}"))?
                }
                "--lo" => {
                    a.lo = val(&pos, &mut i, "--lo")?
                        .parse()
                        .map_err(|e| format!("--lo: {e}"))?
                }
                "--hi" => {
                    a.hi = val(&pos, &mut i, "--hi")?
                        .parse()
                        .map_err(|e| format!("--hi: {e}"))?
                }
                "--busy-ms" => {
                    a.busy_ms = val(&pos, &mut i, "--busy-ms")?
                        .parse()
                        .map_err(|e| format!("--busy-ms: {e}"))?
                }
                other => return Err(format!("unknown flag {other}")),
            }
            i += 1;
        }
        run(&a)
    })();
    match res {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("pd_cell_rehearsal: {e}");
            std::process::ExitCode::FAILURE
        }
    }
}

fn run(a: &Args) -> Result<(), String> {
    let bytes = synth::build_gguf(
        &synth::synth_metadata(false),
        &synth::synth_tensors_bonsai2(),
    );
    // pid-scoped scratch (the shared-temp-path law).
    let dir = std::env::temp_dir().join(format!("pd-rehearsal-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| format!("tmp dir: {e}"))?;
    let path = dir.join("rehearsal.gguf");
    std::fs::write(&path, &bytes).map_err(|e| format!("tmp write: {e}"))?;
    let plant = CpuPlant::load(&path, a.ctx)?;
    let _ = std::fs::remove_dir_all(&dir);
    let shapes = (REHEARSAL_P, REHEARSAL_D);
    let opts = HeadOptions {
        prefill_chunk: a.chunk,
        min_batched: a.min_batched,
        ..HeadOptions::default()
    };
    let ps = PhaseSplitOpts {
        handoff_chunk_bytes: a.handoff_chunk_bytes,
    };
    let stdout = std::io::stdout();
    let mut w = stdout.lock();

    // The pins FIRST (pre-registration order).
    let solo = solo_legs::<TernaryCpuStage>(&plant, shapes, opts)
        .map_err(|e| format!("solo legs: {e}"))?;
    let slos = solo.slos();
    writeln!(
        w,
        "pin D TPOT {} ms / D TTFT {} ms (league rows; pd_driver docs)",
        slos.d.max_tpot.as_millis(),
        slos.d.max_ttft.as_millis(),
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "pin P TTFT {} ms = solo {:.1?} x {:.2} (in-window, pre-sweep)",
        slos.p.max_ttft.as_millis(),
        solo.p_ttft,
        pd_driver::P_TTFT_HEADROOM,
    )
    .map_err(|e| e.to_string())?;

    // The arms at the offered rate.
    let mut params = ArmParams::new(a.rate, a.horizon, a.seed, shapes);
    params.opts = opts;
    params.busy = Duration::from_millis(a.busy_ms);
    params.note = "offered-rate run".into();
    let arm_a =
        run_arm_wire::<TernaryCpuStage, _>(&plant, &params).map_err(|e| format!("arm a: {e}"))?;
    let arm_c = run_arm_phase_split::<TernaryCpuStage, _>(&plant, a.slots, ps, &params)
        .map_err(|e| format!("arm c: {e}"))?;
    let arm_d = run_arm_replicas::<TernaryCpuStage, _>(&plant, &params)
        .map_err(|e| format!("arm d: {e}"))?;

    // G1 in-process: each phase-split composed stream vs the fresh solo
    // oracle of its own request.
    let g1 = phase_g1_identity(&plant, &arm_c, shapes, opts);

    // The G2 leg: ONE D request through the phase-split ALONE (a P-weight
    // of 0 keeps the mixed sampler off) — its TPOT vs the solo decode
    // TPOT isolates the handoff's decode-side cost from round-robin
    // interference. The mixed-load G2 row stays the real cell's read.
    let g2 = g2_phase_leg(&plant, shapes, a, opts, ps);

    // The sweeps.
    let (gp_c, cells_c) = sweep_goodput(
        |rate| {
            let mut pr = params.clone();
            pr.rate = rate;
            pr.note = "arm (c) sweep".into();
            run_arm_phase_split::<TernaryCpuStage, _>(&plant, a.slots, ps, &pr)
        },
        shapes,
        slos,
        a.lo,
        a.hi,
        a.rounds,
    )
    .map_err(|e| format!("sweep c: {e}"))?;
    let (gp_d, cells_d) = sweep_goodput(
        |rate| {
            let mut pr = params.clone();
            pr.rate = rate;
            pr.note = "arm (d) sweep".into();
            run_arm_replicas::<TernaryCpuStage, _>(&plant, &pr)
        },
        shapes,
        slos,
        a.lo,
        a.hi,
        a.rounds,
    )
    .map_err(|e| format!("sweep d: {e}"))?;

    let (ca, cc, cd) = (
        arm_a.census(shapes, slos),
        arm_c.census(shapes, slos),
        arm_d.census(shapes, slos),
    );
    writeln!(
        w,
        "arm (a): {} records, attain {}/{} — {}",
        arm_a.records.len(),
        ca.met,
        ca.total,
        arm_a.note
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "arm (c): {} records, attain {}/{} — {}",
        arm_c.records.len(),
        cc.met,
        cc.total,
        arm_c.note
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "arm (d): {} records, attain {}/{} — {}",
        arm_d.records.len(),
        cd.met,
        cd.total,
        arm_d.note
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "sweep (c): goodput {gp_c:.4} req/s over {} cells",
        cells_c.len()
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "sweep (d): goodput {gp_d:.4} req/s over {} cells",
        cells_d.len()
    )
    .map_err(|e| e.to_string())?;
    writeln!(w, "G2 leg (D-only through the phase-split): TPOT {:.1?} vs solo {:.1?} = {:.3}x (import wall {:.1?})", g2.0, solo.d_tpot, g2.0.as_secs_f64() / solo.d_tpot.as_secs_f64(), g2.1).map_err(|e| e.to_string())?;
    let arms = pd_driver::CellSamples {
        a: &arm_a,
        c: &arm_c,
        d: &arm_d,
    };
    for row in adjudicate(solo, arms, Some(gp_c), Some(gp_d), Some(g1), shapes) {
        writeln!(w, "{row}").map_err(|e| e.to_string())?;
    }
    writeln!(w, "rehearsal: wiring valid — the bar rows above are the REAL cell's pre-registered adjudication read against synthetic-fixture noise, never a timing claim").map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

/// The D-only phase-split leg (the G2 instrument): a P weight of 0 keeps
/// the mixed sampler off; horizon 1 = one stream, no round-robin company.
fn g2_phase_leg(
    plant: &CpuPlant,
    shapes: (ClassShape, ClassShape),
    a: &Args,
    opts: HeadOptions,
    ps: PhaseSplitOpts,
) -> (Duration, Duration) {
    // A never-drawn dummy class (weight 0) keeps the shapes distinct for
    // the census while only D requests arrive.
    let d_only: (ClassShape, ClassShape) = (ClassShape::new(1, 1, 0), shapes.1);
    let mut g2p = ArmParams::new(a.rate, 1, a.seed ^ 0x621, d_only);
    g2p.opts = opts;
    g2p.busy = Duration::from_millis(a.busy_ms);
    let sample = run_arm_phase_split::<TernaryCpuStage, _>(plant, 1, ps, &g2p).expect("g2 leg run");
    let rec = sample.records.first().expect("one D record");
    let import = sample
        .import_walls
        .first()
        .map(|(_, w)| *w)
        .unwrap_or(Duration::ZERO);
    (rec.tpot.expect("D leg carries a TPOT"), import)
}

/// The in-process G1: every phase-split composed stream must be
/// token-identical to the fresh solo run of its own request. A divergence
/// is a handoff bug, never a perf result (the pre-registered pin's law).
fn phase_g1_identity(
    plant: &CpuPlant,
    arm_c: &ArmSample,
    shapes: (ClassShape, ClassShape),
    opts: HeadOptions,
) -> bool {
    if arm_c.decode_tokens.is_empty() || arm_c.emitted.is_empty() {
        return false;
    }
    for (seq, toks) in &arm_c.decode_tokens {
        let Some(req) = arm_c.emitted.get(*seq) else {
            return false;
        };
        let oracle = solo_one(plant, req, shapes, opts);
        let Some(oracle) = oracle else { return false };
        if &oracle.generated != toks {
            eprintln!(
                "G1 DIVERGENCE at seq {seq}: phase {:?} vs oracle {:?}",
                toks, oracle.generated,
            );
            return false;
        }
    }
    true
}

fn solo_one(
    plant: &CpuPlant,
    req: &MultiRequest,
    _shapes: (ClassShape, ClassShape),
    opts: HeadOptions,
) -> Option<ColocatedRecord> {
    let stage = plant.build(StageRole::Full).ok()?;
    let mut stages = [stage];
    let mut refs: Vec<&mut TernaryCpuStage> = stages.iter_mut().collect();
    let mut recs =
        riir_infer_dist::pd_cell::run_colocated_multi(&mut refs, std::slice::from_ref(req), opts)
            .ok()?;
    recs.pop()
}
