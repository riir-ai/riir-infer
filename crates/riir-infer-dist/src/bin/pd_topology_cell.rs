//! `pd_topology_cell` — the Issue-1327 PD-topology cell's booking
//! instrument. Drives the four pre-registered arms over the PD harness
//! (`pd_cell`) and prints the bar verdict.
//!
//! ```text
//! # the hermetic rehearsal (synthetic fixture, loopback, ~seconds):
//! cargo run -p riir-infer-dist --bin pd_topology_cell -- rehearsal
//!
//! # the real 2-box cell (the exclusive window's recipe):
//! #   bmo (decode host, whole-model stage, 6 slots):
//! RIIR_DIST_KEY=<64hex> pd_topology_cell decode --model B.gguf --ctx 33792 \
//!     --slots 6 --listen 192.168.10.2:7624
//! #   amo (prefill role, whole-model stage, arrival-driven M/D/1):
//! RIIR_DIST_KEY=<64hex> pd_topology_cell prefill --model B.gguf --ctx 33792 \
//!     --connect 192.168.10.2:7624 --rate 0.05 --horizon 8 --seed 1327
//! #   arm (a)/(d) heads + the arm-(b) reference drive the same bin's head
//! #   role against its own tail role (loopback pair = colocated; the
//! #   remote tail = the layer-split reference); `solo` prints the pin
//! #   legs; `verdict` joins the records and reads G1-G4.
//! ```
//!
//! The SLO pins are PRE-REGISTERED in `pd_driver` as headroom
//! factors over the `solo` legs measured in the same window BEFORE the
//! sweep — never picked post-hoc.

use std::io::{BufRead, Write};
use std::process::ExitCode;
use std::time::Duration;

use riir_infer_core::multi_host::LayerRange;
use riir_infer_dist::multi::{
    Admission, AdmissionSource, MultiRequest, run_head_multi_admit, run_tail_multi,
};
use riir_infer_dist::pd_cell::{PhaseSplitOpts, PoissonArrivals, StreamRecord, run_phase_prefill};
use riir_infer_dist::pd_driver::{
    self, ClassShape, CpuPlant, REAL_D, REAL_P, SoloLegs, StagePlant, StageRole, lines, solo_legs,
};
use riir_infer_dist::runner::HeadOptions;
use riir_infer_dist::spec_fill::SpecStage;
use riir_infer_dist::stage::{StageCompute, TernaryCpuStage, stage_scope};
use riir_infer_dist::transport::{Direction, FrameKind, PeerKey, TcpTransport, Transport};

const BIN: &str = "pd_topology_cell";

struct Args {
    cmd: String,
    model: Option<String>,
    backend: String,
    ctx: usize,
    split: Option<u32>,
    slots: usize,
    rate: f64,
    horizon: usize,
    seed: u64,
    rounds: usize,
    lo: f64,
    hi: f64,
    busy_ms: u64,
    pp: ClassShape,
    dd: ClassShape,
    chunk: usize,
    min_batched: usize,
    handoff_chunk_bytes: usize,
    listen: Option<String>,
    connect: Option<String>,
    profile_batch: bool,
    goodput_c: Option<f64>,
    goodput_d: Option<f64>,
    g1: Option<bool>,
    arm_a: Option<String>,
    solo_decode: Option<String>,
    replica: bool,
    share: (usize, usize),
}

impl Default for Args {
    fn default() -> Self {
        Self {
            cmd: String::new(),
            model: None,
            backend: "cpu".into(),
            ctx: 33792, // pp32k-class prompt + tail
            split: None,
            slots: 4,
            rate: 0.1,
            horizon: 4,
            seed: 1327,
            rounds: 4,
            lo: 0.02,
            hi: 1.0,
            busy_ms: 1,
            pp: REAL_P,
            dd: REAL_D,
            chunk: 512,
            min_batched: 64,
            handoff_chunk_bytes: riir_infer_dist::pd_cell::HANDOFF_CHUNK_BYTES,
            listen: None,
            connect: None,
            profile_batch: false,
            goodput_c: None,
            goodput_d: None,
            g1: None,
            arm_a: None,
            solo_decode: None,
            replica: false,
            share: (0, 1),
        }
    }
}

fn usage() -> String {
    format!(
        "{BIN} <command> [flags]\n\
         commands:\n\
         \x20 solo                 the reference legs (the P-class TTFT pin source + the G2 floor)\n\
         \x20 head                 the wire head (arms a/b/d): --connect ADDR, arrival-driven\n\
         \x20 tail                 the wire tail: --listen ADDR, --slots N --split K\n\
         \x20 prefill              the phase-split prefill role: --connect ADDR, arrival-driven\n\
         \x20 decode               the phase-split decode host: --listen ADDR, --slots N\n\
         \x20 verdict              join PD1 records from stdin and read the bars\n\
         (the hermetic rehearsal is the pd_cell_rehearsal EXAMPLE — the synth\n\
         \x20 fixture is dev-deps-only, so it cannot ride this bin)\n\
         flags: --model PATH (or BONSAI_PQ2_0_GGUF) --backend cpu|gpu --ctx N --split K --slots N --rate R\n\
         \x20 --share I/N (prefill: serve only replica I's requests of the system trace)\n\
         \x20 --horizon N --seed N --rounds N --lo R --hi R --busy-ms MS\n\
         \x20 --pp-len N --pp-new N --dd-len N --dd-new N --pp-weight W --dd-weight W\n\
         \x20 (the class shapes; weight 0 keeps a class out of the mix — the G2 leg's D-only posture)\n\
         \x20 --prefill-chunk N --min-batched N --handoff-chunk-bytes N\n\
         \x20 --profile-batch (decode-batch-curve leg: all arrivals at t0)\n\
         \x20 verdict: --goodput-c R --goodput-d R (the sweep's numbers) --g1 pass|fail --arm-a FILE --replica"
    )
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = std::env::args().skip(1);
    a.cmd = it.next().ok_or_else(usage)?;
    let pos: Vec<String> = it.collect();
    let mut i = 0;
    while i < pos.len() {
        let flag = pos[i].clone();
        let val = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            pos.get(*i)
                .cloned()
                .ok_or_else(|| format!("{flag}: missing value"))
        };
        match flag.as_str() {
            "--model" => a.model = Some(val(&mut i)?),
            "--backend" => a.backend = val(&mut i)?,
            "--ctx" => a.ctx = val(&mut i)?.parse().map_err(|e| format!("--ctx: {e}"))?,
            "--split" => a.split = Some(val(&mut i)?.parse().map_err(|e| format!("--split: {e}"))?),
            "--slots" => a.slots = val(&mut i)?.parse().map_err(|e| format!("--slots: {e}"))?,
            "--rate" => a.rate = val(&mut i)?.parse().map_err(|e| format!("--rate: {e}"))?,
            "--share" => {
                let v: String = val(&mut i)?;
                let (index, of) = v
                    .split_once('/')
                    .and_then(|(i, n)| Some((i.parse().ok()?, n.parse().ok()?)))
                    .filter(|(i, n): &(usize, usize)| i < n)
                    .ok_or_else(|| format!("--share {v}: expected I/N with I < N"))?;
                a.share = (index, of);
            }
            "--horizon" => {
                a.horizon = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--horizon: {e}"))?
            }
            "--seed" => a.seed = val(&mut i)?.parse().map_err(|e| format!("--seed: {e}"))?,
            "--rounds" => a.rounds = val(&mut i)?.parse().map_err(|e| format!("--rounds: {e}"))?,
            "--lo" => a.lo = val(&mut i)?.parse().map_err(|e| format!("--lo: {e}"))?,
            "--hi" => a.hi = val(&mut i)?.parse().map_err(|e| format!("--hi: {e}"))?,
            "--busy-ms" => {
                a.busy_ms = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--busy-ms: {e}"))?
            }
            "--pp-len" => {
                a.pp.prompt_len = val(&mut i)?.parse().map_err(|e| format!("--pp-len: {e}"))?
            }
            "--pp-new" => {
                a.pp.max_new = val(&mut i)?.parse().map_err(|e| format!("--pp-new: {e}"))?
            }
            "--dd-len" => {
                a.dd.prompt_len = val(&mut i)?.parse().map_err(|e| format!("--dd-len: {e}"))?
            }
            "--dd-new" => {
                a.dd.max_new = val(&mut i)?.parse().map_err(|e| format!("--dd-new: {e}"))?
            }
            "--pp-weight" => {
                a.pp.weight = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--pp-weight: {e}"))?
            }
            "--dd-weight" => {
                a.dd.weight = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--dd-weight: {e}"))?
            }
            "--prefill-chunk" => {
                a.chunk = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--prefill-chunk: {e}"))?
            }
            "--min-batched" => {
                a.min_batched = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--min-batched: {e}"))?
            }
            "--handoff-chunk-bytes" => {
                a.handoff_chunk_bytes = val(&mut i)?
                    .parse()
                    .map_err(|e| format!("--handoff-chunk-bytes: {e}"))?
            }
            "--listen" => a.listen = Some(val(&mut i)?),
            "--connect" => a.connect = Some(val(&mut i)?),
            "--profile-batch" => a.profile_batch = true,
            "--goodput-c" => {
                let v = val(&mut i)?;
                a.goodput_c = Some(v.parse().map_err(|e| format!("--goodput-c: {e}"))?);
            }
            "--goodput-d" => {
                let v = val(&mut i)?;
                a.goodput_d = Some(v.parse().map_err(|e| format!("--goodput-d: {e}"))?);
            }
            "--arm-a" => a.arm_a = Some(val(&mut i)?),
            "--solo-decode" => a.solo_decode = Some(val(&mut i)?),
            "--replica" => a.replica = true,
            "--g1" => {
                let v = val(&mut i)?;
                a.g1 = Some(v == "pass");
            }
            other => return Err(format!("unknown flag {other}\n\n{}", usage())),
        }
        i += 1;
    }
    Ok(a)
}

fn model_path(a: &Args) -> Result<String, String> {
    a.model
        .clone()
        .or_else(|| std::env::var("BONSAI_PQ2_0_GGUF").ok())
        .ok_or_else(|| "--model PATH or BONSAI_PQ2_0_GGUF required".into())
}

fn wire_key() -> Result<[u8; 32], String> {
    let hex = std::env::var("RIIR_DIST_KEY").map_err(|_| "RIIR_DIST_KEY (64 hex) not set")?;
    let b = (0..32)
        .map(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)
                .map_err(|e| format!("RIIR_DIST_KEY: {e}"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(b.try_into().expect("32 bytes"))
}

fn opts_of(a: &Args) -> HeadOptions {
    HeadOptions {
        prefill_chunk: a.chunk,
        min_batched: a.min_batched,
        ..HeadOptions::default()
    }
}

fn shapes_of(a: &Args) -> (ClassShape, ClassShape) {
    (a.pp, a.dd)
}

fn main() -> ExitCode {
    let a = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    };
    let r = match a.cmd.as_str() {
        "solo" | "head" | "tail" | "prefill" | "decode" => match a.backend.as_str() {
            "cpu" => run_role::<TernaryCpuStage, _>(&a, |p| p),
            #[cfg(feature = "gpu")]
            "gpu" => run_role::<riir_infer_dist::stage_gpu::TernaryGpuStage, _>(
                &a,
                pd_driver::GpuPlant::new,
            ),
            other => Err(format!(
                "--backend {other}: unknown or not compiled in (gpu needs --features gpu)"
            )),
        },
        "verdict" => cmd_verdict(&a),
        other => Err(format!("unknown command {other}\n\n{}", usage())),
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{BIN}: {e}");
            ExitCode::FAILURE
        }
    }
}

// ── the role commands ───────────────────────────────────────────────────

/// Load once, holding only the layers the role runs, then dispatch.
fn run_role<S, P>(a: &Args, plant_of: impl FnOnce(CpuPlant) -> P) -> Result<(), String>
where
    S: StageCompute + SpecStage,
    P: StagePlant<S>,
{
    let path = model_path(a)?;
    let cpu = CpuPlant::load_scoped(path.as_ref(), a.ctx, |c| {
        let n = c.n_layer as u32;
        match (a.cmd.as_str(), a.split) {
            ("head", Some(k)) => stage_scope(LayerRange::new(0, k), n),
            ("tail", Some(k)) => stage_scope(LayerRange::new(k, n), n),
            _ => stage_scope(LayerRange::full(n), n),
        }
    })?;
    let plant = plant_of(cpu);
    match a.cmd.as_str() {
        "solo" => cmd_solo(a, &plant),
        "head" => cmd_head(a, &plant),
        "tail" => cmd_tail(a, &plant),
        "prefill" => cmd_prefill(a, &plant),
        _ => cmd_decode(a, &plant),
    }
}

fn cmd_solo<S: StageCompute>(a: &Args, plant: &impl StagePlant<S>) -> Result<(), String> {
    let solo =
        solo_legs::<S>(plant, shapes_of(a), opts_of(a)).map_err(|e| format!("solo legs: {e}"))?;
    let mut w = std::io::stdout().lock();
    lines::write_solo(&mut w, solo.p_ttft, solo.d_ttft, solo.d_tpot).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_tail<S: StageCompute>(a: &Args, plant: &impl StagePlant<S>) -> Result<(), String> {
    let key = wire_key()?;
    let addr = a
        .listen
        .as_ref()
        .ok_or("--listen ADDR required for the tail")?;
    let split = a
        .split
        .ok_or("--split K required for the tail (the head range is [0,K))")?;
    let n = plant.n_layer();
    let mut stages: Vec<S> = (0..a.slots)
        .map(|_| plant.build_range(LayerRange::new(split, n)))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("tail stage: {e}"))?;
    let listener = std::net::TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!(
        "[{BIN}] tail: {} slots, layers [{split},{n}) listening on {addr}",
        a.slots
    );
    let (sock, peer) = listener.accept().map_err(|e| format!("accept: {e}"))?;
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Upstream)
        .map_err(|e| format!("link: {e}"))?;
    let mut refs: Vec<&mut dyn StageCompute> = stages
        .iter_mut()
        .map(|s| s as &mut dyn StageCompute)
        .collect();
    let served =
        run_tail_multi(&mut refs, &mut link, |_, _, _| {}).map_err(|e| format!("tail run: {e}"))?;
    eprintln!("[{BIN}] tail: served {served} streams for {peer}");
    Ok(())
}

fn cmd_head<S: StageCompute>(a: &Args, plant: &impl StagePlant<S>) -> Result<(), String> {
    let key = wire_key()?;
    let addr = a
        .connect
        .as_ref()
        .ok_or("--connect ADDR required for the head")?;
    let split = a
        .split
        .ok_or("--split K required for the head (the tail range is [K,N))")?;
    let range = LayerRange::new(0, split);
    let shapes = shapes_of(a);
    let opts = opts_of(a);
    let busy = Duration::from_millis(a.busy_ms);
    let vocab = plant.vocab();
    let mut arrivals = PoissonArrivals::new(
        a.seed,
        a.rate,
        pd_driver::workload_spec(a.seed, vocab, shapes),
        a.horizon,
        busy,
    );
    let sock = std::net::TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Downstream)
        .map_err(|e| format!("link: {e}"))?;
    let mut pool: Vec<S> = vec![
        plant
            .build_range(range)
            .map_err(|e| format!("head stage: {e}"))?,
    ];
    let mut factory = |_seq: usize| plant.build_range(range);
    let reports =
        run_head_multi_admit(&mut pool, &mut link, &[], &mut arrivals, &mut factory, opts)
            .map_err(|e| format!("head run: {e}"))?;
    let stdout = std::io::stdout();
    let mut w = stdout.lock();
    for (seq, req) in arrivals.emitted_requests.iter().enumerate() {
        lines::write_request(&mut w, seq, req, shapes).map_err(|e| e.to_string())?;
    }
    for (seq, wait) in arrivals.queue_waits.iter().enumerate() {
        lines::write_queue(&mut w, seq, *wait).map_err(|e| e.to_string())?;
    }
    for (seq, rep) in reports.iter().enumerate() {
        let n = rep.generated.len();
        let tpot = match n {
            0 | 1 => None,
            n => Some(rep.decode / (n as u32 - 1)),
        };
        lines::write_head(&mut w, seq, rep.prefill, tpot, n).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}

fn cmd_prefill<S: StageCompute + SpecStage>(
    a: &Args,
    plant: &impl StagePlant<S>,
) -> Result<(), String> {
    let key = wire_key()?;
    let addr = a
        .connect
        .as_ref()
        .ok_or("--connect ADDR required for the prefill role")?;
    let shapes = shapes_of(a);
    let opts = opts_of(a);
    let busy = Duration::from_millis(a.busy_ms);
    let vocab = plant.vocab();
    let mut arrivals = PoissonArrivals::new(
        a.seed,
        a.rate,
        pd_driver::workload_spec(a.seed, vocab, shapes),
        a.horizon,
        busy,
    )
    .with_share(a.share.0, a.share.1);
    let sock = std::net::TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    let mut link = TcpTransport::new(sock, PeerKey(key), Direction::Downstream)
        .map_err(|e| format!("link: {e}"))?;
    let mut stage = plant
        .build(StageRole::Full)
        .map_err(|e| format!("prefill stage: {e}"))?;
    let ps = PhaseSplitOpts {
        handoff_chunk_bytes: a.handoff_chunk_bytes,
    };
    let stdout = std::io::stdout();
    let mut w = stdout.lock();
    let mut reports = Vec::new();
    loop {
        match arrivals.poll().map_err(|e| format!("admission: {e}"))? {
            Admission::Join(req) => {
                let seq = reports.len();
                stage.reset_state();
                let rep = run_phase_prefill(
                    &mut stage,
                    &mut link,
                    seq,
                    &req.prompt,
                    req.max_new,
                    opts,
                    ps,
                )
                .map_err(|e| format!("phase prefill {seq}: {e}"))?;
                lines::write_request(&mut w, seq, &req, shapes).map_err(|e| e.to_string())?;
                lines::write_queue(&mut w, seq, arrivals.queue_waits[seq])
                    .map_err(|e| e.to_string())?;
                lines::write_phase_prefill(&mut w, &rep).map_err(|e| e.to_string())?;
                w.flush().map_err(|e| e.to_string())?;
                reports.push(rep);
            }
            Admission::Wait => continue,
            Admission::Close => break,
        }
    }
    link.send_frame(FrameKind::Shutdown, &[])
        .map_err(|e| format!("shutdown: {e}"))?;
    eprintln!("[{BIN}] prefill: {} handoffs", reports.len());
    Ok(())
}

fn cmd_decode<S: StageCompute + SpecStage>(
    a: &Args,
    plant: &impl StagePlant<S>,
) -> Result<(), String> {
    let key = wire_key()?;
    let addr = a
        .listen
        .as_ref()
        .ok_or("--listen ADDR required for the decode host")?;
    let mut stages: Vec<S> = (0..a.slots)
        .map(|_| plant.build(StageRole::Full))
        .collect::<Result<_, _>>()
        .map_err(|e| format!("decode stage: {e}"))?;
    let listener = std::net::TcpListener::bind(addr).map_err(|e| format!("bind {addr}: {e}"))?;
    eprintln!(
        "[{BIN}] decode host: {} whole-model slots on {addr}",
        a.slots
    );
    let (sock, peer) = listener.accept().map_err(|e| format!("accept: {e}"))?;
    let link = TcpTransport::new(sock, PeerKey(key), Direction::Upstream)
        .map_err(|e| format!("link: {e}"))?;
    let records = riir_infer_dist::pd_cell::run_phase_decode_host(&mut stages, link)
        .map_err(|e| format!("decode host run: {e}"))?;
    let stdout = std::io::stdout();
    let mut w = stdout.lock();
    for r in &records {
        lines::write_phase_decode(&mut w, r).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    eprintln!(
        "[{BIN}] decode host: {} streams finished ({peer})",
        records.len()
    );
    Ok(())
}

/// The PD1 lines of ONE round of one arm, joined by seq.
#[derive(Default)]
struct Round {
    requests: Vec<MultiRequest>,
    records: Vec<StreamRecord>,
    handoffs: Vec<(usize, Duration, usize)>,
    imports: Vec<(usize, Duration)>,
    solo: Option<SoloLegs>,
}

impl Round {
    fn read(input: impl BufRead) -> Result<Self, String> {
        let mut r = Self::default();
        let mut queues: Vec<(usize, Duration)> = Vec::new();
        for line in input.lines() {
            let line = line.map_err(|e| format!("read: {e}"))?;
            match lines::parse(&line).map_err(|e| format!("{e} in: {line}"))? {
                None => {}
                Some(lines::Line::Request {
                    seq,
                    prompt_len,
                    max_new,
                    ..
                }) => {
                    // Rounds restart at seq 0; pooling two would join one
                    // round's decode lines to another round's requests.
                    if seq != r.requests.len() {
                        return Err(format!(
                            "request seq {seq} after {} requests: pass one round at a time",
                            r.requests.len()
                        ));
                    }
                    // Shape-tag only: the census's class_of matches by shape
                    // (prompt_len, max_new); the token ids are irrelevant.
                    r.requests
                        .push(MultiRequest::new(vec![0u32; prompt_len], max_new));
                }
                Some(lines::Line::Queue { seq, wait }) => queues.push((seq, wait)),
                Some(lines::Line::Head {
                    seq,
                    ttft,
                    tpot,
                    tokens,
                }) => r
                    .records
                    .push(pd_driver::record(seq, Some(ttft), tpot, tokens)),
                Some(lines::Line::Prefill {
                    seq,
                    ttft,
                    handoff_wall,
                    state_bytes,
                    max_new,
                    ..
                }) => {
                    r.handoffs.push((seq, handoff_wall, state_bytes));
                    let mut rec = pd_driver::record(seq, Some(ttft), None, max_new);
                    rec.handoff = handoff_wall;
                    r.records.push(rec);
                }
                Some(lines::Line::Decode {
                    seq,
                    import_wall,
                    tpot,
                    tokens,
                }) => {
                    r.imports.push((seq, import_wall));
                    if let Some(rec) = r.records.iter_mut().find(|r| r.seq == seq) {
                        rec.tpot = tpot;
                        rec.tokens = tokens.len();
                        rec.handoff += import_wall;
                    }
                }
                Some(lines::Line::Solo {
                    p_ttft,
                    d_ttft,
                    d_tpot,
                }) => {
                    r.solo = Some(SoloLegs {
                        p_ttft,
                        d_ttft,
                        d_tpot,
                    });
                }
            }
        }
        for (seq, wait) in queues {
            if let Some(rec) = r.records.iter_mut().find(|r| r.seq == seq) {
                rec.queue = wait;
            }
        }
        Ok(r)
    }

    fn sample(self, note: &str) -> pd_driver::ArmSample {
        let mut s = pd_driver::sample_from(self.records, self.requests, note);
        s.handoff_walls = self.handoffs;
        s.import_walls = self.imports;
        s
    }
}

/// The verdict on ONE round: stdin carries the `solo` line plus the phase
/// arm's `prefill` + `decode` role outputs; `--arm-a FILE` the colocated head
/// output at the same rate (the G3 comparator). Goodputs arrive as flags (the
/// booking lane's sweep produces them per rate), and so does G1 (absent =
/// NOT-RUN, never a silent pass).
///
/// `--solo-decode FILE` is the decode box's own solo leg: G2 divides by it, so
/// a difference between the two boxes never reads as a topology cost. The SLO
/// pins stay on the stdin solo, one set for every arm.
///
/// `--replica` scores an arm-(d) round: the cell runs a replica as a loopback
/// prefill + decode pair, and a real one has no wire, so only its wait for a
/// stage and the import count.
fn cmd_verdict(a: &Args) -> Result<(), String> {
    let shapes = shapes_of(a);
    let mut round = Round::read(std::io::stdin().lock())?;
    if a.replica {
        for (seq, wire, _) in &round.handoffs {
            if let Some(rec) = round.records.iter_mut().find(|r| r.seq == *seq) {
                rec.handoff = rec.handoff.saturating_sub(*wire);
            }
        }
    }
    let arm_a = match &a.arm_a {
        Some(path) => {
            let f = std::fs::File::open(path).map_err(|e| format!("--arm-a {path}: {e}"))?;
            Round::read(std::io::BufReader::new(f))?
        }
        None => Round::default(),
    };
    let solo = round
        .solo
        .ok_or("verdict: no PD1 solo line on stdin (run the solo role first)")?;
    let slos = solo.slos();
    let mut bar_solo = solo;
    if let Some(path) = &a.solo_decode {
        let f = std::fs::File::open(path).map_err(|e| format!("--solo-decode {path}: {e}"))?;
        bar_solo.d_tpot = Round::read(std::io::BufReader::new(f))?
            .solo
            .ok_or_else(|| format!("--solo-decode {path}: no PD1 solo line"))?
            .d_tpot;
    }
    let arm_a = arm_a.sample("wire arm (head role)");
    let arm_c = round.sample("phase arm (prefill+decode roles)");
    let arm_d = pd_driver::sample_from(
        Vec::new(),
        Vec::new(),
        "(d: the lane's replica records are separate PD1 streams)",
    );
    let stdout = std::io::stdout();
    let mut w = stdout.lock();
    writeln!(
        w,
        "pin D TPOT {:.2?} / D TTFT {:.2?}; P TTFT {:.2?}",
        slos.d.max_tpot, slos.d.max_ttft, slos.p.max_ttft,
    )
    .map_err(|e| e.to_string())?;
    let ca = arm_a.census(shapes, slos);
    let cc = arm_c.census(shapes, slos);
    writeln!(
        w,
        "wire arm: {}/{} attain — {}",
        ca.met, ca.total, arm_a.note
    )
    .map_err(|e| e.to_string())?;
    writeln!(
        w,
        "phase arm: {}/{} attain — {}",
        cc.met, cc.total, arm_c.note
    )
    .map_err(|e| e.to_string())?;
    for (seq, wall, bytes) in &arm_c.handoff_walls {
        writeln!(w, "handoff seq {seq}: {wall:.1?} / {bytes} B").map_err(|e| e.to_string())?;
    }
    let arms = pd_driver::CellSamples {
        a: &arm_a,
        c: &arm_c,
        d: &arm_d,
    };
    // The caller's shapes — the window's rounds run --pp-len overrides, so
    // the hardcoded REAL_* pair misclassifies every request and panics
    // ("request 2048+8 matches no class shape") before any bar row prints
    // (the 2026-12-24 re-adjudication finding; the census above already
    // uses `shapes` — the adjudication must agree with it).
    for row in pd_driver::adjudicate(bar_solo, arms, a.goodput_c, a.goodput_d, a.g1, shapes) {
        writeln!(w, "{row}").map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok(())
}
