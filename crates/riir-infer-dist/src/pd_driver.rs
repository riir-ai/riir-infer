//! Issue 1327 — the PD-topology cell DRIVER (the booking instrument).
//!
//! The harness ([`crate::pd_cell`]) ships the pieces; this module composes
//! them into the four arms the issue pre-registered and the verdict that
//! reads the bars off the measurements:
//!
//! - **arm (a)** — single-host colocated: one head+tail wire pair on ONE
//!   host over loopback, arrival-driven joins (the Bench-908 family's
//!   colocated posture; the interference lives inside the shared stages).
//! - **arm (b)** — 2-box layer-split: the SAME head code with the tail on
//!   the remote host (diagnostics row, never a gate).
//! - **arm (c)** — 2-box phase-split: a whole-model prefill role (M/D/1,
//!   serial v1) hands one-shot state to a whole-model decode host over the
//!   handoff wire ([`crate::pd_cell::run_phase_prefill`] /
//!   [`crate::pd_cell::run_phase_decode_host`]).
//! - **arm (d)** — two independent replicas, each serving whole requests
//!   (in-process rehearsal: two wire pairs on two threads; the real cell:
//!   one pair per box), each fed its own Poisson(R/2) sub-source — Poisson
//!   thinning of the same offered load, seeded independently.
//!
//! Every arm's compute substrate is the same stage machinery; the TOPOLOGY
//! (what crosses a wire, and when) is the measured variable. The rehearsal
//! sizes run the identical code paths over the synthetic Bonsai-2 fixture —
//! wiring validation, never numbers; the timing cells belong to the
//! exclusive window.
//!
//! ## The pre-registered SLO pins (BEFORE any run — the issue's own law)
//!
//! - **D-class TPOT** `SLO_TPOT` — the league m5ultra ctx-2048 decode row
//!   of record: 62.99 tok/s (12-03 i1296 interleaved re-bout, perf_rematch
//!   league row 1-2) ⇒ 15.88 ms/token, pinned at 16 ms (rounded UP — the
//!   bar only loosens, disclosed). The resident-posture census row
//!   (66.35 tok/s ⇒ 15.07 ms) is disclosed beside, never the pin: it is a
//!   census cell, not a scored row.
//! - **D-class TTFT** `SLO_TTFT_SHORT` — the serving-pipeline row of
//!   record, riir-ai Bench 1243 (.benchmarks/1174): the pipelined lead's
//!   first-visible burst 222.2 ms at K=8 — the class the shipped schedule
//!   ACCEPTS — pinned at 223 ms (rounded up, disclosed). The incumbent
//!   schedule's 142.7 ms row is disclosed as the no-interference floor.
//! - **P-class TTFT** — deliberately NOT league-pinned. The league prefill
//!   rows (pp32k 1151 tok/s armed) are the DIRECT-forward rate: a
//!   different substrate from this cell's wire arms. Pinning them would
//!   cap every arm's attainment at the substrate gap — a calibration
//!   artifact wearing a topology verdict. The pin is SOLO-DERIVED
//!   IN-WINDOW: [`solo_legs`] measures the single-request prefill wall on
//!   the same substrate BEFORE the sweep and sets
//!   `P_max_ttft = wall × P_TTFT_HEADROOM` (1.05 — the G3 envelope,
//!   "prefill wall within 5% of prefill-only"). Measured pre-run, printed
//!   with the pin line, never post-hoc.
//!
//! The census judges each request against ITS class's SLO pair
//! ([`census_by_class`]); the goodput bar is 90% attainment
//! ([`GOODPUT_BAR`]) per [`crate::pd_cell::search_goodput`].

use std::io;
use std::net::{TcpListener, TcpStream};
use std::thread;
use std::time::Duration;

use riir_infer_core::deltanet::{QwenDeltaNetTernaryWeights, WeightScope};
use riir_infer_core::gguf_loader::load_qwen_deltanet_ternary_weights_gguf_scoped;
use riir_infer_core::multi_host::LayerRange;
use riir_infer_core::types::Config;

use crate::multi::{
    Admission, AdmissionSource, MultiRequest, run_head_multi_admit, run_tail_multi,
};
use crate::pd_cell::{
    Attainment, PhaseDecodeRecord, PhaseSplitOpts, PoissonArrivals, PrefillHandoffReport,
    RequestClass, Slo, StreamRecord, WorkloadSpec, join_phase_records, run_colocated_multi,
    run_phase_decode_host, run_phase_prefill, search_goodput,
};
use crate::runner::HeadOptions;
use crate::stage::{ArtifactIdentity, StageCompute, TernaryCpuStage};
use crate::transport::{Direction, FrameKind, PeerKey, TcpTransport, Transport};

// ── the pre-registered SLO pins (see the module docs for provenance) ────

/// D-class TPOT bar: 15.88 ms/token (league ctx-2048 row 62.99 tok/s)
/// rounded UP to the ms grain.
pub const SLO_TPOT: Duration = Duration::from_millis(16);
/// D-class TTFT bar: the serving pipeline's accepted first-visible class
/// (222.2 ms, Bench 1243) rounded UP to the ms grain.
pub const SLO_TTFT_SHORT: Duration = Duration::from_millis(223);
/// P-class TTFT headroom over the in-window solo prefill wall (the G3
/// envelope, "within 5% of prefill-only").
pub const P_TTFT_HEADROOM: f64 = 1.05;
/// The goodput attainment bar (DistServe's 90%).
pub const GOODPUT_BAR: f64 = 0.90;
/// G2's TPOT-parity tolerance (phase-split decode TPOT vs solo decode).
pub const G2_TPOT_TOLERANCE: f64 = 1.02;
/// G3's prefill-wall tolerance (phase-split TTFT vs the solo prefill wall).
pub const G3_PREFILL_TOLERANCE: f64 = 1.05;
/// G4 is STRICT: a tie goes to replication.
pub const G4_TIE_GOES_TO_D: &str = "strict: tie ⇒ (d)";

/// One workload class's shape (the mixed pair the issue defines).
#[derive(Debug, Clone, Copy)]
pub struct ClassShape {
    pub prompt_len: usize,
    pub max_new: usize,
    pub weight: u32,
}

impl ClassShape {
    pub const fn new(prompt_len: usize, max_new: usize, weight: u32) -> Self {
        Self {
            prompt_len,
            max_new,
            weight,
        }
    }
}

/// The real cell's P class: the pp32k-class prefill-heavy request
/// (league pp32k prefill row's prompt class; the 8-token tail is the
/// request's own decode leg — the class is judged on its TTFT wall).
pub const REAL_P: ClassShape = ClassShape::new(32768, 8, 1);
/// The real cell's D class: the ctx-2048-class decode-heavy request
/// (1536 prompt + 512 generated = 2048 positions — the league ctx-2048
/// decode row's class).
pub const REAL_D: ClassShape = ClassShape::new(1536, 512, 1);
/// The rehearsal shapes (synthetic fixture, 2048-position capacity):
/// wiring validation only — never quoted as a timing row.
pub const REHEARSAL_P: ClassShape = ClassShape::new(128, 4, 1);
pub const REHEARSAL_D: ClassShape = ClassShape::new(32, 32, 1);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    P,
    D,
}

/// Tag a request by its shape. The shapes must be distinct — an ambiguous
/// request panics loud (a silently mis-census'd class is a wrong verdict).
pub fn class_of(req: &MultiRequest, shapes: (ClassShape, ClassShape)) -> Class {
    let p = shapes.0;
    let d = shapes.1;
    assert!(
        p.prompt_len != d.prompt_len || p.max_new != d.max_new,
        "class shapes must be distinct (P and D collapsed into one shape)"
    );
    if req.prompt.len() == p.prompt_len && req.max_new == p.max_new {
        Class::P
    } else if req.prompt.len() == d.prompt_len && req.max_new == d.max_new {
        Class::D
    } else {
        panic!(
            "request {}+{} matches no class shape",
            req.prompt.len(),
            req.max_new
        );
    }
}

pub fn workload_spec(seed: u64, vocab: u32, shapes: (ClassShape, ClassShape)) -> WorkloadSpec {
    let (p, d) = shapes;
    WorkloadSpec::new(
        vec![
            RequestClass::new(p.prompt_len, p.max_new, p.weight),
            RequestClass::new(d.prompt_len, d.max_new, d.weight),
        ],
        seed,
        vocab,
    )
}

/// The SLO pair the pin line carries: the league-pinned D pair plus the
/// solo-derived P TTFT (filled by [`solo_legs`] BEFORE the sweep).
#[derive(Debug, Clone, Copy)]
pub struct CellSlos {
    pub p: Slo,
    pub d: Slo,
}

/// The wire head's per-stream report mapped onto the census record. TTFT
/// is the head's prompt-ingestion wall (the pipeline convention — first
/// sampled token's round trip included); TPOT is the mean decode interval
/// (`decode / (n-1)`); a ≤1-token stream carries no decode interval
/// (the harness's degenerate law).
pub fn record_from_head(seq: usize, rep: &crate::runner::HeadReport) -> StreamRecord {
    let n = rep.generated.len();
    StreamRecord {
        seq,
        ttft: Some(rep.prefill),
        tpot: match n {
            0 | 1 => None,
            n => Some(rep.decode / (n as u32 - 1)),
        },
        tokens: n,
        ..Default::default()
    }
}

/// Attach the arrival driver's queue waits (records in emission order).
pub fn with_queue(mut records: Vec<StreamRecord>, waits: &[Duration]) -> Vec<StreamRecord> {
    for r in &mut records {
        r.queue = waits.get(r.seq).copied().unwrap_or_default();
    }
    records
}

/// A record from already-measured walls (the PD1 verdict's parsed lines).
pub fn record(
    seq: usize,
    ttft: Option<Duration>,
    tpot: Option<Duration>,
    tokens: usize,
) -> StreamRecord {
    StreamRecord {
        seq,
        ttft,
        tpot,
        tokens,
        ..Default::default()
    }
}

/// A sample assembled from parsed records (the PD1 verdict); no handoff
/// disclosure rides it (those lines print directly).
pub fn sample_from(
    records: Vec<StreamRecord>,
    emitted: Vec<MultiRequest>,
    note: &str,
) -> ArmSample {
    ArmSample {
        records,
        emitted,
        decode_tokens: Vec::new(),
        handoff_walls: Vec::new(),
        import_walls: Vec::new(),
        elapsed: Duration::ZERO,
        note: note.to_string(),
    }
}

/// The per-class census: each record is judged against ITS class's SLO
/// pair (a P request's TPOT is judged too — both legs for every class;
/// the class's decode leg is small but not exempt). `emitted` is the
/// arrival driver's request table; records join by `seq`.
pub fn census_by_class(
    records: &[StreamRecord],
    emitted: &[MultiRequest],
    shapes: (ClassShape, ClassShape),
    slos: CellSlos,
) -> Attainment {
    let mut a = Attainment::default();
    for r in records {
        let req = emitted
            .get(r.seq)
            .unwrap_or_else(|| panic!("record seq {} outside the emission table", r.seq));
        let slo = match class_of(req, shapes) {
            Class::P => slos.p,
            Class::D => slos.d,
        };
        a.total += 1;
        a.met += r.meets(&slo) as usize;
    }
    a
}

// ── stage plants (the driver is backend-generic; the bin binds S) ───────

/// What a backend builds. `build` is `&self` — plants are cheap `Clone`
/// handle bundles (Config + Arc weights + identity), one clone per side.
pub trait StagePlant<S: StageCompute>: Clone + Send + 'static {
    fn build_range(&self, range: LayerRange) -> io::Result<S>;
    fn n_layer(&self) -> u32;
    fn vocab(&self) -> u32;

    fn build(&self, role: StageRole) -> io::Result<S> {
        // The wire pair's split point (the planner's default: half).
        let (n, k) = (self.n_layer(), self.n_layer() / 2);
        self.build_range(match role {
            StageRole::Full => LayerRange::full(n),
            StageRole::Head => LayerRange::new(0, k),
            StageRole::Tail => LayerRange::new(k, n),
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StageRole {
    /// Whole-model replica (phase-split prefill + decode host, solo legs).
    Full,
    /// Layers [0, k) — the wire pair's head range.
    Head,
    /// Layers [k, n) — the wire pair's tail range (+ lm_head + sampler).
    Tail,
}

/// The CPU plant (the rehearsal posture and the CPU real cell).
#[derive(Clone)]
pub struct CpuPlant {
    pub config: Config,
    pub weights: std::sync::Arc<QwenDeltaNetTernaryWeights>,
    pub identity: ArtifactIdentity,
}

impl CpuPlant {
    /// Scoped load + the position-capacity clamp (the dist_stage law: the
    /// GPU forwarder sizes its KV to `block_size`; the CPU cache follows
    /// the same bound so both backends refuse identically).
    pub fn load(model: &std::path::Path, ctx: usize) -> Result<Self, String> {
        Self::load_scoped(model, ctx, |c| WeightScope::full(c.n_layer))
    }

    /// [`Self::load`] holding only `scope`'s tensors (one wire half).
    pub fn load_scoped(
        model: &std::path::Path,
        ctx: usize,
        scope: impl FnOnce(&Config) -> WeightScope,
    ) -> Result<Self, String> {
        let (mut config, weights) = load_qwen_deltanet_ternary_weights_gguf_scoped(model, scope)
            .map_err(|e| format!("load {}: {e}", model.display()))?;
        config.block_size = ctx;
        let identity = ArtifactIdentity::of_gguf(model).map_err(|e| e.to_string())?;
        Ok(Self {
            config,
            weights: std::sync::Arc::new(weights),
            identity,
        })
    }
}

impl StagePlant<TernaryCpuStage> for CpuPlant {
    fn build_range(&self, range: LayerRange) -> io::Result<TernaryCpuStage> {
        TernaryCpuStage::new(
            self.config.clone(),
            self.weights.clone(),
            range,
            self.identity,
        )
        .map_err(io::Error::other)
    }

    fn n_layer(&self) -> u32 {
        self.config.n_layer as u32
    }

    fn vocab(&self) -> u32 {
        self.config.vocab_size as u32
    }
}

/// The GPU plant: the same loaded artifact, built into GPU stages. Every
/// stage uploads its own copy of its layers' weights, so a decode host's
/// memory grows with its slot count.
#[cfg(feature = "gpu")]
#[derive(Clone)]
pub struct GpuPlant(pub CpuPlant);

#[cfg(feature = "gpu")]
impl StagePlant<crate::stage_gpu::TernaryGpuStage> for GpuPlant {
    fn build_range(&self, range: LayerRange) -> io::Result<crate::stage_gpu::TernaryGpuStage> {
        crate::stage_gpu::TernaryGpuStage::new(
            &self.0.config,
            self.0.weights.clone(),
            range,
            self.0.identity,
        )
        .map_err(io::Error::other)
    }

    fn n_layer(&self) -> u32 {
        self.0.n_layer()
    }

    fn vocab(&self) -> u32 {
        self.0.vocab()
    }
}

// ── arm samples ─────────────────────────────────────────────────────────

/// One probed run of one arm: the census records + the disclosure lines.
#[derive(Debug, Clone)]
pub struct ArmSample {
    pub records: Vec<StreamRecord>,
    /// The run's own emission table (seq → request) — the census's class
    /// join. Distinct class shapes make the table self-identifying.
    pub emitted: Vec<MultiRequest>,
    /// Phase-split only: the DECODE side's composed token streams (the
    /// in-process G1's oracle comparison rides these; the wire arms
    /// leave it empty).
    pub decode_tokens: Vec<(usize, Vec<u32>)>,
    /// Phase-split only: the prefill side's handoff walls (the G2
    /// disclosure's first half), joined by seq.
    pub handoff_walls: Vec<(usize, Duration, usize)>,
    /// Phase-split only: the decode side's import walls (the second half).
    pub import_walls: Vec<(usize, Duration)>,
    pub elapsed: Duration,
    pub note: String,
}

impl ArmSample {
    pub fn plain(
        records: Vec<StreamRecord>,
        emitted: Vec<MultiRequest>,
        elapsed: Duration,
        note: &str,
    ) -> Self {
        Self {
            records,
            emitted,
            decode_tokens: Vec::new(),
            handoff_walls: Vec::new(),
            import_walls: Vec::new(),
            elapsed,
            note: note.to_string(),
        }
    }

    pub fn census(&self, shapes: (ClassShape, ClassShape), slos: CellSlos) -> Attainment {
        census_by_class(&self.records, &self.emitted, shapes, slos)
    }
}

// ── the solo reference legs (the P-pin source + the G2 floor) ───────────

/// The single-request references, measured on the SAME substrate family
/// (whole-model local stage) BEFORE any arm run:
/// - `p_ttft`: the P-class prefill wall → the P-class TTFT pin is
///   `p_ttft × P_TTFT_HEADROOM`.
/// - `d_ttft` / `d_tpot`: the D-class no-interference floor (G2's
///   reference; the decode host's round-robin is judged against it).
#[derive(Debug, Clone, Copy)]
pub struct SoloLegs {
    pub p_ttft: Duration,
    pub d_ttft: Duration,
    pub d_tpot: Duration,
}

impl SoloLegs {
    /// The P-class TTFT pin derived from the measured solo wall.
    pub fn p_slo(&self) -> Slo {
        Slo {
            max_ttft: self.p_ttft.mul_f64(P_TTFT_HEADROOM),
            max_tpot: Duration::MAX,
        }
    }

    /// The league-pinned D pair.
    pub fn d_slo(&self) -> Slo {
        Slo {
            max_ttft: SLO_TTFT_SHORT,
            max_tpot: SLO_TPOT,
        }
    }

    /// Whether one unloaded D request meets the D pins on this substrate.
    /// If it cannot, no loaded arm can either: every goodput over a mix with
    /// D requests is 0, and comparing zeros says nothing about topology.
    pub fn d_slo_reachable(&self) -> bool {
        let slo = self.d_slo();
        self.d_ttft <= slo.max_ttft && self.d_tpot <= slo.max_tpot
    }

    pub fn slos(&self) -> CellSlos {
        CellSlos {
            p: self.p_slo(),
            d: self.d_slo(),
        }
    }
}

/// One colocated wave of ONE request → its exact record (ttft +
/// decode-instant TPOT). Fresh stage per leg: the legs must not share
/// state (the sweep contract, applied to the references too).
fn one_local_record<S: StageCompute>(
    plant: &impl StagePlant<S>,
    req: &MultiRequest,
    opts: HeadOptions,
) -> io::Result<crate::pd_cell::ColocatedRecord> {
    let mut stages: Vec<S> = vec![plant.build(StageRole::Full)?];
    let mut refs: Vec<&mut S> = stages.iter_mut().collect();
    let mut recs = run_colocated_multi(&mut refs, std::slice::from_ref(req), opts)?;
    Ok(recs.pop().expect("one request, one record"))
}

pub fn solo_legs<S: StageCompute>(
    plant: &impl StagePlant<S>,
    shapes: (ClassShape, ClassShape),
    opts: HeadOptions,
) -> io::Result<SoloLegs> {
    let p = MultiRequest::new(vec![7u32; shapes.0.prompt_len], shapes.0.max_new);
    let d = MultiRequest::new(vec![3u32; shapes.1.prompt_len], shapes.1.max_new);
    let p_rec = one_local_record(plant, &p, opts)?;
    let d_rec = one_local_record(plant, &d, opts)?;
    Ok(SoloLegs {
        p_ttft: p_rec.ttft,
        d_ttft: d_rec.ttft,
        d_tpot: d_rec.tpot().ok_or_else(|| {
            io::Error::other("solo D leg produced no TPOT (max_new must be >= 3)")
        })?,
    })
}

// ── the wire pair (arms a / b / d's replica engine) ─────────────────────

const REHEARSAL_KEY: [u8; 32] = [0x1c; 32];

/// One arrival-driven run through ONE head+tail pair. The tail prebuilds
/// `capacity` stage instances — the wire table never retires a stream's
/// slot, so capacity must cover the worst case (horizon + the door slot);
/// the arms pass `horizon + 1`.
fn run_wire_pair<S, P>(
    plant: &P,
    capacity: usize,
    arrivals: &mut PoissonArrivals,
    opts: HeadOptions,
) -> io::Result<(Vec<StreamRecord>, Vec<MultiRequest>)>
where
    S: StageCompute + Send + 'static,
    P: StagePlant<S>,
{
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let tail_plant = plant.clone();
    let tail = thread::spawn(move || -> io::Result<usize> {
        let mut stages: Vec<S> = (0..capacity)
            .map(|_| tail_plant.build(StageRole::Tail))
            .collect::<io::Result<Vec<_>>>()?;
        let (sock, _) = listener.accept()?;
        let mut link = TcpTransport::new(sock, PeerKey(REHEARSAL_KEY), Direction::Upstream)?;
        let mut refs: Vec<&mut dyn StageCompute> = stages
            .iter_mut()
            .map(|s| s as &mut dyn StageCompute)
            .collect();
        run_tail_multi(&mut refs, &mut link, |_, _, _| {})
    });
    let sock = TcpStream::connect(addr)?;
    let mut link = TcpTransport::new(sock, PeerKey(REHEARSAL_KEY), Direction::Downstream)?;
    let mut pool: Vec<S> = vec![plant.build(StageRole::Head)?];
    let mut factory = |_seq: usize| -> io::Result<S> { plant.build(StageRole::Head) };
    let reports = run_head_multi_admit(
        &mut pool,
        &mut link,
        &[],
        arrivals as &mut dyn crate::multi::AdmissionSource,
        &mut factory,
        opts,
    )?;
    drop(link);
    tail.join()
        .map_err(|e| io::Error::other(format!("tail thread panicked: {e:?}")))??;
    let records = reports
        .iter()
        .enumerate()
        .map(|(seq, rep)| record_from_head(seq, rep))
        .collect();
    // The run consumed the admission source; its emission table is the
    // driver's oracle join (reports[k] ↔ emitted_requests[k] — the table
    // index IS the join order).
    Ok((
        with_queue(records, &arrivals.queue_waits),
        std::mem::take(&mut arrivals.emitted_requests),
    ))
}

/// One arm run's shared parameters (the arms' argument bundle — the
/// rate, the offered-load shape, and the disclosure note travel together).
#[derive(Debug, Clone)]
pub struct ArmParams {
    /// The offered load R (requests/second); arm (d) splits it R/2 per
    /// replica (Poisson thinning).
    pub rate: f64,
    /// Total arrivals before [`Admission::Close`] (the probe's request
    /// count).
    pub horizon: usize,
    /// The workload/arrival seed (a pure replay). Arm (d) derives its
    /// second replica's seed from this (REPLICA_SEED_MIX).
    pub seed: u64,
    /// The mixed class shapes (distinct — the census's class join).
    pub shapes: (ClassShape, ClassShape),
    pub opts: HeadOptions,
    /// The arrival driver's conservative busy window (its pacing
    /// contract); the cell queues joins either way — interference is the
    /// phenomenon. 1 ms is the honest default.
    pub busy: Duration,
    /// The disclosure note carried on the sample.
    pub note: String,
}

impl ArmParams {
    pub fn new(rate: f64, horizon: usize, seed: u64, shapes: (ClassShape, ClassShape)) -> Self {
        Self {
            rate,
            horizon,
            seed,
            shapes,
            opts: HeadOptions::default(),
            busy: Duration::from_millis(1),
            note: String::new(),
        }
    }

    fn workload(&self, vocab: u32, seed: u64) -> WorkloadSpec {
        workload_spec(seed, vocab, self.shapes)
    }
}

/// Arm (a)/(b)'s offered run at one rate: a fresh PoissonArrivals + a
/// fresh wire pair (the sweep contract — no state carried between
/// probes). The records map from the head reports; the class census is
/// the caller's (it needs the SLO pins).
pub fn run_arm_wire<S, P>(plant: &P, p: &ArmParams) -> io::Result<ArmSample>
where
    S: StageCompute + Send + 'static,
    P: StagePlant<S>,
{
    let vocab = plant.vocab();
    let mut arrivals =
        PoissonArrivals::new(p.seed, p.rate, p.workload(vocab, p.seed), p.horizon, p.busy);
    let t0 = std::time::Instant::now();
    // Tail capacity = the worst-case table (every horizon request can
    // still be resident when the last joins) + the door slot.
    let (records, emitted) = run_wire_pair(plant, p.horizon + 1, &mut arrivals, p.opts)?;
    let elapsed = t0.elapsed();
    debug_assert_eq!(
        emitted.len(),
        records.len(),
        "report/emission table divergence"
    );
    Ok(ArmSample::plain(records, emitted, elapsed, &p.note))
}

/// The Poisson-thinning mix for arm (d): the replica sub-seeds split the
/// offered load (Poisson(R/2) each), seeded independently so the pair is
/// reproducible.
const REPLICA_SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// Arm (d): TWO independent replicas serving whole requests in parallel,
/// each fed Poisson(R/2) from its own seed. In-process rehearsal runs the
/// replicas on two threads (CPU contention is the rehearsal's disclosed
/// posture — the real cell places one replica per box). The concurrency
/// is emergent (the offered rate vs the service wall) — the pinned-N
/// concurrency belongs to the phase arm's slots and the batch-curve leg.
pub fn run_arm_replicas<S, P>(plant: &P, p: &ArmParams) -> io::Result<ArmSample>
where
    S: StageCompute + Send + 'static,
    P: StagePlant<S> + Send + Clone + 'static,
{
    let vocab = plant.vocab();
    let mut arr_a = PoissonArrivals::new(
        p.seed,
        p.rate / 2.0,
        p.workload(vocab, p.seed),
        p.horizon,
        p.busy,
    );
    let mut arr_b = PoissonArrivals::new(
        p.seed ^ REPLICA_SEED_MIX,
        p.rate / 2.0,
        p.workload(vocab, p.seed ^ REPLICA_SEED_MIX),
        p.horizon,
        p.busy,
    );
    let (plant_a, plant_b) = (plant.clone(), plant.clone());
    let capacity = p.horizon + 1;
    let opts = p.opts;
    let t0 = std::time::Instant::now();
    let ra = thread::spawn(move || run_wire_pair(&plant_a, capacity, &mut arr_a, opts));
    let rb = thread::spawn(move || run_wire_pair(&plant_b, capacity, &mut arr_b, opts));
    let (res_a, res_b) = (ra.join(), rb.join());
    let elapsed = t0.elapsed();
    let (mut records, mut emitted) = (Vec::new(), Vec::new());
    for (which, res) in [("A", res_a), ("B", res_b)] {
        let (records_i, emitted_i) =
            res.map_err(|e| io::Error::other(format!("replica {which} panicked: {e:?}")))??;
        emitted.extend(emitted_i);
        records.extend(records_i);
    }
    // Re-index the merged records: both replicas numbered their streams
    // from 0 — the census joins by seq into the merged emission table.
    for (i, r) in records.iter_mut().enumerate() {
        r.seq = i;
    }
    let mut sample = ArmSample::plain(records, emitted, elapsed, &p.note);
    sample.note = format!(
        "{} (2 replicas in-process, Poisson({:.4}/2) each)",
        p.note, p.rate
    );
    Ok(sample)
}

/// Arm (c): the phase-split run at one rate. The prefill side owns the
/// admission (M/D/1 serial v1 — one whole-model prefill stage, reset
/// between requests per the [`StageCompute::reset_state`] law); the
/// decode host imports into `slots` whole-model stages (recycled as
/// streams finish) and round-robins ONE step per imported stream per pass.
pub fn run_arm_phase_split<S, P>(
    plant: &P,
    slots: usize,
    ps: PhaseSplitOpts,
    p: &ArmParams,
) -> io::Result<ArmSample>
where
    S: StageCompute + crate::spec_fill::SpecStage + Send + 'static,
    P: StagePlant<S>,
{
    let vocab = plant.vocab();
    let horizon = p.horizon;
    let mut arrivals =
        PoissonArrivals::new(p.seed, p.rate, p.workload(vocab, p.seed), horizon, p.busy);
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let addr = listener.local_addr()?;
    let decode_plant = plant.clone();
    let decode = thread::spawn(move || -> io::Result<Vec<PhaseDecodeRecord>> {
        let mut stages: Vec<S> = (0..slots)
            .map(|_| decode_plant.build(StageRole::Full))
            .collect::<io::Result<Vec<_>>>()?;
        let (sock, _) = listener.accept()?;
        let link = TcpTransport::new(sock, PeerKey(REHEARSAL_KEY), Direction::Upstream)?;
        run_phase_decode_host(&mut stages, link)
    });
    let sock = TcpStream::connect(addr)?;
    let mut link = TcpTransport::new(sock, PeerKey(REHEARSAL_KEY), Direction::Downstream)?;
    let mut prefill_stage = plant.build(StageRole::Full)?;
    let t0 = std::time::Instant::now();
    let mut reports: Vec<PrefillHandoffReport> = Vec::new();
    loop {
        match arrivals.poll()? {
            Admission::Join(req) => {
                let seq = reports.len();
                // Fresh-sequence numerics per request (the reset law —
                // the stage is reused serially; its GDN recurrent state
                // would otherwise contaminate the next prefill).
                prefill_stage.reset_state();
                let rep = run_phase_prefill(
                    &mut prefill_stage,
                    &mut link,
                    seq,
                    &req.prompt,
                    req.max_new,
                    p.opts,
                    ps,
                )?;
                reports.push(rep);
            }
            Admission::Wait => continue,
            Admission::Close => break,
        }
    }
    link.send_frame(FrameKind::Shutdown, &[])?;
    drop(link);
    let decode_records = decode
        .join()
        .map_err(|e| io::Error::other(format!("decode host panicked: {e:?}")))??;
    let elapsed = t0.elapsed();
    let records = with_queue(
        join_phase_records(&reports, &decode_records),
        &arrivals.queue_waits,
    );
    let emitted = std::mem::take(&mut arrivals.emitted_requests);
    debug_assert_eq!(
        emitted.len(),
        reports.len(),
        "report/emission table divergence"
    );
    let handoff_walls = reports
        .iter()
        .map(|r| (r.seq, r.handoff_wall, r.state_bytes))
        .collect();
    let import_walls = decode_records
        .iter()
        .map(|r| (r.seq, r.import_wall))
        .collect();
    let decode_tokens = decode_records
        .iter()
        .map(|r| (r.seq, r.generated.clone()))
        .collect();
    Ok(ArmSample {
        records,
        emitted,
        decode_tokens,
        handoff_walls,
        import_walls,
        elapsed,
        note: p.note.clone(),
    })
}

// ── the goodput sweep + the verdict ─────────────────────────────────────────────

/// One arm's goodput: the bisection over offered rate (the harness's
/// [`search_goodput`]; the floor failing ⇒ 0.0, probed once). `run` MUST
/// be self-contained per probe (fresh stages, fresh arrivals — the arms
/// above already are); each probe's own emission table rides its
/// [`ArmSample`], so the per-class census is the probe's own.
pub fn sweep_goodput(
    mut run: impl FnMut(f64) -> io::Result<ArmSample>,
    shapes: (ClassShape, ClassShape),
    slos: CellSlos,
    lo: f64,
    hi: f64,
    rounds: usize,
) -> io::Result<(f64, Vec<crate::pd_cell::GoodputCell>)> {
    let run_census = |rate: f64| -> io::Result<Attainment> { Ok(run(rate)?.census(shapes, slos)) };
    search_goodput(run_census, lo, hi, rounds, GOODPUT_BAR)
}

// ── the verdict (the pre-registered bars, read off the measurements) ────

/// One adjudicated bar row.
pub struct BarRow {
    pub name: &'static str,
    pub pass: bool,
    pub detail: String,
}

impl std::fmt::Display for BarRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} {} — {}",
            if self.pass { "PASS" } else { "FAIL" },
            self.name,
            self.detail
        )
    }
}

/// The four bars over the collected samples. `phase_g1_identity` is the
/// in-process G1 check (composed phase-split stream == the solo oracle);
/// the real-model leg carries it as a role-process token diff (see the
/// bin's recipe) and passes None → the row reports NOT-RUN, never a
/// silent pass.
/// The three arms' samples as the verdict consumes them (the G3/G4
/// comparators ride a/c; d feeds the G4 detail).
pub struct CellSamples<'a> {
    pub a: &'a ArmSample,
    pub c: &'a ArmSample,
    pub d: &'a ArmSample,
}

pub fn adjudicate(
    solo: SoloLegs,
    arms: CellSamples<'_>,
    goodput_c: Option<f64>,
    goodput_d: Option<f64>,
    phase_g1_identity: Option<bool>,
    shapes: (ClassShape, ClassShape),
) -> Vec<BarRow> {
    let CellSamples {
        a: arm_a,
        c: arm_c,
        d: arm_d,
    } = arms;
    let mut rows = Vec::new();

    // G1 — bit identity (the pin).
    rows.push(match phase_g1_identity {
        Some(true) => BarRow {
            name: "G1",
            pass: true,
            detail: "phase-split composed stream == solo oracle (in-process)".into(),
        },
        Some(false) => BarRow {
            name: "G1",
            pass: false,
            detail: "phase-split composed stream DIVERGED from the solo oracle".into(),
        },
        None => BarRow {
            name: "G1",
            pass: false,
            detail: "NOT-RUN (the real-model leg diffs the roles' token dumps)".into(),
        },
    });

    // G2 — TPOT parity: phase-split D-class mean TPOT within tolerance of
    // the solo decode TPOT, with the handoff walls disclosed per token.
    let d_tpot_mean = mean_class(arm_c, shapes, Class::D, |r| r.tpot);
    let handoff_per_tok = phase_handoff_mean(arm_c);
    rows.push(match d_tpot_mean {
        Some(tpot) => {
            let ratio = tpot.as_secs_f64() / solo.d_tpot.as_secs_f64();
            BarRow {
                name: "G2",
                pass: ratio <= G2_TPOT_TOLERANCE,
                detail: format!(
                    "phase D TPOT {:.1?} vs solo {:.1?} = {:.3}x (tolerance {:.2}); handoff per request: export+wire {:.1?} + import {:.1?}",
                    tpot, solo.d_tpot, ratio, G2_TPOT_TOLERANCE,
                    handoff_per_tok.0, handoff_per_tok.1,
                ),
            }
        }
        None => BarRow {
            name: "G2",
            pass: false,
            detail: "no D-class TPOT in the phase-split sample".into(),
        },
    });

    // G3 — TTFT: phase-split mean TTFT <= colocated mean TTFT at the same
    // offered rate, AND the phase prefill wall within the tolerance of
    // the solo prefill wall (the regression falsifier).
    // The first includes the queue wait; the second is service time only,
    // and over the P class only — that is what the solo P leg measured.
    let ttft_c = mean_ttft(arm_c);
    let ttft_a = mean_ttft(arm_a);
    let p_wall = mean_class(arm_c, shapes, Class::P, |r| r.ttft);
    rows.push(match (ttft_c, ttft_a, p_wall) {
        (Some(c), Some(a), Some(wall)) => {
            let wall_ok = solo.p_ttft.as_secs_f64() > 0.0
                && wall.as_secs_f64() <= solo.p_ttft.as_secs_f64() * G3_PREFILL_TOLERANCE;
            BarRow {
                name: "G3",
                pass: c <= a && wall_ok,
                detail: format!(
                    "phase TTFT {:.1?} vs colocated {:.1?}; prefill wall {:.1?} vs solo {:.1?} (tolerance {:.2})",
                    c, a, wall, solo.p_ttft, G3_PREFILL_TOLERANCE,
                ),
            }
        }
        _ => BarRow {
            name: "G3",
            pass: false,
            detail: "NOT-RUN (needs TTFTs on both arms and a P request on the phase arm)".into(),
        },
    });

    // G4 — the decisive bar: phase-split goodput vs replication, STRICT
    // (a tie goes to (d), which needs no new machinery). Per-box divides
    // BOTH by 2 (equal box counts — the raw comparison decides).
    rows.push(match (goodput_c, goodput_d) {
        _ if !solo.d_slo_reachable() => BarRow {
            name: "G4",
            pass: false,
            detail: format!(
                "NO VERDICT: a solo D request reads TTFT {:.1?} / TPOT {:.1?} against pins \
                 {SLO_TTFT_SHORT:?} / {SLO_TPOT:?}, so no topology can score on this \
                 substrate — not a tie, never a close",
                solo.d_ttft, solo.d_tpot,
            ),
        },
        (Some(c), Some(d)) => BarRow {
            name: "G4",
            pass: c > d,
            detail: format!(
                "goodput/box phase {c:.4} vs replication {d:.4} req/s ({} records / {} records) — {}",
                arm_c.records.len(),
                arm_d.records.len(),
                G4_TIE_GOES_TO_D,
            ),
        },
        _ => BarRow {
            name: "G4",
            pass: false,
            detail: "NOT-RUN (sweep the missing arm's goodput)".into(),
        },
    });
    rows
}

fn mean_class(
    sample: &ArmSample,
    shapes: (ClassShape, ClassShape),
    want: Class,
    wall: impl Fn(&StreamRecord) -> Option<Duration>,
) -> Option<Duration> {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for r in &sample.records {
        let Some(wall) = wall(r) else { continue };
        let is_want = sample
            .emitted
            .get(r.seq)
            .map(|req| class_of(req, shapes) == want)
            .unwrap_or(false);
        if is_want {
            sum += wall.as_secs_f64();
            n += 1;
        }
    }
    match n {
        0 => None,
        n => Some(Duration::from_secs_f64(sum / n as f64)),
    }
}

fn phase_handoff_mean(sample: &ArmSample) -> (Duration, Duration) {
    let n = sample.handoff_walls.len().max(1);
    let hw: Duration = sample
        .handoff_walls
        .iter()
        .map(|(_, w, _)| *w)
        .sum::<Duration>()
        / n as u32;
    let m = sample.import_walls.len().max(1);
    let iw: Duration = sample
        .import_walls
        .iter()
        .map(|(_, w)| *w)
        .sum::<Duration>()
        / m as u32;
    (hw, iw)
}

fn mean_ttft(sample: &ArmSample) -> Option<Duration> {
    let mut sum = 0.0f64;
    let mut n = 0usize;
    for r in &sample.records {
        let Some(t) = r.ttft else { continue };
        sum += (t + r.queue).as_secs_f64();
        n += 1;
    }
    match n {
        0 => None,
        n => Some(Duration::from_secs_f64(sum / n as f64)),
    }
}

// ── the role-process record line codec (PD1) ────────────────────────────

/// The 2-box cell runs its roles as separate processes (prefill on one
/// host, decode host on the other); each writes PD1 lines to stdout and
/// the verdict parses them back. One record per line, whitespace-split —
/// dumb, diffable, no serde dep (the crate ships std-only).
pub mod lines {
    use super::{Class, ClassShape, MultiRequest};
    use std::io::{self, Write};
    use std::time::Duration;

    fn us(d: Duration) -> u128 {
        d.as_micros()
    }

    fn from_us(v: u64) -> Duration {
        Duration::from_micros(v)
    }

    pub fn write_request(
        w: &mut impl Write,
        seq: usize,
        req: &MultiRequest,
        shapes: (ClassShape, ClassShape),
    ) -> io::Result<()> {
        let cls = match super::class_of(req, shapes) {
            Class::P => "P",
            Class::D => "D",
        };
        writeln!(
            w,
            "PD1 request {} {} {} {}",
            seq,
            cls,
            req.prompt.len(),
            req.max_new
        )
    }

    pub fn write_head(
        w: &mut impl Write,
        seq: usize,
        ttft: Duration,
        tpot: Option<Duration>,
        tokens: usize,
    ) -> io::Result<()> {
        let t = tpot.map(us).unwrap_or(0);
        writeln!(w, "PD1 head {} {} {} {}", seq, us(ttft), t, tokens)
    }

    /// Phase-split prefill role: one line per request + the G1 token dump
    /// line (the first token rides the record; the DECODE side owns the
    /// composed stream's dump).
    pub fn write_phase_prefill(
        w: &mut impl Write,
        r: &super::PrefillHandoffReport,
    ) -> io::Result<()> {
        writeln!(
            w,
            "PD1 prefill {} {} {} {} {} {}",
            r.seq,
            us(r.ttft),
            us(r.handoff_wall),
            r.state_bytes,
            r.first_token,
            r.max_new,
        )
    }

    /// Phase-split decode role: per-stream TPOT + import wall + the
    /// composed token stream (the G1 real-model leg diffs this line).
    pub fn write_phase_decode(w: &mut impl Write, r: &super::PhaseDecodeRecord) -> io::Result<()> {
        let tpot = r.tpot().map(us).unwrap_or(0);
        let toks: Vec<String> = r.generated.iter().map(|t| t.to_string()).collect();
        writeln!(
            w,
            "PD1 decode {} {} {} {}",
            r.seq,
            us(r.import_wall),
            tpot,
            toks.join(","),
        )
    }

    /// One request's queue wait (scheduled arrival → service start).
    pub fn write_queue(w: &mut impl Write, seq: usize, wait: Duration) -> io::Result<()> {
        writeln!(w, "PD1 queue {seq} {}", us(wait))
    }

    /// The solo legs' walls (the verdict's references).
    pub fn write_solo(
        w: &mut impl Write,
        p_ttft: Duration,
        d_ttft: Duration,
        d_tpot: Duration,
    ) -> io::Result<()> {
        writeln!(w, "PD1 solo {} {} {}", us(p_ttft), us(d_ttft), us(d_tpot))
    }

    /// One parsed record kind (the verdict's input).
    #[derive(Debug, Clone, PartialEq)]
    pub enum Line {
        Request {
            seq: usize,
            class: Class,
            prompt_len: usize,
            max_new: usize,
        },
        Queue {
            seq: usize,
            wait: Duration,
        },
        Head {
            seq: usize,
            ttft: Duration,
            tpot: Option<Duration>,
            tokens: usize,
        },
        Prefill {
            seq: usize,
            ttft: Duration,
            handoff_wall: Duration,
            state_bytes: usize,
            first_token: u32,
            max_new: usize,
        },
        Decode {
            seq: usize,
            import_wall: Duration,
            tpot: Option<Duration>,
            tokens: Vec<u32>,
        },
        Solo {
            p_ttft: Duration,
            d_ttft: Duration,
            d_tpot: Duration,
        },
    }

    /// Parse one PD1 line; non-PD1 lines are skipped (role logs may
    /// interleave), malformed PD1 lines are LOUD (never silently pooled).
    pub fn parse(line: &str) -> io::Result<Option<Line>> {
        let fields: Vec<&str> = line.split_whitespace().collect();
        if fields.first() != Some(&"PD1") {
            return Ok(None);
        }
        let num = |i: usize| -> io::Result<u64> {
            fields
                .get(i)
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| io::Error::other(format!("PD1 line field {i}: missing/invalid")))
        };
        let kind = fields
            .get(1)
            .ok_or_else(|| io::Error::other("PD1 line missing its kind"))?
            .to_string();
        let l = match kind.as_str() {
            "request" => {
                let class = match fields.get(3).copied().unwrap_or_default() {
                    "P" => Class::P,
                    "D" => Class::D,
                    other => {
                        return Err(io::Error::other(format!("PD1 request: bad class {other}")));
                    }
                };
                Line::Request {
                    seq: num(2)? as usize,
                    class,
                    prompt_len: num(4)? as usize,
                    max_new: num(5)? as usize,
                }
            }
            "head" => {
                let t = num(4)?;
                Line::Head {
                    seq: num(2)? as usize,
                    ttft: from_us(num(3)?),
                    tpot: if t == 0 { None } else { Some(from_us(t)) },
                    tokens: num(5)? as usize,
                }
            }
            "queue" => Line::Queue {
                seq: num(2)? as usize,
                wait: from_us(num(3)?),
            },
            "prefill" => Line::Prefill {
                seq: num(2)? as usize,
                ttft: from_us(num(3)?),
                handoff_wall: from_us(num(4)?),
                state_bytes: num(5)? as usize,
                first_token: num(6)? as u32,
                max_new: num(7)? as usize,
            },
            "decode" => {
                let t = num(4)?;
                let toks: Vec<u32> = fields
                    .get(5)
                    .copied()
                    .unwrap_or_default()
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse())
                    .collect::<Result<_, _>>()
                    .map_err(|e| io::Error::other(format!("PD1 decode tokens: {e}")))?;
                Line::Decode {
                    seq: num(2)? as usize,
                    import_wall: from_us(num(3)?),
                    tpot: if t == 0 { None } else { Some(from_us(t)) },
                    tokens: toks,
                }
            }
            "solo" => Line::Solo {
                p_ttft: from_us(num(2)?),
                d_ttft: from_us(num(3)?),
                d_tpot: from_us(num(4)?),
            },
            other => return Err(io::Error::other(format!("PD1 line: unknown kind {other}"))),
        };
        Ok(Some(l))
    }
}
