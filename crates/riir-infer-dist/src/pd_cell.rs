//! Issue 1327 — the PD-disaggregation (phase-split) topology-cell harness.
//!
//! The mixed-load goodput machinery the cell's booking spec names (H1–H4),
//! built over the EXISTING seams — no new dependency, no wire change to the
//! incumbent runners:
//!
//! - **H1 — the arrival-rate driver**: [`PoissonArrivals`] — a seeded
//!   (SplitMix64) Poisson process emitting [`Admission::Join`]s at rate R
//!   over a mixed workload (per-class prompt/generation shapes). It plugs
//!   into the T2.4 admission seam ([`crate::multi::run_head_multi_admit`])
//!   unchanged, so goodput is MEASURED, never asserted. Inter-arrival
//!   times are inverse-CDF exponential draws from the seeded stream — two
//!   instances with one seed replay one schedule (pinned by a gate).
//! - **H2 — per-stream TTFT/TPOT capture + SLO attainment + the rate
//!   sweep**: [`StreamRecord`] / [`Slo`] / [`attainment`] (the 90% bar is
//!   the DistServe goodput metric, first league-side use) and
//!   [`search_goodput`] (bisection over R against a caller-supplied run
//!   closure). [`join_phase_records`] is the capture join for the
//!   phase-split arms: TTFT from the prefill replica (the DistServe
//!   convention — the first token exists at the prefill instance), TPOT
//!   from the decode replica, joined by seq.
//! - **H3 — the phase-split seam**: [`run_phase_prefill`] (the prefill
//!   replica role: whole-model local prefill → the `HybridStateSegment`
//!   state snapshot → chunked handoff on new frame kinds) and
//!   [`run_phase_decode_host`] (the decode replica role: a reader thread
//!   assembles handoffs while the decode wave loop round-robins the
//!   imported streams — decode-only host, so the arm-(c) decode TPOT never
//!   carries prefill interference, and N concurrent decode streams
//!   reproduce the decode-batch curve the stage-2 model names as its one
//!   unmeasured input). The handoff payload is RAW state bytes over the
//!   Issue-028 codec (`SpecStage::snapshot_state`/`restore_state`,
//!   `MHS1`) — bit-exactness is the codec's own contract; the G1 gate
//!   pins the composed stream against the 1-box oracle.
//! - **H4 — the replication arm**: [`run_colocated_multi`] (the local
//!   wave engine over per-stream whole-model stages — arm (a)'s single
//!   host and each arm (d) replica's engine are THIS one loop) +
//!   [`dispatch_round_robin`] (the stream-to-replica partition — the
//!   honest null's trivial machinery).
//!
//! Protocol (additive frame kinds, one handoff in flight at a time):
//!
//! ```text
//! prefill replica                         decode replica (reader thread)
//! ── HandoffBegin {seq, prompt_len, first_token, max_new,
//!                 total_len, chunk_bytes, n_chunks} ──▶
//! ── HandoffChunk × n_chunks (raw MHS1 bytes) ───────▶ assembles, ACKs
//! ◀────────────── HandoffAck {seq} ──────────────────  (wire receipt)
//!                                                         │ mpsc
//!                                          decode wave loop imports + decodes
//! ── Shutdown ──────────────────────────────────────▶ drains, reports, exits
//! ```
//!
//! Honest scope notes: the ACK means WIRE RECEIPT — the decode-side
//! IMPORT wall is measured decoder-side and reported per stream (the G2
//! disclosure joins both halves by seq); handoffs serialize on the wire
//! in v1 (the prefiller is the M/D/1 model's single server; concurrent
//! prefills are a forwarder rung); `eos` does not cross the phase-split
//! wire in v1 (fixed `max_new` workloads only — the cell's classes are
//! shaped requests). The window-gated CELL (arms a–d at N = 3/4/6, the
//! decode-batch-curve leg, real-model G1) is the booking's; this module
//! is the harness it runs.

use std::io;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use crate::argmax_first;
use crate::multi::{Admission, AdmissionSource, MultiRequest};
use crate::runner::{HeadOptions, expect_kind, prefill_width, proto};
use crate::spec_fill::SpecStage;
use crate::stage::StageCompute;
use crate::transport::{FrameKind, Transport};

/// Handoff chunk payload cap. Well under the transport's per-frame
/// `MAX_BODY` (256 MiB); a 27B pp32k state (~1.9 GB over the bridge,
/// stage-2 model) rides ~240 chunks, never one frame.
pub const HANDOFF_CHUNK_BYTES: usize = 8 << 20;

/// The decode host's park interval while it has no imported stream and
/// the reader has not finished — the idle poll quantum. Bounded cost:
/// one wake per quantum against a ≥16 ms/token decode wave, ≤ ~1.2%
/// scheduling overhead at the widest, and zero while any stream is
/// active (the wave loop never parks mid-work).
const DECODE_HOST_PARK: Duration = Duration::from_micros(200);

// ─────────────────────────────────────────────────────────────────────────
// H1 — the seeded Poisson arrival driver
// ─────────────────────────────────────────────────────────────────────────

/// SplitMix64 — the house seeded-stream RNG (no crate dep). One `u64`
/// seed; `next_u64` is the pure avalanche step, everything else derives.
#[derive(Debug, Clone)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// `a..=b` inclusive, unbiased via rejection on the 64-bit stream
    /// (overflow-free: the accept zone is the largest multiple of `span`
    /// that fits `u64`, expressed through `u64::MAX % span`).
    pub fn next_range(&mut self, a: u64, b: u64) -> u64 {
        let span = b - a + 1;
        let reject_below = u64::MAX - (u64::MAX % span);
        loop {
            let x = self.next_u64();
            if x < reject_below {
                return a + x % span;
            }
        }
    }
}

/// One workload class of the mixed stream: the prompt length class, the
/// generation length class and the categorical weight (arrivals pick a
/// class by seeded cumulative weight).
#[derive(Debug, Clone)]
pub struct RequestClass {
    pub prompt_len: usize,
    pub max_new: usize,
    pub weight: u32,
}

impl RequestClass {
    pub fn new(prompt_len: usize, max_new: usize, weight: u32) -> Self {
        Self {
            prompt_len,
            max_new,
            weight,
        }
    }
}

/// The mixed workload the arrival driver materializes.
#[derive(Debug, Clone)]
pub struct WorkloadSpec {
    pub classes: Vec<RequestClass>,
    /// Token-id base seed: request k's prompt draws from
    /// `SplitMix64(token_seed ^ mix(k))` — deterministic, distinct.
    pub token_seed: u64,
    /// The prompt-token alphabet bound: ids draw from `0..max_token_id`.
    /// Set to the serving model's `vocab_size` — an out-of-range id
    /// panics the embedding lookup (by design, loud).
    pub max_token_id: u32,
}

impl WorkloadSpec {
    pub fn new(classes: Vec<RequestClass>, token_seed: u64, max_token_id: u32) -> Self {
        Self {
            classes,
            token_seed,
            max_token_id,
        }
    }
    fn pick_class(&self, rng: &mut SplitMix64) -> &RequestClass {
        let total: u64 = self.classes.iter().map(|c| c.weight as u64).sum();
        let mut roll = rng.next_range(0, total - 1);
        for c in &self.classes {
            let w = c.weight as u64;
            if roll < w {
                return c;
            }
            roll -= w;
        }
        self.classes.last().expect("non-empty classes")
    }
    fn request(&self, rng: &mut SplitMix64, k: usize) -> MultiRequest {
        let class = self.pick_class(rng);
        let mut toks = SplitMix64(self.token_seed ^ 0xA5A5_5A5A ^ (k as u64));
        let top = self.max_token_id.saturating_sub(1) as u64;
        let prompt = (0..class.prompt_len)
            .map(|_| toks.next_range(0, top) as u32)
            .collect();
        MultiRequest::new(prompt, class.max_new)
    }
}

/// Seeded Poisson arrivals over a mixed workload, as an
/// [`AdmissionSource`]. Inter-arrival = inverse-CDF exponential from the
/// seeded stream: `dt = -ln(u) / rate`, `u ∈ (0, 1]`; the k-th arrival
/// fires at offset `d_1 + … + d_k`.
///
/// Blocking contract (the seam's law): `poll` returns
/// [`Admission::Wait`] whenever the next arrival is in the future AND a
/// recently-emitted stream could still be outstanding — it never sleeps
/// over an active pass. Outside that conservative busy window it BLOCKS
/// until the next arrival (the engine's idle spin must not burn a core
/// across minute-scale gaps). The busy window is the caller's estimate ×
/// 1.5 — UNDER-estimating it can park the engine in `poll` while a
/// longer-than-estimated stream is still outstanding, so inflate.
pub struct PoissonArrivals {
    rng: SplitMix64,
    rate_per_s: f64,
    workload: WorkloadSpec,
    horizon: usize,
    /// Arrivals drawn from the trace so far, skipped ones included.
    drawn: usize,
    /// `(i, n)`: serve only the arrivals dealt to replica `i` of `n`.
    share: (usize, usize),
    /// The schedule's zero instant: the first `poll`, so building stages and
    /// dialing the peer never count as queue wait.
    epoch: Option<Instant>,
    /// Absolute offset of the NEXT arrival (Σ d_1..d_k after k emits).
    next_offset_s: f64,
    busy_window: Duration,
    busy_until: Instant,
    /// The offsets each arrival fired at (cumulative Σ d_1..d_k — the
    /// driver's own pacing record; the pure DELTAS live in
    /// [`PoissonArrivals::schedule`]).
    pub arrival_offsets: Vec<f64>,
    /// How long each emitted request had been due when `poll` handed it out
    /// (emission order) — the queue wait behind the engine's earlier work.
    pub queue_waits: Vec<Duration>,
    /// The materialized requests, in emission order — the cell driver's
    /// oracle join (per-stream identity vs the engine's reports).
    pub emitted_requests: Vec<MultiRequest>,
}

impl PoissonArrivals {
    /// `rate_per_s` — the offered load R (requests/second);
    /// `busy_estimate` — one request's worst-case residence (prefill +
    /// decode), ×1.5 applied here; `horizon` — total arrivals before
    /// [`Admission::Close`].
    pub fn new(
        seed: u64,
        rate_per_s: f64,
        workload: WorkloadSpec,
        horizon: usize,
        busy_estimate: Duration,
    ) -> Self {
        assert!(rate_per_s > 0.0, "PoissonArrivals: rate must be > 0");
        assert!(
            !workload.classes.is_empty(),
            "PoissonArrivals: empty classes"
        );
        let mut rng = SplitMix64(seed);
        let next_offset_s = Self::exp_sample(&mut rng, rate_per_s);
        Self {
            rng,
            rate_per_s,
            workload,
            horizon,
            drawn: 0,
            share: (0, 1),
            epoch: None,
            next_offset_s,
            busy_window: busy_estimate.mul_f64(1.5),
            busy_until: Instant::now(),
            arrival_offsets: Vec::new(),
            queue_waits: Vec::new(),
            emitted_requests: Vec::new(),
        }
    }
    /// Serve every `of`-th arrival of the trace, starting at `index`. Rate and
    /// horizon stay the whole system's, so `of` replicas with one seed split
    /// exactly the requests a single host would have received.
    pub fn with_share(mut self, index: usize, of: usize) -> Self {
        assert!(index < of, "PoissonArrivals: share {index} of {of}");
        self.share = (index, of);
        self
    }
    /// Consume the due arrival's draws and move to the next one.
    fn draw(&mut self) -> (f64, MultiRequest) {
        let offset = self.next_offset_s;
        let req = self.workload.request(&mut self.rng, self.drawn);
        self.drawn += 1;
        self.next_offset_s += Self::exp_sample(&mut self.rng, self.rate_per_s);
        (offset, req)
    }
    /// One inverse-CDF exponential draw: `dt = -ln(u)/rate`, `u ∈ (0, 1]`
    /// (`1.0 - next_f64()` maps [0,1) → (0,1], keeping `ln` finite).
    fn exp_sample(rng: &mut SplitMix64, rate: f64) -> f64 {
        let u = 1.0 - rng.next_f64();
        -u.ln() / rate
    }
    /// The seeded inter-arrival DELTA schedule, materialized (pure — no
    /// clock; the same stream `poll` consumes, draw for draw).
    pub fn schedule(seed: u64, rate_per_s: f64, n: usize) -> Vec<f64> {
        let mut rng = SplitMix64(seed);
        (0..n)
            .map(|_| Self::exp_sample(&mut rng, rate_per_s))
            .collect()
    }
}

impl AdmissionSource for PoissonArrivals {
    fn poll(&mut self) -> io::Result<Admission> {
        while self.drawn < self.horizon && self.drawn % self.share.1 != self.share.0 {
            self.draw();
        }
        if self.drawn >= self.horizon {
            return Ok(Admission::Close);
        }
        let due = *self.epoch.get_or_insert_with(Instant::now)
            + Duration::from_secs_f64(self.next_offset_s);
        let mut now = Instant::now();
        if now < due && now >= self.busy_until {
            // Idle with a future arrival: block until due (the engine is
            // parked in poll either way — sleeping here is the honest
            // idle posture, never a busy spin).
            let park = due.saturating_duration_since(now);
            if park > Duration::ZERO {
                thread::sleep(park);
            }
            now = Instant::now();
        }
        if now < due {
            // An active pass or a just-missed due: yield the pass.
            return Ok(Admission::Wait);
        }
        let (offset, req) = self.draw();
        self.arrival_offsets.push(offset);
        self.queue_waits.push(now.saturating_duration_since(due));
        self.emitted_requests.push(req.clone());
        self.busy_until = Instant::now() + self.busy_window;
        Ok(Admission::Join(req))
    }
}

// ─────────────────────────────────────────────────────────────────────────
// H2 — timing records, SLO attainment, the rate sweep
// ─────────────────────────────────────────────────────────────────────────

/// One request's serving record, the cell's joined unit (TTFT from the
/// prefill side, TPOT from the decode side; the colocated engine fills
/// both from its own wave loop).
#[derive(Debug, Clone, Default)]
pub struct StreamRecord {
    pub seq: usize,
    /// Wall to the first token (the DistServe convention: emitted at the
    /// prefill instance; the phase-split handoff does NOT block it).
    pub ttft: Option<Duration>,
    /// Mean per-token decode time over the DECODE-produced tokens
    /// (tokens 2..n — TTFT is excluded, the DistServe definition).
    pub tpot: Option<Duration>,
    pub tokens: usize,
    /// Scheduled arrival → service start. `ttft` starts at service.
    pub queue: Duration,
    /// Phase-split only: first token → decode-ready (state export, wire,
    /// wait for a stage, import). `tpot` starts after it.
    pub handoff: Duration,
}

impl StreamRecord {
    /// Whether the caller-visible latencies meet `slo`: the queue wait counts
    /// toward the first token, the handoff is spread over the later tokens.
    pub fn meets(&self, slo: &Slo) -> bool {
        let Some(ttft) = self.ttft else { return false };
        let later = self.tokens.saturating_sub(1).max(1) as u32;
        let tpot_ok = match self.tpot {
            Some(tpot) => tpot + self.handoff / later <= slo.max_tpot,
            None => self.tokens <= 1,
        };
        ttft + self.queue <= slo.max_ttft && tpot_ok
    }
}

/// The serving SLO pair the goodput bar attains.
#[derive(Debug, Clone, Copy)]
pub struct Slo {
    pub max_ttft: Duration,
    pub max_tpot: Duration,
}

/// Attainment census: how many records met BOTH SLO legs.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Attainment {
    pub total: usize,
    pub met: usize,
}

impl Attainment {
    /// The met fraction; an empty census reads 0.0 — never vacuous-pass.
    pub fn ratio(&self) -> f64 {
        match self.total {
            0 => 0.0,
            n => self.met as f64 / n as f64,
        }
    }
    pub fn meets(&self, bar: f64) -> bool {
        self.ratio() >= bar
    }
}

/// The SLO census over records. A `None` TPOT on a multi-token record is
/// a MISS (the SLO is BOTH legs; an unmeasured leg is not a pass); a
/// `None` TPOT on a ≤1-token record judges the TTFT leg alone (the
/// decode interval does not exist BY SHAPE — the cell's classes are
/// ≥ 2-token, so that arm is a disclosed degenerate).
pub fn attainment(records: &[StreamRecord], slo: &Slo) -> Attainment {
    let mut a = Attainment::default();
    for r in records {
        a.total += 1;
        a.met += r.meets(slo) as usize;
    }
    a
}

/// One probed rate of the goodput sweep.
#[derive(Debug, Clone, Copy)]
pub struct GoodputCell {
    pub rate: f64,
    pub attainment: Attainment,
}

impl GoodputCell {
    pub fn meets(&self, bar: f64) -> bool {
        self.attainment.meets(bar)
    }
}

/// The binary-search rate sweep: the max R whose attainment meets the
/// bar, under the monotone-load assumption (attainment decreases with R
/// — the M/D/1 shape; boundary noise is the caller's repeat budget).
/// `run(rate)` must be self-contained: fresh stages per probe, no state
/// carried between cells (a run that leaks state corrupts the sweep).
/// Returns `(best_rate, probed cells)`; `0.0` when the floor itself
/// fails the bar (no passing rate exists in the bracket).
pub fn search_goodput(
    mut run: impl FnMut(f64) -> io::Result<Attainment>,
    lo: f64,
    hi: f64,
    rounds: usize,
    bar: f64,
) -> io::Result<(f64, Vec<GoodputCell>)> {
    if !(lo > 0.0 && hi > lo) {
        return Err(proto(format!(
            "goodput sweep bounds ({lo}, {hi}) invalid — need 0 < lo < hi"
        )));
    }
    let mut cells = Vec::with_capacity(rounds);
    let first = run(lo)?;
    cells.push(GoodputCell {
        rate: lo,
        attainment: first,
    });
    if !first.meets(bar) {
        return Ok((0.0, cells));
    }
    let mut pass = lo;
    let mut fail = hi;
    for _ in 0..rounds {
        let mid = (pass + fail) / 2.0;
        let a = run(mid)?;
        let ok = a.meets(bar);
        cells.push(GoodputCell {
            rate: mid,
            attainment: a,
        });
        if ok {
            pass = mid;
        } else {
            fail = mid;
        }
        if fail - pass < (hi - lo) * 1e-3 {
            break;
        }
    }
    Ok((pass, cells))
}

/// The phase-split capture join by `seq`: TTFT from the prefill
/// replicas' reports, TPOT from the decode host's records.
pub fn join_phase_records(
    prefill: &[PrefillHandoffReport],
    decode: &[PhaseDecodeRecord],
) -> Vec<StreamRecord> {
    prefill
        .iter()
        .map(|p| {
            let d = decode.iter().find(|d| d.seq == p.seq);
            StreamRecord {
                seq: p.seq,
                ttft: Some(p.ttft),
                tpot: d.and_then(|d| d.tpot()),
                tokens: p.max_new,
                queue: Duration::ZERO,
                handoff: p.handoff_wall + d.map(|d| d.import_wall).unwrap_or_default(),
            }
        })
        .collect()
}

// ─────────────────────────────────────────────────────────────────────────
// H4 — the local wave engine (arm (a)'s host, arm (d)'s replica engine)
// ─────────────────────────────────────────────────────────────────────────

/// One stream's record through [`run_colocated_multi`].
#[derive(Debug, Clone)]
pub struct ColocatedRecord {
    pub seq: usize,
    pub generated: Vec<u32>,
    /// Wall to the first token (t0 at the engine's construction — all
    /// streams start together, the static-door shape).
    pub ttft: Duration,
    /// Instants of the DECODE-produced tokens (tokens 2..n).
    pub decode_instants: Vec<Instant>,
}

impl ColocatedRecord {
    pub fn tpot(&self) -> Option<Duration> {
        let n = self.decode_instants.len();
        match n {
            0 | 1 => None,
            n => Some(
                (*self.decode_instants.last().unwrap() - self.decode_instants[0]) / (n as u32 - 1),
            ),
        }
    }
    pub fn stream_record(&self) -> StreamRecord {
        StreamRecord {
            seq: self.seq,
            ttft: Some(self.ttft),
            tpot: self.tpot(),
            tokens: self.generated.len(),
            ..Default::default()
        }
    }
}

enum LocalPhase {
    Prefill { lo: usize },
    Feed,
    Done,
}

struct LocalStream {
    prompt: Vec<u32>,
    max_new: usize,
    chunk: usize,
    phase: LocalPhase,
    generated: Vec<u32>,
    t0: Instant,
    ttft: Option<Duration>,
    decode_instants: Vec<Instant>,
}

/// The local multi-stream engine: the T2.4 wave cadence (one work item
/// per non-done stream per pass, index order) over per-stream
/// WHOLE-MODEL stages on ONE host — no wire, compute + greedy sample in
/// place. This is arm (a)'s colocated host and each arm (d) replica's
/// engine. Per-stream arithmetic is untouched by the interleaving (each
/// stream owns its stage): the G1 bar is per-stream token identity to
/// the 1-box oracle.
///
/// Refuses the same shape errors the wire runner refuses (empty prompt,
/// capacity, chunk cap) so a workload that the wire arms would refuse
/// refuses here too.
pub fn run_colocated_multi<S: StageCompute + ?Sized>(
    stages: &mut [&mut S],
    reqs: &[MultiRequest],
    opts: HeadOptions,
) -> io::Result<Vec<ColocatedRecord>> {
    if stages.len() != reqs.len() {
        return Err(proto(format!(
            "stream table {} != request count {}",
            stages.len(),
            reqs.len()
        )));
    }
    let mut streams: Vec<LocalStream> = reqs
        .iter()
        .enumerate()
        .map(|(i, r)| {
            if r.prompt.is_empty() {
                return Err(proto(format!("stream {i}: empty prompt")));
            }
            let needed = r.prompt.len() + r.max_new.saturating_sub(1);
            if needed > stages[i].max_positions() {
                return Err(proto(format!(
                    "stream {i} needs {needed} positions > stage capacity {}",
                    stages[i].max_positions()
                )));
            }
            let chunk = prefill_width(r.prompt.len(), opts);
            if chunk > u16::MAX as usize {
                return Err(proto(format!(
                    "stream {i}: prefill chunk {chunk} > frame n_tok cap"
                )));
            }
            Ok(LocalStream {
                prompt: r.prompt.clone(),
                max_new: r.max_new,
                chunk,
                phase: LocalPhase::Prefill { lo: 0 },
                generated: Vec::with_capacity(r.max_new),
                t0: Instant::now(),
                ttft: None,
                decode_instants: Vec::new(),
            })
        })
        .collect::<io::Result<_>>()?;
    let empty: [f32; 0] = [];
    let mut rows = Vec::new();
    loop {
        let mut live = false;
        #[allow(clippy::needless_range_loop)]
        for i in 0..streams.len() {
            match streams[i].phase {
                LocalPhase::Done => continue,
                LocalPhase::Prefill { lo } => {
                    live = true;
                    let hi = (lo + streams[i].chunk).min(streams[i].prompt.len());
                    let last = hi == streams[i].prompt.len();
                    let prompt_len = streams[i].prompt.len();
                    if streams[i].chunk > 1 {
                        stages[i].prefill_chunk(
                            &streams[i].prompt[lo..hi],
                            &empty,
                            lo,
                            prompt_len,
                            last,
                            &mut rows,
                        );
                        if last {
                            let tok = argmax_first(&rows);
                            commit_token(&mut streams[i], tok, true);
                            streams[i].phase = next_phase(&streams[i]);
                        } else {
                            streams[i].phase = LocalPhase::Prefill { lo: hi };
                        }
                        rows.clear();
                    } else {
                        let tok_in = streams[i].prompt[lo];
                        let tok = argmax_first(stages[i].step(tok_in, lo, &empty));
                        if last {
                            commit_token(&mut streams[i], tok, true);
                            streams[i].phase = next_phase(&streams[i]);
                        } else {
                            streams[i].phase = LocalPhase::Prefill { lo: hi };
                        }
                    }
                }
                LocalPhase::Feed => {
                    live = true;
                    let pos = streams[i].prompt.len() + streams[i].generated.len() - 1;
                    let tok_in = *streams[i].generated.last().expect("Feed implies a token");
                    let tok = argmax_first(stages[i].step(tok_in, pos, &empty));
                    commit_token(&mut streams[i], tok, false);
                    streams[i].phase = next_phase(&streams[i]);
                }
            }
        }
        if !live {
            break;
        }
    }
    Ok(streams
        .into_iter()
        .enumerate()
        .map(|(seq, s)| ColocatedRecord {
            seq,
            generated: s.generated,
            ttft: s.ttft.unwrap_or_default(),
            decode_instants: s.decode_instants,
        })
        .collect())
}

fn commit_token(s: &mut LocalStream, tok: u32, first: bool) {
    if s.max_new > 0 {
        s.generated.push(tok);
    }
    if first {
        s.ttft = Some(s.t0.elapsed());
    } else {
        s.decode_instants.push(Instant::now());
    }
}

fn next_phase(s: &LocalStream) -> LocalPhase {
    let finished = s.max_new == 0 || s.generated.len() >= s.max_new;
    match finished {
        true => LocalPhase::Done,
        false => LocalPhase::Feed,
    }
}

/// H4 — the stream-to-replica partition (round-robin, order preserved).
/// The arm-(d) null: replicas are whole-request servers; the dispatch is
/// the only machinery.
pub fn dispatch_round_robin<T>(items: &[T], replicas: usize) -> Vec<Vec<&T>> {
    assert!(replicas > 0, "dispatch_round_robin: replicas must be > 0");
    let mut out: Vec<Vec<&T>> = (0..replicas).map(|_| Vec::new()).collect();
    for (i, item) in items.iter().enumerate() {
        out[i % replicas].push(item);
    }
    out
}

// ─────────────────────────────────────────────────────────────────────────
// H3 — the phase-split seam (handoff wire + the two replica roles)
// ─────────────────────────────────────────────────────────────────────────

/// The prefill replica's report for one request.
#[derive(Debug, Clone)]
pub struct PrefillHandoffReport {
    pub seq: usize,
    pub first_token: u32,
    pub prompt_len: usize,
    pub max_new: usize,
    /// Wall to the first token (local prefill only — the handoff is NOT
    /// inside this number; the DistServe convention).
    pub ttft: Duration,
    /// State export plus the wire: first token → ACK received.
    pub handoff_wall: Duration,
    /// Handoff bytes (the state segment) — disclosed per request (the G2
    /// diagnostics line's numerator).
    pub state_bytes: usize,
}

/// The decode host's record for one imported stream.
#[derive(Debug, Clone)]
pub struct PhaseDecodeRecord {
    pub seq: usize,
    pub generated: Vec<u32>,
    /// Instants of the DECODE-produced tokens (tokens 2..n — the first
    /// token was sampled at the prefill replica).
    pub decode_instants: Vec<Instant>,
    /// Receipt→restored wall (the reader's wire receipt instant anchors
    /// it; the ACK the prefill side sees is wire receipt, so THIS is the
    /// decode-side half of the handoff wall — the G2 disclosure joins
    /// both halves by seq).
    pub import_wall: Duration,
}

impl PhaseDecodeRecord {
    pub fn tpot(&self) -> Option<Duration> {
        let n = self.decode_instants.len();
        match n {
            0 | 1 => None,
            n => Some(
                (*self.decode_instants.last().unwrap() - self.decode_instants[0]) / (n as u32 - 1),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PhaseSplitOpts {
    pub handoff_chunk_bytes: usize,
}

impl Default for PhaseSplitOpts {
    fn default() -> Self {
        Self {
            handoff_chunk_bytes: HANDOFF_CHUNK_BYTES,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct HandoffHeader {
    seq: u32,
    prompt_len: u32,
    first_token: u32,
    max_new: u32,
    total_len: u64,
    chunk_bytes: u32,
    n_chunks: u32,
}

const HANDOFF_HDR_LEN: usize = 4 * 5 + 8 + 4;

impl HandoffHeader {
    fn encode(&self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.seq.to_le_bytes());
        out.extend_from_slice(&self.prompt_len.to_le_bytes());
        out.extend_from_slice(&self.first_token.to_le_bytes());
        out.extend_from_slice(&self.max_new.to_le_bytes());
        out.extend_from_slice(&self.total_len.to_le_bytes());
        out.extend_from_slice(&self.chunk_bytes.to_le_bytes());
        out.extend_from_slice(&self.n_chunks.to_le_bytes());
    }
    fn decode(bytes: &[u8]) -> io::Result<Self> {
        if bytes.len() != HANDOFF_HDR_LEN {
            return Err(proto(format!(
                "handoff-begin len {} != {HANDOFF_HDR_LEN}",
                bytes.len()
            )));
        }
        let rd32 = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let rd64 = |o: usize| u64::from_le_bytes(bytes[o..o + 8].try_into().unwrap());
        Ok(Self {
            seq: rd32(0),
            prompt_len: rd32(4),
            first_token: rd32(8),
            max_new: rd32(12),
            total_len: rd64(16),
            chunk_bytes: rd32(24),
            n_chunks: rd32(28),
        })
    }
}

/// The prefill replica role: whole-model local prefill of `prompt`
/// (chunked exactly as the wire runner chunks, [`prefill_width`]), the
/// greedy first token, then the one-shot state handoff. The caller
/// drives subsequent requests on the same connection serially (v1: one
/// handoff in flight — the M/D/1 prefiller) and sends
/// [`FrameKind::Shutdown`] when done.
pub fn run_phase_prefill<S, T>(
    stage: &mut S,
    link: &mut T,
    seq: usize,
    prompt: &[u32],
    max_new: usize,
    opts: HeadOptions,
    ps: PhaseSplitOpts,
) -> io::Result<PrefillHandoffReport>
where
    S: StageCompute + SpecStage + ?Sized,
    T: Transport,
{
    if prompt.is_empty() {
        return Err(proto("phase-split prefill: empty prompt".into()));
    }
    if max_new == 0 {
        return Err(proto(
            "phase-split prefill: max_new must be >= 1 (the handoff carries the \
             sampled first token; a zero-generation request has no decode leg)"
                .into(),
        ));
    }
    let needed = prompt.len() + max_new.saturating_sub(1);
    if needed > stage.max_positions() {
        return Err(proto(format!(
            "phase-split stream {seq} needs {needed} positions > stage capacity {}",
            stage.max_positions()
        )));
    }
    let t0 = Instant::now();
    let chunk = prefill_width(prompt.len(), opts);
    if chunk > u16::MAX as usize {
        return Err(proto(format!(
            "phase-split stream {seq}: prefill chunk {chunk} > frame n_tok cap"
        )));
    }
    let empty: [f32; 0] = [];
    let prompt_len = prompt.len();
    let mut rows = Vec::new();
    let first_token = if chunk > 1 {
        let mut logits = Vec::new();
        for lo in (0..prompt_len).step_by(chunk) {
            let hi = (lo + chunk).min(prompt_len);
            let last = hi == prompt_len;
            stage.prefill_chunk(&prompt[lo..hi], &empty, lo, prompt_len, last, &mut rows);
            if last {
                logits.extend_from_slice(&rows);
            }
            rows.clear();
        }
        argmax_first(&logits)
    } else {
        let mut out = 0u32;
        for (pos, &t) in prompt.iter().enumerate() {
            out = argmax_first(stage.step(t, pos, &empty));
        }
        out
    };
    let ttft = t0.elapsed();
    let ho_t0 = Instant::now();

    // The one-shot handoff: RAW state bytes (the MHS1 codec — the
    // Issue-940 fold order is the codec's own contract).
    let mut state = Vec::new();
    stage
        .snapshot_state(prompt_len, &mut state)
        .map_err(|e| proto(format!("phase-split snapshot: {e}")))?;
    let chunk_bytes = ps.handoff_chunk_bytes.max(1);
    let n_chunks = state.len().div_ceil(chunk_bytes).max(1) as u32;
    let hdr = HandoffHeader {
        seq: seq as u32,
        prompt_len: prompt_len as u32,
        first_token,
        max_new: max_new as u32,
        total_len: state.len() as u64,
        chunk_bytes: chunk_bytes as u32,
        n_chunks,
    };
    let mut body = Vec::with_capacity(HANDOFF_HDR_LEN);
    hdr.encode(&mut body);
    link.send_frame(FrameKind::HandoffBegin, &body)?;
    for c in state.chunks(chunk_bytes) {
        link.send_frame(FrameKind::HandoffChunk, c)?;
    }
    let mut buf = Vec::new();
    let kind = link.recv_frame_into(&mut buf)?;
    expect_kind(kind, FrameKind::HandoffAck)?;
    let ack_seq = match <[u8; 4]>::try_from(&buf[..]) {
        Ok([a, b, c, d]) => u32::from_le_bytes([a, b, c, d]),
        Err(_) => {
            return Err(proto(format!("handoff ack: {} bytes != 4", buf.len())));
        }
    };
    if ack_seq != seq as u32 {
        return Err(proto(format!("handoff ack seq {ack_seq} != {seq}")));
    }
    let handoff_wall = ho_t0.elapsed();
    Ok(PrefillHandoffReport {
        seq,
        first_token,
        prompt_len,
        max_new,
        ttft,
        handoff_wall,
        state_bytes: state.len(),
    })
}

enum ReaderSignal {
    Handoff {
        seq: usize,
        first_token: u32,
        prompt_len: usize,
        max_new: usize,
        state: Vec<u8>,
        arrived: Instant,
    },
    Done,
    /// The reader hit a wire/protocol error — its message, surfaced into
    /// the decode host's refusal (never a generic "reader died").
    Failed(String),
}

/// The decode replica's reader thread: assembles handoffs off the wire
/// (contiguous chunks — v1 handoffs serialize), ACKs at WIRE RECEIPT,
/// and hands assembled handoffs to the decode loop over mpsc. Exits on
/// [`FrameKind::Shutdown`].
fn handoff_reader<T: Transport + Send + 'static>(
    mut link: T,
    tx: mpsc::SyncSender<ReaderSignal>,
) -> io::Result<()> {
    let fail = |tx: &mpsc::SyncSender<ReaderSignal>, msg: String| {
        let _ = tx.send(ReaderSignal::Failed(msg));
    };
    let mut buf = Vec::new();
    loop {
        let kind = match link.recv_frame_into(&mut buf) {
            Ok(k) => k,
            Err(e) => {
                fail(&tx, format!("decode-host reader: recv failed: {e}"));
                return Err(e);
            }
        };
        match kind {
            FrameKind::Shutdown => {
                let _ = tx.send(ReaderSignal::Done);
                return Ok(());
            }
            FrameKind::HandoffBegin => {
                let hdr = match HandoffHeader::decode(&buf) {
                    Ok(h) => h,
                    Err(e) => {
                        fail(&tx, e.to_string());
                        return Err(e);
                    }
                };
                if hdr.prompt_len == 0 || hdr.max_new == 0 || hdr.total_len == 0 {
                    let msg = format!(
                        "handoff-begin seq {}: prompt_len {}, max_new {}, total {}",
                        hdr.seq, hdr.prompt_len, hdr.max_new, hdr.total_len
                    );
                    fail(&tx, msg.clone());
                    return Err(proto(msg));
                }
                if hdr.chunk_bytes == 0 || hdr.n_chunks == 0 {
                    let msg = format!(
                        "handoff-begin seq {}: chunk {}, n_chunks {}",
                        hdr.seq, hdr.chunk_bytes, hdr.n_chunks
                    );
                    fail(&tx, msg.clone());
                    return Err(proto(msg));
                }
                let expected_chunks = hdr.total_len.div_ceil(hdr.chunk_bytes as u64) as u32;
                if hdr.n_chunks != expected_chunks {
                    let msg = format!(
                        "handoff-begin seq {}: n_chunks {} != ceil(total/chunk) {expected_chunks}",
                        hdr.seq, hdr.n_chunks
                    );
                    fail(&tx, msg.clone());
                    return Err(proto(msg));
                }
                let mut state = Vec::with_capacity(hdr.total_len as usize);
                for _ in 0..hdr.n_chunks {
                    let k = match link.recv_frame_into(&mut buf) {
                        Ok(k) => k,
                        Err(e) => {
                            fail(&tx, format!("decode-host reader: chunk recv failed: {e}"));
                            return Err(e);
                        }
                    };
                    if let Err(e) = expect_kind(k, FrameKind::HandoffChunk) {
                        fail(&tx, e.to_string());
                        return Err(e);
                    }
                    state.extend_from_slice(&buf);
                }
                if state.len() as u64 != hdr.total_len {
                    let msg = format!(
                        "handoff seq {}: assembled {} bytes != total {}",
                        hdr.seq,
                        state.len(),
                        hdr.total_len
                    );
                    fail(&tx, msg.clone());
                    return Err(proto(msg));
                }
                // ACK at wire receipt; the import wall is decode-side.
                if let Err(e) = link.send_frame(FrameKind::HandoffAck, &hdr.seq.to_le_bytes()) {
                    fail(&tx, format!("decode-host reader: ack send failed: {e}"));
                    return Err(e);
                }
                let arrived = Instant::now();
                if tx
                    .send(ReaderSignal::Handoff {
                        seq: hdr.seq as usize,
                        first_token: hdr.first_token,
                        prompt_len: hdr.prompt_len as usize,
                        max_new: hdr.max_new as usize,
                        state,
                        arrived,
                    })
                    .is_err()
                {
                    return Err(proto("decode host: reader outlived the decode loop".into()));
                }
            }
            k => {
                let msg = format!("decode host: unexpected {k:?} frame");
                fail(&tx, msg.clone());
                return Err(proto(msg));
            }
        }
    }
}

struct DecodeStream {
    seq: usize,
    slot: usize,
    max_new: usize,
    pos: usize,
    prev: u32,
    generated: Vec<u32>,
    decode_instants: Vec<Instant>,
    import_wall: Duration,
}

/// The decode replica role: imports handoff states into per-stream
/// whole-model stages and round-robins ONE decode step per active
/// stream per wave — the decode-only host, so no prefill interference
/// ever touches the decode TPOT, and N concurrent streams reproduce the
/// decode-batch curve. A finished stream's stage is reused, so
/// `stages.len()` bounds CONCURRENT streams, not total ones; a handoff that
/// finds every stage busy waits, and the wait is part of its `import_wall`.
/// Exits after the reader thread saw Shutdown AND
/// every imported stream finished. Returns one record per handoff
/// (sorted by seq — join with the prefill reports by seq).
pub fn run_phase_decode_host<S, T>(stages: &mut [S], link: T) -> io::Result<Vec<PhaseDecodeRecord>>
where
    S: StageCompute + SpecStage,
    T: Transport + Send + 'static,
{
    if stages.is_empty() {
        return Err(proto("decode host: needs at least one stage".into()));
    }
    // Bounded: a state is GB-class, so the reader may hold one finished
    // handoff ahead of the free stages, never the whole backlog.
    let (tx, rx) = mpsc::sync_channel::<ReaderSignal>(1);
    let reader = thread::spawn(move || handoff_reader(link, tx));
    let empty: [f32; 0] = [];
    // Popped from the back: lowest index first.
    let mut free: Vec<usize> = (0..stages.len()).rev().collect();
    let mut active: Vec<DecodeStream> = Vec::new();
    let mut records: Vec<PhaseDecodeRecord> = Vec::new();
    let mut reader_done = false;
    loop {
        // Drain imports (non-blocking; FIFO). Done is the reader's LAST
        // signal and drops tx — once seen, the channel never answers
        // again, so drain only while !reader_done.
        while !reader_done && !free.is_empty() {
            match rx.try_recv() {
                Ok(ReaderSignal::Handoff {
                    seq,
                    first_token,
                    prompt_len,
                    max_new,
                    state,
                    arrived,
                }) => {
                    let slot = *free.last().expect("the loop guard holds a free stage");
                    // No reset on reuse: a restore replaces the recurrent state
                    // and the KV prefix, and decode never reads past `pos`.
                    stages[slot]
                        .restore_state(&state)
                        .map_err(|e| proto(format!("handoff seq {seq} restore: {e}")))?;
                    let import_wall = arrived.elapsed();
                    let mut ds = DecodeStream {
                        seq,
                        slot,
                        max_new,
                        pos: prompt_len,
                        prev: first_token,
                        generated: vec![first_token],
                        decode_instants: Vec::new(),
                        import_wall,
                    };
                    // max_new == 1: the handoff token IS the whole output.
                    if max_new <= 1 {
                        records.push(PhaseDecodeRecord {
                            seq: ds.seq,
                            generated: std::mem::take(&mut ds.generated),
                            decode_instants: Vec::new(),
                            import_wall: ds.import_wall,
                        });
                    } else {
                        free.pop();
                        active.push(ds);
                    }
                }
                Ok(ReaderSignal::Done) => {
                    reader_done = true;
                }
                Ok(ReaderSignal::Failed(msg)) => {
                    return Err(proto(format!("decode host: {msg}")));
                }
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    return Err(proto("decode host: reader thread panicked".into()));
                }
            }
        }
        if active.is_empty() {
            if reader_done {
                break;
            }
            thread::sleep(DECODE_HOST_PARK);
            continue;
        }
        // One decode wave: one step per active stream, seq order. The
        // step consumes the stage and the record together, so the index
        // walk is the borrow shape (both sides mutate per iteration).
        #[allow(clippy::needless_range_loop)]
        for i in 0..active.len() {
            let s = &mut active[i];
            let out = stages[s.slot].step(s.prev, s.pos, &empty);
            let tok = argmax_first(out);
            s.decode_instants.push(Instant::now());
            s.generated.push(tok);
            s.prev = tok;
            s.pos += 1;
        }
        // Retire finished streams after the pass (uniform wave size; a
        // retirement never reorders the survivors mid-wave).
        let mut still = Vec::with_capacity(active.len());
        for s in active.drain(..) {
            if s.generated.len() >= s.max_new {
                free.push(s.slot);
                records.push(PhaseDecodeRecord {
                    seq: s.seq,
                    generated: s.generated,
                    decode_instants: s.decode_instants,
                    import_wall: s.import_wall,
                });
            } else {
                still.push(s);
            }
        }
        active = still;
    }
    reader
        .join()
        .map_err(|_| proto("decode host: reader thread panicked".into()))??;
    records.sort_by_key(|r| r.seq);
    Ok(records)
}
