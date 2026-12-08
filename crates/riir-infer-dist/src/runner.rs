//! The two-role stage runtime (Plan 623 T2.2).
//!
//! Protocol, per connection:
//!
//! 1. head → tail `Handshake` (head's [`StageHandshake`]); tail verifies
//!    the pair (`verify_pair`: arch / geometry / artifact / dtype / range
//!    tiling) and replies with its own `Handshake`, which the head checks
//!    the same way. Any mismatch refuses LOUD before a single activation.
//! 2. head → tail `Begin` (`prompt_len`, the effective chunk width
//!    [`prefill_width`] — T2.3b).
//! 3. the prompt, in chunks of that width (1 = per position): every chunk but the last head → tail `Prefill` (no reply —
//!    the two stages overlap, T2.3a); the last chunk and every decode step:
//!    head → tail `Activation` ([`ActivationFrame`], f32, base `pos` +
//!    `n_tok` in the header) answered by tail → head `Token` (u32 LE, greedy
//!    first-index argmax over the tail's logits).
//! 4. head → tail `Shutdown`.
//!
//! With `prefill_chunk > 1` every prompt chunk rides
//! [`StageCompute::prefill_chunk`] on both stages (the GPU stage's batched
//! range prefill); decode steps always ride
//! [`StageCompute::step`]. Scope: one stream, one hop (T2.4 micro-batching
//! rides the same frames later).

use std::io;
use std::ops::Range;
use std::time::{Duration, Instant};

use riir_infer_core::multi_host::{ActivationFrame, FrameDtype};

use crate::argmax_first;
use crate::handshake;
use crate::stage::StageCompute;
use crate::transport::{self, FrameKind, Transport};

pub(crate) fn proto(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

pub(crate) fn expect_kind(got: FrameKind, want: FrameKind) -> io::Result<()> {
    match got == want {
        true => Ok(()),
        false => Err(proto(format!("expected {want:?} frame, got {got:?}"))),
    }
}

/// What the head observed for one generation.
#[derive(Debug, Clone, Default)]
pub struct HeadReport {
    /// Generated token ids (excluding the prompt).
    pub generated: Vec<u32>,
    /// Wall time of prompt ingestion (all prompt positions, incl. the
    /// first sampled token's round trip).
    pub prefill: Duration,
    /// Wall time of the decode loop (`generated.len() - 1` steps).
    pub decode: Duration,
    /// Speculative-fill instrumentation (T5.1): verify rounds executed and
    /// accepted-prefix tokens committed (sum of per-round m — the d_0 echo
    /// counts, so E[m] ≥ 1 whenever the echo holds). Zero on the ordinary
    /// runner path. Drives the acceptance-rate-weighted scoreboard row.
    pub spec_rounds: u64,
    pub spec_accepted: u64,
}

impl HeadReport {
    pub fn decode_tok_s(&self) -> f64 {
        let steps = self.generated.len().saturating_sub(1) as f64;
        match self.decode.as_secs_f64() > 0.0 {
            true => steps / self.decode.as_secs_f64(),
            false => 0.0,
        }
    }
}

/// Head-side knobs.
#[derive(Debug, Clone, Copy)]
pub struct HeadOptions {
    /// Requested prompt positions per prefill frame. `1` = the
    /// per-position protocol (T2.3a); `> 1` = chunked frames through
    /// [`StageCompute::prefill_chunk`] on both stages (T2.3b). The width
    /// actually used is [`prefill_width`]. The bin's GPU default is
    /// prompt-length-conditional (Bench 935): 128 below 2048, 512 at/above
    /// — the wire curve crosses in (1024, 2048).
    pub prefill_chunk: usize,
    /// Prompts shorter than this stay per-position. A batched chunk pays a
    /// fixed floor, but the right threshold depends on WHERE the stages
    /// run — Bench 909 measured both:
    ///
    /// - **Single box (one full-range Metal stage, Issue-1141+ posture):**
    ///   per-position 17.8 ms/token vs chunk floor ~0.49 s + 15.2 ms/tok;
    ///   chunking wins at EVERY measured P with the right width (1.17× at
    ///   P = 32, w = 16) — a single-box optimum would sit at 48 or below.
    /// - **The 2-box pipeline this runner serves (amo ⇄ bmo TB5, split
    ///   32, GPU both, ABBA):** at P = 64 per-position WINS ~8%
    ///   (per-position overlaps the stages per position, T2.3a; a whole-
    ///   prompt chunk serialises head-then-tail), while at P = 256
    ///   chunk-128 wins 1.47×. The crossover sits in (64, 256).
    ///
    /// 64 is therefore the pipeline-correct default: the single-box 48
    /// was MEASURED and DEMOTED (Bench 909 §ABBA) — a 48 default would
    /// lose the P ∈ [48, 64) cells on the wire.
    pub min_batched: usize,
    /// Stop generating once this id is produced (it is kept in the
    /// output). `None` = always generate `max_new`.
    pub eos: Option<u32>,
    /// T2.4 fused batch step (issue 1147): when every ready stream in a
    /// pass is a decode feed, hint the tail (BatchN) so it submits all
    /// the GPU chains before any readback, and drain the whole pass's
    /// replies. **Default OFF since the Bench-913 wire refutation**: on a
    /// 2-box pipeline the wave forfeits the head⇄tail GPU overlap that is
    /// the s=2 bubble-fill win (−52% aggregate decode window measured);
    /// the +39% loopback gain was single-GPU inter-chain idle removal.
    /// Arm it only for co-located (loopback) rigs.
    pub pair_decode: bool,
    /// riir-ai Issue 1147 B8: send BLOCK-EXACT `prefill_chunk` frames
    /// (`[c, c, …, rem]`) instead of evening them. Same frame count
    /// (`ceil(len / c)`), but every full frame is a whole ANE block, so the
    /// stage's ANE‖GPU channel split fires on it (an evened 100-token
    /// frame never matches a 128-token block). Set from
    /// [`crate::stage_gpu::ane_split_block`]; OFF by default.
    pub prefill_block_exact: bool,
    /// Plan 641 (issue 1263 T1): the full-width dist prefill body's
    /// compute-block width W_c. `None` (default) = the incumbent loop —
    /// one [`StageCompute::prefill_chunk`] call per wire frame. `Some(w_c)`
    /// = the head computes per-`w_c` BLOCK locally (the same batched body,
    /// wider GEMM — Bench 1250 §5(viii): the width effect is the whole
    /// 2-box penalty) and flushes the block's rows as the ordinary
    /// the wire-width frame sequence; the wire bytes are IDENTICAL to the
    /// incumbent loop, only the compute granularity moves. Clamped to the
    /// prompt (arm A's whole-prompt shape). The clamped width must be the
    /// whole prompt OR a multiple of the wire frame width — anything else
    /// would cut a frame at a block boundary and the tail's shape check
    /// would refuse mid-stream, so the admission refuses it up front
    /// (before `Begin`). Requires the `dist_full_width`
    /// feature + the PROMOTE-ONLY `RIIR_DIST_FULL_WIDTH` env on this box
    /// (the kernel's cap lift reads the same env); refuses typed otherwise.
    /// The multi-stream lane declines the posture (single-stream only).
    pub full_width_block: Option<usize>,
}

impl Default for HeadOptions {
    fn default() -> Self {
        Self {
            prefill_chunk: 1,
            min_batched: 64,
            eos: None,
            pair_decode: false,
            prefill_block_exact: false,
            full_width_block: None,
        }
    }
}

/// The chunk width a prompt of `prompt_len` actually rides: `1` (per
/// position) when chunking is off or the prompt is under
/// `min_batched`; else the requested chunk EVENED over the prompt
/// (`ceil(len / ceil(len / chunk))`), so no ragged tail chunk pays the
/// batched floor for a handful of tokens. The head sends it in `Begin`;
/// the oracle uses the same rule. (The bin's default requested width is
/// prompt-length-conditional since Bench 935 — 128 below 2048 tokens,
/// 512 at/above: the 2-box wire curve crosses in (1024, 2048), w128
/// owning the small-frame pipeline overlap (pp512 0.79× / pp1024 0.97×)
/// and w512 the wide-frame GEMM (pp2048 1.14× / pp4096 1.23×).)
/// [`HeadOptions::prefill_block_exact`] the width is `c` itself (capped at
/// the prompt), so the full frames are whole ANE blocks.
pub fn prefill_width(prompt_len: usize, opts: HeadOptions) -> usize {
    let c = opts.prefill_chunk.max(1);
    match (
        c == 1 || prompt_len < opts.min_batched.max(2),
        opts.prefill_block_exact,
    ) {
        (true, _) => 1,
        (false, true) => c.min(prompt_len),
        (false, false) => prompt_len.div_ceil(prompt_len.div_ceil(c)),
    }
}

/// Generation continues past `tok`?
fn keep_going(tok: u32, opts: HeadOptions) -> bool {
    opts.eos != Some(tok)
}

/// The prompt's prefill chunks at width `w`.
fn chunks(len: usize, w: usize) -> impl Iterator<Item = Range<usize>> {
    (0..len).step_by(w).map(move |lo| lo..(lo + w).min(len))
}

/// Plan 641 (issue 1263 T1) — the head's full-width admission (runs before
/// `Begin`, so a refusal never sends a frame):
///
/// - the CLAMPED block width must tile the prompt so every wire frame
///   keeps the incumbent shape: either the whole prompt (arm A — ONE
///   block, whose `chunks(prompt_len, w)` flush is exactly the incumbent
///   tiling) or a MULTIPLE of the wire frame width (block boundaries then
///   land on frame boundaries; the final partial block is whatever the
///   prompt leaves, same ragged tail as the incumbent). Any other width
///   would cut a frame at a block boundary and the tail's `want_tok`
///   shape check would refuse mid-stream — refused HERE instead;
/// - the working-set budget (the SAME formula the kernel's assert site
///   enforces per call — one home in riir-infer-gpu) must cover the
///   tail's prompt-length row store.
#[cfg(feature = "dist_full_width")]
fn full_width_head_admission(
    prompt_len: usize,
    hidden: usize,
    w_c: usize,
    wire_chunk: usize,
) -> io::Result<()> {
    let clamped = w_c.min(prompt_len.max(1));
    let wire = wire_chunk.max(1);
    if clamped < wire || (clamped != prompt_len && !clamped.is_multiple_of(wire)) {
        return Err(proto(format!(
            "full_width_block {w_c} must be a multiple of the wire frame width \
             {wire} (or the whole prompt {prompt_len}) — any other width \
             would cut a frame at a block boundary"
        )));
    }
    match riir_infer_gpu::dist_full_width_budget_refusal(
        prompt_len,
        hidden,
        riir_infer_gpu::dist_full_width_budget_bytes(),
    ) {
        Some(msg) => Err(proto(msg)),
        None => Ok(()),
    }
}

/// Wire bound of one activation frame carrying `n_rows` rows of `hidden`
/// f32: transport header + MAC + the [`ActivationFrame`] wire prefix + the
/// payload. The receiver reserves its buffers to this BEFORE the stream
/// starts (T2.1b preallocated frame buffers: the first chunked frame must
/// never be a mid-stream multi-MB realloc). Also the multi-stream
/// reservation bound (`multi.rs`, T2.4).
pub(crate) fn frame_bound(n_rows: usize, hidden: usize) -> usize {
    use riir_infer_core::multi_host::ActivationFrameHeader;
    transport::HDR_LEN
        + transport::MAC_LEN
        + ActivationFrameHeader::WIRE_PREFIX
        + 4 * n_rows * hidden
}

/// The per-leg scoreboard (`RIIR_DIST_STEP_TIMING=1`), shared by the
/// multi-stream lane and — Issue 1266 — the single-stream runner: the
/// pp32k residual attribution needs the PREFILL runner's own legs
/// (head pfwd/enc/send, tail recv/enc/pfwd/fwd/send), which the
/// decode-lane scoreboard never saw (the v3 run's green blank: the
/// struct lived only in `multi.rs::run_waves` while the probe drives
/// `runner.rs`). Same law: disarmed the only cost is one `bool` load
/// per site, `Instant::now` runs only when armed; `steps` counts the
/// role's own work units (frames on both roles here) and a flush
/// divides by it, so a `steps == 0` flush prints nothing rather than
/// NaN — emptiness is the harvest script's loud tripwire, never a
/// silent green.
pub(crate) struct StepTiming {
    pub(crate) armed: bool,
    t0: Instant,
    pub(crate) submit_ns: u64,
    pub(crate) finish_ns: u64,
    pub(crate) send_ns: u64,
    pub(crate) recv_ns: u64,
    pub(crate) fwd_ns: u64,
    pub(crate) pfwd_ns: u64,
    /// ActivationFrame encode (head) / decode (tail) — Issue 1266.
    pub(crate) enc_ns: u64,
    pub(crate) steps: u64,
}

impl StepTiming {
    fn with_armed(armed: bool) -> Self {
        Self {
            armed,
            t0: Instant::now(),
            submit_ns: 0,
            finish_ns: 0,
            send_ns: 0,
            recv_ns: 0,
            fwd_ns: 0,
            pfwd_ns: 0,
            enc_ns: 0,
            steps: 0,
        }
    }

    pub(crate) fn new() -> Self {
        static ARMED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let armed = *ARMED.get_or_init(|| {
            matches!(
                std::env::var("RIIR_DIST_STEP_TIMING").as_deref(),
                Ok("1") | Ok("true") | Ok("on")
            )
        });
        Self::with_armed(armed)
    }

    fn line(&self, role: &str) -> String {
        let n = self.steps as f64;
        let ms = |ns: u64| ns as f64 / 1e6;
        let per = |ns: u64| ms(ns) / n;
        format!(
            "step-timing[{role}]: n={} wall={:.1}ms submit={:.1} finish={:.1} send={:.1} recv={:.1} fwd={:.1} pfwd={:.1} enc={:.1} | per-step ms: submit {:.3} finish {:.3} send {:.3} recv {:.3} fwd {:.3}",
            self.steps,
            ms(self.t0.elapsed().as_nanos() as u64),
            ms(self.submit_ns),
            ms(self.finish_ns),
            ms(self.send_ns),
            ms(self.recv_ns),
            ms(self.fwd_ns),
            ms(self.pfwd_ns),
            ms(self.enc_ns),
            per(self.submit_ns),
            per(self.finish_ns),
            per(self.send_ns),
            per(self.recv_ns),
            per(self.fwd_ns),
        )
    }

    pub(crate) fn flush(&self, role: &str, force: bool) {
        if !self.armed || self.steps == 0 || (!force && !self.steps.is_multiple_of(64)) {
            return;
        }
        eprintln!("{}", self.line(role));
    }
}

#[inline]
pub(crate) fn t_now(armed: bool) -> Option<Instant> {
    armed.then(Instant::now)
}

#[inline]
pub(crate) fn t_add(t: Option<Instant>, bucket: &mut u64) {
    if let Some(t0) = t {
        *bucket += t0.elapsed().as_nanos() as u64;
    }
}

#[cfg(test)]
mod step_timing_tests {
    use super::StepTiming;

    #[test]
    fn disarmed_flush_is_a_no_op() {
        let mut st = StepTiming::with_armed(false);
        st.steps = 2;
        st.pfwd_ns = 1_000_000;
        st.flush("head", true);
    }

    #[test]
    fn zero_step_flush_never_divides() {
        let st = StepTiming::with_armed(true);
        st.flush("tail", true);
    }

    #[test]
    fn line_carries_the_buckets_and_the_role() {
        let mut st = StepTiming::with_armed(true);
        st.steps = 2;
        st.pfwd_ns = 1_500_000;
        st.enc_ns = 500_000;
        let line = st.line("head");
        assert!(line.starts_with("step-timing[head]: n=2 "), "{line}");
        assert!(line.contains("pfwd=1.5"), "{line}");
        assert!(line.contains("enc=0.5"), "{line}");
        // pfwd/enc ride the totals section only — the per-step list is the
        // decode cadence (submit/finish/send/recv/fwd), unchanged from the
        // multi-lane format the harvest greps.
        assert!(line.contains("recv 0.000"), "{line}");
    }
}

/// Head role: owns the token stream. Feeds `prompt`, then greedily
/// generates `max_new` tokens (the tail samples; the head embeds).
pub fn run_head<S: StageCompute + ?Sized, T: Transport>(
    stage: &mut S,
    link: &mut T,
    prompt: &[u32],
    max_new: usize,
) -> io::Result<HeadReport> {
    run_head_with(stage, link, prompt, max_new, HeadOptions::default())
}

/// [`run_head`] with explicit [`HeadOptions`].
pub fn run_head_with<S: StageCompute + ?Sized, T: Transport>(
    stage: &mut S,
    link: &mut T,
    prompt: &[u32],
    max_new: usize,
    opts: HeadOptions,
) -> io::Result<HeadReport> {
    if prompt.is_empty() {
        return Err(proto("empty prompt".into()));
    }
    // The last generated token is never fed back, so the sequence occupies
    // prompt + max_new - 1 positions.
    let needed = prompt.len() + max_new.saturating_sub(1);
    if needed > stage.max_positions() {
        return Err(proto(format!(
            "sequence needs {needed} positions > stage capacity {}",
            stage.max_positions()
        )));
    }
    let n_layer = stage.n_layer();
    // Plan 641 — the compiled-out arm refuses LOUD when its option is set
    // (never a silent ignore — the debug-lane law). The armed admission
    // runs below, BEFORE the handshake: a refusal never sends a frame, and
    // `prefill_width` needs only the options + the prompt, so the wire
    // width is computable this early.
    #[cfg(not(feature = "dist_full_width"))]
    if opts.full_width_block.is_some() {
        return Err(proto(
            "full_width_block set but the full-width arm is compiled out — \
             rebuild with --features dist_full_width"
                .into(),
        ));
    }
    let chunk = prefill_width(prompt.len(), opts);
    if chunk > u16::MAX as usize {
        return Err(proto(format!("prefill chunk {chunk} > frame n_tok cap")));
    }
    // Plan 641 — the armed admission: whole wire frames + the working-set
    // budget for the tail's prompt-length row store. BEFORE the handshake,
    // so a refusal never sends a frame.
    #[cfg(feature = "dist_full_width")]
    if let Some(w_c) = opts.full_width_block {
        full_width_head_admission(prompt.len(), stage.hidden_dim(), w_c, chunk)?;
    }
    let mut buf = Vec::new();
    handshake::encode(stage.handshake(), &mut buf);
    link.send_frame(FrameKind::Handshake, &buf)?;
    let kind = link.recv_frame_into(&mut buf)?;
    expect_kind(kind, FrameKind::Handshake)?;
    let tail_hs = handshake::decode(&buf).map_err(proto)?;
    tail_hs
        .verify_pair(stage.handshake(), n_layer)
        .map_err(|e| proto(format!("tail handshake refused: {e}")))?;
    if !tail_hs.range.is_last(n_layer) {
        return Err(proto(
            "PoC runner is 2-stage: tail must own the last layer".into(),
        ));
    }

    let mut begin = [0u8; 8];
    begin[..4].copy_from_slice(&(prompt.len() as u32).to_le_bytes());
    begin[4..].copy_from_slice(&(chunk as u32).to_le_bytes());
    link.send_frame(FrameKind::Begin, &begin)?;

    let mut frame = Vec::with_capacity(20 + 4 * chunk * stage.hidden_dim());
    let mut rows = Vec::new();
    let mut report = HeadReport::default();
    let mut st = StepTiming::new();
    let empty: [f32; 0] = [];
    let prompt_len = prompt.len();

    // `tokens` at `pos..` through this stage → one frame downstream. `kind`
    // is `Prefill` (no reply) or `Activation` (the tail answers with a
    // token). A prompt chunk under `chunk > 1` rides the batched prefill.
    let mut push = |stage: &mut S,
                    link: &mut T,
                    st: &mut StepTiming,
                    kind: FrameKind,
                    tokens: &[u32],
                    pos: usize| {
        let hidden = match (chunk > 1, pos < prompt_len) {
            (true, true) => {
                let t = t_now(st.armed);
                stage.prefill_chunk(tokens, &empty, pos, prompt_len, false, &mut rows);
                t_add(t, &mut st.pfwd_ns);
                rows.as_slice()
            }
            _ => {
                let t = t_now(st.armed);
                let hidden = stage.step(tokens[0], pos, &empty);
                t_add(t, &mut st.fwd_ns);
                hidden
            }
        };
        let t = t_now(st.armed);
        frame.clear();
        ActivationFrame::encode_into(
            0,
            pos as u32,
            tokens.len() as u16,
            hidden,
            FrameDtype::F32,
            &mut frame,
        );
        t_add(t, &mut st.enc_ns);
        let t = t_now(st.armed);
        let sent = link.send_frame(kind, &frame);
        t_add(t, &mut st.send_ns);
        st.steps += 1;
        sent
    };
    let mut recv_token = |link: &mut T, st: &mut StepTiming| -> io::Result<u32> {
        let t = t_now(st.armed);
        let kind = link.recv_frame_into(&mut buf)?;
        t_add(t, &mut st.recv_ns);
        expect_kind(kind, FrameKind::Token)?;
        let id: [u8; 4] = buf
            .as_slice()
            .try_into()
            .map_err(|_| proto(format!("token frame len {} != 4", buf.len())))?;
        Ok(u32::from_le_bytes(id))
    };

    // Pipelined prefill: no round trip until the last prompt chunk.
    let t0 = Instant::now();
    match opts.full_width_block {
        // Plan 641 block driver: compute per-W_c BLOCK locally (the SAME
        // batched body at the caller's width — the width effect is the
        // whole 2-box penalty, Bench 1250 §5(viii)), then flush the
        // block's rows as the ordinary wire-width frame sequence. The
        // frame bytes, order and kinds are IDENTICAL to the incumbent loop
        // below — only the compute granularity moves, so the tail cannot
        // tell which posture the head ran. Local frame/row staging: the
        // `push` closure below owns the outer pair for the decode loop;
        // the block rows are the one large buffer, reserved ONCE.
        Some(w_c) => {
            let w_c = w_c.min(prompt_len);
            let hidden = stage.hidden_dim();
            let mut bframe = Vec::with_capacity(20 + 4 * chunk * hidden);
            let mut block_rows = Vec::with_capacity(w_c * hidden);
            for b in chunks(prompt_len, w_c) {
                let t = t_now(st.armed);
                stage.prefill_chunk(
                    &prompt[b.clone()],
                    &empty,
                    b.start,
                    prompt_len,
                    false,
                    &mut block_rows,
                );
                t_add(t, &mut st.pfwd_ns);
                debug_assert_eq!(
                    block_rows.len(),
                    b.len() * hidden,
                    "block call returned wrong row count for {b:?}"
                );
                for s in chunks(b.len(), chunk) {
                    let pos = b.start + s.start;
                    let kind = match pos + s.len() == prompt_len {
                        true => FrameKind::Activation,
                        false => FrameKind::Prefill,
                    };
                    let t = t_now(st.armed);
                    bframe.clear();
                    ActivationFrame::encode_into(
                        0,
                        pos as u32,
                        s.len() as u16,
                        &block_rows[s.start * hidden..s.end * hidden],
                        FrameDtype::F32,
                        &mut bframe,
                    );
                    t_add(t, &mut st.enc_ns);
                    let t = t_now(st.armed);
                    link.send_frame(kind, &bframe)?;
                    t_add(t, &mut st.send_ns);
                    st.steps += 1;
                }
                block_rows.clear();
            }
        }
        None => {
            let last_lo = (prompt.len() - 1) / chunk * chunk;
            for c in chunks(prompt.len(), chunk) {
                let kind = match c.start == last_lo {
                    true => FrameKind::Activation,
                    false => FrameKind::Prefill,
                };
                push(stage, link, &mut st, kind, &prompt[c.clone()], c.start)?;
            }
        }
    }
    let mut next = recv_token(link, &mut st)?;
    report.prefill = t0.elapsed();
    if max_new > 0 {
        report.generated.push(next);
    }
    let t1 = Instant::now();
    for i in 1..max_new {
        if !keep_going(next, opts) {
            break;
        }
        push(
            stage,
            link,
            &mut st,
            FrameKind::Activation,
            &[next],
            prompt.len() + i - 1,
        )?;
        next = recv_token(link, &mut st)?;
        st.flush("head", false);
        report.generated.push(next);
    }
    report.decode = t1.elapsed();
    st.flush("head", true);
    link.send_frame(FrameKind::Shutdown, &[])?;
    Ok(report)
}

/// Tail role: serves one head connection until `Shutdown`. `on_logits`
/// sees every position's logits (the G1 gate captures them; the CLI
/// passes a no-op). The full-width block posture resolves through this
/// box's envs ([`TailBlock::FromEnv`]) — use [`run_tail_block`] for an
/// explicit posture.
pub fn run_tail<S: StageCompute + ?Sized, T: Transport>(
    stage: &mut S,
    link: &mut T,
    on_logits: impl FnMut(usize, &[f32]),
) -> io::Result<usize> {
    run_tail_block(stage, link, on_logits, TailBlock::FromEnv)
}

/// Plan 641 (issue 1263 T1) — where the tail's full-width block width
/// comes from.
///
/// - [`TailBlock::FromEnv`] — production: resolve through this box's
///   PROMOTE-ONLY envs (`dist_full_width` feature off = incumbent,
///   always). The tail derives its own width — width-identity (a block
///   call at any width is bit-identical to the same rows through the
///   incumbent per-frame calls) makes ASYMMETRIC arming (head armed, tail
///   not, or different widths) correct.
/// - [`TailBlock::Explicit`] — the test seam: an explicit width, no env
///   read (the env helpers parse once per process; a test cannot arm one).
///   A width below the wire frame width rounds UP to whole frames (a block
///   can only complete on a frame boundary — the shape law, not a retune).
/// - [`TailBlock::Incumbent`] — force the per-frame cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TailBlock {
    FromEnv,
    Explicit(usize),
    Incumbent,
}

/// The tail's own block width from THIS box's envs.
#[cfg(feature = "dist_full_width")]
fn full_width_tail_block_from_env(prompt_len: usize) -> Option<usize> {
    if !riir_infer_gpu::dist_full_width_armed() {
        return None;
    }
    Some(
        riir_infer_gpu::dist_full_width_block_width()
            .unwrap_or(prompt_len)
            .min(prompt_len),
    )
}

#[cfg(not(feature = "dist_full_width"))]
fn full_width_tail_block_from_env(_prompt_len: usize) -> Option<usize> {
    None
}

/// [`run_tail`] with an explicit [`TailBlock`].
pub fn run_tail_block<S: StageCompute + ?Sized, T: Transport>(
    stage: &mut S,
    link: &mut T,
    mut on_logits: impl FnMut(usize, &[f32]),
    block: TailBlock,
) -> io::Result<usize> {
    let n_layer = stage.n_layer();
    let mut buf = Vec::new();
    let kind = link.recv_frame_into(&mut buf)?;
    expect_kind(kind, FrameKind::Handshake)?;
    let head_hs = handshake::decode(&buf).map_err(proto)?;
    stage
        .handshake()
        .verify_pair(&head_hs, n_layer)
        .map_err(|e| proto(format!("head handshake refused: {e}")))?;
    if !head_hs.range.is_first() {
        return Err(proto("PoC runner is 2-stage: head must own layer 0".into()));
    }
    handshake::encode(stage.handshake(), &mut buf);
    link.send_frame(FrameKind::Handshake, &buf)?;

    let hidden_dim = stage.hidden_dim();
    let mut hidden = Vec::with_capacity(hidden_dim);
    let mut out = Vec::new();
    let mut steps = 0usize;
    let kind = link.recv_frame_into(&mut buf)?;
    expect_kind(kind, FrameKind::Begin)?;
    let (prompt_len, chunk) = match buf.as_slice() {
        [a, b, c, d, e, f, g, h] => (
            u32::from_le_bytes([*a, *b, *c, *d]) as usize,
            u32::from_le_bytes([*e, *f, *g, *h]) as usize,
        ),
        _ => return Err(proto(format!("begin frame len {} != 8", buf.len()))),
    };
    if prompt_len == 0 || chunk == 0 {
        return Err(proto(format!(
            "begin: prompt_len {prompt_len}, chunk {chunk}"
        )));
    }
    // T2.1b: the activation frames are bounded by `chunk × hidden` —
    // preallocate the receive buffer and the hidden staging to the bound
    // so no frame reallocs mid-stream.
    let bound = frame_bound(chunk, hidden_dim);
    buf.reserve(bound);
    hidden.reserve(chunk.saturating_mul(hidden_dim));
    // Plan 641 — resolve the block posture, budget-check the row store and
    // reserve it ONCE from `prompt_len` (the T2.1b law extended; the
    // pp32k×5120 store is 671 MB, inside the default 1 GiB budget). The
    // store then REUSES its capacity across blocks (clear, never shrink).
    let block = match block {
        TailBlock::Incumbent => None,
        TailBlock::FromEnv => full_width_tail_block_from_env(prompt_len),
        TailBlock::Explicit(w) => Some(w),
    };
    // A block can only complete on a WHOLE frame boundary — round the width
    // UP to whole frames (the shape law, not a retune: frames are the
    // arrival unit, so any width between two boundaries could never fire).
    // The whole-prompt width (arm A) skips the round-up.
    let block = block.map(|w_c| {
        if w_c >= prompt_len {
            w_c
        } else {
            w_c.div_ceil(chunk) * chunk
        }
    });
    let mut st = StepTiming::new();
    let mut store = Vec::new();
    let mut block_pos = 0usize;
    if let Some(w_c) = block {
        #[cfg(feature = "dist_full_width")]
        if let Some(msg) = riir_infer_gpu::dist_full_width_budget_refusal(
            prompt_len,
            hidden_dim,
            riir_infer_gpu::dist_full_width_budget_bytes(),
        ) {
            return Err(proto(msg));
        }
        store.reserve(w_c.min(prompt_len) * hidden_dim);
    }
    loop {
        let t = t_now(st.armed);
        let reply = match link.recv_frame_into(&mut buf)? {
            FrameKind::Shutdown => {
                st.flush("tail", true);
                return Ok(steps);
            }
            FrameKind::Activation => true,
            FrameKind::Prefill => false,
            k => return Err(proto(format!("unexpected {k:?} frame mid-stream"))),
        };
        t_add(t, &mut st.recv_ns);
        let t = t_now(st.armed);
        let hdr = ActivationFrame::decode_into(&buf, &mut hidden).map_err(proto)?;
        t_add(t, &mut st.enc_ns);
        let pos = hdr.pos as usize;
        let n_tok = hdr.n_tok as usize;
        // A prompt chunk spans exactly what the head's chunking produces;
        // every other frame is one position.
        let chunked = chunk > 1 && pos < prompt_len;
        let want_tok = match chunked {
            true => chunk.min(prompt_len - pos),
            false => 1,
        };
        if n_tok != want_tok || hidden.len() != n_tok * hidden_dim {
            return Err(proto(format!(
                "activation shape {n_tok}×{} != {want_tok}×{hidden_dim} at pos {pos}",
                hidden.len() / n_tok.max(1)
            )));
        }
        // The stage cache is position-ordered: a skipped or repeated pos
        // would silently corrupt the KV/GDN state.
        if pos != steps {
            return Err(proto(format!("activation pos {pos} != expected {steps}")));
        }
        if pos + n_tok > stage.max_positions() {
            return Err(proto(format!(
                "activation span {pos}+{n_tok} > stage capacity {}",
                stage.max_positions()
            )));
        }
        // Plan 641 — the block posture: accumulate the decoded rows and run
        // ONE block call per W_c rows (the same batched body at the tail's
        // own width — width-identity keeps it bit-identical to the
        // incumbent per-frame calls). Block calls ascend in `base_pos` so
        // the KV/GDN state carries exactly as the chunk driver's law
        // requires. The reply frame always completes the final block, so
        // the reply cadence the head observes is unchanged. Decode frames
        // (`chunked == false`) keep the incumbent per-position cadence —
        // the block posture never mixes the two call shapes on one stage.
        if let (true, Some(w_c)) = (chunked, block) {
            if store.is_empty() {
                block_pos = pos;
            }
            store.extend_from_slice(&hidden);
            let have_rows = store.len() / hidden_dim;
            let block_rows = w_c.min(prompt_len - block_pos);
            if have_rows == block_rows || reply {
                let t = t_now(st.armed);
                stage.prefill_chunk(&[], &store, block_pos, prompt_len, reply, &mut out);
                t_add(t, &mut st.pfwd_ns);
                if reply {
                    let last = block_pos + have_rows - 1;
                    on_logits(last, out.as_slice());
                    let id = argmax_first(&out);
                    let t = t_now(st.armed);
                    link.send_frame(FrameKind::Token, &id.to_le_bytes())?;
                    t_add(t, &mut st.send_ns);
                }
                store.clear();
            }
            steps += n_tok;
            st.steps += 1;
            st.flush("tail", false);
            continue;
        }
        let logits = match chunked {
            true => {
                let t = t_now(st.armed);
                stage.prefill_chunk(&[], &hidden, pos, prompt_len, reply, &mut out);
                t_add(t, &mut st.pfwd_ns);
                out.as_slice()
            }
            false => {
                let t = t_now(st.armed);
                let logits = stage.step(0, pos, &hidden);
                t_add(t, &mut st.fwd_ns);
                logits
            }
        };
        if reply {
            let last = pos + n_tok - 1;
            on_logits(last, logits);
            let id = argmax_first(logits);
            let t = t_now(st.armed);
            link.send_frame(FrameKind::Token, &id.to_le_bytes())?;
            t_add(t, &mut st.send_ns);
        } else if !chunked {
            on_logits(pos, logits);
        }
        steps += n_tok;
        st.steps += 1;
        st.flush("tail", false);
    }
}

/// The 1-box reference: the same greedy loop over ONE full-range stage
/// (`LayerRange::full`), no wire. The G1 oracle for [`run_head`].
pub fn run_local<S: StageCompute + ?Sized>(
    stage: &mut S,
    prompt: &[u32],
    max_new: usize,
) -> Vec<u32> {
    run_local_with(stage, prompt, max_new, HeadOptions::default())
}

/// [`run_local`] at the same prefill chunking a [`run_head_with`] uses —
/// the oracle for a chunked 2-stage run. Timing-only sibling of
/// [`run_local_with`]: the report carries the prefill/decode windows so
/// the fits-one-box comparator is the DECODE rate (the same window the
/// pipeline arm prints), never the prefill-diluted end-to-end number.
#[derive(Debug, Clone)]
pub struct LocalReport {
    pub generated: Vec<u32>,
    pub prefill: std::time::Duration,
    pub decode: std::time::Duration,
}

impl LocalReport {
    pub fn decode_tok_s(&self) -> f64 {
        self.generated.len().saturating_sub(1) as f64 / self.decode.as_secs_f64().max(1e-9)
    }
}

pub fn run_local_with_report<S: StageCompute + ?Sized>(
    stage: &mut S,
    prompt: &[u32],
    max_new: usize,
    opts: HeadOptions,
) -> LocalReport {
    let empty: [f32; 0] = [];
    let chunk = prefill_width(prompt.len(), opts);
    let mut out = Vec::with_capacity(max_new);
    let mut next = 0u32;
    let prefill_t = std::time::Instant::now();
    match chunk {
        1 => {
            for (pos, &tok) in prompt.iter().enumerate() {
                next = argmax_first(stage.step(tok, pos, &empty));
            }
        }
        _ => {
            let mut logits = Vec::new();
            for c in chunks(prompt.len(), chunk) {
                let last = c.end == prompt.len();
                stage.prefill_chunk(
                    &prompt[c.clone()],
                    &empty,
                    c.start,
                    prompt.len(),
                    last,
                    &mut logits,
                );
            }
            next = argmax_first(&logits);
        }
    }
    let prefill = prefill_t.elapsed();
    let decode_t = std::time::Instant::now();
    if max_new > 0 {
        out.push(next);
    }
    for i in 1..max_new {
        if !keep_going(next, opts) {
            break;
        }
        next = argmax_first(stage.step(next, prompt.len() + i - 1, &empty));
        out.push(next);
    }
    let decode = decode_t.elapsed();
    LocalReport {
        generated: out,
        prefill,
        decode,
    }
}

pub fn run_local_with<S: StageCompute + ?Sized>(
    stage: &mut S,
    prompt: &[u32],
    max_new: usize,
    opts: HeadOptions,
) -> Vec<u32> {
    run_local_with_report(stage, prompt, max_new, opts).generated
}
