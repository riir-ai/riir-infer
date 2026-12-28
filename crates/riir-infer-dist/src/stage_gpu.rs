//! GPU stage (Metal / CubeCL) over the Plan 623 T1.5 range seams of
//! [`TernaryDeltanetGpuForward`] — `forward_range_dispatch` +
//! `set_hidden_state` / `read_hidden_state` / `set_pos`. The range funnel
//! dispatches the same kernels in the same order as the 1-box funnel, so a
//! GPU-GPU pipeline is bit-identical to the 1-box GPU forward (T1.5 G1).
//!
//! Capacity (Plan 623 T2.2c): hand it a SCOPED load
//! ([`crate::stage::stage_scope`]) and the forwarder uploads — and
//! allocates recurrent/KV state for — only this stage's layers (+ embed on
//! the first stage, `lm_head` on the last). Remaining PoC cost: each
//! handoff round-trips the hidden via a host `Vec`.

use std::sync::Arc;

use riir_infer_core::deltanet::{HybridCache, QwenDeltaNetTernaryWeights};
use riir_infer_core::multi_host::{HybridStateSegment, LayerRange, StageHandshake};
use riir_infer_core::types::{kv_dim, Config};
// Plan-623 T3.4: the async readback surface (block_on + DynFut re-exported
// from riir-infer-gpu — the future resolves to the f32 vector directly, so
// this crate never names a cubecl type).
use riir_infer_gpu::cubecl_runtime::CubeCLContext;
use riir_infer_gpu::ternary_deltanet_gpu_forward::SharedGpuWeights;
use riir_infer_gpu::{block_on, DynFut, TernaryDeltanetGpuForward};
use riir_infer_gpu::{MemoryPoolsConfig, MemoryPoolsPreset};

use crate::spec_fill::SpecStage;
use crate::stage::{require_coverage, ternary_handshake, ArtifactIdentity, StageCompute};

pub struct TernaryGpuStage {
    /// i1335 arm v3: `Option` so the armed session release can DROP the
    /// forward BEFORE the pool release and the rebuild (v2's
    /// construct-then-assign let the new construction re-grab the freed
    /// pool slices before cleanup ran — the pages were never fully free and
    /// only ~5 GB of ~31 GB released; bench 1344 cells_v2). Present after
    /// `new` returns and after every armed reset; every access goes through
    /// [`Self::fwd`] (the expect is the invariant, never a silent fallback).
    fwd: Option<TernaryDeltanetGpuForward>,
    // Plan 641 measures actual dispatches per block. Construction alone cannot prove routing.
    #[cfg(all(
        feature = "dist_full_width",
        feature = "prefill_f16b",
        target_os = "macos"
    ))]
    trace_width: bool,
    weights: Arc<QwenDeltaNetTernaryWeights>,
    /// The device weight set this stage shares with its siblings; `None` = the
    /// forward uploaded its own. A rebuild must reuse it, or it would add a copy.
    shared: Option<SharedGpuWeights>,
    /// The stage's own config copy — the state-staging cache shapes from
    /// it (the SpecStage impl, Issue 1327; the forwarder's config field
    /// is pub(crate) to riir-infer-gpu).
    config: Config,
    range: LayerRange,
    n_layer: u32,
    n_embd: usize,
    vocab: usize,
    max_positions: usize,
    handshake: StageHandshake,
    out: Vec<f32>,
    tok_scratch: Vec<usize>,
    /// Plan-623 T3.4: the readback future armed by
    /// [`StageCompute::schedule_async_finish`] right after this stage's
    /// chain enqueue — its resolution IS the "chain done" signal value.
    /// `None` (the demote posture, `RIIR_DIST_ASYNC_FINISH=0`) makes
    /// `step_finish` take the synchronous read.
    pending_read: Option<DynFut<Vec<f32>>>,
    /// i1335 arm v3 — the ORIGINAL construction baseline (available video
    /// memory at this stage's first `new`): the rebuilt forward's own
    /// baseline is a mid-peak read (the old forward is still alive during a
    /// construct-then-assign) and reads ~26 GiB where the true clean-floor
    /// baseline is ~68 GiB — the v2 census's retained term was invalid for
    /// exactly that reason (bench 1344 cells_v2).
    orig_baseline: Option<u64>,
}

// A memory_usage query synchronizes with the server. Keep it out of timing
// runs, even when session release itself is armed. Report the raw counters
// so the external reader can compare against the original construction.
fn report_allocator(ctx: &CubeCLContext, range: LayerRange, phase: &str) {
    if std::env::var_os("RIIR_DIST_ALLOCATOR_CENSUS").as_deref() != Some(std::ffi::OsStr::new("1"))
    {
        return;
    }
    match ctx.client().memory_usage() {
        Ok(usage) => eprintln!(
            "[dist-allocator] layers=[{},{}) phase={phase} live={} padding={} reserved={} allocations={}",
            range.lo,
            range.hi,
            usage.bytes_in_use,
            usage.bytes_padding,
            usage.bytes_reserved,
            usage.number_allocs
        ),
        Err(error) => eprintln!(
            "[dist-allocator] layers=[{},{}) phase={phase} unavailable={error:?}",
            range.lo, range.hi
        ),
    }
    // Read after CubeCL's synchronizing query. Without wgpu/counters the
    // API returns zeros, so an all-zero series cannot establish ownership.
    #[cfg(target_os = "macos")]
    if let Some(device) = ctx.wgpu_device() {
        let hal = device.get_internal_counters().hal;
        eprintln!(
            "[dist-metal] layers=[{},{}) phase={phase} buffers={} requested_bytes={}",
            range.lo,
            range.hi,
            hal.buffers.read(),
            hal.buffer_memory.read()
        );
    }
}

impl TernaryGpuStage {
    /// The invariant accessor: the forward is present after `new` and after
    /// every armed release (the rebuild runs in-sequence); an absent forward
    /// is a bug, so the expect is loud — never a silent fallback.
    fn fwd(&mut self) -> &mut TernaryDeltanetGpuForward {
        self.fwd
            .as_mut()
            .expect("TernaryGpuStage forward invariant: present after new and after armed release")
    }

    /// The shared-reference twin for `&self` contexts (the SpecStage
    /// snapshot/read paths): same invariant, immutable borrow.
    fn fwd_ref(&self) -> &TernaryDeltanetGpuForward {
        self.fwd
            .as_ref()
            .expect("TernaryGpuStage forward invariant: present after new and after armed release")
    }
    /// `config.block_size` is the position capacity: clamp it to the
    /// sequence bound BEFORE calling (the Issue-994 VRAM gate refuses the
    /// loader's context-sized default).
    pub fn new(
        config: &Config,
        weights: Arc<QwenDeltaNetTernaryWeights>,
        range: LayerRange,
        identity: ArtifactIdentity,
    ) -> Result<Self, String> {
        Self::build(config, weights, None, range, identity)
    }

    /// [`Self::new`] over a device weight set shared with other stages of the
    /// same load (`shared` must be uploaded from these `weights`).
    pub fn with_shared_weights(
        config: &Config,
        weights: Arc<QwenDeltaNetTernaryWeights>,
        shared: SharedGpuWeights,
        range: LayerRange,
        identity: ArtifactIdentity,
    ) -> Result<Self, String> {
        Self::build(config, weights, Some(shared), range, identity)
    }

    fn forward_of(
        ctx: &CubeCLContext,
        config: &Config,
        weights: &QwenDeltaNetTernaryWeights,
        shared: Option<&SharedGpuWeights>,
    ) -> TernaryDeltanetGpuForward {
        match shared {
            Some(s) => TernaryDeltanetGpuForward::with_shared_weights(ctx, config, weights, s),
            None => TernaryDeltanetGpuForward::new(ctx, config, weights),
        }
    }

    fn build(
        config: &Config,
        weights: Arc<QwenDeltaNetTernaryWeights>,
        shared: Option<SharedGpuWeights>,
        range: LayerRange,
        identity: ArtifactIdentity,
    ) -> Result<Self, String> {
        range.validate(config.n_layer as u32)?;
        require_coverage(&weights, range, config.n_layer as u32)?;
        let ctx = CubeCLContext::new().map_err(|e| format!("GPU init: {e:?}"))?;
        // Issue 1146 rung 2a (promoted, Bench 920): route the prefill GEMMs
        // through the tensor zero-copy path (falls through to simdgroup per
        // site on failure). `RIIR_DIST_METAL_TENSOR=0` demotes for A/Bs.
        #[cfg(target_os = "macos")]
        riir_infer_gpu::set_prefill_use_metal_tensor_zerocopy(
            std::env::var("RIIR_DIST_METAL_TENSOR").as_deref() != Ok("0"),
        );
        // Issue 1146 rung 2b (promoted, Bench 923): compile the tensor GEMM's
        // matmul2d with relaxed precision — a LOSSY surface, so it is scoped
        // to the dist stage where its quality read was taken (per-family KL
        // max <= 3.83e-6 nats, top-1 16/16 x4, 256-token greedy streams
        // identical x4); the substrate default stays OFF so the league
        // harness and every bit-exact gate keep the incumbent bytes. Must run
        // BEFORE the forwarder compiles its pipelines.
        // `RIIR_DIST_METAL_TENSOR_RELAXED=0` demotes.
        #[cfg(target_os = "macos")]
        riir_infer_gpu::gemm_ternary_metal_tensor::set_metal_tensor_relaxed_precision(
            std::env::var("RIIR_DIST_METAL_TENSOR_RELAXED").as_deref() != Ok("0"),
        );
        // Issue 1146 ladder 4(c) (promoted, Bench 934): route prefill
        // attention through the matmul2d tensor arm for routable shapes
        // (head_dim 256, cache >= 64; any failure falls through to the
        // CubeCL chain). LOSSY-class like relaxed, so dist-scoped the same
        // way: per-family KL max 6.67e-7 nats, top-1 16/16 x4, e2e G1
        // streams identical; wins grow with length (1.046x pp512, 1.483x
        // pp4096, 1.953x pp32768). Substrate stays opt-in (league +
        // bit-exact gates keep the incumbent bytes). Prefill-only by
        // construction — decode never routes through the selector.
        // `RIIR_DIST_PREFILL_ATTN_TENSOR=0` demotes.
        #[cfg(target_os = "macos")]
        riir_infer_gpu::set_prefill_attn_metal_tensor(
            std::env::var("RIIR_DIST_PREFILL_ATTN_TENSOR").as_deref() != Ok("0"),
        );
        // Issue 1225: the f16-B serving twin (feature `prefill_f16b`) —
        // **PROMOTED default-ON in THIS serving lane** (T4 delegated-owner
        // verdict AGREE 2026-11-16: G1 Bench 1224 no-family-demotes + G2
        // Bench 1225 5.91%/65.59% e2e NET sign-consistent + G3/G4 by
        // construction; modelless-clean). `RIIR_PREFILL_F16B=0` (the exact
        // literal) is DEMOTE-ONLY: it restores the incumbent f32-B route
        // byte-identically. Unset (or any other value) reads the promoted
        // default ON. The substrate latch stays opt-in (the lossy-surface
        // scoping law — every bit-exact gate off this lane keeps the
        // incumbent bytes). `RIIR_PREFILL_F16B_FAMILIES` (comma site names)
        // narrows the route — the T1 decider's per-family demote axis.
        // `RIIR_PREFILL_F16B_TAP=1` / `RIIR_PREFILL_F16B_PLACEBO=1` are the
        // walk's instrument arms (tap = serialize-and-tally, never timing;
        // placebo = the unpatched control body). MUST run BEFORE the
        // forwarder compiles its pipelines (the twin's body is a
        // construction-time posture).
        #[cfg(feature = "prefill_f16b")]
        {
            riir_infer_gpu::set_f16b_route(
                std::env::var("RIIR_PREFILL_F16B").as_deref() != Ok("0"),
            );
            // i1226 F2: the producer-writes-f16 shadow — **PROMOTED
            // default-ON in THIS serving lane** (delegated-owner verdict
            // AGREE WITH CONDITIONS 2026-11-19: Bench 1245 GAIN 1.04% pp4096
            // / 0.31% pp32k sign-consistent with C == B byte-identical e2e,
            // so the twin's G1 retention carries unchanged; G3/G4 by
            // construction; the chunk-128 + ragged-tail identity cell is the
            // condition (b) record). `RIIR_PREFILL_F16B_PRODUCER=0` (the
            // exact literal) is DEMOTE-ONLY: every twin site casts again,
            // byte-identically. It rides the route — no route, no shadow.
            riir_infer_gpu::set_f16b_producer(
                std::env::var("RIIR_PREFILL_F16B_PRODUCER").as_deref() != Ok("0"),
            );
            riir_infer_gpu::set_f16b_tap(
                std::env::var("RIIR_PREFILL_F16B_TAP").as_deref() == Ok("1"),
            );
            riir_infer_gpu::set_f16b_placebo(
                std::env::var("RIIR_PREFILL_F16B_PLACEBO").as_deref() == Ok("1"),
            );
            if let Ok(list) = std::env::var("RIIR_PREFILL_F16B_FAMILIES") {
                use riir_infer_gpu::ternary_deltanet_gpu_forward::PrefillSite;
                let mut mask = 0u64;
                for name in list.split(',') {
                    let name = name.trim();
                    let site = [
                        PrefillSite::AttnQ,
                        PrefillSite::AttnKv,
                        PrefillSite::AttnOutProj,
                        PrefillSite::GdnQkv,
                        PrefillSite::GdnZ,
                        PrefillSite::GdnA,
                        PrefillSite::GdnB,
                        PrefillSite::GdnOutProj,
                        PrefillSite::FfnGate,
                        PrefillSite::FfnUp,
                        PrefillSite::FfnDown,
                    ]
                    .into_iter()
                    .find(|s| s.name() == name)
                    .unwrap_or_else(|| {
                        panic!("RIIR_PREFILL_F16B_FAMILIES: unknown site name {name:?}")
                    });
                    mask |= site.bit();
                }
                riir_infer_gpu::set_f16b_site_mask(mask);
            }
        }
        // riir-ai Issue 1147 B8 (opt-in `ane_split`): the ANE‖GPU channel
        // split at the dist frame width — measured 1.154× at a 128-token
        // frame in this lane's `production` posture. Armed BEFORE
        // construction (registration compiles the block width in).
        #[cfg(all(feature = "ane_split", target_os = "macos", target_arch = "aarch64"))]
        {
            use riir_infer_gpu::ane_prefill::channel_split as split;
            let block = ane_split_block();
            split::set_prefill_ane_channel_split(block.is_some());
            if let Some(b) = block {
                split::set_prefill_ane_channel_split_block(b);
            }
        }
        let orig_baseline = ctx.available_video_memory();
        if riir_infer_core::multi_host::env_arms_session_release(
            std::env::var("RIIR_DIST_SESSION_RELEASE").ok().as_deref(),
        ) {
            report_allocator(&ctx, range, "baseline");
        }
        let fwd = Self::forward_of(&ctx, config, &weights, shared.as_ref());
        Ok(Self {
            fwd: Some(fwd),
            #[cfg(all(
                feature = "dist_full_width",
                feature = "prefill_f16b",
                target_os = "macos"
            ))]
            trace_width: std::env::var("RIIR_DIST_TRACE_WIDTH").as_deref() == Ok("1"),
            weights,
            shared,
            config: config.clone(),
            range,
            n_layer: config.n_layer as u32,
            n_embd: config.n_embd,
            vocab: config.vocab_size,
            max_positions: config.block_size,
            handshake: ternary_handshake(identity, range),
            out: Vec::new(),
            tok_scratch: Vec::new(),
            pending_read: None,
            orig_baseline,
        })
    }

    /// i1335 T1+T2 — the session-boundary arm behind the promote-only env
    /// (`RIIR_DIST_SESSION_RELEASE`, exact `1`/`true`/`on` via the ONE-home
    /// core matcher; the env is read FRESH per call, so a test can arm
    /// mid-process). Arm v3 (bench 1344 cells_v2's verdict): DROP-FIRST —
    /// take the forward out and drop it (every forward-held handle frees:
    /// the prefill body's caches, the q8 prefill scratch, the f16b shadow
    /// pool, the Metal tensor GEMM caches), flush, ONE explicit
    /// `memory_cleanup` (the vendored Issue-712 patch: fully-free pool
    /// pages return to the driver), probe read, THEN rebuild from the
    /// Arc-shared weights (~5–8 s per boundary). v2's construct-then-assign
    /// order let the new construction re-grab the freed slices before
    /// cleanup ran — only ~5 GB of ~31 GB released; the drop-first order is
    /// the whole difference. A fresh forward is bit-identical by the
    /// fresh-stage determinism leg, so the G1 class carries. The census
    /// reads the stage's ORIGINAL construction baseline (the rebuilt
    /// forward's own is a mid-peak read); the released delta + the
    /// retained-above-baseline term are the live-holder verdict. Unarmed:
    /// nothing runs (the incumbent reset byte-identically).
    fn session_release(&mut self) {
        if !riir_infer_core::multi_host::env_arms_session_release(
            std::env::var("RIIR_DIST_SESSION_RELEASE").ok().as_deref(),
        ) {
            return;
        }
        let ctx = match CubeCLContext::new() {
            Ok(c) => c,
            Err(e) => {
                eprintln!("[session-release] census probe unavailable ({e:?}) — release skipped");
                return;
            }
        };
        // i1374 (verdict-scoped): the bind-group clear rides THIS release
        // window only, DEMOTE-ONLY `RIIR_DIST_SESSION_RELEASE_CLEAR_BG`
        // (exact `0` = the incumbent no-clear; unset = clear, the promoted
        // default per bench 1404 + the delegated verdict). The vendor static
        // defaults false, so ordinary cleanups outside this window never
        // clear; the setter restores false at the window's end (after the
        // cleanup retries). The census line names the state.
        let bg_clear = std::env::var("RIIR_DIST_SESSION_RELEASE_CLEAR_BG").as_deref() != Ok("0");
        riir_infer_gpu::set_bind_group_cache_clear_on_cleanup(bg_clear);
        let before = ctx.available_video_memory();
        report_allocator(&ctx, self.range, "before_drop");
        // Arm v3 — drop FIRST: the field goes None across the release (the
        // invariant is re-established by the rebuild below; the expect in
        // [`Self::fwd`] fires if any code ran in between, which it cannot —
        // this fn is the only caller in the window).
        let old = self.fwd.take();
        drop(old);
        // The pool release (flush → explicit cleanup → probe read) — the
        // same machinery as v1, now on an empty forward set so every
        // forward-held page IS fully free.
        {
            let _ = ctx.client().flush();
            ctx.client().memory_cleanup();
            let probe = ctx.client().empty(4);
            let _ = ctx.client().read_one(probe);
        }
        let after_drop = ctx.available_video_memory();
        report_allocator(&ctx, self.range, "after_cleanup");
        // Arm v4 (i1335 T4, bench 1344's named next lever) — the pool REBUILD:
        // cleanup returns only FULLY-FREE pages, so pages holding any committed
        // sub-slice survive it (the process-global ~18-28 GB retention bench
        // 1344 cells_v3 measured). Rebuilding the dynamic pools discards their
        // page structures wholesale — every page not carrying a live slice goes
        // back to the driver. The preset is the DEFAULT SubSlices layout, so
        // the arm is layout-neutral by construction (rebuild, never retune).
        // `false` = a lagging GC pin still holds a live slice; the client doc's
        // retry pattern: drain (flush + cleanup + probe) and retry, bounded.
        let pools = MemoryPoolsConfig::Preset(MemoryPoolsPreset::SubSlices);
        let mut rebuilt = ctx.client().configure_memory_pools(&pools);
        let mut rebuild_attempts = 1;
        while !rebuilt && rebuild_attempts < 3 {
            let _ = ctx.client().flush();
            ctx.client().memory_cleanup();
            let probe = ctx.client().empty(4);
            let _ = ctx.client().read_one(probe);
            rebuilt = ctx.client().configure_memory_pools(&pools);
            rebuild_attempts += 1;
        }
        // The release window ends here — restore the vendor default so an
        // ordinary cleanup (the forward's cadence, tests, other crates) never
        // clears the cache.
        riir_infer_gpu::set_bind_group_cache_clear_on_cleanup(false);
        let after_pool_rebuild = ctx.available_video_memory();
        self.fwd = Some(Self::forward_of(
            &ctx,
            &self.config,
            &self.weights,
            self.shared.as_ref(),
        ));
        let after = ctx.available_video_memory();
        let baseline = self.orig_baseline;
        let mib = |v: Option<u64>| match v {
            Some(b) => format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)),
            None => "n/a".to_string(),
        };
        let released = match (before, after_drop) {
            (Some(b), Some(a)) if a >= b => {
                format!("{:.1} MiB", (a - b) as f64 / (1024.0 * 1024.0))
            }
            _ => "n/a".to_string(),
        };
        let retained = match (baseline, after) {
            (Some(b), Some(a)) if b > a => format!("{:.1} MiB", (b - a) as f64 / (1024.0 * 1024.0)),
            (Some(_), Some(_)) => "0.0 MiB".to_string(),
            _ => "n/a".to_string(),
        };
        let pool_released = match (after_drop, after_pool_rebuild) {
            (Some(b), Some(a)) if a >= b => {
                format!("{:.1} MiB", (a - b) as f64 / (1024.0 * 1024.0))
            }
            _ => "n/a".to_string(),
        };
        eprintln!(
            "[session-release] layers [{},{}): avail {} → {} after drop+cleanup (released {}) → {} after pool-rebuild (v4 released {}, rebuilt {rebuilt} in {rebuild_attempts} attempt(s)) → {} after rebuild · construction baseline {} (retained-above-baseline {}) · forward REBUILT (drop-first + pool-rebuild) · bind-group cache {} · armed by RIIR_DIST_SESSION_RELEASE",
            self.range.lo,
            self.range.hi,
            mib(before),
            mib(after_drop),
            released,
            mib(after_pool_rebuild),
            pool_released,
            mib(after),
            mib(baseline),
            retained,
            if bg_clear {
                "cleared pre-cleanup (demote RIIR_DIST_SESSION_RELEASE_CLEAR_BG=0)"
            } else {
                "clear DEMOTED (RIIR_DIST_SESSION_RELEASE_CLEAR_BG=0)"
            },
        );
    }
}

/// The ANE block width this stage's channel split compiles, or `None` when
/// the split is off (feature `ane_split` absent, not Apple silicon, or
/// `RIIR_DIST_ANE_SPLIT=0`). `RIIR_DIST_ANE_SPLIT_BLOCK` overrides the
/// default 128 — which must equal the head's `--prefill-chunk` for full
/// frames to be whole blocks (riir-ai Issue 1147 B8).
pub fn ane_split_block() -> Option<usize> {
    let compiled = cfg!(all(
        feature = "ane_split",
        target_os = "macos",
        target_arch = "aarch64"
    ));
    match compiled && std::env::var("RIIR_DIST_ANE_SPLIT").as_deref() != Ok("0") {
        false => None,
        true => Some(
            std::env::var("RIIR_DIST_ANE_SPLIT_BLOCK")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(ANE_SPLIT_DEFAULT_BLOCK),
        ),
    }
}

/// The dist frame width (`--prefill-chunk` default on gpu) — one frame =
/// one ANE block.
pub const ANE_SPLIT_DEFAULT_BLOCK: usize = 128;

/// Plan-623 T3.4 demote hatch: any non-1 value restores the synchronous
/// readback cadence byte-identically (the repo's env convention — unset is
/// ARMED).
fn async_finish_armed() -> bool {
    std::env::var("RIIR_DIST_ASYNC_FINISH").as_deref() != Ok("0")
}

impl StageCompute for TernaryGpuStage {
    fn handshake(&self) -> &StageHandshake {
        &self.handshake
    }
    fn n_layer(&self) -> u32 {
        self.n_layer
    }
    fn hidden_dim(&self) -> usize {
        self.n_embd
    }
    fn vocab_size(&self) -> usize {
        self.vocab
    }
    fn max_positions(&self) -> usize {
        self.max_positions
    }

    /// Issue 1266 T3: delegate to the forward's full per-layer state reset
    /// (KV + DeltaNet recurrent state, poison-checked at the pool).
    /// i1335 T1/T2: behind the promote-only `RIIR_DIST_SESSION_RELEASE`,
    /// the reset is followed by the retained-allocation census + the pool
    /// release (flush + one explicit `memory_cleanup` — fully-free pages
    /// return to the driver). Unarmed: the incumbent reset byte-identically.
    fn reset_state(&mut self) {
        self.fwd().reset_state();
        self.session_release();
    }
    fn step(&mut self, token: u32, pos: usize, input: &[f32]) -> &[f32] {
        self.step_submit(token, pos, input);
        self.step_finish()
    }

    fn step_submit(&mut self, token: u32, pos: usize, input: &[f32]) {
        self.fwd().set_pos(pos);
        // Split borrows: the forward is taken out of the Option field
        // directly so `&self.weights` / `self.range` stay borrowable (the
        // accessor's &mut self would conflict — E0502/E0503). The Option is
        // Some at every use site (the invariant); a None here is the same
        // loud expect the accessor carries.
        let (is_first, n_embd, range) = (self.range.is_first(), self.n_embd, self.range);
        let fwd = self
            .fwd
            .as_mut()
            .expect("TernaryGpuStage forward invariant: present after new and after armed release");
        match is_first {
            true => fwd.set_input_token(&self.weights, token as usize),
            false => fwd.set_hidden_state(&input[..n_embd]),
        }
        // Enqueue only — the readback happens in `step_finish`. The fused
        // batch submits every stream's chain before any readback, so the
        // shared queue runs the chains back to back with no inter-chain
        // idle (T2.4).
        fwd.forward_range_dispatch(range);
    }

    fn step_finish(&mut self) -> &[f32] {
        // T3.4: resolve the future armed at enqueue time when present — the
        // wait is the same GPU-completion wait the sync read would do, but
        // the staged copy was enqueued FIFO-after THIS stage's chain (not
        // after every later chain), and the next stream's chain runs under
        // the convert work below. Same kernel sequence, same bytes —
        // scheduling only.
        if let Some(fut) = self.pending_read.take() {
            self.out = block_on(fut);
            return &self.out[..self.n_embd];
        }
        let (out, width) = match self.range.is_last(self.n_layer) {
            true => (self.fwd().read_logits(), self.vocab),
            false => (self.fwd().read_hidden_state(), self.n_embd),
        };
        self.out = out;
        &self.out[..width]
    }

    fn schedule_async_finish(&mut self) {
        // The demote posture (and the LAST stage — logits have no async arm
        // in this unit) keep the synchronous read.
        if !async_finish_armed() || self.range.is_last(self.n_layer) {
            return;
        }
        self.pending_read = Some(self.fwd().read_hidden_state_fut());
    }

    /// The batched range prefill (`prefill_range_chunk`): one dispatch
    /// chain per chunk instead of one decode step per position — the
    /// weights stream once per chunk, not once per token.
    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        input: &[f32],
        base_pos: usize,
        prompt_len: usize,
        want_logits: bool,
        out: &mut Vec<f32>,
    ) {
        self.tok_scratch.clear();
        self.tok_scratch.extend(tokens.iter().map(|&t| t as usize));
        let hidden_in = match self.range.is_first() {
            true => None,
            false => Some(input),
        };
        // Split borrows (the accessor's &mut self conflicts with
        // &self.tok_scratch / self.range — E0502/E0503); the Option is Some
        // at every use site (the invariant).
        let (tok_scratch, range) = (&self.tok_scratch, self.range);
        let fwd = self
            .fwd
            .as_mut()
            .expect("TernaryGpuStage forward invariant: present after new and after armed release");
        // The forwarder hands back an owned readback — move it, no copy.
        #[cfg(all(
            feature = "dist_full_width",
            feature = "prefill_f16b",
            target_os = "macos"
        ))]
        let before = self.trace_width.then(|| {
            (
                fwd.f16b_route_dispatch_counts(),
                riir_infer_gpu::attention_prefill_metal_tensor::prefill_attn_metal_tensor_launch_count(),
            )
        });
        *out = fwd.prefill_range_chunk(
            tok_scratch,
            hidden_in,
            base_pos,
            prompt_len,
            range,
            want_logits,
        );
        #[cfg(all(
            feature = "dist_full_width",
            feature = "prefill_f16b",
            target_os = "macos"
        ))]
        if let Some(((plain, twin), attn)) = before {
            let (end_plain, end_twin) = fwd.f16b_route_dispatch_counts();
            eprintln!(
                "[width-dispatch] {base_pos} {} {} {} {}",
                hidden_in.map_or(tokens.len(), |h| h.len() / self.n_embd),
                end_plain - plain,
                end_twin - twin,
                riir_infer_gpu::attention_prefill_metal_tensor::prefill_attn_metal_tensor_launch_count()
                    - attn
            );
        }
    }
}

/// Issue 1327 — the phase-split handoff's GPU seat: snapshot rides the
/// forwarder's `download_state_to_hybrid_cache` → the `MHS1` codec;
/// restore rides the codec → `upload_state_from_hybrid_cache`. Both
/// halves are the round-trip paths the codec's bit-exactness contract
/// already covers (the handoff payload is the SAME bytes the CPU lane
/// moves — no new wire format). The staging cache is the BOUNDED variant
/// (the Issue-929 lesson: the unbounded variant commits block_size KV per
/// attention layer — a >100 GiB abort class on a 64-layer model) sized to
/// THIS stage's `max_positions`, which the real-phase cell clamps to the
/// sequence bound at construction (the Issue-994 VRAM gate); the codec's
/// restore_into refuses a staging cache smaller than the segment's rows.
/// The fill_pos rides the codec header via the cache's own tracker.
/// NOTE the snapshot covers the FULL stage window (`self.range`): the
/// phase-split seat is a whole-model replica — a partial-range stage
/// snapshotting here would hand off only its own layers, and the decode
/// host's restore would refuse (a range/shape mismatch at the codec —
/// loud, by construction).
impl SpecStage for TernaryGpuStage {
    fn snapshot_state(&self, cursor: usize, out: &mut Vec<u8>) -> Result<(), String> {
        let mut cache = HybridCache::with_layer_types_bounded(
            &self.config,
            &self.weights.layer_types,
            self.max_positions(),
        );
        self.fwd_ref()
            .download_state_prefix_to_hybrid_cache(&mut cache, cursor);
        out.clear();
        HybridStateSegment::encode_into(
            &cache,
            &self.weights.layer_types,
            self.range,
            kv_dim(&self.config),
            cursor,
            out,
        )
    }

    fn restore_state(&mut self, bytes: &[u8]) -> Result<(), String> {
        let mut cache = HybridCache::with_layer_types_bounded(
            &self.config,
            &self.weights.layer_types,
            self.max_positions(),
        );
        HybridStateSegment::restore_into(
            bytes,
            &mut cache,
            &self.weights.layer_types,
            self.range,
            kv_dim(&self.config),
        )?;
        let fill_pos = cache.kv_cache.fill_pos();
        self.fwd().upload_state_from_hybrid_cache(&cache, fill_pos);
        Ok(())
    }

    /// The spec-lane in-process fast path is NOT wired for the GPU stage —
    /// typed refusal, never a silent maybe (the seat stays compile-gated;
    /// a rewind need rides the codec path above).
    fn checkpoint_state(
        &self,
        _cursor: usize,
        _ck: &mut crate::spec_fill::StageCheckpoint,
    ) -> Result<(), String> {
        Err(
            "TernaryGpuStage: the in-process checkpoint lane is not wired — use \
             snapshot_state/restore_state (the MHS1 codec path)"
                .to_string(),
        )
    }

    fn restore_checkpoint(
        &mut self,
        _ck: &crate::spec_fill::StageCheckpoint,
    ) -> Result<(), String> {
        Err(
            "TernaryGpuStage: the in-process checkpoint lane is not wired — use \
             snapshot_state/restore_state (the MHS1 codec path)"
                .to_string(),
        )
    }
}
