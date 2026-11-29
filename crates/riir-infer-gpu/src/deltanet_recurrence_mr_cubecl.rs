//! DeltaNet multi-token recurrence, multi-plane launch geometry
//! (riir-ai Plan 607 C1 — T2, the 4090 r4w4-class rung's CubeCL twin).
//!
//! [`crate::deltanet_cubecl::DeltanetRecurrenceMultiTokenCubeCL`] launches
//! one cube per `(head, row)` — 32 lanes, one t-serial chain per cube, two
//! `plane_sum` serializations per token ON that chain. The 4090 lane's
//! multi-row ladder (Issue 904, `prefill_cuda_deltanet.rs` REC_MR_GEOMETRIES)
//! packs independent chains per scheduling group to hide exactly that
//! latency; B1 found zero `recmr` analog in the CubeCL lane.
//!
//! This kernel packs `planes` row-planes into one cube (`CubeDim` =
//! `PLANE × planes`), one plane (simdgroup) per state row — B1's geometry:
//! `CubeCount::Static(n_head, head_dim / planes, 1)`, ladder `{1, 2, 4, 8}`,
//! `1` = the incumbent's shape. No smem, no barriers (the CUDA ladder is
//! launch-geometry only; so is this).
//!
//! **Bit-identity is by construction:** each plane's chain is the incumbent's
//! op sequence verbatim (same lane-owned columns, same `plane_sum` reductions,
//! same order) — merging planes changes only WHICH row a plane owns and how
//! many planes share a cube. No cross-plane reduction, no new cube barrier,
//! no reorder. On SIMT hardware each unit executes its own plane's chain, so
//! the per-warp instruction stream is byte-for-byte the incumbent's; the
//! probed axes are threadgroup granularity (32 → 64/128/256 lanes per cube)
//! and per-cube k/q/β/α load sharing (B1's secondary CUDA win). The literal
//! CUDA r-axis (multiple rows per LANE, `#[unroll]`-interleaved in one
//! stream) is the named follow-up arm if G2 shows the wall is per-chain
//! latency — not built here (C1 = B1's spec).
//!
//! **Scoring is an Ultra cell** (Plan 607 D2; the M3 keeps the light half —
//! this module's G1 correctness test IS the M3-side deliverable). The env
//! arm defaults OFF; promotion to the CUDA lane's default-ON shape is E1,
//! GOAT-gated.
//!
//! Same constraint as the shipping kernel: `head_dim == 128`.

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
use cubecl::prelude::*;
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
use cubecl::server::Handle;

/// Multi-token recurrence, `planes` row-planes per cube, one plane per row.
/// See the module docs for the bit-identity argument.
///
/// `q_defer` (issue 1235, PROMOTE-ONLY `RIIR_REC_QDEFER=1`): the q-side
/// partials + its `plane_sum` + the output write are OFF the recurrence
/// dependency chain — they feed only the output buffer. With the arm on,
/// each token's q-dot DRAINS one iteration late (after the next token's
/// k-partials have issued), so the second butterfly never sits between the
/// state update and the next token's k-side on the critical path. Bit-exact
/// by construction: every fp op's inputs are unchanged (same accumulators,
/// same reduction tree inside `plane_sum`, same per-token order of state
/// mutations) — only the ISSUE ORDER of independent work moves; the G1
/// sweep pins it against the incumbent at the bit level.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
#[cube(launch_unchecked)]
fn deltanet_recurrence_multi_token_mr_f32(
    qkvx: &[f32],
    beta: &[f32],
    decay: &[f32],
    params: &[f32],
    state: &mut [f32],
    output: &mut [f32],
    #[comptime] planes: usize,
    #[comptime] q_defer: bool,
) {
    let head_dim_f32 = params[0usize];
    let head_dim = head_dim_f32 as u32;
    let n_head = params[1usize] as u32;
    let p = params[2usize] as u32;
    let v_dim = params[3usize] as u32; // n_head * head_dim

    let planes_u = planes as u32;

    // One cube per (head, block of `planes` rows); one plane per row.
    let head = CUBE_POS_X;
    let row = CUBE_POS_Y * planes_u + PLANE_POS;

    // No `sync_cube()` in this kernel (no staging), so an early terminate is
    // safe — and the launcher sizes the grid exactly
    // (`n_head × head_dim / planes`), so out-of-range planes cannot occur for
    // a valid ladder arm; the guard stays as belt-and-braces.
    if head >= n_head {
        terminate!();
    }
    if row >= head_dim {
        terminate!();
    }

    let lane = UNIT_POS_PLANE;
    let stride = PLANE_DIM;

    let qkvx_stride = 3u32 * v_dim; // per-token qkvx row
    let head_off = head * head_dim; // h*d within a q/k/v block
    let k_base = v_dim + head_off; // K block base within a token row
    let v_base = 2u32 * v_dim + head_off;
    // Base of THIS row within the [head_dim × head_dim] state block for this head.
    let row_off = (head * head_dim * head_dim + row * head_dim) as usize;

    // Column indices owned by this lane: lane, lane+32, lane+64, lane+96.
    let c0 = lane as usize;
    let c1 = (lane + stride) as usize;
    let c2 = (lane + 2u32 * stride) as usize;
    let c3 = (lane + 3u32 * stride) as usize;

    // ── Load the state row into registers ONCE — held for all p tokens ──
    let mut s0 = state[row_off + c0];
    let mut s1 = state[row_off + c1];
    let mut s2 = state[row_off + c2];
    let mut s3 = state[row_off + c3];

    let scale = f32::new(1.0f32) / head_dim_f32.sqrt();

    // The deferred-q pipeline's carry (issue 1235, `q_defer` only): the
    // previous token's q-dot input, its token index, and a warp-uniform
    // pending flag. Three registers + the flag — no smem, no barriers, the
    // same comptime specialization discipline as the planes ladder.
    let mut pending_q = f32::new(0.0f32);
    let mut pending_t = 0u32;
    let mut q_pending = false;

    let mut t = 0u32;
    while t < p {
        let t_row = (t * qkvx_stride) as usize;
        let scalar_idx = (t * n_head + head) as usize;
        let beta_val = beta[scalar_idx];
        let decay_val = decay[scalar_idx];

        let k0 = qkvx[t_row + k_base as usize + c0];
        let k1 = qkvx[t_row + k_base as usize + c1];
        let k2 = qkvx[t_row + k_base as usize + c2];
        let k3 = qkvx[t_row + k_base as usize + c3];

        if q_defer && q_pending {
            // Drain the PREVIOUS token's off-chain q-dot here — after this
            // token's k-partials have been requested (the loads + FMAs the
            // compiler can overlap with the butterfly below) and before the
            // recurrence's own butterfly. Warp-uniform branch: `q_pending`
            // is the same on every lane.
            let prev_dot = plane_sum(pending_q);
            if lane == 0u32 {
                output[(pending_t * v_dim + head * head_dim + row) as usize] = prev_dot * scale;
            }
        }

        // Step 1: decay (registers).
        s0 *= decay_val;
        s1 *= decay_val;
        s2 *= decay_val;
        s3 *= decay_val;

        // Step 2: retrieve kv_mem = Σ_c S[row, c] · k[c] (plane covers the row).
        let acc_k = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
        let kv_mem_row = plane_sum(acc_k);

        // Step 3: delta.
        let v_row = qkvx[t_row + v_base as usize + row as usize];
        let delta_row = beta_val * (v_row - kv_mem_row);

        // Step 4: rank-1 update (registers).
        s0 += k0 * delta_row;
        s1 += k1 * delta_row;
        s2 += k2 * delta_row;
        s3 += k3 * delta_row;

        // Step 5: out[row] = (Σ_c S[row, c] · q[c]) / sqrt(d).
        let q0 = qkvx[t_row + head_off as usize + c0];
        let q1 = qkvx[t_row + head_off as usize + c1];
        let q2 = qkvx[t_row + head_off as usize + c2];
        let q3 = qkvx[t_row + head_off as usize + c3];
        let acc_q = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
        if q_defer {
            // Hold: this token's q-dot drains INSIDE the next iteration
            // (or after the loop) — off the recurrence chain.
            pending_q = acc_q;
            pending_t = t;
            q_pending = true;
        } else {
            let dot = plane_sum(acc_q);

            if lane == 0u32 {
                output[(t * v_dim + head * head_dim + row) as usize] = dot * scale;
            }
        }

        t += 1;
    }

    if q_defer && q_pending {
        // The last token's q-dot: drained after the loop — the chain is done,
        // the butterfly costs nothing off it.
        let last_dot = plane_sum(pending_q);
        if lane == 0u32 {
            output[(pending_t * v_dim + head * head_dim + row) as usize] = last_dot * scale;
        }
    }

    // ── Single global write pass: the updated row ──
    state[row_off + c0] = s0;
    state[row_off + c1] = s1;
    state[row_off + c2] = s2;
    state[row_off + c3] = s3;
}

/// The chunked multi-token recurrence (Issue 1236 T2) — the MR kernel's
/// per-element chain, chunked across dispatches.
///
/// One launch processes `chunk_len` consecutive tokens of the full stream
/// (token offset `t0` into the caller's `qkvx`/`beta`/`decay`/`output`
/// buffers); the state handle is READ + WRITTEN IN PLACE, so consecutive
/// chunk launches carry the chain on-device with no host round-trip. The
/// per-token op sequence inside a chunk is the incumbent multi-token
/// kernel's VERBATIM (same lane-owned columns, same `plane_sum` trees,
/// same per-row order) — the T1 fold-order contract's control shape:
/// chunk bookkeeping around unchanged per-element chains, bit-identity to
/// the unchunked kernel BY CONSTRUCTION (the G1 sweep still pins it).
///
/// `planes`/`q_defer` ride the same comptime specialization discipline as
/// [`DeltanetRecurrenceMultiTokenMRCubeCL`].
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
#[cube(launch_unchecked)]
fn deltanet_recurrence_multi_token_chunk_f32(
    qkvx: &[f32],
    beta: &[f32],
    decay: &[f32],
    params: &[f32],
    state: &mut [f32],
    output: &mut [f32],
    #[comptime] planes: usize,
    #[comptime] q_defer: bool,
) {
    // params: [head_dim, n_head, chunk_len, v_dim, t0] — the same shape the
    // MR kernel passes plus the chunk window's absolute token offset. The
    // window's qkvx/beta/decay/output slices are passed PRE-OFFSET by the
    // launcher (`BufferArg::from_raw_parts` with the byte offset), so the
    // kernel body indexes tokens LOCALLY (0..chunk_len) exactly like the
    // incumbent, and only `t0` shifts the OUTPUT addressing (output rows
    // live in the caller's full-stream buffer).
    let head_dim_f32 = params[0usize];
    let head_dim = head_dim_f32 as u32;
    let n_head = params[1usize] as u32;
    let p = params[2usize] as u32; // chunk_len for this launch
    let v_dim = params[3usize] as u32;
    let t0 = params[4usize] as u32; // absolute token offset of this chunk

    let planes_u = planes as u32;

    // One cube per (head, block of `planes` rows); one plane per row — the
    // MR geometry verbatim.
    let head = CUBE_POS_X;
    let row = CUBE_POS_Y * planes_u + PLANE_POS;

    if head >= n_head {
        terminate!();
    }
    if row >= head_dim {
        terminate!();
    }

    let lane = UNIT_POS_PLANE;
    let stride = PLANE_DIM;

    let qkvx_stride = 3u32 * v_dim;
    let head_off = head * head_dim;
    let k_base = v_dim + head_off;
    let v_base = 2u32 * v_dim + head_off;
    let row_off = (head * head_dim * head_dim + row * head_dim) as usize;

    let c0 = lane as usize;
    let c1 = (lane + stride) as usize;
    let c2 = (lane + 2u32 * stride) as usize;
    let c3 = (lane + 3u32 * stride) as usize;

    // Load the carried state row — the PREVIOUS chunk's write pass left it
    // here (the in-place carry; wgpu queues are in-order, so the read sees
    // the prior chunk's final state with no explicit sync).
    let mut s0 = state[row_off + c0];
    let mut s1 = state[row_off + c1];
    let mut s2 = state[row_off + c2];
    let mut s3 = state[row_off + c3];

    let scale = f32::new(1.0f32) / head_dim_f32.sqrt();

    let mut pending_q = f32::new(0.0f32);
    let mut pending_t = 0u32;
    let mut q_pending = false;

    let mut t = 0u32;
    while t < p {
        let t_row = (t * qkvx_stride) as usize;
        let scalar_idx = (t * n_head + head) as usize;
        let beta_val = beta[scalar_idx];
        let decay_val = decay[scalar_idx];

        let k0 = qkvx[t_row + k_base as usize + c0];
        let k1 = qkvx[t_row + k_base as usize + c1];
        let k2 = qkvx[t_row + k_base as usize + c2];
        let k3 = qkvx[t_row + k_base as usize + c3];

        if q_defer && q_pending {
            let prev_dot = plane_sum(pending_q);
            if lane == 0u32 {
                output[((t0 + pending_t) * v_dim + head * head_dim + row) as usize] =
                    prev_dot * scale;
            }
        }

        // Steps 1–5: the incumbent MR chain, VERBATIM (the T1 contract —
        // decay, retrieval dot, delta, rank-1 update, output dot AFTER the
        // update; no reassociation anywhere).
        s0 *= decay_val;
        s1 *= decay_val;
        s2 *= decay_val;
        s3 *= decay_val;

        let acc_k = s0 * k0 + s1 * k1 + s2 * k2 + s3 * k3;
        let kv_mem_row = plane_sum(acc_k);

        let v_row = qkvx[t_row + v_base as usize + row as usize];
        let delta_row = beta_val * (v_row - kv_mem_row);

        s0 += k0 * delta_row;
        s1 += k1 * delta_row;
        s2 += k2 * delta_row;
        s3 += k3 * delta_row;

        let q0 = qkvx[t_row + head_off as usize + c0];
        let q1 = qkvx[t_row + head_off as usize + c1];
        let q2 = qkvx[t_row + head_off as usize + c2];
        let q3 = qkvx[t_row + head_off as usize + c3];
        let acc_q = s0 * q0 + s1 * q1 + s2 * q2 + s3 * q3;
        if q_defer {
            pending_q = acc_q;
            pending_t = t;
            q_pending = true;
        } else {
            let dot = plane_sum(acc_q);
            if lane == 0u32 {
                output[((t0 + t) * v_dim + head * head_dim + row) as usize] = dot * scale;
            }
        }

        t += 1;
    }

    if q_defer && q_pending {
        let last_dot = plane_sum(pending_q);
        if lane == 0u32 {
            output[((t0 + pending_t) * v_dim + head * head_dim + row) as usize] = last_dot * scale;
        }
    }

    // The in-place carry: the NEXT chunk launch reads this state.
    state[row_off + c0] = s0;
    state[row_off + c1] = s1;
    state[row_off + c2] = s2;
    state[row_off + c3] = s3;
}

/// The q-defer arm's own vacuous guard (issue 1235) — the same lesson, one
/// counter per arm: a fused launch that never reaches the kernel must not
/// read as a tie in the price cell.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_QDEFER_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The chunked arm's own vacuous guard (Issue 1236 T2) — the same lesson,
/// one counter per arm: a chunked launch sequence that never reaches the
/// kernel must not read as a tie in the T2 price cell.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_CHUNK_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Total chunked-recurrence dispatches in this process (Issue 1236 T2).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
#[must_use]
pub fn rec_chunk_launch_count() -> usize {
    REC_CHUNK_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Total multi-plane-recurrence dispatches in this process.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_MR_LAUNCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Total multi-plane-recurrence dispatches in this process.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
#[must_use]
pub fn rec_mr_launch_count() -> usize {
    REC_MR_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Total q-deferred multi-plane dispatches in this process (issue 1235).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
#[must_use]
pub fn rec_qdefer_launch_count() -> usize {
    REC_QDEFER_LAUNCHES.load(std::sync::atomic::Ordering::Relaxed)
}

/// Issue 1235 — the q-defer arm's PROMOTE-ONLY env latch. An opt-in arm's
/// env only ever arms (the env-switch law): the exact literal `1` turns the
/// arm on; unset, `0`, or anything else keeps the incumbent bytes. Read once
/// per process (the OnceLock house pattern) — an ENV change mid-process is
/// impossible by construction. The one-binary A/B override
/// ([`set_rec_qdefer`], the issue-1236 T3 instrument seam) CAN flip the
/// launch-time value mid-process — safe by the property the T2 timing probe
/// proved live: the specialization rides each launch, so every launch gets
/// the value it was handed.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_QDEFER_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// One-binary A/B override for the q-defer value (`Some(true)`/`Some(false)`
/// force it; `None` clears — the env resolves again). Instrument-facing:
/// the env itself stays PROMOTE-ONLY and untouched.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub fn set_rec_qdefer(on: Option<bool>) {
    let v = match on {
        None => 0u8,
        Some(false) => 1u8,
        Some(true) => 2u8,
    };
    REC_QDEFER_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub fn rec_qdefer_armed() -> bool {
    match REC_QDEFER_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("RIIR_REC_QDEFER")
            .ok()
            .is_some_and(|s| matches!(s.trim(), "1"))
    })
}

/// Plan 607 B1 — the rows-per-cube ladder. `1` is the incumbent's shape (the
/// in-ladder control: must stay bit-identical AND behaviorally equivalent).
/// The i1167 gdn_rec price cell (2026-11-17) extended the probe surface to
/// 16/32 — never probed on Metal (the E1 ladder scored 1/2/4/8 only), and
/// 32 is the geometric ceiling (a cube is `planes × PLANE` units; 32 × 32 =
/// 1024 = the max threadgroup, so 64 would need a multi-cube restructure).
/// The DEFAULT arm stays LADDER[3] = 8 — index-pinned, unchanged by growth.
pub const REC_MR_PLANES_LADDER: [usize; 6] = [1, 2, 4, 8, 16, 32];

const NO_REC_MR_OVERRIDE: usize = usize::MAX - 1;

/// Runtime override for one-binary A/B (`Some(planes)` selects a geometry,
/// `None` forces the incumbent; env/default resolve again only when the
/// override is reset — there is no reset, process-wide by design, matching
/// the CUDA lane's `set_rec_mr`).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_MR_OVERRIDE: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(NO_REC_MR_OVERRIDE);

/// Env arm `RIIR_GDN_REC_MR` — DEFAULT-ON at planes=8 since E1 (2026-10-31;
/// Plan 607 C1 shipped it opt-in; the delegated-owner GOAT verdict AGREEed the
/// promotion: bit-identity at the league shapes — armed passes reproduce the
/// manifest birth FNV pins EXACT — paired-window e2e +1.20–1.37% at
/// pp2048/16k/32k on the M5 Ultra, kernel-isolated 1.21× @p128 / 1.51× @p2048;
/// the CUDA lane's `RIIR_PREFILL_REC_MR` has been default-on since Bench 896).
/// `0|off|false` DEMOTES to the incumbent byte-exactly (the demote-only law);
/// `1..=6` selects [`REC_MR_PLANES_LADDER`]`[n - 1]`; garbage fails OPEN to
/// the DEFAULT arm with a warning (the Bench-896 protocol — garbage is no
/// longer a demotion path).
//
// cfg note: this pair follows its ONLY caller — the multi-token dispatch
// block in `ternary_deltanet_gpu_forward.rs`, which additionally requires
// `ternary_gemm_batched`. The module's own 2-feature gate keeps the
// launcher/kernel/test surface alive in the gemv-without-batched postures
// (smem_staged / prework_fused); a 2-feature gate HERE is dead code there.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_gemm_batched",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_MR_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_gemm_batched",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub(crate) fn rec_mr_planes() -> Option<usize> {
    let over = REC_MR_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed);
    if over != NO_REC_MR_OVERRIDE {
        // `usize::MAX` = the force-off sentinel; anything else is a planes
        // value (the caller validated it at set time).
        return (over != usize::MAX).then_some(over);
    }
    *REC_MR_ENV.get_or_init(|| match std::env::var("RIIR_GDN_REC_MR") {
        // E1 promotion (2026-10-31): unset = the DEFAULT arm (planes=8, the
        // D4-scored posture); the env is DEMOTE-ONLY — 0/off/false restores
        // the incumbent byte-exactly (env-switch law: a promoted arm's env is
        // demote-only, the exact literal restores the incumbent).
        Err(_) => Some(REC_MR_PLANES_LADDER[3]),
        Ok(s) => {
            let t = s.trim().to_lowercase();
            if matches!(t.as_str(), "0" | "off" | "false") {
                None
            } else {
                match t.parse::<usize>() {
                    Ok(n) if (1..=REC_MR_PLANES_LADDER.len()).contains(&n) => {
                        Some(REC_MR_PLANES_LADDER[n - 1])
                    }
                    _ => {
                        eprintln!(
                            "[rec-mr] RIIR_GDN_REC_MR={s:?} is not an arm in 1..={} nor off/false — failing OPEN to the incumbent kernel",
                            REC_MR_PLANES_LADDER.len()
                        );
                        None
                    }
                }
            }
        }
    })
}

/// Runtime override for one-binary A/B (`Some(planes)` selects a geometry,
/// `None` forces the incumbent). Invalid geometries are refused loud — a
/// silently-ignored override would poison an A/B.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub fn set_rec_mr(planes: Option<usize>) {
    match planes {
        Some(p) => {
            assert!(
                matches!(p, 1 | 2 | 4 | 8),
                "set_rec_mr: {p} is not a REC_MR_PLANES_LADDER entry"
            );
            REC_MR_OVERRIDE.store(p, std::sync::atomic::Ordering::Relaxed);
        }
        None => REC_MR_OVERRIDE.store(usize::MAX, std::sync::atomic::Ordering::Relaxed),
    }
}

/// Issue 1236 T3 — the serving chunked-recurrence rung's latch: PROMOTE-ONLY
/// env (`RIIR_GDN_REC_CHUNKED=1` arms; unset/anything else keeps the
/// incumbent bytes — the env-switch law) + the one-binary A/B override
/// ([`set_rec_chunked`]). The rung rides the MR planes geometry
/// ([`rec_mr_planes`] returning `None` demotes it together with MR) and
/// composes q_defer like the MR rung. Chunk boundaries land on
/// [`REC_CHUNK_LEN`] multiples, so the scalar-offset alignment law holds at
/// the league shapes (n_head 48: a 192-B scalar row; n_head 4: 128 keeps
/// every t0 even).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
static REC_CHUNK_OVERRIDE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub fn rec_chunk_armed() -> bool {
    match REC_CHUNK_OVERRIDE.load(std::sync::atomic::Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENV.get_or_init(|| {
        std::env::var("RIIR_GDN_REC_CHUNKED")
            .ok()
            .is_some_and(|s| matches!(s.trim(), "1"))
    })
}

/// One-binary A/B override for the chunked rung (`Some(true)`/`Some(false)`
/// force it; `None` clears — the env resolves again). Instrument-facing.
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub fn set_rec_chunked(on: Option<bool>) {
    let v = match on {
        None => 0u8,
        Some(false) => 1u8,
        Some(true) => 2u8,
    };
    REC_CHUNK_OVERRIDE.store(v, std::sync::atomic::Ordering::Relaxed);
}

/// The serving chunk length — the T2 winner's arm (chunk 128 + q-defer,
/// 1.098×/1.082× vs mr-planes8 at p=512, amo `ade1b800` 2026-11-29).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub const REC_CHUNK_LEN: usize = 128;

/// Launcher for the multi-plane recurrence (Plan 607 C1).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub struct DeltanetRecurrenceMultiTokenMRCubeCL;

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
impl DeltanetRecurrenceMultiTokenMRCubeCL {
    /// Plane width assumed by the kernel. 32 on Metal and CUDA.
    pub const PLANE: usize = 32;
    /// Columns each lane holds in registers (`head_dim / PLANE`).
    pub const COLS_PER_LANE: usize = 4;

    /// Whether the kernel serves this `head_dim` (128 only — same
    /// register-blocked unroll as the incumbent multi-token kernel).
    #[inline]
    #[must_use]
    pub fn supports(head_dim: usize) -> bool {
        head_dim == Self::PLANE * Self::COLS_PER_LANE
    }

    /// Whether `planes` is a ladder arm (each divides `head_dim == 128`, and
    /// `planes * PLANE ≤ 1024` holds trivially).
    #[inline]
    #[must_use]
    pub const fn valid_planes(planes: usize) -> bool {
        matches!(planes, 1 | 2 | 4 | 8 | 16 | 32)
    }

    /// Process ALL `p` tokens of a layer in ONE dispatch at `planes` rows per
    /// cube — bit-identical to the incumbent multi-token kernel at every
    /// ladder arm (each plane's chain IS the incumbent's chain; only the
    /// cube geometry differs). `q_defer` (issue 1235) is bit-exact too — the
    /// q-dot drains one iteration late, off the recurrence chain.
    ///
    /// # Safety
    ///
    /// Same contract as
    /// [`crate::deltanet_cubecl::DeltanetRecurrenceMultiTokenCubeCL::launch_with_gpu_handles`],
    /// plus `valid_planes(planes)`.
    #[allow(
        clippy::too_many_arguments,
        reason = "GPU kernel launch/dispatch: many buffer handles are inherent to the fused-kernel interface"
    )]
    pub unsafe fn launch_with_gpu_handles<R: Runtime>(
        client: &ComputeClient<R>,
        qkvx_handle: Handle,
        beta_handle: Handle,
        decay_handle: Handle,
        state_handle: Handle,
        output_handle: Handle,
        n_head: usize,
        head_dim: usize,
        p: usize,
        planes: usize,
        q_defer: bool,
    ) {
        debug_assert!(
            Self::supports(head_dim),
            "multi-plane recurrence requires head_dim == {}, got {head_dim}",
            Self::PLANE * Self::COLS_PER_LANE
        );
        debug_assert!(
            Self::valid_planes(planes),
            "multi-plane recurrence requires a REC_MR_PLANES_LADDER arm, got {planes}"
        );

        let v_dim = n_head * head_dim;
        let params: [f32; 4] = [head_dim as f32, n_head as f32, p as f32, v_dim as f32];
        let params_handle = crate::params_cache::params_handle(client, f32::as_bytes(&params));
        let qkvx_len = p * 3 * v_dim;
        let state_len = n_head * head_dim * head_dim;
        let output_len = p * v_dim;

        REC_MR_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if q_defer {
            REC_QDEFER_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe {
            deltanet_recurrence_multi_token_mr_f32::launch_unchecked::<R>(
                client,
                // One cube per (head, block of `planes` rows); one plane per row.
                CubeCount::Static(n_head as u32, (head_dim / planes) as u32, 1),
                CubeDim::new_1d((Self::PLANE * planes) as u32),
                BufferArg::from_raw_parts(qkvx_handle, qkvx_len),
                BufferArg::from_raw_parts(beta_handle, p * n_head),
                BufferArg::from_raw_parts(decay_handle, p * n_head),
                BufferArg::from_raw_parts(params_handle, 4),
                BufferArg::from_raw_parts(state_handle, state_len),
                BufferArg::from_raw_parts(output_handle, output_len),
                planes,
                q_defer,
            );
        }
    }
}

/// Launcher for the chunked multi-token recurrence (Issue 1236 T2).
#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
pub struct DeltanetRecurrenceMultiTokenChunkCubeCL;

#[cfg(all(
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill"
))]
impl DeltanetRecurrenceMultiTokenChunkCubeCL {
    /// Geometry constants — the MR kernel's verbatim (the chunked arm
    /// shares its cube geometry; only the token window differs).
    pub const PLANE: usize = DeltanetRecurrenceMultiTokenMRCubeCL::PLANE;
    pub const COLS_PER_LANE: usize = DeltanetRecurrenceMultiTokenMRCubeCL::COLS_PER_LANE;

    #[inline]
    #[must_use]
    pub fn supports(head_dim: usize) -> bool {
        DeltanetRecurrenceMultiTokenMRCubeCL::supports(head_dim)
    }

    #[inline]
    #[must_use]
    pub const fn valid_planes(planes: usize) -> bool {
        DeltanetRecurrenceMultiTokenMRCubeCL::valid_planes(planes)
    }

    /// Launch ONE chunk: tokens `[t0, t0 + chunk_len)` of the full stream.
    ///
    /// The window's qkvx/beta/decay slices are passed as PRE-OFFSET raw
    /// buffer parts (no copy — `from_raw_parts` with the element offset),
    /// so the kernel body indexes tokens locally while `t0` rides the
    /// params for the OUTPUT addressing (the output buffer is the
    /// caller's full-stream one). The state handle is read AND written in
    /// place — the on-device carry across chunk launches (wgpu queues are
    /// in-order, so chunk `c+1`'s read sees chunk `c`'s write with no
    /// explicit sync).
    ///
    /// Bit-identity to the unchunked kernel: by construction (the T1
    /// contract's control shape — per-element chains unchanged; the G1
    /// sweep still pins it) — EXCEPT the q_defer drain timing: the
    /// pending q-dot of a chunk's LAST token drains inside the SAME
    /// launch (after the loop), whereas the unchunked arm may drain it
    /// one token later. The drain is off the chain and its inputs are
    /// unchanged, so the bits are the same (the G1 sweep covers the
    /// boundary case explicitly at chunk_len ∈ {1, 7} etc.).
    ///
    /// # Safety
    ///
    /// Caller must ensure:
    /// - `head_dim` satisfies [`Self::supports`], `valid_planes(planes)`
    /// - the full-stream `qkvx` has `p_total * 3 * n_head * head_dim`
    ///   elements and the window `[t0, t0 + chunk_len)` is in range
    /// - `beta`/`decay` have `p_total * n_head` elements, window in range
    /// - `state` has `n_head * head_dim * head_dim` elements
    /// - `output` has `p_total * n_head * head_dim` elements
    #[allow(
        clippy::too_many_arguments,
        reason = "GPU kernel launch/dispatch: many buffer handles are inherent to the fused-kernel interface"
    )]
    pub unsafe fn launch_chunk_with_gpu_handles<R: Runtime>(
        client: &ComputeClient<R>,
        qkvx_handle: Handle,
        beta_handle: Handle,
        decay_handle: Handle,
        state_handle: Handle,
        output_handle: Handle,
        n_head: usize,
        head_dim: usize,
        p_total: usize,
        t0: usize,
        chunk_len: usize,
        planes: usize,
        q_defer: bool,
    ) {
        debug_assert!(
            Self::supports(head_dim),
            "chunked recurrence requires head_dim == {}, got {head_dim}",
            Self::PLANE * Self::COLS_PER_LANE
        );
        debug_assert!(
            Self::valid_planes(planes),
            "chunked recurrence requires a REC_MR_PLANES_LADDER arm, got {planes}"
        );
        debug_assert!(t0 + chunk_len <= p_total, "chunk window past end of stream");

        let v_dim = n_head * head_dim;
        let qkvx_row_elems = 3 * v_dim;
        let scalar_row_elems = n_head;
        // Window offsets in BYTES (the handles are the full-stream buffers;
        // `Handle::offset_start` is additive in bytes). ⚠ The offset must
        // respect wgpu's `min_storage_buffer_offset_alignment` (32 B on
        // Metal): the QKVX row (384 f32 = 1536 B at head_dim 128, n_head 4)
        // is a multiple of any power-of-two alignment, but the SCALAR row
        // (n_head f32 = 16 B at n_head 4) is NOT — scalar offsets need
        // their own law. Enforce both loud at launch; the scalar offset is
        // ROUNDED UP to the alignment and the window LENGTH extended to
        // cover the padding rows (they read past the chunk's scalars only
        // if the kernel indexes them — it never does: the body indexes
        // tokens 0..chunk_len, and chunk_len stays the true window; the
        // pad rows exist only so the BINDING range covers the bytes the
        // offset law consumes).
        const OFFSET_ALIGN_BYTES: u64 = 32; // wgpu min_storage_buffer_offset_alignment
        debug_assert!(
            ((qkvx_row_elems * std::mem::size_of::<f32>()) as u64)
                .is_multiple_of(OFFSET_ALIGN_BYTES),
            "qkvx row must be offset-alignment sized"
        );
        debug_assert!(
            (t0 * scalar_row_elems * std::mem::size_of::<f32>())
                .is_multiple_of(OFFSET_ALIGN_BYTES as usize),
            "scalar offset misaligned at t0={t0} — the chunk grid must keep \
             scalar-row boundaries on the alignment"
        );
        debug_assert!(
            (t0 * qkvx_row_elems * std::mem::size_of::<f32>())
                .is_multiple_of(OFFSET_ALIGN_BYTES as usize),
            "qkvx offset misaligned at t0={t0} — the chunk grid must keep \
             qkvx-row boundaries on the alignment"
        );
        let qkvx_off = (t0 * qkvx_row_elems * std::mem::size_of::<f32>()) as u64;
        let scalar_off_raw = (t0 * scalar_row_elems * std::mem::size_of::<f32>()) as u64;
        // Pad the scalar window forward to the alignment (the length must
        // cover the true chunk rows + the pad bytes the offset consumed).
        let scalar_pad = scalar_off_raw % OFFSET_ALIGN_BYTES;
        let scalar_off = scalar_off_raw - scalar_pad;
        let scalar_window_elems = chunk_len * scalar_row_elems
            + (scalar_pad / std::mem::size_of::<f32>() as u64) as usize;
        let _ = scalar_window_elems;
        let params: [f32; 5] = [
            head_dim as f32,
            n_head as f32,
            chunk_len as f32,
            v_dim as f32,
            t0 as f32,
        ];
        let params_handle = crate::params_cache::params_handle(client, f32::as_bytes(&params));
        let state_len = n_head * head_dim * head_dim;
        let output_len = p_total * v_dim;

        REC_CHUNK_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if q_defer {
            REC_QDEFER_LAUNCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        unsafe {
            deltanet_recurrence_multi_token_chunk_f32::launch_unchecked::<R>(
                client,
                // The MR geometry verbatim.
                CubeCount::Static(n_head as u32, (head_dim / planes) as u32, 1),
                CubeDim::new_1d((Self::PLANE * planes) as u32),
                BufferArg::from_raw_parts(
                    qkvx_handle.clone().offset_start(qkvx_off),
                    chunk_len * qkvx_row_elems,
                ),
                BufferArg::from_raw_parts(
                    beta_handle.clone().offset_start(scalar_off),
                    scalar_window_elems,
                ),
                BufferArg::from_raw_parts(
                    decay_handle.clone().offset_start(scalar_off),
                    scalar_window_elems,
                ),
                BufferArg::from_raw_parts(params_handle, 5),
                BufferArg::from_raw_parts(state_handle.clone(), state_len),
                BufferArg::from_raw_parts(output_handle.clone(), output_len),
                planes,
                q_defer,
            );
        }
    }

    /// Launch the WHOLE stream as `ceil(p / chunk_len)` chunks — the T2
    /// cell's one-call entry (and the G1 sweep's chunked arm). The state
    /// handle carries the chain across the in-order chunk launches.
    ///
    /// # Safety
    ///
    /// Same buffer contract as the MR launcher (full-stream windows), plus
    /// `chunk_len >= 1`.
    #[allow(
        clippy::too_many_arguments,
        reason = "GPU kernel launch/dispatch: many buffer handles are inherent to the fused-kernel interface"
    )]
    pub unsafe fn launch_chunked_with_gpu_handles<R: Runtime>(
        client: &ComputeClient<R>,
        qkvx_handle: Handle,
        beta_handle: Handle,
        decay_handle: Handle,
        state_handle: Handle,
        output_handle: Handle,
        n_head: usize,
        head_dim: usize,
        p: usize,
        chunk_len: usize,
        planes: usize,
        q_defer: bool,
    ) {
        assert!(chunk_len >= 1, "chunk_len must be >= 1");
        // `Handle` is not Copy — the per-chunk launcher clones its views.
        // ⚠ chunk boundaries land at t0 multiples of chunk_len, so the
        // scalar-row offset alignment binds CHUNK_LEN too: the scalar row
        // is n_head f32 wide, so chunk boundaries must keep t0·n_head·4 B
        // on the 32-B alignment — with n_head a multiple of 8, any
        // chunk_len works; with n_head 4 the boundaries must be even
        // multiples (chunk_len 32/2/16/64/128/512/1024 all qualify;
        // odd chunk_len with odd boundaries would refuse loud in debug).
        // The ragged TAIL chunk is exempt from the LENGTH law (it reads
        // from an aligned boundary and only shortens the window).
        let mut t0 = 0usize;
        while t0 < p {
            let len = chunk_len.min(p - t0);
            unsafe {
                Self::launch_chunk_with_gpu_handles::<R>(
                    client,
                    qkvx_handle.clone(),
                    beta_handle.clone(),
                    decay_handle.clone(),
                    state_handle.clone(),
                    output_handle.clone(),
                    n_head,
                    head_dim,
                    p,
                    t0,
                    len,
                    planes,
                    q_defer,
                );
            }
            t0 += len;
        }
    }
}

#[cfg(all(
    test,
    feature = "cubecl_runtime",
    feature = "ternary_deltanet_chunked_prefill",
    any(feature = "ternary_gemv", feature = "deltanet_inference")
))]
mod tests {
    use super::*;
    use crate::cubecl_runtime::{ActiveRuntime, CubeCLContext};
    use crate::deltanet_cubecl::DeltanetRecurrenceMultiTokenCubeCL;

    /// Deterministic pseudo-random data in a realistic range (LCG, no RNG dep)
    /// — the staged twin's fixture recipe, kept identical so the two twins'
    /// G1 evidence stays comparable.
    fn lcg_fill(seed: u64, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        (0..n)
            .map(|_| {
                x = x
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                lo + (hi - lo) * u
            })
            .collect()
    }

    struct Case {
        qkvx: Vec<f32>,
        beta: Vec<f32>,
        decay: Vec<f32>,
        state: Vec<f32>,
    }

    /// The standard case (staged twin's ranges) and the B1 G1 case set's
    /// adversarial arm: beta pushed toward 1 (aggressive delta) and decay
    /// edges (near-0 forget / near-1 hold) over a non-zero carried state.
    fn case(n_head: usize, p: usize, seed: u64, adversarial: bool) -> Case {
        let v_dim = n_head * 128;
        if adversarial {
            Case {
                qkvx: lcg_fill(seed, p * 3 * v_dim, -0.35, 0.35),
                beta: lcg_fill(seed ^ 0xB, p * n_head, 0.95, 1.0),
                decay: {
                    // Half the scalars near 0 (hard forget), half near 1 (hold).
                    let d = lcg_fill(seed ^ 0xD, p * n_head, 0.0, 1.0);
                    d.into_iter()
                        .map(|x| {
                            if x < 0.5 {
                                1e-3 + x * 0.01
                            } else {
                                0.999 - x * 0.001
                            }
                        })
                        .collect()
                },
                state: lcg_fill(seed ^ 0x5, n_head * 128 * 128, -0.5, 0.5),
            }
        } else {
            Case {
                // l2-normalized-scale q/k (~1/sqrt(128) per element), O(1) v.
                qkvx: lcg_fill(seed, p * 3 * v_dim, -0.18, 0.18),
                beta: lcg_fill(seed ^ 0xB, p * n_head, 0.05, 0.95),
                decay: lcg_fill(seed ^ 0xD, p * n_head, 0.80, 0.999),
                // A non-zero carried state exercises the register load (the
                // B1 case set's nonzero-base_pos-decay-states arm).
                state: lcg_fill(seed ^ 0x5, n_head * 128 * 128, -0.05, 0.05),
            }
        }
    }

    /// Run one arm; `mr = None` is the shipping multi-token kernel. `q_defer`
    /// composes with any planes value (issue 1235). `chunk = Some(len)` runs
    /// the ISSUE-1236 T2 chunked arm instead (the chunked-carry kernel over
    /// ceil(p/len) in-order chunk launches; the MR geometry rides along) —
    /// `mr` is ignored in that posture.
    fn run(
        client: &ComputeClient<ActiveRuntime>,
        c: &Case,
        n_head: usize,
        p: usize,
        mr: Option<usize>,
        q_defer: bool,
        chunk: Option<usize>,
    ) -> (Vec<u32>, Vec<u32>) {
        let qkvx = client.create_from_slice(f32::as_bytes(&c.qkvx));
        let beta = client.create_from_slice(f32::as_bytes(&c.beta));
        let decay = client.create_from_slice(f32::as_bytes(&c.decay));
        let state = client.create_from_slice(f32::as_bytes(&c.state));
        let output = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p * n_head * 128]));
        unsafe {
            match (chunk, mr) {
                (Some(chunk_len), _) => {
                    DeltanetRecurrenceMultiTokenChunkCubeCL::launch_chunked_with_gpu_handles::<
                        ActiveRuntime,
                    >(
                        client,
                        qkvx,
                        beta,
                        decay,
                        state.clone(),
                        output.clone(),
                        n_head,
                        128,
                        p,
                        chunk_len,
                        // The chunked arm rides the MR geometry at the
                        // DEFAULT ladder arm (the promoted posture; the
                        // planes axis is the MR sweep's business).
                        REC_MR_PLANES_LADDER[3],
                        q_defer,
                    )
                }
                (None, None) => {
                    DeltanetRecurrenceMultiTokenCubeCL::launch_with_gpu_handles::<ActiveRuntime>(
                        client,
                        qkvx,
                        beta,
                        decay,
                        state.clone(),
                        output.clone(),
                        n_head,
                        128,
                        p,
                    )
                }
                (None, Some(planes)) => {
                    DeltanetRecurrenceMultiTokenMRCubeCL::launch_with_gpu_handles::<ActiveRuntime>(
                        client,
                        qkvx,
                        beta,
                        decay,
                        state.clone(),
                        output.clone(),
                        n_head,
                        128,
                        p,
                        planes,
                        q_defer,
                    )
                }
            }
        }
        let bits = |h| {
            f32::from_bytes(&client.read_one_unchecked(h))
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>()
        };
        (bits(output), bits(state))
    }

    #[test]
    fn mr_ladder_validity() {
        for planes in REC_MR_PLANES_LADDER {
            assert!(DeltanetRecurrenceMultiTokenMRCubeCL::valid_planes(planes));
            assert_eq!(128 % planes, 0, "ladder arm {planes} must divide head_dim");
        }
        assert!(!DeltanetRecurrenceMultiTokenMRCubeCL::valid_planes(3));
        assert!(!DeltanetRecurrenceMultiTokenMRCubeCL::valid_planes(0));
        // 64 divides 128 but exceeds the threadgroup ceiling (64 × 32 = 2048
        // units) — off-ladder by construction, the standing negative control.
        assert!(!DeltanetRecurrenceMultiTokenMRCubeCL::valid_planes(64));
        assert!(DeltanetRecurrenceMultiTokenMRCubeCL::supports(128));
        assert!(!DeltanetRecurrenceMultiTokenMRCubeCL::supports(64));
    }

    /// G1 (Plan 607 D1, M3 half): bit-identical output AND carried state vs
    /// the shipping multi-token kernel, over every ladder arm × the B1 case
    /// set — short-p, p not a multiple of anything in particular, nonzero
    /// carried decay states, and the adversarial β/decay arm. `planes = 1`
    /// is the in-ladder control (the incumbent's exact shape).
    #[test]
    fn mr_is_bit_identical_to_multi_token() {
        let ctx = CubeCLContext::new().expect("CubeCL should initialize");
        let client = ctx.client();
        let n_head = 4; // small but > 1: catches head-indexing mistakes
        let mut launches_before = rec_mr_launch_count();
        for adversarial in [false, true] {
            for &p in &[1usize, 7, 16, 63, 64, 130] {
                let c = case(n_head, p, 0x607 + p as u64, adversarial);
                let (ref_out, ref_state) = run(&client, &c, n_head, p, None, false, None);
                assert!(
                    ref_out.iter().any(|&b| b != 0),
                    "reference output is all zero at p={p} adversarial={adversarial}"
                );
                for planes in REC_MR_PLANES_LADDER {
                    // Issue 1235: the q-defer fusion arm is in the same sweep —
                    // its reordering may not move one bit, at any planes value.
                    for q_defer in [false, true] {
                        let (out, st) = run(&client, &c, n_head, p, Some(planes), q_defer, None);
                        let out_diff = out.iter().zip(&ref_out).filter(|(a, b)| a != b).count();
                        let st_diff = st.iter().zip(&ref_state).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            (out_diff, st_diff),
                            (0, 0),
                            "planes={planes} q_defer={q_defer} p={p} adversarial={adversarial}: \
                             {out_diff} output / {st_diff} state words differ"
                        );
                    }
                }
            }
        }
        let launches_after = rec_mr_launch_count();
        assert!(
            launches_after > launches_before,
            "the vacuous guard: the G1 sweep must have dispatched the MR kernel"
        );
        // Issue 1235's own vacuous guard: the sweep's q-defer arms must have
        // reached the kernel (a silently-dead comptime specialization would
        // otherwise read as a tie).
        assert!(
            rec_qdefer_launch_count() > 0,
            "the vacuous guard: the G1 sweep must have dispatched the q-defer arm"
        );
        launches_before = launches_after;
        let _ = launches_before;
    }

    /// G1 (Issue 1236 T2): the chunked-carry kernel is bit-identical to the
    /// shipping multi-token kernel at every chunk boundary — the T1
    /// fold-order contract's control shape proven on the Metal lane.
    /// The chunk grid covers: single-token chunks (max boundary count),
    /// ragged tails (chunk ∤ p), one-chunk-covers-all (chunk ≥ p), and the
    /// serving chunk 512 with a ragged tail (513 = 512 + 1). The
    /// adversarial arm × the q-defer arm compose. Bit-identity is BY
    /// CONSTRUCTION (the kernel body is the incumbent's chain verbatim);
    /// the sweep exists because construction claims are exactly what G1
    /// gates exist to check (the 8829247b lesson).
    #[test]
    fn chunk_rec_is_bit_identical_to_multi_token() {
        let ctx = CubeCLContext::new().expect("CubeCL should initialize");
        let client = ctx.client();
        let n_head = 4;
        let launches_before = rec_chunk_launch_count();
        let mut cases_checked = 0usize;
        for adversarial in [false, true] {
            for &p in &[1usize, 7, 16, 63, 64, 130, 512, 513] {
                let c = case(n_head, p, 0x1236_0000 + p as u64, adversarial);
                let (ref_out, ref_state) = run(&client, &c, n_head, p, None, false, None);
                assert!(
                    ref_out.iter().any(|&b| b != 0),
                    "reference output is all zero at p={p} adversarial={adversarial}"
                );
                // The chunk grid: every value keeps every chunk boundary on
                // the 32-B bind-group offset alignment (scalar row = 4 f32
                // = 16 B at n_head 4, so boundaries must be EVEN token
                // counts; qkvx rows are 1536 B — always aligned). Values:
                // 32 (the aligned max-boundary control), 2, 16, 64, 128,
                // 512 (the serving chunk), 1024 (chunk ≥ p for the short
                // streams). The ragged TAIL chunk only SHORTENS the window
                // from an aligned boundary (7→2 at p=7? — no: chunk=2 at
                // p=7 gives boundaries 0,2,4,6 then tail len 1 — every
                // BOUNDARY stays even; the tail never creates one).
                for &chunk_len in &[32usize, 2, 16, 64, 128, 512, 1024] {
                    for q_defer in [false, true] {
                        let (out, st) = run(&client, &c, n_head, p, None, q_defer, Some(chunk_len));
                        let out_diff = out.iter().zip(&ref_out).filter(|(a, b)| a != b).count();
                        let st_diff = st.iter().zip(&ref_state).filter(|(a, b)| a != b).count();
                        assert_eq!(
                            (out_diff, st_diff),
                            (0, 0),
                            "chunk={chunk_len} q_defer={q_defer} p={p} adversarial={adversarial}: \
                             {out_diff} output / {st_diff} state words differ"
                        );
                        cases_checked += 1;
                    }
                }
            }
        }
        // Population floor: 8 p-values × 7 chunk-lengths × 2 q_defer × 2
        // adversarial = 224 chunked comparisons must have RUN (the
        // green-zero rule — a silently-empty grid would read as a pass).
        assert_eq!(
            cases_checked, 224,
            "the chunk G1 grid must run in full (got {cases_checked})"
        );
        // The vacuous guard: the sweep must have dispatched the chunk kernel.
        assert!(
            rec_chunk_launch_count() > launches_before,
            "the vacuous guard: the chunk G1 sweep must have dispatched the chunked kernel"
        );
    }

    /// G2 (Plan 607 D2, isolated-kernel half): the incumbent multi-token
    /// kernel vs the MR ladder at the Bonsai GDN layer shape (n_v=48, hd=128),
    /// interleaved median-of-9 — the CUDA twin's probe discipline
    /// (`prefill_cuda_deltanet.rs::test_rec_mr_timing_probe`) ported to the
    /// CubeCL/Metal lane. p=128 the pre-1146 production chunk; **p=512 the
    /// CURRENT serving chunk (the 1146 lane posture — the shape the E1
    /// ladder never probed)**; p=2048 the long-launch reference matching the
    /// CUDA twin's table. Inputs upload ONCE per
    /// shape; each timed call is launch + in-order-queue drain (a 4-byte
    /// read of a dedicated handle — wgpu queues are in-order, so the read
    /// waits for every prior enqueue; its fixed ~µs cost is arm-neutral).
    ///
    /// EXCLUSIVE-GPU cell: run with `--ignored --release` on a verified-idle
    /// box (Plan 607's Ultra binding — bmo/amo).
    #[test]
    #[ignore = "kernel-only timing probe - exclusive GPU window required; Ultra-only per Plan 607"]
    fn test_rec_mr_timing_probe() {
        let ctx = CubeCLContext::new().expect("CubeCL should initialize");
        let client = ctx.client();
        let (n_v, hd) = (48usize, 128usize);
        let v_dim = n_v * hd;
        // The drain handle: created once, read (4 bytes) after every launch.
        let sync_handle = client.create_from_slice(f32::as_bytes(&[1.0f32]));

        for p in [128usize, 512usize, 2048usize] {
            const ROUNDS: usize = 9;
            // Same LCG recipe + ranges as the CUDA twin's probe so the two
            // lanes' tables stay comparable.
            let mut seed = 0xDEFA_CE90_4001u64;
            let mut next = move || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as f32 / 16_777_216.0
            };
            let beta: Vec<f32> = (0..p * n_v).map(|_| 0.05 + next() * 0.90).collect();
            let decay: Vec<f32> = (0..p * n_v).map(|_| 0.5 + next() * 0.499).collect();
            let qkvx: Vec<f32> = (0..p * 3 * v_dim).map(|_| next() - 0.5).collect();
            let state: Vec<f32> = (0..n_v * hd * hd).map(|_| next() - 0.5).collect();

            let qkvx_h = client.create_from_slice(f32::as_bytes(&qkvx));
            let beta_h = client.create_from_slice(f32::as_bytes(&beta));
            let decay_h = client.create_from_slice(f32::as_bytes(&decay));
            let state_h = client.create_from_slice(f32::as_bytes(&state));
            let output_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p * v_dim]));

            let timed = |arm: Option<usize>, q_defer: bool| -> f64 {
                let t0 = std::time::Instant::now();
                unsafe {
                    match arm {
                        Some(planes) => {
                            DeltanetRecurrenceMultiTokenMRCubeCL::launch_with_gpu_handles::<
                                ActiveRuntime,
                            >(
                                &client,
                                qkvx_h.clone(),
                                beta_h.clone(),
                                decay_h.clone(),
                                state_h.clone(),
                                output_h.clone(),
                                n_v,
                                hd,
                                p,
                                planes,
                                q_defer,
                            )
                        }
                        None => DeltanetRecurrenceMultiTokenCubeCL::launch_with_gpu_handles::<
                            ActiveRuntime,
                        >(
                            &client,
                            qkvx_h.clone(),
                            beta_h.clone(),
                            decay_h.clone(),
                            state_h.clone(),
                            output_h.clone(),
                            n_v,
                            hd,
                            p,
                        ),
                    }
                }
                // In-order drain: this read executes only after the launch.
                let _ = f32::from_bytes(&client.read_one_unchecked(sync_handle.clone()));
                t0.elapsed().as_secs_f64() * 1e3
            };

            // Arms: the plain incumbent, every ladder arm, and the q-defer
            // fusion arm composed with every ladder arm (issue 1235 — the
            // bar reads the SERVING posture, planes=8 ± defer).
            let arms: Vec<(Option<usize>, bool)> = std::iter::once((None, false))
                .chain(
                    REC_MR_PLANES_LADDER
                        .iter()
                        .flat_map(|&pl| [(Some(pl), false), (Some(pl), true)]),
                )
                .collect();

            // Warmup: every arm once, then the baseline hard (JIT + caches).
            for arm in &arms {
                let _ = timed(arm.0, arm.1);
            }
            for _ in 0..3 {
                let _ = timed(None, false);
            }

            let n_arms = arms.len();
            let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(ROUNDS); n_arms];
            for _ in 0..ROUNDS {
                for (a, arm) in arms.iter().enumerate() {
                    samples[a].push(timed(arm.0, arm.1)); // baseline interleaved every round
                }
            }
            for row in &mut samples {
                row.sort_by(|x, y| x.total_cmp(y));
            }
            let med: Vec<f64> = samples.iter().map(|r| r[ROUNDS / 2]).collect();
            println!(
                "[rec-mr-timing-cubecl] n_v={n_v} hd={hd} p={p} (median of {ROUNDS}, interleaved):"
            );
            println!("  planes=1-equivalent baseline: {:8.3} ms (1.000x)", med[0]);
            for (a, m) in med.iter().enumerate().skip(1) {
                let (pl, qd) = arms[a];
                let tag = if qd { " qdefer" } else { "" };
                println!(
                    "  planes={:<2}{tag:<8}: {:8.3} ms ({:.3}x)",
                    pl.unwrap_or_default(),
                    m,
                    med[0] / m,
                );
            }
            // The serving-posture pair, spelled out (the bar: qdefer ≥3% over
            // plain at planes=8, p=512).
            let i_plain = arms.iter().position(|a| *a == (Some(8usize), false));
            let i_defer = arms.iter().position(|a| *a == (Some(8usize), true));
            if let (Some(ip), Some(id)) = (i_plain, i_defer) {
                println!(
                    "  [bar] planes=8 qdefer vs plain: {:.3}x (>= 1.03 graduates)",
                    med[ip] / med[id]
                );
            }
        }
    }

    /// G2 (Issue 1236 T2, isolated-kernel half): the chunked-carry kernel at
    /// its natural arms vs the INCUMBENT SERVING arm (MR planes=8) — the
    /// Bench-1233 instrument posture (interleaved median-of-9, inputs
    /// uploaded once per shape, in-order-queue drain through a dedicated
    /// 4-byte handle read). p=128 context, **p=512 the DECIDING shape**
    /// (the serving chunk since the 1146 lane), p=2048 the long-launch
    /// reference. Graduation bar (pre-registered in the issue): the best
    /// chunked arm ≥ 3% over MR planes=8 at p=512, two-run stable — the
    /// same bar Bench 1233 used, so a pass graduates straight to the
    /// serving decider (T3) and a miss closes the lane measured-negative.
    /// Chunked arms ride the promoted planes=8 geometry (the G1 gate's
    /// default) with one planes=1 pole for the geometry axis; q-defer
    /// composes on both sides (the serving bar pair from the T0 probe).
    ///
    /// EXCLUSIVE-GPU cell: run with `--ignored --release` on a verified-idle
    /// Metal box (bmo preferred per the issue; amo when it clears).
    #[test]
    #[ignore = "kernel-only timing probe - exclusive GPU window required; Metal-only per the 1236 issue"]
    fn test_rec_chunk_timing_probe() {
        let ctx = CubeCLContext::new().expect("CubeCL should initialize");
        let client = ctx.client();
        // The Bonsai GDN layer shape, identical to the T0 probe's posture so
        // the three tables (CUDA twin, MR probe, this probe) stay comparable.
        let (n_head, hd) = (48usize, 128usize);
        let v_dim = n_head * hd;
        let sync_handle = client.create_from_slice(f32::as_bytes(&[1.0f32]));

        for p in [128usize, 512usize, 2048usize] {
            const ROUNDS: usize = 9;
            // Same LCG recipe + ranges as the MR probe (and through it the
            // CUDA twin) — comparable tables across lanes.
            let mut seed = 0x1236_CE90_4001u64;
            let mut next = move || {
                seed = seed
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                (seed >> 40) as f32 / 16_777_216.0
            };
            let beta: Vec<f32> = (0..p * n_head).map(|_| 0.05 + next() * 0.90).collect();
            let decay: Vec<f32> = (0..p * n_head).map(|_| 0.5 + next() * 0.499).collect();
            let qkvx: Vec<f32> = (0..p * 3 * v_dim).map(|_| next() - 0.5).collect();
            let state: Vec<f32> = (0..n_head * hd * hd).map(|_| next() - 0.5).collect();

            let qkvx_h = client.create_from_slice(f32::as_bytes(&qkvx));
            let beta_h = client.create_from_slice(f32::as_bytes(&beta));
            let decay_h = client.create_from_slice(f32::as_bytes(&decay));
            let state_h = client.create_from_slice(f32::as_bytes(&state));
            let output_h = client.create_from_slice(f32::as_bytes(&vec![0.0f32; p * v_dim]));

            // Arm = (chunk_len, planes, q_defer); chunk None = the
            // unchunked MR launcher at `planes` (None planes = the plain
            // incumbent — never the denominator here; the bar reads the
            // SERVING arm).
            let arms: Vec<(Option<usize>, Option<usize>, bool)> = vec![
                (None, Some(8), false), // the incumbent serving arm (denominator)
                (None, Some(8), true),  // serving qdefer context (the T0 bar pair)
                (Some(32), Some(8), false),
                (Some(32), Some(8), true),
                (Some(128), Some(8), false),
                (Some(128), Some(8), true),
                (Some(512), Some(8), false),
                (Some(512), Some(8), true),
                (Some(128), Some(1), false), // the planes pole (geometry axis)
            ];

            let timed = |arm: (Option<usize>, Option<usize>, bool)| -> f64 {
                let t0 = std::time::Instant::now();
                unsafe {
                    match arm {
                        (Some(chunk_len), planes, q_defer) => {
                            DeltanetRecurrenceMultiTokenChunkCubeCL::launch_chunked_with_gpu_handles::<
                                ActiveRuntime,
                            >(
                                &client,
                                qkvx_h.clone(),
                                beta_h.clone(),
                                decay_h.clone(),
                                state_h.clone(),
                                output_h.clone(),
                                n_head,
                                hd,
                                p,
                                chunk_len,
                                planes.expect("chunked arms ride a concrete planes arm"),
                                q_defer,
                            )
                        }
                        (None, Some(planes), q_defer) => {
                            DeltanetRecurrenceMultiTokenMRCubeCL::launch_with_gpu_handles::<
                                ActiveRuntime,
                            >(
                                &client,
                                qkvx_h.clone(),
                                beta_h.clone(),
                                decay_h.clone(),
                                state_h.clone(),
                                output_h.clone(),
                                n_head,
                                hd,
                                p,
                                planes,
                                q_defer,
                            )
                        }
                        (None, None, _) => {
                            DeltanetRecurrenceMultiTokenCubeCL::launch_with_gpu_handles::<
                                ActiveRuntime,
                            >(
                                &client,
                                qkvx_h.clone(),
                                beta_h.clone(),
                                decay_h.clone(),
                                state_h.clone(),
                                output_h.clone(),
                                n_head,
                                hd,
                                p,
                            )
                        }
                    }
                }
                // In-order drain: this read executes only after the launch.
                let _ = f32::from_bytes(&client.read_one_unchecked(sync_handle.clone()));
                t0.elapsed().as_secs_f64() * 1e3
            };

            // Warmup: every arm once, then the denominator hard (JIT + caches).
            for arm in &arms {
                let _ = timed(*arm);
            }
            for _ in 0..3 {
                let _ = timed((None, Some(8), false));
            }

            let n_arms = arms.len();
            let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(ROUNDS); n_arms];
            for _ in 0..ROUNDS {
                for (a, arm) in arms.iter().enumerate() {
                    samples[a].push(timed(*arm)); // denominator interleaved every round
                }
            }
            for row in &mut samples {
                row.sort_by(|x, y| x.total_cmp(y));
            }
            let med: Vec<f64> = samples.iter().map(|r| r[ROUNDS / 2]).collect();
            println!(
                "[rec-chunk-timing-cubecl] n_head={n_head} hd={hd} p={p} (median of {ROUNDS}, interleaved):"
            );
            for (a, m) in med.iter().enumerate() {
                let (chunk, planes, qd) = arms[a];
                let side = if chunk.is_some() { "chunk" } else { "mr" };
                let tag = if qd { " qdefer" } else { "" };
                println!(
                    "  {side} chunk={:<4} planes={:<2}{tag:<8}: {:8.3} ms",
                    chunk.map(|c| c.to_string()).unwrap_or_else(|| "-".into()),
                    planes.map(|q| q.to_string()).unwrap_or_else(|| "-".into()),
                    m,
                );
            }
            // The pre-registered bar: the BEST chunked median vs the
            // incumbent serving arm (mr planes=8 plain), at every shape;
            // the deciding read is p=512.
            let i_denom = arms
                .iter()
                .position(|a| *a == (None, Some(8usize), false))
                .expect("the denominator arm must exist");
            let best_chunk = med
                .iter()
                .zip(arms.iter())
                .filter(|(_, (chunk, _, _))| chunk.is_some())
                .map(|(m, _)| *m)
                .fold(f64::INFINITY, f64::min);
            println!(
                "  [bar] best chunked vs mr-planes8: {:.3}x (>= 1.03 graduates; DECIDING SHAPE p=512)",
                med[i_denom] / best_chunk,
            );
        }
    }
}
