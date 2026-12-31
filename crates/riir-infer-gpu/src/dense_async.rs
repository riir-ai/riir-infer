//! Issue 1324 T2a — the dense-async 128K decode arm.
//!
//! The serving FA decode kernel ([`qwen_attention_decode_gated_f32`], one
//! workgroup per head over ONE token's Q row) is launched once per token per
//! FA layer; at 128K the launch reads the whole f32 KV prefix per launch and
//! the read IS the step (the T0 share, ~72%). This module halves the read on
//! the converted set 𝒦: a PAIR kernel computes two query rows'
//! online-softmax states in ONE KV-prefix pass, launched every second token;
//! the one-token register law (the T1 census's consume[t−1] shift) is what
//! licenses the deferral — token t consumes slot t−1, so a launch covering
//! {t−1, t} at even tokens satisfies every consumer one step early.
//!
//! Per-row numerics are BIT-EXACT to the single-query kernel: same tile walk,
//! same per-row serial chains, same Issue-715 barriers — two independent
//! running (max, sum, out) triples instead of one, one score slab per row.
//! The determinism law (Issue 940) binds the pair kernel's fold order to the
//! single-query per-row order; `pair_matches_single_to_bits` is the pin.
//!
//! Schedule (per converted layer, per decode step):
//! - steps 1–5 (projections / QK-norm / RoPE / KV-append) run EVERY token
//!   unchanged — the KV cache stays complete (the shifted reference's
//!   precondition);
//! - even parity token: the fresh Q row (`attn_q`) + the previous token's
//!   captured Q row (`prev_q` staging) feed ONE pair launch writing slot-0 =
//!   prev, slot-1 = current into a `[2 * q_dim]` double buffer;
//! - odd parity token: NO attention launch — the `wo` consumer reads the
//!   previous launch's slot-1 row (its own position's attention, one step
//!   stale — the register law, bit-identical to the synchronous shifted
//!   reference).
//!
//! Env law (the issue's binding law): `RIIR_ASYNC_DECODE` is PROMOTE-ONLY —
//! it arms ONLY on the exact literal `1`; unset or any other value is the
//! byte-identical incumbent. Feature `dense_async` gates the compile; the
//! env gates the arm. Never in `production` before the GOAT cell passes.
//!
//! Engagement proof (the Bench-996 vacuous-guard law): [`pair_launch_count`]
//! increments ONLY at the pair launch site — the fixture asserts the delta
//! equals exactly half the decoded token count on converted layers.

#![cfg(feature = "dense_async")]

use crate::cubecl_runtime::ActiveRuntime;
use cubecl::prelude::*;
use cubecl::server::Handle;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

/// The T1b-converted layer set 𝒦 (bench 1352, artifact T1BC1
/// `0b4f59ae166ad1d9`, the damage-ascending ladder stopped at the 3.0pp
/// band). ABSOLUTE attention-layer indices in the Bonsai-2.5-27B block map
/// (64 blocks, interval 4 — the FA layers are the Attention-type ones; the
/// table is DATA from the census artifact, never re-derived).
pub const CONVERTED_LAYERS: &[usize] = &[31, 7, 15, 27, 19, 55, 35, 47, 39, 3, 23];

/// Is `layer_idx` in the converted set?
pub fn is_converted(layer_idx: usize) -> bool {
    CONVERTED_LAYERS.contains(&layer_idx)
}

/// The PROMOTE-ONLY env arm — the exact literal `1` arms; unset or any other
/// value keeps the incumbent byte-identically (the env-switch law).
pub fn async_armed() -> bool {
    static ARMED: OnceLock<bool> = OnceLock::new();
    *ARMED.get_or_init(|| {
        std::env::var("RIIR_ASYNC_DECODE")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// Engagement counter — +1 per pair launch, touched by nothing else (the
/// Bench-996 law: a green toggle that never reaches the kernel proves
/// nothing).
static PAIR_LAUNCHES: AtomicU64 = AtomicU64::new(0);

pub fn pair_launch_count() -> u64 {
    PAIR_LAUNCHES.load(Ordering::Relaxed)
}

/// Serialize tests that measure [`pair_launch_count`] deltas (the fixture's
/// own coordination — libtest runs tests concurrently in one process, and
/// a concurrent pair launch would land inside a measured window). The
/// production path never touches this.
pub fn pair_launch_lock() -> &'static std::sync::Mutex<()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    &LOCK
}

/// The per-layer schedule state carried on the forward struct (allocated
/// once per converted layer at begin-time — never the steady-state hot
/// path; the resident lane's ring shape):
/// - `parity`: the per-converted-layer token parity (even = launch token;
///   the position-0 boundary is self-consumed — the census convention,
///   fixture-pinned);
/// - `prev_q` / `prev_gate`: the previous token's captured Q row and gate
///   (`[q_dim]` each, written EVERY token before sub-stage 3 on converted
///   layers — the register law's stalling);
/// - `query_pair` / `gate_pair`: the pair kernel's doubled inputs
///   (`[2 * q_dim]`, slot-0 = prev, slot-1 = current);
/// - `pair_out`: the pair kernel's output double buffer (`[2 * q_dim]`).
pub struct LayerScheduleState {
    pub parity: u64,
    pub prev_q: Handle,
    pub prev_gate: Handle,
    pub query_pair: Handle,
    pub gate_pair: Handle,
    pub pair_out: Handle,
}

impl LayerScheduleState {
    /// Allocate the staging handles once per converted layer (begin-time,
    /// never the steady-state hot path — the resident lane's ring shape).
    pub fn new(client: &ComputeClient<ActiveRuntime>, q_dim: usize) -> Self {
        let zeros = vec![0.0f32; q_dim];
        let pair_zeros = vec![0.0f32; 2 * q_dim];
        Self {
            parity: 0,
            prev_q: client.create_from_slice(f32::as_bytes(&zeros)),
            prev_gate: client.create_from_slice(f32::as_bytes(&zeros)),
            query_pair: client.create_from_slice(f32::as_bytes(&pair_zeros)),
            gate_pair: client.create_from_slice(f32::as_bytes(&pair_zeros)),
            pair_out: client.create_from_slice(f32::as_bytes(&pair_zeros)),
        }
    }

    /// Advance the parity and answer "launch the pair this token?" The
    /// FIRST token at a converted layer is self-consumed (no previous row
    /// exists — the census boundary convention): parity 0 returns false
    /// AND seeds the staging, so the next token is the first launch.
    pub fn tick(&mut self) -> bool {
        let launch = self.parity > 0 && self.parity.is_multiple_of(2);
        self.parity += 1;
        launch
    }
}

// ---------------------------------------------------------------------------
// The pair kernel — the bit-exact twin of `qwen_attention_decode_gated_f32`
// (Issue 940: the per-row fold order is THE contract; the only deltas are
// the second query row and the doubled output slot indexing).
// ---------------------------------------------------------------------------
//
// Handles (all f32):
// - `query_pair`: `[2 * n_head * head_dim]` — slot-0 = the PREVIOUS token's
//   captured Q row, slot-1 = the CURRENT token's fresh row (`attn_q`).
// - `key_cache` / `value_cache`: `[n_positions * n_kv_head * head_dim]` —
//   the SAME planes the single kernel reads (steps 1–5 ran for both rows).
// - `gate_pair`: `[2 * n_head * head_dim]`.
// - `attn_pair_out`: `[2 * n_head * head_dim]` — slot-0 = prev row's
//   attention, slot-1 = current row's (the wo consumer picks per parity).
// - `params`: `[head_dim, n_head, n_kv_head, n_positions, scale]`.
//
// Each workgroup = one (query_slot, head) pair; the per-row arithmetic is
// the single-query kernel VERBATIM (the tile walk, the Issue-715 max tree
// to stride 1, the serial Phase-4 chains, the back-edge barrier).
#[cfg(feature = "dense_async")]
#[cube(launch_unchecked)]
#[allow(clippy::assign_op_pattern, reason = "CubeCL macro expansion")]
fn qwen_attention_decode_gated_pair_f32(
    query_pair: &[f32],
    key_cache: &[f32],
    value_cache: &[f32],
    gate_pair: &[f32],
    attn_pair_out: &mut [f32],
    params: &[f32],
) {
    let head_dim = params[0usize] as u32;
    let n_head = params[1usize] as u32;
    let n_kv_head = params[2usize] as u32;
    let n_positions = params[3usize] as u32;
    let scale = params[4usize];
    // Per-row causal prefix: slot-1 (current, position t) attends keys
    // 0..=t (params[3]); slot-0 (previous, t−1) attends keys 0..=t−1
    // (params[5]) — never its successor's just-appended key. The single-
    // query kernel's n_positions semantics preserved PER ROW, so each
    // row's tile walk matches its own incumbent run exactly (the Issue-940
    // bit-exactness contract holds per row, tile count included).
    let n_positions_prev = params[5usize] as u32;

    let cube_size = head_dim;
    // Cube grid = (2 * n_head, 1, 1): slot = cube / n_head, head = cube % n_head.
    let head_idx =
        ABSOLUTE_POS as u32 % cube_size.max(1) * 0u32 + (ABSOLUTE_POS as u32 / cube_size) % n_head;
    let slot = ABSOLUTE_POS as u32 / (cube_size * n_head);
    let tid = UNIT_POS;

    if head_idx >= n_head || slot >= 2u32 {
        terminate!();
    }

    let head_off = head_idx * head_dim;
    let slot_off = slot * n_head * head_dim;
    let row_n_positions = if slot == 0u32 {
        n_positions_prev
    } else {
        n_positions
    };

    if row_n_positions == 0u32 {
        if tid < head_dim {
            attn_pair_out[(slot_off + head_off + tid) as usize] = f32::new(0.0f32);
        }
        terminate!();
    }

    let kv_stride = n_kv_head * head_dim;
    let kv_group = head_idx * n_kv_head / n_head;
    let kv_off = kv_group * head_dim;

    let valid_dim = tid < head_dim;

    let mut smem = Shared::<[f32]>::new_slice(256usize);

    let mut running_max = f32::new(-1e30f32);
    let mut running_sum = f32::new(0.0f32);
    let mut running_out = f32::new(0.0f32);

    let q_base = slot_off + head_off;

    let n_tiles = row_n_positions.div_ceil(cube_size);
    let mut tile = 0u32;
    while tile < n_tiles {
        let tile_base = tile * cube_size;
        let pos = tile_base + tid;
        let valid_pos = pos < row_n_positions;

        let mut my_score = f32::new(-1e30f32);
        if valid_pos {
            let k_base = pos * kv_stride + kv_off;
            let mut dot = f32::new(0.0f32);
            let mut d = 0u32;
            while d < head_dim {
                dot += query_pair[(q_base + d) as usize] * key_cache[(k_base + d) as usize];
                d += 1u32;
            }
            my_score = dot * scale;
        }
        smem[tid as usize] = my_score;
        sync_cube();

        // Issue-715 max tree to stride 1 (verbatim per-row semantics).
        if cube_size > 128u32 {
            if tid < 128u32 && smem[(tid + 128u32) as usize] > smem[tid as usize] {
                smem[tid as usize] = smem[(tid + 128u32) as usize];
            }
            sync_cube();
        }
        let mut stride = 64u32;
        while stride > 0u32 {
            if tid < stride && smem[(tid + stride) as usize] > smem[tid as usize] {
                smem[tid as usize] = smem[(tid + stride) as usize];
            }
            sync_cube();
            stride /= 2u32;
        }

        let tile_max = smem[0usize];
        sync_cube();

        let new_max = if tile_max > running_max {
            tile_max
        } else {
            running_max
        };

        let exp_prev = (running_max - new_max).exp();
        let exp_tile = (tile_max - new_max).exp();

        running_sum = running_sum * exp_prev;
        running_out = running_out * exp_prev;
        running_max = new_max;

        if valid_pos {
            smem[tid as usize] = exp_tile * (my_score - tile_max).exp();
        } else {
            smem[tid as usize] = f32::new(0.0f32);
        }
        sync_cube();

        let mut tile_sum = f32::new(0.0f32);
        let mut acc = f32::new(0.0f32);
        let mut p = 0u32;
        while p < cube_size {
            let kv_pos = tile_base + p;
            if kv_pos < row_n_positions {
                let weight = smem[p as usize];
                tile_sum = tile_sum + weight;
                if valid_dim {
                    let v_idx = kv_pos * kv_stride + kv_off + tid;
                    acc += weight * value_cache[v_idx as usize];
                }
            }
            p += 1u32;
        }
        if valid_dim {
            running_out += acc;
        }
        running_sum = running_sum + tile_sum;

        // Issue-715 race (b): the back-edge barrier, verbatim.
        sync_cube();

        tile += 1u32;
    }

    // Final normalization + fused output gate (verbatim; doubled slot base).
    if valid_dim {
        let inv_sum = f32::new(1.0f32) / running_sum;
        let raw = running_out * inv_sum;
        let g = gate_pair[(q_base + tid) as usize];
        let neg_g = f32::new(0.0f32) - g;
        let sig = f32::new(1.0f32) / (f32::new(1.0f32) + neg_g.exp());
        attn_pair_out[(q_base + tid) as usize] = raw * sig;
    }
}

/// The pair kernel's launcher (the single kernel's launch shape, doubled).
#[cfg(feature = "dense_async")]
pub struct QwenAttentionDecodeGatedPairCubeCL;

#[cfg(feature = "dense_async")]
impl QwenAttentionDecodeGatedPairCubeCL {
    /// # Safety
    /// - `query_pair_handle`, `gate_pair_handle`, `attn_pair_out_handle`:
    ///   `2 * n_head * head_dim` f32 each (slot-0 = prev, slot-1 = current)
    /// - cache handles: `n_positions * n_kv_head * head_dim` f32 each
    /// - `n_positions_prev`: the PREVIOUS row's causal prefix length
    ///   (`n_positions - 1` at the schedule's pair launch — row t−1 attends
    ///   keys `0..=t−1`, never its successor's just-appended key; the
    ///   single-query kernel's n_positions semantics per row).
    pub unsafe fn launch<R: Runtime>(
        client: &ComputeClient<R>,
        query_pair_handle: Handle,
        key_cache_handle: Handle,
        value_cache_handle: Handle,
        gate_pair_handle: Handle,
        attn_pair_out_handle: Handle,
        head_dim: usize,
        n_head: usize,
        n_kv_head: usize,
        n_positions: usize,
        n_positions_prev: usize,
    ) {
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let params: [f32; 6] = [
            head_dim as f32,
            n_head as f32,
            n_kv_head as f32,
            n_positions as f32,
            scale,
            n_positions_prev as f32,
        ];
        let params_handle = crate::params_cache::params_handle(client, f32::as_bytes(&params));
        let pair_len = 2 * n_head * head_dim;
        let kv_len = n_positions * n_kv_head * head_dim;

        unsafe {
            qwen_attention_decode_gated_pair_f32::launch_unchecked::<R>(
                client,
                CubeCount::Static((2 * n_head) as u32, 1, 1),
                CubeDim::new_1d(head_dim as u32),
                BufferArg::from_raw_parts(query_pair_handle, pair_len),
                BufferArg::from_raw_parts(key_cache_handle, kv_len),
                BufferArg::from_raw_parts(value_cache_handle, kv_len),
                BufferArg::from_raw_parts(gate_pair_handle, pair_len),
                BufferArg::from_raw_parts(attn_pair_out_handle, pair_len),
                BufferArg::from_raw_parts(params_handle, 6),
            );
        }
        PAIR_LAUNCHES.fetch_add(1, Ordering::Relaxed);
    }
}
