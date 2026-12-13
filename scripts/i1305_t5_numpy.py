#!/usr/bin/env python3
# scripts/i1305_t5_numpy.py — plan 643 B1 stage-2 (T5) numpy oracle: the vendor
# MoE decode path transcribed from .raw/exl3-history @ 896a4f12 — the DP4A
# kernels (exl3_moe_coop_dp4a.cu `exl3_moe_coop_dp4a_{a,b}_kernel`, BSZ1=true),
# NOT the MMA coop kernels of census row T5.
#
# PREMISE CORRECTION this oracle lands (the transcription-contract finding):
# the census's T5 row (RAW_MUL1 fp32-MMA a/b kernels) describes the bsz>=3
# twin. The DECODE twin at bsz==1 is the dp4a scalar path — selected FIRST at
# exl3_moe_coop.cu:184 (`if (p.bsz == 1 || ...)`; comment "Use the scalar/dp4a
# register-streaming path for single-token decode (guaranteed nrows == 1)"),
# and the pre-ladder `exl3_moe_coop_fp32_try_launch` (:163) requires topk==1 —
# Qwen4's topk=8 declines it. The MMA kernels only launch when the dp4a select
# declines (EXL3_MOE_DP4A=0, cb!=2, or smem > 98 KB) or bsz >= 3 — none of
# which hold on the 35B decode posture. The dp4a gemv numerics ARE the T2
# fp32-exact class (mul1_w_fp32, the same K_INV/K_RESID constants, fp32
# staging, fmaf chains); the MoE-specific half is the a->b handoff epilogue +
# the b-stage token reduction + the shared-expert merge.
#
# Dispatch facts pinned (Qwen4-35B-A3B decode: bsz=1, topk=8, Hi=2048, I=512,
# Ho=2048, K4 cb2 uniform; the oracle 4090 = Ada, cc 8.9 >= CC_ADA, 128 SMs):
#   * pick_dp4a_wide (:983): `if (!bsz1) return false;` first — bsz1=true ⇒
#     narrow ALWAYS (the cc test never reached). WN=1, WKK=8, TCOLS=64.
#   * ksplit_a = moe_coop_pick_ksplit(base_a, Hi/16, max_split, dev)
#     (exl3_moe_coop.cu:104-112): base_a = slots·nproj·(I/TCOLS)
#     = 8·2·8 = 128; want = ceil(num_sms/base) = 1; kcap = max(kslices/64, 1)
#     = 2; max_split ≥ 1 ⇒ ksplit_a = 1. ksplit_b: base_b = 8·(2048/64) = 256,
#     kcap = max(32/64, 1) = 1 ⇒ ksplit_b = 1. Both fixed-order multi-partial
#     folds degenerate to single-partials at these shapes (the loops stay
#     generic below).
#   * p.sh_out: the coop kernel sees the shared expert only when the layer's
#     shared expert is BC-fused (bc_sh_exp) — Qwen4's is (GatedMLP with a bc,
#     qwen4_exp.py:299-315) and its gate rides a fused fp16 weight
#     (blocksparse_mlp.cpp:355-360, the add_sigmoid_gate_proj arm; the width-1
#     K/V gate passes the :356 contiguous-half-width-1 test). So sh_out IS
#     set: kernel B merges sigmoid-gate(shared_out) into the routed sum.
#     shared_gate_w=None turns the merge off (the kernel's own arm at :392).
#   * Router weights arrive fp16 (routing_std → .half(); routing.cu:713) and
#     slot_info upconverts with __half2float (:243-258) — weights are consumed
#     THROUGH fp16 (half-rounded in the fixture builder).
#   * Activation: gated SiLU, act_limit = 0 (block_sparse_mlp.py:165-166 —
#     Qwen4 never passes a limit; the clamp branch is dead), so
#     a = act_silu(g) · u elementwise (act_gate :141-160 with limit == 0).
#
# The __expf / __fdividef caveats (disclosed, plan 643): the SFU ex2.approx
# has no public bit-exact spec, and act_silu's `__fdividef(1.0f, 1.0f + e)`
# is the div.approx.f32 fast division (~2 ulp). The oracle uses the
# exact-emulation candidates (RN x·log2(e) mul + correctly-rounded 2^; f64
# divide → RN f32) — the residual is absorbed by the fp16 act_out rounding in
# the overwhelming majority of values; the residual class is the lane's known
# approximation, falsifiable at the model-level diagnostic and re-openable
# with the 4090 booking (issue 1326's scope covers the SFU class).
#
# Sources cited file:line (v1.7.2):
#   exl3_moe_coop_dp4a.cu :44-48 (MUL1_M/MAGIC/K_INV/K_RESID — T2-identical),
#     :98-126 (pick_dp4a_wide + geometry), :104-112 (moe_coop_pick_ksplit,
#     in exl3_moe_coop.cu), :175-196 (warp_sum_a_f32/f16), :417-560
#     (dp4a_gemv_tile BSZ1: fa0/fa1 chains + per-warp bias fold + sh_red),
#     :632-636 (the narrow fold loop), :670-800 (kernel A: rotate staging +
#     gemv + the chunk epilogue — identical to the MMA kernel's),
#     :803-993 (kernel B: act_out f32 staging + gemv + the token reduction
#     + shared merge),
#   exl3_moe_coop_kernel.cuh :118-148 (act_* fp32 forms + act_gate),
#     :150-182 (had128), :200-232 (load/scale/store_h4), :243-258 (slot_info),
#   activation.cu :13 (NUM_THREADS_P 1024) + activation_kernels.cuh :112-118
#     (_sigmoid_fast_exp) + :430-475 (add_sigmoid_proj_kernel_f: the strided
#     half-weight dot + block reduce + _sigmoid_fast_exp + the x·syw merge),
#   reduction.cuh :87-100 (warp_reduce_sum_f — shfl_down descending pairs),
#     :145-171 (block_reduce_sum_broadcast_f).
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1305_t2_numpy as t2  # the pinned T2 oracle: ring decode + hadamard helpers

fma32 = t2.fma32
add32 = t2.add32
mul32 = t2.mul32
had128_reg = t2.had128_reg
ring_weights_all = t2.ring_weights_all
LANES = t2.LANES
K_INV32 = t2.K_INV32
K_RESID32 = t2.K_RESID32
R_SCALE32 = t2.R_SCALE32

L2E32 = np.float32(1.4426950408889634)  # CUDART_L2E_F (the __expf pre-mul)

# dp4a tile geometry, narrow (BSZ1): exl3_moe_coop_dp4a.cu :98-102.
DP4A_WARPS = 8
DP4A_WN = 1
DP4A_WKK = DP4A_WARPS // DP4A_WN  # 8
DP4A_TCOLS = DP4A_WN * 64         # 64
DP4A_GPC = 128 // DP4A_TCOLS      # 2 groups per 128-col block


def expf_fast(x):
    """__expf's exact-emulation candidate (the t6 oracle's form): RN f32
    x·log2(e), then a correctly-rounded 2^."""
    return np.exp2(mul32(x, L2E32).astype(np.float64)).astype(np.float32)


def silu_fast(x):
    """act_silu (exl3_moe_coop_kernel.cuh:104-108): x * __fdividef(1, 1+e);
    the div.approx is emulated correctly-rounded (the header caveat)."""
    e = expf_fast(-x)
    inv = (np.float64(1.0) / (np.float64(1.0) + np.float64(e))).astype(np.float32)
    return mul32(x, inv)


def sigmoid_fast_exp(x):
    """_sigmoid_fast_exp (activation_kernels.cuh:112-116): 1/(1+__expf(-x)),
    the shared-expert gate form."""
    e = expf_fast(-x)
    return (np.float64(1.0) / (np.float64(1.0) + np.float64(e))).astype(np.float32)


def f16_round(x):
    """__float2half_rn (store_h4 / the C stores): one RN to fp16."""
    return np.asarray(x, np.float32).astype(np.float16)


def half_up(x16):
    return np.asarray(x16, np.float32)


def warp_sum_a(A, ks0, ks1):
    """warp_sum_a_f32 (:175-184): per-lane strided sum over the warp's slice
    range, then the xor butterfly 16..1. Returns the warp's total (lane 0)."""
    lo, hi = ks0 * 16, ks1 * 16
    lane_acc = np.zeros(32, np.float32)
    for lane in range(32):
        acc = np.float32(0.0)
        for i in range(lo + lane, hi, 32):
            acc = add32(acc, np.float32(A[i]))
        lane_acc[lane] = acc
    for o in (16, 8, 4, 2, 1):
        lane_acc = add32(lane_acc, lane_acc[LANES ^ o])
    return lane_acc[0]


def rotate_chunk_f32(x_f16, suh_f32, c):
    """rotate_chunk_f32 (:116-133): load half4, f32 upconvert, *suh (fp32),
    had128 (fp32 + R_SCALE). One 128-chunk -> the staged f32 values."""
    col = np.arange(c * 128, (c + 1) * 128)
    v = mul32(half_up(x_f16[col]), suh_f32[col])
    v = had128_reg(v.reshape(32, 4)).reshape(-1)
    return v


def warp_k_ranges(kslices_all, ksplit, wkk=DP4A_WKK):
    """The dp4a warp split (:449-451, per stage): the STAGE's k range is
    [kslices_all·ks/ksplit, kslices_all·(ks+1)/ksplit); within it each of the
    WKK warps takes chunk = ceil(range/WKK) slices starting at wk·chunk,
    clipped to k_end. Returns [(ks0, ks1) per warp] over all ksplit stages."""
    out = []
    for ks in range(ksplit):
        k_begin = kslices_all * ks // ksplit
        k_end = kslices_all * (ks + 1) // ksplit
        kslices = k_end - k_begin
        chunk = -(-kslices // wkk)
        for wk in range(wkk):
            ks0 = k_begin + wk * chunk
            ks1 = min(k_end, ks0 + chunk)
            out.append((ks0, ks1))
    return out


def moe_pick_ksplit(base, kslices, num_sms=128):
    """moe_coop_pick_ksplit (exl3_moe_coop.cu:104-112), ksplit_env unset.
    max_split = max(1, slots_max/slots) never binds below want/kcap on the
    35B shapes (slots_max = _bszn_cap()·topk ≥ slots)."""
    want = -(-num_sms // max(base, 1))
    kcap = max(kslices // 64, 1)
    return max(1, min(min(want, kcap), 1 << 30))


def gemv_bsz1(vals, tiles_out, x_f16, suh_f32, ksplit, kin, nout, c_f32,
              rotated=True):
    """One dp4a BSZ1 GEMV row-set for ONE slot (nrows=1): the full narrow
    decomposition — groups of 64 columns (nout/64), per (group) the WKK
    warps' slice chunks, the fa chains, the per-warp bias fold, the
    sequential cross-warp fold, and the C store (one RN to fp16 when
    half-C). `rotated` selects the staging spelling: the a-kernel stages
    x·suh + had128 (rotate_chunk_f32 :116-133); the b-kernel stages act_out
    RAW (unpack_h4 :861-868 — the handoff already rotated it), so it passes
    rotated=False and ignores suh_f32.

    `vals` = the layer's ring-decoded weights, flat
    [tile_global = (krow·tiles_out + col_tile)][256]; `ksplit` = the stage's
    derived value (1 at the 35B decode shapes)."""
    kslices_all = kin // 16
    groups = nout // DP4A_TCOLS
    out = np.zeros(nout, np.float32)
    # The kernel resets/reduces per (group) BLOCK: sh_red holds the block's
    # [WKK][1][64] partials; the fold sums the WKK warps in order (:632-636).
    # Group g covers columns [g·64, (g+1)·64). Tile indexing: tiles are
    # [krow][col-tile] row-major, tile_global = krow·tiles_out + col_tile,
    # with col_tile = col_base/16 + r (the emit's tile within the group).
    for g in range(groups):
        col_base = g * DP4A_TCOLS
        red = np.zeros((DP4A_WKK, DP4A_TCOLS), np.float32)
        for wi, (ks0, ks1) in enumerate(warp_k_ranges(kslices_all, ksplit)):
            if ks1 <= ks0:
                continue
            # stage the warp's slice chunks — two kernel spellings (the
            # a-kernel rotate / the b-kernel raw unpack, per `rotated`)
            c_lo = ks0 * 16 // 128
            c_hi = -(-ks1 * 16 // 128)
            staged = np.zeros((c_hi - c_lo) * 128, np.float32)
            if rotated:
                for c in range(c_lo, c_hi):
                    staged[(c - c_lo) * 128:(c + 1 - c_lo) * 128] = \
                        rotate_chunk_f32(x_f16, suh_f32, c)
            else:
                # raw unpack (:861-868) — the staged range's OWN slice (the
                # staged buffer represents k-range [c_lo*128, c_hi*128); the
                # first landed form copied x[0:], correct only while every
                # warp's c_lo is 0 — REPAIR 2026-12-13 with the Rust arm.
                staged[: staged.shape[0]] = half_up(x_f16[c_lo * 128 : c_lo * 128 + staged.shape[0]])
            a = staged[(ks0 * 16 - c_lo * 128):(ks1 * 16 - c_lo * 128)]
            sa = warp_sum_a(a, 0, ks1 - ks0)
            aff = mul32(K_RESID32, sa)
            # PER-LANE fa chains (the kernel's per-lane fma registers): lane
            # l owns tile `col_base//16 + (l>>3)` of the slice row (`bpl =
            # bp + lane` strides the 4-tile GROUP, dp4a gemv_tile :444/:449)
            # and consumes codes `32·(l&7) + 8·r + {0..8}` per emit — code
            # j<4 folds into the col0 family with a-value av[j], code j>=4
            # into col0+8 with av[j−4]. The tile ROW is the SLICE `ks` (the
            # kernel's `bp + (ks−ks0)·slice_stride` advances one tile row
            # per slice; a chunk>1 warp walks rows), never the warp's first
            # slice. (REPAIR 2026-12-13, plan 643 stage-2 wiring: the first
            # landed form indexed the tile by the EMIT and pinned the row at
            # ks0 — a stream_4tiles misread the fixture gates could not see
            # (the oracle shared it; T5 has no real-bytes anchors). Caught
            # by the wiring's natural-basis gates: had128(raw)·svh must
            # reconstruct the dense dequant linear.)
            fa0 = np.zeros(32, np.float32)
            fa1 = np.zeros(32, np.float32)
            for ks in range(ks0, ks1):
                a_base = (ks - ks0) * 16
                # 4 emits per slice, r = the emit's code window within the
                # lane's tile AND the emit's k-elem subgroup
                # {2r,2r+1,8+2r,9+2r} (stream_4tiles' integer-K spelling;
                # the ring law — the t2 oracle header — makes every K reduce
                # to it, and the t2 K4 anchors byte-pinned the window law
                # incl. the wrap).
                for r in range(4):
                    a0 = a[a_base + 2 * r]
                    a1 = a[a_base + 2 * r + 1]
                    a2 = a[a_base + 8 + 2 * r]
                    a3 = a[a_base + 9 + 2 * r]
                    av = (a0, a1, a2, a3)
                    # the a array is indexed by K-ELEMENT, lane-independent
                    # (every lane reads the same 16 staged elements); the
                    # lane selects ITS OWN tile (l>>3) + code group (l&7).
                    for lane in range(32):
                        tile = ks * tiles_out + col_base // 16 + (lane >> 3)
                        cbase = 32 * (lane & 7) + 8 * r
                        for j in range(4):
                            fa0[lane] = fma32(av[j], vals[tile, cbase + j], fa0[lane])
                            fa1[lane] = fma32(av[j], vals[tile, cbase + 4 + j], fa1[lane])
            # per-warp bias fold (:545-549): partial = fmaf(K_INV, fa,
            # K_RESID·sa) at the (warp, col0) lanes; col0 = (lane>>3)·16 +
            # (lane&7), the +8 second column on fa1. Per-lane scalar fmaf
            # (the fused form — mul+add would round twice).
            col0 = (LANES >> 3) * 16 + (LANES & 7)
            fa0_fold = np.array(
                [fma32(K_INV32, np.float32(f), aff) for f in fa0], np.float32
            )
            fa1_fold = np.array(
                [fma32(K_INV32, np.float32(f), aff) for f in fa1], np.float32
            )
            for lane in range(32):
                red[wi][col0[lane]] = fa0_fold[lane]
                red[wi][col0[lane] + 8] = fa1_fold[lane]
        # the narrow cross-warp fold (:632-636): WKK sequential adds
        col_sum = np.zeros(DP4A_TCOLS, np.float32)
        for wi in range(DP4A_WKK):
            col_sum = add32(col_sum, red[wi])
        out[col_base:col_base + DP4A_TCOLS] = col_sum
    if not c_f32:
        out = f16_round(out)
    return out


def act_gate_silu(g, u, limit):
    """act_gate (:141-160), gated SiLU with limit == 0 (the clamp dead)."""
    assert limit == 0.0, "Qwen4 never passes an act limit (block_sparse_mlp.py:165)"
    x = silu_fast(g)
    return mul32(x, u)


def handoff_epilogue(gu_g16, gu_u16, g_svh, u_svh, d_suh, act_out):
    """Kernel A's chunk epilogue (:735-798, per slot per 128-chunk; ksplit_a
    = 1 at these shapes so load_sum is the single fp16 partial). The order:
    load half4 -> had128 -> *svh (fp32) for u and g; act_gate; *d_suh;
    had128; store_h4 act_out half RN. `gu_*`/`svh_*` are fp16 arrays."""
    I = gu_u16.shape[0]
    for c0 in range(0, I, 128):
        cols = np.arange(c0, c0 + 128)
        u = had128_reg(half_up(gu_u16[cols]).reshape(32, 4))
        u = mul32(u, half_up(u_svh[cols]).reshape(32, 4))
        g = had128_reg(half_up(gu_g16[cols]).reshape(32, 4))
        g = mul32(g, half_up(g_svh[cols]).reshape(32, 4))
        u = u.reshape(-1)
        g = g.reshape(-1)
        a = act_gate_silu(g, u, 0.0)
        a = mul32(a, half_up(d_suh[cols]))
        a = had128_reg(a.reshape(32, 4)).reshape(-1)
        act_out[cols] = f16_round(a)


def token_reduction(d_out_slots, d_svh_tables, slot_locals, slot_ws,
                    row_out, sh_out16=None, shared_gate_w16=None, x_f16=None):
    """Kernel B's token chunk reduction (:980-1055): per slot — the (single,
    ksplit_b=1) d_out partial upconverted, had128, *d_svh — accumulated in
    slot order (the per-warp lanes fold sh_part in warp order = slot order at
    WARPS=8, topk=8), then the shared-expert merge (add_sigmoid_gate_proj
    semantics: the kernel's sh_gate block dot (:985-1015) with
    _sigmoid_fast_exp) and the fp32 store. slot_ws are the fp16-rounded
    routing weights (half-upconverted here, slot_info :249)."""
    Ho = row_out.shape[0]
    for c0 in range(0, Ho, 128):
        cols = np.arange(c0, c0 + 128)
        o = np.zeros(128, np.float32)
        for k, (loc, w) in enumerate(zip(slot_locals, slot_ws)):
            v = half_up(d_out_slots[k][cols])
            v = had128_reg(v.reshape(32, 4)).reshape(-1)
            v = mul32(v, half_up(d_svh_tables[loc][cols]))
            o = add32(o, mul32(np.float32(w), v))
        if sh_out16 is not None:
            if shared_gate_w16 is not None:
                # add_sigmoid_proj_kernel_f (:449-466): NUM_THREADS_P=1024 ≥
                # dim, so thread t owns exactly the pair (2t, 2t+1) — one
                # `yw += w·y` per element (independent mul, add); then
                # block_reduce_sum_broadcast_f (reduction.cuh:145-171):
                # warp_reduce_sum_f's shfl_DOWN tree (16..1 — the +v_{l+o}
                # spelling, NOT xor), then warp 0 sums the per-warp lanes
                # (zero-padded to 32) through the same tree; finally
                # _sigmoid_fast_exp.
                dim = x_f16.shape[0]
                nt = dim // 2
                per_thread = np.zeros(32 * ((nt + 31) // 32), np.float32)
                for t in range(nt):
                    w0 = np.float32(shared_gate_w16[2 * t])
                    w1 = np.float32(shared_gate_w16[2 * t + 1])
                    y0 = half_up(x_f16[2 * t])
                    y1 = half_up(x_f16[2 * t + 1])
                    per_thread[t] = add32(mul32(w0, y0), mul32(w1, y1))
                nwarps = max(1, nt // 32)
                warp_sums = np.zeros(nwarps, np.float32)
                for w in range(nwarps):
                    lanes = per_thread[w * 32:(w + 1) * 32].copy()
                    for off in (16, 8, 4, 2, 1):
                        # shfl_down: v[l] += v[l + off] (upper lanes garbage;
                        # lane 0's value is the readout)
                        lanes = add32(lanes, np.roll(lanes, -off))
                    warp_sums[w] = lanes[0]
                padded = np.zeros(32, np.float32)
                padded[:nwarps] = warp_sums
                for off in (16, 8, 4, 2, 1):
                    padded = add32(padded, np.roll(padded, -off))
                gdot = padded[0]
                gv = sigmoid_fast_exp(gdot)
                o = add32(o, mul32(gv, half_up(sh_out16[cols])))
            else:
                o = add32(o, half_up(sh_out16[cols]))
        row_out[c0:c0 + 128] = o


# ————————————————————————————————————————————————————————————————————
# Synthetic fixtures for the Rust vendor gate (the t2/t6 --fixture pattern:
# the oracle GENERATES the goldens, the Rust arm byte-compares — the
# cross-implementation agreement is the G1 fixture).
# ————————————————————————————————————————————————————————————————————

def _rand_f16(rng, n, scale):
    return (rng.standard_normal(n) * scale).astype(np.float16)


def _rand_f16_scales(rng, n):
    return (0.75 + 0.5 * rng.random(n)).astype(np.float16)


def gen_fixture(out_dir):
    """Two fixtures over ONE shared expert geometry (Hi 256 -> I 128 -> Ho
    256, K4 — the routed-expert class): (a) moe_gate — one slot, no shared
    merge (shared_gate_w None; ksplit from moe_pick_ksplit over the ONE-slot
    base), (b) moe_full — 8 slots (the topk=8 posture) + the shared merge +
    the gate scalar. gu/act are fp16-round-tripped exactly as the vendor
    consumes them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    Hi, I, Ho = 256, 128, 256
    K = 4
    for tag, slots, with_shared, seed in (
        ("moe_gate", 1, False, 20261220),
        ("moe_full", 8, True, 20261221),
    ):
        rng = np.random.default_rng(seed)
        words = 16 * K
        trellises, suhs, svhs, valss = [], [], [], []
        for (kin, nout) in ((Hi, I), (Hi, I), (I, Ho)):  # g, u, d
            trellis = rng.integers(0, 1 << 16, size=(kin // 16, nout // 16, words), dtype=np.uint16)
            trellises.append(trellis)
            suhs.append(_rand_f16_scales(rng, kin))
            svhs.append(_rand_f16_scales(rng, nout))
            valss.append(ring_weights_all(trellis.reshape(-1, words), K))
        suh_d = _rand_f16_scales(rng, I)
        svh_d = _rand_f16_scales(rng, Ho)
        x = _rand_f16(rng, Hi, 0.7)
        x16 = x  # consumed through fp16 (the statics' class)
        # slots: expert ids + fp16-rounded routing weights (slot_info's
        # __half2float consumption)
        eids = rng.integers(0, 32, size=slots).tolist()  # 32 experts (the fixture grid)
        ws16 = _rand_f16(rng, slots, 0.3)
        nproj = 2
        base_a = slots * nproj * (I // DP4A_TCOLS)
        ksplit_a = min(moe_pick_ksplit(base_a, Hi // 16), Hi // 128)
        base_b = slots * (Ho // DP4A_TCOLS)
        ksplit_b = min(moe_pick_ksplit(base_b, I // 16), I // 128)
        # stage A: gate + up gemvs per slot (half C = the gu statics)
        gu_g = np.zeros((slots, I), np.float16)
        gu_u = np.zeros((slots, I), np.float16)
        for s in range(slots):
            gu_g[s] = gemv_bsz1(valss[0], I // 16, x16, suhs[0], ksplit_a, Hi, I, False)
            gu_u[s] = gemv_bsz1(valss[1], I // 16, x16, suhs[1], ksplit_a, Hi, I, False)
        # the handoff epilogue (per slot)
        act_out = np.zeros((slots, I), np.float16)
        for s in range(slots):
            handoff_epilogue(gu_g[s], gu_u[s], svhs[0], svhs[1], suh_d, act_out[s])
        # stage B: the down gemv per slot (fp32 d_out) + the token reduction
        d_out = np.zeros((slots, Ho), np.float32)
        for s in range(slots):
            d_out[s] = gemv_bsz1(valss[2], Ho // 16, act_out[s], np.ones(I, np.float16),
                                 ksplit_b, I, Ho, True, rotated=False)
        # NOTE: kernel B stages act_out DIRECTLY (raw unpack :861-868, no
        # suh, no hadamard — the handoff already rotated it); the ones-suh
        # argument above is the unused spelling's placeholder.
        row_out = np.zeros(Ho, np.float32)
        if with_shared:
            # the shared expert: gate/up half-C statics (the same T2-class
            # gemv at the shared shapes, ksplit from the ONE-slot base), the
            # T11 fp16 SiLU-mul (silu_mul), the shared down (fp32 C), then
            # the kernel-side gate scalar + merge. The shared gemvs reuse
            # gemv_bsz1 at their own shapes.
            sHi, sI, sHo = Hi, I, Ho
            sh_g_t = rng.integers(0, 1 << 16, size=(sHi // 16, sI // 16, words), dtype=np.uint16)
            sh_u_t = rng.integers(0, 1 << 16, size=(sHi // 16, sI // 16, words), dtype=np.uint16)
            sh_d_t = rng.integers(0, 1 << 16, size=(sI // 16, sHo // 16, words), dtype=np.uint16)
            sh_g_vals = ring_weights_all(sh_g_t.reshape(-1, words), K)
            sh_u_vals = ring_weights_all(sh_u_t.reshape(-1, words), K)
            sh_d_vals = ring_weights_all(sh_d_t.reshape(-1, words), K)
            sh_g_suh, sh_g_svh = _rand_f16_scales(rng, sHi), _rand_f16_scales(rng, sI)
            sh_u_suh, sh_u_svh = _rand_f16_scales(rng, sHi), _rand_f16_scales(rng, sI)
            sh_d_suh, sh_d_svh = _rand_f16_scales(rng, sI), _rand_f16_scales(rng, sHo)
            sg16 = gemv_bsz1(sh_g_vals, sI // 16, x16, sh_g_suh, 1, sHi, sI, False)
            su16 = gemv_bsz1(sh_u_vals, sI // 16, x16, sh_u_suh, 1, sHi, sI, False)
            # T11 silu_mul (fp16): a = silu(sg)·su in fp16 — the reference
            # T11 lands as its own stage; the fixture spells the fp16 chain
            # explicitly (each op RN to fp16, activation_kernels.cuh:22-31).
            sg32, su32 = half_up(sg16), half_up(su16)
            act_sh = mul32(silu_fast(sg32), su32)
            act_sh = f16_round(act_sh)
            sh_d = gemv_bsz1(sh_d_vals, sHo // 16, act_sh, np.ones(sI, np.float16),
                             1, sI, sHo, True, rotated=False)
            sh_out16 = f16_round(sh_d)
            gate_w16 = _rand_f16_scales(rng, Hi)
            token_reduction(d_out, [svh_d] * slots, list(range(slots)), half_up(ws16),
                            row_out, sh_out16, gate_w16, x16)
            extra = {
                "shared": {
                    "g_trellis": sh_g_t, "u_trellis": sh_u_t, "d_trellis": sh_d_t,
                    "g_suh": sh_g_suh, "g_svh": sh_g_svh,
                    "u_suh": sh_u_suh, "u_svh": sh_u_svh,
                    "d_suh": sh_d_suh, "d_svh": sh_d_svh,
                    "gate_w": gate_w16, "out": sh_out16,
                }
            }
        else:
            token_reduction(d_out, [svh_d] * slots, list(range(slots)), half_up(ws16), row_out)
            extra = {}
        base = out_dir / f"vendor_t5_{tag}"
        doc = {"tag": tag, "k_bits": K, "seed": seed, "Hi": Hi, "I": I, "Ho": Ho,
               "slots": slots, "with_shared": with_shared,
               "ksplit_a": ksplit_a, "ksplit_b": ksplit_b,
               "expert_ids": eids}
        for name, arr in (("g_trellis", trellises[0]), ("u_trellis", trellises[1]),
                          ("d_trellis", trellises[2]),
                          ("g_suh", suhs[0]), ("g_svh", svhs[0]),
                          ("u_suh", suhs[1]), ("u_svh", svhs[1]),
                          ("d_suh", suh_d), ("d_svh", svh_d),
                          ("x", x16), ("rw", ws16)):
            suf = ".u16.bin" if "trellis" in name else ".f16.bin"
            base.with_suffix(f".{name}{suf}").write_bytes(
                arr.astype("<u2" if "trellis" in name else "<f2").tobytes())
        base.with_suffix(".gu_g.f16.bin").write_bytes(gu_g.astype("<f2").tobytes())
        base.with_suffix(".gu_u.f16.bin").write_bytes(gu_u.astype("<f2").tobytes())
        base.with_suffix(".act_out.f16.bin").write_bytes(act_out.astype("<f2").tobytes())
        base.with_suffix(".d_out.f32.bin").write_bytes(d_out.astype("<f4").tobytes())
        base.with_suffix(".out.f32.bin").write_bytes(row_out.astype("<f4").tobytes())
        if with_shared:
            sh = extra["shared"]
            for name in ("g_trellis", "u_trellis", "d_trellis", "g_suh", "g_svh",
                         "u_suh", "u_svh", "d_suh", "d_svh", "gate_w", "out"):
                arr = sh[name]
                suf = ".u16.bin" if "trellis" in name else ".f16.bin"
                base.with_suffix(f".sh_{name}{suf}").write_bytes(
                    arr.astype("<u2" if "trellis" in name else "<f2").tobytes())
        base.with_suffix(".meta.json").write_text(json.dumps(doc, indent=1))
        print(f"fixture {tag}: K{K} {Hi}->{I}->{Ho} slots={slots} "
              f"ksplit_a={ksplit_a} ksplit_b={ksplit_b} "
              f"shared={with_shared} -> {base}_*")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        gen_fixture(Path(sys.argv[2]))
        return
    print("usage: i1305_t5_numpy.py --fixture <out-dir>")
    print("(T5 has no per-linear real-bytes anchors — the coop entry is")
    print("run_bszN-only; its stage gate is the synthetic fixtures + the")
    print("model-level trace-value diagnostic per plan 643 §3 coverage note)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
