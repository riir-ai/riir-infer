#!/usr/bin/env python3
# scripts/i1305_t8910_numpy.py — plan 643 B1 stage-3 (T8/T9/T10) numpy
# oracle: the vendor GDN scan chain transcribed from .raw/exl3-history @
# 896a4f12 (v1.7.2) — gdn.cu's `gdn_ba_gate_gemv_rows_kernel` (T8), the
# `scan_body_128` V_SPLIT=4 SCAN_INPLACE CHANNELWISE=false path (T9), and
# norm.cu's `gated_rms_norm_kernel` at the Qwen4 GDN posture (T10).
#
# PREMISE CORRECTIONS this oracle lands (the transcription-contract
# findings, both grep-verifiable at the clone):
#   1. T10's gate is `_sigmoid_f`, NOT the census row's `_silu`: Qwen4 passes
#      `gate_activation = config.output_gate_type` and the 35B config pins
#      `output_gate_type = "sigmoid"` (qwen4_exp.py:62 default "silu",
#      overridden; our loader refuses anything else) → `gate_act = 1`
#      (gated_rmsnorm.py: `1 if gate_activation == "sigmoid" else 0`) →
#      norm.cu's `_gate_fn(v) = _sigmoid_f(v)`. The census T10 row
#      transcribed the KDA/Mamba2 default arm. The KDA torch-fallback does
#      NOT fire on the GDN decode posture: x is the bf16 contiguous
#      `core_attn_out` static and the gate s.z is contiguous, so
#      `ext.gated_rms_norm` runs (gated_rmsnorm.py forward's dtype guard).
#   2. T8's dispatched twin at decode is the ROWS kernel (rows=1,
#      BA_GEMV_ROWS_MAX=16, k%8==0, 16-byte aligned → `vec16` true →
#      `ba_gate_gemv_rows_try<1>`; the plain `gdn_ba_gate_gemv_kernel` only
#      runs when the rows arm declines). BA_GEMV_WARPS = 8; at k = 2048 each
#      of the 256 threads owns exactly one uint4 (8-halve) chunk.
#   3. T9's V_SPLIT=4 arm fires at the 35B shapes
#      (`v_split = (bsz==1 && k_head_dim<=128 && v_head_dim==128 &&
#      num_v_heads<=64) ? 4 : 1`; ours: 128/128/32), SCAN_INPLACE,
#      CHANNELWISE=false (the g is per-head scalar).
#
# SFU disclosure (the T5 precedent, plan 643): `__expf` (ex2.approx),
# `rsqrtf` (rsqrt.approx), and `_sigmoid_f`'s `__fdividef` (div.approx) have
# no public bit-exact spec; the oracle uses the correctly-rounded emulation
# candidates (RN x·log2(e) mul + f64 2^ for __expf; f32 CR sqrt + f32 CR
# reciprocal for rsqrtf; f64 divide for __fdividef). T8's g output is fp32
# and does NOT round the residual away — that class rides the 4090 booking
# (issue 1326's scope addendum); beta (bf16 RN), T9 (bf16 RZ out + half
# state), and T10 (half RN out) absorb it in the overwhelming majority of
# values.
#
# Sources cited file:line (v1.7.2):
#   gdn.cu :27-41 (_sigmoid_fast_exp / trunc_bf16 / as_float), :48-53
#     (softplus), :2319-2337 (ba_dot8), :2340-2395 (rows kernel), :2506-2529
#     (plain kernel — NOT dispatched at decode), :2545-2591 (rows try +
#     dispatch), :2622-2712 (gdn_ba_gate_gemv_gr host checks + vec16 select),
#     :454-457 (state_ld/state_st half), :742-942 (scan_body_128), :1160
#     (scale), :1162-1163 (v_split), :1219-1232 (SCAN_INPLACE 128 launch),
#   norm.cu :100-107 (sum_sq4), :109-115 (apply4), :125-131 (_silu),
#     :133-137 (_sigmoid_f), :13-41 (reduce), :563-603 (the kernel), :688-690
#     (small = dim<=256 → 32 threads), :712-733 (the dtype-row launch),
#   modules/gated_delta_net.py :896-902 (ba_weight_t packing order [b; a]),
#     :1172-1184 (the statics' dtypes), :1522 (the norm call),
#   architecture/qwen4_exp.py :62 (output_gate_type), :224-226 (the norm
#     out_dtype half),
#   modules/gated_rmsnorm.py :63-67 (gate_act map), :93-101 (the fallback
#     guard), :103-104 (the ext call).
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1305_t5_numpy as t5  # the pinned helpers: fma32/add32/mul32/expf_fast/f16_round

fma32 = t5.fma32
add32 = t5.add32
mul32 = t5.mul32
expf_fast = t5.expf_fast
f16_round = t5.f16_round
half_up = t5.half_up

# ---------------------------------------------------------------- helpers


def bf16_rn(x):
    """__float2bfloat16_rn: RN f32 → bf16, returned as the bf16-valued f32.
    The add 0x7FFF + ties-to-even bit form on the u32 view."""
    a = np.asarray(x, np.float32)
    bits = a.view(np.uint32).copy()
    rounded = (bits + np.uint32(0x7FFF) + ((bits >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def f32_bits(x):
    return np.asarray(x, np.float32).view(np.uint32)


def rsqrtf_emu(x):
    """rsqrtf's correctly-rounded emulation: one f32 CR reciprocal of the
    f32 CR sqrt — 1.0/sqrt(x). (The T9 fixture regen note: the first
    fixture run spelled a DOUBLE reciprocal — 1/(1/sqrt(x)) = sqrt(x), the
    magnitude-scale bug the first gate run caught; the single reciprocal is
    the pinned form.)"""
    return np.float32(1.0) / np.sqrt(np.asarray(x, np.float32))


def sigmoid_f(x):
    """_sigmoid_f (norm.cu:133-137): __fdividef(1, 1+__expf(-x)); the
    div.approx emulated correctly-rounded (f64 divide → RN f32), the exp is
    the expf_fast candidate."""
    e = expf_fast(-np.asarray(x, np.float32))
    return (np.float64(1.0) / (np.float64(1.0) + np.float64(e))).astype(np.float32)


def softplus_v(x):
    """gdn.cu:48-53: x > 20 ? x : log1pf(__expf(x)). __expf is the SFU
    candidate (expf_fast); log1pf is correctly rounded — spelled in f64 then
    rounded (np.log1p on f64 < 1 ulp f64, the cast is the RN f32)."""
    x = np.asarray(x, np.float32)
    out = np.where(x > np.float32(20.0), x, np.float32(0.0))
    small = x <= np.float32(20.0)
    if small.any():
        out[small] = np.log1p(np.float64(expf_fast(x[small]))).astype(np.float32)
    return out


def shfl_down_total(lanes):
    """__shfl_down_sync 16..1 (gdn.cu:2510-2511 / the rows kernel's warp
    tree): simultaneous per-offset `v[l] += v[l+offset]`; lane 0's value is
    the readout. Out-of-range src reads the lane's own value (the hardware
    reads the calling lane beyond the warp edge), which lane 0's tree never
    consumes."""
    v = np.array(lanes[:32], np.float32)
    for o in (16, 8, 4, 2, 1):
        old = v.copy()
        for l in range(32):
            src = old[l + o] if l + o < 32 else old[l]
            v[l] = add32(old[l], src)
    return v[0]


def shfl_xor_butterfly(lanes):
    """__shfl_xor_sync 16..1 (T9's two-stage tree, gdn.cu:811-829): the
    simultaneous xor butterfly; every lane converges to the same total,
    ((p0+p2)+(p1+p3)) over the 4-partial second stage. Returns lane 0."""
    v = np.array(lanes[:32], np.float32)
    for o in (16, 8, 4, 2, 1):
        old = v.copy()
        for l in range(32):
            v[l] = add32(old[l], old[l ^ o])
    return v[0]


# ------------------------------------------------------------------- T8


def t8_ba_gate(x_f16, b_w_f16, a_w_f16, dt_bias_bf16, a_log_f32, beta_scale):
    """gdn_ba_gate_gemv_rows_kernel<1, float> (gdn.cu:2340-2395 + :2545-2570)
    at the decode posture: rows=1, BA_GEMV_WARPS=8 (256 threads), vec16 (k%
    8==0, 16-byte aligned), a_log fp32. w_t = cat([b_w, a_w]).T — the b
    (beta) rows first, then a — which in our [out][in] row-major arrays is
    the plain stack (pack.rs keeps b_w/a_w [H, k] row-major)."""
    H = b_w_f16.shape[0]
    k = b_w_f16.shape[1]
    assert k % 8 == 0, "vec16 gate"
    k8 = k // 8
    THREADS = 8 * 32
    x32 = half_up(x_f16)
    beta = np.zeros(H, np.float32)
    g = np.zeros(H, np.float32)
    w_t = np.concatenate([b_w_f16, a_w_f16], axis=0)  # [2H, k]
    for col in range(2 * H):
        w32 = half_up(w_t[col])
        # per-thread acc: thread tid owns chunks tid, tid+256, … (8 halves,
        # memory order, ba_dot8's inner-first pair order fmaf(af.x,bf.x,·)
        # then fmaf(af.y,bf.y,·) — the 8 products in memory order); then the
        # per-warp shfl_down tree, then the fixed 8-partial cross-warp fold
        partial = np.zeros(8, np.float32)
        for warp in range(8):
            lanes = np.zeros(32, np.float32)
            for lane in range(32):
                tid = warp * 32 + lane
                acc = np.float32(0.0)
                for j in range(tid, k8, THREADS):
                    for i in range(8):
                        acc = fma32(x32[j * 8 + i], w32[j * 8 + i], acc)
                lanes[lane] = acc
            partial[warp] = shfl_down_total(lanes)
        v = np.float32(0.0)
        for i in range(8):  # no bias (the 35B b/a projections carry none)
            v = add32(v, partial[i])
        if col < H:
            beta[col] = bf16_rn(mul32(sigmoid_fast_exp(v), np.float32(beta_scale)))
        else:
            h = col - H
            dtb = dt_bias_bf16[h]  # bf16-valued f32 (as_float is exact)
            sp = softplus_v(add32(v, np.float32(dtb)))
            g[h] = mul32(-sp, expf_fast(a_log_f32[h]))
    return beta, g


def sigmoid_fast_exp(x):
    """_sigmoid_fast_exp (gdn.cu:27-30): 1/(1+__expf(-x)); the divide
    emulated correctly-rounded (a plain `/` lowers to div.rn — NOT the fast
    division), the exp is the expf_fast candidate."""
    e = expf_fast(-np.asarray(x, np.float32))
    return (np.float64(1.0) / (np.float64(1.0) + np.float64(e))).astype(np.float32)


# ------------------------------------------------------------------- T9

HEAD_DIM = 128
SUBK = 4
BTS = HEAD_DIM // SUBK  # 32
V_SPLIT = 4
V_CHUNK_DIM = HEAD_DIM // V_SPLIT  # 32


def t9_scan_step(qkv_bf16, beta_bf16, g_f32, state_half_val_f32, n_k, n_v, scale):
    """scan_body_128<V_SPLIT=4, CHANNELWISE=false, TS=half> (gdn.cu:742-942),
    one step (op.steps == 1, SCAN_INPLACE). qkv_bf16: bf16-valued f32
    [conv_dim] in [q heads | k heads | v heads] order (the conv_out static's
    feature order); state: [n_v, kd, vd] half-valued f32 (state_ld is the
    exact __half2float); the updated state is written back
    __float2half_rn. The fma-contraction sites are pinned at the source's
    default -fmad posture: the raw-state dot (`sum = sum + k*st`), the
    state update (`state = state*g_h + (k*v)*beta`), and the read-back
    (`v_out = v_out + q*state`) all contract to fmaf; the v-subtract
    (`v = bf16(gl_v) - dot1*g_h`) contracts as fmaf(-dot1, g_h, v)."""
    kd = vd = HEAD_DIM
    conv_dim = (2 * n_k + n_v) * kd
    assert qkv_bf16.shape[0] == conv_dim
    out = np.zeros(n_v * vd, np.float32)
    state = state_half_val_f32.reshape(n_v, kd, vd).copy()
    for head in range(n_v):
        group = n_v // n_k
        k_head = head // group
        for v_chunk in range(V_SPLIT):
            v_start = v_chunk * V_CHUNK_DIM
            gl_q = qkv_bf16[k_head * HEAD_DIM : (k_head + 1) * HEAD_DIM]
            gl_k = qkv_bf16[(n_k + k_head) * HEAD_DIM : (n_k + k_head + 1) * HEAD_DIM]
            gl_v = qkv_bf16[2 * n_k * HEAD_DIM + head * HEAD_DIM + v_start : 2 * n_k * HEAD_DIM + (head + 1) * HEAD_DIM]
            # 1. the L2 norm (the V_SPLIT=4 form, :806-846): per-warp xor
            #    butterfly over the warp's 32 q/k elements, 4 partials, then
            #    the second butterfly over the 4 (zeros elsewhere).
            sh_k = np.zeros(HEAD_DIM, np.float32)
            sh_q = np.zeros(HEAD_DIM, np.float32)
            partial_q = np.zeros(V_SPLIT, np.float32)
            partial_k = np.zeros(V_SPLIT, np.float32)
            for bt in range(V_SPLIT):
                lanes_q = np.zeros(32, np.float32)
                lanes_k = np.zeros(32, np.float32)
                for t in range(32):
                    qk_idx = bt * V_CHUNK_DIM + t
                    q = np.float32(gl_q[qk_idx])  # __bfloat162float
                    k = np.float32(gl_k[qk_idx])
                    lanes_q[t] = mul32(q, q)  # sumq = q*q
                    lanes_k[t] = mul32(k, k)
                partial_q[bt] = shfl_xor_butterfly(lanes_q)
                partial_k[bt] = shfl_xor_butterfly(lanes_k)
            second_q = shfl_xor_butterfly(
                np.concatenate([partial_q, np.zeros(28, np.float32)])
            )
            second_k = shfl_xor_butterfly(
                np.concatenate([partial_k, np.zeros(28, np.float32)])
            )
            for bt in range(V_SPLIT):
                for t in range(32):
                    qk_idx = bt * V_CHUNK_DIM + t
                    q = np.float32(gl_q[qk_idx])
                    k = np.float32(gl_k[qk_idx])
                    sh_k[qk_idx] = mul32(k, rsqrtf_emu(add32(second_k, np.float32(1e-6))))
                    sh_q[qk_idx] = mul32(q, rsqrtf_emu(add32(second_q, np.float32(1e-6))))
            # 2. the raw-state dot (k-sliced per-warp partials, :874-891)
            sh_dot1 = np.zeros((SUBK, V_CHUNK_DIM), np.float32)
            for bt in range(SUBK):
                for t in range(V_CHUNK_DIM):
                    acc = np.float32(0.0)
                    for e in range(BTS):
                        st = state[head, bt * BTS + e, v_start + t]
                        acc = fma32(sh_k[bt * BTS + e], st, acc)
                    sh_dot1[bt][t] = acc
            # 3. the consumer (:895-926): fixed SUBK fold, the v update, the
            #    state update + read-back over the UPDATED state.
            sh_dot2 = np.zeros((SUBK, V_CHUNK_DIM), np.float32)
            g_h = expf_fast(g_f32[head])  # __expf (SFU candidate)
            beta_h = np.float32(beta_bf16[head])  # __bfloat162float
            for bt in range(SUBK):
                for t in range(V_CHUNK_DIM):
                    dot1 = np.float32(0.0)
                    for s in range(SUBK):
                        dot1 = add32(dot1, sh_dot1[s][t])
                    v = fma32(-dot1, g_h, np.float32(gl_v[t]))  # the contracted subtract
                    v_out = np.float32(0.0)
                    for e in range(BTS):
                        stt = state[head, bt * BTS + e, v_start + t]
                        kv = mul32(mul32(sh_k[bt * BTS + e], v), beta_h)
                        new_st = fma32(stt, g_h, kv)
                        state[head, bt * BTS + e, v_start + t] = new_st
                        v_out = fma32(sh_q[bt * BTS + e], new_st, v_out)
                    sh_dot2[bt][t] = v_out
            # 4. the output (bt == 0's fixed fold, RZ out — :924-927)
            for t in range(V_CHUNK_DIM):
                v_out = np.float32(0.0)
                for s in range(SUBK):
                    v_out = add32(v_out, sh_dot2[s][t])
                out[head * vd + v_start + t] = _f32_rz(mul32(v_out, np.float32(scale)))
    # state_st<half>: RN to half, back as the bf16.. half-valued f32
    state_out = f16_round(state.reshape(-1)).astype(np.float32)
    return out, state_out


def _f32_rz(x):
    """__float2bfloat16_rz is a BF16 RZ — the out store is bf16 (the
    kernel's out dtype), so this is the bf16 RZ of the f32 value, returned
    as the bf16-valued f32."""
    a = np.asarray(x, np.float32)
    bits = a.view(np.uint32).copy()
    mant = bits & np.uint32(0x80000000)
    mag = bits & np.uint32(0x7FFFFFFF)
    rz = mag & np.uint32(0xFFFF0000)  # truncate the low 16
    return (rz | mant).view(np.float32)


# ------------------------------------------------------------------ T10


def t10_gated_rmsnorm(x_bf16, w_bf16, g_f32, eps_f32, rows, dim):
    """gated_rms_norm_kernel<32, half, bfloat16, float> (norm.cu:563-649) at
    the Qwen4 GDN posture: rows=32 blocks, dim=128 ≤ 256 → small → 32
    threads (ONE warp); x bf16, w bf16, y half, g fp32; gate_first=false;
    gate_act=1 (_sigmoid_f — premise correction 1); constant_bias 0;
    w_groups 1. Each thread owns exactly one float4 (columns == 32)."""
    assert dim <= 256, "small arm"
    columns = dim // 4
    y = np.zeros(rows * dim, np.float32)
    for row in range(rows):
        x_row = x_bf16[row * dim : (row + 1) * dim]
        g_row = g_f32[row * dim : (row + 1) * dim]
        # sum of squares: per-thread one float4, sum_sq4's fma chain, the
        # single-warp xor butterfly reduce (norm.cu:13-24's num_threads<=32
        # arm — offsets warpSize/2 .. 1 = 16..1)
        lanes = np.zeros(32, np.float32)
        for t in range(32):
            acc = np.float32(0.0)
            for i in range(4):
                xv = np.float32(x_row[t * 4 + i])
                acc = fma32(xv, xv, acc)
            lanes[t] = acc
        total = shfl_xor_butterfly(lanes)
        rmf = rsqrtf_emu(add32(np.float32(total / np.float32(dim)), eps_f32))
        for t in range(32):
            for i in range(4):
                idx = t * 4 + i
                xv = np.float32(x_row[idx])
                wv = np.float32(w_bf16[idx])
                gv = np.float32(g_row[idx])
                v = mul32(mul32(xv, wv), rmf)  # apply4: (x*w)*rmf
                v = mul32(v, sigmoid_f(gv))  # the gate AFTER the norm
                y[row * dim + idx] = float(f16_round(v))
    return y


# ------------------------------------------------------------- fixtures


def _rand_f16(rng, n, scale=1.0):
    return (rng.standard_normal(n) * scale).astype(np.float16)


def _rand_bf16_valued(rng, n, scale=1.0):
    return bf16_rn((rng.standard_normal(n) * scale).astype(np.float32))


def gen_fixture(out_dir):
    """Three fixtures: t8_ba (the real decode shape H=32, k=2048 — the
    packed [b; a] rows, no bias, beta_scale 1.0), t9_scan (n_k=2, n_v=4,
    128/128 — the V_SPLIT=4 per-head algorithm; the 35B n_v=32 shape is
    pinned by the premise leg, not the fixture), t10_norm (rows=32,
    dim=128 — the small/single-warp arm, sigmoid gate)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- t8 ---
    rng = np.random.default_rng(20261230)
    H, K = 32, 2048
    x = _rand_f16(rng, K, 0.7)
    b_w = _rand_f16(rng, H * K, 0.05).reshape(H, K)
    a_w = _rand_f16(rng, H * K, 0.05).reshape(H, K)
    dt_bias = _rand_bf16_valued(rng, H, 1.0)
    a_log = (rng.standard_normal(H) * 0.5).astype(np.float32)
    beta, g = t8_ba_gate(x, b_w, a_w, dt_bias, a_log, 1.0)
    base = out_dir / "vendor_gdn_t8_ba"
    base.with_suffix(".x.f32of16.bin").write_bytes(x.astype("<f2").tobytes())
    base.with_suffix(".b_w.f32of16.bin").write_bytes(b_w.astype("<f2").tobytes())
    base.with_suffix(".a_w.f32of16.bin").write_bytes(a_w.astype("<f2").tobytes())
    base.with_suffix(".dt_bias.f32.bin").write_bytes(dt_bias.astype("<f4").tobytes())
    base.with_suffix(".a_log.f32.bin").write_bytes(a_log.astype("<f4").tobytes())
    base.with_suffix(".beta.f32.bin").write_bytes(beta.astype("<f4").tobytes())
    base.with_suffix(".g.f32.bin").write_bytes(g.astype("<f4").tobytes())
    json.dump({"H": H, "k": K, "beta_scale": 1.0, "seed": 20261230},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture t8_ba: H={H} k={K} -> {base}_*")

    # --- t9 ---
    rng = np.random.default_rng(20261231)
    n_k, n_v = 2, 4
    conv_dim = (2 * n_k + n_v) * HEAD_DIM
    qkv = _rand_bf16_valued(rng, conv_dim, 0.8)
    beta9 = bf16_rn(rng.random(n_v).astype(np.float32) * np.float32(0.8) + np.float32(0.1))
    g9 = (-rng.random(n_v).astype(np.float32) * np.float32(4.0)).astype(np.float32)
    state = f16_round(rng.standard_normal(n_v * HEAD_DIM * HEAD_DIM) * 0.3).astype(np.float32)
    scale = np.float32(1.0) / np.sqrt(np.float32(HEAD_DIM))
    out9, state9 = t9_scan_step(qkv, beta9, g9, state, n_k, n_v, scale)
    base = out_dir / "vendor_gdn_t9_scan"
    base.with_suffix(".qkv.f32.bin").write_bytes(qkv.astype("<f4").tobytes())
    base.with_suffix(".beta.f32.bin").write_bytes(beta9.astype("<f4").tobytes())
    base.with_suffix(".g.f32.bin").write_bytes(g9.astype("<f4").tobytes())
    base.with_suffix(".state_in.f32.bin").write_bytes(state.astype("<f4").tobytes())
    base.with_suffix(".out.f32.bin").write_bytes(out9.astype("<f4").tobytes())
    base.with_suffix(".state_out.f32.bin").write_bytes(state9.astype("<f4").tobytes())
    json.dump({"n_k": n_k, "n_v": n_v, "kd": HEAD_DIM, "vd": HEAD_DIM,
               "scale": float(scale), "seed": 20261231},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture t9_scan: n_k={n_k} n_v={n_v} -> {base}_*")

    # --- t10 ---
    rng = np.random.default_rng(20270101)
    rows, dim = 32, 128
    x10 = _rand_bf16_valued(rng, rows * dim, 0.8)
    w10 = _rand_bf16_valued(rng, dim, 0.5)
    g10 = (rng.standard_normal(rows * dim) * 1.2).astype(np.float32)
    eps = np.float32(1e-6)
    y10 = t10_gated_rmsnorm(x10, w10, g10, eps, rows, dim)
    base = out_dir / "vendor_gdn_t10_norm"
    base.with_suffix(".x.f32.bin").write_bytes(x10.astype("<f4").tobytes())
    base.with_suffix(".w.f32.bin").write_bytes(w10.astype("<f4").tobytes())
    base.with_suffix(".g.f32.bin").write_bytes(g10.astype("<f4").tobytes())
    base.with_suffix(".y.f32.bin").write_bytes(y10.astype("<f4").tobytes())
    json.dump({"rows": rows, "dim": dim, "eps": float(eps), "seed": 20270101},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture t10_norm: rows={rows} dim={dim} -> {base}_*")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        gen_fixture(Path(sys.argv[2]))
        return 0
    print("usage: i1305_t8910_numpy.py --fixture <out-dir>")
    print("(T8/T9/T10 have no per-linear real-bytes anchors — the stage")
    print("gates are the synthetic fixtures + the model-level trace-value")
    print("diagnostic per plan 643 §3 coverage note; the SFU class rides")
    print("issue 1326's 4090 booking)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
