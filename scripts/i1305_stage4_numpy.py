#!/usr/bin/env python3
# scripts/i1305_stage4_numpy.py — plan 643 B1 stage-4 (T11/T13) numpy
# oracle: the shared expert's fp16 SiLU-mul (activation_kernels.cuh:11-33 +
# act_mul_kernel_h :154-196) and the router (routing.cu routing_proj_f32's
# rows gemv :257-399 + routing_std_topk_kernel<float> :652-720 + exp_det
# det_gemm.cuh:167-187), transcribed from .raw/exl3-history @ 896a4f12.
#
# Premise findings (grep-pinned in tests/i1305_vendor_mlp_gates.rs):
#   * T11 dispatches for the SHARED expert's activation (the coop kernel
#     merges the shared DOWN output — add_sigmoid_gate_proj; the shared
#     gate/up mgemm + T11 + shared down run BC_GatedMLP beside it).
#     act_limit = 0 on Qwen4 (block_sparse_mlp.py never passes one — the
#     clamp arm is dead). The fp16 chain: neg → h2exp → __hadd2(1, e) →
#     h2rcp → __hmul2(x, r) → __hmul2(·, y); the add/mul are exact fp16 RN,
#     h2exp/h2rcp are the CUDA fp16 approx intrinsics (the SFU class —
#     correctly-rounded emulations here, riding the 1326 booking).
#   * T13 = routing_proj_f32 (Qwen4 pins router_dtype=torch.float — the
#     fp32 gemv over fp16 operands; 512 experts put the K-th margin below
#     fp16 resolution, qwen4_exp.py:292-294) + routing_std_topk_kernel<
#     float>: exp_det (NO SFU — the deterministic polynomial), the +1e-20
#     denominator floor, weights __float2half_rn; per_expert_scale and
#     bias are ABSENT on Qwen4 (no key passed — both arms dead); ties
#     retire LOWEST INDEX (the ballot __ffs fetch over lane-major
#     candidates).
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1305_t5_numpy as t5

f16_round = t5.f16_round
half_up = t5.half_up
mul32 = t5.mul32
add32 = t5.add32


def h16(x):
    """RN to fp16 (the half-grid rounding both the intrinsics' emulation
    and the exact ops pin)."""
    return np.asarray(x, np.float32).astype(np.float16)


def t11_silu_mul(x_f16, y_f16):
    """_silu(half2) then __hmul2 — the fp16 chain at act_limit 0. h2exp/
    h2rcp: f64 exp / f64 reciprocal, RN to fp16 (the disclosed class)."""
    x = np.asarray(x_f16, np.float16)
    y = np.asarray(y_f16, np.float16)
    neg = np.negative(x)  # __hneg2 — exact
    e = np.exp(np.asarray(neg, np.float64)).astype(np.float16)  # h2exp emu
    one = np.float16(1.0)
    s = (np.asarray(one, np.float32) + np.asarray(e, np.float32)).astype(np.float16)  # __hadd2
    r = (np.float64(1.0) / np.asarray(s, np.float64)).astype(np.float16)  # h2rcp emu
    sil = (np.asarray(x, np.float32) * np.asarray(r, np.float32)).astype(np.float16)  # __hmul2
    return (np.asarray(sil, np.float32) * np.asarray(y, np.float32)).astype(np.float16)  # __hmul2


LOG2E = np.float32(1.44269504088896341)
LN2_HI = np.float32(0.693145751953125)
LN2_LO = np.float32(1.428606765330187e-06)


def fma32(a, b, c):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64)
            + np.asarray(c, np.float64)).astype(np.float32)


def exp_det(x):
    """det_gemm.cuh:167-187 — the deterministic polynomial exponential."""
    x = np.asarray(x, np.float32)
    x = np.minimum(np.maximum(x, np.float32(-87.0)), np.float32(88.0))
    n = np.rint(mul32(x, LOG2E).astype(np.float64)).astype(np.float32)  # rintf
    r = fma32(n, -LN2_HI, x)
    r = fma32(n, -LN2_LO, r)
    p = np.float32(1.9875691500e-4)
    p = fma32(p, r, np.float32(1.3981999507e-3))
    p = fma32(p, r, np.float32(8.3334519073e-3))
    p = fma32(p, r, np.float32(4.1665795894e-2))
    p = fma32(p, r, np.float32(1.6666665459e-1))
    p = fma32(p, r, np.float32(5.0000001201e-1))
    p = fma32(p, mul32(r, r), r)
    p = add32(p, np.float32(1.0))
    # the exponent scale via the biased-exponent int add (exact, normal range)
    bits = p.view(np.uint32).astype(np.int64)
    n_i = n.astype(np.int64)
    scaled = bits + (n_i << 23)
    return (scaled.astype(np.uint32)).view(np.float32)


def t13_router_scores(x_f16, gate_t_f16, num_experts, hidden):
    """routing_proj_f32 → the rows gemv at R=1 vec16 (routing.cu:257-346):
    4 warps × 32 threads, uint4 chunks tid/tid+128/…, 8 fma products per
    chunk in memory order, shfl_down 16..1, the consumer fold seeded with
    warp 0's partial then += warp 1..3 (:338-346)."""
    k8 = hidden // 8
    THREADS = 128
    x32 = half_up(x_f16)
    scores = np.zeros(num_experts, np.float32)
    for e in range(num_experts):
        w32 = half_up(gate_t_f16[e * hidden:(e + 1) * hidden])
        partial = np.zeros(4, np.float32)
        for warp in range(4):
            lanes = np.zeros(32, np.float32)
            for lane in range(32):
                tid = warp * 32 + lane
                acc = np.float32(0.0)
                for j in range(tid, k8, THREADS):
                    for i in range(8):
                        acc = fma32(x32[j * 8 + i], w32[j * 8 + i], acc)
                lanes[lane] = acc
            v = lanes.copy()
            for o in (16, 8, 4, 2, 1):
                old = v.copy()
                for l in range(32):
                    src = old[l + o] if l + o < 32 else old[l]
                    v[l] = add32(old[l], src)
            partial[warp] = v[0]
        s = partial[0]
        for w in range(1, 4):
            s = add32(s, partial[w])
        scores[e] = s
    return scores


def t13_topk(scores, num_experts, K):
    """routing_std_topk_kernel<float> (bias/scale absent): the fp32 max, the
    retire-winner top-k (lowest-index ties), exp_det softmax over the K,
    the shfl_down sum tree over the 32 retire-order lanes, +1e-20, half
    weights."""
    max_logit = np.float32(np.max(scores))  # fmax is order-independent (no NaN)
    retired = np.zeros(num_experts, bool)
    winners = []
    for _ in range(K):
        best_key = np.float32(-1.0e30)
        best_idx = -1
        for pos in range(num_experts):
            if retired[pos]:
                continue
            v = np.float32(scores[pos])
            if v > best_key:
                best_key = v
                best_idx = pos
        winners.append((best_idx, best_key))
        retired[best_idx] = True
    exps = np.zeros(32, np.float32)
    for lane, (idx, key) in enumerate(winners):
        exps[lane] = exp_det(add32(key, -max_logit))
    v = exps.copy()
    for o in (16, 8, 4, 2, 1):
        old = v.copy()
        for l in range(32):
            src = old[l + o] if l + o < 32 else old[l]
            v[l] = add32(old[l], src)
    total = add32(v[0], np.float32(1e-20))
    idxs, vals = [], []
    for slot, (idx, key) in enumerate(winners):
        e = exp_det(add32(key, -max_logit))
        vals.append(h16(np.float32(e / total)))
        idxs.append(idx)
    return idxs, np.array(vals, np.float32)


def _rand_f16(rng, n, scale=1.0):
    return (rng.standard_normal(n) * scale).astype(np.float16)


def gen_fixture(out_dir):
    """Two fixtures: t11_silu (si=256 — the shared expert's intermediate;
    the fp16 chain at act_limit 0) and t13_router (E=512, hidden=2048 — the
    real shapes; the fp32-score gemv + the retire-winner topk + the exp_det
    softmax)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- t11 ---
    rng = np.random.default_rng(20270102)
    si = 256
    x11 = _rand_f16(rng, si, 1.2)
    y11 = _rand_f16(rng, si, 1.2)
    z11 = t11_silu_mul(x11, y11)
    base = out_dir / "vendor_s4_t11_silu"
    base.with_suffix(".x.f32of16.bin").write_bytes(x11.astype("<f2").tobytes())
    base.with_suffix(".y.f32of16.bin").write_bytes(y11.astype("<f2").tobytes())
    base.with_suffix(".z.f32of16.bin").write_bytes(z11.astype("<f2").tobytes())
    json.dump({"si": si, "act_limit": 0.0, "seed": 20270102},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture t11_silu: si={si} -> {base}_*")

    # --- t13 ---
    rng = np.random.default_rng(20270103)
    E, DH = 512, 2048
    x13 = _rand_f16(rng, DH, 0.7)
    gate_t = _rand_f16(rng, E * DH, 0.03).reshape(E, DH)
    scores = t13_router_scores(x13, gate_t.reshape(-1), E, DH)
    K = 8
    idxs, vals = t13_topk(scores, E, K)
    base = out_dir / "vendor_s4_t13_router"
    base.with_suffix(".x.f32of16.bin").write_bytes(x13.astype("<f2").tobytes())
    base.with_suffix(".gate_t.f32of16.bin").write_bytes(gate_t.astype("<f2").tobytes())
    base.with_suffix(".scores.f32.bin").write_bytes(scores.astype("<f4").tobytes())
    base.with_suffix(".top_idx.u32.bin").write_bytes(
        np.array(idxs, dtype="<u4").tobytes())
    base.with_suffix(".top_vals.f32.bin").write_bytes(vals.astype("<f4").tobytes())
    json.dump({"E": E, "hidden": DH, "K": K, "seed": 20270103},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture t13_router: E={E} hidden={DH} K={K} -> {base}_*")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        gen_fixture(Path(sys.argv[2]))
        return 0
    print("usage: i1305_stage4_numpy.py --fixture <out-dir>")
    return 1


if __name__ == "__main__":
    sys.exit(main())
