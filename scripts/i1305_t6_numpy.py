#!/usr/bin/env python3
# scripts/i1305_t6_numpy.py — plan 643 B1 stage-1 T6 leg: the vendor MGEMM
# (fp32-exact multi-matrix GEMV, m==1) transcribed from .raw/exl3-history @
# 896a4f12 exl3_gemv_fp32.cu — the GDN qkv/z bundle with the FUSED conv1d
# epilogue (epilogue_had128_conv1d :822-1009, dispatched by
# exl3_mgemm_fp32_conv1d_try_launch :2523-2633) and the shared gate/up pair
# (the same kernel family, plain half-C stores, store_had128_out).
#
# Bundle semantics (libtorch/gated_delta_net.cpp:262-360, the Qwen4 decode
# posture bsz=1, R=1, size_m=1, cb=mul1, K=6 integer):
#   * ONE sliced kernel over matrices [qkv, z] (bszm_out = 2), each with its
#     own trellis/suh/svh/size_n and its own C; both share size_k and the
#     input x. had_src = [0, 0]; suh is PER MATRIX (suh_list[src_idx],
#     kernel :1366-1367).
#   * ksplit is BUNDLE-derived: pick_ksplit_wave(kchunks, total_nb128 =
#     bszm_out * (size_n >> 7), K, num_sms, M=1) (:2581) — the
#     pick_ksplit_chunks fast path over the bundle's column count, occ >= 16
#     assumed, num_sms = 128 (the oracle 4090; the assumption held on all 11
#     T2 shapes). The plain single-gemv derive (t2.derive_ksplit) uses ONE
#     matrix's nb128 — the bundle value DIFFERS (qkv/z: 128 columns -> 3,
#     vs 6/8 per-matrix).
#   * Slice boundaries kc0/kc1 come from the SHARED kchunks_total/ksplit
#     (:1348-1349) — identical for both matrices; each matrix's accumulation
#     is t2_forward's K>=5 branch re-keyed per matrix with the bundle
#     ksplit. The T2 oracle stays pinned against its 11 real anchors, so the
#     branch is duplicated here (deliberate, documented) rather than
#     refactored under it.
#   * The fused arm writes NO fp32 qkv: per output column the fp32 Hadamard
#     + svh scale feed the conv1d directly (:1381-1395) — bf16 taps/state
#     upconverted (:866-881), fp32 fma chain INNERMOST-FIRST
#     `acc = fmaf(w3, x3, fmaf(w2, x2, fmaf(w1, x1, fmaf(w0, x0, bias))))`
#     (:887), fp32 SiLU `acc *= 1.0f/(1.0f + __expf(-acc))` (:888),
#     __float2bfloat16_rn out (:889) and state ring write (:892-901);
#     conv_col_off = [0, -1] (gated_delta_net.cpp:228-231 — the qkv slice
#     fuses, z stores fp32 via store_had128_out). This REPLACES the
#     substrate conv's left-to-right no-FMA dot + Cephes sigmoid — the two
#     conv spellings are numerically different by construction.
#
# The __expf caveat (disclosed, plan 643): CUDA's __expf lowers to the SFU
# ex2.approx (max ~2 ulp); no public bit-exact spec exists (ZLUDA
# substitutes the host exp2 as well). This oracle uses the exact-emulation
# candidate — the RN f32 `x * log2(e)` mul, then a correctly-rounded 2^ —
# whose residual vs the SFU is absorbed by the bf16 output rounding in the
# overwhelming majority of values; the residual class is the T6 lane's
# known approximation, falsifiable at the model-level diagnostic
# (scripts/i1305_value_diff.py) and re-openable with a 4090 booking.
import json
import os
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
stage_input_had = t2.stage_input_had
ring_weights_all = t2.ring_weights_all
LANES = t2.LANES
K_INV32 = t2.K_INV32
K_RESID32 = t2.K_RESID32

L2E32 = np.float32(1.4426950408889634)  # CUDART_L2E_F (the __expf pre-mul)


def bundle_ksplit(kchunks, total_nb128, num_sms=128):
    """pick_ksplit_chunks fast path (occ >= 16 assumed) over the BUNDLE's
    total_nb128; the pref-boost branch never fires at max_kc0 <= 16 (both
    Qwen4 bundle classes satisfy that), so ks0 is the answer (the same
    argument the T2 ledger validated per shape)."""
    ceil_div = lambda a, b: -(-a // b)
    min_ks = ceil_div(kchunks, 64)  # MAX_KC_PER_SLICE / M, M = 1
    max_ks = min(kchunks, 32)       # max_ks_ws is workspace-huge for these shapes
    if max_ks < min_ks:
        raise ValueError("no legal ksplit")
    if total_nb128 >= 3 * num_sms and min_ks == 1:
        ks0 = 1
    else:
        ks_want = max(min_ks, min(ceil_div(3 * num_sms, max(total_nb128, 1)), max_ks))
        max_kc = ceil_div(kchunks, ks_want)
        ks0 = max(min_ks, min(ceil_div(kchunks, max_kc), max_ks))
    return ks0


def mgemm_slice_fold(vflat, trellis_shape, a_flat, kc0, nrows, nb128):
    """The per-(matrix, slice) K>=5 accumulation + xor quad fold —
    t2_forward's K>=5 branch body (:351-414 gemv_pair_accum + :1084-1097
    fold), verbatim shape."""
    tiles_in, tiles_out, _ = trellis_shape
    acc = np.zeros((nb128, 4, 32, 4), np.float32)
    r = LANES & 3
    kofs4 = np.array([0, 1, 8, 9])
    koff = (2 * r)[None, :] + kofs4[:, None]                     # [4j, 32]
    avals = np.empty((4, 32), np.float32)
    blocks8 = 8 * np.arange(nb128)
    for kb in range(nrows):
        krow = kc0 * 8 + kb
        trow = krow * tiles_out
        ar = a_flat[kb * 16: (kb + 1) * 16]
        for j in range(4):
            avals[j] = ar[koff[j]]
        for warp in range(4):
            tA = trow + blocks8 + 2 * warp
            for acc_i in range(4):
                tile = tA + (1 if acc_i >= 2 else 0)
                code0 = 0 if acc_i in (0, 2) else 4
                base = tile[:, None] * 256 + 8 * LANES[None, :] + code0
                for j in range(4):
                    wv = vflat[base + j]
                    acc[:, warp, :, acc_i] = fma32(
                        avals[j][None, :], wv, acc[:, warp, :, acc_i])
    t1 = add32(acc[:, :, 0::4, :], acc[:, :, 1::4, :])
    t2f = add32(acc[:, :, 2::4, :], acc[:, :, 3::4, :])
    fold = add32(t1, t2f)                                        # [b, w, 8, 4]
    qcol = (np.arange(8)[None, None, None, :]
            + 8 * np.arange(4)[None, None, :, None])             # [1,1,acc,q]
    addrs = (np.arange(nb128)[:, None, None, None] * 128
             + 32 * np.arange(4)[None, :, None, None] + qcol)
    scat = np.zeros(nb128 * 128, np.float32)
    scat[addrs.reshape(-1)] = fold.transpose(0, 1, 3, 2).reshape(-1)
    return scat


def mgemm_matrix_forward(mat, x_f32, ksplit):
    """One matrix's fp32-exact mgemm result (pre-C-store): the totals folded
    over the bundle's slices, then the fp32 output Hadamard + svh scale
    (store_had128_out's pre-store value, :848-856 / :790-819)."""
    trellis_shape, vals = mat["trellis_shape"], mat["vals"]
    suh_f32, svh_f32 = mat["suh_f32"], mat["svh_f32"]
    tiles_in, tiles_out, _ = trellis_shape
    size_k = tiles_in * 16
    size_n = tiles_out * 16
    kchunks = size_k // 128
    nb128 = size_n // 128
    ksplit = min(ksplit, kchunks)
    vflat = vals.reshape(-1)
    totals = np.zeros(nb128 * 128, np.float32)
    for s in range(ksplit):
        kc0 = (kchunks * s) // ksplit
        kc1 = (kchunks * (s + 1)) // ksplit
        nchunks = kc1 - kc0
        nrows = nchunks * 8
        a_slice, sum_a = stage_input_had(x_f32, suh_f32, kc0, kc1)
        aff = mul32(K_RESID32, sum_a)
        scat = mgemm_slice_fold(vflat, trellis_shape, a_slice.reshape(-1),
                                kc0, nrows, nb128)
        partial = fma32(K_INV32, scat, aff)
        totals = add32(totals, partial)                          # the counters fold, slice order
    y = totals.reshape(nb128, 128)
    v = had128_reg(y.reshape(nb128, 32, 4))
    sv = svh_f32.reshape(nb128, 32, 4)
    return mul32(v, sv).reshape(-1)


def bf16_round_bits(f32):
    """RN-even f32 -> bf16 bits (u16)."""
    b = np.ascontiguousarray(f32, dtype=np.float32).view(np.uint32)
    r = (b + np.uint32(0x7FFF) + ((b >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)
    return r.astype(np.uint16)


def expf_fast(x):
    """__expf's exact-emulation candidate: the RN f32 mul by log2(e), then a
    correctly-rounded 2^ (see the header caveat)."""
    return np.exp2(mul32(x, L2E32).astype(np.float64)).astype(np.float32)


def fused_conv1d_step(x_f32, taps_f32, state_f32, conv_dim, kernel, bias=None):
    """epilogue_had128_conv1d<1>, conv_bsz == 1, !conv_history (:874-901).
    `x_f32` = the conv inputs (the fp32 Hadamard + svh values, NO bf16
    pre-rounding — the fused arm never materializes one), `taps_f32`/
    `state_f32` = exact-bf16-value f32 arrays. Returns (conv_out bf16 bits,
    new state bf16 bits)."""
    assert kernel == 4, "the Qwen4 conv is K=4 (the kernel's K<=16 arm is unexercised here)"
    K = kernel
    w = taps_f32.reshape(conv_dim, K)
    s = state_f32.reshape(conv_dim, K)
    out_bits = np.zeros(conv_dim, np.uint16)
    st_bits = np.zeros((conv_dim, K), np.uint16)
    bias_v = np.float32(0.0) if bias is None else bias
    for d in range(conv_dim):
        os0, os1, os2, os3 = s[d, 0], s[d, 1], s[d, 2], s[d, 3]
        x3 = np.float32(x_f32[d])
        acc = fma32(w[d, 0], os1, bias_v)                        # innermost first (:887)
        acc = fma32(w[d, 1], os2, acc)
        acc = fma32(w[d, 2], os3, acc)
        acc = fma32(w[d, 3], x3, acc)
        e = expf_fast(-acc)                                      # 1.0f/(1.0f + __expf(-acc))
        inv = (np.float64(1.0) / (np.float64(1.0) + np.float64(e))).astype(np.float32)
        acc = mul32(acc, inv)                                    # (:888)
        out_bits[d] = bf16_round_bits(acc)[0]                    # (:889)
        # the ring write (:892-901), M=1: [os1, os2, os3, bf16(x3)]
        row = np.array([os1, os2, os3, x3], np.float32)
        st_bits[d] = bf16_round_bits(row)
    return out_bits, st_bits.reshape(-1)


def run_bundle(mats, x_f16, ksplit, conv=None):
    """Full bundle forward. `mats` = [(vals, trellis_shape, suh_f16, svh_f16)];
    `conv` = None (plain stores; half_c per mat) or a dict
    {dim, kernel, taps_f32, state_f32, bias} fused into mat 0 (conv_off 0)
    while mat 1 stores fp32 (conv_off -1) — the qkv/z shape. Returns a dict
    of output arrays: per-mat pre-store f32, plus the conv products."""
    outs = []
    for m in mats:
        x_f32 = x_f16.astype(np.float32)
        su = m[2].astype(np.float32)
        sv = m[3].astype(np.float32)
        outs.append(mgemm_matrix_forward(
            {"trellis_shape": m[1], "vals": m[0], "suh_f32": su, "svh_f32": sv},
            x_f32, ksplit))
    res = {"outs": outs}
    if conv is not None:
        co_bits, st_bits = fused_conv1d_step(
            outs[0], conv["taps_f32"], conv["state_f32"],
            conv["dim"], conv["kernel"], conv.get("bias"))
        res["conv_out_bits"] = co_bits
        res["state_after_bits"] = st_bits
    return res


# ————————————————————————————————————————————————————————————————————
# Synthetic fixtures for the Rust vendor gate (the t2 --fixture pattern:
# the oracle GENERATES the goldens, the Rust arm byte-compares — the
# cross-implementation agreement is the G1 fixture).
# ————————————————————————————————————————————————————————————————————

def _rand_f16(rng, n, scale):
    return (rng.standard_normal(n) * scale).astype(np.float16)


def _rand_f16_scales(rng, n):
    return (0.75 + 0.5 * rng.random(n)).astype(np.float16)


def gen_fixture(out_dir):
    """Three fixtures: (a) k6conv — the qkv/z bundle with the fused conv
    (ksplit 2), (b) k6conv1 — a kchunks=1 bundle (ksplit 1), (c) k6gu — the
    gate/up pair with half-C stores (ksplit 2)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("k6conv", 6, (256, 256), (256, 128), True, 20261215),
        ("k6conv1", 6, (128, 256), (128, 128), True, 20261216),
        ("k6gu", 6, (256, 128), (256, 128), False, 20261217),
    ]
    for tag, k_bits, qkv_shape, z_shape, has_conv, seed in specs:
        rng = np.random.default_rng(seed)
        kin_q, nout_q = qkv_shape
        kin_z, nout_z = z_shape
        assert kin_q == kin_z, "the bundle shares size_k"
        words = 16 * k_bits
        mats = []
        for (kin, nout) in (qkv_shape, z_shape):
            ti, to = kin // 16, nout // 16
            trellis = rng.integers(0, 1 << 16, size=(ti, to, words), dtype=np.uint16)
            suh = _rand_f16_scales(rng, kin)
            svh = _rand_f16_scales(rng, nout)
            vals = ring_weights_all(trellis.reshape(-1, words), k_bits)
            mats.append((vals, (ti, to, words), suh, svh, trellis))
        x = _rand_f16(rng, kin_q, 0.7)
        max_n = max(nout_q, nout_z)
        chunks_per_slice = max_n // 128
        total_nb128 = 2 * chunks_per_slice
        ksplit = bundle_ksplit(kin_q // 128, total_nb128)
        base = out_dir / f"vendor_t6_{tag}"
        doc = {"tag": tag, "k_bits": k_bits, "seed": seed, "ksplit": ksplit,
               "mats": [
                   {"in": kin_q, "out": nout_q, "half_c": False},
                   {"in": kin_z, "out": nout_z, "half_c": False},
               ]}
        for mi, (_vals, _shape, suh, svh, trellis) in enumerate(mats):
            base.with_suffix(f".m{mi}_trellis.u16.bin").write_bytes(
                trellis.astype("<u2").tobytes())
            base.with_suffix(f".m{mi}_suh.f16.bin").write_bytes(suh.astype("<f2").tobytes())
            base.with_suffix(f".m{mi}_svh.f16.bin").write_bytes(svh.astype("<f2").tobytes())
        base.with_suffix(".x.f16.bin").write_bytes(x.astype("<f2").tobytes())
        if has_conv:
            conv_dim = nout_q
            kernel = 4
            taps16 = _rand_f16(rng, conv_dim * kernel, 0.5)
            state16 = _rand_f16(rng, conv_dim * kernel, 0.5)
            taps_f32 = taps16.astype(np.float32)
            state_f32 = state16.astype(np.float32)
            res = run_bundle([(m[0], m[1], m[2], m[3]) for m in mats], x, ksplit,
                             conv={"dim": conv_dim, "kernel": kernel,
                                   "taps_f32": taps_f32, "state_f32": state_f32})
            base.with_suffix(".conv_w.bf16.bin").write_bytes(taps16.astype("<f2").tobytes())
            base.with_suffix(".conv_state.bf16.bin").write_bytes(state16.astype("<f2").tobytes())
            base.with_suffix(".conv_out.bf16.bin").write_bytes(res["conv_out_bits"].astype("<u2").tobytes())
            base.with_suffix(".state_after.bf16.bin").write_bytes(
                res["state_after_bits"].astype("<u2").tobytes())
            base.with_suffix(".sz.f32.bin").write_bytes(res["outs"][1].astype("<f4").tobytes())
            doc["conv"] = {"dim": conv_dim, "kernel": kernel, "state_size": kernel}
            print(f"fixture {tag}: K{k_bits} {kin_q}->({nout_q} conv + {nout_z} f32) "
                  f"ksplit={ksplit} -> {base}_*")
        else:
            res = run_bundle([(m[0], m[1], m[2], m[3]) for m in mats], x, ksplit)
            # half-C stores: one RN to fp16 per matrix (store_had128_out
            # c_fp32=false, :812-818)
            doc["conv"] = None
            doc["mats"][0]["half_c"] = True
            doc["mats"][1]["half_c"] = True
            for mi in (0, 1):
                f16_bits = res["outs"][mi].astype(np.float16)
                base.with_suffix(f".gu{mi}.f16.bin").write_bytes(f16_bits.astype("<f2").tobytes())
            print(f"fixture {tag}: K{k_bits} {kin_q}->({nout_q}+{nout_z} half C) "
                  f"ksplit={ksplit} -> {base}_*")
        base.with_suffix(".meta.json").write_text(json.dumps(doc, indent=1))


# ————————————————————————————————————————————————————————————————————
# The real-bytes anchor mode (issue 1326 class 1; the capture_t6 set).
#
# The kernel facts this grades against (exl3_gemv_fp32.cu, verified at the
# v1.7.2 pin):
#   * the conv state window is the slot row's HEAD (state_d[0..4), :873-876),
#     whatever conv_state_size is — the capture fills the whole row so both
#     head and tail are deterministic;
#   * the decode write (history=False, M=1, :892-905) rewrites ONLY the
#     window: state_d[0..4) = bf16([os1, os2, os3, x3]), the tail column
#     (win=5 on the capture) untouched;
#   * the ksplit is SHARED across the bundle's matrices (:1348-1349) and
#     derived from total_nb128 = bszm_out * (size_n >> 7) — the uniform
#     slice-column total. The 35B bundle (qkv 8192 + z 4096 sliced into
#     equal-width slices) totals 12288/128 = 96 -> derived 4, while the Rust
#     arm's max_n approximation (2 * 8192/128 = 128) derives 3. The sweep
#     adjudicates: the byte-exact ksplit is the vendor's answer, and a
#     matched != 3 is a NAMED finding against the armed Rust dispatch.
# ————————————————————————————————————————————————————————————————————

def _load_bits(path, dtype):
    return np.frombuffer(Path(path).read_bytes(), dtype).copy()


def run_anchor(anchors_dir, pack_dir=None):
    """Grade the capture_t6 anchor set byte-exactly. Returns 0 on a full
    byte-exact match at SOME ksplit (the match printed), 1 on no-ksplit-matches
    (the per-output mismatch census printed — the __expf emulation's falsifier),
    2 on a malformed/missing set."""
    import struct

    pack_dir = pack_dir or os.environ.get("I1305_T2_PACK", ".raw/qwen4-exl3")
    aj = anchors_dir / "t6_anchor.json"
    if not aj.exists():
        print(f"[t6-anchor] REFUSE: {aj} missing (run the capture_t6 arm first)")
        return 2
    meta = json.loads(aj.read_text())
    if meta.get("class") != "t6_gdn_fused_bundle":
        print(f"[t6-anchor] REFUSE: class {meta.get('class')!r} is not t6_gdn_fused_bundle")
        return 2
    f_dim = int(meta["fdim_qkv"])
    conv_k = int(meta["conv_kernel_size"])
    win = int(meta["conv_win"])
    assert conv_k == 4, f"the fused-conv oracle pins K=4 (got {conv_k})"

    def rd(name, dtype):
        spec = meta["tensors"][name]
        arr = _load_bits(anchors_dir / spec["file"], dtype)
        exp = tuple(spec["shape"])
        if exp and int(np.prod(exp)) == arr.size:
            arr = arr.reshape(exp)
        else:
            assert arr.size == int(np.prod(exp)) if exp else True, (name, arr.shape, exp)
        return arr

    x_f16 = rd("t6_x", np.uint16).view(np.float16).reshape(-1)
    taps_bf = rd("t6_conv_w", np.uint16)                       # (f, K) bf16 bits
    st_pre_bits = rd("t6_conv_state_pre", np.uint16).reshape(f_dim, win)
    conv_out_ref = rd("t6_conv_out", np.uint16).reshape(-1)
    z_ref = rd("t6_z_out", np.uint32)                          # f32 bits
    st_post_ref = rd("t6_conv_state_post", np.uint16).reshape(f_dim, win)

    taps_f32 = taps_bf.view(np.float16).astype(np.float32).reshape(f_dim, conv_k)
    st_pre_f32 = st_pre_bits[:, :conv_k].view(np.float16).astype(np.float32)
    x_f32 = x_f16.astype(np.float32)

    # The two bundle matrices from the pack (the T2 battery's proven load_site).
    t2.PACK = Path(pack_dir)
    qkv = t2.load_site(meta["qkv_key"])
    zst = t2.load_site(meta["z_key"])
    mats = []
    for site in (qkv, zst):
        trellis = site["trellis"]
        words = trellis.shape[2]
        k_bits = words // 16
        vals = ring_weights_all(trellis.reshape(-1, words), k_bits)
        mats.append((vals, trellis.shape,
                     site["suh"].astype(np.float32),
                     site["svh"].astype(np.float32)))
    kbits_q = mats[0][1][2] // 16
    assert mats[0][1][2] % 16 == 0 and mats[0][1][2] == mats[1][1][2], "bundle K mismatch"
    n_q, n_z = mats[0][1][1] * 16, mats[1][1][1] * 16
    assert n_q == f_dim, (n_q, f_dim)

    kchunks = mats[0][1][0] * 16 // 128  # tiles_in * 16 = size_k
    max_ks = min(kchunks, 32)
    total_true = (n_q + n_z) // 128
    derived_true = bundle_ksplit(kchunks, total_true)
    derived_rust = bundle_ksplit(kchunks, 2 * (max(n_q, n_z) // 128))
    candidates = []
    for ks in (derived_true, derived_rust):
        if ks <= max_ks and ks not in candidates:
            candidates.append(ks)
    for ks in range(1, max_ks + 1):
        if ks not in candidates:
            candidates.append(ks)
    print(f"[t6-anchor] {meta['module_key']} f={f_dim} z_n={n_z} conv_k={conv_k} "
          f"win={win} kchunks={kchunks}: derived_true(96-class)={derived_true} "
          f"derived_rust(max_n)={derived_rust}, sweep 1..{max_ks}")

    tail_bits = st_pre_bits[:, conv_k:]                       # the untouched window tail
    t0 = time.time()
    for ks in candidates:
        res = run_bundle(mats, x_f32, ks,
                         conv={"dim": f_dim, "kernel": conv_k,
                               "taps_f32": taps_f32, "state_f32": st_pre_f32})
        co_ok = np.array_equal(res["conv_out_bits"], conv_out_ref)
        z_ok = res["outs"][1].astype("<f4").tobytes() == z_ref.tobytes()
        st_exp = np.concatenate([res["state_after_bits"].reshape(f_dim, conv_k),
                                 tail_bits], axis=1)
        st_ok = np.array_equal(st_exp, st_post_ref)
        if co_ok and z_ok and st_ok:
            print(f"[t6-anchor] BYTE-EXACT at ksplit={ks} "
                  f"(conv_out ✓ z ✓ state ✓; {time.time()-t0:.1f}s) — "
                  f"the __expf emulation holds on real bytes")
            if ks != derived_rust:
                print(f"[t6-anchor] FINDING: matched ksplit {ks} != the Rust arm's "
                      f"derived {derived_rust} — the armed dispatch ksplit is WRONG "
                      f"for this bundle shape (vendor total_nb128 = {total_true})")
            return 0
        print(f"[t6-anchor] ksplit={ks}: conv_out {'✓' if co_ok else '✗'} "
              f"z {'✓' if z_ok else '✗'} state {'✓' if st_ok else '✗'}")
    worst = max(
        (ks, int(np.count_nonzero(res["conv_out_bits"] != conv_out_ref)),
         int(np.count_nonzero(res["outs"][1].astype("<f4").view(np.uint32) != z_ref)))
        for ks in candidates
        for res in [run_bundle(mats, x_f32, ks,
                               conv={"dim": f_dim, "kernel": conv_k,
                                     "taps_f32": taps_f32, "state_f32": st_pre_f32})])
    print(f"[t6-anchor] NO ksplit byte-matches (worst ks={worst[0]}: "
          f"{worst[1]}/{f_dim} conv cols, {worst[2]} z bits differ) — "
          f"the mismatch census routes to the plan's __expf caveat row / "
          f"the ksplit finding")
    return 1


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        gen_fixture(Path(sys.argv[2]))
        return
    if len(sys.argv) >= 3 and sys.argv[1] == "--anchor":
        rc = run_anchor(Path(sys.argv[2]))
        sys.exit(rc)
    print("usage: i1305_t6_numpy.py --fixture <out-dir>")
    print("       i1305_t6_numpy.py --anchor <anchors-dir>  (the capture_t6 set: t6_anchor.json)")
    print("(the T6 leg has no real-bytes anchors — its stage gate is the")
    print(" synthetic fixtures + the model-level trace-value diagnostic)")
    return 1


if __name__ == "__main__":
    sys.exit(main())
