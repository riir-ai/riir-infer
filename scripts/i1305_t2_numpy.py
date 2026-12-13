#!/usr/bin/env python3
# .raw/i1305_t2_numpy.py — plan 643 B1 stage-1 numpy oracle: the vendor T2 (fp32-exact
# mul1 GEMV, m==1) transcribed from .raw/exl3-history @ 896a4f12 exl3_gemv_fp32.cu,
# byte-compared against the 11 real-vendor-bytes B0 anchors (~/riir-bench/i1305/anchors).
#
# Method notes (every choice cites the kernel):
#   * Bit extraction: ext8_fast (K>=5) / ext8_k4_imm (K4) reduce to the ring-window
#     form — code j of group g = the 16-bit window of stream bits [K(p+1)-16, K(p+1))
#     MSB-first (tile-local, tail-biting at 256*K), p = 8g+j. Verified by hand against
#     the funnel-shift surgery for both K6 (make_lane_const + FSHF) and K4 (incl. the
#     prev-lane shfl ring wrap). mul1_w_fp32 = float(byte_sum((w*0x83DCD12D)&0xffffffff))
#     - 510: exact integer arithmetic (2^23 magic), no float rounding before the chains.
#   * fp32 arithmetic: every kernel fp32 op = f64-intermediate rounded to f32 (r32).
#     fma32 = f32(f64(a)*f64(b) + f64(c)) — exact by Figueroa's innocuous-double-
#     rounding theorem (p64=53 >= 2*p32+2=50, both RN-even).
#   * Accumulation order: per (slice, warp, lane) chains -> xor quad folds
#     ((c0+c1)+(c2+c3)) -> per-column partial = fmaf(K_INV, fold, aff_s) -> slices
#     summed sequentially (s += partials[sl], sl ascending). ksplit is device-
#     occupancy-dependent (pick_ksplit_wave), so it is pinned EMPIRICALLY per site:
#     the byte-exact ksplit is the answer, recorded per signature class.
#   * Input transform: stage_input_had (fp32-resident: x*suh in fp32, had128
#     butterflies in fp32, *R_SCALE), sum_a = per-warp lane sums + xor butterfly +
#     fixed 4-warp order, aff = K_RESID*sum_a per slice.
#   * Output: store_had128_out — fp32 Hadamard on the totals, *svh fp32, then fp32
#     store or one RN-to-fp16 (numpy float16 cast).
#   * Global tile index = (krow//16)*tiles_out + coltile; ring flat index for the
#     gemv = tile*256 + 8*group + code (the kernel reads groups of 8 consecutive ring
#     steps per lane; group->(col,k) mapping = ring_pos_to_tile_element, verified).
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

PACK = Path(__file__).resolve().parent / "qwen4-exl3"
ANCHORS = Path.home() / "riir-bench/i1305/anchors/anchors"

MUL1_M = 0x83DCD12D
K_INV32 = np.float32(0.00676727294921875)
K_RESID32 = np.float32(-0.0018157958984375)
R_SCALE32 = np.float32(0.088388347648)

LANES = np.arange(32)


def r32(x):
    return np.asarray(x, dtype=np.float64).astype(np.float32)


def fma32(a, b, c):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64)
            + np.asarray(c, np.float64)).astype(np.float32)


def add32(a, b):
    return (np.asarray(a, np.float64) + np.asarray(b, np.float64)).astype(np.float32)


def sub32(a, b):
    return (np.asarray(a, np.float64) - np.asarray(b, np.float64)).astype(np.float32)


def mul32(a, b):
    return (np.asarray(a, np.float64) * np.asarray(b, np.float64)).astype(np.float32)


def had128_reg(v):
    """had128_reg + shuffle_had_f4x32 over lane axis -2 (32 lanes, 4 elems)."""
    v0, v1, v2, v3 = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    s0 = add32(v0, v1)
    d0 = sub32(v0, v1)
    s1 = add32(v2, v3)
    d1 = sub32(v2, v3)
    h = np.stack([add32(s0, s1), add32(d0, d1), sub32(s0, s1), sub32(d0, d1)], axis=-1)
    neg_lane = (LANES[None, :] & np.array([1, 2, 4, 8, 16])[:, None]) != 0  # [5,32]
    for mi, mask in enumerate((1, 2, 4, 8, 16)):
        ov = h[..., LANES ^ mask, :]
        neg = neg_lane[mi].reshape((1,) * (h.ndim - 2) + (32, 1))
        h = np.where(neg, sub32(ov, h), add32(h, ov))
    return mul32(h, R_SCALE32)


def stage_input_had(x_f32, suh_f32, chunk_lo, chunk_hi):
    """stage_input_had over chunks [lo, hi) -> (a'[n,128] f32, sum_a f32)."""
    a = x_f32[chunk_lo * 128: chunk_hi * 128].reshape(-1, 128)
    su = suh_f32[chunk_lo * 128: chunk_hi * 128].reshape(-1, 128)
    v = mul32(a, su)                      # v *= float(suh)  (one fp32 mul)
    n = v.shape[0]
    v = had128_reg(v.reshape(n, 32, 4)).reshape(n, 128)
    # sum_a: warp w sums chunks w, w+4, ...; per-lane ((v0+v1)+v2)+v3
    lane_sums = np.zeros((4, 32), np.float32)
    for w in range(4):
        acc = np.float32(0.0)
        for ch in range(w, n, 4):
            q = v[ch].reshape(32, 4)
            s = add32(add32(q[:, 0], q[:, 1]), q[:, 2])
            s = add32(s, q[:, 3])
            acc = add32(acc, s)
        lane_sums[w] = acc
    for o in (16, 8, 4, 2, 1):
        lane_sums = add32(lane_sums, lane_sums[:, LANES ^ o])
    ws = lane_sums[:, 0]
    total = add32(add32(ws[0], ws[1]), ws[2])
    total = add32(total, ws[3])
    return v, total


def ring_weights_all(trellis_u16, k_bits):
    """Vectorized ring decode over all tiles: [tiles, words] u16 -> [tiles, 256] f32."""
    tiles, words = trellis_u16.shape
    assert words == 16 * k_bits, (words, k_bits)
    u32 = (trellis_u16[:, 0::2].astype(np.uint64)
           | (trellis_u16[:, 1::2].astype(np.uint64) << np.uint64(16)))
    ring_bits = 256 * k_bits
    wp = np.arange(ring_bits) // 32
    bp = np.arange(ring_bits) % 32
    bits = (u32[:, wp] >> (31 - bp).astype(np.uint64)) & np.uint64(1)                       # [tiles, ring_bits]
    S = k_bits * (np.arange(256, dtype=np.int64) + 1)
    starts = S - 16
    W = np.zeros((tiles, 256), np.uint64)
    for i in range(16):
        W |= bits[:, (starts + i) % ring_bits] << np.uint64(15 - i)
    prod = (W * np.uint64(MUL1_M)) & np.uint64(0xFFFFFFFF)
    bsum = ((prod & 0xFF) + ((prod >> 8) & 0xFF)
            + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF))
    return (bsum.astype(np.int64) - 510).astype(np.float32)


def ring_tile_elements():
    """ring pos -> (in_off, out_off) (tensor-core element order), vectorized."""
    p = np.arange(256)
    t = p >> 3
    j = p & 7
    in_off = (t % 4) * 2 + (j & 1) + 8 * ((j >> 1) & 1)
    out_off = (t >> 2) + 8 * ((j >> 2) & 1)
    return in_off, out_off


IN_OFF, OUT_OFF = ring_tile_elements()


def load_site(key):
    idx = json.load(open(PACK / "model.safetensors.index.json"))
    wm = idx["weight_map"]
    out = {}
    for suffix in ("trellis", "suh", "svh"):
        name = f"{key}.{suffix}"
        shard = wm.get(name)
        if shard is None:
            raise KeyError(f"{name} not in pack index")
        p = PACK / shard
        with open(p, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(n))
            base = 8 + n
            h = hdr[name]
            f.seek(base + h["data_offsets"][0])
            raw = f.read(h["data_offsets"][1] - h["data_offsets"][0])
        dt = h["dtype"]
        if dt == "I16":
            arr = np.frombuffer(raw, np.uint16).reshape(h["shape"])
        elif dt == "F16":
            arr = np.frombuffer(raw, np.uint16).copy().view(np.float16).reshape(h["shape"])
        else:
            raise ValueError(f"{name}: dtype {dt}")
        out[suffix] = arr
    return out


def derive_ksplit(kchunks, nb128, num_sms=128, max_kc_lim=64, pref_kc_lim=16):
    """pick_ksplit_chunks + pick_ksplit_wave fast path (occupancy >= 16 assumed)."""
    def cd(a, b):
        return -(-a // b)
    min_ks = cd(kchunks, max_kc_lim)
    max_ks = min(kchunks, 32)
    if max_ks < min_ks:
        return None
    target = 3 * num_sms
    if nb128 >= target and min_ks == 1:
        ks0 = 1
    else:
        ks_want = max(min_ks, min(cd(target, max(nb128, 1)), max_ks))
        max_kc = cd(kchunks, ks_want)
        ks = cd(kchunks, max_kc)
        ks0 = max(min_ks, min(ks, max_ks))
    return ks0


def t2_forward(vals, trellis_shape, x_f32, suh_f32, svh_f32, ksplit, bits, out_fp32):
    """Full T2 m==1 forward from ring-decoded vals [tiles, 256] (flat view used)."""
    tiles_in, tiles_out, words = trellis_shape
    size_k = tiles_in * 16
    size_n = tiles_out * 16
    kchunks = size_k // 128
    nb128 = size_n // 128
    ksplit = min(ksplit, kchunks)
    vflat = vals.reshape(-1)

    totals = np.zeros(nb128 * 128, np.float32)
    if bits >= 5:
        q = LANES >> 2
        r = LANES & 3
        kofs4 = np.array([0, 1, 8, 9])
        koff = (2 * r)[None, :] + kofs4[:, None]                     # [4j, 32]
        for s in range(ksplit):
            kc0 = (kchunks * s) // ksplit
            kc1 = (kchunks * (s + 1)) // ksplit
            nchunks = kc1 - kc0
            nrows = nchunks * 8
            a_slice, sum_a = stage_input_had(x_f32, suh_f32, kc0, kc1)
            aff = mul32(K_RESID32, sum_a)
            a_flat = a_slice.reshape(-1)
            acc = np.zeros((nb128, 4, 32, 4), np.float32)
            avals = np.empty((4, 32), np.float32)
            blocks8 = 8 * np.arange(nb128)                            # tile base per b
            for kb in range(nrows):
                krow = kc0 * 8 + kb
                trow = krow * tiles_out
                ar = a_flat[kb * 16: (kb + 1) * 16]
                for j in range(4):
                    avals[j] = ar[2 * r + kofs4[j]]
                for warp in range(4):
                    tA = trow + blocks8 + 2 * warp                    # [nb128]
                    for acc_i in range(4):
                        tile = tA + (1 if acc_i >= 2 else 0)
                        code0 = 0 if acc_i in (0, 2) else 4
                        base = (tile[:, None] * 256
                                + 8 * LANES[None, :] + code0)         # [nb128, 32]
                        for j in range(4):
                            wv = vflat[base + j]
                            acc[:, warp, :, acc_i] = fma32(
                                avals[j][None, :], wv, acc[:, warp, :, acc_i])
            t1 = add32(acc[:, :, 0::4, :], acc[:, :, 1::4, :])
            t2 = add32(acc[:, :, 2::4, :], acc[:, :, 3::4, :])
            fold = add32(t1, t2)                                      # [b, w, 8, 4]
            partial = fma32(K_INV32, fold, aff)
            qcol = (np.arange(8)[None, None, None, :]
                    + 8 * np.arange(4)[None, None, :, None])          # [1,1,acc,q]
            addrs = (np.arange(nb128)[:, None, None, None] * 128
                     + 32 * np.arange(4)[None, :, None, None] + qcol)
            scat = np.zeros_like(totals)
            scat[addrs.reshape(-1)] = partial.transpose(0, 1, 3, 2).reshape(-1)
            totals = add32(totals, scat)
    else:
        for s in range(ksplit):
            kc0 = (kchunks * s) // ksplit
            kc1 = (kchunks * (s + 1)) // ksplit
            nchunks = kc1 - kc0
            nrows = nchunks * 8
            a_slice, sum_a = stage_input_had(x_f32, suh_f32, kc0, kc1)
            aff = mul32(K_RESID32, sum_a)
            a_flat = a_slice.reshape(-1)
            acc = np.zeros((2, 2, nb128, 32, 2), np.float32)  # wn, wk, b, lane, fa
            mid = nrows >> 1
            blocks8 = 8 * np.arange(nb128)
            for warp in range(4):
                wk, wn = warp >> 1, warp & 1
                r_begin = mid if wk else 0
                r_end = nrows if wk else mid
                tl = (blocks8 + wn * 4)[:, None] + (LANES >> 3)[None, :]  # [b, 32]
                for kb in range(r_begin, r_end):
                    krow = kc0 * 8 + kb
                    trow = krow * tiles_out
                    ar = a_flat[kb * 16: (kb + 1) * 16]
                    for i in range(4):
                        av = np.array([ar[2 * i], ar[2 * i + 1],
                                       ar[8 + 2 * i], ar[9 + 2 * i]], np.float32)
                        for acc_i in range(2):
                            code0 = 0 if acc_i == 0 else 4
                            # group = 4*(lane&7) + i -> ring base 32*(lane&7)+8i
                            base = ((trow + tl) * 256
                                    + 32 * (LANES & 7)[None, None, :]
                                    + 8 * i + code0)                  # [b, 32]
                            for j in range(4):
                                wv = vflat[base + j]
                                acc[wn, wk, :, :, acc_i] = fma32(
                                    av[j], wv, acc[wn, wk, :, :, acc_i])
            f0 = add32(acc[:, 0], acc[:, 1])                  # [wn, b, 32, 2]
            lane_col = 16 * (LANES >> 3) + (LANES & 7)
            colidx = (64 * np.arange(2)[:, None, None]
                      + lane_col[None, None, :]
                      + 8 * np.arange(2)[None, :, None])       # [wn, acc, 32]
            f0 = f0.transpose(0, 3, 1, 2)                     # [wn, acc, b, 32]
            partial = fma32(K_INV32, f0, aff)
            addrs = (np.arange(nb128)[None, None, :, None] * 128
                     + colidx[:, :, None, :])                  # [wn, acc, b, 32]
            scat = np.zeros_like(totals)
            scat[addrs.reshape(-1)] = partial.reshape(-1)
            totals = add32(totals, scat)

    y = totals.reshape(nb128, 128)
    v = had128_reg(y.reshape(nb128, 32, 4))
    sv = svh_f32.reshape(nb128, 32, 4)
    v = mul32(v, sv)
    if out_fp32:
        return v.reshape(-1)
    return v.reshape(-1).astype(np.float16)


def run_anchor(name, verbose=True):
    meta = json.load(open(ANCHORS / f"{name}.json"))
    key = meta["key"]
    k_bits, mul1, size_k, size_n, out_dtype = meta["sig"]
    k_bits = int(k_bits)
    out_fp32 = (out_dtype == "torch.float32")
    x_f16 = np.frombuffer(open(ANCHORS / f"{name}.x.f16.bin", "rb").read(),
                          np.uint16).copy().view(np.float16)
    y_ref = open(ANCHORS / f"{name}.y.bin", "rb").read()
    assert x_f16.shape[0] == size_k, (x_f16.shape, size_k)
    exp_bytes = size_n * (4 if out_fp32 else 2)
    assert len(y_ref) == exp_bytes, (len(y_ref), exp_bytes)

    t0 = time.time()
    site = load_site(key)
    trellis, suh, svh = site["trellis"], site["suh"], site["svh"]
    assert trellis.shape == (size_k // 16, size_n // 16, 16 * k_bits), trellis.shape
    tiles_in, tiles_out = trellis.shape[0], trellis.shape[1]
    vals = ring_weights_all(trellis.reshape(-1, trellis.shape[2]), k_bits)
    x_f32 = x_f16.astype(np.float32)
    suh_f32 = suh.astype(np.float32)
    svh_f32 = svh.astype(np.float32)
    t_decode = time.time() - t0

    kchunks = size_k // 128
    nb128 = size_n // 128
    derived = derive_ksplit(kchunks, nb128)
    candidates = ([derived] if derived is not None else []) + \
        [ks for ks in range(1, min(kchunks, 32) + 1) if ks != derived]

    for ks in candidates:
        y = t2_forward(vals, trellis.shape, x_f32, suh_f32, svh_f32,
                       ks, k_bits, out_fp32)
        yb = y.astype("<f4" if out_fp32 else "<f2").tobytes()
        if yb == y_ref:
            print(f"[{name}] BYTE-EXACT ksplit={ks} "
                  f"(decode {t_decode:.1f}s, total {time.time()-t0:.1f}s)")
            return ks, True
        else:
            ya = np.frombuffer(yb, "<f4" if out_fp32 else "<f2").astype(np.float64)
            yr = np.frombuffer(y_ref, "<f4" if out_fp32 else "<f2").astype(np.float64)
            d = np.abs(ya - yr)
            nbad = int((d > 0).sum())
            if verbose:
                print(f"[{name}] ksplit={ks}: {nbad}/{size_n} elems differ, "
                      f"max|d|={d.max():.3e}")
    print(f"[{name}] NO ksplit matched ({time.time()-t0:.1f}s)")
    return None, False


def gen_fixture(out_dir):
    """Deterministic synthetic EXL3 fixtures for the Rust vendor gate.

    Two layers: K4 in128->out256 (fp32 out) and K6 in256->out128 (fp16 out).
    Writes trellis/suh/svh/x/y raw bytes + meta.json per fixture.
    """
    import numpy as np
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ("k4", 4, 128, 256, True, 20261213),
        ("k6", 6, 256, 128, False, 20261214),
    ]
    for tag, k_bits, kin, nout, out_fp32, seed in specs:
        rng = np.random.default_rng(seed)
        tiles_in, tiles_out = kin // 16, nout // 16
        words = 16 * k_bits
        # random bitstream (any bits decode legally through the mul1 magic)
        trellis = rng.integers(0, 1 << 16, size=(tiles_in, tiles_out, words),
                               dtype=np.uint16)
        suh = (0.75 + 0.5 * rng.random(kin)).astype(np.float16)
        svh = (0.75 + 0.5 * rng.random(nout)).astype(np.float16)
        x = (rng.standard_normal(kin) * 0.7).astype(np.float16)
        vals = ring_weights_all(trellis.reshape(-1, words), k_bits)
        y = t2_forward(vals, (tiles_in, tiles_out, words), x.astype(np.float32),
                       suh.astype(np.float32), svh.astype(np.float32),
                       derive_ksplit(kin // 128, nout // 128), k_bits, out_fp32)
        base = out_dir / f"vendor_t2_{tag}"
        base.with_suffix(".trellis.u16.bin").write_bytes(trellis.astype("<u2").tobytes())
        base.with_suffix(".suh.f16.bin").write_bytes(suh.astype("<f2").tobytes())
        base.with_suffix(".svh.f16.bin").write_bytes(svh.astype("<f2").tobytes())
        base.with_suffix(".x.f16.bin").write_bytes(x.astype("<f2").tobytes())
        base.with_suffix(".y.bin").write_bytes(y.astype("<f4" if out_fp32 else "<f2").tobytes())
        meta = {"tag": tag, "k_bits": k_bits, "in_features": kin,
                "out_features": nout, "out_fp32": out_fp32, "seed": seed}
        base.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
        print(f"fixture {tag}: K{k_bits} {kin}->{nout} "
              f"({'f32' if out_fp32 else 'f16'} out) -> {base}_*.bin")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        from pathlib import Path as _P
        gen_fixture(_P(sys.argv[2]))
        return
    idx = json.load(open(ANCHORS / "index.json"))
    sites = sys.argv[1:] or idx["sites"]
    results = {}
    for s in sites:
        ks, ok = run_anchor(s)
        results[s] = (ks, ok)
    print("\n=== SUMMARY ===")
    nok = 0
    for s, (ks, ok) in results.items():
        print(f"{'PASS' if ok else 'FAIL'} ksplit={ks} {s}")
        nok += ok
    print(f"{nok}/{len(results)} byte-exact")


if __name__ == "__main__":
    main()
