#!/usr/bin/env python3
# scripts/i1305_t12_numpy.py — plan 643 B1 stage-4 (T12) numpy oracle: the
# gated-residual (hc) decode mix transcribed from .raw/exl3-history @
# 896a4f12 (v1.7.2) — hc_mix.cu's `gr_dots_decode_kernel<4, 64, 5, 1,
# false, FOLD, float>` (the (fn-row, h) dot blocks + the SoS blocks) and
# `gr_finalize_decode_kernel<4, 5, 1, HALF_OUT=true, FOLD, float>`.
#
# PREMISE CORRECTION this oracle lands (the stage-4 census finding is
# REFUTED by the lane's own executed 4090-posture verification):
#   * The stage-4 session recorded "the dispatched twin on the 4090 oracle
#     is the MMA DECODE VARIANT, R=4 >= gr_decode_mma_min_r=2". REFUTED:
#     the oracle decode capture is plain bsz=1 autoregressive decode →
#     R = b*s = 1 at every hc site, and bench 1333 (A4) — the lane's own
#     executed decode-posture verification over oracle32/postA/postB/postC
#     — states the MMA gate "is R-gated off at R=1" (`R >=
#     gr_decode_mma_min_r` with min_r = 2 on sm_80-89; the dispatch at
#     hc_mix.cu:2315 declines at R=1). The dispatched twin at the oracle
#     decode is therefore the PLAIN decode arm — exactly the kernels the
#     census §2 T12 row described (gr_dots_decode_kernel +
#     gr_finalize_decode_kernel, the fp32 fmaf chains). The MMA variant
#     (gr_norm_decode_kernel + gr_dots_decode_mma_kernel +
#     gr_finalize_decode_mma_kernel, the m16n8k16 fp16 dots) is the R >= 2
#     twin (MTP drafts / batched decode) and is NOT transcribed by this
#     stage — no m16n8k16 tile emulation is owed by T12. The R=4 reading
#     conflated hc_mult = 4 (H) with R.
#
# Dispatch shape pinned (Qwen4-35B decode, hc site form):
#   H = 4 (hc_count), D = 2048 (hidden), LR = rank = 256, M = LR + H = 260
#   (site form: fn = cat(down, inject), post present); the final mixer is
#   combine-less: post None, M = LR = 256, no inject rows. dots workspace
#   (R, M + 1, H). HALF_OUT = true (mixed half). y_prev float (block
#   outputs fp32), post_prev float. fast = true (smem (R*LR + R*4)*4 = 1040
#   B ≤ 48 K; LR % 2 == 0), fold_fast = y_prev != null (the deferred apply
#   — every mix whose site had a pending hc_apply; the DEC arm serves the
#   pre-folded-streams posture bit-identically: the fold is the same
#   per-element fmaf on the same values, the A3 bit-invariance law).
#
# Numerics (the transcription contract, hc_mix.cu):
#   * dots (the (j, h) blocks): 64 threads (2 warps), each thread owns
#     c = tid, tid+64, … of D8 = D/8 int4 fn chunks (UNROLL 5 is the load
#     depth only — the per-thread accumulation sequence is ascending c);
#     per chunk: fn/w upconverted fp16→f32 EXACT, the folded stream values
#     `__fmul_rn(s, wn)` (protected from fma contraction), then 8 fmaf in
#     memory order (s0.x,w0.x) (s0.y,w0.y) (s0.z,w1.x) (s0.w,w1.y)
#     (s1.x,w2.x) (s1.y,w2.y) (s1.z,w3.x) (s1.w,w3.y); warp shfl_down
#     16..1 tree; the cross-warp fold `sum = 0; += red[0]; += red[1]`.
#   * SoS (the M*H.. blocks): per thread c = tid, tid+64 … over D/4
#     float4s; nested fmaf `fmaf(s.x,s.x, fmaf(s.y,s.y, fmaf(s.z,s.z,
#     fmaf(s.w,s.w, a))))` — the per-float4 order is w,z,y,x (innermost
#     first); warp tree; `sum = 0; += red[0]; += red[1]`; dots[r][M][h].
#   * finalize (128 threads = 4 warps, h = tid>>5; one column quad c per
#     block, grid D/4; EVERY block recomputes rmr_s + t_s):
#     rmr_s[h] = rsqrtf(dots[r][M][h]/D + eps) — the plain `/` under
#     --use_fast_math is div.approx (the f64-divide CR emulation
#     candidate), rsqrtf the single-reciprocal CR candidate (the T9
#     pinned form). t_s[i] = v*sigmoidf_(v), v =
#     fmaf(rm0,d0, fmaf(rm1,d1, fmaf(rm2,d2, rm3*d3))) * inv_h — the
#     nested fma chain accumulates h = 3,2,1,0 (innermost first);
#     sigmoidf_ = 1/(1+__expf(-x)) (the expf_fast candidate + the
#     f64-divide CR emulation). post arm (c == 0 only): post[r][h] =
#     2*sigmoidf_(v) over the inject dots (rows LR..LR+H-1).
#     g per warp: lane k = lane, lane+32 … over lr2 rank-PAIRS; the upt
#     lane-contiguous halves give a0 = upt[h][c][2k][0:2], a1 =
#     upt[h][c][2k][2:4], b0 = upt[h][c][2k+1][0:2], b1 = upt[h][c][2k+1]
#     [2:4]; t01 = t_s[2k], t_s[2k+1]; nested fmaf pairs g =
#     fmaf(t0, a, fmaf(t1, b, g)) per component; 4 shfl_down trees;
#     lane 0: sv = the (pre-updated) stream quad, the fold `fmaf(ph, y,
#     sv)` + write-back, coef = rmr*inv_h, sh_o = sigmoidf_(g) * coef *
#     w * sv LEFT-TO-RIGHT muls; the cross-h fold o = sh_o[0] + … +
#     sh_o[H-1]; HALF_OUT → fp16 RN per element.
#   * The immediate hc_apply (the flush arm): `o = post*y` (plain MUL),
#     `o += x` (plain ADD) — NOT an fma (hc_mix.cu:1725-1741), unlike the
#     fold's fmaf. The two spellings are NOT bit-identical to each other;
#     the fold is what the oracle decode runs at every folded mix (and
#     bench-1333 A3's "preserves the exact per-element FMA sequence"
#     covers fold≡fold). The immediate arm serves only flush sites (the
#     PLE chain break) — our armed path reproduces it with the same
#     mul+add spelling at the flush boundary.
#
# SFU disclosure (the T5/T8/T9/T10 precedent, rides issue 1326's booking):
# __expf (ex2.approx) and rsqrtf (rsqrt.approx) have no public bit-exact
# spec; the oracle uses the correctly-rounded emulation candidates. The
# div.approx spellings (sigmoidf_'s fast-math `/`, the rmr argument's `/`)
# use the f64-divide CR candidate. mixed out is fp16 RN — it absorbs the
# residual in the overwhelming majority of values; dots and post are fp32
# intermediates consumed internally by the same mix.
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import i1305_t5_numpy as t5
import i1305_t2_numpy as t2
import i1305_t8910_numpy as t8910

fma32 = t2.fma32
add32 = t2.add32
mul32 = t2.mul32
half_up = t5.half_up
rsqrtf_emu = t8910.rsqrtf_emu
sigmoid_f = t8910.sigmoid_f


def warp_tree(lanes):
    """__shfl_down_sync(full, v, off) for off 16..1: lane l reads lane l+o
    when l+o < 32 else its own value (the PTX out-of-range rule); lane 0's
    final value is the warp partial."""
    v = np.array(lanes, np.float32).copy()
    for o in (16, 8, 4, 2, 1):
        old = v.copy()
        for l in range(32):
            src = old[l + o] if l + o < 32 else old[l]
            v[l] = add32(old[l], src)
    return v


def hc_w_h(norm_raw_f32):
    """The loader fold: w_h = half(f32(raw) + 1.0) (hyperconnections.py
    _prepare: norm_w = (norm_w_raw.float() + 1.0); w_h = norm_w.half())."""
    x = np.asarray(norm_raw_f32, np.float32) + np.float32(1.0)
    return np.asarray(x, np.float32).astype(np.float16)


def repack_upt(up_f16, H, D, rank):
    """up (H*D, rank) → upt (H, D/4, LR, 4): upx[h][q][r][j] =
    up[h*D + q*4 + j][r] (the .view(H, D/4, 4, LR).permute(0,1,3,2) law)."""
    up = np.asarray(up_f16, np.float16).reshape(H * D, rank)
    upt = np.empty((H, D // 4, rank, 4), np.float16)
    for h in range(H):
        for q in range(D // 4):
            for j in range(4):
                upt[h, q, :, j] = up[h * D + q * 4 + j, :]
    return upt


def hc_dots(streams_f32, fn_f16, w_h, y_prev_f32, post_prev_f32, H, D, M,
            fold):
    """gr_dots_decode_kernel<4, 64, 5, 1, false, FOLD, float>: the M*H dot
    blocks + the H SoS blocks. Returns dots (M+1, H) f32 for R = 1."""
    streams = np.asarray(streams_f32, np.float32)
    fn = np.asarray(fn_f16, np.float16).reshape(M, H * D)
    wn = np.asarray(w_h, np.float16)
    dots = np.zeros((M + 1, H), np.float32)
    NWARPS = 2
    BLOCK_T = 64
    D8 = D // 8

    # — the (j, h) dot blocks —
    for j in range(M):
        for h in range(H):
            red = [np.float32(0.0)] * NWARPS
            for warp in range(NWARPS):
                lanes = np.zeros(32, np.float32)
                for lane in range(32):
                    tid = warp * 32 + lane
                    acc = np.float32(0.0)
                    c = tid
                    while c < D8:
                        fw = half_up(fn[j, h * D + 8 * c: h * D + 8 * c + 8])
                        w0, w1 = fw[0:2], fw[2:4]
                        w2, w3 = fw[4:6], fw[6:8]
                        wk = half_up(wn[h * D + 8 * c: h * D + 8 * c + 8])
                        vv = np.concatenate([wk[0:2], wk[2:4], wk[4:6],
                                             wk[6:8]])
                        s = streams[h * D + 8 * c: h * D + 8 * c + 8].copy()
                        if fold:
                            ph = np.float32(post_prev_f32[h])
                            yv = np.asarray(
                                y_prev_f32[8 * c: 8 * c + 8], np.float32)
                            for q in range(8):
                                s[q] = fma32(ph, yv[q], s[q])
                        # __fmul_rn per element (the protected mul)
                        sv = np.array([mul32(s[q], vv[q]) for q in range(8)],
                                      np.float32)
                        # 8 fmaf in memory order
                        acc = fma32(sv[0], w0[0], acc)
                        acc = fma32(sv[1], w0[1], acc)
                        acc = fma32(sv[2], w1[0], acc)
                        acc = fma32(sv[3], w1[1], acc)
                        acc = fma32(sv[4], w2[0], acc)
                        acc = fma32(sv[5], w2[1], acc)
                        acc = fma32(sv[6], w3[0], acc)
                        acc = fma32(sv[7], w3[1], acc)
                        c += BLOCK_T
                    lanes[lane] = acc
                red[warp] = warp_tree(lanes)[0]
            s = np.float32(0.0)
            for w in range(NWARPS):
                s = add32(s, red[w])
            dots[j, h] = s

    # — the SoS blocks (bid M*H .. M*H+H-1) —
    for h in range(H):
        ph = np.float32(post_prev_f32[h]) if fold else np.float32(0.0)
        red = [np.float32(0.0)] * NWARPS
        for warp in range(NWARPS):
            lanes = np.zeros(32, np.float32)
            for lane in range(32):
                tid = warp * 32 + lane
                a = np.float32(0.0)
                c = tid
                while c < D // 4:
                    s = streams[h * D + 4 * c: h * D + 4 * c + 4].copy()
                    if fold:
                        yv = np.asarray(
                            y_prev_f32[4 * c: 4 * c + 4], np.float32)
                        for q in range(4):
                            s[q] = fma32(ph, yv[q], s[q])
                    # the nested form: innermost first → per-float4 order
                    # w, z, y, x
                    a = fma32(s[3], s[3], a)
                    a = fma32(s[2], s[2], a)
                    a = fma32(s[1], s[1], a)
                    a = fma32(s[0], s[0], a)
                    c += BLOCK_T
                lanes[lane] = a
            red[warp] = warp_tree(lanes)[0]
        s = np.float32(0.0)
        for w in range(NWARPS):
            s = add32(s, red[w])
        dots[M, h] = s
    return dots


def _finalize_warp_g(upt, h, c, t_s, lr2):
    """One finalize warp's g accumulation + tree: lane k = lane, lane+32 …
    over the lr2 rank pairs; nested fmaf pairs per component; the 4
    shfl_down trees; returns the lane-0 (gx, gy, gz, gw)."""
    gx = np.zeros(32, np.float32)
    gy = np.zeros(32, np.float32)
    gz = np.zeros(32, np.float32)
    gw = np.zeros(32, np.float32)
    for lane in range(32):
        k = lane
        while k < lr2:
            row0 = upt[h, c, 2 * k]
            row1 = upt[h, c, 2 * k + 1]
            a0 = half_up(row0[0:2])
            a1 = half_up(row0[2:4])
            b0 = half_up(row1[0:2])
            b1 = half_up(row1[2:4])
            t0v = np.float32(t_s[2 * k])
            t1v = np.float32(t_s[2 * k + 1])
            gx[lane] = fma32(t0v, a0[0], fma32(t1v, b0[0], gx[lane]))
            gy[lane] = fma32(t0v, a0[1], fma32(t1v, b0[1], gy[lane]))
            gz[lane] = fma32(t0v, a1[0], fma32(t1v, b1[0], gz[lane]))
            gw[lane] = fma32(t0v, a1[1], fma32(t1v, b1[1], gw[lane]))
            k += 32
    return (warp_tree(gx)[0], warp_tree(gy)[0], warp_tree(gz)[0],
            warp_tree(gw)[0])


def hc_mix(streams_f32, fn_f16, upt_f16, w_h, y_prev_f32, post_prev_f32,
           H, D, LR, rms_eps, post_present, fold):
    """The full gr_mix decode pair at R = 1. Returns (dots, post, mixed,
    streams_new): dots (M+1, H) f32, post (H) f32 or None, mixed (D)
    fp16-valued f32, streams_new the in-place fold write-back."""
    M = LR + (H if post_present else 0)
    dots = hc_dots(streams_f32, fn_f16, w_h, y_prev_f32, post_prev_f32,
                   H, D, M, fold)
    upt = np.asarray(upt_f16, np.float16).reshape(H, D // 4, LR, 4)
    wn = np.asarray(w_h, np.float16)
    streams = np.asarray(streams_f32, np.float32)
    lr2 = LR // 2
    D4 = D // 4
    mixed = np.zeros(D, np.float32)
    post_out = np.zeros(H, np.float32) if post_present else None
    streams_new = streams.copy()
    inv_h = np.float32(1.0 / np.float32(H))

    for c in range(D4):
        # rmr_s per block (tid < R*H; replicated per block in the grid)
        rmr = np.zeros(H, np.float32)
        for h in range(H):
            q = (np.float32(dots[M, h]) / np.float32(D)).astype(np.float32)
            rmr[h] = rsqrtf_emu(add32(q, np.float32(rms_eps)))

        # t_s (the (R, LR) shared table; per-block elementwise map)
        t_s = np.zeros(LR, np.float32)
        for i in range(LR):
            d4 = dots[i]
            rm = rmr
            t3 = mul32(np.float32(rm[3]), np.float32(d4[3]))
            t2 = fma32(np.float32(rm[2]), np.float32(d4[2]), t3)
            t1 = fma32(np.float32(rm[1]), np.float32(d4[1]), t2)
            t0 = fma32(np.float32(rm[0]), np.float32(d4[0]), t1)
            v = mul32(t0, inv_h)
            t_s[i] = mul32(v, sigmoid_f(v))

        # post arm (c == 0 only): v over the INJECT dots rows LR..LR+H-1
        if post_present and c == 0:
            for h in range(H):
                d4 = dots[LR + h]
                rm = rmr
                t3 = mul32(np.float32(rm[3]), np.float32(d4[3]))
                t2 = fma32(np.float32(rm[2]), np.float32(d4[2]), t3)
                t1 = fma32(np.float32(rm[1]), np.float32(d4[1]), t2)
                t0 = fma32(np.float32(rm[0]), np.float32(d4[0]), t1)
                v = mul32(t0, inv_h)
                post_out[h] = mul32(np.float32(2.0), sigmoid_f(v))

        # the per-warp g + sh_o + the fold write-back (the fold writes per
        # warp h independently — no cross-warp hazard at R=1 lanes)
        sh_o = []
        for h in range(H):
            gx, gy, gz, gw = _finalize_warp_g(upt, h, c, t_s, lr2)
            sv = streams[h * D + 4 * c: h * D + 4 * c + 4].copy()
            if fold:
                ph = np.float32(post_prev_f32[h])
                yv = np.asarray(y_prev_f32[4 * c: 4 * c + 4], np.float32)
                for q in range(4):
                    sv[q] = fma32(ph, yv[q], sv[q])
                    streams_new[h * D + 4 * c + q] = sv[q]
            coef = mul32(rmr[h], inv_h)
            wk = half_up(wn[h * D + 4 * c: h * D + 4 * c + 4])
            # sigmoidf_(g) * coef * w * sv — left-to-right muls
            ox = mul32(mul32(mul32(sigmoid_f(gx), coef), np.float32(wk[0])),
                       np.float32(sv[0]))
            oy = mul32(mul32(mul32(sigmoid_f(gy), coef), np.float32(wk[1])),
                       np.float32(sv[1]))
            oz = mul32(mul32(mul32(sigmoid_f(gz), coef), np.float32(wk[2])),
                       np.float32(sv[2]))
            ow = mul32(mul32(mul32(sigmoid_f(gw), coef), np.float32(wk[3])),
                       np.float32(sv[3]))
            sh_o.append(np.array([ox, oy, oz, ow], np.float32))
        # the cross-h fold + HALF_OUT fp16 RN
        o = sh_o[0].copy()
        for hh in range(1, H):
            o = o + sh_o[hh]
        for q in range(4):
            mixed[4 * c + q] = np.float32(np.float16(np.float32(o[q])))

    return dots, (post_out if post_present else None), mixed, streams_new


def hc_apply_immediate(streams_f32, y_prev_f32, post_f32, H, D):
    """hc_apply_kernel<H=4, float, HAS_COMB=false, XW=false> (hc_mix.cu:
    1725-1741): o = post*y (plain MUL), o += x (plain ADD) — NOT an fma;
    the flush-site spelling the deferred fold's fmaf deliberately differs
    from."""
    streams = np.asarray(streams_f32, np.float32)
    y = np.asarray(y_prev_f32, np.float32)
    post = np.asarray(post_f32, np.float32)
    out = streams.copy()
    for h in range(H):
        for i in range(D):
            o = mul32(np.float32(post[h]), np.float32(y[i]))
            out[h * D + i] = add32(o, np.float32(streams[h * D + i]))
    return out


def _rand_f32(rng, n, scale=1.0):
    return (rng.standard_normal(n) * scale).astype(np.float32)


def _rand_f16(rng, n, scale=1.0):
    return (rng.standard_normal(n) * scale).astype(np.float16)


def gen_fixture(out_dir):
    """Two fixtures: hc_site (the real site-form shapes H=4 D=2048 LR=256
    M=260, fold posture) and hc_final (the combine-less final mixer: no
    inject, post None, M=256, the DEC posture — no pending)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H, D, LR = 4, 2048, 256

    # --- hc_site (fold arm) ---
    rng = np.random.default_rng(20270104)
    streams = _rand_f32(rng, H * D, 0.8)
    y_prev = _rand_f32(rng, D, 0.5)
    post_prev = _rand_f32(rng, H, 0.9)
    norm_raw = _rand_f32(rng, H * D, 0.05)
    down = _rand_f16(rng, LR * H * D, 0.03)
    inject = _rand_f16(rng, H * H * D, 0.05)
    up = _rand_f16(rng, H * D * LR, 0.05)
    w_h = hc_w_h(norm_raw)
    fn = np.concatenate([down.reshape(LR, H * D), inject.reshape(H, H * D)],
                        axis=0).reshape(-1)
    upt = repack_upt(up, H, D, LR)
    dots, post, mixed, streams_new = hc_mix(
        streams, fn, upt.reshape(-1), w_h, y_prev, post_prev, H, D, LR,
        1e-6, True, True)
    base = out_dir / "vendor_t12_hc_site"
    base.with_suffix(".streams.f32.bin").write_bytes(
        streams.astype("<f4").tobytes())
    base.with_suffix(".y_prev.f32.bin").write_bytes(
        y_prev.astype("<f4").tobytes())
    base.with_suffix(".post_prev.f32.bin").write_bytes(
        post_prev.astype("<f4").tobytes())
    base.with_suffix(".norm_raw.f32.bin").write_bytes(
        norm_raw.astype("<f4").tobytes())
    base.with_suffix(".fn.f32of16.bin").write_bytes(
        fn.astype("<f2").tobytes())
    base.with_suffix(".upt.f32of16.bin").write_bytes(
        upt.astype("<f2").tobytes())
    base.with_suffix(".dots.f32.bin").write_bytes(
        dots.astype("<f4").tobytes())
    base.with_suffix(".post.f32.bin").write_bytes(
        post.astype("<f4").tobytes())
    base.with_suffix(".mixed.f32of16.bin").write_bytes(
        mixed.astype("<f4").tobytes())
    base.with_suffix(".streams_new.f32.bin").write_bytes(
        streams_new.astype("<f4").tobytes())
    json.dump({"H": H, "D": D, "LR": LR, "M": LR + H, "post": True,
               "fold": True, "rms_eps": 1e-6, "seed": 20270104},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture hc_site: H={H} D={D} LR={LR} M={LR + H} fold "
          f"-> {base}_*")

    # --- hc_final (DEC arm, no inject/post) ---
    rng = np.random.default_rng(20270105)
    streams = _rand_f32(rng, H * D, 0.8)
    down = _rand_f16(rng, LR * H * D, 0.03)
    up = _rand_f16(rng, H * D * LR, 0.05)
    norm_raw = _rand_f32(rng, H * D, 0.05)
    w_h = hc_w_h(norm_raw)
    upt = repack_upt(up, H, D, LR)
    dots, post, mixed, streams_new = hc_mix(
        streams, down.reshape(-1), upt.reshape(-1), w_h,
        np.zeros(D, np.float32), np.zeros(H, np.float32), H, D, LR,
        1e-6, False, False)
    base = out_dir / "vendor_t12_hc_final"
    base.with_suffix(".streams.f32.bin").write_bytes(
        streams.astype("<f4").tobytes())
    base.with_suffix(".norm_raw.f32.bin").write_bytes(
        norm_raw.astype("<f4").tobytes())
    base.with_suffix(".fn.f32of16.bin").write_bytes(
        down.astype("<f2").tobytes())
    base.with_suffix(".upt.f32of16.bin").write_bytes(
        upt.astype("<f2").tobytes())
    base.with_suffix(".dots.f32.bin").write_bytes(
        dots.astype("<f4").tobytes())
    base.with_suffix(".mixed.f32of16.bin").write_bytes(
        mixed.astype("<f4").tobytes())
    json.dump({"H": H, "D": D, "LR": LR, "M": LR, "post": False,
               "fold": False, "rms_eps": 1e-6, "seed": 20270105},
              open(base.with_suffix(".meta.json"), "w"), indent=1)
    print(f"fixture hc_final: H={H} D={D} LR={LR} M={LR} dec -> {base}_*")


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "--fixture":
        gen_fixture(Path(sys.argv[2]))
        return 0
    print("usage: i1305_t12_numpy.py --fixture <out-dir>")
    return 1


if __name__ == "__main__":
    sys.exit(main())
