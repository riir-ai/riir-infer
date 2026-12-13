//! Plan 643 B1 stage-4 — the vendor-faithful T12 (the gated-residual hc
//! decode mix) CPU transcription for the qwen4-moe path.
//!
//! Transcription authority: `.raw/exl3-history` @ `896a4f12` (v1.7.2)
//! `hc_mix.cu` (`gr_dots_decode_kernel<4, 64, 5, 1, false, FOLD, float>` +
//! its SoS blocks, `gr_finalize_decode_kernel<4, 5, 1, HALF_OUT=true,
//! FOLD, float>`, and the immediate `hc_apply_kernel` flush form),
//! validated BYTE-EXACT against the numpy oracle
//! `scripts/i1305_t12_numpy.py`. Same posture as stages 1–4: OFFLINE
//! parity lane, `qwen4_moe`-gated, armed by the same promote-only env
//! `RIIR_QWEN4_VENDOR_NUMERICS=1`; unset = the f32 reference,
//! byte-identical boots (the env-switch law).
//!
//! **Premise correction this stage lands over the stage-4 census finding:**
//! the stage-4 session recorded the dispatched twin as the MMA DECODE
//! VARIANT ("R=4 >= gr_decode_mma_min_r=2"). REFUTED by the lane's own
//! executed 4090-posture verification — bench 1333 (A4): the oracle decode
//! capture is plain bsz=1 autoregressive decode, R = b·s = 1 at every hc
//! site, and the MMA gate `R >= gr_decode_mma_min_r` (min_r = 2 on
//! sm_80–89, hc_mix.cu:2315) DECLINES at R=1; bench 1333 states it
//! outright ("the MMA gate which is R-gated off at R=1"). The dispatched
//! twin at the oracle decode is the PLAIN decode arm — the exact kernels
//! the census §2 T12 row described. The R=4 reading conflated hc_mult = 4
//! (H, a compile-time template constant, TORCH_CHECK "H = 4 only") with
//! R. The MMA variant is the R >= 2 twin (MTP drafts / batched decode); no
//! m16n8k16 tile emulation is owed by T12. It is recorded here so a future
//! MTP/batched lane (which would run R >= 2 on the vendor) knows the MMA
//! transcription is ITS premise, with the A/B fragment maps at
//! hc_mix.cu:1402-1505 + :1513-1675.
//!
//! Premise pins (Qwen4-35B decode, grep-armed in
//! `tests/i1305_vendor_hc_gates.rs`):
//! * H = 4 (`hc_count`), D = 2048, LR = rank = 256; the per-layer sites
//!   are `use_combine = True` (the constructor default — qwen4_exp.py's
//!   `_hc` passes no override) → post present, M = LR + H = 260, fn =
//!   cat(down, inject); the final mixer is `use_combine = False` (explicit)
//!   → post None, M = LR = 256. dots workspace (R, M + 1, H); HALF_OUT
//!   (mixed half); y_prev float (block outputs fp32), post_prev float.
//! * fast (smem (R·LR + R·4)·4 = 1040 B ≤ 48 K; LR even), fold_fast = the
//!   deferred apply pending — every mix whose linked predecessor applied.
//!   The DEC arm (no pending) serves the pre-folded-streams posture
//!   bit-identically: the fold is the same per-element `fmaf(ph, y, s)` on
//!   the same values (the A3 bit-invariance law — hc_mix.cu:437's
//!   `apply_` spelling and :1199-1218's fold consume bit-identical
//!   streams), so one inline fold before the mix reproduces both.
//! * The immediate `hc_apply` flush form is a plain MUL then ADD —
//!   deliberately NOT the fold's fma (hc_mix.cu:1725-1741); it serves the
//!   flush boundaries (the PLE chain break) and is transcribed as
//!   [`vendor_hc_apply_into`].
//!
//! Numerics (hc_mix.cu; the SFU class rides the T5/T8/T9/T10 disclosure —
//! issue 1326's booking): `__expf`/`rsqrtf` no public bit-exact spec — the
//! correctly-rounded candidates (the T5-pinned `expf_fast` spelling; the
//! T9-pinned single-reciprocal `rsqrtf_emu`). Plain `/` and `sigmoidf_`'s
//! divide: the correctly-rounded divide is the literal emulation spelling
//! (the T8/T10 precedent); the fast-math div.approx question rides the
//! same booking. mixed out is fp16 RN — it absorbs the residual in the
//! overwhelming majority of values; dots and post are fp32 intermediates
//! consumed internally by the same mix.
//!
//! * dots (the (j, h) blocks): 64 threads (2 warps), per thread c = tid,
//!   tid+64, … over D/8 fn chunks (UNROLL 5 is load depth only — the
//!   per-thread accumulation sequence is ascending c); fn/w upconverted
//!   fp16→f32 EXACT; the folded stream `__fmul_rn(s, wn)` (protected from
//!   fma contraction); 8 `fmaf` in memory order; the warp `__shfl_down`
//!   16..1 tree; the cross-warp fold `sum = 0; += red[0]; += red[1]`.
//! * SoS (the M·H.. blocks): nested `fmaf` — the per-float4 order is
//!   w, z, y, x (innermost first); the same warp tree + cross-warp fold;
//!   lands dots[M][h].
//! * finalize (4 warps, one column quad per block, grid D/4; EVERY block
//!   recomputes rmr_s + t_s): rmr = rsqrtf(dots[M][h]/D + eps); t_s[i] =
//!   v·sigmoidf_(v), v = fmaf(rm0,d0, fmaf(rm1,d1, fmaf(rm2,d2, rm3·d3)))
//!   ·inv_h (the nested chain accumulates h = 3,2,1,0); the post arm
//!   (c == 0): post[h] = 2·sigmoidf_(v) over the inject dots rows
//!   LR..LR+H-1; the g accumulation per warp over lane+32k rank pairs,
//!   nested fmaf pairs, 4 shfl_down trees; sh_o = sigmoidf_(g)·coef·w·sv
//!   LEFT-TO-RIGHT muls (coef = rmr·inv_h); the cross-h fold
//!   o = sh_o[0]+…+sh_o[H-1]; HALF_OUT → fp16 RN per element (mixed).
//! * `sigmoidf_(x) = 1/(1 + __expf(-x))` (hc_mix.cu:43-47).

// Transcription loops keep the CUDA loop shape (the documented divergence
// class); the anchor-pinned literal spellings keep full precision.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::excessive_precision)]

use half::f16;

// ---------------------------------------------------------------- tables

/// The site's vendor-side half tables (`GatedResidual._prepare`'s decode
/// kernel feeds): `w_h` (H·D) — the +1-folded norm weight,
/// `half(f32(raw) + 1.0)`; `fn_h` (M, H·D) — cat(down, inject) in the
/// checkpoint orientation converted to half; `upt` (H, D/4, LR, 4) — the
/// up table repacked lane-contiguous (`upx[h][q][r][j] =
/// up[h·D + q·4 + j][r]`).
pub struct VendorHc {
    pub w_h: Vec<f16>,
    pub fn_h: Vec<f16>,
    pub upt: Vec<f16>,
    /// rank (LR).
    pub rank: usize,
    /// hc rows appended after the rank fn rows (0 = the combine-less
    /// final mixer).
    pub inject_rows: usize,
}

impl VendorHc {
    /// Build from the loader's f32 reads. The f32 reads are exact
    /// widenings of the on-disk tensors, so the f32→f16 narrowing here is
    /// the same single rounding torch's `.half()`/`copy_` does at
    /// `_prepare` (hyperconnections.py).
    pub fn from_parts(
        norm_raw_f32: &[f32],
        down_f32: &[f32],
        up_f32: &[f32],
        inject_f32: Option<&[f32]>,
        hidden: usize,
        hc_mult: usize,
    ) -> Self {
        let hd = hidden * hc_mult;
        let rank = down_f32.len() / hd;
        debug_assert_eq!(down_f32.len(), rank * hd);
        debug_assert_eq!(up_f32.len(), hd * rank);
        let inject_rows = inject_f32.map(|w| w.len() / hd).unwrap_or(0);
        let w_h = norm_raw_f32
            .iter()
            .map(|&v| f16::from_f32(v + 1.0))
            .collect();
        let mut fn_h = Vec::with_capacity((rank + inject_rows) * hd);
        fn_h.extend(down_f32.iter().map(|&v| f16::from_f32(v)));
        if let Some(w) = inject_f32 {
            fn_h.extend(w.iter().map(|&v| f16::from_f32(v)));
        }
        // the repack: upt[(h·D4 + q)·LR·4 + r·4 + j] = up[(h·D + q·4 + j)·rank + r]
        let d4 = hidden / 4;
        let mut upt = vec![f16::from_f32(0.0); hc_mult * d4 * rank * 4];
        for h in 0..hc_mult {
            for q in 0..d4 {
                for j in 0..4 {
                    let src = &up_f32[(h * hidden + q * 4 + j) * rank
                        ..(h * hidden + q * 4 + j + 1) * rank];
                    for (r, &v) in src.iter().enumerate() {
                        upt[(h * d4 + q) * rank * 4 + r * 4 + j] =
                            f16::from_f32(v);
                    }
                }
            }
        }
        Self {
            w_h,
            fn_h,
            upt,
            rank,
            inject_rows,
        }
    }

    /// `fn` rows in use: LR (+ H with the post arm).
    pub fn fn_rows(&self, post_present: bool) -> usize {
        self.rank + if post_present { self.inject_rows } else { 0 }
    }
}

// ---------------------------------------------------------------- helpers

/// `__expf`'s exact-emulation candidate — the T5-pinned spelling
/// (RN f32 mul by log2(e), then the correctly-rounded 2^).
fn expf_fast(x: f32) -> f32 {
    #[allow(clippy::excessive_precision, clippy::approx_constant)]
    const L2E: f32 = 1.442_695_040_888_963_4; // CUDART_L2E_F
    let t = x * L2E;
    f64::exp2(f64::from(t)) as f32
}

/// `rsqrtf` — the single-reciprocal CR candidate (the T9 pinned form: one
/// f32 CR reciprocal of the f32 CR sqrt).
fn rsqrtf_emu(x: f32) -> f32 {
    1.0f32 / x.sqrt()
}

/// `sigmoidf_` (hc_mix.cu:43-47): `1.0f / (1.0f + __expf(-x))` — the
/// correctly-rounded divide is the literal emulation spelling (the
/// T8/T10 precedent); the fast-math div.approx question rides the
/// issue-1326 disclosure.
#[inline]
fn sigmoidf_(x: f32) -> f32 {
    let e = expf_fast(-x);
    (1.0f64 / (1.0f64 + f64::from(e))) as f32
}

/// `__shfl_down_sync(full, v, off)` 16..1 over 32 lanes: lane l reads
/// lane l+o when l+o < 32 else its own value (the PTX out-of-range rule).
/// Returns the lane vector after the tree (lane 0 is the warp partial).
#[inline]
fn warp_tree(mut v: [f32; 32]) -> [f32; 32] {
    for o in [16usize, 8, 4, 2, 1] {
        let old = v;
        for l in 0..32 {
            let src = if l + o < 32 { old[l + o] } else { old[l] };
            v[l] = old[l] + src;
        }
    }
    v
}

// ------------------------------------------------------------------ dots

/// `gr_dots_decode_kernel<4, 64, 5, 1, false, FOLD, float>` (hc_mix.cu:
/// 673-864) at R = 1 on PRE-FOLDED streams: the M·H (fn-row, h) dot blocks
/// and the H SoS blocks → `dots` ((M+1)·H). The no-fold posture is the
/// bit-identical stand-in for the kernel's in-register fold (the A3
/// bit-invariance law) — the caller folds the streams inline first.
pub fn vendor_hc_dots_into(
    dots: &mut [f32],
    streams: &[f32],
    hc: &VendorHc,
    m: usize,
    d: usize,
    h: usize,
) {
    debug_assert_eq!(dots.len(), (m + 1) * h);
    let d8 = d / 8;
    let nwarp: usize = 2; // BLOCK_T 64
    let block_t: usize = 64;
    let hd = h * d;
    let w_h = &hc.w_h;

    // — the (j, h) dot blocks —
    for j in 0..m {
        for hh in 0..h {
            let mut red = [0.0f32; 2];
            for warp in 0..nwarp {
                let mut lanes = [0.0f32; 32];
                for lane in 0..32 {
                    let tid = warp * 32 + lane;
                    let mut acc = 0.0f32;
                    let mut c = tid;
                    while c < d8 {
                        let base = j * hd + hh * d + 8 * c;
                        let w0 = [f32::from(hc.fn_h[base]),
                                  f32::from(hc.fn_h[base + 1])];
                        let w1 = [f32::from(hc.fn_h[base + 2]),
                                  f32::from(hc.fn_h[base + 3])];
                        let w2 = [f32::from(hc.fn_h[base + 4]),
                                  f32::from(hc.fn_h[base + 5])];
                        let w3 = [f32::from(hc.fn_h[base + 6]),
                                  f32::from(hc.fn_h[base + 7])];
                        let wnb = hh * d + 8 * c;
                        // __fmul_rn per element (the protected mul)
                        let s: Vec<f32> = (0..8)
                            .map(|q| {
                                streams[hh * d + 8 * c + q]
                                    * f32::from(w_h[wnb + q])
                            })
                            .collect();
                        // 8 fmaf in memory order
                        acc = s[0].mul_add(w0[0], acc);
                        acc = s[1].mul_add(w0[1], acc);
                        acc = s[2].mul_add(w1[0], acc);
                        acc = s[3].mul_add(w1[1], acc);
                        acc = s[4].mul_add(w2[0], acc);
                        acc = s[5].mul_add(w2[1], acc);
                        acc = s[6].mul_add(w3[0], acc);
                        acc = s[7].mul_add(w3[1], acc);
                        c += block_t;
                    }
                    lanes[lane] = acc;
                }
                red[warp] = warp_tree(lanes)[0];
            }
            // the consumer fold: sum = 0; += red[0]; += red[1]
            let mut sum = 0.0f32;
            for w in 0..nwarp {
                sum += red[w];
            }
            dots[j * h + hh] = sum;
        }
    }

    // — the SoS blocks —
    for hh in 0..h {
        let mut red = [0.0f32; 2];
        for warp in 0..nwarp {
            let mut lanes = [0.0f32; 32];
            for lane in 0..32 {
                let tid = warp * 32 + lane;
                let mut a = 0.0f32;
                let mut c = tid;
                while c < d / 4 {
                    // nested fmaf: innermost first → per-float4 order
                    // w, z, y, x
                    let base = hh * d + 4 * c;
                    a = streams[base + 3].mul_add(streams[base + 3], a);
                    a = streams[base + 2].mul_add(streams[base + 2], a);
                    a = streams[base + 1].mul_add(streams[base + 1], a);
                    a = streams[base].mul_add(streams[base], a);
                    c += block_t;
                }
                lanes[lane] = a;
            }
            red[warp] = warp_tree(lanes)[0];
        }
        let mut sum = 0.0f32;
        for w in 0..nwarp {
            sum += red[w];
        }
        dots[m * h + hh] = sum;
    }
}

// -------------------------------------------------------------- finalize

/// One finalize warp's g accumulation + the 4 shfl_down trees (lane 0's
/// values returned).
fn finalize_warp_g(
    upt: &[f16],
    h: usize,
    c: usize,
    t_s: &[f32],
    d4: usize,
    lr2: usize,
) -> (f32, f32, f32, f32) {
    let mut gx = [0.0f32; 32];
    let mut gy = [0.0f32; 32];
    let mut gz = [0.0f32; 32];
    let mut gw = [0.0f32; 32];
    let ubase = (h * d4 + c) * lr2 * 8;
    for lane in 0..32usize {
        let mut k = lane;
        while k < lr2 {
            // int4 k = halves [8k..8k+8) of the (LR, 4) block = rows 2k, 2k+1
            let o = ubase + 8 * k;
            let a0 = [f32::from(upt[o]), f32::from(upt[o + 1])];
            let a1 = [f32::from(upt[o + 2]), f32::from(upt[o + 3])];
            let b0 = [f32::from(upt[o + 4]), f32::from(upt[o + 5])];
            let b1 = [f32::from(upt[o + 6]), f32::from(upt[o + 7])];
            let t0 = t_s[2 * k];
            let t1 = t_s[2 * k + 1];
            gx[lane] = t0.mul_add(a0[0], t1.mul_add(b0[0], gx[lane]));
            gy[lane] = t0.mul_add(a0[1], t1.mul_add(b0[1], gy[lane]));
            gz[lane] = t0.mul_add(a1[0], t1.mul_add(b1[0], gz[lane]));
            gw[lane] = t0.mul_add(a1[1], t1.mul_add(b1[1], gw[lane]));
            k += 32;
        }
    }
    (
        warp_tree(gx)[0],
        warp_tree(gy)[0],
        warp_tree(gz)[0],
        warp_tree(gw)[0],
    )
}

/// `gr_finalize_decode_kernel<4, 5, 1, HALF_OUT=true, FOLD, float>`
/// (hc_mix.cu:1067-1250) at R = 1 on PRE-FOLDED streams: one column quad
/// per block (grid D/4; every block recomputes rmr_s + t_s exactly as the
/// grid does — the transcription replays the same per-block math over all
/// blocks). mixed receives the fp16-valued f32 (the HALF_OUT fp16 RN
/// widened — consumers see the vendor's fp16 static exactly); post (the
/// site form) receives `2·sigmoidf_(v)` over the inject dots. The
/// kernel's in-place fold write-back is the caller's own inline fold (the
/// A3 law) — this transcription neither folds nor writes streams.
#[allow(clippy::too_many_arguments)]
pub fn vendor_hc_finalize_into(
    mixed: &mut [f32],
    mut post: Option<&mut [f32]>,
    streams: &[f32],
    dots: &[f32],
    hc: &VendorHc,
    d: usize,
    h: usize,
    rms_eps: f32,
    post_present: bool,
) {
    let lr = hc.rank;
    let m = lr + if post_present { h } else { 0 };
    let lr2 = lr / 2;
    let d4 = d / 4;
    let inv_h = 1.0f32 / (h as f32);
    let w_h = &hc.w_h;

    for c in 0..d4 {
        // rmr_s (tid < R·H; replicated per block)
        let mut rmr = [0.0f32; 4];
        for hh in 0..h {
            let sos = dots[m * h + hh];
            let q = sos / (d as f32);
            rmr[hh] = rsqrtf_emu(q + rms_eps);
        }

        // t_s: v = fmaf(rm0,d0, fmaf(rm1,d1, fmaf(rm2,d2, rm3·d3))) · inv_h
        let mut t_s = vec![0.0f32; lr];
        for i in 0..lr {
            let d0 = dots[i * h];
            let d1 = dots[i * h + 1];
            let d2 = dots[i * h + 2];
            let d3 = dots[i * h + 3];
            let t3 = rmr[3] * d3; // the plain mul (the nested chain's seed)
            let t2 = rmr[2].mul_add(d2, t3);
            let t1 = rmr[1].mul_add(d1, t2);
            let t0 = rmr[0].mul_add(d0, t1);
            let v = t0 * inv_h;
            t_s[i] = v * sigmoidf_(v);
        }

        // the post arm (c == 0 only): v over the inject dots rows
        // LR..LR+H-1
        if post_present && c == 0 {
            let post = post.as_deref_mut().unwrap();
            for hh in 0..h {
                let d0 = dots[(lr + hh) * h];
                let d1 = dots[(lr + hh) * h + 1];
                let d2 = dots[(lr + hh) * h + 2];
                let d3 = dots[(lr + hh) * h + 3];
                let t3 = rmr[3] * d3;
                let t2 = rmr[2].mul_add(d2, t3);
                let t1 = rmr[1].mul_add(d1, t2);
                let t0 = rmr[0].mul_add(d0, t1);
                let v = t0 * inv_h;
                post[hh] = 2.0f32 * sigmoidf_(v);
            }
        }

        // the per-warp g + sh_o (the fold is the caller's inline apply —
        // the pre-folded streams ARE the kernel's folded sv values)
        let mut sh_o = [[0.0f32; 4]; 4];
        for hh in 0..h {
            let (gx, gy, gz, gw) =
                finalize_warp_g(&hc.upt, hh, c, &t_s, d4, lr2);
            let sv = [
                streams[hh * d + 4 * c],
                streams[hh * d + 4 * c + 1],
                streams[hh * d + 4 * c + 2],
                streams[hh * d + 4 * c + 3],
            ];
            let coef = rmr[hh] * inv_h;
            let wb = hh * d + 4 * c;
            let wk = [
                f32::from(w_h[wb]),
                f32::from(w_h[wb + 1]),
                f32::from(w_h[wb + 2]),
                f32::from(w_h[wb + 3]),
            ];
            // sigmoidf_(g) * coef * w * sv — left-to-right muls
            sh_o[hh] = [
                sigmoidf_(gx) * coef * wk[0] * sv[0],
                sigmoidf_(gy) * coef * wk[1] * sv[1],
                sigmoidf_(gz) * coef * wk[2] * sv[2],
                sigmoidf_(gw) * coef * wk[3] * sv[3],
            ];
        }
        // the cross-h fold + HALF_OUT fp16 RN per element
        let mut o = sh_o[0];
        for hh in 1..h {
            o[0] += sh_o[hh][0];
            o[1] += sh_o[hh][1];
            o[2] += sh_o[hh][2];
            o[3] += sh_o[hh][3];
        }
        for q in 0..4 {
            mixed[4 * c + q] = f32::from(f16::from_f32(o[q]));
        }
    }
}

// ------------------------------------------------------------- full mix

/// The full decode mix at R = 1 (`gr_mix`'s fast plain arm): the dots pair
/// then the finalize. `streams` are the PRE-FOLDED values (the caller applies
/// the deferred residual inline first — the A3 bit-invariance law makes
/// this no-fold arm over pre-folded streams bit-identical to the kernel's
/// FOLD arm over pre-update streams). `mixed` (len D) receives the
/// fp16-valued f32; `post` (the site form) receives the injection gates;
/// `dots_scratch` (len (M+1)·H) is the workspace the kernel owns.
#[allow(clippy::too_many_arguments)]
pub fn vendor_hc_mix_into(
    mixed: &mut [f32],
    post: Option<&mut [f32]>,
    streams: &[f32],
    dots_scratch: &mut [f32],
    hc: &VendorHc,
    hidden: usize,
    hc_mult: usize,
    rms_eps: f32,
    post_present: bool,
) {
    let m = hc.fn_rows(post_present);
    debug_assert_eq!(dots_scratch.len(), (m + 1) * hc_mult);
    vendor_hc_dots_into(dots_scratch, streams, hc, m, hidden, hc_mult);
    vendor_hc_finalize_into(
        mixed,
        post,
        streams,
        dots_scratch,
        hc,
        hidden,
        hc_mult,
        rms_eps,
        post_present,
    );
}

// ------------------------------------------------- the immediate hc_apply

/// `hc_apply_kernel<4, float, HAS_COMB=false, XW=false>` (hc_mix.cu:
/// 1725-1741) — the flush form: `o = post·y` (plain MUL), `o += x` (plain
/// ADD). Deliberately NOT the fold's fma: the two spellings are not
/// bit-identical to each other, and the flush boundary (the PLE chain
/// break) runs THIS one on the vendor.
pub fn vendor_hc_apply_into(
    streams: &mut [f32],
    y: &[f32],
    post: &[f32],
    hidden: usize,
    hc_mult: usize,
) {
    for h in 0..hc_mult {
        let ph = post[h];
        for i in 0..hidden {
            let idx = h * hidden + i;
            let o = ph * y[i]; // the plain MUL
            streams[idx] += o; // the plain ADD
        }
    }
}
