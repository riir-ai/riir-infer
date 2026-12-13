//! Plan 643 B1 stage-4 — the vendor-faithful T11 (the shared expert's fp16
//! SiLU-mul) and T13 (the router) CPU transcriptions for the qwen4-moe path.
//!
//! Transcription authority: `.raw/exl3-history` @ `896a4f12` (v1.7.2)
//! `activation_kernels.cuh` + `activation.cu` (T11), `routing.cu` (T13),
//! validated BYTE-EXACT against the numpy oracle
//! `scripts/i1305_stage4_numpy.py`. Same posture as stages 1–3: OFFLINE
//! parity lane, `qwen4_moe`-gated, armed by the same promote-only env
//! `RIIR_QWEN4_VENDOR_NUMERICS=1`; unset = the f32 reference,
//! byte-identical boots (the env-switch law).
//!
//! Premise findings this stage lands over the census rows:
//! * **T11** dispatches for the SHARED expert's activation (the coop kernel
//!   merges the shared DOWN output — `add_sigmoid_gate_proj`; the shared
//!   gate/up mgemm + T11 + shared down run the standard BC_GatedMLP path
//!   beside it). `act_limit = 0` (Qwen4 never passes one — the clamp arm is
//!   dead); the fp16 chain is `_silu(half2)` then `__hmul2(x2, y2)`: neg →
//!   `h2exp` → `__hadd2(1, e)` → `h2rcp` → `__hmul2(x, r)` → `__hmul2(·, y)`,
//!   every op fp16 RN. `h2exp`/`h2rcp` are the CUDA fp16 approx intrinsics
//!   (no public bit-exact spec — the SFU class); the transcription uses the
//!   correctly-rounded emulations (f64 exp / f64 reciprocal, RN to fp16),
//!   absorbed by the fp16 grid in the overwhelming majority of values; the
//!   add/mul are EXACT fp16 RN ops (the half crate's f32-bridge arithmetic).
//! * **T13** is `routing_proj_f32` (the fp32 gemv over fp16 operands —
//!   Qwen4 pins `router_dtype = torch.float` and 512 experts make the
//!   fp16-logit selection too coarse, qwen4_exp.py:292-294) +
//!   `routing_std_topk_kernel<float>`: max via the warp shfl_down fmax tree
//!   (+ the fixed cross-warp max_red fold), top-k by the retire-winner scan
//!   (`warp_topk_shared`: per-lane best over its candidates, the warp best
//!   via the monotonic-unsigned encode + lowest-tied-lane fetch — ties
//!   retire LOWEST INDEX), softmax over the K selected in fp32 with
//!   `exp_det` (the deterministic polynomial: clamp ±[87, 88], n = rint(x·
//!   log2e), the 6-FMA minimax poly on r = x − n·ln2, `+1.0`, then the
//!   exponent scale via the int add — NO SFU), `+ 1e-20` folded into the
//!   denominator, weights `__float2half_rn`. `per_expert_scale` and
//!   `bias` are ABSENT on Qwen4 (no key passed — both kernel arms dead).
//!   The projection: R=1, vec16 (k 2048 % 8 == 0, aligned) → the rows
//!   kernel RB=1/VEC16: 128 threads (RGEMV_ROWS_WARPS 4), each thread owns
//!   k/8/128 uint4 chunks, `fmaf(xf, wf, sum)` per half2 pair (x-first
//!   order per pair, the 8 products of each uint4 in memory order),
//!   shfl_down 16..1, the fixed 4-warp `sh_sum` fold (w0's own sum first,
//!   then += w1..w3 — note the `s = sh_sum[0][r]` seed then `+=` loop from
//!   w=1), fp32 scores.
//!
//! T14 (the lm_head class) needs no new numerics — its fp16-C T2 arm landed
//! with stage 1 (`vendor_lm_head`, sig09 anchor-validated); the plan note
//! records the closure.

// Transcription loops keep the CUDA loop shape (the documented divergence
// class).
#![allow(clippy::needless_range_loop)]

use half::f16;

// ------------------------------------------------------------------ T11

/// `act_mul_kernel_h<ACT_SILU>` at act_limit 0 (`activation_kernels.cuh:
/// 154-196`, `activation.cu:55-110`): z = silu_h(x) ⊙ y elementwise, every
/// op fp16 RN; `silu_h` = the `_silu(half2)` chain (neg → h2exp → +1 →
/// h2rcp → ·x). The SFU-class emulations (h2exp/h2rcp) are correctly-rounded
/// here (f64, RN to fp16); the add/mul ride the half crate's exact RN
/// arithmetic.
pub fn vendor_silu_mul_into(z: &mut [f16], x: &[f16], y: &[f16]) {
    debug_assert_eq!(z.len(), x.len());
    debug_assert_eq!(z.len(), y.len());
    for i in 0..z.len() {
        let xv = x[i];
        let e = f64_exp_to_h16(xv); // h2exp(neg_x) = exp(-x) — the disclosed class
        let sum = f16::from_f32(1.0) + e; // __hadd2(one, e) — exact fp16 RN
        let r = f64_rcp_to_h16(sum); // h2rcp(sum) — the disclosed class
        let s = xv * r; // __hmul2(x, r) — exact fp16 RN
        z[i] = s * y[i]; // __hmul2(x2, y2)
    }
}

/// The `h2exp` emulation: exp in f64 of the exact fp16 operand, one RN to
/// fp16 (the SFU-class residual the T5/T8/T9/T10 precedent discloses).
fn f64_exp_to_h16(v: f16) -> f16 {
    f16::from_f64((-v).to_f64().exp())
}

/// The `h2rcp` emulation: the reciprocal in f64 of the exact fp16 operand,
/// one RN to fp16.
fn f64_rcp_to_h16(v: f16) -> f16 {
    f16::from_f64(1.0 / v.to_f64())
}

// ------------------------------------------------------------------ T13

/// `exp_det` (`det_gemm.cuh:167-187`) — the deterministic polynomial
/// exponential, NO SFU: clamp to ±[87, 88]; n = rint(x·log2e); the 6-FMA
/// minimax poly on r = x − n·ln2 (hi then lo); p = p·r² + r + 1; scale by
/// the exponent via the int add (exact for the normal range).
#[allow(clippy::excessive_precision)]
pub(crate) fn exp_det(x: f32) -> f32 {
    // the clamp spelled max/min to keep the CUDA fminf/fmaxf order visible
    #[allow(clippy::manual_clamp)]
    let x = x.max(-87.0).min(88.0);
    // the anchor-pinned CUDART_L2E spelling (the T2 constants' documented
    // divergence class — truncating digits would break the byte-exact pin)
    #[allow(clippy::excessive_precision, clippy::approx_constant)]
    const LOG2E: f32 = 1.442_695_040_888_963_41;
    let n = (x * LOG2E).round_ties_even();
    #[allow(clippy::excessive_precision)]
    const LN2_HI: f32 = 0.693_145_751_953_125;
    #[allow(clippy::excessive_precision)]
    const LN2_LO: f32 = 1.428_606_765_330_187e-6;
    let mut r = n.mul_add(-LN2_HI, x); // __fmaf_rn(n, -ln2_hi, x)
    r = n.mul_add(-LN2_LO, r); // __fmaf_rn(n, -ln2_lo, r)
    let mut p: f32 = 1.987_569_150_0e-4;
    p = p.mul_add(r, 1.398_199_950_7e-3);
    p = p.mul_add(r, 8.333_451_907_3e-3);
    p = p.mul_add(r, 4.166_579_589_4e-2);
    p = p.mul_add(r, 1.666_665_459e-1);
    p = p.mul_add(r, 5.000_001_201e-1);
    p = p.mul_add(r * r, r); // p = fmaf(p, r*r, r)
    p += 1.0; // __fadd_rn(p, 1.0)
    // the exponent scale: p · 2^n via the biased-exponent int add (exact
    // while the result stays normal — the clamp guarantees it)
    let bits = u32::from_le_bytes(p.to_le_bytes());
    let scaled = bits.wrapping_add(((n as i32) as u32).wrapping_shl(23));
    f32::from_bits(scaled)
}

/// `routing_proj_f32` → `launch_routing_gemv_rows` at R=1, vec16
/// (`routing.cu:257-363` + the select `:365-399`): RGEMV_ROWS_THREADS = 128
/// (4 warps), each thread owns uint4 chunks `tid, tid+128, …`, the 8
/// half-products of each uint4 fma'd in memory order (x-first per half2
/// pair), shfl_down 16..1 per warp, then the consumer fold
/// `s = sh_sum[0][r]; for w in 1..4: s += sh_sum[w][r]` — the seed is
/// warp 0's partial and the loop ADDS 1..3 (routing.cu:338-346).
pub fn vendor_router_scores_into(
    scores: &mut [f32],
    x_f16: &[f16],
    gate_t_f16: &[f16],
    num_experts: usize,
    hidden: usize,
) {
    debug_assert_eq!(hidden % 8, 0, "vec16 gate (k % 8 == 0)");
    debug_assert_eq!(x_f16.len(), hidden);
    debug_assert_eq!(gate_t_f16.len(), num_experts * hidden);
    const WARPS: usize = 4; // RGEMV_ROWS_WARPS
    const THREADS: usize = WARPS * 32;
    let k8 = hidden / 8;
    for e in 0..num_experts {
        let w_row = &gate_t_f16[e * hidden..(e + 1) * hidden];
        let mut sh_sum = [0.0f32; WARPS];
        for warp in 0..WARPS {
            let mut lanes = [0.0f32; 32];
            for lane in 0..32 {
                let tid = warp * 32 + lane;
                let mut acc = 0.0f32;
                let mut j = tid;
                while j < k8 {
                    for i in 0..8 {
                        let xv = f32::from(x_f16[j * 8 + i]);
                        let wv = f32::from(w_row[j * 8 + i]);
                        acc = xv.mul_add(wv, acc);
                    }
                    j += THREADS;
                }
                lanes[lane] = acc;
            }
            // the shfl_down tree: lane 0's value is the warp partial
            let mut v = lanes;
            for o in [16usize, 8, 4, 2, 1] {
                let old = v;
                for l in 0..32 {
                    let src = if l + o < 32 { old[l + o] } else { old[l] };
                    v[l] = old[l] + src;
                }
            }
            sh_sum[warp] = v[0];
        }
        // the consumer fold: seed = warp 0, then += warp 1..3
        let mut s = sh_sum[0];
        for w in 1..WARPS {
            s += sh_sum[w];
        }
        scores[e] = s;
    }
}

/// `routing_std_topk_kernel<float>` at bias=None, per_expert_scale=None
/// (`routing.cu:652-720`): the max over experts (the warp shfl_down fmax
/// tree per warp + the fixed `max_red` fold for the multi-warp grid),
/// the retire-winner top-k (ties retire the LOWEST index — the ballot's
/// `__ffs` lowest-set-bit fetch, `warp_reduce_best_f32` :48-61), softmax
/// over the K selected in fp32 (`exp_det(e − max)`, the K exps summed by
/// `warp_reduce_sum_first_k` — the shfl_down add tree over lanes 0..K−1
/// with zeros beyond K — then `+ 1e-20`), weights `__float2half_rn`.
///
/// The lane model: experts are dealt lane-major (`pos = lane + 32·j` —
/// `warp_topk_shared`'s candidate map, routing.cu:91-137); the K winners'
/// (score, index) pairs land in lanes 0..K−1 (`if lane_id == k` at :700's
/// region). The softmax exp runs on the LANE's winner score; the sum is
/// the shfl_down tree over the 32 lanes (zeros beyond K). The weight write
/// order is the retire order = descending score, lowest-index-first ties.
pub fn vendor_router_topk_into(
    top_idx: &mut [usize],
    top_vals: &mut [f32],
    scores: &[f32],
    num_experts: usize,
    k: usize,
) {
    debug_assert!(num_experts <= 512, "MAX_NUM_EXPERTS");
    debug_assert!(k <= num_experts);
    const MAXC: usize = 512 / 32; // warp_topk_shared's per-lane candidates
    // the softmax max: the fp32 tree over the experts — the kernel deals
    // experts t = threadIdx.x across num_warps warps; per warp a shfl_down
    // fmax tree, then max_red cross-warp. fmax is order-independent for the
    // VALUE (no NaN — the padding is -1e30), so a plain max reproduces it.
    let mut max_logit = f32::NEG_INFINITY;
    for &s in scores {
        max_logit = max_logit.max(s);
    }
    // the retire-winner top-k: per-lane candidates lane-major, per round
    // each lane's best over its own candidates (strictly > — the FIRST
    // candidate wins ties WITHIN a lane, i.e. the lowest j), then the warp
    // best = the monotonic-unsigned max with the lowest tied lane fetched
    // (ties across lanes → lowest index because the candidate positions are
    // lane-major ascending and the encode is monotonic in the float order).
    let mut retired = vec![false; num_experts];
    let mut winners: Vec<(usize, f32)> = Vec::with_capacity(k);
    for _k in 0..k {
        // each lane's best: ck[j] per lane j-candidate pos = lane + 32j
        let mut best_key = -1.0e30f32;
        let mut best_idx = usize::MAX;
        for lane in 0..32usize {
            for j in 0..MAXC {
                let pos = lane + 32 * j;
                let v = if pos < num_experts && !retired[pos] {
                    scores[pos]
                } else {
                    -1.0e30f32
                };
                // strictly > : the FIRST (lowest j) candidate of a lane wins
                // its own tie — and lower pos candidates live at lower j /
                // lower lane, so the global tie resolution below lands
                // lowest-index-first
                if v > best_key {
                    best_key = v;
                    best_idx = pos;
                }
            }
            let _ = lane;
        }
        // (the single-lane walk above IS the warp reduce's outcome: the
        // monotonic-unsigned encode orders floats exactly, and the ballot's
        // __ffs fetches the LOWEST tied lane whose candidate carries the
        // best key — with lane-major dealing, the lowest tied lane holds the
        // lowest tied index)
        debug_assert!(best_idx != usize::MAX);
        winners.push((best_idx, best_key));
        retired[best_idx] = true;
    }
    // the softmax over the K winners in RETIRE order (lane 0..K-1 hold them
    // in retire order): exp_det(e - max), the shfl_down add tree over the
    // 32 lanes (lanes ≥ K contribute 0), + 1e-20.
    let mut exps = vec![0.0f32; 32];
    for (lane, w) in winners.iter().enumerate() {
        exps[lane] = exp_det(w.1 - max_logit);
    }
    // warp_reduce_sum_first_k: the shfl_down ADD tree 16..1 over all 32
    // lanes (out-of-range src reads the lane's own value — the PTX rule —
    // which is 0 beyond K here); lane 0's total
    let mut v = exps;
    for o in [16usize, 8, 4, 2, 1] {
        let old = v.clone();
        for l in 0..32 {
            let src = if l + o < 32 { old[l + o] } else { old[l] };
            v[l] = old[l] + src;
        }
    }
    let sum = v[0] + 1e-20;
    for (slot, (idx, key)) in winners.iter().enumerate() {
        top_idx[slot] = *idx;
        let e = exp_det(*key - max_logit) / sum;
        top_vals[slot] = f16::from_f32(e).to_f32(); // __float2half_rn
    }
}
