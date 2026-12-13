//! Plan 643 B1 stage-3 — the vendor-faithful T8/T9/T10 CPU transcription
//! (the GDN scan chain) for the qwen4-moe path.
//!
//! Transcription authority: `.raw/exl3-history` @ `896a4f12` (v1.7.2)
//! `exllamav3_ext/gdn.cu` + `norm.cu`, validated BYTE-EXACT against the
//! numpy oracle `scripts/i1305_t8910_numpy.py` (plan 643's B1 stage-3
//! fixtures; the premise corrections + the SFU ledger live there). This
//! module is the same algorithm in Rust — plain `f32` ops (correctly
//! rounded) + `f32::mul_add` (the exact fused form the CUDA `fmaf` spells).
//!
//! Premise corrections this stage lands over the census rows (both
//! grep-pinned in `tests/i1305_vendor_gdn_gates.rs`):
//! * **T8** dispatches the ROWS kernel at decode (`vec16 && rows ≤
//!   BA_GEMV_ROWS_MAX(16)` → `ba_gate_gemv_rows_try<1>`), not the plain
//!   kernel the census row led with; BA_GEMV_WARPS = 8, each of the 256
//!   threads owns one uint4 chunk at k = 2048. `w_t = cat([b_w, a_w]).T`
//!   packs the BETA rows first (modules/gated_delta_net.py:1278-1283), and
//!   the 35B b/a projections carry no bias. `beta_scale` is the module
//!   default 1.0 (Qwen4 never overrides).
//! * **T10**'s gate is `_sigmoid_f`, NOT the census row's `_silu`: Qwen4
//!   passes `gate_activation = output_gate_type` and the 35B pins
//!   `"sigmoid"` → `gate_act = 1` (norm.cu's `_gate_fn` arm); the KDA
//!   torch-fallback does not fire (x is the contiguous bf16 `core_attn_out`
//!   static). dim = 128 ≤ 256 → the `small` arm: 32 threads, ONE warp, each
//!   thread exactly one float4.
//! * **T9**'s `v_split = 4` arm fires at the 35B shapes (bsz 1, 128/128,
//!   n_v 32 ≤ 64), SCAN_INPLACE, CHANNELWISE=false; SUBK = 4, BTS = 32.
//!
//! SFU disclosure (the T5 precedent): `__expf` (ex2.approx), `rsqrtf`
//! (rsqrt.approx) and `_sigmoid_f`'s `__fdividef` (div.approx) are emulated
//! correctly-rounded here — `expf_fast` is the T5-pinned candidate (RN
//! x·log2e mul + f64 2^), `rsqrtf_emu` is f32 CR sqrt + f32 CR reciprocal,
//! the fast division a f64 divide. beta (bf16 RN), T9 (bf16 RZ out + half
//! state) and T10 (half RN out) absorb the residual in the overwhelming
//! majority of values; **T8's `g` output is fp32 and does NOT round it
//! away** — that class rides the 4090 booking (issue 1326 scope addendum
//! `7312f099`).
//!
//! OFFLINE parity lane, `qwen4_moe`-gated; never a serving path. Armed by
//! the same promote-only env `RIIR_QWEN4_VENDOR_NUMERICS=1` as stages 1–2
//! (the env-switch law; unset = the f32 reference, byte-identical boots).

// The transcription bodies keep the CUDA source's loop shape on purpose —
// the loop variables ARE the kernel's thread/lane/warp indices and the
// indexed arrays are the kernel's registers/smem state (transcription loops,
// the documented divergence class).
#![allow(clippy::needless_range_loop)]

use half::{bf16, f16};

/// `__expf`'s exact-emulation candidate (the T5-pinned form: one RN f32
/// `x·log2e` mul, then a correctly-rounded 2^ via f64).
fn expf_fast(x: f32) -> f32 {
    #[allow(clippy::excessive_precision, clippy::approx_constant)]
    const L2E: f32 = 1.442_695_040_888_963_4; // CUDART_L2E_F
    let t = x * L2E;
    f64::exp2(f64::from(t)) as f32
}

/// `rsqrtf`'s correctly-rounded emulation (f32 CR sqrt + f32 CR reciprocal;
/// the SFU original is one rsqrt.approx — the disclosed class).
fn rsqrtf_emu(x: f32) -> f32 {
    1.0f32 / x.sqrt()
}

/// `_sigmoid_fast_exp` (gdn.cu:27-30): `1/(1+__expf(-x))` — a plain `/`
/// lowers to div.rn (IEEE), so the correctly-rounded divide is the literal
/// spelling.
fn sigmoid_fast_exp(x: f32) -> f32 {
    let e = expf_fast(-x);
    1.0f32 / (1.0f32 + e)
}

/// `softplus` (gdn.cu:48-53): `x > 20 ? x : log1pf(__expf(x))` — the exp is
/// the SFU candidate, log1pf correctly rounded (the f64 spelling both the
/// oracle and this arm pin).
fn softplus_v(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (f64::from(expf_fast(x))).ln_1p() as f32
    }
}

/// `_sigmoid_f` (norm.cu:133-137): `__fdividef(1, 1+__expf(-x))` — the
/// div.approx emulated correctly-rounded (the T5 `act_silu` precedent).
fn sigmoid_f(x: f32) -> f32 {
    let e = expf_fast(-x);
    1.0f32 / (1.0f32 + e)
}

/// `__shfl_down_sync` 16..1 (the rows kernel's warp tree, gdn.cu:2380-2382):
/// simultaneous per-offset `v[l] += v[l+offset]`; lane 0's value is the
/// readout. Out-of-range src reads the calling lane (the hardware rule);
/// lane 0's tree never consumes those lanes.
fn shfl_down_total(lanes: &[f32; 32]) -> f32 {
    let mut v = *lanes;
    for o in [16usize, 8, 4, 2, 1] {
        let old = v;
        for l in 0..32 {
            let src = if l + o < 32 { old[l + o] } else { old[l] };
            v[l] = old[l] + src;
        }
    }
    v[0]
}

/// `__shfl_xor_sync` 16..1 (T9's two-stage L2 tree, gdn.cu:811-829): the
/// simultaneous xor butterfly — every lane converges to the same total (the
/// 4-partial second stage pairs (p0+p2)+(p1+p3)). Returns lane 0.
fn shfl_xor_butterfly(lanes: &[f32; 32]) -> f32 {
    let mut v = *lanes;
    for o in [16usize, 8, 4, 2, 1] {
        let old = v;
        for l in 0..32 {
            v[l] = old[l] + old[l ^ o];
        }
    }
    v[0]
}

// ------------------------------------------------------------------ T8

/// `gdn_ba_gate_gemv_rows_kernel<1, float>` (`gdn.cu:2340-2395` + the host
/// select `:2693-2705`) at the Qwen4 decode posture: rows == 1, k % 8 == 0
/// (vec16), BA_GEMV_WARPS = 8 → 256 threads, each owning uint4 chunks
/// `tid, tid+256, …` (exactly one at k = 2048). `w_t` = the packed rows
/// `[b_w; a_w]` (the BETA rows first — the loader's `[H, k]` row-major
/// arrays ARE the packed form), bias = NONE (the 35B b/a projections carry
/// none), `beta_scale` = 1.0, `a_log` fp32. Outputs: `beta` (bf16-RN values
/// as f32) and `g` (fp32, the log-decay — the SFU residual class lives
/// here, see the module header).
/// values; **T8's `g` output is fp32 and does NOT round it away** — that
/// class rides the 4090 booking (issue 1326 scope addendum `7312f099`).
#[allow(clippy::too_many_arguments)] // the kernel's own operand list (transcription shape)
pub fn vendor_ba_gate_into(
    beta: &mut [f32],
    g: &mut [f32],
    x_f16: &[f16],
    b_w_f16: &[f16],
    a_w_f16: &[f16],
    dt_bias: &[f32],
    a_log_raw: &[f32],
    h: usize,
    k: usize,
) {
    debug_assert_eq!(k % 8, 0, "vec16 gate (k % 8 == 0)");
    debug_assert_eq!(b_w_f16.len(), h * k, "b_w [H, k]");
    debug_assert_eq!(a_w_f16.len(), h * k, "a_w [H, k]");
    debug_assert_eq!(dt_bias.len(), h, "dt_bias [H]");
    debug_assert_eq!(a_log_raw.len(), h, "a_log [H]");
    const WARPS: usize = 8;
    const THREADS: usize = WARPS * 32;
    let k8 = k / 8;
    for col in 0..(2 * h) {
        let (w_row, row_off) = if col < h {
            (b_w_f16, col * k)
        } else {
            (a_w_f16, (col - h) * k)
        };
        // the per-warp lane accs + the shfl_down tree → the 8 partials
        let mut partial = [0.0f32; WARPS];
        for warp in 0..WARPS {
            let mut lanes = [0.0f32; 32];
            for lane in 0..32 {
                let tid = warp * 32 + lane;
                let mut acc = 0.0f32;
                let mut j = tid;
                while j < k8 {
                    // ba_dot8 (gdn.cu:2321-2337): 8 halves in memory order,
                    // fmaf(x, w, acc) chains (the pair loop unrolls to the
                    // same inner-then-outer order)
                    for i in 0..8 {
                        let xv = f32::from(x_f16[j * 8 + i]);
                        let wv = f32::from(w_row[row_off + j * 8 + i]);
                        acc = xv.mul_add(wv, acc);
                    }
                    j += THREADS;
                }
                lanes[lane] = acc;
            }
            partial[warp] = shfl_down_total(&lanes);
        }
        // the consumer thread: sequential 8-partial fold (no bias)
        let mut v = 0.0f32;
        for i in 0..WARPS {
            v += partial[i];
        }
        if col < h {
            beta[col] = bf16::from_f32(sigmoid_fast_exp(v) * 1.0).to_f32();
        } else {
            let hh = col - h;
            let sp = softplus_v(v + dt_bias[hh]); // as_float(bf16) is exact
            g[hh] = -sp * expf_fast(a_log_raw[hh]);
        }
    }
}

// ------------------------------------------------------------------ T9

/// `scan_body_128<V_SPLIT=4, CHANNELWISE=false, TS=half>` one step
/// (`gdn.cu:742-942`, SCAN_INPLACE — the launcher arm `:1219-1232`; SUBK 4,
/// BTS 32, threads (32, 4)). `qkv` = the bf16-value f32 conv_out in
/// `[q heads | k heads | v heads]` feature order; `beta` bf16-value f32;
/// `g` fp32 (T8's output); `state` the `[n_v, kd, vd]` half-value f32 pool
/// (state_ld exact; the write-back is `__float2half_rn`); `out` bf16-RZ
/// values as f32. `scale = 1/sqrtf(kd)` — the HOST fp32 spelling
/// (`:1161`), not an SFU op.
///
/// The fma-contraction sites (nvcc's default `-fmad` posture, the T5
/// precedent — the real-bytes anchor adjudicates): the raw-state dot
/// (`sum = sum + k*st`), the state update (`state*g_h + (k*v)*beta`, the
/// plan's explicit cite), and the read-back (`v_out + q*state`) contract to
/// `fmaf`; the v-subtract (`v = bf16(gl_v) − dot1*g_h`) contracts as
/// `fmaf(−dot1, g_h, v)`.
#[allow(clippy::too_many_arguments)] // the kernel's own operand list (transcription shape)
pub fn vendor_scan_128_step_into(
    out: &mut [f32],
    qkv: &[f32],
    beta: &[f32],
    g: &[f32],
    state: &mut [f32],
    n_k: usize,
    n_v: usize,
    scale: f32,
) {
    const HEAD_DIM: usize = 128;
    const SUBK: usize = 4;
    const BTS: usize = HEAD_DIM / SUBK; // 32
    const V_SPLIT: usize = 4;
    const V_CHUNK_DIM: usize = HEAD_DIM / V_SPLIT; // 32
    let kd = HEAD_DIM;
    let vd = HEAD_DIM;
    debug_assert_eq!(qkv.len(), (2 * n_k + n_v) * kd, "conv_out width");
    debug_assert_eq!(beta.len(), n_v);
    debug_assert_eq!(g.len(), n_v);
    debug_assert_eq!(out.len(), n_v * vd);
    debug_assert_eq!(state.len(), n_v * kd * vd);
    let group = n_v / n_k;
    for head in 0..n_v {
        let k_head = head / group; // the kernel's `k_head = head / group`
        for v_chunk in 0..V_SPLIT {
            let v_start = v_chunk * V_CHUNK_DIM;
            let gl_q = &qkv[k_head * HEAD_DIM..(k_head + 1) * HEAD_DIM];
            let gl_k = &qkv[(n_k + k_head) * HEAD_DIM..(n_k + k_head + 1) * HEAD_DIM];
            let gl_v = &qkv[2 * n_k * HEAD_DIM + head * HEAD_DIM + v_start
                ..2 * n_k * HEAD_DIM + (head + 1) * HEAD_DIM];
            // 1. the L2 norm (:806-846): per-warp xor butterfly over the
            //    warp's 32 q/k elements → 4 partials → the second butterfly
            //    (zeros elsewhere) → q/k · rsqrtf(total + 1e-6).
            let mut sh_k = [0.0f32; HEAD_DIM];
            let mut sh_q = [0.0f32; HEAD_DIM];
            let mut partial_q = [0.0f32; V_SPLIT];
            let mut partial_k = [0.0f32; V_SPLIT];
            for bt in 0..V_SPLIT {
                let mut lanes_q = [0.0f32; 32];
                let mut lanes_k = [0.0f32; 32];
                for t in 0..32 {
                    let qk_idx = bt * V_CHUNK_DIM + t;
                    let q = gl_q[qk_idx]; // __bfloat162float (exact)
                    let k = gl_k[qk_idx];
                    lanes_q[t] = q * q; // sumq = q*q
                    lanes_k[t] = k * k;
                }
                partial_q[bt] = shfl_xor_butterfly(&lanes_q);
                partial_k[bt] = shfl_xor_butterfly(&lanes_k);
            }
            let mut second_q = [0.0f32; 32];
            let mut second_k = [0.0f32; 32];
            second_q[..V_SPLIT].copy_from_slice(&partial_q);
            second_k[..V_SPLIT].copy_from_slice(&partial_k);
            let total_q = shfl_xor_butterfly(&second_q);
            let total_k = shfl_xor_butterfly(&second_k);
            let rq = rsqrtf_emu(total_q + 1e-6);
            let rk = rsqrtf_emu(total_k + 1e-6);
            for bt in 0..V_SPLIT {
                for t in 0..32 {
                    let qk_idx = bt * V_CHUNK_DIM + t;
                    sh_k[qk_idx] = gl_k[qk_idx] * rk;
                    sh_q[qk_idx] = gl_q[qk_idx] * rq;
                }
            }
            // 2. the raw-state dot (:874-891): per (warp, lane) over the
            //    warp's BTS state rows — fmaf-contracted.
            let mut sh_dot1 = [[0.0f32; V_CHUNK_DIM]; SUBK];
            for bt in 0..SUBK {
                for t in 0..V_CHUNK_DIM {
                    let mut acc = 0.0f32;
                    for e in 0..BTS {
                        let st = state[head * kd * vd + (bt * BTS + e) * vd + v_start + t];
                        acc = sh_k[bt * BTS + e].mul_add(st, acc);
                    }
                    sh_dot1[bt][t] = acc;
                }
            }
            // 3. the consumer (:895-926): the fixed SUBK fold, the v
            //    update, the state update + read-back over the UPDATED
            //    state (each cell is one thread's own st register).
            let mut sh_dot2 = [[0.0f32; V_CHUNK_DIM]; SUBK];
            let g_h = expf_fast(g[head]); // __expf
            let beta_h = beta[head]; // __bfloat162float (the value IS bf16)
            for bt in 0..SUBK {
                for t in 0..V_CHUNK_DIM {
                    let mut dot1 = 0.0f32;
                    for s in 0..SUBK {
                        dot1 += sh_dot1[s][t];
                    }
                    let v = (-dot1).mul_add(g_h, gl_v[t]); // the contracted subtract
                    let mut v_out = 0.0f32;
                    for e in 0..BTS {
                        let idx = head * kd * vd + (bt * BTS + e) * vd + v_start + t;
                        let stt = state[idx];
                        let kv = sh_k[bt * BTS + e] * v * beta_h; // (k*v)*beta
                        let new_st = stt.mul_add(g_h, kv); // the fma-contracted update
                        state[idx] = new_st; // the thread's st register substitute
                        v_out = sh_q[bt * BTS + e].mul_add(new_st, v_out);
                    }
                    sh_dot2[bt][t] = v_out;
                }
            }
            // 4. the output (bt == 0's fixed fold, `__float2bfloat16_rz`)
            for t in 0..V_CHUNK_DIM {
                let mut v_out = 0.0f32;
                for s in 0..SUBK {
                    v_out += sh_dot2[s][t];
                }
                out[head * vd + v_start + t] = bf16_rz(v_out * scale);
            }
        }
    }
    // state_st<half>: RN to half across the touched pool (the launcher runs
    // every (head, chunk) at decode, so the whole pool rewrites)
    for s in state.iter_mut() {
        *s = f16::from_f32(*s).to_f32();
    }
}

/// `__float2bfloat16_rz` (the T9 out store, gdn.cu:927): truncate the
/// magnitude's low 16 bits (RZ), keep the sign.
fn bf16_rz(x: f32) -> f32 {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000;
    let mag = bits & 0x7FFF_FFFF;
    f32::from_bits((mag & 0xFFFF_0000) | sign)
}

// ------------------------------------------------------------------ T10

/// `gated_rms_norm_kernel<32, half, bfloat16, float>` (`norm.cu:563-649`)
/// at the Qwen4 GDN posture: `rows` blocks of 32 threads (dim ≤ 256 → the
/// `small` arm, ONE warp; each thread exactly one float4); x bf16-value f32,
/// w bf16-value f32, gate fp32, out half-RN values as f32;
/// `gate_first = false` (apply4 THEN the gate), `gate_act = 1`
/// (`_sigmoid_f` — the premise correction), `constant_bias = 0`,
/// `w_groups = 1`. `eps` arrives as a C++ `float` — round the config's f64
/// to f32 at the call site (the transcription is the f32 value). The vendor
/// runs y as a separate static; ours normalizes `buf` IN PLACE — safe by
/// the kernel's own per-element read-before-write (the sum-of-squares pass
/// completes before the second pass touches anything).
pub fn vendor_gated_rmsnorm_into(
    buf: &mut [f32],
    w: &[f32],
    gate: &[f32],
    eps_f32: f32,
    rows: usize,
    dim: usize,
) {
    debug_assert!(dim <= 256, "the small arm (dim <= 256 → 32 threads)");
    debug_assert_eq!(dim % 4, 0);
    debug_assert_eq!(buf.len(), rows * dim);
    debug_assert_eq!(gate.len(), rows * dim);
    debug_assert_eq!(w.len(), dim, "w_groups == 1");
    for row in 0..rows {
        // sum of squares: per-thread one float4, sum_sq4's fma chain
        // (norm.cu:100-107), then the single-warp xor butterfly
        // (reduce<num_threads=32>, norm.cu:13-22) — reads buf only.
        let mut lanes = [0.0f32; 32];
        for t in 0..32 {
            let mut acc = 0.0f32;
            for i in 0..4 {
                let xv = buf[row * dim + t * 4 + i];
                acc = xv.mul_add(xv, acc);
            }
            lanes[t] = acc;
        }
        let total = shfl_xor_butterfly(&lanes);
        let rmf = rsqrtf_emu(total / (dim as f32) + eps_f32);
        // the second pass: apply4 (x*w)*rmf left-to-right, THEN the gate;
        // per-element read-before-write keeps the in-place reuse exact.
        for t in 0..32 {
            for i in 0..4 {
                let idx = row * dim + t * 4 + i;
                let xv = buf[idx];
                let wv = w[idx % dim];
                let gv = gate[idx];
                let scaled = (xv * wv) * rmf; // apply4: (x*w)*rmf, two rounded muls
                let gated = scaled * sigmoid_f(gv); // the gate AFTER the norm
                buf[idx] = f16::from_f32(gated).to_f32(); // write_half4 RN
            }
        }
    }
}
