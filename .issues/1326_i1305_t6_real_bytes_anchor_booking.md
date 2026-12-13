# Issue 1326 — i1305 T6 real-bytes anchor booking (the fused-conv arm, 4090 oracle)

**Status:** OPEN — routed to the 4090 oracle lane (amo is CPU-only; the vendor fused-conv arm dispatches only through the bundle entry on CUDA).
Unclaimed: a 4090-side lane picks this up under the plan-734 custody choreography (claim with a live `**Claimed:**` lease line before starting).

## What it is

Plan 643 B1 stage-1's T6 arm (the fused qkv/z mgemm + conv1d epilogue, landed `cb1b3d14`) has **NO real-vendor-bytes anchor** — sig08 (in_proj_qkv) was captured via the bare-inner T2 path (`bc.run_alloc`), never the fused-conv arm (`gated_delta_net.cpp:323` → `exl3_mgemm_fp32_conv1d_try_launch`). The transcription's one un-pinned numeric is `__expf` in the conv SiLU (`exl3_gemv_fp32.cu:888`): our arm uses the exact-emulation candidate (RN f32 `x·log2(e)` mul + f64-correctly-rounded 2^), disclosed in plan 643 — the SFU ex2.approx residual (~2 ulp) is absorbed by the bf16 output rounding in most values, but the residual class is only falsifiable against real vendor bytes.

## The booking (one 4090 session, ~15 min)

On the 4090 oracle env (`E:\qwen4-venv` exllamav3 @ the pinned v1.7.2):

1. Build ONE small synthetic EXL3 GDN bundle in the vendor's own pack format (K6, mul1, e.g. in 256 → qkv 256 + z 128; deterministic LCG trellis bits — the `scripts/i1305_t2_numpy.py` fixture pattern transfers).
2. Construct `x` (fp16, LCG), a bf16 `conv_state` window, bf16 `conv1d_weight` taps, `slots=[0]`, `history=False`, no conv bias.
3. Drive the FUSED entry: `ext_tensor.gated_delta_net_forward`-class call with `EXL3_GDN_FUSE_CONV` default-ON (verify `gdn_fuse_conv_enabled()` first; assert the C++ `conv_fused` flag reports True — the fused predicate is `gated_delta_net.cpp:271-278`), decode posture bsz=1, R=1.
4. Capture RAW BYTES: `conv_out` (bf16), the post-step `conv_state` (bf16), `s_z` (fp32) + the inputs + per-site JSON, into `~/riir-bench/i1305/anchors/anchors/` as `sig11_gdn_fused_bundle.*` under the MANIFEST (custody choreography, plan-734 insert pattern).
5. Sweep ksplit 1..16 on the amo side (`scripts/i1305_t6_numpy.py` gains a `--anchor <dir>` mode mirroring the T2 oracle's anchor battery) — the byte-exact ksplit answers whether the 4090's `pick_ksplit_wave` derived 3 for the bundle shape and whether the `__expf` emulation holds byte-exactly on real bytes.

## Deliverables

- The anchor files + MANIFEST row (anti-circularity leg closed for T6).
- A `--anchor` mode in `scripts/i1305_t6_numpy.py` + a fixture battery row in `tests/i1305_vendor_t6_gates.rs` (env-gated, skip-loud, the T2 pattern).
- The verdict recorded in plan 643: byte-exact (the emulation holds) or the mismatch census (the SFU emulation needs the MUFU algorithm — the finding routes back to the plan's __expf caveat row).

## Why it matters

The T6 stage gate currently rests on the numpy↔Rust cross-implementation agreement (both share a READING of the vendor source — the anti-circularity gap the B0 anchors were designed to close for T2). This booking closes it for the fused-conv class, and it is the only instrument that can adjudicate the `__expf` emulation without a GPU-transcription lane escalation.

## Scope addendum (2026-12-13, zed-8df504ce@amo — the T5 stage's SFU class rides the same booking)

The T5 arm (plan 643 stage-2, the MoE decode path — the DP4A twin, landed `ef56c654`) carries TWO more
SFU-class approximations the same 4090 session can adjudicate at near-zero marginal cost:

1. `act_silu`'s `__fdividef(1.0f, 1.0f + e)` (`exl3_moe_coop_kernel.cuh:104-108`) — the div.approx.f32
   fast division (~2 ulp, no public bit-exact spec). Our arm uses the correctly-rounded division; the
   residual is absorbed by the fp16 `act_out` rounding in most values.
2. `_sigmoid_fast_exp` in the shared-expert merge (`activation_kernels.cuh:112-116`) — the same `__expf`
   class as (1)'s inner term.

Capture shape: extend the booking's synthetic bundle with 8 routed slots (the `moe_full` fixture's geometry
transfers) and capture `gu_g/gu_u` (half), `act_out` (half), `d_out` (fp32), and the merged out row (fp32)
through the `run_bszN` entry — the dp4a twin dispatches at bsz=1/topk=8 on the 4090 (the premise pins in
`tests/i1305_vendor_t5_gates.rs` arm the read). The oracle gains a `--anchor` mode mirroring the T6 leg's.
