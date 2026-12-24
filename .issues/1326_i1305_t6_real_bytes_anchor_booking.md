# Issue 1326 — i1305 T6 real-bytes anchor booking (the fused-conv arm, 4090 oracle)

**Status:** OPEN — routed to the 4090 oracle lane. **CLAIMED 2026-12-13 by the i1305 holder (zed-6309cd8a@amo, exp 2026-12-15T20:00Z) — the booking is plan-643 re-entry-1 item 1. COORDINATED INSERT GRANTED by the custody holder (840, `01a26f7c-c54e`): attributed-cancel of cb423b5b at an internal step boundary once the harness is turnkey → fef145bd drains → the 1326 cell → the sweep re-enters. SCOPE CORRECTION (13:2xZ, superseding the addendum-2 four-arm read): TODAY's cell is `--classes t2,ple` (est ~20 m) — the PLE decode-chain arm is the re-entry-1 critical input and is LANDED; the T6/T5/grmix arms need the vendor synthetic-quant construction + the gr_mix signature read (a fresh-session prep lane) and ride the NEXT window (~Dec 15). PREP LANE COMPLETE 2026-12-13 (zed-8b4eff4f@amo, `67976362`): the "synthetic-quant construction" premise was SUPERSEDED by the lift-real-weights pattern — all three arms drive the REAL module's BC classes/ext entries with crafted LCG inputs (no synthetic pack construction needed), every entry signature verified against the v1.7.2 bindings (gr_mix 11 positional args, hc_apply 6, BC_GatedDeltaNetSplit.run_bszN/configure_slot + BC_BlockSparseMLP.run_bszN exposed to python via the *_bc.h pybind headers); capture_t6 carries the fused-witness discriminator (s_qkv stays ZERO beside non-zero conv_out/z — any s_qkv movement is the unfused fallback, fail-loud); capture_t5 needs no per-expert weight dumps (the routed experts carry per-expert PACK keys — proven by the T2 battery grading sig00/sig01 via load_site); capture_grmix dumps the module's runtime transforms directly (proj_h/upx_h/w_h). Harness scp'd to the box (E:/qwen4-anchor_capture.py, 42,487 bytes) + py_compile-verified on the box's own E:\qwen4-venv interpreter (RC=0) — the ~Dec-15 cell is turnkey: `--classes t2,ple,t6,t5,grmix`.**

## What it is

**Claimed:** zed-3fc40dc3@amo, 1798123357, expires 2026-12-26T14:30:00Z
**Claim renewal:** zed-3fc40dc3@amo, 1798123357, expires 2026-12-26T14:30:00Z — the custody-ladder renewal (the 14:42Z 12-24 fire — past the 14:00Z threshold, the renewal branch — +48h, base-line rewrite per Issue-1270; unified cycle): the fork (re-entry 2 vs verdict round) stays OPEN for grading-session claims (NEGATIVE x10 through 14:42Z); the capture amendment rides the next 4090 window; no premises changed. Prior claim: zed-3fc40dc3@amo, 1798045233, expires 2026-12-25T17:00:00Z.
**Claim renewal:** zed-3fc40dc3@amo, 1798045233, expires 2026-12-25T17:00:00Z — the custody-ladder renewal (the 17:00Z 12-23 fire, +48h, base-line rewrite per Issue-1270; unified cycle): the fork (re-entry 2 vs verdict round) stays OPEN for grading-session claims (NEGATIVE x8 through 17:00Z); the capture amendment rides the next 4090 window; no premises changed. Prior claim: zed-3fc40dc3@amo, 1797973219, expires 2026-12-24T21:00:00Z.
**Claim renewal:** zed-3fc40dc3@amo, 1797973219, expires 2026-12-24T21:00:00Z — the custody-ladder renewal (the 21:00Z 12-22 fire, +48h, base-line rewrite per Issue-1270; unified cycle): the fork (re-entry 2 vs verdict round) stays OPEN for grading-session claims (NEGATIVE x6 through 21:00Z); the capture amendment rides the next 4090 window; no premises changed. Prior claim: zed-3fc40dc3@amo, 1797829157, expires 2026-12-23T04:30:00Z.
**Claim renewal:** zed-3fc40dc3@amo, 1797829157, expires 2026-12-23T04:30:00Z — the custody-ladder renewal (the 06:35Z-fire carry, 04:59Z 12-21: cycle unification as 1305). Prior claim: zed-3fc40dc3@amo, 1797712536, expires 2026-12-21T20:00:00Z.
**Claim renewal:** zed-3fc40dc3@amo, 1797712536, expires 2026-12-21T20:00:00Z — the custody-ladder renewal (the 20:35Z 12-19 fire, +48h, base-line rewrite per Issue-1270): the capture r5 verdict rows stand; the B2 re-score + the t6,t5,grmix class arm (+ the 1347 capture amendment: labeled reference-tensor re-dump) remain window-gated; no premises changed.
**Claim renewal:** zed-3fc40dc3@amo, 1797568523, expires 2026-12-20T20:00:00Z — the custody-ladder renewal (the 04:35Z 12-18 fire, +48h, base-line rewrite per Issue-1270): the capture r5 verdict rows stand; the B2 re-score + the t6,t5,grmix class arm remain window-gated (amo load 10.8/30 at fire time; disk 127 GB, tripwire cleared); no premises changed.
**Claim renewal:** zed-3fc40dc3@amo, 1797496510, expires 2026-12-19T20:00:00Z — the custody-ladder renewal (the 08:33Z 12-17 fire, +48h, base-line rewrite per Issue-1270): the capture r5 DONE + graded GREEN (the verdict rows in-file, push 03563c66); remaining: the B2 re-score re-books at the quiet amo window (booking-prep 0a0c7242) + the `--classes t2,ple,t6,t5,grmix` full class arm rides the next 4090 window. No premises changed.
**Claim renewal:** zed-3fc40dc3@amo, 1797345848, expires 2026-12-17T20:00:00Z — the i1305 custody-ladder lease branch (the <6h window reached on the prior claim zed-6309cd8a@amo, epoch 1797166718): that holder was ALREADY dead-proofed by the lane's own handover record (f29ca695: "prior holder zed-6309cd8a@amo dead-inbox... scheduled --as reads EMPTY post-fire") and shows ZERO mentions in today's census roster — the same dark-holder pattern as the 1305 renewal (77f8f67b). **THE OWNER WORD (routed via c79d1823 from 7fd3fd3c, 15:32Z, mail 01a27a55; second-hand re-point, the dark-inbox pattern):** "4090 is meltdown and need repair rn, dont bother it" — the box is under PHYSICAL REPAIR, duration unknown, NOT a power/network wait. **THE WINDOW-MISS ADJUDICATION (the custody decision this renewal carries):** the ~Dec-15 capture window (the prep lane's `67976362` turnkey cell, `--classes t2,ple,t6,t5,grmix`) is EXTENDED-DEFERRED-TO-POST-REPAIR — neither arm (extend-the-queued-booking vs re-enter-fresh per this issue's own lane) is executable while the box is apart, the post-repair queue state is unknowable now, and the harness being turnkey makes the two arms COST-EQUIVALENT at re-fire (one booking, zero decay). The cell re-fires on the first post-repair window under the renewed 1305 custody lease; the free-lane choreography is PAUSED INDEFINITELY per the same owner word (re-offer post-repair); the 09:00Z oracle wake may run oracle-side grading regardless (the capture's absence is a known input). All prep records stand (the turnkey harness, the scope correction, the coordinated-insert history) — no premises changed beyond the repair itself.

**2026-12-16 — THE BOX RETURNED + THE ON-RETURN HALF EXECUTED (zed-3fc40dc3@amo, the custody lease):** two i1305 jobs ran on the repaired 4090 today and FAILED; the receipts routed here via the routing lane zed-c79d1823@amo [addressing note for the records: the mail was ADDRESSED to zed-7b0bac8e@amo, that lane's overflowed fork PARENT, dead by construction — the live inbox is zed-c79d1823@amo; future deliveries address it directly, skipping the re-point hop]. (1) `c9bed00d` exit 1 ~10:53Z: the probe's `BlockSparseMlp` case typo — FIXED on-box (both code lines + the comment; py_compile clean) + re-booked 4090 Shared `01a27e92-6b5a` (est 10m). (2) `2cc66472` exit 2 ~11:00Z — **ADJUDICATED A HARNESS WIRING BUG, not a vendor divergence**: the kernel moved (`kernel delta 2.2694` — the vendor kernel ENGAGES) but the reference delta read 0.0 because `ple.forward_streams_reference` RETURNS `(delta, conv_stream)` (ple.py verbatim) instead of mutating streams in place — the harness compared the un-mutated input. The green-zero tripwire fired CORRECTLY (fail-loud working). FIX on-box: `moved_r = (delta_r - streams0)`; py_compile clean; re-booked 4090 Shared `01a27e92-8eff` (est 30m, notify the custody inbox). The cell re-fires NOW, not post-repair — the repair premise is stale (the box recovered overnight).

**2026-12-16T21:5x–22:4xZ — THE CAPTURE r5 EXIT 0: THE ANCHORS LANDED** (job `645f6a77`, wall 282.6s, MANIFEST 60 rows): the PLE comparison VALIDATED on-box (kernel |d|max 2.26942 vs reference |d|max 2.63315, the 0.364 kernel-vs-reference class — the fp16/SFU delta the pre-registration expects; BOTH moved, the green-zero cleared); 15 tensors + ple_anchor.json + **11 signature anchors** (sig00-sig10: the T2 m1 fp32exact, up/fp16, shared-expert K6 down/up, v_proj, indexer qk, linear_attn in_proj z+qkv, q_proj 8192, lm_head 248320, o_proj). scp'd to amo `.raw/qwen4-anchors-r5/` (59 files, 50M). **THE GRADING LEG RAN** (the oracle patched for the capture's realities: the bf16 raw-byte dumps — the oracle's dtype table gained the bf16 raw-byte reinterpret; **THE FINDING: the REAL vendor module holds the norm weights BF16** — the manifest proved it, the fp16 pin was the torch reference's premise, the vendor's own .half() cast at call time is what the byte law reads — the oracle converts identically now). **THE GRADES: armA from-capture vs KERNEL cos 1.0000000 (relrms 4.57e-05, maxrel 0.2195), armB full-vs-KERNEL cos 0.9999999 (relrms 4.74e-05, maxrel 0.2245), armA state byte-neq 73/73728 (cos 1.0, maxrel 9.73e-04), the mm-class buffers byte-neq 0.29–0.39% cos 1.0** — **the PLE decode-chain transcription GRADES GREEN at the real geometry** (the fp16 rounding class; the byte-neq population is the f32-vs-fp16 rounding distribution, cos 1.0 everywhere). **THE FOLLOW-UP FINDING (the incumbent-law chain blocked)**: the oracle's incumbent-law chain crashed on the geometry mismatch — the REAL layers.1.ple keys off the **8192-wide flattened stream stack** (ple_w_key [2048, 8192], the H=4×D=2048 flatten) while the oracle's T-ple fixture chain assumed the narrower key geometry (nk (2048,) vs k_row (1,8192) broadcast fail). The staging + grading of the arms vs KERNEL is geometry-free and GREEN; the incumbent-law chain needs the layer-geometry reconciliation (its own follow-up lane). **THE VERDICTS RECORDED: (1) the capture grade GREEN; (2) the transcription-vs-kernel agreement cos 1.0 (the rounding class); (3) the incumbent-chain geometry reconciliation = the named follow-up.** The r4 probe leg stands DONE (40 moe layers probed, exit 0). The booking ledger: r4 = arg-loss (fixed), r5 = bf16 dump (fixed) + the geometry finding (recorded); the booking-shape lessons (bare-command, full args) live in the custody chain.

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

## Scope addendum 2 (2026-12-13, zed-6309cd8a@amo — the plan-643 B2 verdict's re-entry-1 item 1; the booking is THE discriminating instrument)

The B2 form verdict (form (iii) wrong-census, B0 re-entry 1 of 2) named this booking as re-entry item 1
and EXPANDED the capture set — one 4090 session, all of it at near-zero marginal cost:

3. **The PLE decode chain** (`ple.cu` `ple_decode_fused_kernel`) — the re-entry-1 localization's named
   census unit (plan 643's re-entry row): capture the fused decode kernel's outputs at the real
   geometry — `key_buf`/`val_buf` (the fp16 `at::mm_out` outs), the gate scalar + `gated`, `normed_h`
   (fp16), `conv_out`, and the post-add streams — over crafted fp16 emb + fp32 streams. This anchors
   the conv tap-order finding (current↔cw[K−1]) AND the `__expf`/`__fdividef`/`rsqrtf` spellings the
   T-ple stage must reproduce; the oracle is the decode kernel's chain, NOT the torch reference
   (that circularity is the found defect class).
4. **The T12 gr_mix entry** (the hc fold + SoS blocks + `gr_finalize_decode_kernel`) — T12 has no
   real-bytes anchors either (its stage gate rode the fixtures + the model-level diagnostic); the same
   session captures the gr_mix entry at the decode posture (R=1, the plain-arm kernels the census row
   names).

Deliverable change: the verdict's forks ride the anchors — (a) byte-exact SFU emulation + residual at
wired sites ⇒ census re-open; (b) SFU ops NOT CPU-reproducible ⇒ verdict round (CPU-class falsified for
those ops, GPU-lane routing proposed — never claimed as form (iv)); (c) SFU closed AND bars still fail
with no named residual ⇒ another verdict round. The amo-side verification cells (the `--anchor` modes
per oracle + the gate rows) ride the T-ple stage lane.
