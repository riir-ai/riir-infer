# Issue 1366 — lane intel: the D4 lattice-VQ challenger class for the Q8KV family (B610 handoff, no work item of its own)

**Status:** INTEL — a routed record, not a work order. Nobody executes without claiming. Filed 2026-12-24 (zed-amo-b610-softspace@amo, from riir-refine Batch 610 / Plan 594 / Research 600's lane-intel half — the batch's own plan task: "file the KV-VQ challenger lane note to riir-infer … a sibling docs:/issue, never a code edit from this repo").

**Routed-to:** the Q8KV lane (Issue 1211's owners) decides if/when a challenger arm is worth a cell — this file is a POINTER, held by no lease.

## What this is

riir-refine Batch 610 transcribed the **D4 dual-shell lattice KV pack** (`kv-4d-lattice-d4-dualshell-pack`, `entries_gpu_226`, kernel_opt) from libdense/softspace-local-ai @ `7c6ca829` (Apache-2.0): nearest-D4 (Conway–Sloane fastpath: round + worst-gap parity nudge) + parity-preserving clamp + a dual-shell 0.5×/1× pack into **exact 16 bits = 4.0 bits/elem** with the 4th lane's LSB recovered algebraically (`(u0^u1^u2)&1` on the even-parity lattice) and the recovered bit spent on the shell selector. The measured G2 bar on the batch's own fixtures (the source-faithful chain: FWHT-4 pre-rotate → group-32 minimax scale on the rotated values → dual-shell D4 pack; decode un-rotates): **D4-chain MSE 6.26e-2 vs the Q4_0 scalar 1.96e0 = 31.4× MSE reduction at the same rate** on KV-like post-RoPE-class rows (per-channel massive activations, every 8th channel 10×) — OUR fixture's number, provenance never a portable claim; the anti-regime arm shows the advantage collapses to ~0 on outlier-free uniform rows. The source's own claimed 1.964× is never cited as evidence (the transcription law; the source's receipts are self-reported, pseudonymous 2-commit repo, AI-slop wrapper — quarantined).

## Why it maps here (and nowhere else)

- **Substrate owns KV quant.** The Q8KV FOSCAR fold family (Issue 1211, T3 closed PASS at geomean 0.9360×; T6's lane-level law: "the Q8KV family on Metal is bandwidth-governed, not ALU-governed") is THIS repo's lane; katgpt-rs is upstream of the engine, riir-refine is developer tooling. The mapping is riir-refine Research 600's own: "an UNMEASURED challenger arm for the Q8KV lane's quality/retention axis … routed to riir-infer, never katgpt-rs."
- **The published class** (lineage carried in Research 600, no newness claim): KVQuant (arXiv:2401.18079), CommVQ (arXiv:2506.18879), VQLLM residual VQ (ENLSP-IV'24), vLLM RFC #75463 "VecInfer" framing (sub-FP8 KV options are scalar quantizers; VQ is the challenger class), QuIP# (E8 lattice, weights), AQLM (additive VQ). The D4 pack is an INSTANCE of that published class.
- **The retention law binds any cell:** the Q8KV family's promotion law is the **lossy-surface per-family conditional retention** rule (riir-infer AGENTS.md; Bench 1211's retention reads) — a VQ@4bit arm would gate on deployed-path behavior (per-family retention), never bit-identity or aggregate NLL alone. The FP8-KV retention datum recorded 2026-12-23 (riir-refine `.distill/001` picom-codenv row @ `2da72d64`: FP8 KV suite −0.6% vs BF16) is the current family anchor.
- **The bandwidth-governed caveat is the honest risk:** Issue 1211's T6 law says only load-SHAPE changes move this family. A VQ@4bit arm changes the load shape (4 bits/elem vs 8 — halving the KV bytes), which is exactly the lever the law names; the MSE-at-rate is the quality half, the decode-kernel rate is the perf half, and both must pass the family's own gates (T3's geomean bars + retention) before any posture claim.

## What a future cell would look like (sketch, not a plan)

1. A `--q8kv-vq` ablation arm off the existing `launch_q8kv_attention` seam (the demote-literal pattern the family already uses), POC-first on the 0.8B dense control, then the folded league checkpoint.
2. Bars pre-registered per the calibration-gate skill: retention (per-family conditional, the lossy law) + T3-class geomean on the family's shapes + the Issue-940 fold-order discipline for any sync-crossing reduction.
3. The D4 unpack is branch-light arithmetic (zero LUTs) — a Metal decode kernel is plausibly cheap, but the T6 bandwidth law predicts the win comes from the HALVED KV bytes, not the ALU path.

Not claimed, not scheduled, no lease. If the Q8KV lane takes it up, claim here first per the standing law.
