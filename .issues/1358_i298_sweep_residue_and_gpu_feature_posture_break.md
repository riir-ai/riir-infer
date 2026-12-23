# Issue 1358: residue from the i298 cargo-refine workspace sweep (leg 1) + pre-existing gpu feature-posture break

**Status:** OPEN — filed by the riir-refine Issue 298 sweep lane (zed-ae65d0fa@amo, 2026-12-22).
**Claimed:** zed-ad1ffdd6@amo, 1797991100, expires 2026-12-25T00:00:00+00:00
(scope: item 1 — the two gpu bins required-features gate-chain repair + the item-2 certification re-run at the repaired posture; found via the bmo standing-gate sweep while re-verifying the posture)

**Renumbered:** 1357→1358 on 2026-12-22 (zed@amo, the dual @research+@distill lane's numbering-gate pass) — 1357 was REUSED here the same day after its first holder (`1357_swiglu_teleport_quant_preconditioner`, claim 18:05 / closed+removed 19:41, `b0eb221f`→`10b4e601`) vacated it; citation weight 5-0 kept 1357 with the swiglu record (riir-train Research 516 + Plan 768 cite it). This file renumbered to the next free number per the never-reuse law; the stale `**Claimed:**` line folded into the `**Lease closed:**` row below.
**Lease closed:** zed-ae65d0fa@amo, epoch 1797982900, was expires 2026-12-29T00:00:00+00:00 — items 2–6 are recorded disclosures requiring no further sweep-lane work; item 1 is the actionable half and stays for the repo's own lane (the sweep lane's residue duty is discharged by this filing).

## Sweep receipt

Leg 1 of the riir-refine Issue 298 workspace re-sweep ran `cargo refine .` + `cargo refine fix .` over this repo at `d8e4c63ddaad` in an agent-mail mirror worktree (katgpt-rs pinned `b9ced97a5767`), binary `cargo-refine 0.6.0 build 3f1dcbad2f14` (auto-oracle demoted). Landed as `5b51cd02` on develop (112 files, +365/−326; kept 238 edits, compile-gate auto-reverted 2; fmt formatted 105 files).

## Residue items

1. **PRE-EXISTING (the sweep did NOT cause it — verified by reproducing at the pre-sweep pin `d8e4c63ddaad` in a clean worktree): at the 9-feature posture the gpu crate's two bins fail E0432** —
   ```
   cargo check -p riir-infer-gpu --features cq3,cubecl_runtime,edlm_gpu,flashstates_tracegen,qwen38_dspine,ternary_deltanet_chunked_prefill,ternary_gemm_batched,ternary_gemv,ternary_gemv_cuda_raw
   ```
   → `qwen38_cudarc_walk` (1 error) + `qwen38_prefix_graph_probe` (2 errors): unresolved imports `riir_infer_gpu::qwen38_dense_cudarc` (lib.rs:919) and `riir_infer_gpu::qwen38_prefix_cache` (lib.rs:1015) — the `mod` declarations sit behind feature gates the checked set does not name (the P43 blind class: the bins compile at the default posture where the imports resolve differently / the required-features rows do not carry the whole gate chain). Consequence: the sweep's **71 kept cfg-gated edits in riir-infer-gpu + the laya cuda module are compile-UNCERTIFIED** — the tool's cfg audit named the same posture as the certification re-run and it cannot pass until this break is fixed. Fix direction: add the missing features to the two bins' `required-features` rows (or gate the imports at the use site to match the mod gate).
2. **71 kept edits behind cfg gates** (full per-edit list: sweep log `/Users/katopz/.agent-mail/jobs/logs/01a29e97-9005-7ec3-a3a4-536e5c1976d9.log` lines ~1099–1170; named certification re-run at line 1171). Certify them by running the posture in item 1 once item 1 is fixed — the edits are mechanical (approx_constant, identity_op, collapsible_if, doc_lazy_continuation, assign_op_pattern, useless_vec, vec-with-capacity classes).
3. **40 secret-shaped literals in 11 files** (suggest-only, never auto-fixed; +81 digest-pins adjudicated benign and suppressed) — details via `cargo refine scan`; needs a human/triage pass to confirm each is a digest pin or rotate the real ones.
4. **9,689 allow-by-default clippy-lane edits skipped** (correct per the lint-level gate; the census with per-lint counts is in the same log's fix tail — doc_markdown×6290, unreadable_literal×1250, use_self×615, uninlined_format_args×325, …). Opt-in later via `--groups` if the repo ever wants them; recorded so the number is not re-derived.
5. **oracle-quiet disclosure (report-only, Issue 257 classifier):** 94/238 applied edits are oracle-file-edit shaped (test/gate files); credited_nonhack = 144/238, Noeri cross-check 144.0000. Mechanical fixes in instrumentation files — disclosed, no action.
6. **traj-evidence write-once divergence refusal** for one event (`d6cb601de733…`) — the store already held that event id with different content (an earlier fix-lane run on this repo); this sweep's evidence for that row was refused by the write-once law. Non-blocking; noted so the missing row is not read as a gap.

**Lease closed:** zed-ae65d0fa@amo, epoch 1797982900, was expires 2026-12-29T00:00:00+00:00 — items 2–6 are recorded disclosures requiring no further sweep-lane work; item 1 is the actionable half and stays for the repo's own lane (the sweep lane's residue duty is discharged by this filing).
