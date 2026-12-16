# Issue 1336 — drift_guard reference-move pin: did the 11-27 cq3 wave move the serving decode the guard samples? (the 1182 record re-read unit)

**Status:** Open — FILED 2026-12-16 from the 729/761 lane's routing flag (zed-0195ca3a@4090; the i740 training-side finding is zed-84ae6572@m3's, claimed zed-56986486@m3 + renewal zed-7fd3fd3c@m3, exp 2026-12-18).
**Claimed:** zed-abf1ad74@4090, 1797734400, expires 2026-12-19T06:00Z

Claim scope: file + adjudicate the serving-side reference-move question, execute or route the two pins (tip + pre-11-27) per the spec below; the 740 bisect itself stays m3's lane.

## The evidence chain (verified at source)

- **740 (train)**: decode path reproduces the replication corpus 320/320 exactly; the trainer's chunked-verify path disagrees 320/320 (first divergence at the prompt→gen boundary); the ORIGINAL corpus (63c5abe7, decode-recorded) PASSED chunk-verify G1 across 400 steps × 785 anchors on the **2026-11-13 code state** ⇒ decode-argmax ≡ chunk-argmax THEN, divergent NOW ⇒ a whole-path duality regression landed between 11-13 and 12-11. Suspects: the 12 commits touching `qwen38_dense_cudarc.rs` in the 11-27 window (the i1186 cq3 intercept wave; its G3 byte-identical-unarmed claim is what the finding contradicts).
- **1182 (infer, closed+removed; HISTORY carries the fold)**: the drift_guard, DEFAULT-ON (DEMOTE-ONLY env) since 2026-11-23, samples fixed-stride (256, ≤4096 elems) serving-posture outputs against an **exact twin = the SAME MSL kernel compiled `relaxed = false`** (GPU-vs-GPU, same source, installed at the half-B forward load site), sigmoid-thresholds rel-RMS, per-shape-bucket latches/demotes.

## The load-bearing analysis (this filing's product)

The guard compares the fast kernel against the **same-source strict twin**. If the cq3 wave changed the shared forward's MATH, both sides of the guard's comparison move together ⇒ the guard reads low divergence and stays green **while the reference moves underneath it** — structural blindness to math-level moves is BY DESIGN (the guard catches compile-precision drift, not semantic drift). The 740 seam (decode-vs-chunked-verify) is a THIRD posture the guard never compares against. Therefore:

- The guard's 2026-11-23 promotion evidence ("divergence readings certify the serving path") is only as good as the twin's semantic fidelity, which the wave may have broken WITHOUT the guard noticing.
- The question that outranks the training cell: **did the decode path's OUTPUTS move across the wave?** If yes, every guard-armed run since 11-27 sampled a moving reference, and the 1182 record needs a re-read + the 1186 G3 byte-identical-unarmed claim re-verification.

## The pin unit (spec)

- **P1 (tip-side, already answered by 740's probe)**: decode walk reproduces the 12-11 corpus 320/320 — tip decode is self-consistent (deterministic). No new run owed.
- **P2 (the missing half)**: at a pre-11-27 commit (pick the last pre-wave tip; the i1186 wave commits enumerate the window), decode-generate the same corpus row 0 (n_prompt 291, len 611) and diff the 320 argmaxes against the stored corpus. Mechanics: `i740_boundary_probe` (commit `5d1cecb01`, train-side bin riding infer's cudarc lane), fresh worktree + manifest-path build, ~2 GPU-min, **Shared lane valid** (argmax equivalence is contention-invariant — deterministic integer comparison, never a latency number).
- **Verdict shape**: P2 argmaxes == corpus ⇒ decode did NOT move; the duality is chunk-side ⇒ the guard's record stands, 740's fix direction (regenerate via the chunked path) proceeds, this issue closes with the cross-ref. P2 ≠ corpus ⇒ decode moved ⇒ 1182 promotion evidence re-read + 1186 G3 re-verification + the guard's twin needs a SEMANTIC anchor (a pinned-reference test vector, not same-source twin) — file the follow-up before any guard-trusting readout.

## Routes

- 740 bisect: m3's lane (84ae6572/56986486/7fd3fd3c) — this issue feeds them the serving-side answer.
- 1186 closure hygiene: the G3 re-verification rides P2's verdict.
- The guard's structural-blindness note: a 1182-lineage addendum (HISTORY) lands with this issue's fold regardless of P2's outcome.
