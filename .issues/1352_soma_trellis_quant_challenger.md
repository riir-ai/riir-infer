# Issue 1352 — Soma TCQ8/KM-15 sub-2.3bpp trellis-quant challenger vs the PQ2_0 league incumbent

**Status:** OPEN — staged league lead from the xirtus/soma distill (riir-refine `.distill/001_mining_queue_snapshot.md` 2026-12-20 row); source numbers are UNVERIFIED internal receipts; cell NOT scheduled — bars + falsifier pre-registered below; >30m-class cell, amo/bmo harness posture only, never m3.

## Provenance

Source `github.com/xirtus/soma` ("Soma RSI — a Local, 4-Tier Living AI Body & Microkernel Encephalon"), clone `katgpt-rs/.raw/soma` @ `18434255129a201df29032ecf5bc6cd6c7f56e92` (HEAD 2026-12-15, active), REMOVED at the distill filing commit — batch T0 re-clones at mine time. License: `crates/soma-runtime` Apache-2.0 (SPDX headers read on every cited file); `egm/` + `packages/soma-harness` GPL-3.0-or-later — transcription-only carve-out (never a dep, never a vendored row). Their own integration receipt discloses the 14 newest quant modules were restored from an untracked dirty worktree (thin git history on exactly these files; 334 release tests green). Evidence level per their press doc: internal experiment receipts with run IDs in issue #70 comments, "not peer-reviewed". This issue ADJUDICATES one family claim; it does not adopt anything.

## The lead

QTIP-style trellis quantization as a challenger family to the ternary PQ2_0 league incumbent:

- `TCQ8` (`crates/soma-runtime/src/tcq8_trellis.rs`, ~2,145 lines): 8-state Ungerboeck bitshift trellis over Lloyd-Max 8-level centroids, 64-weight blocks, `2.297 bpp` (2-bit `(b,q)` symbols + 3-bit init state + BF16 RMS scale per block), exact linear-time Viterbi encode, decode = 3 bitwise ops + 8-entry register LUT + NEON FMA. Ships a runnable `#[test]` microbenchmark ("T-MAC Zero-Mul Ternary GEMV (1024x1024, 1.58b)" — prints measured µs; the ~433 µs figure quoted publicly is NOT hardcoded in-tree).
- Claim of record (their press doc, IN-tree at `docs/press/2026-12-12-soma-state-of-the-union.md`): "KM-15 at 1.648 bpp matches Q4 within 0.008 [PPL]"; "KM-18 1.898 bpp, 32.4% lower MSE than GGUF Q4". ⚠ HEARSAY-LABELED: measured on SMALL models (0.5–1.5B, Qwen2.5-Coder-0.5B / Qwen3), M5 hardware; the per-model run receipts live in issue #70 comments OUTSIDE the pinned tree. The in-tree P18 recipe JSONs pin the trellis MATH bit-for-bit, not the PPL claims.
- Their own honest negative on record: the `Hadamard-rotation-before-low-bit-quantization` branch FAILED (their integration receipt, branch h891f6, one run on Qwen3-0.6B, gate failed, PR closed). Weak evidence (single model, single run) — recorded as caveat intel touching QuIP#/EXL3-style Hadamard preprocessing, not actionable.

## Why this lane (league delta)

Our league checkpoint is Bonsai-2.5-27B ternary PQ2_0 (ternary + g128 Hadamard fold). TCQ8 is a DIFFERENT family (scalar/residual trellis + per-block scale, no Hadamard in their shipped path). The published comparison class — QTIP trellis (arXiv:2406.11235) vs EXL3 trellis codes vs QuIP# E8 — is exactly the sub-3bpp end where PQ2_0 lives. A matched-bpp cell decides whether the trellis family buys PPL at 27B scale.

## Pre-registered bars (cell spec, if ever scheduled)

Cell: encode a fixed Bonsai-2.5-27B eval slice (league corpus) with TCQ8 at matched bpp to PQ2_0; run the league ppl cell (same harness posture, one frozen read).

- **G1 parity**: TCQ8 decode bit-exactness vs their recipe semantics on a fixture — port the FIXTURE (their parity test's shape), never the code (transcription law, original Rust fixtures).
- **G2 quality**: the cell runs TWO arms, each disclosed with its own bpp — (a) TCQ8-class at its native 2.297 bpp, (b) a KM-15-class 1.648-bpp arm — each compared against PQ2_0 at PQ2_0's MEASURED effective bpp on the same slice; the bpp delta is disclosed per row (a matched-bpp claim names both numbers). Bar: PPL(arm) ≤ PPL(PQ2_0@its-bpp) × 1.01 × (bpp-delta-adjusted) to advance; every row quoting their "matches Q4 within 0.008" must carry the small-model hearsay label.
- **G2b decode latency**: NEON-register-LUT decode GEMV vs the incumbent PQ2_0 decode GEMV at the league Metal posture; ≥ 1.0× to advance.
- **G2c encode-cost pin**: trellis/Viterbi encode is O(N·S), S=8 — measure encode wall time + peak memory for the full 27B pass; a decode win that costs hours of one-time encode vs PQ2_0's near-free pack is a different trade-off — REPORT it beside any quality win, never bury it.
- **G3 no-regression**: incumbent PQ2_0 rows re-run unchanged in the same cell.
- **Falsifier (pre-registered)**: TCQ8 at matched bpp losing on PPL AND decode latency ⇒ family CLOSED NEGATIVE for the league checkpoint — no retune, no re-fit sweep (the class-change law). A small-model-only win scores as scale/workload-specific, never a league default.

Comparator arm (same cell, secondary): their `e8_lattice.rs` E8+Had128 (exact Conway–Sloane, ~2.25 bpp) — the R630 "first lattice host candidate" shape, adjudicated published prior art (QuIP# class, katgpt-rs R588/R657); comparator ONLY, never a separate lead.

## Scope honesty

- This issue does NOT claim the soma numbers are real. One adjudication cell, one family claim. Their speculative-decoding, KV-compression, Chimera, telepathy and skill-cartridge claims are NOT staged here (no in-repo receipts bar-able). The adjacent suffix-drafter question is owned by issue 1348's census (see its 2026-12-20 cross-ref) — this issue deliberately does not touch it.
- Any port follows the transcription law: original Rust fixtures, byte-verified quotes at a fresh T0 re-clone, GPL carve-out enforced.
- m3 never runs the cell (>30m-class; amo/bmo harness posture like Bench 895).

## Related

- riir-refine `.distill/001_mining_queue_snapshot.md` — 2026-12-20 DISTILL VERDICT row (the source record; verdict gate session `87ed0206-02d0-4742-8e0d-662a114d9d47`).
- Issue 1348 — the corpus suffix-table census (the specdec-side sibling this issue does not touch).
- katgpt-rs `.research/178_Rosetta_Neurons_Cross_Model_Alignment.md` + Bench 422 — the Procrustes cross-model lane (soma's adapter-gauge observation recorded there as a cross-ref, not a lead).
