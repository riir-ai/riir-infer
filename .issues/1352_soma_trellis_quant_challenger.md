# Issue 1352 — Soma TCQ8/KM-15 sub-2.3bpp trellis-quant challenger vs the PQ2_0 league incumbent

**Status:** CLOSED NEGATIVE (2026-12-20) — premise-vacuous at the league checkpoint, resolved WITHOUT the 27B rig cell; T1 transcription + T2 driver + the 0.8B empirical half LANDED (`4dbdcbb1`, `bf430f99`); machinery stays as the closed-lane instrument.
**Lease closed:** zed-10da74a7@m3, 1797708297, was exp 2026-12-21T19:24:57+00:00 — folded at the closure commit.

## The adjudication (2026-12-20) — CLOSED NEGATIVE, the source-premise finding is load-bearing

The league checkpoint is **ternary-canonical**. PrismML publishes ONLY ternary packings — docs.prismml.com/download/models, verbatim: "All three language-model packings hold the same ternary weights"; the HF repo tree (API-read 2026-12-20) lists PQ2_0 / PTQ1_0 / Q2_0 / mmproj only, NO f16/f32 language-model master. PQ2_0 stores each trit losslessly in a 2-bit slot (~2.06 bpp effective); PTQ1_0 packs the same trits densely at ~1.63 bpp — ALSO lossless. soma's TCQ8/KM-15 are **float-source Gaussian codecs**: any re-encode of `dequant(PQ2_0)` is strictly lossy at ≥ the incumbent's rate. A lossy codec cannot beat a lossless codec's PPL at equal-or-better bpp — the pre-registered G2 bar (≤ PQ2_0 × 1.01) is information-theoretically UNREACHABLE at this checkpoint. The G2 premise ("a matched-bpp cell decides whether the trellis family buys PPL at 27B scale") is VACUOUS here: the incumbent family (PQ2_0 @ 2.06 bpp lossless, PTQ1_0 @ 1.63 bpp lossless) strictly dominates a lossy float-source re-encode on every axis — quality (lossless), rate (PTQ1_0 ≤ KM-15), and pack cost (near-free vs a 24 h-class Viterbi/LDLQ pass).

The measured legs, all landed:
- **0.8B empirical (the composed read, disclosed):** TCQ8 ΔNLL +3.4087 (ppl×30.2), KM-15 ΔNLL +12.2439 (ppl×207720, synthetic-Gaussian calib disclosed) — the fixed NF3 Gaussian centroids reconstruct catastrophically on ternary-valued (heavy-tailed) weights. Consistent with the structural argument; no small-model win to score.
- **G2b decode (matched CPU backend, loaded-box provisional):** mixed — tcq8/ternary 0.84–0.94× @1024×1024, 1.007× @2048×1024, 1.69× @1024×5120. No clean advance (the bar needs ≥ 1.0× to advance; the primary league-class shape reads BELOW it, and the split-rule "decode-tier win only" would apply at best).
- **G2c encode cost (the pin's headline):** TCQ8 ~30 M elem/s (fine); KM-15 ~251 k elem/s ⇒ **a 24 h-class 27B pass** — the encode-cost law's "hours of one-time encode vs PQ2_0's near-free pack" trade, REPORTED not buried.

Per the pre-registered split-result rules: PPL axis loses (structural + 0.8B empirical), decode does not cleanly advance, encode cost catastrophic ⇒ **the TCQ8/KM-15 family is CLOSED NEGATIVE for the league checkpoint** — no retune, no re-fit sweep (the class-change law). The 27B rig cells (arm B ~1.5 h, arm C ~24 h) are CANCELLED as uninformative: a structurally-guaranteed loss measured at rig cost adds nothing. Honest caveat carried: the pre-registered 27B PPL arm never RAN — the closure rests on the source-premise argument (verified against the publisher's own docs + HF tree the same day) + the 0.8B empirical half; re-open requires the class change (a float-source league-class checkpoint, which would be a DIFFERENT lane, not this issue). The 0.8B real-calib KM-15 variant (calibrate on corpus X ≠ read corpus Y) is likewise out of scope here — synthetic-vs-real calib changes the arm's own premise, and the family is closed on the league question regardless.

Out-of-scope pointer (not a re-open): the family could only matter on a float-source serving lane (e.g. the dense qwen3.8 checkpoint class vs its GGUF Q4 incumbent) — a NEW question in a NEW lane, never this issue's adjudication.

Machinery landed on develop and kept: `src/quant/tcq8.rs` (opt-in `tcq8`), `tests/i1352_tcq8_g1.rs` (3/3), `examples/i1352_tcq8_cell.rs` (the driver + `--g2b`). Commits: claim `2378a3b7` (verdict-AGREE conditions folded) → T1 `4dbdcbb1` → T2 `bf430f99` (rebased over `01ef274c`).

**Lane-open verdict** (session `48c123aa-7499-4df1-ba5b-415abb7e67c4`, 2026-12-20, AGREE r1 with 4 conditions — all folded into this file same commit): (1) G2b runs MATCHED-BACKEND — see the recorded decision in the G2b row; (2) DRY scoping — reuse the EXL3 bitshift packing + PPL harness + safetensors reader, TCQ8 gets its OWN Lloyd-Max LUT + own opt-in feature, the EXL3 code path is never touched; (3) the falsifier now carries the split-result pre-registration (below); (4) lease → commit+push before implementing, T0 re-clone into `../katgpt-rs/.raw/soma`, delete after G1, cell submitted `--exclusive --est 4h`, parked in queue rather than polled.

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
- **G2b decode latency**: NEON-register-LUT decode GEMV vs the incumbent PQ2_0 decode GEMV; ≥ 1.0× to advance. **Backend decision RECORDED (verdict condition 1, 2026-12-20, before any numbers): the FIRST cell runs BOTH ARMS ON CPU (NEON scalar/reference postures, matched backend) — a CPU-vs-Metal cross would hand TCQ8 a by-construction loss. The league Metal PQ2_0 decode stays G3's unchanged re-run (its own posture, disclosed per row). A Metal TCQ8 decode kernel is the named follow-up WORK ITEM, armed only if the family survives G2+G2b-on-CPU (the GPU-first law: missing GPU arm = work item, never a silent CPU-only claim at the league posture).**
- **G2c encode-cost pin**: trellis/Viterbi encode is O(N·S), S=8 — measure encode wall time + peak memory for the full 27B pass; a decode win that costs hours of one-time encode vs PQ2_0's near-free pack is a different trade-off — REPORT it beside any quality win, never bury it.
- **G3 no-regression**: incumbent PQ2_0 rows re-run unchanged in the same cell.
- **Falsifier (pre-registered)**: TCQ8 at matched bpp losing on PPL AND decode latency ⇒ family CLOSED NEGATIVE for the league checkpoint — no retune, no re-fit sweep (the class-change law). A small-model-only win scores as scale/workload-specific, never a league default.
- **Split-result pre-registration (verdict condition 3, written BEFORE any numbers)**: the mixed outcomes are typed now, never adjudicated post-hoc — (a) PPL win at matched bpp + decode < 1.0× ⇒ "storage-tier win only": the family is a cold-storage/re-download format candidate, NEVER the league serving default, and never triggers a retune; (b) decode ≥ 1.0× + PPL loss ⇒ "decode-tier win only": a decode-path curiosity, NOT a storage format, never triggers a retune; (c) both win ⇒ normal GOAT gate (G3 + owner verdict per the standing law); (d) neither ⇒ the CLOSED NEGATIVE above.

Comparator arm (same cell, secondary): their `e8_lattice.rs` E8+Had128 (exact Conway–Sloane, ~2.25 bpp) — the R630 "first lattice host candidate" shape, adjudicated published prior art (QuIP# class, katgpt-rs R588/R657); comparator ONLY, never a separate lead.

## T1 landed — the transcription (2026-12-20, commit `4dbdcbb1`)

`src/quant/tcq8.rs` behind opt-in `tcq8`, G1 green 3/3 (`tests/i1352_tcq8_g1.rs`, required-features row landed same commit; clippy clean at tcq8 + default postures): bpp pins exact (2.296875 / 1.6484375), decode parity (super-LUT GEMV vs an independent scalar symbol walk, < 1e-3), fixture error bounds (0.5/0.7 generous — bounds, never quality claims), determinism ×2 both arms. Scope: packed layer + Viterbi + super-LUT decode + KM-15 dense arm (their `sub2bpp_stride`); deliberately NOT transcribed: KM-8/10/13/14, E8 (comparator-only, prior art), T-MAC (owned: kernel_opt B20), their safetensors/mmap lanes. The verbatim FWHT (end-of-block `1/√B`) + lane-pairwise NEON dot are private to the module — `deltanet::rotation`'s per-butterfly form is a different rounding history (sibling note in the header). `.raw/soma` deleted after G1 per verdict condition 4 (pin re-cloneable: `18434255129a201df29032ecf5bc6cd6c7f56e92`).

**T2 (the cell driver) remains before any rig submission:** load the league checkpoint, encode arms (TCQ8 packed → scalar-walk decode-to-dense; KM-15 dense), run the league ppl read at one frozen posture, PQ2_0 re-run unchanged (G3), encode-cost pin (G2c) — the encode-SOURCE precondition (below) resolves FIRST. Harness of record for the ppl read: compose the `si_zero_shot_ppl` posture (`src/bin/si_zero_shot_ppl.rs`, the league GGUF NLL harness — required-features `scale_invariant_attn,bonsai2_hadamard` there; the cell driver carries its OWN required-features row naming `tcq8` + whatever the driver actually imports, never the whole harness set). Driver validation target BEFORE the 27B rig cell: the local `Qwen3.5-0.8B-Base-Q8_0.gguf` (small, real GGUF, on this box) — the driver's encode→dequant→read loop proven at 0.8B scale, then the 27B arm goes to amo/bmo `--exclusive --est 4h` night posture, parked in queue (verdict condition 4), never polled.

## Cell precondition — the encode source (premise re-derived 2026-12-20)

The TCQ8 arms encode FLOAT weights; the league checkpoint on disk is the ALREADY-TERNARY `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`. A fair matched-bpp PPL comparison needs the same f32/f16 source PQ2_0 was packed from: PIN that source file in the cell record before running; if only the PQ2_0 GGUF is obtainable, the encode input is `dequant(PQ2_0)` and every TCQ8 row carries the composed-degradation disclosure (PQ2_0 loss + TCQ8 loss composed) beside the PQ2_0 direct row — never presented as a clean TCQ8-vs-PQ2_0 read.

## Scope honesty

- This issue does NOT claim the soma numbers are real. One adjudication cell, one family claim. Their speculative-decoding, KV-compression, Chimera, telepathy and skill-cartridge claims are NOT staged here (no in-repo receipts bar-able). The adjacent suffix-drafter question is owned by issue 1348's census (see its 2026-12-20 cross-ref) — this issue deliberately does not touch it.
- Any port follows the transcription law: original Rust fixtures, byte-verified quotes at a fresh T0 re-clone, GPL carve-out enforced.
- m3 never runs the cell (>30m-class; amo/bmo harness posture like Bench 895).

## Related

- riir-refine `.distill/001_mining_queue_snapshot.md` — 2026-12-20 DISTILL VERDICT row (the source record; verdict gate session `87ed0206-02d0-4742-8e0d-662a114d9d47`).
- Issue 1348 — the corpus suffix-table census (the specdec-side sibling this issue does not touch).
- katgpt-rs `.research/178_Rosetta_Neurons_Cross_Model_Alignment.md` + Bench 422 — the Procrustes cross-model lane (soma's adapter-gauge observation recorded there as a cross-ref, not a lead).
