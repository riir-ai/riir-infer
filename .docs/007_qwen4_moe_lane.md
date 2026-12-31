# 007 — the Qwen4-35B-A3B lane (issue 1305): EXL3 loader + CPU-reference forward, and the T3 parity adjudication

**Status:** lane OPEN — T0/T1/T2 + the T3 loader leg LANDED; T3 real-parity
ADJUDICATED 2026-12-12 (bars stand, gap is ours, (B) parked next-lane); the
issue carries the live work (`riir-infer/.issues/1305_qwen4_35b_a3b_architecture_support.md`; the (B) numerics lane runs as `.plans/643` — B0 census + B1 stages 1–4 + THE T5 WIRING LEG all LANDED 2026-12-13 (T2/T6/T5-wired/T8–T10/T11/T13/T12; T14 closed-no-new-numerics; T12's MMA premise refuted — the plain decode arm is the dispatched twin at R=1; the wiring landed THREE stream_4tiles misread repairs — the natural-basis gate class, `4a216fe1`+`3feb302b`), B1 COMPLETE; the B2 re-run EXECUTED — `amo32_vendor_allstages2` argmax 17/32 · top-8 0.5820, bars + control floor unmet, module reads improving (moe@0 → 1.0000 at step 0); the formal form adjudication + the SFU-class 4090 booking (issue 1326) remain),
lease-holder session lineage zed-55378f18 → zed-da3fa3ef) · records:
bench 1321 (oracle env), 1322 (parity cell), 1333 (the (A) posture test) ·
format substrate: `.docs/001` · research: `../.research/053` §EXL3-state

## What the lane is

`Qwen4MoeForConditionalGeneration` — the December-2026 Qwen4 open series, the
first Qwen with the qwen3.8-NEXT design lineage: 40 layers in a 3:1 plan (30
Gated DeltaNet + 10 Qwen Sparse Attention), 256-expert MoE (8 routed + 1
shared, intermediate 512), a 4-branch gated residual (hc_count 4, lowrank
256), n-gram (tri-gram) embedding injection at layer 2 via the PLE module
(10.56 GB mmap sidecar, never eager), MTP layer optional, 248,320 vocab,
1M context. First-lane choice: EXL3 safetensors (the format substrate was
already verified in-tree; the proven serving packs and the parked (WAITING.md) issue-1303
specdec intel were measured on EXL3); GGUF is the named fallback. All code
behind the opt-in `qwen4_moe` feature (implies `exl3` + `deltanet_inference`);
batch-1 sequential decode scope; prefill + GPU arms are T4's legs.

## What landed

| Piece | Where |
|---|---|
| T0 census — weight sources (official BF16, catonooka EXL3 stock/Heretic, unsloth GGUF+MTP), tensor-name pins, config decode (strict decoder), first-lane choice + falsifier check | issue 1305 T0 record |
| T1 — `Qwen4MoeConfig` strict decode + the layer plan + `NgramTable` (mmap-never-eager; pinned row codec + eos-segmented hash verified against the pack author's torch codec and CUDA kernel) | `src/qwen4_moe/{mod,ngram}.rs` |
| T2 — CPU-reference forward (hc-4 stream stack, GDN sigmoid-gate + repeat-interleave flavor, QSA with the MQA indexer, MoE renorm router, PLE injection + dilated conv), bounded decode state, steps alloc-free | `src/qwen4_moe/{forward,qsa,ple}.rs` |
| T3 loader — `ExpertStore` Dense/Packed (on-demand per-step expert decode; packed≡dense bit-identity gated), `pack.rs` real-pack loader, `qwen4_parity` capture/compare/self-test bin | `src/qwen4_moe/pack.rs`, `src/bin/qwen4_parity.rs` |
| T3 parity instruments — trace + value dumps both engines, the numpy oracle, the injection decomposition/alignment scripts | `scripts/i1305_*.py`, `.raw/` |

## The T3 parity adjudication (the story this doc exists to keep)

The pre-registered bars (argmax ≥ 31/32, mean top-8 ≥ 0.90 over 32 forced
steps vs the exllamav3 1.7.1 oracle on the 4090) **FAILED** — but the
attribution took four rounds, each refuting the previous suspect class, and
the surviving conclusion is load-bearing for any future parity lane:

1. **Bench 1322 first read: FAIL, structural** (argmax 0/32, per-step cos
   0.24–0.57) → the PLE normalized-gated injection fix (`4a2934d8`) brought
   step-0 to 0.9954 but the residual decayed over recurrence (0.995 → 0.95 →
   0.77–0.94 wobble by step 10+; 19/32, top-8 0.5625).
2. **The "li22 defect" was a pairing artifact.** The oracle trace reader's
   45-row module order is the block RETURN values, and the vendor's
   `GatedResidual.apply_` DEFERS the residual into the NEXT linked site's
   mix (`link_sites` breaks the chain at the PLE — block 0's mlp apply is
   immediate, blocks 1–39 defer). Correct pairing: **attn@li ↔ row(li+3)
   for li ≥ 1, moe@li ↔ row(li+4), moe@0 ↔ row2**. Every correctly-paired
   site reads 0.99-class. Lesson: an oracle trace reader must be validated
   against the vendor's deferral semantics before any per-site verdict.
3. **Reviewer rounds (`e2153b15` r1 + `deb116d0` r2)** rejected the bar
   re-pin ("re-run, never re-pin"), rejected the "provably structurally
   correct" overclaim (an accumulation-shaped failure fits state-carry at
   least as well as rounding noise), and pre-registered the falsifier-first
   path plus the (A) oracle-self-posture test with written conditions.
4. **Width falsifiers**: rounding EVERY linear output of our own forward
   through bf16 self-decays to argmax 23/32 / top-8 0.668; through fp16
   (the oracle's linear-output class) to 25/32 / 0.754. **Even the
   gentlest width class fails the bars** — the network amplifies any
   per-step width perturbation past bar scale, and our unrounded 19/32 gap
   sits BELOW the pure-fp16-noise floor. (Free checks folded in: teacher-
   forcing confirmed via the shared LCG prefix; the router is the discrete
   amplifier — bf16 rounding flips 1–2 of 8 selected experts at 18/40
   layers.)
5. **Bench 1333, the (A) test: the oracle decode path is posture-INVARIANT**
   — default ≡ `EXL3_GR_MIX_TILED=0` ≡ `EXL3_GR_MIX_FAST=0` ≡ the bench-1322
   oracle capture, bit-for-bit, cross-day (fingerprint `902aeb23…`). TILED
   is a decode no-op by construction; FAST genuinely engages (disarms
   `can_defer_decode`) but the fold preserves the exact per-element FMA
   sequence — engaged-and-invariant, not never-armed. **The bars are
   posture-robust ⇒ our 19/32 gap is OUR numerics** ⇒ the round-2
   pre-registered branch fired: **(B) the gemv-numerics lane** (replicate
   the vendor's exact accumulation sequences — days-scale, own
   pre-registered plan, parked as the recorded next-lane). Invariance
   scoped honestly to the engine's EXPOSED decode switches (the GDN scan
   and the EXL3 gemv expose no env switches).

## Standing facts for the next lane

- **Vendor decode numerics class** (grep-gated from source, `modules/quant/exl3.py`
  + `exllamav3_ext/libtorch/linear.cpp`): decode (rows ≤
  AUTO_RECONSTRUCT_THRESHOLD=144) walks `bc.run_alloc(x, out_features,
  fp32_flag)` — the block-compiled fused dequant-GEMV, output `torch.half`
  by default; no config-level fp32-projection posture exists (the
  `output_fp32` flag selects output dtype only, never the kernel's
  internal accumulation). (B)'s price tag is exactly this: the gemv's
  internal accumulation is not exposed.
- **Era note (corrected)**: exl3.py's pin `6b84a21b` → v1.7.1 python-side
  delta is the column-reconstruct helper PLUS the INT8 Tensor-Core prefill
  path (`int8_prefill_mode` + `reconstruct_igemm_quantized` +
  `EXL3_INT8_SLICE_N` + the `preapply_had_l_` rename) — both decode-inert
  (int8 needs rows > threshold and eligibility gates; the fused reconstruct
  arm needs rows ≥ 1024), so the era-equivalence claim holds for the DECODE
  path, not the whole file. `exllamav3_ext/quant/` itself has zero changes
  across pin → pack-writer v1.6.9 → oracle v1.7.1.
- **GDN fold-order law**: the two real oracles pin OPPOSITE associations —
  exllamav3's `scan_body_128` dots the RAW state then scalar-decays; llama.cpp's
  `ggml_compute_forward_gated_delta_net_one_chunk` decays first. Both orders
  are pinned by their own fixtures (`tests/i1305_gdn_order_gates`; the
  qwen3.5 parity pins keep the llama.cpp order); the qwen4 path takes the
  rawdot variant (`gated_deltanet_step_par_inplace_rawdot`). Measured inert
  at bar scale (32/32 old-vs-new argmax) — the association difference is
  real, kernel-confirmed, and NOT the gap.
- **Oracle operational laws** (paid for in bench 1321/1322): venv binaries
  by explicit `Scripts\*.exe` path; never parallel with a setup job; 4090
  booking commands single-token (`;` is not preserved by the rig runner —
  use a `.ps1` wrapper with fail-fast exit propagation); oracle script
  py_compile + capture-flow simulation on-box BEFORE booking (the round-3
  scoping lesson: holders mutated in `main()` while module-scope readers
  read them); exllamav3 1.7.1 host-side alloc law — recurrent states + QSA
  indexer planes never materialize without explicit `alloc(dev)`
  (`Cache.alloc_state` drops the device arg — package inconsistency).
