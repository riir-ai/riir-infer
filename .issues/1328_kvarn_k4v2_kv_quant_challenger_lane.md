# Issue 1328: KVarN-class k4v2 KV quant — Q8KV successor challenger lane on Metal decode

**Status:** open — filed from katgpt-rs Research 159 §6 delta (2026-12-13); league-gated, never pre-promoted

## Premise

The Q8KV lane (Issue 1211, FOSCAR-folded Q8KV decode attention, DEFAULT-ON) is the incumbent KV
quant on the Metal serving path. Its own follow-ups measured the family's physics: T3b
unpack-once (Bench 1211) −0.8–1.0% and the T6 second-site (Bench 1212) wash — "the Q8KV family on
Metal is bandwidth-governed, not ALU-governed; only load-shape changes move it." **KV BYTES are
the remaining lever**, and a k4v2-class format (4-bit K / 2-bit V ≈ 3 bits avg, ~2.7x fewer bytes
than Q8) is the named challenger class.

## Upstream evidence (what the challenger must beat or transcend)

- KVarN (arXiv:2606.03458; huawei-csl/KVarN; vLLM PR #46812 open + needs-rebase): the ONLY sub-8-bit
  KV backend sustaining memory-bound throughput ≥ FP16 (+9.4% Qwen3-14B, +17.6% GLM-4.5-Air ~106B)
  while TurboQuant lands 15–41% below; FP16-lossless AIME at k4v2. Named mechanism: cheap dequant
  makes the capacity gain net positive. katgpt-rs corroboration: kvarn dequant 293ns vs turboquant
  1753ns (katgpt-rs Bench 455).
- Sub-8-bit KV is landing upstream regardless (Octave KV, native 3-bit AMD, #59774 MERGED).

## Why the lane is plausible HERE — and what it costs

- The league checkpoint is a hybrid (Bonsai-2.5-27B ternary folded, GDN + full-attention). Upstream
  hybrid support compresses full-attention KV only and leaves linear-attention state untouched — the
  same shape; the GDN delta-roll state stays out of scope.
- Metal decode attention is bandwidth-governed (this repo's own finding), so byte reduction is
  exactly the class of change the lane responds to.
- Cost: Metal/wgpu kernels for store (Hadamard + log-domain Sinkhorn VarN + asymmetric RTN) and
  decode (fused dequant + inverse-Hadamard attention). Triton does not run on Metal — real kernel
  work; the katgpt-kv CPU codec is reference/oracle, not a serving path. The ternary KV seam
  already exists (`src/deltanet/ternary_kvq.rs` + the `spike_census_t3_kv_ab_ternary` bin — the
  Issue-919 T3 lane's deferred arm), so the census/A-B plumbing on the folded path is wiring, not
  new construction.
- Lossy-surface law applies: per-family retention + conditional retention gates (dense AND the
  folded ternary path, never aggregate-only), drift-guard composition (`RIIR_DRIFT_GUARD` protects
  the same lossy arm it serves), GOAT bars G1–G4 vs the Q8KV incumbent, real-decode walk pins
  (FNV/argmax) at both postures. Specdec interplay: upstream commits a quantized-cache block only
  once all its tokens are accepted — the same discipline the 1253-T5 MTP lane already carries.

## Tasks

- [ ] Pre-flight census: full-attention-layer KV bytes at the league serving shapes
      (pp512/pp4096 + decode tg128) — size the byte win before any kernel work; reuse the existing
      spike-census sidecars (`tests/fixtures/spike_census_kv/*.kvdiag.json`) and the
      `ternary_kvq.rs` seam for the folded path
- [ ] Fixture-level G1: k4v2 codec (CPU oracle = katgpt-kv `kvarn`) vs the Q8KV parity harness on a
      folded fixture; retention walk pins pre-registered before the first real cell
- [ ] Metal store/dequant kernels + the league cell (exclusive amo/bmo window,
      bench_preflight PROVENANCE quoted); GOAT gate vs the Q8KV incumbent; demote the loser per
      the league discipline
- [ ] Accuracy: end-to-end walk + per-family retention (dense + ternary folded) — the
      lossy-surface promotion rule, conditional retention per family. ⚠ Outlier-handling caveat
      (katgpt-rs Issue 919 T3 + Research 605): measured-channel KV EXEMPTION was NO-GO on
      QK-normed archs at Q8 ("QK-norm squashes per-channel scale upstream of the cache") and the
      Qwen-derived league checkpoint is QK-normed — evaluate KVarN's accuracy mechanism as
      VarN-first (whole-tile equalization), and carry any pool/exemption arm with the
      seeded-random equal-budget control (see katgpt-rs Issue 1272)

## Routing

Codec-side accuracy mechanism (fp16 outlier/sink pool) → katgpt-rs Issue 1272. NOTE for claimants:
1272's measurement tasks 1–2 edit RIIR-INFER code (`src/quant/kvq_ab.rs` arms) — whoever claims
1272 must leave a cross-ref/lease note on the riir-infer side (this issue or a sibling) so
riir-infer lanes see the edits; only the `kvarn/eval.rs` codec arm belongs to katgpt-rs. This
issue owns the SERVING lane only. Unclaimed — league-gated work needing an exclusive window and
the Issue-1211 re-pin discipline (arch-conditional dual pins; never a re-typed pin).

## References

- katgpt-rs Research 159 §6 (delta 2026-12-13) · katgpt-rs Bench 053 / Bench 455
- katgpt-rs Research 605 + Issue 919 records (the KV-exemption NO-GO + its QK-norm cause;
  the `ternary_kvq.rs` seam is 919 T3's deferred ternary arm)
- riir-infer Issue 1211 + Benches 1211/1212 (the bandwidth-governed finding)
- arXiv:2606.03458 · vLLM RFC #46613 / PR #46812 / RFC #44578 · Octave KV #59774
