# Bench 1368 — i1361 T0: the depth-hazard cell (zero-shot k=5 vs pinned k=4)

**Status:** COMPLETE — verdict **NO DEPTH HAZARD AT PIN+1** — Δppl(k5 vs k4) = +0.0015% (mean Δnll +0.00009 nats over 1022 paired positions, frac-worse ≈ 50%, all difficulty quartiles |Δ| < 0.0014 nats) — the pre-registered ≤ +1% reading holds with ~660x margin; the ≥ +5% Inkling-hazard alternative is REJECTED for this loop-sampled checkpoint. The convergence prior (Bench 1236: per-loop KL → 0 by k=3–4) is the mechanism: pass 5 re-reads a converged state. The serving pin stays k=4; the k-scheduler config-guidance row ("depth dials past a checkpoint's trained class need an adapter") remains true only for MULTI-loop jumps, not +1.
**Date:** 2026-12-24 (cell 18:16–23:04 +07 on bmo, 512×2 slices × two arms; instrument run 1 timed out at 2048×2 under the shared-lane thread caps — sizing, not a defect).
**Scope:** riir-infer only. Lane: `.issues/1361` (T0); pre-registration verbatim in the issue text.

## The cell

```
cargo run --release --features dory --example i1361_t0_depth_hazard -- \
  --gguf ../riir-train/data/NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf \
  --corpus ../riir-train/data/corpus/tinystories_heldout_163k.txt \
  --slice-len 512 --max-slices 2
```

- Pin: `NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf` blake3 f946e530…393 (the lane pin), header `dory.num_loops = 4` = the pin; zero-shot k=5 = trained-range+1 (loop-sampled PT range k=1..4).
- Corpus: tinystories_heldout_163k.txt, blake3 7f53a5b5…a6a2; two independent 512-token windows (offsets 0, 512), 511 paired positions each; deterministic f64 folds (the Issue-940 law), no RNG.
- **PROVENANCE:** power=AC Power load=2.91 swap=16908.88M canary=skipped powermode=0(auto) ane=ok (bench_preflight PASS on bmo; shared lane, two 8c i1332 training jobs co-resident — disclosed; the readouts are exact-determinism quantities, wall-clock context only).
- Arithmetic: paired per-position NLL = lse − logit_target (the capture-lane convention), mean/Δ/sd per slice + difficulty quartiles (lossy-surface law).

## The rows

| slice | offset | nll k=4 | nll k=5 | Δnll | sd | %worse |
|---|---|---|---|---|---|---|
| 0 | 0 | 6.178869 | 6.179054 | +0.000186 | 0.003189 | 48.1% |
| 1 | 512 | 6.409161 | 6.409159 | −0.0000016 | 0.006770 | 50.5% |

Strata (mean Δnll by pinned-NLL quartile): q0 −0.00040, q1 −0.00035, q2 +0.00135, q3 −0.00023 — no difficulty band moves beyond noise; the hard quartile (nll 10.1) is Δ-flat, NOT degraded.

## The instrument's own story (recorded because it bought a real fix)

The first FULL run of this cell read mean NLL ≈ 366 nats (ppl ~1e105) — the smoke caught a lane-wide blind spot: every prior instrument (synthetic gates, KL spectra, capture parity) was self-referential, so an absolute-correctness defect on real weights was invisible. Root causes found and fixed on the way to coherence (all verified against external references — the llama.cpp Dory PR build as the run-oracle, ppl 3.9316 ± 0.0522 on the same corpus; then the HF `modeling_dory.py` as the code authority):
1. **The norm law**: unit-L2 (`x/max(‖x‖,ε)`, ggml_l2_norm semantics), NOT the nGPT RMS form — states were 50.6× oversized and every √n-context scale factor was double-counted (HF `DoryL2Norm`: "keeps every hidden state at norm 1, not RMS 1").
2. **The residual-alpha σ₀ division** (`lambda_scale = ngpt_alpha_init/init_range` = 2.825) — dropped in an A/B round, restored; the last diverging op (HF-ground-truth block-0 state cos 0.9988).
3. **The loader rope-profile↔theta pairing inversion** (profile 2 = sliding θ 1e4, not 1e7) — a real long-context bug independent of this cell.
4. Scale forms confirmed verbatim vs HF: sqk `(sc·√hd/σ₀)²`, gate `(sc·hidden^0.25/σ₀)²`, suv `sc·√hidden` (no σ₀), logits `sc/σ₀`.
Coherence receipts: greedy "…Germany is" → "Berlin. The capital of Italy is Rome."; oracle NLL 1.37 nats vs our post-fix ~1.4 nats at 512 tokens.

## Provenance & artifacts

- Instrument: `examples/i1361_t0_depth_hazard.rs` (+ the diagnostic probes `i1361_t0_token_probe.rs`, `i1361_t0_nll_probe.rs`, `i1361_state_dump.rs`, `i1361_dequant_dump*.rs` — kept; they are the G0.5 absolute-correctness kit the capture lane now requires).
- Raw rows: `.benchmarks/i1361_t0_depth_hazard_cell/rows.json` (bmo-side).
- Forward-form landing commit: the `fix(i1361)` forward-form landing (this repo's develop); plan-770 parity contract inherits the L2 law + forms.
- Camera-ready riders from Research 722 §5 (non-blocking, recorded): Mixture-of-Depths routes per-token to SKIP layers (no parallel branches, no looped models — inapplicable as claimed); the gated-prediction-ensemble class remains INFERRED — no read was owed, none performed.
