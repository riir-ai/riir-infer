# Bench 1354: SwiGLU symmetry teleport as a quantize-export pre-conditioner, measured against the AWQ arm (Issue 1357), NEGATIVE

**Status:** DONE, verdict NEGATIVE (does not beat the mandatory AWQ arm, and the additive gain is not robust: families demote). Code `0709f201`. Feature `swiglu_teleport` stays opt-in as a measurement instrument and is demoted (no promotion path). Issue 1357 closed by the commit that adds this file.

## Setup

- **Cell:** `src/bin/i1357_teleport_cell.rs` (feature `swiglu_teleport`), release build on amo (`CARGO_TARGET_DIR=/tmp/i1357-target`, rig job `01a29d8a`). Ran as a binary only on bmo, rig job `bf0dae19` (Shared, 16 cores), on 2026-12-22 ~18:41–19:10 +07.
- **Box state at launch (bmo):** Apple M5 Ultra, 30 cores, 96 GB, macOS 27.2.1, AC power. Load 10.1/30, 81/96 GB free. One co-tenant: the Exclusive-lend job `e9dce3fe` (i1366 repro, 5 cores). This is a quality measurement (divergence), not a latency measurement, so co-tenancy does not affect the numbers: the cell is deterministic, and the r1 and r2 Q4_K rows are bit-identical. `bench_preflight.sh` was not run on bmo because bmo receives binaries only.
- **Compute:** CPU. The dense qwen35 forward is CPU-only in riir-infer, and the transform plus AWQ search are CPU algebra. No Metal arm exists for this lane, and adding one is not cheap (it needs a dense qwen35 Metal forward), so it is out of scope for a POC. Wall time: 796 s (base) and 835 s (chat).
- **Checkpoints (2):** `Qwen3.5-0.8B-Base-Q8_0.gguf` and `Qwen3.5-0.8B-Chat-Q8_0.gguf` (qwen35 hybrid, 24 layers: 18 gdn + 6 attn, n_embd 1024, mlp_hidden 3584). The shipped Q8_0 weights widened to f32 are the reference.
- **Corpus:** 256 calibration tokens from the first 120 KB of `riir-train/data/corpus/tinystories_30mb_train.txt` (token digest `1b721000286884e6`). 384 held-out tokens from `tinystories_heldout_163k.txt` (digest `cf722e51ed3b650c`). Layer-local evaluation uses 256 held-out FFN-input rows per layer. AWQ search uses 128 calibration rows.
- **Probe posture:** riir-infer has no backward pass, so the upstream gradient at the MLP output is assumed isotropic. The per-channel squared gradient norms are its closed-form expectation, EMA α = 0.05 over 8 batches of 32, bias-corrected. **Named bias:** real loss gradients are anisotropic across output channels, and the proxy weights every output direction equally.
- **Teleport:** pre-registered settings: SwiGLU exponent 1/4 from the typed table, geomean-centred, damping ^0.25, clamp [0.5, 2]. The solved c landed in about [0.79, 1.18], so the clamp never fired. `teleport_full` (damping 1.0) is a disclosed single-jump sensitivity arm and is not adjudicated.
- **AWQ control:** s_k = mean|h_k|^α, geomean-normalized. Grid α ∈ {0, 0.05, …, 1}, chosen by minimum calibration error ‖(Q(W_down·s)/s − W_down)·h‖². The fold is pinned sequential and ties go to the first α. Compensation goes into the W_up rows. `teleport+awq` runs the AWQ search on the teleported pair. `shuffled+awq` is the additivity control: c_pre with its channels permuted (same spread, no signal).
- **Formats (matched bitrate):** every arm folds its scales into the weights, so every arm has exactly the same bytes.
  - **Q4_K** (4.5 bpw, ggml-exact port): the adjudicated format.
  - **Q2_0 symmetric RTN** (2.125 bpw, the Bonsai wire format, absmax per 128): a stress read. It sits past the cliff: layer-local relative error is about 0.4–1.2 and e2e KL is 2–9 nats, so the model function is destroyed. It is reported but never adjudicated.
  - The `Q3_K` round-trip FIXTURE encoder was rejected (r1 run). It pins d = 1 with sub-scale ≥ 1, so weights of real magnitude round to zero (relative error exactly 1.0). A lib test now pins that every target format round-trips real-magnitude weights.

## G1 exactness (fp32, unquantized, every layer, first 32 calibration rows, teleport + teleport_full)

| ckpt | max per-token rel, MLP output (pair) | max per-token rel, W_up matrix vs c⊙(W_up x) | bar | verdict |
|---|---|---|---|---|
| base | 4.334e-7 | 3.009e-7 | 1e-6 | PASS |
| chat | 4.476e-7 | 2.966e-7 | 1e-6 | PASS |

## Q4_K layer-local retention (pooled Σ‖Δy‖²/Σ‖y‖², held-out rows; lower is better)

| ckpt | family | layers | incumbent | teleport | teleport_full | awq | teleport+awq | shuffled+awq |
|---|---|---|---|---|---|---|---|---|
| base | ffn_down | all | 5.0705e-3 | 4.7919e-3 | 4.8563e-3 | 3.8584e-3 | **3.7980e-3** | 3.8995e-3 |
| base | ffn_down | gdn | 6.5801e-3 | 6.2052e-3 | 5.8987e-3 | 5.3467e-3 | **5.2869e-3** | 5.3429e-3 |
| base | ffn_down | attn | 3.9296e-3 | 3.7238e-3 | 4.0685e-3 | 2.7336e-3 | **2.6727e-3** | 2.8087e-3 |
| base | ffn_up | all | 3.6408e-3 | 3.6329e-3 | 3.6501e-3 | 3.6518e-3 | 3.6423e-3 | 3.6499e-3 |
| base | ffn | all | 1.0669e-2 | 1.0349e-2 | 1.0553e-2 | 9.5383e-3 | **9.4115e-3** | 9.5569e-3 |
| base | ffn | gdn | 1.4537e-2 | 1.4043e-2 | 1.3864e-2 | 1.3333e-2 | **1.3227e-2** | 1.3301e-2 |
| base | ffn | attn | 7.7467e-3 | 7.5580e-3 | 8.0506e-3 | 6.6707e-3 | **6.5278e-3** | 6.7275e-3 |
| chat | ffn_down | all | 4.5020e-3 | 4.2618e-3 | 4.2068e-3 | 3.2835e-3 | **3.2284e-3** | 3.3233e-3 |
| chat | ffn_down | gdn | 6.7302e-3 | 6.3563e-3 | 5.8712e-3 | 5.4618e-3 | **5.3494e-3** | 5.4793e-3 |
| chat | ffn_down | attn | 3.3326e-3 | 3.1626e-3 | 3.3332e-3 | 2.1402e-3 | **2.1152e-3** | 2.1918e-3 |
| chat | ffn_up | all | 3.2579e-3 | 3.2400e-3 | 3.2572e-3 | 3.2506e-3 | 3.2487e-3 | 3.2340e-3 |
| chat | ffn | all | 9.5122e-3 | 9.2980e-3 | 9.3726e-3 | **8.1973e-3** | 8.2721e-3 | 8.2401e-3 |
| chat | ffn | gdn | 1.5004e-2 | 1.4624e-2 | 1.4227e-2 | 1.3830e-2 | **1.3689e-2** | 1.3802e-2 |
| chat | ffn | attn | 6.6299e-3 | 6.5026e-3 | 6.8249e-3 | **5.2414e-3** | 5.4292e-3 | 5.3211e-3 |

## Q4_K end-to-end retention (383 held-out tokens; KL(ref‖arm) nats/token, golden ΔNLL, argmax flips)

| ckpt | family | incumbent KL | teleport KL | awq KL | teleport+awq KL | shuffled+awq KL | ΔNLL inc / tel / awq / t+awq |
|---|---|---|---|---|---|---|---|
| base | ffn_down | 1.193e-2 | 1.121e-2 | **1.011e-2** | 1.082e-2 | 1.026e-2 | +1.43e-2 / +0.76e-2 / +1.23e-2 / +0.53e-2 |
| base | ffn_up | 1.224e-2 | 1.221e-2 | 1.229e-2 | 1.225e-2 | 1.220e-2 | +1.57e-2 / +1.53e-2 / +1.45e-2 / +1.43e-2 |
| base | ffn | 3.102e-2 | **2.978e-2** | 2.990e-2 | 3.063e-2 | 3.008e-2 | +4.82e-2 / +4.19e-2 / +4.89e-2 / +4.01e-2 |
| chat | ffn_down | 1.132e-2 | 0.980e-2 | 0.896e-2 | **0.803e-2** | 0.860e-2 | +1.93e-2 / +3.26e-2 / −0.66e-2 / +0.36e-2 |
| chat | ffn_up | 1.189e-2 | 1.164e-2 | 1.192e-2 | 1.173e-2 | 1.180e-2 | +1.12e-2 / +0.94e-2 / +1.14e-2 / +0.78e-2 |
| chat | ffn | 2.939e-2 | 2.775e-2 | 2.614e-2 | **2.496e-2** | 2.759e-2 | +3.94e-2 / +4.70e-2 / +1.74e-2 / +2.15e-2 |

Flip rates sit at 0.04–0.13 over 383 tokens, which is about 15–50 flips per row. At that sample size they are noise-dominated, and no ordering is claimed from them. Full rows (teleport_full and the flips) are in the raw logs; reproduce with the cell.

## Q2_0 stress read (past the cliff, not adjudicated)

- Layer-local: `teleport+awq` < `awq` on 11 of 12 ffn_down/ffn rows. `teleport` alone is worse than incumbent on ffn_down attn in both checkpoints (0.492 vs 0.470 base, 0.476 vs 0.444 chat).
- E2E: `teleport+awq` is worse than `awq` on every ffn_down and ffn row, by margins up to +1.49 nats KL (chat ffn: 8.46 vs 6.97).
- At 2.125 bpw RTN the model is destroyed in every arm (flips 0.66–0.99), so no conclusion is drawn.

## Pre-registered row-absorption analysis: CONFIRMED

ffn_up moves at most about 2% under any arm (layer-local max 1.7% on chat attn Q4_K; e2e KL max 2.0%), against 5–27% on ffn_down, in both checkpoints and both formats. The W_up row rescale is absorbed by the row-group scales, as predicted. The only live lever is the W_down column rescale, which is AWQ's surface.

## Verdict (the pre-registered gate)

- **G1 exactness:** PASS (≤ 4.5e-7 against the 1e-6 bar).
- **Teleport vs AWQ:** LOSES on every Q4_K family. The ffn_down gain over incumbent is −5.5% (base) and −5.3% (chat), against AWQ's −23.9% and −27.1%.
  - So gradient balance is a weak stand-in for the searched scales, on the same surface. That is weaker than a rediscovery: it does not even reach AWQ parity.
  - On e2e, teleport also has worse golden ΔNLL than incumbent on chat ffn_down (+3.26e-2 vs +1.93e-2) and chat ffn (+4.70e-2 vs +3.94e-2).
- **Additive gain (teleport+awq vs awq):** NOT robust.
  - Layer-local ffn_down improves 1.1–2.2% across all/gdn/attn rows in both checkpoints, and beats the shuffled control by 1.0–4.8%, so a small signal-borne share does exist on that family.
  - But it demotes on chat `ffn` (all 8.272e-3 vs 8.197e-3; attn 5.429e-3 vs 5.241e-3) and on base e2e (ffn_down KL 1.082e-2 vs 1.011e-2; ffn 3.063e-2 vs 2.990e-2).
  - The gate requires ≥ AWQ on **every** family with no demotion, so it FAILS.
- **Falsifier wording:** teleport alone is not flat-or-worse than BOTH arms (it beats incumbent layer-local). The NEGATIVE comes from the mandatory-AWQ clause: it neither beats AWQ nor adds to it robustly.
- **Secondary read (σ(log v) → per-layer teleport retention delta, Spearman):** NOT validated.
  - Q4_K: ρ_down = 0.758 (base) and 0.590 (chat); ρ_up = 0.584 and 0.370.
  - Q2_0: ρ ≤ 0.24.
  - The bar was rank ≥ 0.8 across ≥ 2 checkpoints. It is directionally positive (more anisotropic layers harvest more), but it is below the bar.
- **Ternary / PQ2_0 rotation arm:** NOT RUN, by pre-registration. It was gated on a dense-format family passing first, and none passed. The Hadamard wash-out expectation stays UNKNOWN and is not tested.
- **Disposition:** NEGATIVE, so the feature is demoted.
  - `swiglu_teleport` stays opt-in as an instrument: the AWQ arm, the capture hook and the cell can be reused, and the AWQ arm is the lane's first per-channel scale search. There is no promotion path.
  - Re-open bar: a probe with real (non-isotropic) loss gradients, from a lane with a backward pass (riir-train Plan 768 P4), that beats AWQ on every family.
