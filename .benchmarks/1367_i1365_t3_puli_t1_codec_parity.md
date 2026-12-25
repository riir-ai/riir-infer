# Bench 1367 — i1365 T3: the PULI_T1 ternary codec reader + muse_glimmer ternary parity

**Record:** T3 of [`.issues/1365`](../.issues/1365_muse_glimmer_arch_lane_puli_league_candidate.md) — the aliuider fork's `PULI_T1` codec (GGML type id 43, 29 B / 128 weights = **1.8125 bpw**) read into riir-infer and wired through the muse_glimmer forward, parity-proven against the fork's OWN CPU build at the pin. Three instruments green: raw-logits probe mean cos 1.000000 (top-1 289/290), perplexity-dump gate top-1 509/510 (mean cos 1.000000, min 0.999999, zero rows below 0.999), greedy walk 8/8 token-exact. The `bonsai2_hadamard` family's second instance (512-pt Hadamard + base-3 trits + per-16 gains + per-channel signs vs g128 + per-block scales — same genus, different constants).

**NON-SCORING note:** parity record only — the perf cell and any league row belong to T5 under the 1365 quant-class law (PULI_T1 vs PQ2_0, never Q4_K_M-vs-PQ2_0).

## The codec — read at the pin, never guessed

Source: `aliuider/llama.cpp` branch `puli-ternary` at pin **`80478e053`** (2026-12-24, "CUDA: add PULI_T1 ternary model support"), clone `.raw/puli-fork` — `docs/puli.md` + the ggml block layout + the converter + `muse-glimmer.cpp` graph read before any byte was written.

- `BlockPuliT1` (`#[repr(C)]`, 29 B): `qs[26]` base-3 trits at 5/byte via LINEAR div/mod (`i = 3*q + r` unpack, never PTQ1_0's mod-256 trick), `g[2]` packed 2-bit gains over the LUT **{0.62, 0.86, 1.12, 1.48}**, `s` u8 log scale `× 2^((s−128)/24)`.
- Per-matrix aux: `.ref` F16 per-row scale, `.d` F16 per-input-channel sign; shared `puli.hadamard` F16 512×512 matrix (orthonormal, symmetric — guarded at load).
- `GgmlType::PuliT1 = 43` (the fork's own id past the upstream values — the collision caveat carries from the issue), `block_info` (29, 128), both dequant dispatchers, `puli_t1_tensor_blocks()` zero-copy accessor.
- An INDEPENDENT test-side reference encoder (written from the layout doc, not ported) backs the round-trip tests.

## muse_glimmer ternary wiring (`src/transformer/muse_glimmer.rs`)

- Posture discovery at load: `puli.hadamard` present ⇒ the ternary path is WIRED-OR-REFUSED (no silent fallback); symmetry + unit-norm guards on the matrix; K % 512 checks; ternary↔reference tensor presence validation per layer.
- 312 PULI_T1 ternary tensors (6/layer) carry both aux structs (`PuliAux`/`LayerPuli`/`PuliWeights`); `token_embd`/head/k/v are Q4_1/Q8_0 with `.d` but no `.ref` (blocked path).
- Transform-order law pinned by fixtures: the WEIGHT path applies Hadamard d-then-H at load, the FORWARD path applies H-then-d at every matmul — the OPPOSITE order, and both orders are fixture-pinned (G3).
- `hadamard_apply` / `hadamard_in_place` / `puli_matvec_into` pub seams; scratch `puli_z` rides the existing forward scratch.

## Parity — 3 instruments vs the fork's own CPU build

Opponent: the fork built CPU-only at the same pin (Metal OFF — their CUDA path is not our posture); stock-b13685 is irrelevant here (PULI_T1 is fork-only).

| instrument | rows | result |
|---|---|---|
| raw-logits probe (riir-infer AGENTS.md, first 21 KB) | 290 | **mean cos 1.000000, min cos 0.999993, top-1 289/290** — the one miss (row 102): our argmax trails the fork's by **1.0e-3 nats** (quantization-step-class margin) |
| perplexity-dump gate (fork `llama-perplexity` dump, chunk-strided) | 510 | **top-1 509/510 (99.80%), top-5 507/510, mean cos 1.000000, min cos 0.999999, zero rows < 0.999** — the miss a 0.00049-nat (2-quantization-step) tie |
| greedy walk ("The capital of France is", 8 gen) | 8 | **8/8 token-exact** — both sides emit `[13796, 26, 1573, 373, 9783, 310, 290, 18860]` = " Paris. It is located in the north" |

Fork self-stability control: their own t16 vs t4 build — 0 argmax mismatches, cos 1.000000 (their docs disclose split-K atomics last-bit nondeterminism; it stays below instrument floor).

**The load-bearing harness find (verdict 506/510 → 509/510):** the dump gate's first read was 506/510 with mean cos 0.99984 — a POSTURE mismatch, not a codec defect. llama.cpp's perplexity pass **replaces each chunk's first token with BOS** before the forward; our gate was feeding the raw chunk. `i1365-puli-gate` now reads `bos_token_id` / `tokenizer.ggml.add_bos_token` from the GGUF metadata and replicates the substitution exactly. A parity gate that reads the opponent's logits without replicating its prefill posture indicts the wrong side — same lesson class as the T2 rope finding (the posture is part of the claim).

## Fixture gates

- `tests/i1365_puli_t1_gates.rs` **8/8** (G1 hadamard-vs-Walsh definition, G2 round-trip identity, G3 transform-order asymmetry pinned, G4 matvec known answer, G5 QuantMat arm vs dequant reference, G6 loader geometry pins, G7 in-place ≡ disjoint apply, G8 `LayerPuli` default-inert).
- `src/quant/puli_t1.rs` lib tests 5/5 (block geometry vs the fork, round-trip vs the independent ref encoder, hand-computed block known answer, log-scale codes, determinism).
- `tests/i1365_muse_glimmer_gates.rs` 7/7 (dense battery unchanged, green at the ternary posture).
- Full lib suite **346 green** (default posture); clippy `-D warnings` clean at BOTH postures (default + `muse_glimmer_inference`, all-targets).

## Enum-coverage residue note

Adding a `GgmlType` variant ripples into every exhaustive match. The mac-visible postures were covered by the clippy runs; the CUDA-only twin (`qwen38_dense_cudarc.rs`, compiles to nothing on mac) surfaced E0004 in the land mirror and was fixed on develop by `d09a127b` (zed-636779ab@amo, the documented mac-invisible class) — this commit's enum lands ON TOP of that arm, so the cudarc file is complete at the push. Every other `ggml_type` match in the workspace verified catch-alled (cudarc 2393/2469, cubecl ×5, dflash2 1120 — all carry `_ =>`/`t =>` arms by direct read).

## Provenance

- amo (M5 Ultra, 30 cores), AC power, quiet-window runs. Model `/Users/katopz/models/puli30b-t1/Loyal-Puli-30B-PULI_T1.gguf` — 7,498,594,240 B, sha256 `6a28292e22e044ed…dc43a9` = the issue pin (aliuider v1; the 1.5 PULI_T1 is still not on HF — the disclosed v1/1.5 asymmetry stands until it lands). **KEEP** — T5 consumes it.
- Forward wall at parity posture: 3.4 s/pass (290-token probe, release; PULI_T1 CPU matvec + 512-pt Hadamard at each of the 9 matmul sites). No perf claim — T5 is the measured lane.
- Load: 7.8–19.9 s (19.25 GB dense vs 7.5 GB ternary keeps our blocked-quant load law: on-the-fly matvec, ~7.5 GB resident).
- Opponent artifacts `/tmp/i1365-t3-*` — regenerable via the committed bins (`i1365-puli-parity --raw-out`, `i1365-puli-gate`) + the fork clone at the pin. The fork build dir (`.raw/puli-fork/build-cpu`, 114 MB) torn down at landing; the clone KEPT at the pin for T5's successor. Zero upstream edits — the probe/walk harness edits live only in the throwaway opponent build scripts under `/tmp`.
