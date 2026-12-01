# Bench 1287 — Issue 1265: the double-dispatch fix re-cell, plus the sparse-vs-dense read on the tensor-armed stack

**Status:** DONE 2026-12-01 — fix PASSES (G1 token identity, G2 1.10–1.12×); the sparse arm LOSES to dense tensor 1.43–1.63× → delegated verdict: the tensor arm claims its chunks (Issue 1265).

**Driver:** `scripts/i1265_t4_fix_cell.sh` · job `c313ae9e` (amo, exclusive) · receipts `1287_i1265_t4_fix_recell/cells/` (`times.txt` + per-run head/tail logs)
**Trees:** P = riir-infer `d79d304b` (pre-fix, the Bench 1286 binary) · F/D = `3ae4e46a`+`a8c452fb` (the tensor arm yields to an engaged sparse layer) · DS = F + `riir-infer-gpu/deltanet_recurrence_smem_staged`. Model `Ternary-Bonsai-2-27B-PQ2_0.gguf`, harness = Bench 1285 arm A.
**PROVENANCE:** `power=AC Power load=3.46 swap=7182.44M canary=skipped powermode=0(auto) ane=unknown` · poison ×90 (a sibling lane's `cargo test -p seal-view` + its rustc fan-out), window 15:57:34–16:01:41Z = **the build step only**; the run was clean for its final 23 min, which covers every cell.

## Phase 1 — P (pre, shipped) · F (fix, shipped) · D (fix, `RIIR_PREFILL_SPARSE=0`), 2 round-robin rounds

| length | P (s) | F (s) | D (s) | G1 token P==F | G2 P/F | F/D |
|---|---|---|---|---|---|---|
| pp2048 | 1.902, 1.913 → 1.9 | 1.945, 1.892 → 1.9 | 1.88, 1.893 → 1.9 | PASS `[198]` | 0.994× | 1.017× |
| pp16384 | 28.581, 28.488 → 28.5 | 25.761, 26.053 → 25.9 | 18.086, 18.198 → **18.1** | PASS `[13]` | **1.101×** | **1.428×** |
| pp32768 | 96.61, 98.996 → 97.8 | 86.051, 88.759 → 87.4 | 4 runs → **53.5** | PASS `[29969]` | **1.119×** | **1.633×** |

D, P and F all produce the same argmax token at every length.

## Phase 2 — the pp32k dense residual (Bench 1286: D 52.2 s vs vehicle 40.6 s)

| arm | delta vs D | wall (s) | D/arm |
|---|---|---|---|
| D | — | 53.5 (4 runs) | — |
| DG | `RIIR_DRIFT_GUARD=0` | 53.936, 53.747 → 53.8 | 0.994× |
| DF | `RIIR_PREFILL_F16B=0` | 55.337, 53.54 → 54.4 | 0.983× |
| DS | + staged GDN recurrence (build) | 53.065, 52.574 → 52.8 | 1.013× |

None of the three resolved-feature deltas moves the residual beyond ±1.7%, so **it is not a feature-set delta**. It stays open: Bench 1288 re-measures the vehicle in the same window before naming it.

## Verdicts

1. **Fix (`3ae4e46a`) PASS**: the output bytes match the old ones (token identity at every length; sparse was already the last writer), and it is 1.10× / 1.12× faster at pp16k / pp32k. Removing the dead tensor dispatch is strictly better.
2. **The sparse arm loses on the tensor-armed stack**: F/D 1.43× / 1.63×. Its promotion (Issue 1165 / Bench 1157) beat the CubeCL m32 dense incumbent; it never ran against the matmul2d tensor arm. → Delegated verdict DO (recorded in Issue 1265): `tensor_attn_claims_prefill` — a chunk the tensor arm claims never allocates or engages sparse. Bytes move only for tensor-armed ≥16K chunks, toward the exact-class dense output the vehicle ships.
3. pp2048 stays flat across all arms (1.9 s), below the sparse length gate, as expected.
