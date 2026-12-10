# Bench 1323 — Issue 1321 T1–T3: the state-as-weights census instrument (hermetic cell)

**Status:** PASS — the 11-gate fixture battery green at both postures (debug + release, digest-identical); planted-delta bit-exact; T4 real cells queued (rig-gated).

## Scope

Issue 1321 T1–T3 (the `state_weight_census` lane, katgpt-rs Research 707 E2 — the "In-Context Weights" distill). HERMETIC cell: the synthetic walk drives the production `gated_deltanet_step_par_inplace` kernel directly — zero checkpoint, zero forward-body edits, zero serving-path cost (the lane compiles to nothing unarmed, G3 verified: default-posture clippy green with the module compiled out). T4 (real cells on league checkpoints) is rig-gated, not part of this record.

## What landed (commit-adjacent)

- `src/deltanet/state_weight_census.rs` — the census module: rank (consumed lattice Jacobi core, feature implies `lattice_census`), drift-vs-init (`‖S_t − S_ref‖/‖S_ref‖`, S_ref = the pos-1 state), realized write-strength (`‖ΔS‖_F` per token per head streamed driver-side — `β‖v − S′k‖‖k‖` exactly, ‖k‖=1), planted-delta receipt (zero-warm to_bits + warm f64-reference recovery + matched-random controls), `run_self_test()` (the one battery, two vehicles), canonical payload + BLAKE3.
- `src/bin/state-weights-census.rs` — `--self-test` + the real-cell ternary drive (dtype discriminator; dense twin = the compile-window extension).
- `tests/i1321_state_weight_census_gates.rs` + Cargo.toml rows (feature / bin / test — the P30/P43 reader-protection rows in the same commit).
- `deltanet/mod.rs` gated module decl.

## The falsifier worked twice (recorded, the honest part)

1. **Authoring defect caught at the first run:** the original dominance bar (`dominance ≥ 10 × control_max`) was UNSATISFIABLE BY CONSTRUCTION — dominance `σ1²/‖M‖²_F` is bounded by 1.0 and controls at d=16 measured 0.5398, so the bar demanded ≥ 5.4. Re-registered as the correct pre-registered pair: `PLANTED_DOMINANCE_FLOOR = 0.99` (planted ≈ rank-one) ∧ `CONTROL_DOMINANCE_CEILING = 0.75` (above it the fixture dimension cannot discriminate; refuse rather than pass on a broken instrument). The instrument refused before passing on a broken bar — the intended behavior, observed live.
2. **Warm-arm algebra bug caught at the second run:** the f64 reference doubled the decay factor on the retrieval term (`v − α·(α·Sk)` instead of `v − α·Sk`); the receipt refused `recovered_warm`, the probe isolated the sign of the error, fixed, green.

## Gate ledger (release posture, amo)

```
g1_synthetic_walk_determinism digest=0e1836bdc68842a7a20f4f29798817ff78fd4b9db6d13b36a153d9763a584b78
g2_rank_bounds ok
g3_drift_reference_zero ok
g4_drift_growth last=3.7043 second=3.3139
g5_first_write_equals_state_norm ok
g6_planted_delta exact=true dominance=1.0000 warm=1.0000 control_max=0.5398 controls=20
g7_payload_roundtrip ok
g8_budget_refusal ok
g9_schedule_independence ok
g10_degenerate_refusals ok
g11_layer_aggregates ok
# self-test PASS (11 gates)
```

- **G1 cross-posture:** the debug run produced the SAME digest `0e1836bd…` — the f64 folds + fixed SplitMix64 + fixed Jacobi order are posture-stable (the Issue-940 determinism claim, executed not asserted).
- **G6 exactness:** zero-warm planted recovery bit-exact at `to_bits` over all `d²` elements (the FMA-with-zero-accumulator identity: `vfmaq_f32(0, a, b) = fl(a·b)` lane-for-lane); warm residual dominance 1.0000 (rank-one through the decay-subtraction recovery).
- **G6 separation:** planted 1.0000 vs matched-random control max 0.5398 at d=16 (20 draws) — the rank-one/random separation is clean; the ceiling guard (0.75) arms the refuse-loud path for future fixture-dimension changes.
- **G9:** the snapshot schedule never perturbs the walk (armed-census reads are pure; the t=47 write rows bit-identical between `{1}` and `{1,48}` schedules).
- **Gates test row:** `i1321_state_weight_census_gates` 2/2 (the ledger-presence asserts + the payload receipt echo).

## Verification commands

```bash
CARGO_TARGET_DIR=/tmp/i1321-census cargo test -p riir-infer-core --lib --features state_weight_census state_weight_census   # 4 passed
CARGO_TARGET_DIR=/tmp/i1321-census cargo test -p riir-infer-core --features state_weight_census --test i1321_state_weight_census_gates  # 2 passed
CARGO_TARGET_DIR=/tmp/i1321-census cargo run -p riir-infer-core --release --features state_weight_census --bin state-weights-census -- --self-test  # 11/11
CARGO_TARGET_DIR=/tmp/i1321-census cargo clippy -p riir-infer-core --features state_weight_census --all-targets -- -D warnings  # clean
CARGO_TARGET_DIR=/tmp/i1321-census cargo clippy -p riir-infer-core --lib -- -D warnings  # default posture clean (G3: lane compiled out)
```

## PROVENANCE (disclosed)

`bench_preflight.sh` REFUSED at load 15.96 (`power=AC Power load=15.96 swap=6571.06M canary=skipped powermode=0(auto) ane=unknown`, concurrent sibling lanes building). This cell is **count/arithmetic-gated, not latency-gated** — no wall-clock bar exists anywhere in the battery; the claims are digest identity (load-invariant), dominance arithmetic, and fold-order determinism. The refusal class governs latency claims; the load is disclosed here and no timing number is claimed. amo: 30 cores, data vol 229 Gi free, AC, powermode auto.

## What this does NOT claim

- The Bonsai-class ternary real cell is QUEUED att2 (bmo exclusive job `01a2611e`, est 90 m — its digest + the 02195 taxonomy comparison fold land in the T4 closing note). **att1 (`01a260be`) FAILED in 14 s — root-caused, not transient:** bmo carried the Bonsai GGUF but NOT the gitignored `chat_probe` corpus; the corpus load refused, and the job command's `set -e` + filtering-grep pipeline ATE the error message (the pipefail-discard class — a bare exit 1). Fix: the corpus rsynced over the thunderbolt bridge (21 files, 13 MB — bmo's data pin set gained `chat_probe`); the re-queued command tees the full run log so any failure arrives WITH its message.
- The dense real cell is the QWEN3.5-0.8B dense-hybrid control (the family's dense control class, the sink_audit posture) — NOT a qwen3.8-27B dense read: a 27B-class dense CPU decode is minutes/token; a qwen3.8-27B dense arm would be the GPU-lane extension.
- No serving-path or promotion claim (report-only posture, family law).
- No 02195 comparison yet — the rank-taxonomy fold lands with the T4 closing note (the issue's downgrade clause).
- The per-layer β/α capture arm (decay-vs-write horizon axis) stays the named T4 extension — v1 is zero forward-body edits by design.

## Addendum — the dense body twin + the first real cell (same session)

The bin grew the DENSE body (a `Body` enum unifies loader + step; the dtype discriminator dispatches — Q2_0/PTQ1_0 → ternary, else dense; commit `f10d9662`), and the FIRST REAL CELL ran locally (light, disclosed, amo):

- **Checkpoint:** `Qwen3.5-0.8B-Base-Q8_0` dense qwen35-hybrid (24 layers, 18 GDN, n_embd 1024, 48 v-heads, d_k=d_v=128).
- **Window:** n=512, cap-every 64 (8 snapshots, position 1 always — the drift reference).
- **Result:** 82.3 s wall; 9,216 write-strength rows; mean r_ent **1.9409** (of 128 max) — the states read LOW-RANK at v0, the paper's stratification class visible immediately; mean realized write **0.3371**; digest `81af4f78b804d1da81f48c48c988413ade0e2b13566f7725923636c32888097e`; report `/tmp/i1321-census/qwen35_08b_dense_n512.json` (667,692 B).
- Load ~16 disclosed (concurrent sibling lanes); count/arithmetic claims only, no latency bar.
