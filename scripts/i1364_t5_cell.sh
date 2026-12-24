#!/bin/zsh
# Issue 1364 T5 — the drift-correct kept-throughput A/B cell (the RIG cell).
#
# ONE binary, two env arms (the env-switch law — no rebuild between arms):
#   BARE      = RIIR_DRIFT_GUARD_CORRECT unset (the incumbent drift-guard
#               posture, stride 256, served output raw lossy)
#   CORRECTED = RIIR_DRIFT_GUARD_CORRECT=1 (the T3 served-path epilogue +
#               the corrected demote adjudication)
#
# The pre-registered bars live in `.issues/1364` (pinned BEFORE this cell
# was queued — the bars are quoted there, never re-derived here). This
# script MEASURES and RECORDS; the adjudication compares against the
# issue's bars.
#
# Cells: 5 interleaved BARE/CORRECTED pairs, each invocation the bench
# bin's own median-of-3 at pp2048 (pure prefill, the Bench-1254 shape),
# + one 48-token greedy retention walk per arm (the `[walk] ids:` diff),
# + the census/summary lines from every arm (engagement + fallbacks +
# the corrector's per-family report).
#
# EXCLUSIVE rig job ONLY (the GPU-exclusivity law): run via
#   agent-mail rig run <rig> --exclusive --needs metal --est 2h \
#     --worktree riir-infer@<sha> -- zsh scripts/i1364_t5_cell.sh
# Box state: scripts/bench_preflight.sh PROVENANCE quoted into the log.

set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
OUT="$REPO/.benchmarks/i1364_t5_work"
mkdir -p "$OUT"

echo "== [t5] box state =="
date -u '+%Y-%m-%dT%H:%M:%SZ'
# The preflight PROVENANCE is the box-state law for any quoted latency
# figure; a mirror worktree may not carry the reflex sibling — disclosed,
# never silently absent.
if [ -f ../riir-reflex/scripts/bench_preflight.sh ]; then
  ../riir-reflex/scripts/bench_preflight.sh 2>&1 | tee "$OUT/preflight.txt" \
    || echo "PREFLIGHT-FAILED (recorded; the adjudication reads the PROVENANCE line)"
  ../riir-reflex/scripts/bench_preflight.sh 2>&1 | grep 'PROVENANCE' || true
else
  echo "PROVENANCE: unavailable — ../riir-reflex not staged beside this worktree \
(disclosed; the exclusive-lane AC posture is the disclosed box state)" \
    | tee "$OUT/preflight.txt"
fi

echo "== [t5] build (release, the league dense posture + drift_correct) =="
cargo build --release -p riir-infer-gpu --bin qwen38_wgpu_bench \
  --features qwen38_wgpu,metal_tensor_gemm,drift_guard,drift_correct
BIN="$REPO/target/release/qwen38_wgpu_bench"
"$BIN" --help >/dev/null 2>&1 || true

echo "== [t5] 5 interleaved BARE/CORRECTED pairs at pp2048 =="
for i in 1 2 3 4 5; do
  echo "--- pair $i BARE ---"
  "$BIN" --pp 2048 2>&1 | tee "$OUT/bare_$i.log" | grep -E 'pp2048|median|tok/s' || true
  echo "--- pair $i CORRECTED ---"
  RIIR_DRIFT_GUARD_CORRECT=1 "$BIN" --pp 2048 2>&1 | tee "$OUT/corrected_$i.log" | grep -E 'pp2048|median|tok/s' || true
done

echo "== [t5] retention walks (48 tokens, one per arm) =="
"$BIN" --walk-tokens 48 2>&1 | tee "$OUT/walk_bare.log" | grep -E '\[walk\] ids:' || true
RIIR_DRIFT_GUARD_CORRECT=1 "$BIN" --walk-tokens 48 2>&1 | tee "$OUT/walk_corrected.log" | grep -E '\[walk\] ids:' || true

echo "== [t5] the corrected arm's census carries (from the last corrected log) =="
grep -E 'drift-guard|drift-correct' "$OUT/corrected_5.log" || true

echo "== [t5] DONE — logs in $OUT =="
ls -la "$OUT"
