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
# Cells: a 1-invocation SMOKE probe first (full output, hard-fail — the
# systemic-failure surface, never swallowed), then 5 interleaved
# BARE/CORRECTED pairs, each invocation the bench bin's own median-of-3
# at pp2048 (pure prefill, the Bench-1254 shape), + one 48-token greedy
# retention walk per arm (the `[walk] ids:` diff), + the census/summary
# lines from every arm. EVERY bench invocation's rc is enforced (the
# bars require rc=0 on all of them); the FULL output of every invocation
# is tee'd (the grep summaries print beside, never instead).
#
# EXCLUSIVE rig job ONLY (the GPU-exclusivity law): run via
#   agent-mail rig run <rig> --exclusive --isolated --needs metal --est 1h \
#     --worktree riir-infer@<sha> --mirror katgpt-rs@<sha>,riir-reflex@<sha> \
#     -- zsh riir-infer/scripts/i1364_t5_cell.sh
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
  grep 'PROVENANCE' "$OUT/preflight.txt" || true
else
  echo "PROVENANCE: unavailable — ../riir-reflex not staged beside this worktree \
(disclosed; the exclusive-lane AC posture is the disclosed box state)" \
    | tee "$OUT/preflight.txt"
fi

echo "== [t5] build (release, the league dense posture + drift_correct) =="
cargo build --release -p riir-infer-gpu --bin qwen38_wgpu_bench \
  --features qwen38_wgpu,metal_tensor_gemm,drift_guard,drift_correct
# The rig runner sets CARGO_TARGET_DIR to the mirror target beside the
# worktree — the binary path follows it, never assumed $REPO/target.
TARGET_DIR="${CARGO_TARGET_DIR:-$REPO/target}"
BIN="$TARGET_DIR/release/qwen38_wgpu_bench"
ls -la "$BIN"
# The model path: the rigs carry the katopz uzu27b default (the bench
# bin's own default); m3's twin lives under the kat home — T5_GGUF
# overrides, disclosed in the log.
GGUF="${T5_GGUF:-/Users/katopz/uzu27b/models/qwen3.8-27b-Q4_K_M.gguf}"
echo "[t5] model=$GGUF"
ls -la "$GGUF"

load1() { uptime | awk -F'load averages?: ' '{print $2}' | awk '{print $1}'; }
# Settle (issue 1364 amendment 4): this script's own cargo build raises
# load1 past the 3.0 gate, so wait for it to decay before each arm. It only
# waits: the gate below is unchanged, and a timeout proceeds INTO the gate.
settle() {
  local t=0
  while python3 -c "import sys; sys.exit(0 if $(load1) > 2.0 else 1)"; do
    if [ "$t" -ge 300 ]; then echo "[t5] settle TIMEOUT load1=$(load1)"; return 0; fi
    sleep 10; t=$((t + 10))
  done
  echo "[t5] settled after ${t}s load1=$(load1)"
}

echo "== [t5] SMOKE probe: one BARE invocation, FULL output, hard-fail on rc != 0 =="
settle
echo "[t5] pre-smoke load1=$(uptime | awk -F'load averages?: ' '{print $2}' | awk '{print $1}')"
"$BIN" --gguf "$GGUF" --pp 2048 2>&1 | tee "$OUT/smoke.log"
echo "[t5] post-smoke load1=$(uptime | awk -F'load averages?: ' '{print $2}' | awk '{print $1}')"
grep -E 'tok/s|median' "$OUT/smoke.log" || true

echo "== [t5] 5 interleaved BARE/CORRECTED pairs at pp2048 (rc enforced) =="
# The load gate (pinned in .issues/1364 T5 amendment 1, BEFORE the retry:
# a pair is CONTAMINATED when max(pre, post) load1 > 3.0 — the invalid
# cell's 149-blip class; the adjudication reads VALID pairs only and
# needs all 5 valid, else NO-VERDICT-RETRY).
VALID=0
for i in 1 2 3 4 5; do
  settle
  PRE=$(load1)
  echo "--- pair $i BARE (load1=$PRE, $(date -u '+%H:%M:%S')) ---"
  "$BIN" --gguf "$GGUF" --pp 2048 2>&1 | tee "$OUT/bare_$i.log"
  POST=$(load1)
  echo "[t5] pair $i BARE post load1=$POST"
  grep -E 'tok/s' "$OUT/bare_$i.log" || true
  settle
  PRE_C=$(load1)
  echo "--- pair $i CORRECTED (load1=$PRE_C, $(date -u '+%H:%M:%S')) ---"
  RIIR_DRIFT_GUARD_CORRECT=1 "$BIN" --gguf "$GGUF" --pp 2048 2>&1 | tee "$OUT/corrected_$i.log"
  PRE2=$(load1)
  echo "[t5] pair $i CORRECTED post load1=$PRE2"
  grep -E 'tok/s' "$OUT/corrected_$i.log" || true
  MAXLOAD=$(python3 -c "print(max($PRE, $POST, $PRE_C, $PRE2))")
  if python3 -c "import sys; sys.exit(0 if $MAXLOAD > 3.0 else 1)"; then
    echo "[t5] PAIR $i CONTAMINATED (max load1=$MAXLOAD > 3.0) — discarded by the pinned rule"
    echo "CONTAMINATED max_load1=$MAXLOAD" > "$OUT/pair_${i}_verdict.txt"
  else
    echo "[t5] pair $i VALID (max load1=$MAXLOAD)"
    echo "VALID max_load1=$MAXLOAD" > "$OUT/pair_${i}_verdict.txt"
    VALID=$((VALID + 1))
  fi
done
echo "== [t5] valid pairs: $VALID/5 (the adjudication needs 5/5, else NO-VERDICT-RETRY) =="

echo "== [t5] retention walks (48 tokens, one per arm, rc enforced) =="
echo "[t5] pre-walk load1=$(load1) — DISCLOSURE: the walk is decode-only (the guarded prefill seam never fires; the walk census reads samples=0), so the retention bar compares decode paths and proves prefill correctness only via the t3 GPU cell"
"$BIN" --gguf "$GGUF" --walk-tokens 48 2>&1 | tee "$OUT/walk_bare.log"
grep -E '\[walk\] ids:' "$OUT/walk_bare.log" || true
RIIR_DRIFT_GUARD_CORRECT=1 "$BIN" --gguf "$GGUF" --walk-tokens 48 2>&1 | tee "$OUT/walk_corrected.log"
grep -E '\[walk\] ids:' "$OUT/walk_corrected.log" || true

echo "== [t5] the corrected arm's census carries (from the last corrected log) =="
grep -E 'drift-guard|drift-correct' "$OUT/corrected_5.log" || true
echo "-- the corrected walk's census (grace/latch/fallback lines) --"
grep -E 'drift-guard|drift-correct' "$OUT/walk_corrected.log" || true

echo "== [t5] DONE — logs in $OUT =="
ls -la "$OUT"
