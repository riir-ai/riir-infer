#!/bin/sh
# i1327 probe stage 1, phase B clean re-run (phase A band from the 09:33Z run
# is clean/pre-poison and reused: 60.55 median +-0.15%). Interference arm only:
# pp32k armed prefill concurrent with decode x6 (5 measured; runs past the
# prefill's end serve as the in-run recovery control).
set -eu
ROOT=/Users/katopz/git/katgpt-rs
cd "$ROOT"
BIN831=/tmp/i1327probe/release/deps/bench_831_decode_long-75ddcc7f1396e6fb
BIN809=/tmp/i1327probe/release/deps/bench_809_issue771_flash_cmma-63ac70168833491f
MODEL=/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf
RES=/tmp/i1327probe/results_phb
mkdir -p "$RES"

echo "== i1327 phase-B clean re-run start $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
/Users/katopz/git/riir-reflex/scripts/bench_preflight.sh > "$RES/provenance.txt" 2>&1 || {
  echo "PROBE-REFUSED: bench_preflight failed:"; tail -5 "$RES/provenance.txt"; exit 3; }
grep "PROVENANCE:" "$RES/provenance.txt"

B_T0=$(date +%s)
BONSAI_GGUF="$MODEL" B809_LENGTHS=32768 B809_PASSES=3 \
B809_TENSOR_ARMED=1 RIIR_PREFILL_ATTN_METAL_TENSOR=1 RIIR_METAL_TENSOR_RELAXED=1 \
  "$BIN809" --ignored --nocapture --test-threads=1 > "$RES/B_prefill_pp32k.log" 2>&1 &
PF_PID=$!
sleep 2
DECODE_CTX=2048 DECODE_TOKENS=512 DECODE_RUNS=6 RIIR_MODEL_PATH="$MODEL" \
  "$BIN831" --ignored --nocapture --test-threads=1 > "$RES/B_decode_under_prefill.log" 2>&1 || {
  echo "PROBE-FAIL: phase B decode harness failed"; tail -20 "$RES/B_decode_under_prefill.log";
  kill "$PF_PID" 2>/dev/null; exit 5; }
DEC_DONE=$(date +%s)
wait "$PF_PID" || echo "(prefill arm exited nonzero - recorded, not a decode verdict)"
B_T1=$(date +%s)
date -u +%Y-%m-%dT%H:%M:%SZ > "$RES/B_end.txt"
echo "phase B wall: $((B_T1-B_T0))s (decode done at +$((DEC_DONE-B_T0))s)"
echo "== phase-B clean re-run complete $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
