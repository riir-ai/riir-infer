#!/bin/sh
# i1327 probe stage 1 - prefill-decode interference premise (one Metal host).
# Spec: riir-infer .issues/1327 (pre-registered close threshold: near-zero =
# TPOT slowdown < 5% OR inside the decode-only run-to-run noise band, whichever
# is LARGER; measured from repeated decode-only runs in the same cell).
# Arms: (A) decode-only x5 (noise band); (B) pp32k prefill (bench_809 armed
# posture) concurrent with decode x4. Overlap verified post-hoc via wall stamps.
set -eu

ROOT=/Users/katopz/git/katgpt-rs
cd "$ROOT"
BIN831=/tmp/i1327probe/release/deps/bench_831_decode_long-75ddcc7f1396e6fb
BIN809=/tmp/i1327probe/release/deps/bench_809_issue771_flash_cmma-63ac70168833491f
MODEL=/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf
RES=/tmp/i1327probe/results
mkdir -p "$RES"

echo "== i1327 probe stage 1 start $(date -u +%Y-%m-%dT%H:%M:%SZ) =="

# Box-state provenance (Issue-021 latency-claim law) - refuse on a busy box.
/Users/katopz/git/riir-reflex/scripts/bench_preflight.sh > "$RES/provenance.txt" 2>&1 || {
  echo "PROBE-REFUSED: bench_preflight failed:"; tail -5 "$RES/provenance.txt"; exit 3;
}
grep "PROVENANCE:" "$RES/provenance.txt"

# Phase A - decode-only baseline (noise band from 5 runs).
echo "== phase A: decode-only baseline =="
date -u +%Y-%m-%dT%H:%M:%SZ > "$RES/A_start.txt"
A_T0=$(date +%s)
DECODE_CTX=2048 DECODE_TOKENS=512 DECODE_RUNS=5 RIIR_MODEL_PATH="$MODEL" \
  "$BIN831" --ignored --nocapture --test-threads=1 > "$RES/A_decode_only.log" 2>&1 || {
  echo "PROBE-FAIL: phase A decode harness failed"; tail -20 "$RES/A_decode_only.log"; exit 4; }
A_T1=$(date +%s)
date -u +%Y-%m-%dT%H:%M:%SZ > "$RES/A_end.txt"
echo "phase A wall: $((A_T1-A_T0))s"

# Phase B - prefill pp32k (armed) launched first, decode harness started
# immediately after (parallel model loads, then decode measured runs overlap
# the prefill's compute passes).
echo "== phase B: prefill pp32k + decode concurrent =="
B_T0=$(date +%s)
BONSAI_GGUF="$MODEL" B809_LENGTHS=32768 B809_PASSES=3 \
B809_TENSOR_ARMED=1 RIIR_PREFILL_ATTN_METAL_TENSOR=1 RIIR_METAL_TENSOR_RELAXED=1 \
  "$BIN809" --ignored --nocapture --test-threads=1 > "$RES/B_prefill_pp32k.log" 2>&1 &
PF_PID=$!
sleep 2
DECODE_CTX=2048 DECODE_TOKENS=512 DECODE_RUNS=4 RIIR_MODEL_PATH="$MODEL" \
  "$BIN831" --ignored --nocapture --test-threads=1 > "$RES/B_decode_under_prefill.log" 2>&1 || {
  echo "PROBE-FAIL: phase B decode harness failed"; tail -20 "$RES/B_decode_under_prefill.log";
  kill "$PF_PID" 2>/dev/null; exit 5; }
DEC_DONE=$(date +%s)
wait "$PF_PID" || echo "(prefill arm exited nonzero - recorded, not a decode verdict)"
B_T1=$(date +%s)
date -u +%Y-%m-%dT%H:%M:%SZ > "$RES/B_end.txt"
echo "phase B wall: $((B_T1-B_T0))s (decode done at +$((DEC_DONE-B_T0))s)"

echo "== probe complete $(date -u +%Y-%m-%dT%H:%M:%SZ) =="
echo "results: $RES"
