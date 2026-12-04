#!/bin/bash
# Issue 1220 T1 cell driver — stage (env + lane rebuild) and/or measure
# (throttle probe -> macmon joule rows), per the pre-registered T1 order.
#
#   p633_t1_cell.sh stage    # venv + lane fetch/convert/parity (~30-60 min, shared posture OK)
#   p633_t1_cell.sh measure  # throttle probe + joules (EXCLUSIVE/quiet window REQUIRED —
#                            #   bench_preflight refuses a loaded box inside every arm)
#   p633_t1_cell.sh all      # stage (skipped when .raw/asr-env + refs exist) then measure
#
# Durable artifacts: /Users/katopz/riir-bench/i1220_t1/ (never /tmp — the
# long-runs law). HF_TOKEN is read from /Users/katopz/git/riir-train/.env.
set -euo pipefail
cd /Users/katopz/git/riir-infer
H=.benchmarks/1220_p633_ane_asr_stage_tables/harnesses
OUT=/Users/katopz/riir-bench/i1220_t1
mkdir -p "$OUT"

stage() {
  if [ -x .raw/asr-env/bin/python ] && [ -f .raw/asr/fixtures/fleurs-th_slice.json ]; then
    echo "[t1-cell] stage: env + refs present (convert/parity still verified below)"
  fi
  echo "[t1-cell] stage: rebuilding venv + lane (~20-60 min)"
  mkdir -p .raw/asr   # the rebuild script's freeze step writes .raw/asr/env_freeze.txt
  if [ ! -x .raw/asr-env/bin/python ]; then
    bash "$H/p633_rebuild_env.sh" 2>&1 | tail -3
  else
    echo "[t1-cell] stage: venv exists, rebuilding data lane only"
  fi
  cp "$H"/*.py .raw/asr/
  cd .raw/asr
  export HF_HUB_DISABLE_XET=1
  if [ -z "${HF_TOKEN:-}" ] && [ -f /Users/katopz/git/riir-train/.env ]; then
    HF_TOKEN=$(grep -E '^HF_TOKEN=' /Users/katopz/git/riir-train/.env | head -1 | cut -d= -f2- | tr -d '"' )
    export HF_TOKEN
  fi
  if [ ! -f nemo/openthai2.0-asr-streaming_raw.nemo ]; then
    ../asr-env/bin/python p633_fetch_t2.py 2>&1 | tail -3   # raw .nemo sha256 61f39dea MATCH
  fi
  if [ ! -f onnx/openthai2.0-asr-streaming-fp32.asr/model.onnx ] && [ ! -f onnx/openthai2.0-asr-streaming-fp32.asr/encoder.onnx ] && [ -f onnx/openthai2.0-asr-streaming-fp32.asr.zip ]; then
    (cd onnx && unzip -o openthai2.0-asr-streaming-fp32.asr.zip)
  fi
  ../asr-env/bin/python iapp/benchmark/make_refs.py --out refs/ --sets fleurs tvspeech 2>&1 | tail -2
  mkdir -p .raw/asr/fixtures
  ../asr-env/bin/python p633_p1.py manifests 2>&1 | tail -3   # blake3 3ea9d3b0 / 1e1ae2f8
  if [ ! -f .raw/asr/ane/openthai_enc_first.mlpackage ]; then
    ../asr-env/bin/python p633_p21.py --mode convert 2>&1 | tail -2
    ../asr-env/bin/python p633_p24.py --mode convert 2>&1 | tail -2
  else
    echo "[t1-cell] stage: ane packages present, skipping convert"
  fi
  ../asr-env/bin/python p633_p21.py --mode parity 2>&1 | tail -2   # 100% token identity
  ../asr-env/bin/python p633_p24.py --mode parity 2>&1 | tail -2
  cd /Users/katopz/git/riir-infer
  echo "[t1-cell] stage: DONE"
}

joules() {
  # joules-only rung: the throttle probe already ANSWERED (NO-THROTTLE-OBSERVED,
  # durable at $OUT/throttle_probe) — re-running it costs 23 min of exclusive
  # window for nothing. Each arm still preflights (refuses a loaded box).
  ASRDIR=/Users/katopz/git/riir-infer/.raw/asr
  PY=$ASRDIR/../asr-env/bin/python
  echo "[t1-cell] joules: macmon joule rows only (ane -> onnx4t -> onnx1t, fleurs-th)"
  "$PY" "$ASRDIR/p633_t1_joules_macmon.py" --asr-dir "$ASRDIR" \
    --out-dir "$OUT" 2>&1 | tail -40
  echo "[t1-cell] joules: DONE — report at $OUT/report.json"
}

measure() {
  # the .raw/asr COPIES are the canonical run form: the lane harnesses resolve
  # their module imports (p633_p1, iapp, ane/) relative to their own dir, so the
  # tracked originals would resolve against an empty fixtures/ tree.
  ASRDIR=/Users/katopz/git/riir-infer/.raw/asr
  PY=$ASRDIR/../asr-env/bin/python
  echo "[t1-cell] measure: throttle probe first (T1's own order, ~23 min)"
  "$PY" "$ASRDIR/p633_t1_throttle_probe.py" 2>&1 | tail -20
  if [ -d /tmp/i1220_throttle_probe ]; then
    cp -R /tmp/i1220_throttle_probe "$OUT/throttle_probe" 2>/dev/null || true
  fi
  echo "[t1-cell] measure: macmon joule rows (ane -> onnx4t -> onnx1t, fleurs-th)"
  "$PY" "$ASRDIR/p633_t1_joules_macmon.py" --asr-dir "$ASRDIR" \
    --out-dir "$OUT" 2>&1 | tail -40
  echo "[t1-cell] measure: DONE — report at $OUT/report.json"
}

case "${1:-all}" in
  stage) stage ;;
  measure) measure ;;
  all) stage; measure ;;
  joules) joules ;;
  *) echo "usage: p633_t1_cell.sh [stage|measure|joules|all]"; exit 2 ;;
esac
