#!/bin/sh
# Issue 1265 T1 — the sparse-double-dispatch bisection.
#
# Hypothesis (code read, 2026-12-01): at prompt_len >= PREFILL_SPARSE_MIN_P
# (16384) the promoted block-sparse arm is ENGAGED in the dist harness (the
# vehicle bench_809 pins `set_prefill_sparse(false)`), and in
# `prefill_tokens_chunk_once`'s attention body the matmul2d tensor attention
# dispatches FIRST (`try_prefill_attn_metal_tensor`) and the sparse pipeline
# THEN runs too (pool -> score -> select -> m32) — the `sparse_done /
# tensor_attn_done` merge only picks the credited branch, it does not skip
# the second dispatch. The harness would pay two attention bodies per
# attention layer at >= 16K: length-growing, opening exactly at pp16k.
#
# Cell: the T3 harness arm (Bench 1285, arm A W_c = L) at pp16384/pp32768,
# ABAB: A = env unset (the shipped posture, sparse ON), B = RIIR_PREFILL_SPARSE=0
# (the exact demote literal — dense, byte-identical to the vehicle's pinned
# posture). Prediction: B lands near the vehicle (40.6 s @pp32k) and A
# reproduces Bench 1285 (96.7 s).
#
# Run via `agent-mail rig run amo --exclusive` — never on a busy box.
set -eu

cd /Users/katopz/git/riir-infer
MODEL=/Users/katopz/git/riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf
TARGET=/tmp/i1265t1
BIN=$TARGET/release/dist_stage
PORT=17641
OUT=${I1265_OUT:-/Users/katopz/git/riir-infer/.benchmarks/1286_i1265_t1_sparse_bisect/cells}
PAIRS=${I1265_PAIRS:-2}
LENGTHS=${I1265_LENGTHS:-"16384 32768"}
mkdir -p "$OUT"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
QUIET=$(ps aux | grep -Ei 'llama|mlx|dist_stage|ggml|bench_' | grep -v grep | grep -v i1265 || true)
if [ -n "$QUIET" ]; then
  echo "REFUSE: GPU not quiet:" >&2; echo "$QUIET" >&2; exit 2
fi

echo "=== PROVENANCE ==="
../riir-reflex/scripts/bench_preflight.sh 2>&1 | tail -8 || true
git rev-parse HEAD

echo "=== build harness (the T3 feature set, verbatim) ==="
CARGO_TARGET_DIR=$TARGET cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN" >&2; exit 2; }

RIIR_DIST_KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY

cell() { # $1 = length, $2 = arm tag (A|B)
  L="$1"; ARM="$2"
  ctx=$((L + 256))
  if [ "$ARM" = B ]; then SP=0; else SP=__unset__; fi
  run() {
    if [ "$SP" = __unset__ ]; then env -u RIIR_PREFILL_SPARSE "$@"; else env RIIR_PREFILL_SPARSE=0 "$@"; fi
  }
  run env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    "$BIN" --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/tail_pp${L}_$ARM.log" 2>&1 &
  TAIL_PID=$!
  sleep 8
  run env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    "$BIN" --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/head_pp${L}_$ARM.log" 2>&1
  wait "$TAIL_PID" || true
  LINE=$(grep -E "prefill .* tok in" "$OUT/head_pp${L}_$ARM.log" | tail -1 || true)
  [ -n "$LINE" ] || { echo "PARSE-MISS pp$L $ARM" >&2; LINE="PARSE-MISS"; }
  echo "pp$L $ARM $LINE" | tee -a "$OUT/times.txt"
}

echo "=== cells (ABAB, $PAIRS pair(s) per length) ==="
for L in $LENGTHS; do
  i=1
  while [ "$i" -le "$PAIRS" ]; do
    cell "$L" A; cell "$L" B
    i=$((i + 1))
  done
done

echo "=== summary ==="
python3 - "$OUT/times.txt" <<'EOF'
import re, sys, statistics
rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"pp(\d+) ([AB]) .*prefill (\d+) tok in ([0-9.]+)s", line)
    if m:
        rows.setdefault((int(m.group(1)), m.group(2)), []).append(float(m.group(4)))
VEHICLE = {16384: None, 32768: 40.6}  # Bench 1285 P-A vehicle wall (pp32k)
for L in sorted({k[0] for k in rows}):
    a, b = rows.get((L, "A"), []), rows.get((L, "B"), [])
    if not a or not b:
        print(f"pp{L}: INCOMPLETE A={a} B={b}"); continue
    ma, mb = statistics.median(a), statistics.median(b)
    v = VEHICLE.get(L)
    vs = f" · B/vehicle wall {mb / v:.3f}" if v else ""
    print(f"pp{L}: A(sparse default) median {ma:.1f}s {a} · B(RIIR_PREFILL_SPARSE=0) median {mb:.1f}s {b} · A/B {ma / mb:.3f}x{vs}")
EOF
echo "I1265-T1-DONE"
