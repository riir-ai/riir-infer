#!/bin/sh
# Plan 641 T3 — the 1-box harness parity re-cell at arm-A width (the
# plan-652 §5(viii) gate before any 2-box read).
#
# The founding gate FAILED at pp16k/pp32k (585.06 / 378.76 tok/s = 0.60x /
# 0.45x of the Bench 1160 vehicle cells; Bench 1250 §5(viii)) — the penalty
# was attributed to the chunked dist body's M=4096 kernel frame cap, and the
# full-width dist prefill body (this plan) was named as the lift. T3 re-runs
# BOTH sides in ONE exclusive window:
#
#   vehicle — the league m5ultra prefill manifests' ours_cmd verbatim
#             (bench_809 in riir-ai, armed stack, median-of-3 in-process);
#   harness — dist_stage 1-box loopback (--split 32, wire chunk 512) with
#             RIIR_DIST_FULL_WIDTH=1 + RIIR_DIST_FULL_WIDTH_BLOCK=<L>
#             (arm A: W_c = prompt_len), 3 rigs per length (median).
#
# Pre-registered verdict (plan 641 §3 T3): pass = ~1.0x of vehicle class —
# at full width the harness penalty must VANISH; a residual > 5% is a
# DEFECT INVESTIGATION, not a band.
#
# Run via `agent-mail rig run amo --exclusive` — never on a busy box.
set -eu

cd /Users/katopz/git/riir-infer
AI=/Users/katopz/git/riir-ai
MODEL=/Users/katopz/git/riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf
BIN=/tmp/i1263t3/release/dist_stage
PORT=17631
OUT=${T3_OUT:-/tmp/i1263_t3_recell}
mkdir -p "$OUT/cells"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
[ -d "$AI" ] || { echo "REFUSE: missing riir-ai sibling" >&2; exit 2; }
[ -e "$AI/crates/riir-gpu/tests/bench_809_issue771_flash_cmma.rs" ] || {
  echo "REFUSE: bench_809 harness missing in riir-ai" >&2; exit 2; }

QUIET=$(ps aux | grep -Ei 'llama|mlx|dist_stage|ggml|bench_' | grep -v grep | grep -v t3_parity || true)
if [ -n "$QUIET" ]; then
  echo "REFUSE: GPU not quiet:" >&2; echo "$QUIET" >&2; exit 2
fi

echo "=== PROVENANCE ==="
../riir-reflex/scripts/bench_preflight.sh 2>&1 | tail -8 || true
{ sysctl -n hw.model hw.ncpu hw.memsize; uptime; } 2>/dev/null || true

echo "=== build harness (dist_stage, full-width arm) ==="
CARGO_TARGET_DIR=/tmp/i1263t3 cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN after build" >&2; exit 2; }

echo "=== build vehicle (bench_809, armed) ==="
( cd "$AI" && CARGO_TARGET_DIR=/tmp/i809m5 cargo test \
  -p riir-gpu --features cubecl_runtime,ternary_gemm_batched,metal_tensor_gemm \
  --release --test bench_809_issue771_flash_cmma --no-run )
grep -c "Finished" /dev/null >/dev/null 2>&1 || true

KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY="$KEY"
# Issue 1266 T3: the honest warm-up leg — the harness side runs a full
# warm-up prefill session before each measured rep over the SAME stage
# processes (the vehicle side warms internally: bench_809 3 warm + 1
# measured). T3_WARMUP=0 is the exact-literal demote (the cold posture the
# founding gate measured).
WARMUP=${T3_WARMUP:-1}
WARM_FLAGS=""
[ "$WARMUP" = "0" ] || WARM_FLAGS="--warmup-rounds 1 --serve-sessions 2"

vehicle_cell() { # $1 = length
  local L="$1"
  echo "--- vehicle pp$L ---"
  ( cd "$AI" && B809_LENGTHS="$L" B809_PASSES=3 BONSAI_GGUF="$MODEL" \
    CARGO_TARGET_DIR=/tmp/i809m5 B809_TENSOR_ARMED=1 \
    RIIR_PREFILL_ATTN_METAL_TENSOR=1 RIIR_METAL_TENSOR_RELAXED=1 \
    cargo test -p riir-gpu --features cubecl_runtime,ternary_gemm_batched,metal_tensor_gemm \
    --release --test bench_809_issue771_flash_cmma \
    -- --ignored --nocapture --test-threads=1 \
    ) > "$OUT/cells/vehicle_pp$L.log" 2>&1
  py3_parse "$OUT/cells/vehicle_pp$L.log" "P=\s*$L: ARMED median\s+([0-9.]+) tok/s"
}

py3_parse() { # $1 log $2 regex
  python3 - "$1" "$2" <<'EOF'
import re, sys
log, pat = sys.argv[1], sys.argv[2]
m = re.search(pat, open(log, encoding="utf-8", errors="replace").read())
print(m.group(1) if m else "PARSE-MISS")
EOF
}

dist_cell() { # $1 = length  (one rig; the caller reps it)
  local L="$1"
  local ctx=$((L + 256))
  RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    $WARM_FLAGS \
    "$BIN" --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/cells/tail_pp$L.last.log" 2>&1 &
  local TAIL_PID=$!
  sleep 8
  RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    $WARM_FLAGS \
    "$BIN" --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/cells/head_pp$L.last.log" 2>&1
  wait "$TAIL_PID" || true
  grep -E "prefill .* tok in" "$OUT/cells/head_pp$L.last.log" | tail -1
}

echo "=== cells ==="
for L in 2048 16384 32768; do
  V=$(vehicle_cell "$L")
  echo "vehicle pp$L = $V tok/s"
  D=""
  for r in 1 2 3; do
    echo "--- harness pp$L rep $r (arm A: W_c=$L) ---"
    LINE=$(dist_cell "$L")
    echo "$LINE" | tee -a "$OUT/cells/harness_pp$L.times"
    ps aux | grep -Ei 'llama|mlx|ggml' | grep -v grep | head -3 || true
  done
done

echo "=== summary ==="
python3 - "$OUT" <<'EOF'
import re, sys, statistics
out = sys.argv[1]
def vehicle(L):
    txt = open(f"{out}/cells/vehicle_pp{L}.log", encoding="utf-8", errors="replace").read()
    m = re.search(rf"P=\s*{L}: ARMED median\s+([0-9.]+) tok/s", txt)
    return float(m.group(1)) if m else None
def harness(L):
    xs = []
    for line in open(f"{out}/cells/harness_pp{L}.times", encoding="utf-8"):
        m = re.search(r"prefill (\d+) tok in ([0-9.]+)s", line)
        if m:
            xs.append(float(m.group(1)) / float(m.group(2)))
    return statistics.median(xs) if xs else None
fails = 0
for L in (2048, 16384, 32768):
    v, d = vehicle(L), harness(L)
    if v is None or d is None:
        print(f"pp{L}: PARSE-MISS vehicle={v} harness={d}")
        fails += 1
        continue
    ratio = d / v
    residual = 1.0 - ratio
    verdict = "PASS" if ratio >= 0.95 else "FAIL — defect investigation (plan 641 §3 T3)"
    if ratio < 0.95:
        fails += 1
    print(f"pp{L}: vehicle {v:.2f} tok/s · harness(arm A) {d:.2f} tok/s · ratio {ratio:.3f}x · residual {residual*100:.1f}% — {verdict}")
print("T3 GATE:", "PASS" if fails == 0 else f"FAIL ({fails} length(s) over the 5% residual line)")
EOF
