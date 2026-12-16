#!/bin/sh
# i1335 T3 — the i1266 T4 registered-posture re-cell AFTER the
# session-boundary release (issue 1335 T2): same shape as the attempt-3
# registered cell (vehicle anchor + 3 harness reps per length, median,
# bar >= 0.95x at every length), with TWO changes:
#   1. the harness side exports RIIR_DIST_SESSION_RELEASE=1 — the promote-only
#      session-boundary release (flush + explicit memory_cleanup: fully-free
#      pool pages return to the driver) + the retained-allocation census;
#   2. ENGAGEMENT PROOF (the Issue-1124 law): every harness cell's tail AND
#      head logs must carry the `[session-release]` census lines — a missing
#      line is a green-blank refusal (exit 3), never a scored arm.
#
# The vehicle side never reads the env (it is riir-ai's bench_809) — the
# fairness anchor is unchanged.
#
# Model: Bonsai-2.5 (the league pin; the PQ2_0 predecessor is RETIRED from
# this box). I1335_ROOT names the tree to BUILD — a worktree-pinned cell
# posture per the 1266 infra record (main-clone builds deprecated for
# cells); pass the worktree beside the siblings so ../katgpt-rs resolves.
#
# Run via `agent-mail rig run amo --exclusive` — never on a busy box.
set -eu

ROOT=${I1335_ROOT:-/Users/katopz/git/riir-infer}
cd "$ROOT"
AI=${I1335_AI_ROOT:-/Users/katopz/git/riir-ai}
MODEL=${I1335_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TARGET=${I1335_TARGET:-/tmp/i1335t3}
BIN=$TARGET/release/dist_stage
PORT=${I1335_PORT:-17671}
L14=${I1335_L16K:-16384}
OUT=${I1335_OUT:-$ROOT/.benchmarks/1344_i1335_t3_session_release_cell}
mkdir -p "$OUT/cells"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
[ -d "$AI" ] || { echo "REFUSE: missing riir-ai sibling $AI" >&2; exit 2; }
[ -e "$AI/crates/riir-gpu/tests/bench_809_issue771_flash_cmma.rs" ] || {
  echo "REFUSE: bench_809 harness missing in riir-ai" >&2; exit 2; }

# The tree must carry the i1335 machinery (the armed seam compiled in).
git -C "$ROOT" grep -q "env_arms_session_release" -- crates/riir-infer-dist/src/stage_gpu.rs \
  || { echo "REFUSE: $ROOT does not carry the i1335 session-release seam" >&2; exit 2; }

QUIET=$(ps aux | grep -Ei 'llama|mlx|dist_stage|ggml|bench_' | grep -v grep | grep -v i1335 || true)
if [ -n "$QUIET" ]; then
  echo "REFUSE: GPU not quiet:" >&2; echo "$QUIET" >&2; exit 2
fi

echo "=== PROVENANCE ==="
PREFLIGHT=""
for c in ../riir-reflex/scripts/bench_preflight.sh /Users/katopz/git/riir-reflex/scripts/bench_preflight.sh; do
  [ -x "$c" ] && PREFLIGHT="$c" && break
done
[ -n "$PREFLIGHT" ] || { echo "REFUSE: bench_preflight.sh not found (PROVENANCE is mandatory)" >&2; exit 2; }
"$PREFLIGHT" 2>&1 | tail -8 || echo "PROVENANCE-DEGRADED: preflight exited nonzero" >&2
echo "tree: $(git -C "$ROOT" rev-parse HEAD)"

echo "=== build harness (dist_stage, full-width arm + i1335 seam) ==="
CARGO_TARGET_DIR=$TARGET cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN after build" >&2; exit 2; }

echo "=== build vehicle (bench_809, armed) ==="
( cd "$AI" && CARGO_TARGET_DIR=/tmp/i809m5 cargo test \
  -p riir-gpu --features cubecl_runtime,ternary_gemm_batched,metal_tensor_gemm \
  --release --test bench_809_issue771_flash_cmma --no-run )

KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY="$KEY"
# The registered i1266 T4 posture: warm-up armed (the harness side runs a
# full warm-up prefill session before each measured rep over the SAME stage
# processes; the vehicle warms internally: 3 warm + 1 measured).
WARM_FLAGS="--warmup-rounds 1 --serve-sessions 2"
# i1335 T2 — the ARMED arm: census + flush + explicit memory_cleanup at
# every StageCompute::reset_state (each serve-session boundary).
export RIIR_DIST_SESSION_RELEASE=1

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
    "$BIN" $WARM_FLAGS --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/cells/tail_pp$L.last.log" 2>&1 &
  local TAIL_PID=$!
  sleep 8
  RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    "$BIN" $WARM_FLAGS --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/cells/head_pp$L.last.log" 2>&1
  wait "$TAIL_PID" || true
  # Engagement proof (both roles must carry the census line — the armed
  # seam's own line IS the proof the release ran).
  local missing=0
  for r in tail head; do
    grep -q "\[session-release\]" "$OUT/cells/${r}_pp$L.last.log" || {
      echo "ENGAGEMENT-MISS: no [session-release] census line in ${r}_pp$L log" >&2
      missing=1
    }
  done
  [ "$missing" = 0 ] || return 3
  grep -E "prefill .* tok in" "$OUT/cells/head_pp$L.last.log" | tail -1
}

echo "=== cells (registered posture, release ARMED) ==="
ENGAGE_FAIL=0
for L in 2048 "$L14" 32768; do
  V=$(vehicle_cell "$L")
  echo "vehicle pp$L = $V tok/s"
  for r in 1 2 3; do
    echo "--- harness pp$L rep $r (arm A: W_c=$L, session-release ARMED) ---"
    LINE=$(dist_cell "$L") || ENGAGE_FAIL=1
    [ -n "$LINE" ] || LINE="PARSE-MISS"
    echo "$LINE" | tee -a "$OUT/cells/harness_pp$L.times"
    grep -h "session-release" "$OUT/cells/tail_pp$L.last.log" "$OUT/cells/head_pp$L.last.log" \
      | sed "s/^/  census[$L]: /" | tee -a "$OUT/cells/session_release_census.txt"
  done
done
[ "$ENGAGE_FAIL" = 0 ] || { echo "REFUSE: engagement proof missing for some cell (exit 3 class)" >&2; exit 3; }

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
    verdict = "PASS" if ratio >= 0.95 else "FAIL"
    if ratio < 0.95:
        fails += 1
    print(f"pp{L}: vehicle {v:.2f} tok/s · harness(arm A, release ARMED) {d:.2f} tok/s · ratio {ratio:.3f}x · residual {residual*100:.1f}% — {verdict}")
print("I1335-T3 GATE:", "PASS" if fails == 0 else f"FAIL ({fails} length(s) under the 0.95x bar)")
EOF
echo "I1335-T3-DONE"
