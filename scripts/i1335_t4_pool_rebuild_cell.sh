#!/bin/sh
# i1335 T4 - the arm-v4 pool-rebuild clean-window cell (the warm==cold
# parity read, prereg v4-P1..P5 in .issues/1335_dist_second_session_release.md).
#
# Same registered shape as the i1335 T3 cell (scripts/i1335_t3_session_release_cell.sh),
# with FOUR changes:
#   1. W_c pinned to the PRODUCTION posture: RIIR_DIST_FULL_WIDTH_BLOCK=8192
#      for every length (bench 1350 / plan-641 T0: full width is the slowest
#      cell, 8192 beats it by ~22%; the clamp makes pp2048 arm-A-equivalent).
#      The full-width ladder itself is the live i1344/L2 lane's cell - not
#      re-run here (compose, never double-book).
#   2. Arm v4 in the tree: the session-boundary release now ALSO rebuilds the
#      dynamic pools (configure_memory_pools, layout-neutral SubSlices preset,
#      bounded 3-attempt retry). Engagement proof = the census line's
#      `pool-rebuild (v4 released N, rebuilt <bool> ...)` field; a missing
#      field is a green-blank refusal (exit 3).
#   3. The COLD class rides the SAME window: fresh processes, one session,
#      release UNARMED - the warm==cold parity pair is same-window by
#      construction (the T4 decision's recorded terminal shape: warm == cold
#      within noise; the >=0.95x pp32k absolute bar stays dead per bench
#      1344's falsifier).
#   4. The summary reads the parity shape + the v4 census delta (released
#      after rebuild vs v3's ~13 GB floor), never the absolute bar.
#
# Model: Bonsai-2.5 (the league pin). I1335_ROOT names the tree to BUILD -
# a worktree-pinned cell posture per the 1266 infra record; pass the
# worktree beside the siblings so ../katgpt-rs resolves.
#
# Run via `agent-mail rig run amo --exclusive` - never on a busy box
# (every prior window carried disclosed poison; this one must not).
set -eu

ROOT=${I1335_ROOT:-/Users/katopz/git/riir-infer}
cd "$ROOT"
AI=${I1335_AI_ROOT:-/Users/katopz/git/riir-ai}
MODEL=${I1335_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TARGET=${I1335_TARGET:-/tmp/i1335t4}
BIN=$TARGET/release/dist_stage
PORT=${I1335_PORT:-17673}
OUT=${I1335_OUT:-$ROOT/.benchmarks/1344_i1335_t4_pool_rebuild_cell}
W_C=${I1335_W_C:-8192}
mkdir -p "$OUT/cells"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
[ -d "$AI" ] || { echo "REFUSE: missing riir-ai sibling $AI" >&2; exit 2; }
[ -e "$AI/crates/riir-gpu/tests/bench_809_issue771_flash_cmma.rs" ] || {
  echo "REFUSE: bench_809 harness missing in riir-ai" >&2; exit 2; }

# The tree must carry the v4 machinery (the pool-rebuild step in the seam).
git -C "$ROOT" grep -q "configure_memory_pools" -- crates/riir-infer-dist/src/stage_gpu.rs \
  || { echo "REFUSE: $ROOT does not carry the i1335 v4 pool-rebuild seam" >&2; exit 2; }

# The real-quiet gate: the rig's exclusive lane knows MANAGED jobs only -
# an unmanaged sibling process (a raw bench, a seal-lane build storm) would
# poison the window the exact way the four prior windows died (x2/x86/x31
# receipts). Wait the noise out, bounded; refuse only past the budget.
# 'rustc' is the build-storm signature (a cargo build always runs rustc
# children); 'cargo' itself is a FALSE POSITIVE - every ~/.cargo/bin path
# (agent-mail claude-hook, permanent 0%-CPU residents) matches it and the
# gate would never open (r2 refused on exactly that).
QUIET_PAT='llama|mlx|dist_stage|ggml|bench_|rustc'
WAIT_LEFT=${I1335_QUIET_WAIT:-3600}
while true; do
  QUIET=$(ps aux | grep -Ei "$QUIET_PAT" | grep -v grep | grep -v i1335 || true)
  if [ -z "$QUIET" ]; then
    break
  fi
  if [ "$WAIT_LEFT" -le 0 ]; then
    echo "REFUSE: box not quiet after the bounded wait (${I1335_QUIET_WAIT:-3600}s):" >&2
    echo "$QUIET" | head -5 >&2
    exit 2
  fi
  echo "quiet-wait: noise present, ${WAIT_LEFT}s of budget left:" >&2
  echo "$QUIET" | head -3 >&2
  sleep 60
  WAIT_LEFT=$((WAIT_LEFT - 60))
done
echo "quiet-gate: box quiet, cell window open"

echo "=== PROVENANCE ==="
PREFLIGHT=""
for c in ../riir-reflex/scripts/bench_preflight.sh /Users/katopz/git/riir-reflex/scripts/bench_preflight.sh; do
  [ -x "$c" ] && PREFLIGHT="$c" && break
done
[ -n "$PREFLIGHT" ] || { echo "REFUSE: bench_preflight.sh not found (PROVENANCE is mandatory)" >&2; exit 2; }
"$PREFLIGHT" 2>&1 | tail -8 || echo "PROVENANCE-DEGRADED: preflight exited nonzero" >&2
echo "tree: $(git -C "$ROOT" rev-parse HEAD)"

echo "=== build harness (dist_stage, v4 seam + production width) ==="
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
# The registered T3 posture for the WARM arm; the COLD leg drops the warm-up
# and runs one session on fresh processes (the cold class, unarmed).
WARM_FLAGS="--warmup-rounds 1 --serve-sessions 2"
COLD_FLAGS="--serve-sessions 1"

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
  python3 - "$1" "$2" <<'PYEOF'
import re, sys
log, pat = sys.argv[1], sys.argv[2]
m = re.search(pat, open(log, encoding="utf-8", errors="replace").read())
print(m.group(1) if m else "PARSE-MISS")
PYEOF
}

dist_run() { # $1 = length  $2 = flags  $3 = armed(1|0)  $4 = tag
  local L="$1" FLAGS="$2" ARMED="$3" TAG="$4"
  local ctx=$((L + 256))
  local ARM_ENV=""
  [ "$ARMED" = "1" ] && ARM_ENV="RIIR_DIST_SESSION_RELEASE=1"
  env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W_C" $ARM_ENV \
    "$BIN" $FLAGS --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/cells/${TAG}_tail_pp$L.last.log" 2>&1 &
  local TAIL_PID=$!
  sleep 8
  env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W_C" $ARM_ENV \
    "$BIN" $FLAGS --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/cells/${TAG}_head_pp$L.last.log" 2>&1
  wait "$TAIL_PID" || true
  grep -E "prefill .* tok in" "$OUT/cells/${TAG}_head_pp$L.last.log" | tail -1
}

engage_check() { # $1 = length  $2 = tag (warm cells only: the armed seam must have run AND rebuilt)
  local L="$1" TAG="$2" missing=0
  for r in tail head; do
    grep -q "pool-rebuild" "$OUT/cells/${TAG}_${r}_pp$L.last.log" 2>/dev/null || {
      echo "ENGAGEMENT-MISS: no v4 pool-rebuild census field in ${TAG}_${r}_pp$L log" >&2
      missing=1
    }
    grep -qE "session-release.*rebuilt (true|false)" "$OUT/cells/${TAG}_${r}_pp$L.last.log" 2>/dev/null || {
      echo "ENGAGEMENT-MISS: no rebuilt verdict in ${TAG}_${r}_pp$L log" >&2
      missing=1
    }
  done
  [ "$missing" = 0 ] || return 3
}

echo "=== cells (clean window: v4 pool-rebuild armed WARM vs UNARMED COLD, W_c=$W_C) ==="
ENGAGE_FAIL=0
for L in 2048 16384 32768; do
  V=$(vehicle_cell "$L")
  echo "vehicle pp$L = $V tok/s"
  # COLD class: fresh processes, one session, release UNARMED.
  for r in 1 2 3; do
    echo "--- harness pp$L rep $r (COLD, unarmed, 1 session) ---"
    LINE=$(dist_run "$L" "$COLD_FLAGS" 0 cold) || true
    [ -n "$LINE" ] || LINE="PARSE-MISS"
    echo "$LINE" | tee -a "$OUT/cells/cold_pp$L.times"
  done
  # WARM arm: warmup session + the armed v4 release at the boundary + measured session.
  for r in 1 2 3; do
    echo "--- harness pp$L rep $r (WARM, v4 pool-rebuild ARMED, 2 sessions) ---"
    LINE=$(dist_run "$L" "$WARM_FLAGS" 1 warm) || ENGAGE_FAIL=1
    [ -n "$LINE" ] || LINE="PARSE-MISS"
    echo "$LINE" | tee -a "$OUT/cells/warm_pp$L.times"
    engage_check "$L" warm || ENGAGE_FAIL=1
    grep -h "session-release" "$OUT/cells/warm_tail_pp$L.last.log" "$OUT/cells/warm_head_pp$L.last.log" \
      | sed "s/^/  census[$L]: /" | tee -a "$OUT/cells/session_release_census.txt"
  done
done
[ "$ENGAGE_FAIL" = 0 ] || { echo "REFUSE: engagement proof missing for some cell (exit 3 class)" >&2; exit 3; }

echo "=== summary (the parity shape, never the dead absolute bar) ==="
python3 - "$OUT" <<'PYEOF'
import re, sys, statistics
out = sys.argv[1]
def med(kind, L):
    xs = []
    try:
        for line in open(f"{out}/cells/{kind}_pp{L}.times", encoding="utf-8"):
            m = re.search(r"prefill (\d+) tok in ([0-9.]+)s", line)
            if m:
                xs.append(float(m.group(1)) / float(m.group(2)))
    except FileNotFoundError:
        return None
    return statistics.median(xs) if xs else None
def vehicle(L):
    try:
        txt = open(f"{out}/cells/vehicle_pp{L}.log", encoding="utf-8", errors="replace").read()
    except FileNotFoundError:
        return None
    m = re.search(rf"P=\s*{L}: ARMED median\s+([0-9.]+) tok/s", txt)
    return float(m.group(1)) if m else None
fails = 0
for L in (2048, 16384, 32768):
    c, w, v = med("cold", L), med("warm", L), vehicle(L)
    if c is None or w is None:
        print(f"pp{L}: PARSE-MISS cold={c} warm={w}")
        fails += 1
        continue
    ratio = w / c
    verdict = "PARITY" if ratio >= 0.95 else "GAP"
    if ratio < 0.95:
        fails += 1
    anchor = f" · vehicle {v:.2f} tok/s · warm/vehicle {w/v:.3f}x" if v else ""
    print(f"pp{L}: cold {c:.2f} tok/s · warm(v4 armed) {w:.2f} tok/s · warm/cold {ratio:.3f}x — {verdict}{anchor}")
print("I1335-T4 PARITY:", "PASS (warm == cold within noise)" if fails == 0 else f"GAP ({fails} length(s) below 0.95x - record the census delta as the receipt)")
PYEOF
echo "I1335-T4-DONE"
