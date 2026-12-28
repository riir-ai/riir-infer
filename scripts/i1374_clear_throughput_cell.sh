#!/bin/sh
# i1374 - the bind-group cache-clear throughput cell (the ABBA control/clear
# read, preregistered by the issue's own spec: "Check throughput under quiet
# preflight with balanced arm order. Require exact tokens and at least 0.95x
# control throughput before considering promotion." + "For timing use ABBA,
# one binary without allocation counters or width tracing, same inputs.
# Compare total control wall time divided by total clear wall time for equal
# work, including rebuilds from head launch through tail exit. Require
# preflight before and after each arm and identical tokens throughout.")
#
# Registered shape (the i1335_t4 cell, scripts/i1335_t4_pool_rebuild_cell.sh):
#   Bonsai 2.5 PQ2_0, split 32, W_c 8192 (RIIR_DIST_FULL_WIDTH + _BLOCK),
#   session-release armed (RIIR_DIST_SESSION_RELEASE=1) in BOTH arms,
#   warmup 1 + 2 measured sessions, --max-new 16 --no-eos (the parity job's
#   16-id shape, 5a1248c0), prompt = (i*13+7) mod 32749, prefill-chunk 512.
# The ONLY arm delta is I1374_CLEAR (the vendored env-gated clear in
# cubecl-wgpu's memory_cleanup, landed with this script).
#
# Arms: ABBA x2 sets (C, X, X, C) x 2 = 8 runs, one release binary, env
# differs only. Exact tokens asserted across ALL runs (warmup ids + measured
# ids must match run 1 byte-for-byte). Verdict: wall_ratio = total_control /
# total_clear >= 0.95 AND every ABBA pair agrees in direction.
#
# PROMOTED posture (verdict round 1, bench 1404): the clear is DEMOTE-ONLY
# inside the armed session-release window — `RIIR_DIST_SESSION_RELEASE_CLEAR_BG`
# exact `0` = the incumbent no-clear (control arm), unset = clear (armed
# arm). The engagement state is named by the [session-release] census line
# ("bind-group cache cleared pre-cleanup" / "clear DEMOTED").
#
# Run via `agent-mail rig run <rig> --exclusive` - never on a busy box.
set -eu

ROOT=${I1374_ROOT:-/Users/katopz/git/riir-infer}
MODEL=${I1374_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TARGET=${I1374_TARGET:-/tmp/i1374cell}
BIN=$TARGET/release/dist_stage
PORT=${I1374_PORT:-17677}
OUT=${I1374_OUT:-$ROOT/.benchmarks/i1374_cell}
L=${I1374_LEN:-32768}
W_C=${I1374_W_C:-8192}
MAX_NEW=${I1374_MAX_NEW:-16}
SETS=${I1374_SETS:-2}
mkdir -p "$OUT/cells"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }

# The tree must carry the i1374 arm (the vendored clear-on-cleanup static +
# the dist session-release scoping).
git -C "$ROOT" grep -q "BIND_GROUP_CACHE_CLEAR_ON_CLEANUP" -- vendor/cubecl-wgpu-0.11.0-pre.2/src/compute/stream.rs \
  || { echo "REFUSE: $ROOT does not carry the i1374 vendored clear arm" >&2; exit 2; }
git -C "$ROOT" grep -q "RIIR_DIST_SESSION_RELEASE_CLEAR_BG" -- crates/riir-infer-dist/src/stage_gpu.rs \
  || { echo "REFUSE: $ROOT does not carry the session-release clear scoping" >&2; exit 2; }
git -C "$ROOT" diff --quiet -- vendor/ crates/ \
  || { echo "REFUSE: dirty tree (allocation counters or width tracing would taint the one-binary claim)" >&2; exit 2; }

# The real-quiet gate (the i1335 r2 lesson: 'cargo' is a FALSE POSITIVE -
# every ~/.cargo/bin resident matches it; rustc is the build-storm signature).
QUIET_PAT='llama|mlx|dist_stage|ggml|bench_|rustc'
WAIT_LEFT=${I1374_QUIET_WAIT:-3600}
while true; do
  QUIET=$(ps aux | grep -Ei "$QUIET_PAT" | grep -v grep | grep -v i1374 || true)
  if [ -z "$QUIET" ]; then
    break
  fi
  if [ "$WAIT_LEFT" -le 0 ]; then
    echo "REFUSE: box not quiet after the bounded wait (${I1374_QUIET_WAIT:-3600}s):" >&2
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
  [ -f "$c" ] && PREFLIGHT="$c" && break
done
[ -n "$PREFLIGHT" ] || { echo "REFUSE: bench_preflight.sh not found (PROVENANCE is mandatory)" >&2; exit 2; }
echo "tree: $(git -C "$ROOT" rev-parse HEAD)"
echo "model: $(basename "$MODEL") $(stat -f%z "$MODEL") bytes"

echo "=== build harness (dist_stage, ONE release binary, no counters/no tracing) ==="
CARGO_TARGET_DIR=$TARGET cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN after build" >&2; exit 2; }

KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY="$KEY"
# BOTH arms carry the identical env set except I1374_CLEAR; allocation
# counters and width tracing stay UNSET (the one-binary claim).
FLAGS="--warmup-rounds 1 --serve-sessions 2"

preflight_leg() { # $1 = tag
  echo "--- preflight [$1] ---"
  sh "$PREFLIGHT" > "$OUT/cells/preflight_$1.log" 2>&1 \
    || { echo "REFUSE: preflight FAILED for $1 (PROVENANCE is mandatory)" >&2; exit 2; }
  grep -E 'PROVENANCE|verdict|PASS|powermode|load' "$OUT/cells/preflight_$1.log" | tail -3
}

run_arm() { # $1 = run tag, $2 = clear(0|1)
  local TAG="$1" CLEAR="$2"
  # DEMOTE-ONLY: the control arm demotes with the exact `0`; the clear arm
  # leaves the env unset (the promoted default inside the armed window).
  local CLEAR_ENV=""
  [ "$CLEAR" = "0" ] && CLEAR_ENV="RIIR_DIST_SESSION_RELEASE_CLEAR_BG=0"
  local ctx=$((L + 256))
  preflight_leg "${TAG}_pre"
  local T0=$(date +%s)
  env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W_C" \
    RIIR_DIST_SESSION_RELEASE=1 $CLEAR_ENV \
    "$BIN" $FLAGS --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/cells/${TAG}_tail.log" 2>&1 &
  local TAIL_PID=$!
  sleep 8
  env RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W_C" \
    RIIR_DIST_SESSION_RELEASE=1 $CLEAR_ENV \
    "$BIN" $FLAGS --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new "$MAX_NEW" --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/cells/${TAG}_head.log" 2>&1
  wait "$TAIL_PID" || true
  local T1=$(date +%s)
  preflight_leg "${TAG}_post"
  # Engagement proof: the armed session-release census MUST have run and
  # named the bind-group clear state (both stages, both postures spelled).
  local CLEAR_SPELL="cleared pre-cleanup"
  [ "$CLEAR" = "0" ] && CLEAR_SPELL="clear DEMOTED"
  grep -q "session-release" "$OUT/cells/${TAG}_tail.log" \
    || { echo "ENGAGEMENT-MISS: no session-release census in ${TAG}_tail" >&2; exit 3; }
  grep -q "session-release" "$OUT/cells/${TAG}_head.log" \
    || { echo "ENGAGEMENT-MISS: no session-release census in ${TAG}_head" >&2; exit 3; }
  grep -q "bind-group cache $CLEAR_SPELL" "$OUT/cells/${TAG}_tail.log" \
    || { echo "ENGAGEMENT-MISS: 'bind-group cache $CLEAR_SPELL' not in ${TAG}_tail" >&2; exit 3; }
  grep -q "bind-group cache $CLEAR_SPELL" "$OUT/cells/${TAG}_head.log" \
    || { echo "ENGAGEMENT-MISS: 'bind-group cache $CLEAR_SPELL' not in ${TAG}_head" >&2; exit 3; }
  # Exact tokens: the measured session's generated ids + the warmup ids.
  grep -q "^generated: \[" "$OUT/cells/${TAG}_head.log" \
    || { echo "TOKEN-MISS: no generated ids in ${TAG}_head" >&2; exit 3; }
  grep -q "warm_ids: \[" "$OUT/cells/${TAG}_head.log" \
    || { echo "TOKEN-MISS: no warm_ids in ${TAG}_head" >&2; exit 3; }
  echo "$T1 $T0" | awk '{printf "%s total_wall=%ds\n", "'"$TAG"'", $1 - $2}' \
    | tee -a "$OUT/cells/walls.txt"
  grep -E "^prefill |^generated: |warm_ids" "$OUT/cells/${TAG}_head.log" \
    | sed "s/^/[$TAG] /" | tee -a "$OUT/cells/tokens.txt"
}

echo "=== cells (ABBA x $SETS sets: C=control I1374_CLEAR unset, X=clear armed) ==="
N=0
for s in $(seq 1 "$SETS"); do
  run_arm "s${s}_c1" 0
  run_arm "s${s}_x1" 1
  run_arm "s${s}_x2" 1
  run_arm "s${s}_c2" 0
  N=$((N + 1))
done

echo "=== exact-tokens assertion (every run identical to run 1) ==="
python3 - "$OUT" <<'PYEOF'
import re, sys, pathlib
out = pathlib.Path(sys.argv[1])
toks = sorted((out / "cells").glob("s*_c*_head.log")) + sorted((out / "cells").glob("s*_x*_head.log"))
sigs = {}
for log in toks:
    text = log.read_text(encoding="utf-8", errors="replace")
    gen = re.search(r"^generated: (\[.*\])", text, re.M)
    warm = re.search(r"warm_ids: (\[.*\])", text)
    if not gen or not warm:
        print(f"TOKEN-MISS: {log.name} missing ids"); sys.exit(3)
    sigs[log.name] = (gen.group(1), warm.group(1))
first_name, first = next(iter(sigs.items()))
bad = [n for n, s in sigs.items() if s != first]
if bad:
    print(f"TOKENS-DIVERGE: {bad} differ from {first_name}"); sys.exit(3)
print(f"TOKENS-EXACT: all {len(sigs)} runs identical to {first_name}")
PYEOF

echo "=== verdict (ABBA pairs + the 0.95x bar) ==="
python3 - "$OUT" <<'PYEOF'
import re, sys, pathlib
out = pathlib.Path(sys.argv[1])
walls = {}
for line in (out / "cells" / "walls.txt").read_text().splitlines():
    m = re.match(r"(\S+) total_wall=(\d+)s", line)
    if m:
        walls[m.group(1)] = int(m.group(2))
sets = sorted({n.split("_")[0] for n in walls})
pair_dirs = []
tot_c = tot_x = 0
for s in sets:
    c = (walls[f"{s}_c1"] + walls[f"{s}_c2"]) / 2
    x = (walls[f"{s}_x1"] + walls[f"{s}_x2"]) / 2
    pair_dirs.append(c / x if x else float("inf"))
    tot_c += walls[f"{s}_c1"] + walls[f"{s}_c2"]
    tot_x += walls[f"{s}_x1"] + walls[f"{s}_x2"]
    print(f"set {s}: control avg {c:.0f}s  clear avg {x:.0f}s  c/x {c/x:.4f}")
ratio = tot_c / tot_x if tot_x else float("inf")
dirs_ok = all(r >= 1.0 for r in pair_dirs) or all(r < 1.0 for r in pair_dirs)
print(f"TOTAL: control {tot_c}s / clear {tot_x}s = wall_ratio {ratio:.4f}")
print(f"ABBA pair directions: {['%.4f' % r for r in pair_dirs]} (agreement: {dirs_ok})")
if ratio >= 0.95 and dirs_ok:
    print("VERDICT: PASS - clear throughput >= 0.95x control; promotion cell may be adjudicated")
else:
    print("VERDICT: FAIL/BAR-MISS - the clear stays unshipped (issue 1374 stays opt-in)")
PYEOF
echo "=== cell complete: $OUT ==="
