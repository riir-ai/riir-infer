#!/bin/sh
# Issue 1266 T1/T2 — the pp32k superlinear residual: footprint + split probe.
#
# Arms are `TAG:SPLIT:CTXPAD[:BLOCK]` (ctx = L + CTXPAD; BLOCK = the
# full-width block width W_c, or HEAD/TAIL widths, default L — the incumbent
# whole-prompt block. Different widths keep the stages serial):
#   B   32:256 — Bench 1288's arm A verbatim (the 0.807x cell)
#   S16 16:256 — head 16 layers / tail 48 (H1: the heavier stage carries
#                more full-width scratch; predicts S16/S48 asymmetry)
#   S48 48:256 — head 48 / tail 16
#   C1  32:1   — ctx L+1 (H3: the 33024-row KV sizing vs the vehicle's 32768)
# Per run: wall (head's prefill line), vm_stat pageouts + swapouts delta, and
# the peak RSS of each stage process (sampled every 1 s). The vehicle's
# same-window figure is Bench 1288's 40.82 s (not re-measured here: this cell
# ranks arms against each other and against B).
#
# Run via `agent-mail rig run amo --exclusive` — never on a busy box.
set -eu

# I1266_ROOT: the tree to BUILD (a clean worktree when the main checkout
# carries a sibling's WIP); receipts still land under it.
ROOT=${I1266_ROOT:-/Users/katopz/git/riir-infer}
cd "$ROOT"
# Bonsai-2.5 (the league pin, ai-1263 closed on it). The PQ2_0 predecessor
# is RETIRED from this box (ai-1263 T5 DO, sha256-pinned re-downloadable);
# set I1266_MODEL to the old path only after a deliberate restore.
MODEL=${I1266_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TARGET=${I1266_TARGET:-/tmp/i1263t3}
BIN=$TARGET/release/dist_stage
PORT=17661
L=${I1266_LEN:-32768}
PAIRS=${I1266_PAIRS:-2}
ARMS=${I1266_ARMS:-"B:32:256 S16:16:256 S48:48:256 C1:32:1"}
OUT=${I1266_OUT:-$ROOT/.benchmarks/1289_i1266_t2_footprint_probe/cells}
mkdir -p "$OUT"
MISSING=0

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
QUIET=$(ps aux | grep -Ei 'llama|mlx|dist_stage|ggml|bench_' | grep -v grep | grep -v i1266 || true)
if [ -n "$QUIET" ]; then
  echo "REFUSE: GPU not quiet:" >&2; echo "$QUIET" >&2; exit 2
fi

# Quiet-settle (the i1240-v6 storm lesson, attempt v4's ×33-poison run): the
# GPU grep above cannot see a CPU contender's wall tax — a foreign cargo build
# saturating cores during the cells voids every wall leg it overlaps. Wait the
# storm out BEFORE building; refuse loud if it never settles. Zed/editor-class
# residents are disclosed by the preflight, never gated here (the owner
# 2026-08-14 exemption); a NEW contender mid-run stays the rig poison
# detector's adjudication (keep/cancel on its mail).
SETTLES=${I1266_SETTLES:-12}
SLEEP=${I1266_SLEEP:-60}
MAXLOAD=${I1266_MAXLOAD:-6.0}
i=0
LOAD=0
while [ "$i" -lt "$SETTLES" ]; do
  LOAD=$(uptime | sed -E 's/.*load averages?: ([0-9.]+).*/\1/')
  ok=$(awk -v l="$LOAD" -v m="$MAXLOAD" 'BEGIN{print (l<m)?1:0}')
  [ "$ok" = 1 ] && break
  i=$((i + 1))
  echo "settle $i/$SETTLES: load $LOAD >= $MAXLOAD — waiting ${SLEEP}s"
  sleep "$SLEEP"
done
[ "$i" -lt "$SETTLES" ] || { echo "REFUSE: load never settled below $MAXLOAD after $SETTLES probes (last $LOAD)" >&2; exit 7; }
echo "quiet-settle: load $LOAD < $MAXLOAD"

echo "=== PROVENANCE ==="
PREFLIGHT=""
for c in ../riir-reflex/scripts/bench_preflight.sh /Users/katopz/git/riir-reflex/scripts/bench_preflight.sh; do
  [ -x "$c" ] && PREFLIGHT="$c" && break
done
[ -n "$PREFLIGHT" ] || { echo "REFUSE: bench_preflight.sh not found (PROVENANCE is mandatory)" >&2; exit 2; }
"$PREFLIGHT" 2>&1 | tail -8 || echo "PROVENANCE-DEGRADED: preflight exited nonzero" >&2
# I1266_PREBUILT=1: a box that gets binaries only (bmo). Nothing is built;
# I1266_TREE names the commit dist_stage came from, I1266_V_BIN the bench_809
# test binary, and both are printed with their digests.
PREBUILT=${I1266_PREBUILT:-0}
V_BIN=${I1266_V_BIN:-}
if [ "$PREBUILT" = 1 ]; then
  [ -n "${I1266_TREE:-}" ] || { echo "REFUSE: I1266_PREBUILT needs I1266_TREE (the built commit)" >&2; exit 2; }
  case " $ARMS " in
    *" V"*) [ -x "$V_BIN" ] || { echo "REFUSE: the V arm needs I1266_V_BIN (got '$V_BIN')" >&2; exit 2; } ;;
  esac
  echo "tree: $I1266_TREE (prebuilt)"
else
  echo "tree: $(git rev-parse HEAD)"
  echo "=== build (the T3 feature set; Bench 1288's binary dir) ==="
  CARGO_TARGET_DIR=$TARGET cargo build --release \
    -p riir-infer-dist --bin dist_stage \
    --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
fi
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN" >&2; exit 2; }
if [ "$PREBUILT" = 1 ]; then shasum -a 256 "$BIN" ${V_BIN:+"$V_BIN"}; fi

RIIR_DIST_KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY
# Issue 1266 T3: the honest warm-up leg — a full prefill session BEFORE the
# measured one over the SAME stage processes (symmetric with the vehicle's
# warm-pass posture: bench_809 runs 3 warm + 1 measured). The tail serves
# 2 sessions with a state reset between; the head resets before the
# measured pass. I1266_WARMUP=0 is the exact-literal demote (the cold
# single pass = the pre-T3 posture, byte-identical).
WARMUP=${I1266_WARMUP:-1}
WARM_FLAGS=""
WARM_DIV=1
[ "$WARMUP" = "0" ] || { WARM_FLAGS="--warmup-rounds 1 --serve-sessions 2"; WARM_DIV=2; }
# Issue 1266 T1: the per-leg scoreboard (head pfwd/enc/send, tail recv/dec/pfwd);
# one bool load per site when unset, so it stays out of the B-vs-V wall read.
export RIIR_DIST_STEP_TIMING=${I1266_STEP_TIMING:-1}
# The vehicle wall anchor for the ratio line when no V arm runs in-window
# (Bench 1288 same-window, PQ2_0 era). A measured V median always wins.
export I1266_VEHICLE_ANCHOR=${I1266_VEHICLE_ANCHOR:-40.82}

vmstat_pages() { # prints "pageouts swapouts"
  vm_stat | awk -F: '/Pageouts/ {gsub(/[ .]/,"",$2); po=$2} /Swapouts/ {gsub(/[ .]/,"",$2); so=$2} END {print po+0, so+0}'
}

sampler() { # $1 = pid file dir; writes peak RSS (KB) per role until stop file appears
  D="$1"; ph=0; pt=0
  while [ ! -e "$D/stop" ]; do
    for r in head tail; do
      [ -s "$D/$r.pid" ] || continue
      k=$(ps -o rss= -p "$(cat "$D/$r.pid")" 2>/dev/null | tr -d ' ' || true)
      [ -n "$k" ] || continue
      if [ "$r" = head ] && [ "$k" -gt "$ph" ]; then ph=$k; fi
      if [ "$r" = tail ] && [ "$k" -gt "$pt" ]; then pt=$k; fi
    done
    echo "$ph $pt" > "$D/peak"
    sleep 1
  done
}

# The vehicle arm (`V`): bench_809 armed, one process, B809_PASSES=1 — it
# runs 3 warm passes + 1 measured, so its swapouts are reported PER PASS
# (delta / 4) to compare with one harness run (= one pass). Its RSS is the
# cargo-test binary's (the sampler follows the newest bench_809 pid).
AI=${I1266_AI_ROOT:-/Users/katopz/git/riir-ai}
vrun() { # the vehicle command: the shipped binary, or cargo in the riir-ai tree
  if [ "$PREBUILT" = 1 ]; then
    "$V_BIN" "$@"
  else
    cd "$AI" && CARGO_TARGET_DIR=/tmp/i809m5 cargo test -p riir-gpu \
      --features cubecl_runtime,ternary_gemm_batched,metal_tensor_gemm \
      --release --test bench_809_issue771_flash_cmma -- "$@"
  fi
}
vcell() {
  D=$(mktemp -d /tmp/i1266cell.XXXXXX)
  set -- $(vmstat_pages); PO0=$1; SO0=$2
  ( while [ ! -e "$D/stop" ]; do
      pgrep -n -f bench_809_issue771_flash_cmma > "$D/tail.pid" 2>/dev/null || true
      sleep 1
    done ) &
  FPID=$!
  sampler "$D" &
  SPID=$!
  ( export B809_LENGTHS="$L" B809_PASSES=1 BONSAI_GGUF="$MODEL" B809_TENSOR_ARMED=1 \
      RIIR_PREFILL_ATTN_METAL_TENSOR=1 RIIR_METAL_TENSOR_RELAXED=1
    vrun --ignored --nocapture --test-threads=1
  ) > "$OUT/vehicle_V.log" 2>&1 || true
  touch "$D/stop"; wait "$SPID" 2>/dev/null || true; wait "$FPID" 2>/dev/null || true
  set -- $(vmstat_pages); PO1=$1; SO1=$2
  PEAK=$(cat "$D/peak" 2>/dev/null || echo "0 0")
  rm -rf "$D"
  W=$(grep -E "^\s*\[armed\]\s+[0-9.]+s" "$OUT/vehicle_V.log" | tail -1 | sed -E 's/^[^0-9]*([0-9.]+)s.*/\1/')
  [ -n "$W" ] || W=PARSE-MISS
  echo "V split=64 ctx=$L prefill $L tok in ${W}s · vehicle 4 passes · pageouts+$(( (PO1 - PO0) / 4 )) swapouts+$(( (SO1 - SO0) / 4 )) · peakRSS_KB head/tail $PEAK" | tee -a "$OUT/times.txt"
}

cell() { # $1 = TAG:SPLIT:CTXPAD[:BLOCK]  (TAG V = the vehicle arm)
  [ "${1%%:*}" = V ] && { vcell; return; }
  TAG=${1%%:*}; REST=${1#*:}; SPLIT=${REST%%:*}; REST=${REST#*:}
  PAD=${REST%%:*}; BLOCK=$L
  case "$REST" in *:*) BLOCK=${REST#*:} ;; esac
  HBLOCK=${BLOCK%%/*}; TBLOCK=${BLOCK#*/}
  ctx=$((L + PAD))
  D=$(mktemp -d /tmp/i1266cell.XXXXXX)
  set -- $(vmstat_pages); PO0=$1; SO0=$2
  sampler "$D" &
  SPID=$!
  RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$TBLOCK" \
    "$BIN" $WARM_FLAGS --role tail --model "$MODEL" --split "$SPLIT" \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/tail_${TAG}.log" 2>&1 &
  TAIL_PID=$!
  echo "$TAIL_PID" > "$D/tail.pid"
  sleep 8
  RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$HBLOCK" \
    "$BIN" $WARM_FLAGS --role head --model "$MODEL" --split "$SPLIT" \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/head_${TAG}.log" 2>&1 &
  HEAD_PID=$!
  echo "$HEAD_PID" > "$D/head.pid"
  wait "$HEAD_PID" || true
  wait "$TAIL_PID" || true
  touch "$D/stop"; wait "$SPID" 2>/dev/null || true
  set -- $(vmstat_pages); PO1=$1; SO1=$2
  PEAK=$(cat "$D/peak" 2>/dev/null || echo "0 0")
  rm -rf "$D"
  LINE=$(grep -E "prefill .* tok in" "$OUT/head_${TAG}.log" | tail -1 || true)
  GEN=$(grep -E "^generated:" "$OUT/head_${TAG}.log" | tail -1 || true)
  [ -n "$LINE" ] || LINE="PARSE-MISS"
  WARMNOTE=""
  [ "$WARMUP" = "0" ] || WARMNOTE=" · warmup1"
  echo "$TAG split=$SPLIT ctx=$ctx $LINE · $GEN · pageouts+$(( (PO1 - PO0) / WARM_DIV )) swapouts+$(( (SO1 - SO0) / WARM_DIV )) · peakRSS_KB head/tail $PEAK$WARMNOTE" | tee -a "$OUT/times.txt"
  for r in head tail; do
    line=$(grep -h "step-timing\[$r\]" "$OUT/${r}_${TAG}.log" | tail -1 || true)
    if [ -n "$line" ]; then
      printf '  %s %s\n' "$TAG" "$line" | tee -a "$OUT/legs.txt"
    else
      echo "  $TAG STEP-TIMING-MISSING role=$r — green-blank refusal class (issue 1266 T1 v3)" | tee -a "$OUT/legs.txt"
      MISSING=1
    fi
  done
}

echo "=== cells (pp$L, round-robin [$ARMS], $PAIRS round(s)) ==="
i=1
while [ "$i" -le "$PAIRS" ]; do
  for a in $ARMS; do
    cell "$a"
    # Later rounds reuse the log names, so keep a copy per round.
    for f in "$OUT"/*_"${a%%:*}".log; do cp "$f" "$f.r$i"; done
  done
  i=$((i + 1))
done

[ "$MISSING" -eq 0 ] || { echo "REFUSE: step-timing legs missing for some cell (the v3 green-blank class)" >&2; exit 3; }

echo "=== summary ==="

python3 - "$OUT/times.txt" <<'EOF'
import re, sys, statistics
rows = {}
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"(\w+) split=(\d+) ctx=(\d+) .*prefill \d+ tok in ([0-9.]+)s.*pageouts\+(-?\d+) swapouts\+(-?\d+) · peakRSS_KB head/tail (\d+) (\d+)", line.strip())
    if not m:
        print("PARSE-MISS:", line.strip()); continue
    rows.setdefault(m.group(1), []).append((float(m.group(4)), int(m.group(5)), int(m.group(6)), int(m.group(7)), int(m.group(8))))
import os
VEHICLE = float(os.environ.get("I1266_VEHICLE_ANCHOR", "40.82"))
vs = rows.get("V")
if vs:  # a same-window V arm outranks the recorded anchor
    VEHICLE = statistics.median(r[0] for r in vs)
for t, rs in rows.items():
    w = statistics.median(r[0] for r in rs)
    print(f"{t}: wall {w:.1f}s {[r[0] for r in rs]} · vs vehicle {VEHICLE / w:.3f}x · pageouts {[r[1] for r in rs]} swapouts {[r[2] for r in rs]} · peak RSS GB head/tail {[(round(r[3]/1048576,1), round(r[4]/1048576,1)) for r in rs]}")
EOF
echo "I1266-T2-DONE"
