#!/bin/sh
# Plan 641 T0 — the width-curve probe (the SHAPE half: PQ2_0 on amo).
#
# Measures per-token prefill cost vs compute-block width W_c on the ARMED
# stack: RIIR_DIST_FULL_WIDTH=1 with RIIR_DIST_FULL_WIDTH_BLOCK in
# {4096, 8192, 16384, 32768} over a 32768-token prompt, loopback head+tail
# (the wire is 0.17-0.24% of the hop — Bench 1250 §3 — so loopback is
# honest for a per-box compute curve). The scored W_c decision still
# requires T0_MODEL pointing at Bonsai-2.5
# (predecessor rows do not transfer — riir-ai Issue 1263's rule).
#
# Cells run SERIALLY on an exclusive box (the contaminate law); every
# figure carries `scripts/bench_preflight.sh` PROVENANCE from the driver.
# Verify per-block zero-copy Metal dispatches on both stages. The trace
# fields are absolute position, block rows, f32 dispatches and f16-B dispatches.
set -eu

cd "$(dirname "$0")/.."
OUT=${T0_OUT:-/tmp/i1263_t0_curve}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

MODEL=${T0_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf}
[ -s "$MODEL" ] || { echo "Missing model: $MODEL" >&2; exit 2; }
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-/tmp/i1263}
BIN=$CARGO_TARGET_DIR/release/dist_stage
KEY=$(openssl rand -hex 32)
PREFLIGHT=${T0_PREFLIGHT:-../riir-reflex/scripts/bench_preflight.sh}
PORT=17623
PROMPT_LEN=32768

# Rebuild release AFTER the i1264 fix so the binary carries the guards.
cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN after build" >&2; exit 2; }

echo "=== PROVENANCE ==="
codesign --verify "$BIN"
"$PREFLIGHT"
echo "=== GPU exclusivity census ==="
ps aux | grep -E "cargo|riir|dist_stage" | grep -v grep | grep -v "$$" | head -5 || true

# The 32768-id prompt: deterministic varied ids (the pin's generator,
# widened). One construction, reused verbatim across cells so every cell
# measures the SAME tokens.
PROMPT_IDS=$(python3 -c 'print(",".join(str(((i*13+7)%32749)) for i in range(32768)))')

export RIIR_DIST_TRACE_WIDTH=1 RIIR_PREFILL_F16B=1 RIIR_PREFILL_F16B_PLACEBO=0 RIIR_PREFILL_F16B_TAP=0
unset RIIR_PREFILL_F16B_FAMILIES
check_dispatch() {
  awk -v width="$W" -v total="$PROMPT_LEN" '
    /no zerocopy cache|zero-copy dispatch failed|f16b twin dispatch failed/ { bad=1 }
    $1 == "[width-dispatch]" {
      if (NF != 5 || $2 !~ /^[0-9]+$/ || $2 != pos+0 || $3 != width || $4 != "0" || $5 !~ /^[1-9][0-9]*$/) bad=1
      pos += width
    }
    END { if (bad || pos != total) exit 1 }
  ' "$1" || {
    echo "REFUSE: missing, mixed or unexpected dispatches in $1" >&2
    return 1
  }
}
echo "=== cells ==="
for W in 4096 8192 16384 32768; do
  echo "--- W_c=$W ---"
  RIIR_DIST_KEY="$KEY" RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W" \
    "$BIN" --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx 40960 --backend gpu \
    > "$OUT/tail_w$W.log" 2>&1 &
  TAIL_PID=$!
  trap 'kill "$TAIL_PID" 2>/dev/null || true' EXIT
  # A TCP probe would consume the only accepted session.
  tries=0
  until lsof -nP -a -p "$TAIL_PID" -iTCP:"$PORT" -sTCP:LISTEN >/dev/null; do
    kill -0 "$TAIL_PID" && [ "$tries" -lt 120 ] || {
      echo "Tail failed to listen at width $W" >&2
      exit 2
    }
    tries=$((tries + 1))
    sleep 1
  done
  RIIR_DIST_KEY="$KEY" RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W" \
    "$BIN" --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx 40960 --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$PROMPT_IDS" \
    > "$OUT/head_w$W.log" 2>&1
  wait "$TAIL_PID"
  trap - EXIT
  grep -q "prefill $PROMPT_LEN tok in" "$OUT/head_w$W.log"
  grep -E "prefill .* tok in|decode .* tok/s" "$OUT/head_w$W.log" | tail -2 || true
  check_dispatch "$OUT/head_w$W.log"
  check_dispatch "$OUT/tail_w$W.log"
done

echo "=== summary ==="
grep -H "prefill .* tok in" "$OUT"/head_w*.log
