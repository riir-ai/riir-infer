#!/bin/sh
# Plan 641 T0 — the width-curve probe (the SHAPE half: PQ2_0 on amo).
#
# Measures per-token prefill cost vs compute-block width W_c on the ARMED
# stack: RIIR_DIST_FULL_WIDTH=1 with RIIR_DIST_FULL_WIDTH_BLOCK in
# {4096, 8192, 16384, 32768} over a 32768-token prompt, loopback head+tail
# (the wire is 0.17-0.24% of the hop — Bench 1250 §3 — so loopback is
# honest for a per-box compute curve). The scored W_c decision still
# re-reads on Bonsai-2.5 once the riir-ai 1263 re-bout baseline lands
# (predecessor rows do not transfer — riir-ai Issue 1263's rule).
#
# Cells run SERIALLY on an exclusive box (the contaminate law); every
# figure carries `scripts/bench_preflight.sh` PROVENANCE from the driver.
# Engagement proof: the boot posture lines ([721-trace]/[1127-glu]/f16b)
# are captured per cell; a silent arm fallback would show as the tensor
# trace lines going absent between widths — the driver greps them.
set -eu

cd /Users/katopz/git/riir-infer
OUT=${T0_OUT:-/tmp/i1263_t0_curve}
mkdir -p "$OUT"

MODEL=${T0_MODEL:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf}
# CARGO_TARGET_DIR=/tmp/i1263 puts the bin at /tmp/i1263/release/ — the
# first dispatch named /tmp/i1263/target/release/ and every spawn died
# 127 under set -e after one cell.
BIN=/tmp/i1263/release/dist_stage
KEY=7ced8b3b7ced8b3b7ced8b3b7ced8b3b7ced8b3b7ced8b3b7ced8b3b7ced8b3b
PORT=17623
PROMPT_LEN=32768

# Rebuild release AFTER the i1264 fix so the binary carries the guards.
CARGO_TARGET_DIR=/tmp/i1263 cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
[ -x "$BIN" ] || { echo "REFUSE: dist_stage missing at $BIN after build" >&2; exit 2; }

echo "=== PROVENANCE ==="
../riir-reflex/scripts/bench_preflight.sh 2>&1 | tail -8 || true
echo "=== GPU exclusivity census ==="
ps aux | grep -E "cargo|riir|dist_stage" | grep -v grep | grep -v "$$" | head -5 || true

# The 32768-id prompt: deterministic varied ids (the pin's generator,
# widened). One construction, reused verbatim across cells so every cell
# measures the SAME tokens.
PROMPT_IDS=$(python3 -c 'print(",".join(str(((i*13+7)%32749)) for i in range(32768)))')

echo "=== cells ==="
for W in 4096 8192 16384 32768; do
  echo "--- W_c=$W ---"
  RIIR_DIST_KEY="$KEY" RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W" \
    "$BIN" --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx 40960 --backend gpu \
    > "$OUT/tail_w$W.log" 2>&1 &
  TAIL_PID=$!
  sleep 8
  RIIR_DIST_KEY="$KEY" RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$W" \
    "$BIN" --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx 40960 --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$PROMPT_IDS" \
    > "$OUT/head_w$W.log" 2>&1
  wait $TAIL_PID || true
  grep -E "prefill .* tok in|decode .* tok/s" "$OUT/head_w$W.log" | tail -2 || true
  grep -cE "\[721-trace\]|\[1127-glu\]|f16b|tensor" "$OUT/head_w$W.log" "$OUT/tail_w$W.log" || true
done

echo "=== summary ==="
grep -H "prefill .* tok in" "$OUT"/head_w*.log
