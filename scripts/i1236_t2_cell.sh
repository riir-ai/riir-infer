#!/usr/bin/env bash
# i1236 T2 timing cell - the chunked-carry kernel vs the incumbent MR
# planes=8 arm, the Bench-1233 instrument posture (interleaved
# median-of-9 at p in {128, 512, 2048}). Two-run stability IN ONE
# exclusive window: the pre-registered graduation bar is >= 3%
# kernel-isolated at the deciding shape p=512, two-run stable.
#
# Runs on a Metal box (bmo preferred, amo when quiet) via the rig queue:
#   agent-mail rig run <metal-rig> --exclusive --est 2h --timeout 4h \
#     --notify <inbox> -- bash -lc 'bootstrap: worktree at origin/develop, then this script'
#
# Grep token of record: REC_CHUNK_BAR (one line per cell; the probe's own
# [bar] lines carry the ratios).
#
# Session: zed-1a84f019@4090, 1795976533
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WT="$(cd "$SCRIPT_DIR/.." && pwd)"          # the worktree root this script was invoked from
TGT="${I1236_T2_TGT:-$HOME/.riir-tgt/i1236_t2_tgt}"
OUT="${I1236_T2_OUT:-/tmp/i1236_t2_out.txt}"
RUNS="${I1236_T2_RUNS:-2}"

echo "=== i1236 T2 cell START $(date -u +%FT%TZ) wt=$WT tgt=$TGT ==="

# -- Build split from exec (the 566-cell law): build the test binary once.
export CARGO_TARGET_DIR="$TGT"
mkdir -p "$(dirname "$OUT")"
echo "BUILD: cargo test -p riir-infer-gpu --release --features production --lib --no-run"
cargo test --manifest-path "$WT/crates/riir-infer-gpu/Cargo.toml" \
  -p riir-infer-gpu --release --features production --lib --no-run 2>&1 | tail -3
rc=${PIPESTATUS[0]}
if [ "$rc" -ne 0 ]; then
  echo "FATAL: build failed rc=$rc (re-run the job - nothing to resume, the cell is stateless)"
  exit 2
fi
echo "BUILD: OK"

# -- The two-run cell -------------------------------------------------------
: > "$OUT"
for i in $(seq 1 "$RUNS"); do
  echo "=== PROBE RUN $i/$RUNS start $(date -u +%FT%TZ) ==="
  cargo test --manifest-path "$WT/crates/riir-infer-gpu/Cargo.toml" \
    -p riir-infer-gpu --release --features production --lib \
    test_rec_chunk_timing_probe -- --ignored --nocapture 2>&1 | tee -a "$OUT" | grep -E '\[rec-chunk-timing-cubecl\]|\[bar\]|test result'
  rc=${PIPESTATUS[0]}
  if [ "$rc" -ne 0 ]; then
    echo "FATAL: probe run $i failed rc=$rc (out: $OUT)"
    exit 3
  fi
  echo "=== PROBE RUN $i/$RUNS done ==="
done

# -- Adjudication: the runs' p=512 bar ratios -------------------------------
echo "=== ADJUDICATION ==="
grep '\[bar\]' "$OUT" | while IFS= read -r line; do echo "  $line"; done
# p=512 bar lines only: every shape block ends with a [bar] line carrying the
# same "DECIDING SHAPE p=512" label, so the label cannot be grepped directly -
# key on the block header (run 1 cell read 6 bar lines and died exit 4 there).
p512_ratios=$(awk '/\[rec-chunk-timing-cubecl\]/{in512 = ($0 ~ /p=512 /)} /\[bar\]/{if (in512) print}' "$OUT" | sed 's/.*: \([0-9.]*\)x.*/\1/')
n=$(printf '%s\n' "$p512_ratios" | grep -c .)
echo "REC_CHUNK_RUNS=$n"
echo "REC_CHUNK_RATIOS=$p512_ratios"
if [ "$n" -ne "$RUNS" ]; then
  echo "FATAL: expected $RUNS bar lines, got $n - the probe printed no [bar] at some run"
  exit 4
fi
# two-run stability: |r1 - r2| within 0.02x absolute; graduation: both >= 1.03
r1=$(printf '%s\n' "$p512_ratios" | sed -n 1p)
r2=$(printf '%s\n' "$p512_ratios" | sed -n 2p)
stable=$(awk -v a="$r1" -v b="$r2" 'BEGIN { d = a - b; if (d < 0) d = -d; print (d <= 0.02) ? "STABLE" : "UNSTABLE" }')
graduate=$(awk -v a="$r1" -v b="$r2" 'BEGIN { m = (a < b) ? a : b; print (m >= 1.03) ? "PASS" : "FAIL" }')
echo "REC_CHUNK_BAR run1=$r1 run2=$r2 stability=$stable graduation=$graduate (bar >= 1.03 both runs, |r1-r2| <= 0.02)"
if [ "$graduate" = "PASS" ] && [ "$stable" = "STABLE" ]; then
  echo "=== i1236 T2 cell COMPLETE: BAR PASS - graduates to the T3 serving decider ==="
  exit 0
elif [ "$graduate" = "FAIL" ]; then
  echo "=== i1236 T2 cell COMPLETE: BAR FAIL (measured-negative posture) - the lane closes per the issue pre-registered rule ==="
  exit 0
else
  echo "=== i1236 T2 cell COMPLETE: UNSTABLE - re-run the cell (the rig window may have been contaminated; check load) ==="
  exit 5
fi
