#!/bin/sh
# Issue 1324 T2a — the dense-async booking cell on bmo (rig job).
# The PREREGISTERED wall-ratio bar: >= 1.12375 vs dense-strict at 128K on
# the converted set K (bench 1352's T1BC1 table). THE FALSIFIER: below the
# bar CLOSES the dense-async lever class on this hardware with the record.
# Flags and order are pins, never tunings (the i1190 staging precedent).
#
# Staging: bmo's OWN ~/git/riir-infer checkout (the sibling layout the
# i1213/i1190 lanes proved — never a --worktree sandbox). Out on the
# DURABLE path ~/riir-bench/ (the i1117 loss lessons).
set -eu

export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
# I1324_REPO overrides the checkout (the detached-worktree booking shape:
# the job runs the cell from a worktree at the relay tip, never touching a
# possibly-dirty main checkout — the v7 refusal class). REPO-relative guards
# (pins, corpus, guards) all resolve inside the override identically.
REPO="${I1324_REPO:-$HOME/git/riir-infer}"
OUT="$HOME/riir-bench/i1324_t2a_booking"
GGUF="$HOME/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf"
# The 2.5 retarget's own sha — m3 and bmo copies agree byte-for-byte
# (verified both sides 2027-01-01; the 3907dc16 pin in the older records
# is the Bonsai-2 (2-27B) file — a DIFFERENT model, never this lane's).
GGUF_SHA256="103a11c94324029d8bae3f8152f30bba414730064cfb77438f8589db72e1aa85"
UNIT="$REPO/scripts/i1188_corpus_unit.txt"
UNIT_SHA256="9f95700f8d447da6c9390df6fe5c6d5bd2c17e6274b71db9d4f83a44d4ae5934"
CORPUS="$OUT/i1188_corpus_x605.txt"
# The 128K recipe: the plan-631 unit ×605 (the i1190 ×28 shape was the
# 2048-prefix cell — 6,104 tokens, refused by the bin at ctx+1 = 131,073;
# ×605 ≈ 131,890 est tokens with a 800-token margin). Same unit, same
# deterministic concatenation — the sha below is the ×605 pin, computed on
# m3 2027-01-01 (v13). The bar is the WALL RATIO on the same corpus both
# arms; the repetition is DISCLOSED here and in the bench record.
CORPUS_SHA256="2a89e7432edc37c30ae55f053c61f19867db2022854b19eb5b38839209a47ab7"
CORPUS_BYTES="627385"
CORPUS_REPS="605"
CTX=131072
STEPS=512
ROUNDS=3
FEATURES="dense_async_gate"

cd "$REPO"
mkdir -p "$OUT"

echo "=== i1324 T2a booking cell — bmo box state at start ==="
date -u +%Y-%m-%dT%H:%M:%SZ
uptime
sysctl hw.memsize | tr -s ' \t' ' '
pmset -g batt | head -2
df -h "$HOME" | tail -1
git -C "$REPO" rev-parse HEAD

# the feature commit pin: the async arm must be in the built tree
git -C "$REPO" fetch --quiet origin develop || true
git -C "$REPO" merge-base --is-ancestor 2b45f233 origin/develop \
  || { echo "REFUSE: 2b45f233 not on origin/develop — the vehicle posture is missing"; exit 2; }
git -C "$REPO" merge-base --is-ancestor 2b45f233 HEAD \
  || { echo "REFUSE: checkout HEAD lacks 2b45f233 — fetch/ff to origin/develop first"; exit 2; }
echo "vehicle pin OK: 2b45f233 reachable"

# model pin (the 1177 lesson: never measure a different quant run)
test -f "$GGUF" || { echo "REFUSE: gguf missing: $GGUF"; exit 2; }
GOT=$(shasum -a 256 "$GGUF" | cut -d' ' -f1)
[ "$GOT" = "$GGUF_SHA256" ] || { echo "REFUSE: model sha256 $GOT != pin"; exit 2; }
echo "model OK: sha256 $GOT"

# corpus: the plan-631 unit ×$CORPUS_REPS from the committed recipe (the
# i1190 pins for the unit; the ×605 corpus pin is this lane's own, v13)
test -f "$UNIT" || { echo "REFUSE: corpus unit missing: $UNIT"; exit 2; }
UGOT=$(shasum -a 256 "$UNIT" | cut -d' ' -f1)
[ "$UGOT" = "$UNIT_SHA256" ] || { echo "REFUSE: corpus unit sha256 $UGOT != pin"; exit 2; }
for i in $(seq "$CORPUS_REPS"); do cat "$UNIT"; done > "$CORPUS"
CGOT=$(shasum -a 256 "$CORPUS" | cut -d' ' -f1)
[ "$CGOT" = "$CORPUS_SHA256" ] || { echo "REFUSE: corpus sha256 $CGOT != pin"; exit 2; }
CBYTES=$(wc -c < "$CORPUS" | tr -d ' ')
[ "$CBYTES" = "$CORPUS_BYTES" ] || { echo "REFUSE: corpus byte count $CBYTES != $CORPUS_BYTES"; exit 2; }
echo "corpus OK: x$CORPUS_REPS, $CBYTES bytes, sha256 $CGOT"

echo "=== build flashmemory_decode_gate (release, $FEATURES) ==="
cargo build --release \
  -p riir-infer-gpu \
  --features "$FEATURES" \
  --bin flashmemory_decode_gate \
  --target-dir "$OUT/target"

BIN="$OUT/target/release/flashmemory_decode_gate"
test -x "$BIN" || { echo "REFUSE: bin missing: $BIN"; exit 2; }

echo "PROVENANCE: bmo (M5 Ultra, dedicated runner), job exclusive, caffeinate -is per pass, load at start: $(uptime | sed 's.*load averages*: //'), AC: $(pmset -g batt | grep -o 'AC Power' || echo MISSING)"

# per-pass load trace (the ratio law: post-hoc contention attribution)
(
  while kill -0 "$$" 2>/dev/null; do
    echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) load=$(uptime | sed 's.*load averages*: //')" >> "$OUT/load_trace.log"
    sleep 120
  done
) &
TRACE_PID=$!

run_arm() {
  label="$1"; async="$2"; round="$3"
  if [ "$async" = "1" ]; then
    export RIIR_ASYNC_DECODE=1
  else
    unset RIIR_ASYNC_DECODE || true
  fi
  echo "=== round $round arm $label (RIIR_ASYNC_DECODE=${async:-unset}) start $(date -u +%H:%M:%SZ) ==="
  caffeinate -is "$BIN" \
    --gguf "$GGUF" \
    --corpus-file "$CORPUS" \
    --ctx "$CTX" \
    --max-steps "$STEPS" \
    --bucket 128 \
    --out "$OUT/arm_${label}_r${round}" 2>&1 | tee "$OUT/arm_${label}_r${round}.log"
  echo "=== round $round arm $label end $(date -u +%H:%M:%SZ) ==="
}

# The ENGAGEMENT CANARY driver (the Issue-1124 T1.5 law: wiring proof
# BEFORE any latency claim — the v13 cell ran without this and its
# identical-NLL read makes the engagement unproven; NO VERDICT, booked
# again here with the canary). A tiny example bin loads the model, decodes
# a handful of tokens with the arm on, and prints the pair-launch delta —
# delta 0 = the wiring is not reached; delta > 0 = engaged (then the
# consume-index correctness is the fixture battery's G2, already green).
canary() {
  export RIIR_ASYNC_DECODE=1
  export BONSAI_PQ2_0_GGUF="$GGUF"
  echo "=== engagement canary start $(date -u +%H:%M:%SZ) ==="
  cargo run --release -p riir-infer-gpu --features dense_async_gate \
    --target-dir "$OUT/target" \
    --example i1324_engagement_canary 2>&1 | tee "$OUT/engagement_canary.log" \
    || { echo "CANARY FAIL (exit nonzero)"; return 1; }
  L=$(grep -oE 'PAIR_LAUNCH_DELTA=[0-9]+' "$OUT/engagement_canary.log" | grep -oE '[0-9]+' | tail -1)
  echo "CANARY: PAIR_LAUNCH_DELTA=${L:-MISSING}"
  [ "${L:-0}" != "0" ] || { echo "CANARY FAIL: the pair schedule NEVER LAUNCHED — the wiring is not reached"; return 1; }
  echo "CANARY PASS: the pair schedule launched"
}

# THE ENGAGEMENT GATE — the canary runs FIRST; a launch delta of 0
# refuses the cell (NO VERDICT, never a latency claim on unproven wiring).
canary || { echo "REFUSE: engagement unproven — fix the wiring, never book"; kill "$TRACE_PID" 2>/dev/null || true; exit 3; }

# THREE interleaved rounds: dense-strict (unset) then async (=1), same
# binary, same corpus, same order every round (the preregistered shape).
r=1
while [ "$r" -le "$ROUNDS" ]; do
  run_arm strict unset "$r"
  run_arm async 1 "$r"
  r=$((r + 1))
done

kill "$TRACE_PID" 2>/dev/null || true

echo "=== walls (from each arm's report.md Dense-reference tok/s) ==="
for r in $(seq "$ROUNDS"); do
  for label in strict async; do
    t=$(grep -oE 'Dense reference: [0-9.]+ tok/s' "$OUT/arm_${label}_r${r}/report.md" | grep -oE '[0-9.]+' | head -1)
    echo "round $r $label: ${t:-MISSING} tok/s"
  done
done

echo "=== the ratio (per round + pooled; tok/s inverted = wall ratio) ==="
python3 - "$OUT" "$ROUNDS" <<'PYEOF'
import re, sys
out, rounds = sys.argv[1], int(sys.argv[2])
walls = {"strict": [], "async": []}
for r in range(1, rounds + 1):
    rw = {}
    for label in ("strict", "async"):
        txt = open(f"{out}/arm_{label}_r{r}/report.md").read()
        m = re.search(r'Dense reference:\s*([0-9.]+) tok/s', txt)
        if not m:
            print(f"REFUSE: no Dense-reference line in arm_{label}_r{r}"); sys.exit(2)
        rw[label] = float(m.group(1))
        walls[label].append(rw[label])
    # wall ratio = strict_time/async_time = async_rate/strict_rate
    ratio = rw["async"] / rw["strict"] if rw["strict"] else 0
    print(f"round {r}: strict={rw['strict']:.1f} tok/s async={rw['async']:.1f} tok/s wall-ratio={ratio:.4f}")
ms = sum(walls["strict"]) / len(walls["strict"])
ma = sum(walls["async"]) / len(walls["async"])
pooled = ma / ms if ms else 0
BAR = 1.12375
verdict = "PASS" if pooled >= BAR else "FAIL - THE FALSIFIER FIRES: the dense-async lever class CLOSES on this hardware"
print(f"POOLED: strict={ms:.3f} tok/s async={ma:.3f} tok/s wall-ratio={pooled:.4f} bar={BAR} -> {verdict}")
PYEOF

echo "=== done $(date -u +%Y-%m-%dT%H:%M:%SZ) — the bench record author reads $OUT/"
