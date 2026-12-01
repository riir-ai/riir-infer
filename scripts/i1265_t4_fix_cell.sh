#!/bin/sh
# Issue 1265 T4 — the fix re-cell (supersedes i1265_t1_sparse_bisect.sh,
# which measured the diagnosis; Bench 1286).
#
# Arms are `TAG:BUILD:ENVS` triples:
#   BUILD = pre  — the pre-fix tree, I1265_PRE_SHA (worktree build)
#           fix  — this checkout (the tensor arm yields to an engaged
#                  sparse layer, ternary_deltanet_gpu_forward.rs)
#           fixs — fix + riir-infer-gpu/deltanet_recurrence_smem_staged (the
#                  vehicle-only GDN recurrence rung the harness build lacks)
#   ENVS  = def (nothing) or a comma list of K=V demotes; RIIR_PREFILL_SPARSE
#           is always UNSET unless the list names it.
# Phase 1 (I1265_ARMS × I1265_LENGTHS): P (pre,def) · F (fix,def) ·
#   D (fix, sparse=0) — round-robin per round.
# Phase 2 (I1265_PROBE_ARMS × I1265_PROBE_LENGTHS): the pp32k dense residual
#   (Bench 1286: dense 52.2 s vs vehicle 40.6 s) — D vs D minus drift_guard,
#   minus f16b, plus the staged recurrence.
#
# G1 (fix): F's generated token == P's at every length (the bytes the shipped
#   composition produced — the sparse body was already the last writer).
# G2 (fix): F faster than P at >= 16384 (the dead tensor dispatch removed).
# Posture read: F vs D — which long-prompt arm is faster at the vehicle's
#   armed stack (feeds the sparse-vs-dense default question, never decides it
#   alone: sparse is a lossy-class arm with its own retention gates).
#
# Run via `agent-mail rig run amo --exclusive` — never on a busy box.
set -eu

ROOT=/Users/katopz/git/riir-infer
cd "$ROOT"
MODEL=/Users/katopz/git/riir-train/data/Ternary-Bonsai-2-27B-PQ2_0.gguf
PRE_SHA=${I1265_PRE_SHA:-d79d304b}
PRE_WT=/Users/katopz/git/i1265-pre-wt  # sibling depth — path deps are ../katgpt-rs etc.
PRE_TARGET=/tmp/i1265t1
FIX_TARGET=/tmp/i1265t4
PORT=17651
OUT=${I1265_OUT:-$ROOT/.benchmarks/1287_i1265_t4_fix_recell/cells}
PAIRS=${I1265_PAIRS:-2}
LENGTHS=${I1265_LENGTHS:-"2048 16384 32768"}
ARMS=${I1265_ARMS:-"P:pre:def F:fix:def D:fix:RIIR_PREFILL_SPARSE=0"}
PROBE_LENGTHS=${I1265_PROBE_LENGTHS:-"32768"}
PROBE_ARMS=${I1265_PROBE_ARMS:-"D:fix:RIIR_PREFILL_SPARSE=0 DG:fix:RIIR_PREFILL_SPARSE=0,RIIR_DRIFT_GUARD=0 DF:fix:RIIR_PREFILL_SPARSE=0,RIIR_PREFILL_F16B=0 DS:fixs:RIIR_PREFILL_SPARSE=0"}
STAGED_TARGET=/tmp/i1265t4s
FEATURES=gpu,dist_full_width,bonsai2_hadamard,prefill_f16b
mkdir -p "$OUT"

[ -e "$MODEL" ] || { echo "REFUSE: missing model $MODEL" >&2; exit 2; }
QUIET=$(ps aux | grep -Ei 'llama|mlx|dist_stage|ggml|bench_' | grep -v grep | grep -v i1265 || true)
if [ -n "$QUIET" ]; then
  echo "REFUSE: GPU not quiet:" >&2; echo "$QUIET" >&2; exit 2
fi

echo "=== PROVENANCE ==="
../riir-reflex/scripts/bench_preflight.sh 2>&1 | tail -8 || true
echo "fix tree: $(git rev-parse HEAD) dirty=$(git status --porcelain -- crates | wc -l | tr -d ' ')"
echo "pre tree: $PRE_SHA"

echo "=== build (pre: $PRE_SHA — reused when Bench 1286 left it; fix: this checkout) ==="
# Bench 1286 built $PRE_TARGET from the main checkout AT $PRE_SHA (same
# features). Rebuild only when it is gone, from a sibling-depth worktree.
if [ ! -x "$PRE_TARGET/release/dist_stage" ]; then
  [ -d "$PRE_WT" ] || git worktree add --detach "$PRE_WT" "$PRE_SHA"
  ( cd "$PRE_WT" && CARGO_TARGET_DIR=$PRE_TARGET cargo build --release \
      -p riir-infer-dist --bin dist_stage --features "$FEATURES" )
fi
CARGO_TARGET_DIR=$FIX_TARGET cargo build --release \
  -p riir-infer-dist --bin dist_stage --features "$FEATURES"
CARGO_TARGET_DIR=$STAGED_TARGET cargo build --release \
  -p riir-infer-dist --bin dist_stage \
  --features "$FEATURES,riir-infer-gpu/deltanet_recurrence_smem_staged"
for t in $PRE_TARGET $FIX_TARGET $STAGED_TARGET; do
  [ -x "$t/release/dist_stage" ] || { echo "REFUSE: dist_stage missing in $t" >&2; exit 2; }
done

RIIR_DIST_KEY=$(od -An -tx1 -N32 /dev/urandom | tr -d ' \n')
export RIIR_DIST_KEY

cell() { # $1 = length, $2 = TAG:BUILD:ENVS
  L="$1"; TAG=${2%%:*}; REST=${2#*:}; BUILD=${REST%%:*}; ENVS=${REST#*:}
  case "$BUILD" in
    pre) BIN=$PRE_TARGET/release/dist_stage ;;
    fix) BIN=$FIX_TARGET/release/dist_stage ;;
    fixs) BIN=$STAGED_TARGET/release/dist_stage ;;
    *) echo "REFUSE: arm build '$BUILD'" >&2; exit 2 ;;
  esac
  SPENV="-u RIIR_PREFILL_SPARSE -u RIIR_DRIFT_GUARD -u RIIR_PREFILL_F16B"
  if [ "$ENVS" != def ]; then
    for kv in $(echo "$ENVS" | tr ',' ' '); do
      case "$kv" in RIIR_*=*) ;; *) echo "REFUSE: arm env '$kv'" >&2; exit 2 ;; esac
      SPENV="$SPENV $kv"
    done
  fi
  ctx=$((L + 256))
  # shellcheck disable=SC2086 # SPENV is a deliberate word list for env(1)
  env $SPENV RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    "$BIN" --role tail --model "$MODEL" --split 32 \
    --listen "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    > "$OUT/tail_pp${L}_$TAG.log" 2>&1 &
  TAIL_PID=$!
  sleep 8
  # shellcheck disable=SC2086
  env $SPENV RIIR_DIST_FULL_WIDTH=1 RIIR_DIST_FULL_WIDTH_BLOCK="$L" \
    "$BIN" --role head --model "$MODEL" --split 32 \
    --connect "127.0.0.1:$PORT" --ctx "$ctx" --backend gpu \
    --max-new 1 --no-eos --prefill-chunk 512 \
    --prompt "$(python3 -c "print(','.join(str(((i*13+7)%32749)) for i in range($L)))")" \
    > "$OUT/head_pp${L}_$TAG.log" 2>&1
  wait "$TAIL_PID" || true
  LINE=$(grep -E "prefill .* tok in" "$OUT/head_pp${L}_$TAG.log" | tail -1 || true)
  GEN=$(grep -E "^generated:" "$OUT/head_pp${L}_$TAG.log" | tail -1 || true)
  [ -n "$LINE" ] || LINE="PARSE-MISS"
  echo "pp$L $TAG $LINE · $GEN" | tee -a "$OUT/times.txt"
}

rounds() { # $1 = lengths, $2 = arms
  for L in $1; do
    i=1
    while [ "$i" -le "$PAIRS" ]; do
      for a in $2; do cell "$L" "$a"; done
      i=$((i + 1))
    done
  done
}
echo "=== phase 1 (round-robin [$ARMS] at [$LENGTHS], $PAIRS round(s)) ==="
rounds "$LENGTHS" "$ARMS"
echo "=== phase 2 residual probe ([$PROBE_ARMS] at [$PROBE_LENGTHS]) ==="
rounds "$PROBE_LENGTHS" "$PROBE_ARMS"

echo "=== summary ==="
python3 - "$OUT/times.txt" <<'EOF'
import re, sys, statistics
walls, gens = {}, {}
for line in open(sys.argv[1], encoding="utf-8"):
    m = re.match(r"pp(\d+) (\w+) .*prefill (\d+) tok in ([0-9.]+)s.*?(generated: \[[0-9, ]*\])?$", line.strip())
    if not m:
        print("PARSE-MISS:", line.strip()); continue
    k = (int(m.group(1)), m.group(2))
    walls.setdefault(k, []).append(float(m.group(4)))
    gens.setdefault(k, set()).add(m.group(5) or "?")
for L in sorted({k[0] for k in walls}):
    med = {t: statistics.median(v) for (l, t), v in walls.items() if l == L}
    row = " · ".join(f"{t} {med[t]:.1f}s {walls[(L, t)]} {sorted(gens[(L, t)])}" for t in sorted(med))
    print(f"pp{L}: {row}")
    if "P" in med and "F" in med:
        g1 = gens[(L, "P")] == gens[(L, "F")] and len(gens[(L, "F")]) == 1
        print(f"  G1 token P==F: {'PASS' if g1 else 'FAIL'} · G2 P/F {med['P'] / med['F']:.3f}x")
    if "F" in med and "D" in med:
        print(f"  posture F/D wall {med['F'] / med['D']:.3f}x (>1 = dense faster)")
    for t in ("DG", "DF", "DS"):
        if t in med and "D" in med:
            print(f"  residual probe D/{t} wall {med['D'] / med[t]:.3f}x (>1 = {t}'s delta helps)")
EOF
echo "I1265-T4-DONE"
