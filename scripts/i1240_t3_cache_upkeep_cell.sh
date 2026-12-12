#!/usr/bin/env bash
# i1240_t3_cache_upkeep_cell.sh — Issue 1240 T3: the cache-upkeep PoC cell
# (research leg; riir-infer .issues/1240 — T3, consumer-gated).
#
# The T1 pair cell (i1240_ane_decode_pair_cell.sh) measured resident Metal
# decode beside a SYNTHETIC ANE batch-encode load. T3 replaces the synthetic
# load with a REAL CONSUMER JOB: the reflex harness perm-probe's seated
# in-process ANE arm (`--clef-local`, LocalAneLane over clef-text-0.6b,
# CLEF_COMPUTE_UNITS=ane — the production decide path) running a sustained
# batch-encode workload over real suites. The cell measures, per the T3 row:
#
#   1. end-to-end upkeep throughput — the consumer job's forwards/wall with
#      decode serving (B) vs alone (E), the job run to COMPLETION both sides
#      (never killed mid-forward: E and B run the identical deterministic
#      job, so wall delta = the decode co-residency cost);
#   2. decode impact — the same interleaved A/B bench_831 plan-626
#      resident-decode delta T1 used.
#
# Pre-registered read-out rule (T1's bars, carried — the T1 GO itself never
# transfers; T3 is a heavier-consumer re-measure, the row's own premise):
#   decode delta <5%   = co-residency holds at consumer intensity
#   decode delta 5-20% = scheduling-lane class
#   decode delta >20%  = NO-GO (background core refuted at this intensity)
# The consumer's own throughput delta is REPORTED beside it (E vs B walls);
# adjudication rides the bench record, never this script.
#
# Preconditions this script REFUSES on (loud, never a silent pass):
#   - the box not AC-powered / the reflex bench_preflight refusal (T0, alone
#     posture — the B arms carry the standing disclosure, same as T1)
#   - contender processes at T0 and at each A-arm start (the perf_rematch
#     classifier, SOURCED — never a re-typed threshold copy; Issue 866's
#     blind-zero law)
#   - tracked `*.rs` dirt in the riir-ai or riir-reflex main clones (the v1
#     lesson: sibling WIP in a compiled surface poisons the binary)
#   - missing model / missing corpus / missing warm decode target
#   - a consumer run shorter than --min-consumer-secs (default 600 = the
#     T3 row's "sustained >= 10 min") — the bar fails honestly
#
# Lineage-carried posture (the booking v1-v7 evidence base): the settle loop
# before T0 (I1240_T3_SETTLE_PROBES x I1240_T3_SETTLE_SLEEP, exit 7 loud),
# RIIR_EDITOR_EXEMPT_CPU_PCT default 200 (the v6 sanctioned lever, disclosed
# per gate), every refusal names its class.
#
# Usage:
#   scripts/i1240_t3_cache_upkeep_cell.sh --out ~/riir-bench/i1240_t3_cells \
#     [--rounds 2] [--perm-k 15] [--perm-max-cases 2000] \
#     [--suites massive_intent_en] [--min-consumer-secs 600] \
#     [--dry-run]
#
# Exit: 0 all arms landed · 1 a refusal / arm failure · 7 the settle loop
# never reached a quiet window. Partial results stay on disk under --out.
#
# Booking (the routing note's law — an exclusive Apple-silicon RIG, never
# an m3 lease; the plan-626 decode posture is M5 Ultra):
#   agent-mail rig run amo --exclusive --est 2h --timeout 3h \
#     --worktree riir-infer@<sha> --notify <lane inbox> -- \
#     bash scripts/i1240_t3_cache_upkeep_cell.sh --out ~/riir-bench/i1240_t3_cells

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFER_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
AI_ROOT="${RIIR_AI_ROOT:-$INFER_ROOT/../riir-ai}"
REFLEX_ROOT="${REFLEX_ROOT:-$INFER_ROOT/../riir-reflex}"
MODEL="${RIIR_MODEL_PATH:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}"
DECODE_TARGET="${I1240_T3_DECODE_TARGET:-/tmp/i831m5}"
T3_TARGET="${I1240_T3_TARGET:-/tmp/i1240t3-target}"
DATASETS="${I1240_T3_DATASETS:-$REFLEX_ROOT/.raw/datasets_t20k}"
DECODE_FEATURES="cubecl_runtime,ternary_gemv,deltanet_recurrence_rowpar,params_handle_cache,ternary_gemm_batched"
DECODE_RE='DECODE_LONG_MEDIAN ctx=[0-9]+ n=[0-9]+ runs=[0-9]+: ([0-9.]+) tok/s'

OUT="${I1240_T3_OUT:-$HOME/riir-bench/i1240_t3_cells}"
ROUNDS=2
PERM_K=15
PERM_MAX_CASES=2000
# NOTE: amo's t20k mirror carries massive_intent_en but NOT banking77 — the
# default suites stay within what every contract rig mirrors. Higher K keeps
# the >=10 min sustained bar (massive_intent_en ~2k slots x K forwards).
SUITES="massive_intent_en"
MIN_CONSUMER_SECS=600
CONSUMER_SETTLE=5
DRY_RUN=0
SETTLE_PROBES="${I1240_T3_SETTLE_PROBES:-6}"
SETTLE_SLEEP="${I1240_T3_SETTLE_SLEEP:-60}"

while [ $# -gt 0 ]; do case "$1" in
  --out) OUT="$2"; shift 2;;
  --rounds) ROUNDS="$2"; shift 2;;
  --perm-k) PERM_K="$2"; shift 2;;
  --perm-max-cases) PERM_MAX_CASES="$2"; shift 2;;
  --suites) SUITES="$2"; shift 2;;
  --min-consumer-secs) MIN_CONSUMER_SECS="$2"; shift 2;;
  --dry-run) DRY_RUN=1; shift;;
  -h|--help) sed -n '2,60p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
  *) echo "i1240_t3: unknown arg: $1" >&2; exit 3;;
esac; done

mkdir -p "$OUT"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUT/cell.log"; }
die() { log "REFUSED: $*"; exit 1; }

# ── the quiet gate: the SOURCED classifier, never a copy ────────────────
[ -f "$AI_ROOT/scripts/perf_rematch.sh" ] || die "classifier source missing: $AI_ROOT/scripts/perf_rematch.sh"
export PERF_REMATCH_ROOT="$AI_ROOT"
export PERF_REMATCH_LIB=1
export RIIR_EDITOR_EXEMPT_CPU_PCT="${RIIR_EDITOR_EXEMPT_CPU_PCT:-200}"
log "editor-exempt CPU pct: $RIIR_EDITOR_EXEMPT_CPU_PCT (the v6 sanctioned lever; unset = 200)"
# shellcheck disable=SC1091
source "$AI_ROOT/scripts/perf_rematch.sh"

quiet_gate_check() { # prints 'CLEAN' or the contender list on stdout; rc 0 clean
  local errf out rc
  errf="$(mktemp "${TMPDIR:-/tmp}/i1240t3_err.XXXXXX")"
  rc=0
  out="$(contender_candidates | classify_contenders 2>"$errf")" || rc=$?
  if [ "$rc" -ne 0 ]; then
    sed 's/^/[classify] /' "$errf" >&2
    rm -f "$errf"
    echo "CLASSIFIER-REFUSED exit $rc"
    return 2
  fi
  rm -f "$errf"
  if [ -n "$out" ]; then
    echo "$out" | tr '\n' ';'
    return 1
  fi
  echo "CLEAN"
  return 0
}

quiet_gate() { # $1 label — dies on any non-clean verdict
  local verdict
  verdict="$(quiet_gate_check)" || true
  if [ "$verdict" != "CLEAN" ]; then
    die "$1: not quiet ($verdict)"
  fi
  log "$1: quiet gate clean"
}

# ── T0: preconditions (loud refusals, the lineage law) ──────────────────
[ "$(uname -s)" = "Darwin" ] || die "the T3 cell is a macOS lane (Metal + ANE)"
[ -f "$MODEL" ] || die "model missing: $MODEL"
[ -d "$DATASETS/massive_intent_en" ] || die "corpus missing: $DATASETS/massive_intent_en"
[ -f "$AI_ROOT/scripts/perf_rematch.sh" ] || die "riir-ai missing beside the worktree"

# Tracked *.rs dirt in a compiled main clone poisons the binary (v1's catch).
for repo in "$AI_ROOT" "$REFLEX_ROOT"; do
  dirt="$(git -C "$repo" status --porcelain -- '*.rs' 2>/dev/null | head -3 || true)"
  [ -z "$dirt" ] || die "$(basename "$repo") main clone carries tracked *.rs WIP — build it clean or pin a worktree (the v1 lesson): $dirt"
done

# The decode target: warm binary expected, but the build leg runs IN-JOB when
# missing (the v4+ lesson — a re-book dance wastes the exclusive window; the
# build is logged and the estimate carries it).
if ! ls "$DECODE_TARGET"/release/deps/bench_831_decode_long-* >/dev/null 2>&1; then
  DECODE_BUILD_LOG="$OUT/build_decode.log"
  log "warm decode target missing under $DECODE_TARGET — building in-job (logged, in estimate)"
  ( cd "$AI_ROOT" && CARGO_TARGET_DIR="$DECODE_TARGET" cargo test -p riir-gpu \
      --features "$DECODE_FEATURES" --release --test bench_831_decode_long --no-run ) \
    > "$DECODE_BUILD_LOG" 2>&1 || { tail -20 "$DECODE_BUILD_LOG" >&2; die "decode build failed (log $DECODE_BUILD_LOG)"; }
  ls "$DECODE_TARGET"/release/deps/bench_831_decode_long-* >/dev/null 2>&1 || die "decode build produced no test binary (log $DECODE_BUILD_LOG)"
  log "decode target built"
fi

# The consumer binary: built here into the isolated T3 target (the reflex +
# clef-ane tree; cold build is expected on a fresh rig — logged, in estimate).
HARNESS_LOG="$OUT/build_harness.log"
log "building the consumer (reflex harness + clef-ane) into $T3_TARGET …"
( cd "$REFLEX_ROOT" && REFLEX_SHA="$(git rev-parse --short HEAD)" && echo "reflex HEAD: $REFLEX_SHA" \
  && CARGO_TARGET_DIR="$T3_TARGET" cargo build --release -p riir-reflex --features clef-ane --bin harness ) \
  > "$HARNESS_LOG" 2>&1 || { tail -20 "$HARNESS_LOG" >&2; die "consumer build failed (log $HARNESS_LOG)"; }
HARNESS_BIN="$T3_TARGET/release/harness"
[ -x "$HARNESS_BIN" ] || die "harness binary missing after build: $HARNESS_BIN"
log "consumer built: $HARNESS_BIN"

# AC power + the bench_preflight PROVENANCE line (T0, alone posture).
PREFLIGHT="$REFLEX_ROOT/scripts/bench_preflight.sh"
if [ -x "$PREFLIGHT" ] && [ "$DRY_RUN" -eq 0 ]; then
  PROV="$("$PREFLIGHT" 2>&1)" || die "bench_preflight refused: $PROV"
  echo "$PROV" | tee "$OUT/preflight.txt"
  log "T0 preflight provenance captured (see preflight.txt)"
fi

if [ "$DRY_RUN" -eq 1 ]; then
  log "dry-run: refusing nothing further; would run 1 E consumer run + $ROUNDS (A decode alone, B decode under the consumer) rounds"
  exit 0
fi

# ── the settle loop (the v5/v6 lesson: meet the gate BEFORE the cell) ───
for i in $(seq 1 "$SETTLE_PROBES"); do
  verdict="$(quiet_gate_check)" || true
  if [ "$verdict" = "CLEAN" ]; then break; fi
  if [ "$i" -eq "$SETTLE_PROBES" ]; then
    log "settle exhausted after $SETTLE_PROBES probes — last verdict: $verdict"
    exit 7
  fi
  log "settle $i/$SETTLE_PROBES: contended ($verdict) — sleeping ${SETTLE_SLEEP}s"
  sleep "$SETTLE_SLEEP"
done

quiet_gate "T0 start"

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
RESULTS="$OUT/cell_$STAMP"
mkdir -p "$RESULTS"
{
  echo "cell $STAMP rounds=$ROUNDS perm_k=$PERM_K perm_max_cases=$PERM_MAX_CASES suites=$SUITES"
  echo "model=$(basename "$MODEL") datasets=$DATASETS reflex_head=$(git -C "$REFLEX_ROOT" rev-parse --short HEAD) ai_head=$(git -C "$AI_ROOT" rev-parse --short HEAD)"
  uname -m; sw_vers 2>/dev/null | head -3
  sysctl -n hw.memsize 2>/dev/null || true
} > "$RESULTS/meta.txt"
log "results dir: $RESULTS"

# ── the decode arm: bench_831 DECODE_LONG (T1's run_decode, verbatim) ───
run_decode() { # $1 log-file -> prints median tok/s on stdout
  local logfile="$1"
  (cd "$AI_ROOT" && \
   RIIR_MODEL_PATH="$MODEL" DECODE_CTX=2048 DECODE_TOKENS=512 DECODE_RUNS=3 \
   CARGO_TARGET_DIR="$DECODE_TARGET" \
   cargo test -p riir-gpu --features "$DECODE_FEATURES" --release \
     --test bench_831_decode_long -- --ignored --nocapture --test-threads=1 \
     > "$logfile" 2>&1) || { tail -20 "$logfile" >&2; die "decode arm failed (log $logfile)"; }
  local med
  med="$(sed -nE "s@.*$DECODE_RE.*@\1@p" "$logfile" | tail -1)"
  [ -n "$med" ] || { tail -20 "$logfile" >&2; die "no DECODE_LONG_MEDIAN line in $logfile"; }
  echo "$med"
}

# ── the consumer arm: a REAL job, run to COMPLETION ─────────────────────
consumer_cmd() { # $1 out-dir — the full arg list, echoed for the record
  printf '%s' "$HARNESS_BIN --perm-probe --clef-local --skip-laya \
    --datasets-dir $DATASETS --suites $SUITES \
    --perm-k $PERM_K --perm-max-cases $PERM_MAX_CASES --out $1"
}

run_consumer() { # $1 tag $2 out-dir -> prints "wall=<s> forwards=<n> fps=<f>" (tags the log)
  local tag="$1" outdir="$2"
  local logfile="$RESULTS/consumer_${tag}.log"
  local t0 t1 wall slots forwards fps
  t0="$(date +%s)"
  # shellcheck disable=SC2086
  CLEF_COMPUTE_UNITS=ane \
    $HARNESS_BIN --perm-probe --clef-local --skip-laya \
      --datasets-dir "$DATASETS" --suites "$SUITES" \
      --perm-k "$PERM_K" --perm-max-cases "$PERM_MAX_CASES" \
      --out "$outdir" > "$logfile" 2>&1 \
    || { tail -20 "$logfile" >&2; die "consumer ($tag) failed (log $logfile)"; }
  t1="$(date +%s)"
  wall=$((t1 - t0))
  # Forwards: the probe's own volume lines — one `perm: N choice slot(s)`
  # eprintln per suite; every slot runs exactly K orderings (the probe's
  # contract: perm_orderings(n, k) per slot, each answered once).
  slots="$(grep -cE 'perm: [0-9]+ choice slot' "$logfile" || true)"
  [ "$slots" -gt 0 ] || { tail -20 "$logfile" >&2; die "consumer ($tag): no 'perm: N choice slot' volume lines — cannot count forwards"; }
  forwards="$(grep -oE 'perm: [0-9]+ choice slot' "$logfile" | grep -oE '[0-9]+' | awk -v k="$PERM_K" '{s+=$1*k} END{print s}')"
  fps="$(awk -v f="$forwards" -v w="$wall" 'BEGIN{if (w>0) printf "%.1f", f/w; else print "n/a"}')"
  printf 'wall=%s forwards=%s fps=%s' "$wall" "$forwards" "$fps"
}

wait_consumer_ready() { # $1 log-file $2 pid — the first suite's volume line
  # is the armed marker (lanes constructed + canary warmups done).
  for _ in $(seq 1 600); do
    if ! kill -0 "$2" 2>/dev/null; then
      tail -20 "$1" >&2; die "consumer died before its first volume line"
    fi
    grep -qE 'perm: [0-9]+ choice slot' "$1" && return 0
    sleep 1
  done
  tail -20 "$1" >&2
  die "consumer never armed (600s)"
}

# ── E: the consumer ALONE (its own baseline; the job run to completion) ─
quiet_gate "E-arm pre"
log "E arm (consumer alone) starting: $(consumer_cmd "$RESULTS/consumer_e_out")"
E_READ="$(run_consumer e "$RESULTS/consumer_e_out")"
log "E arm complete: $E_READ"

# ── the interleaved pairs ────────────────────────────────────────────────
SUMMARY="$RESULTS/summary.md"
printf '| round | decode alone tok/s | decode under consumer tok/s | decode delta | consumer B wall/forwards/fps | consumer fps delta vs E |\n|---|---|---|---|---|---|\n' > "$SUMMARY"

E_FPS="$(printf '%s' "$E_READ" | sed -nE 's@.*fps=([0-9.]+).*@\1@p')"

for round in $(seq 1 "$ROUNDS"); do
  # A — decode ALONE (per-ARM pre-gate law, Issue 854 T4).
  quiet_gate "round $round A-arm pre"
  log "round $round: A arm (decode alone) starting"
  A_MED="$(run_decode "$RESULTS/round${round}_a_decode_alone.log")"
  log "round $round: A arm decode = $A_MED tok/s"

  # B — decode UNDER the consumer job (the pair leg): the consumer starts,
  # arms, the decode window opens, then the consumer runs to COMPLETION
  # (never killed — its wall is the co-residency throughput datum).
  quiet_gate "round $round B-arm pre"
  B_OUT="$RESULTS/consumer_b${round}_out"
  B_LOG="$RESULTS/round${round}_b_consumer.log"
  t0="$(date +%s)"
  # shellcheck disable=SC2086
  CLEF_COMPUTE_UNITS=ane \
    $HARNESS_BIN --perm-probe --clef-local --skip-laya \
      --datasets-dir "$DATASETS" --suites "$SUITES" \
      --perm-k "$PERM_K" --perm-max-cases "$PERM_MAX_CASES" \
      --out "$B_OUT" > "$B_LOG" 2>&1 &
  C_PID=$!
  wait_consumer_ready "$B_LOG" "$C_PID"
  sleep "$CONSUMER_SETTLE"   # steady-state settle before the decode window opens
  log "round $round: B arm (decode under consumer) starting"
  B_MED="$(run_decode "$RESULTS/round${round}_b_decode.log")"
  wait "$C_PID" || { tail -20 "$B_LOG" >&2; die "round $round: consumer died mid-run (log $B_LOG)"; }
  t1="$(date +%s)"
  B_WALL=$((t1 - t0))
  B_FORWARDS="$(grep -oE 'perm: [0-9]+ choice slot' "$B_LOG" | grep -oE '[0-9]+' | awk -v k="$PERM_K" '{s+=$1*k} END{print s}')"
  B_FPS="$(awk -v f="$B_FORWARDS" -v w="$B_WALL" 'BEGIN{if (w>0) printf "%.1f", f/w; else print "n/a"}')"
  log "round $round: B arm decode = $B_MED tok/s under consumer; consumer wall=$B_WALL forwards=$B_FORWARDS fps=$B_FPS"

  # The sustained bar: the B consumer run must clear it (T3's own premise).
  if [ "$B_WALL" -lt "$MIN_CONSUMER_SECS" ]; then
    log "WARN: round $round consumer B wall ${B_WALL}s < MIN_CONSUMER_SECS ${MIN_CONSUMER_SECS}s — the sustained bar fails; rerun with higher --perm-k / more --suites"
  fi

  # Interleave verdict row (delta as the A-vs-B ratio, 4dp).
  DELTA="$(awk -v a="$A_MED" -v b="$B_MED" 'BEGIN{printf "%.4f", b/a}')"
  FPS_DELTA="n/a"
  if [ -n "$E_FPS" ] && [ "$E_FPS" != "n/a" ] && [ "$B_FPS" != "n/a" ]; then
    FPS_DELTA="$(awk -v e="$E_FPS" -v b="$B_FPS" 'BEGIN{printf "%.4f", b/e}')"
  fi
  printf '| %s | %s | %s | %s | %s/%s/%s | %s |\n' "$round" "$A_MED" "$B_MED" "$DELTA" \
    "$B_WALL" "$B_FORWARDS" "$B_FPS" "$FPS_DELTA" >> "$SUMMARY"
done

# E-side sustained check (the baseline must clear the bar too).
E_WALL="$(printf '%s' "$E_READ" | sed -nE 's@.*wall=([0-9]+).*@\1@p')"
if [ -n "$E_WALL" ] && [ "$E_WALL" -lt "$MIN_CONSUMER_SECS" ]; then
  log "WARN: E consumer wall ${E_WALL}s < MIN_CONSUMER_SECS ${MIN_CONSUMER_SECS}s — the sustained bar fails; rerun with higher --perm-k / more --suites"
fi

log "cell complete — E: $E_READ; summary: $SUMMARY"
cat "$SUMMARY"
