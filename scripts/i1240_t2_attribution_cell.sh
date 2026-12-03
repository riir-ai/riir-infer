#!/usr/bin/env bash
# i1240_t2_attribution_cell.sh — Issue 1240 T2: the attribution cell. WHAT moved when the
# ANE and the GPU share the box — DRAM contention or dispatch/power interference — and is the
# arbitration ASYMMETRIC on this silicon (anemll V8.1: memory-heavy GPU loads hurt the ANE
# partner, ALU-heavy ones barely; GPU clock held; DRAM bandwidth the mechanism).
#
# Arms per round (interleaved; every arm under macmon telemetry, every arm quiet-gated):
#   E   ANE encode ALONE                    → ANE tps
#   Gs  GPU `stream` load ALONE (DRAM-bound)→ GB/s
#   Ps  ANE + `stream`                      → ANE tps (vs E) + GB/s in the ANE window (vs Gs)
#   Ga  GPU `alu` load ALONE (ALU-bound)    → GFLOP/s
#   Pa  ANE + `alu`                         → ANE tps (vs E) + GFLOP/s in the window (vs Ga)
#   A   decode ALONE  (bench_831, as T1)    → tok/s + telemetry
#   B   decode under the ANE load (as T1)   → tok/s + telemetry (what moved: clock? power?)
#
# Telemetry: `macmon pipe` (sudo-free IOReport — `/opt/homebrew/bin/macmon`; Issue 1220 T1's
# "IOReport sudo-free is DEAD" looked only at IOKit's exports, macmon loads libIOReport
# itself) sampled every 250 ms over each arm's window: GPU clock + active ratio + power, ANE
# power, CPU power, system power. ⚠ DRAM power/bandwidth read 0.0 on M5 Ultra (measured
# idle/stream/alu) — so bandwidth contention is read from the `stream` load's OWN delivered
# GB/s, never from a power channel.
#
# Pair-arm geometry: the GPU load starts first and outlives the ANE window; the ANE runs
# ANE_SECS after its READY entirely inside it (its tps is cumulative from READY, so fully
# overlapped); the GPU rate is the median of its per-second RATE lines whose stamps fall
# inside [ANE READY, ANE kill].
#
# Usage:
#   scripts/i1240_t2_attribution_cell.sh --out ~/riir-bench/i1240_t2_cells [--rounds 3] \
#     [--ane-secs 30] [--no-decode] [--artifacts DIR]
# Refusals, T0 provenance and the quiet gate are the T1 pair cell's (sourced, never copied).
set -euo pipefail

T2_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
NO_DECODE=0
T2B=0
PASS=()
while [ $# -gt 0 ]; do case "$1" in
  --no-decode) NO_DECODE=1; shift;;
  --t2b) T2B=1; shift;;
  *) PASS+=("$1"); shift;;
esac; done

MACMON="${MACMON:-/opt/homebrew/bin/macmon}"
GPU_TARGET="${I1240_GPU_TARGET:-/tmp/i1240-t2}"
GPU_BIN="$GPU_TARGET/release/examples/i1240_gpu_load"

I1240_PAIR_LIB=1
# shellcheck disable=SC1091
source "$T2_DIR/i1240_ane_decode_pair_cell.sh" "${PASS[@]+"${PASS[@]}"}"

[ -x "$MACMON" ] || die "macmon missing: $MACMON (brew install macmon) — the T2 telemetry source"
[ -x "$GPU_BIN" ] || die "GPU load bin missing: $GPU_BIN (CARGO_TARGET_DIR=$GPU_TARGET cargo build --release -p riir-infer-gpu --features metal_tensor_gemm,ternary_gemv --example i1240_gpu_load)"
echo "t2 macmon=$("$MACMON" --version 2>&1) gpu_bin=$GPU_BIN no_decode=$NO_DECODE" >> "$RESULTS/meta.txt"

# The per-arm gate: the SAME sourced classifier as quiet_gate, plus a settle — a transient
# contender (measured: two short-lived pids gone within seconds, smoke v2) gets 3 retries 5 s
# apart, each refusal NAMED (pid + comm) in cell.log; a persistent one still refuses loud.
t2_gate() { # $1 label
  # Settles are tunable for long cells: I1240_GATE_SETTLES (default 3) x I1240_GATE_SLEEP s
  # (default 5) — a 2 h cell waits out a sibling's out-of-queue build instead of dying.
  local try out rc settles="${I1240_GATE_SETTLES:-3}" nap="${I1240_GATE_SLEEP:-5}"
  for try in $(seq 1 $((settles + 1))); do
    rc=0
    out="$(contender_candidates | classify_contenders 2>/dev/null)" || rc=$?
    [ "$rc" -eq 0 ] || die "$1: the contender classifier refused (exit $rc) — never a quiet pass"
    # Zed is RESIDENT, never a contender (owner rule: Zed's GPU use is fine, no gating —
    # it is the builder rig's own UI). It is DISCLOSED instead: pid + %CPU at every arm.
    local zed="" p comm
    for p in $out; do
      comm="$(ps -o comm= -p "$p" 2>/dev/null || true)"
      case "$comm" in */Zed*.app/*) zed="$zed $p@$(ps -o %cpu= -p "$p" | tr -d ' ')%"; out="$(echo "$out" | grep -vx "$p" || true)";; esac
    done
    [ -n "$zed" ] && log "$1: resident zed (disclosed, not gated):$zed"
    if [ -z "$out" ]; then log "$1: quiet gate clean (try $try)"; return 0; fi
    log "$1: contender(s) on try $try: $(for p in $out; do ps -o pid=,comm= -p "$p" 2>/dev/null || echo "$p gone"; done | tr '\n' ';' | cut -c1-300)"
    [ "$try" -le "$settles" ] && sleep "$nap"
  done
  die "$1: contenders persisted through $settles settles (${nap}s apart)"
}

now_ms() { python3 -c 'import time; print(int(time.time()*1000))'; }

# ── telemetry: one macmon stream per arm ────────────────────────────────
start_tele() { # $1 jsonl -> echoes pid
  "$MACMON" pipe -i 250 > "$1" 2>/dev/null &
  echo $!
}
# Every helper starts inside `$(...)`, so its pid is NOT a child of this shell — `wait`
# cannot reap it. `reap` polls until the pid is gone (SIGKILL past the deadline), so the
# next arm's quiet gate never sees this arm's own process still exiting as a contender.
reap() { # $1 pid [$2 deadline secs, default 10] — the pid must already be signalled/finishing
  local i
  for i in $(seq 1 $(( ${2:-10} * 4 ))); do
    kill -0 "$1" 2>/dev/null || return 0
    sleep 0.25
  done
  kill -9 "$1" 2>/dev/null || true
  for i in $(seq 1 20); do kill -0 "$1" 2>/dev/null || return 0; sleep 0.25; done
  die "pid $1 survived SIGKILL"
}
stop_tele() { kill "$1" 2>/dev/null || true; reap "$1"; }

# ── GPU load helpers ─────────────────────────────────────────────────────
start_gpu() { # $1 class $2 secs $3 log [$4 stream_mib|cpu_threads] -> echoes pid
  "$GPU_BIN" "$1" "$2" ${4:+"$4"} > "$3" 2>&1 &
  echo $!
}
wait_gpu_ready() { # $1 log $2 pid
  for _ in $(seq 1 60); do
    kill -0 "$2" 2>/dev/null || { tail -5 "$1" >&2; die "GPU load died before READY"; }
    grep -q '^READY' "$1" && return 0
    sleep 0.5
  done
  die "GPU load never reached READY (30s)"
}

ROWS="$RESULTS/t2_rows.csv"
echo "round,arm,metric,value,unit,t0_ms,t1_ms,tele" > "$ROWS"
row() { echo "$*" | tr ' ' ',' >> "$ROWS"; }

# ── the arms ─────────────────────────────────────────────────────────────
arm_ane_alone() { # $1 round
  t2_gate "round $1 E pre"
  local L="$RESULTS/r$1_E_ane.log" T="$RESULTS/r$1_E_tele.jsonl" tp lp t0 t1 tot
  tp="$(start_tele "$T")"
  lp="$(start_ane_load "$L")"; wait_ready "$L" "$lp"; t0="$(now_ms)"
  sleep "$ANE_SECS"
  t1="$(now_ms)"; tot="$(kill_ane_load "$lp" "$L")"; reap "$lp"; stop_tele "$tp"
  row "$1" E ane_tps "$(echo "$tot" | grep -oE 'tps=[0-9.]+' | cut -d= -f2)" tps "$t0" "$t1" "$(basename "$T")"
  log "round $1: E ane alone: $tot"
}

arm_gpu_alone() { # $1 round $2 class
  t2_gate "round $1 G$2 pre"
  local L="$RESULTS/r$1_G$2.log" T="$RESULTS/r$1_G$2_tele.jsonl" tp gp t0 t1
  tp="$(start_tele "$T")"
  gp="$(start_gpu "$2" "$ANE_SECS" "$L")"; wait_gpu_ready "$L" "$gp"; t0="$(now_ms)"
  reap "$gp" $((ANE_SECS + 60))   # runs to its own deadline; reap waits for it
  grep -q '^SUMMARY' "$L" || die "GPU load $2 ended without SUMMARY (log $L)"
  t1="$(now_ms)"; stop_tele "$tp"
  row "$1" "G$2" "gpu_$2" "$(rate_median "$L" "$t0" "$t1")" "$(unit_of "$2")" "$t0" "$t1" "$(basename "$T")"
  log "round $1: G$2 alone: $(grep '^SUMMARY' "$L")"
}

arm_pair() { # $1 round $2 class
  t2_gate "round $1 P$2 pre"
  local GL="$RESULTS/r$1_P$2_gpu.log" AL="$RESULTS/r$1_P$2_ane.log" T="$RESULTS/r$1_P$2_tele.jsonl"
  local tp gp lp t0 t1 tot
  tp="$(start_tele "$T")"
  gp="$(start_gpu "$2" $((ANE_SECS + 120)) "$GL")"; wait_gpu_ready "$GL" "$gp"
  lp="$(start_ane_load "$AL")"; wait_ready "$AL" "$lp"; t0="$(now_ms)"
  sleep "$ANE_SECS"
  t1="$(now_ms)"; tot="$(kill_ane_load "$lp" "$AL")"; reap "$lp"
  kill "$gp" 2>/dev/null || true; reap "$gp"
  stop_tele "$tp"
  row "$1" "P$2" ane_tps "$(echo "$tot" | grep -oE 'tps=[0-9.]+' | cut -d= -f2)" tps "$t0" "$t1" "$(basename "$T")"
  row "$1" "P$2" "gpu_$2" "$(rate_median "$GL" "$t0" "$t1")" "$(unit_of "$2")" "$t0" "$t1" "$(basename "$T")"
  log "round $1: P$2 pair: ane $tot | gpu in-window $(rate_median "$GL" "$t0" "$t1") $(unit_of "$2")"
}

arm_decode() { # $1 round $2 A|B
  t2_gate "round $1 $2 pre"
  local T="$RESULTS/r$1_$2_tele.jsonl" tp lp="" AL="$RESULTS/r$1_B_ane.log" t0 t1 med
  if [ "$2" = B ]; then lp="$(start_ane_load "$AL")"; wait_ready "$AL" "$lp"; sleep 2; fi
  tp="$(start_tele "$T")"; t0="$(now_ms)"
  med="$(run_decode "$RESULTS/r$1_$2_decode.log")"
  t1="$(now_ms)"; stop_tele "$tp"
  if [ -n "$lp" ]; then kill_ane_load "$lp" "$AL" >/dev/null; reap "$lp"; fi
  row "$1" "$2" decode_tps "$med" tok/s "$t0" "$t1" "$(basename "$T")"
  log "round $1: $2 decode = $med tok/s"
}

# ── T2b: the matched-CPU partner (no ANE) — bench 1294 §T2b ──────────────
CPU_THREADS="${I1240_CPU_THREADS:-6}"   # the ANE encode load's host side: ~5.5 cores busy (measured)
arm_cpu_pair() { # $1 round $2 gpu class — the GPU load beside the CPU-only partner
  t2_gate "round $1 C$2 pre"
  local GL="$RESULTS/r$1_C$2_gpu.log" CL="$RESULTS/r$1_C$2_cpu.log" T="$RESULTS/r$1_C$2_tele.jsonl"
  local tp gp cp t0 t1
  tp="$(start_tele "$T")"
  gp="$(start_gpu "$2" $((ANE_SECS + 120)) "$GL")"; wait_gpu_ready "$GL" "$gp"
  cp="$(start_gpu cpu "$ANE_SECS" "$CL" "$CPU_THREADS")"; wait_gpu_ready "$CL" "$cp"; t0="$(now_ms)"
  reap "$cp" $((ANE_SECS + 30)); t1="$(now_ms)"
  kill "$gp" 2>/dev/null || true; reap "$gp"; stop_tele "$tp"
  row "$1" "C$2" "gpu_$2" "$(rate_median "$GL" "$t0" "$t1")" "$(unit_of "$2")" "$t0" "$t1" "$(basename "$T")"
  row "$1" "C$2" cpu_gbs "$(rate_median "$CL" "$t0" "$t1")" GB/s "$t0" "$t1" "$(basename "$T")"
  log "round $1: C$2 pair: gpu in-window $(rate_median "$GL" "$t0" "$t1") $(unit_of "$2") | cpu $(grep '^SUMMARY' "$CL")"
}
arm_decode_cpu() { # $1 round — decode beside the CPU-only partner (arm C)
  t2_gate "round $1 C pre"
  local T="$RESULTS/r$1_C_tele.jsonl" CL="$RESULTS/r$1_C_cpu.log" tp cp t0 t1 med
  cp="$(start_gpu cpu 100000 "$CL" "$CPU_THREADS")"; wait_gpu_ready "$CL" "$cp"; sleep 2
  tp="$(start_tele "$T")"; t0="$(now_ms)"
  med="$(run_decode "$RESULTS/r$1_C_decode.log")"
  t1="$(now_ms)"; stop_tele "$tp"
  kill "$cp" 2>/dev/null || true; reap "$cp"
  row "$1" C decode_tps "$med" tok/s "$t0" "$t1" "$(basename "$T")"
  log "round $1: C decode (beside cpu x$CPU_THREADS) = $med tok/s"
}

unit_of() { case "$1" in alu) echo GFLOP/s;; *) echo GB/s;; esac; }
rate_median() { # $1 log $2 t0 $3 t1 -> median RATE value stamped inside [t0, t1]
  python3 -I - "$1" "$2" "$3" <<'PY'
import re, sys
log, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
v = sorted(float(m.group(1)) for line in open(log, encoding="utf-8")
           for m in [re.match(r"RATE \S+ ([0-9.]+) \S+ t=(\d+)", line)]
           if m and t0 <= int(m.group(2)) <= t1)
print(f"{v[len(v) // 2]:.1f}" if v else "UNSEEN")
PY
}

if [ "$T2B" -eq 1 ]; then
  # T2b (bench 1294 §T2b): COUNTERBALANCED — odd rounds run the list forward, even rounds
  # reversed, so drift (the ANE thermal dip, box load) prices into every arm alike.
  T2B_ARMS=("arm_ane_alone" "arm_gpu_alone stream_lift" "arm_pair stream_lift" \
            "arm_gpu_alone stream" "arm_cpu_pair stream")
  [ "$NO_DECODE" -eq 0 ] && T2B_ARMS+=("arm_decode A" "arm_decode B" "arm_decode_cpu")
  echo "t2b cpu_threads=$CPU_THREADS arms=${#T2B_ARMS[@]} order=counterbalanced" >> "$RESULTS/meta.txt"
  for round in $(seq 1 "$ROUNDS"); do
    if [ $((round % 2)) -eq 1 ]; then order=("${T2B_ARMS[@]}")
    else order=(); for ((k=${#T2B_ARMS[@]}-1; k>=0; k--)); do order+=("${T2B_ARMS[$k]}"); done; fi
    log "round $round order: $(printf '%s | ' "${order[@]}")"
    for a in "${order[@]}"; do
      read -r fn arg <<< "$a"
      if [ "$fn" = arm_decode ] || [ "$fn" = arm_decode_cpu ] || [ "$fn" = arm_ane_alone ]; then
        "$fn" "$round" ${arg:+"$arg"}
      else
        "$fn" "$round" "$arg"
      fi
    done
  done
else
for round in $(seq 1 "$ROUNDS"); do
  arm_ane_alone "$round"
  arm_gpu_alone "$round" stream
  arm_pair "$round" stream
  arm_gpu_alone "$round" alu
  arm_pair "$round" alu
  if [ "$NO_DECODE" -eq 0 ]; then
    arm_decode "$round" A
    arm_decode "$round" B
  fi
done
fi

# ── the verdict tables: deltas per round + telemetry means per arm ──────
python3 -I - "$RESULTS" <<'PY' | tee "$RESULTS/t2_summary.md"
import csv, datetime, json, pathlib, re, sys
res = pathlib.Path(sys.argv[1])
rows = list(csv.DictReader(open(res / "t2_rows.csv", encoding="utf-8")))
def val(r, arm, metric):
    for x in rows:
        if x["round"] == r and x["arm"] == arm and x["metric"] == metric and x["value"] not in ("", "UNSEEN"):
            return float(x["value"])
def ratio(a, b):
    return f"{a / b:.4f}" if a is not None and b else "n/a"
rounds = sorted({x["round"] for x in rows}, key=int)
print("## Deltas (pair / alone)\n")
print("| round | ANE beside stream | ANE beside alu | stream GB/s beside ANE | alu GFLOP/s beside ANE | decode beside ANE |")
print("|---|---|---|---|---|---|")
for r in rounds:
    e = val(r, "E", "ane_tps")
    print(f"| {r} | {ratio(val(r,'Pstream','ane_tps'), e)} | {ratio(val(r,'Palu','ane_tps'), e)} | "
          f"{ratio(val(r,'Pstream','gpu_stream'), val(r,'Gstream','gpu_stream'))} | "
          f"{ratio(val(r,'Palu','gpu_alu'), val(r,'Galu','gpu_alu'))} | "
          f"{ratio(val(r,'B','decode_tps'), val(r,'A','decode_tps'))} |")
if any(x["arm"] in ("Gstream_lift", "Cstream", "C") for x in rows):
    print("\n## T2b deltas (bench 1294 §T2b read-out)\n")
    print("| round | lifted stream GB/s alone | lifted beside ANE | ratio | stream alone | stream beside cpu | ratio | ANE beside lifted stream / E | decode B/A (ANE) | decode C/A (cpu) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rounds:
        gl, pl = val(r, "Gstream_lift", "gpu_stream_lift"), val(r, "Pstream_lift", "gpu_stream_lift")
        gs, cs = val(r, "Gstream", "gpu_stream"), val(r, "Cstream", "gpu_stream")
        print(f"| {r} | {gl} | {pl} | {ratio(pl, gl)} | {gs} | {cs} | {ratio(cs, gs)} | "
              f"{ratio(val(r,'Pstream_lift','ane_tps'), val(r,'E','ane_tps'))} | "
              f"{ratio(val(r,'B','decode_tps'), val(r,'A','decode_tps'))} | "
              f"{ratio(val(r,'C','decode_tps'), val(r,'A','decode_tps'))} |")
keys = ["gpu_freq_mhz", "gpu_active_ratio", "gpu_power", "ane_power", "cpu_power", "sys_power"]
print("\n## Telemetry means per arm (macmon, samples inside the arm window)\n")
print("| round | arm | n | " + " | ".join(keys) + " |")
print("|---|---|---|" + "---|" * len(keys))
seen = set()
for x in rows:
    k = (x["round"], x["arm"])
    if k in seen:
        continue
    seen.add(k)
    t0, t1 = int(x["t0_ms"]), int(x["t1_ms"])
    samples = []
    for line in open(res / x["tele"], encoding="utf-8"):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        # py3.9 fromisoformat takes at most 6 fractional digits — trim any extra.
        stamp = re.sub(r"(\.\d{6})\d+", r"\1", d["timestamp"].replace("Z", "+00:00"))
        ts = int(datetime.datetime.fromisoformat(stamp).timestamp() * 1000)
        if t0 <= ts <= t1:
            samples.append(d)
    if not samples:
        print(f"| {x['round']} | {x['arm']} | 0 | " + " | ".join("UNSEEN" for _ in keys) + " |")
        continue
    means = [sum(float(s[k]) for s in samples) / len(samples) for k in keys]
    print(f"| {x['round']} | {x['arm']} | {len(samples)} | " + " | ".join(f"{m:.3f}" for m in means) + " |")
PY
log "T2 cell complete — $ROUNDS rounds; rows $ROWS; summary $RESULTS/t2_summary.md"
