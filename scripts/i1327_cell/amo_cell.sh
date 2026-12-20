#!/usr/bin/env bash
# i1327 PD-topology cell — the amo orchestrator job (Issue 1327's exclusive
# 2-box window, prefill + verdict side).
#
# I1327_STAGE=solo runs ONLY the single-box legs and exits before the
# cross-box stages; unset or "pair" keeps the full run.
#
#   A    the hermetic pd_cell_rehearsal (wiring gate; abort before any window
#        time is spent if it fails)
#   B    the solo pin legs (whole model, in-window substrate)
#   C    arm-(a) colocated reference rounds (loopback head+tail, split 32/64,
#        rate ladder 0.02/0.05/0.1, horizon 6)
#   E    arm-(d) replica rounds on amo (loopback head+tail at R/2)
#   [pair only]
#   D1   the cross-box G1 leg (seed 9021 D-only horizon 1 — token dump diffed
#        against bmo's loopback oracle)
#   D2   the arm-(c) phase-split ladder (N=3 slots on bmo, mixed REAL workload)
#   F    STOP bmo, fetch its artifacts, per-round attainments, goodput flags,
#        the final PD1 verdict, and the receipt at ~/riir-bench/i1327_cell/
#
# PROBE LAW (the r6 lesson): NO port probes anywhere. Every listener accepts
# exactly ONE connection — a probe connect consumes that accept and the host
# dies on the empty frame. Readiness = the client's own dial-retry loop while
# the listener process is alive (or, cross-box, a fresh xport value plus the
# dial-retry).
#
# Env: RIIR_DIST_KEY (64 hex — must equal bmo's booking), I1327_ART (must be
# the SAME dir bmo books with — the handshake files live there), I1327_STAGE.
set -euo pipefail

ART=${I1327_ART:-/tmp/i1327_cell}
OUT=$HOME/riir-bench/i1327_cell
MODEL=${BONSAI_PQ2_0_GGUF:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TGT=${I1327_TGT:-/tmp/i1327_tgt}
CTX=33792
STAGE=${I1327_STAGE:-pair}
BMO=192.168.10.2
# the BMO side artifact dir is ITS OWN I1327_ART — the handshake files (xport,
# lifetime DONE markers) and the fetched artifacts live THERE, not here
BMO_ART=${I1327_BMO_ART:-/tmp/i1327_cell}
BMUSR=katopz
SSH_OPTS="-o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes"

mkdir -p "$ART" "$OUT"
cd "$(dirname "$0")/.."
[ -e "$MODEL" ] || { echo "I1327-ABORT model missing: $MODEL"; exit 3; }
: "${RIIR_DIST_KEY:?RIIR_DIST_KEY must be set by the booking}"
export BONSAI_PQ2_0_GGUF="$MODEL"
export CARGO_TARGET_DIR="$TGT"

echo "[i1327-amo] build start $(date -u +%FT%TZ)"
cargo build --release -p riir-infer-dist --bin pd_topology_cell --example pd_cell_rehearsal --features bonsai2_hadamard
BIN="$TGT/release/pd_topology_cell"

# ── Stage A: the hermetic wiring rehearsal (abort before burning window) ──
"$TGT/release/examples/pd_cell_rehearsal" > "$ART/rehearsal.log" 2>&1 || {
  echo "I1327-ABORT rehearsal failed"; tail -30 "$ART/rehearsal.log"; exit 4; }
echo "[i1327-amo] rehearsal PASS $(date -u +%FT%TZ)"

# ── Stage B: the solo pin legs ──
if [ ! -e "$ART/solo.DONE" ]; then
  "$BIN" solo --ctx "$CTX" --pp-len 2048 > "$ART/solo.pd1" 2> "$ART/solo.log"
  touch "$ART/solo.DONE"
fi

# Client with dial-retry while the listener owner is alive (PROBE LAW).
run_client() { # ALIVE_PID NAME CMD...
  local alive=$1 name=$2; shift 2
  local try=1 rc
  while [ "$try" -le 30 ]; do
    "$@"; rc=$?
    [ "$rc" -eq 0 ] && return 0
    if ! kill -0 "$alive" 2>/dev/null; then
      echo "[i1327-amo] $name FAILED (rc=$rc) and its listener process $alive is DEAD — not retrying"
      return 1
    fi
    echo "[i1327-amo] $name rc=$rc with the listener alive — dial retry $try/30 in 10 s"
    sleep 10
    try=$((try + 1))
  done
  echo "[i1327-amo] $name FAILED after 30 dial retries (listener alive)"
  return 1
}

# ── Stage C: arm-(a) colocated reference rounds (loopback) ──
i=1
for R in 0.02 0.05 0.1; do
  [ -e "$ART/a_r$R.DONE" ] && { i=$((i + 1)); continue; }
  PORT=$(( 7670 + i ))
  echo "[i1327-amo] arm-a rate $R port $PORT"
  "$BIN" tail --split 32 --slots 4 --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/a_r$R.tail.log" 2>&1 &
  TP=$!
  RC=1
  run_client "$TP" "arm-a r=$R" \
    "$BIN" head --connect "127.0.0.1:$PORT" --split 32 --rate "$R" --horizon 4 \
    --pp-len 2048 --seed $((1400 + i)) --ctx "$CTX" \
    > "$ART/a_r$R.pd1" 2> "$ART/a_r$R.head.log" && RC=0
  # a failed client leaves the listener alive with no peer — bound the wait
  if [ "$RC" -ne 0 ]; then
    ( sleep 60; kill "$TP" 2>/dev/null ) &
    K=$!
  fi
  LRC=0
  wait "$TP" || LRC=$?
  [ -z "${K:-}" ] || kill "$K" 2>/dev/null
  unset K
  if [ "$RC" -eq 0 ] && [ "$LRC" -eq 0 ]; then
    touch "$ART/a_r$R.DONE"
  else
    echo "[i1327-amo] arm-a r=$R leg aborted (client rc=$RC, listener rc=$LRC) — orphan reaped"
  fi
  i=$((i + 1))
done

# ── Stage E: arm-(d) replica rounds on amo — COLOCATED WHOLE-MODEL replicas
# (prefill+decode loopback pairs; the head+tail split pair was the r8
# instrument error — split-wire decode is hours-scale per round) ──
di=1
for R2 in 0.05 0.1; do
  [ -e "$ART/d_amo_r$R2.DONE" ] && { di=$((di + 1)); continue; }
  PORT=$(( 7680 + di ))
  echo "[i1327-amo] arm-d replica rate $R2 port $PORT"
  "$BIN" decode --slots 4 --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/d_amo_r$R2.decode.pd1" 2> "$ART/d_amo_r$R2.decode.log" &
  DP=$!
  RC=1
  run_client "$DP" "arm-d prefill r=$R2" \
    "$BIN" prefill --connect "127.0.0.1:$PORT" --rate "$R2" --horizon 4 \
    --pp-len 2048 --seed $((1600 + di)) --ctx "$CTX" \
    > "$ART/d_amo_r$R2.pd1" 2> "$ART/d_amo_r$R2.prefill.log" && RC=0
  LRC=0
  wait "$DP" || LRC=$?
  if [ "$RC" -eq 0 ] && [ "$LRC" -eq 0 ]; then
    touch "$ART/d_amo_r$R2.DONE"
  else
    echo "[i1327-amo] arm-d r=$R2 leg aborted (client rc=$RC, decode rc=$LRC)"
  fi
  di=$((di + 1))
done

# solo mode stops here: the single-box half is complete, nothing waits on a peer
if [ "$STAGE" = "solo" ]; then
  echo "[i1327-amo] SOLO HALF DONE $(date -u +%FT%TZ)"
  echo "I1327-AMO-SOLO-DONE"
  exit 0
fi

ssh_bmo() { ssh $SSH_OPTS "$BMUSR@$BMO" "$@"; }

# ── cross-box round machinery (pair mode) ──
XP=0  # the last consumed PORT value (ports rotate 7624..7629 monotonically
      # within the 6-lifetime window — the r16 lesson: comparing the published
      # port against a lifetime NUMBER re-dials the just-finished, now-dead
      # listener and burns ~10 min of refused retries per transition)
xbox_next_port() { # poll for a published port > the last consumed one
  local last=$1 cur=0 t
  for t in $(seq 1 1080); do
    cur=$(ssh_bmo "cat $BMO_ART/xport 2>/dev/null || echo 0" 2>/dev/null | tail -1)
    case "$cur" in
      ''|*[!0-9]*) cur=0 ;;
    esac
    if [ "$cur" -gt "$last" ]; then
      echo "$cur"; return 0
    fi
    sleep 5
  done
  return 1
}

xbox_round() { # NAME PREFILL-ARGS...
  local name=$1; shift
  local try=1 P k w
  while [ "$try" -le 3 ]; do
    P=$(xbox_next_port "$XP") || { echo "[i1327-amo] $name: no xbox port"; return 1; }
    k=$(( P - 7623 ))
    XP=$P
    echo "[i1327-amo] $name try $try → lifetime $k port $P $(date -u +%FT%TZ)"
    if "$BIN" prefill --connect "$BMO:$P" --ctx "$CTX" "$@" \
        > "$ART/$name.prefill.pd1" 2> "$ART/$name.prefill.log"; then
      break
    fi
    echo "[i1327-amo] $name prefill failed (logged); next lifetime"
    try=$((try + 1))
  done
  [ "$try" -le 3 ] || return 1
  for w in $(seq 1 90); do
    if ssh_bmo "test -e $BMO_ART/lifetime_$k.DONE && echo Y || echo N" 2>/dev/null | tail -1 | grep -q Y; then
      break
    fi
    sleep 10
  done
  scp -o ConnectTimeout=5 -o BatchMode=yes \
    "$BMUSR@$BMO:$BMO_ART/xbox_$k.decode.pd1" "$ART/$name.decode.pd1" >/dev/null 2>&1 || true
  touch "$ART/$name.DONE"
}

# ── Stage D1: the cross-box G1 leg (same seed 9021 as bmo's loopback oracle) ──
if [ ! -e "$ART/g1_cross.DONE" ]; then
  xbox_round g1_cross --rate 1.0 --horizon 1 --pp-weight 0 --dd-weight 1 --seed 9021 ||
    echo "[i1327-amo] G1 cross leg FAILED (cell continues; G1 reads not-run)"
fi

# ── Stage D2: the arm-(c) phase-split ladder (slots 4 on bmo — horizon 4) ──
ci=1
for R in 0.02 0.05 0.1; do
  [ -e "$ART/c_r$R.DONE" ] && { ci=$((ci + 1)); continue; }
  xbox_round "c_r$R" --rate "$R" --horizon 4 --pp-len 2048 --seed $((1500 + ci)) ||
    echo "[i1327-amo] arm-c r=$R FAILED (logged)"
  ci=$((ci + 1))
done

# ── Stage F: stop bmo, fetch artifacts, adjudicate ──
ssh_bmo "touch $BMO_ART/STOP" 2>/dev/null || true
mkdir -p "$OUT/bmo"
scp -o ConnectTimeout=5 -o BatchMode=yes -r "$BMUSR@$BMO_ART" "$OUT/bmo/" >/dev/null 2>&1 ||
  echo "[i1327-amo] WARN: bmo artifact fetch failed"

# G1 verdict: token-dump diff (oracle vs cross), decode lines' field 5
G1=""
if [ -s "$OUT/bmo/i1327_cell_r6/g1_oracle.decode.pd1" ] && [ -s "$ART/g1_cross.decode.pd1" ]; then
  T1=$(awk '{print $5}' "$OUT/bmo/i1327_cell_r6/g1_oracle.decode.pd1" 2>/dev/null | head -1)
  [ -z "$T1" ] && T1=$(awk '{print $5}' "$ART/g1_oracle.decode.pd1" 2>/dev/null | head -1)
  T2=$(awk '{print $5}' "$ART/g1_cross.decode.pd1" | head -1)
  if [ -n "$T1" ] && [ "$T1" = "$T2" ]; then G1="pass"; else G1="fail"; fi
fi

ratio_ge() { awk -v s="$1" 'BEGIN{split(s,a,"/"); if (a[2]+0 == 0) exit 1; exit !(a[1]/a[2] >= 0.9)}'; }

# per-round attainment + goodput extraction
GC=0
for R in 0.02 0.05 0.1; do
  ROW=$(cat "$ART/solo.pd1" "$ART/c_r$R.prefill.pd1" "$ART/c_r$R.decode.pd1" 2>/dev/null |
    "$BIN" verdict --ctx "$CTX" --pp-len 2048 2>/dev/null | grep 'phase arm' | tail -1) || ROW=""
  N=$(printf '%s' "$ROW" | sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\1\/\2/')
  echo "[i1327-amo] arm-c r=$R attain: ${N:-no-row}"
  if [ -n "$N" ] && ratio_ge "$N"; then GC=$R; fi
done
GD=0
for R2 in 0.01 0.025 0.05; do
  ROW=$(cat "$ART/solo.pd1" "$ART/d_amo_r$R2.pd1" "$ART/d_amo_r$R2.decode.pd1" 2>/dev/null |
    "$BIN" verdict --ctx "$CTX" --pp-len 2048 2>/dev/null | grep 'phase arm' | tail -1) || ROW=""
  N=$(printf '%s' "$ROW" | sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\1\/\2/')
  ROWB=$(cat "$ART/solo.pd1" "$OUT/bmo/i1327_cell_r7/d_bmo_r$R2.pd1" "$OUT/bmo/i1327_cell_r7/d_bmo_r$R2.decode.pd1" 2>/dev/null |
    "$BIN" verdict --ctx "$CTX" --pp-len 2048 2>/dev/null | grep 'phase arm' | tail -1) || ROWB=""
  NB=$(printf '%s' "$ROWB" | sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\1\/\2/')
  echo "[i1327-amo] arm-d R/2=$R2 attain: amo=${N:-no-row} bmo=${NB:-no-row}"
  PICK=""
  if [ -n "$N" ] && ratio_ge "$N"; then PICK="$N"; fi
  if [ -z "$PICK" ] && [ -n "$NB" ] && ratio_ge "$NB"; then PICK="$NB"; fi
  if [ -n "$PICK" ]; then GD=$(awk -v r="$R2" 'BEGIN{printf "%.4g", 2*r}'); fi
done

# the final PD1 verdict (arm-d rides its flags, never the stdin stream)
VARGS=(--ctx "$CTX" --pp-len 2048 --goodput-c "$GC" --goodput-d "$GD")
[ -n "$G1" ] && VARGS+=(--g1 "$G1")
{
  cat "$ART/solo.pd1"
  cat "$ART"/a_r*.pd1 2>/dev/null | grep '^PD1 head ' || true
  cat "$ART"/c_r*.prefill.pd1 2>/dev/null || true
  cat "$ART"/c_r*.decode.pd1 2>/dev/null || true
} | "$BIN" verdict "${VARGS[@]}" > "$ART/verdict_final.txt" 2> "$ART/verdict_final.log" ||
  echo "[i1327-amo] WARN: final verdict exited nonzero (logged)"

# ── the receipt ──
{
  echo "i1327 cell receipt $(date -u +%FT%TZ)"
  echo "sha: $(git rev-parse HEAD)"
  echo "key fp: $(printf '%s' "$RIIR_DIST_KEY" | cut -c1-8)"
  echo "rates: ladder 0.02/0.05/0.1 horizon 6; arm-d R/2 0.01/0.025/0.05; G1 leg seed 9021 rate 1.0 horizon 1"
  echo "goodput_c=$GC goodput_d=$GD g1=${G1:-notrun}"
  echo "--- final verdict ---"
  cat "$ART/verdict_final.txt" 2>/dev/null || true
} > "$OUT/receipt.txt"
cp -R "$ART"/. "$OUT/amo/" 2>/dev/null || { mkdir -p "$OUT/amo"; cp -R "$ART"/. "$OUT/amo/"; }
cat "$OUT/receipt.txt"
echo "I1327-CELL-DONE"
