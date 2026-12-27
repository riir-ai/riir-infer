#!/usr/bin/env bash
# i1327 PD-topology cell — the bmo decode-host job (Issue 1327's exclusive
# 2-box window, decode side).
#
# I1327_STAGE=solo runs ONLY the single-box legs and exits before the
# cross-box stage; unset or "pair" keeps the full run.
#
#   S   the solo pin legs on this box: G2 divides by the decode box's own TPOT
#   P   the decode-batch-curve profile leg (loopback, D-only, N=1..4, near-t0
#       arrivals via rate 10 — the bin's --profile-batch flag is dead weight,
#       parsed by no role) — D class needs 2048 positions, ctx 4096
#   G1o the loopback whole-model decode oracle (seed 9021, D-only horizon 1;
#       its token dump is the G1 bit-identity comparator) — ctx 4096
#   D   arm-(d) replica rounds on bmo (head+tail loopback pairs at rate R/2,
#       split 32/64 — P-class streams)
#   X   cross-box decode lifetimes for the amo orchestrator (pair mode only):
#       ports 7624..7629 rotate per lifetime (TIME_WAIT dodge), the port is
#       published in $ART/xport BEFORE the bind, STOP ends early, the
#       lifetime cap bounds a lost client, and the client-arrival assertion
#       kills a lifetime that has no established peer 15 minutes in.
#
# PROBE LAW (the r6 lesson): there are NO port probes anywhere in this
# script. Every pd_topology_cell listener accepts exactly ONE connection;
# a probe connect consumes that accept and the host dies on the empty
# frame ("failed to fill whole buffer"). Readiness is handled by the
# client's own dial-retry loop while the listener process is alive.
#
# Env: RIIR_DIST_KEY (64 hex, the same value the amo side books with),
# I1327_ART (artifact dir, default /tmp/i1327_cell), I1327_STAGE.
set -euo pipefail

ART=${I1327_ART:-/tmp/i1327_cell}
MODEL=${BONSAI_PQ2_0_GGUF:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
CTX=${I1327_CTX:-4096} # longest request is 2048 + 8 / 1536 + 512; KV is allocated per slot
BACKEND=${I1327_BACKEND:-cpu} # gpu = the GPU stages; both boxes must book the same one
# Offered SYSTEM rates (req/s) and HORIZON = system requests per round. Round i
# uses seed 1500+i in every arm; arm d deals that one trace alternately to the
# two replicas (--share), so the arms differ in topology only.
RATES=${I1327_RATES:-"0.02 0.05 0.1"}
HORIZON=${I1327_HORIZON:-4}
STAGE=${I1327_STAGE:-pair}
HOST=192.168.10.2
LIFETIMES=6
XPORT_BASE=7624

mkdir -p "$ART"
touch "$ART/STARTED"   # pair-alignment beacon: the amo orchestrator reads this to see the bmo job is up
cd "$(dirname "$0")/.."
[ -e "$MODEL" ] || { echo "I1327-ABORT model missing: $MODEL"; exit 3; }
: "${RIIR_DIST_KEY:?RIIR_DIST_KEY must be set by the booking}"
export BONSAI_PQ2_0_GGUF="$MODEL"
# bmo runs shipped binaries only: build on amo (same features) and copy it over.
BIN=${I1327_BIN:?I1327_BIN must name the pd_topology_cell binary shipped from amo}
[ -x "$BIN" ] || { echo "I1327-ABORT binary not executable: $BIN"; exit 3; }

# Dial-retry client. The listener owner's pid must stay alive for a retry
# to make sense: dead ⇒ log loud (post-bind death) and give up; alive ⇒
# the refusal is "not bound yet" (model load) — keep dialing.
run_client() { # ALIVE_PID NAME CMD...
  local alive=$1 name=$2; shift 2
  local try=1 rc
  while [ "$try" -le 30 ]; do
    "$@"; rc=$?
    [ "$rc" -eq 0 ] && return 0
    if ! kill -0 "$alive" 2>/dev/null; then
      echo "[i1327-bmo] $name FAILED (rc=$rc) and its listener process $alive is DEAD — not retrying"
      return 1
    fi
    echo "[i1327-bmo] $name rc=$rc with the listener alive — dial retry $try/30 in 10 s"
    sleep 10
    try=$((try + 1))
  done
  echo "[i1327-bmo] $name FAILED after 30 dial retries (listener alive)"
  return 1
}

# ── Stage S: this box's own solo legs (G2's reference) ──
if [ ! -e "$ART/solo.DONE" ]; then
  "$BIN" solo --backend "$BACKEND" --ctx "$CTX" --pp-len 2048 > "$ART/solo.pd1" 2> "$ART/solo.log"
  touch "$ART/solo.DONE"
fi

# ── Stage P: decode-batch-curve profile leg (loopback, D-only, near-t0) ──
n=1
while [ "$n" -le 4 ]; do
  [ -e "$ART/profile_n$n.DONE" ] && { n=$((n + 1)); continue; }
  PORT=$(( 7640 + n ))
  echo "[i1327-bmo] profile leg N=$n port $PORT $(date -u +%FT%TZ)"
  "$BIN" decode --backend "$BACKEND" --slots "$n" --ctx 4096 --listen "127.0.0.1:$PORT" \
    > "$ART/profile_n$n.decode.pd1" 2> "$ART/profile_n$n.decode.log" &
  DP=$!
  RC=1
  run_client "$DP" "profile prefill N=$n" \
    "$BIN" prefill --backend "$BACKEND" --connect "127.0.0.1:$PORT" --rate 10 --horizon "$n" \
    --pp-weight 0 --dd-weight 1 --seed $((1327 + n)) --ctx 4096 \
    > "$ART/profile_n$n.prefill.pd1" 2> "$ART/profile_n$n.prefill.log" && RC=0
  wait "$DP" && [ "$RC" -eq 0 ] && touch "$ART/profile_n$n.DONE"
  n=$((n + 1))
done

# ── Stage G1o: the loopback whole-model oracle (seed 9021, D-only, horizon 1) ──
if [ ! -e "$ART/g1_oracle.DONE" ]; then
  PORT=7650
  echo "[i1327-bmo] G1 loopback oracle port $PORT"
  "$BIN" decode --backend "$BACKEND" --slots 1 --ctx 4096 --listen "127.0.0.1:$PORT" \
    > "$ART/g1_oracle.decode.pd1" 2> "$ART/g1_oracle.decode.log" &
  DP=$!
  RC=1
  run_client "$DP" "G1 oracle prefill" \
    "$BIN" prefill --backend "$BACKEND" --connect "127.0.0.1:$PORT" --rate 1.0 --horizon 1 \
    --pp-weight 0 --dd-weight 1 --seed 9021 --ctx 4096 \
    > "$ART/g1_oracle.prefill.pd1" 2> "$ART/g1_oracle.prefill.log" && RC=0
  wait "$DP" && [ "$RC" -eq 0 ] && touch "$ART/g1_oracle.DONE"
fi

# ── Stage D: arm-(d) replica rounds on bmo — COLOCATED WHOLE-MODEL replicas
# (prefill+decode loopback pairs, the H4 run_colocated_multi posture; the
# head+tail split pair was the r8 instrument error: split-wire decode is
# hours-scale per round, whole-model decode hosts are minutes) ──
r2i=1
for R in $RATES; do
  [ -e "$ART/d_bmo_r$R.DONE" ] && { r2i=$((r2i + 1)); continue; }
  PORT=$(( 7660 + r2i ))
  echo "[i1327-bmo] arm-d replica rate $R port $PORT"
  "$BIN" decode --backend "$BACKEND" --slots 4 --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/d_bmo_r$R.decode.pd1" 2> "$ART/d_bmo_r$R.decode.log" &
  DP=$!
  RC=1
  run_client "$DP" "arm-d prefill r=$R" \
    "$BIN" prefill --backend "$BACKEND" --connect "127.0.0.1:$PORT" --share 1/2 --rate "$R" --horizon "$HORIZON" \
    --pp-len 2048 --seed $((1500 + r2i)) --ctx "$CTX" \
    > "$ART/d_bmo_r$R.pd1" 2> "$ART/d_bmo_r$R.prefill.log" && RC=0
  LRC=0
  wait "$DP" || LRC=$?
  if [ "$RC" -eq 0 ] && [ "$LRC" -eq 0 ]; then
    touch "$ART/d_bmo_r$R.DONE"
  else
    echo "[i1327-bmo] arm-d r=$R leg aborted (client rc=$RC, decode rc=$LRC)"
  fi
  r2i=$((r2i + 1))
done

# solo mode stops here: the single-box half is complete, nothing waits on a peer
if [ "$STAGE" = "solo" ]; then
  touch "$ART/bmo.DONE"
  echo "[i1327-bmo] SOLO HALF DONE $(date -u +%FT%TZ)"
  exit 0
fi

# ── Stage X: cross-box decode lifetimes for the amo orchestrator ──
# Pair alignment: wait (bounded) for the amo orchestrator's A_READY signal —
# with the two exclusive jobs freeing at different queue depths, starting the
# lifetimes with no peer burns all six on the 15-min starvation assert
# (90 min of garbage lifetimes). Named timeout exit; the solo .DONE markers
# stay, so a rebooking resumes at the cross stage.
XWAIT=${I1327_X_WAIT_SECS:-21600}
echo "[i1327-bmo] waiting up to ${XWAIT}s for amo A_READY $(date -u +%FT%TZ)"
xwaited=0
while [ "$xwaited" -lt "$XWAIT" ]; do
  [ -e "$ART/A_READY" ] && break
  [ -e "$ART/STOP" ] && break
  sleep 60; xwaited=$((xwaited + 60))
done
if [ ! -e "$ART/A_READY" ]; then
  echo "[i1327-bmo] PAIR WAIT TIMEOUT: amo A_READY never seen in ${XWAIT}s — X stage named-skip; solo markers kept"
  touch "$ART/x_wait.TIMEOUT" "$ART/bmo.DONE"
  exit 0
fi
echo "[i1327-bmo] amo A_READY after ${xwaited}s $(date -u +%FT%TZ)"
touch "$ART/X_READY"
k=1
while [ "$k" -le "$LIFETIMES" ]; do
  [ -e "$ART/STOP" ] && break
  XPORT=$(( XPORT_BASE + (k - 1) % 6 ))
  # publish BEFORE the bind; the amo client dial-retries (no probing)
  echo "$XPORT" > "$ART/xport"
  echo "[i1327-bmo] xbox lifetime $k port $XPORT $(date -u +%FT%TZ)"
  LT_TIMEOUT=3600
  [ "$k" -eq 1 ] && LT_TIMEOUT=10800
  # client-arrival assertion (lifetimes >= 2 only — lifetime 1 legitimately
  # waits for the amo seat's drain, its 3h cap is the backstop): a lifetime
  # with NO established peer 15 min in is starved — kill it now instead of
  # burning the cap (the r5 class: three 1h lifetimes of pure wait)
  if [ "$k" -ge 2 ]; then
    ( sleep 900
      lsof -iTCP:"$XPORT" -sTCP:ESTABLISHED 2>/dev/null | grep -q . ||
        { echo "[i1327-bmo] lifetime $k: no client 15 min in — starving, killing"; pkill -f "decode .*--listen $HOST:$XPORT" 2>/dev/null; }
    ) &
    WD=$!
  fi
  timeout "$LT_TIMEOUT" "$BIN" decode --backend "$BACKEND" --slots 4 --ctx "$CTX" --listen "$HOST:$XPORT" \
    > "$ART/xbox_$k.decode.pd1" 2> "$ART/xbox_$k.decode.log" ||
    echo "[i1327-bmo] xbox lifetime $k ended nonzero (logged)"
  if [ -n "${WD:-}" ]; then
    kill "$WD" 2>/dev/null || true
    wait "$WD" 2>/dev/null || true
    unset WD
  fi
  touch "$ART/lifetime_$k.DONE"
  k=$((k + 1))
done
echo "$((k - 1))" > "$ART/xbox_lifetimes_served"
SERVED=0
for f in "$ART"/xbox_*.decode.pd1; do
  [ -s "$f" ] && SERVED=$((SERVED + 1))
done
echo "[i1327-bmo] lifetimes $((k - 1)), decode records in $SERVED lifetime(s) $(date -u +%FT%TZ)"
touch "$ART/bmo.DONE"
echo "[i1327-bmo] DONE $(date -u +%FT%TZ)"
