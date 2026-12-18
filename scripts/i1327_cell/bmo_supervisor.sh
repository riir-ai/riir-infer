#!/usr/bin/env bash
# i1327 PD-topology cell — the bmo decode-host job (Issue 1327's exclusive
# 2-box window, decode side).
#
# Serves, in order:
#   P  the decode-batch-curve profile leg (loopback, D-only, N=1..4 near-t0
#      arrivals via rate 10 — the bin's --profile-batch flag is dead weight,
#      parsed by no role)
#   G1o the loopback whole-model decode oracle (seed 9021, D-only horizon 1;
#      its token dump is the G1 bit-identity comparator)
#   D  arm-(d) replica rounds on bmo (head+tail loopback pairs at rate R/2)
#   X  cross-box decode lifetimes for the amo orchestrator (port rotates
#      7624..7629 per lifetime to dodge TIME_WAIT binds; the current port is
#      published in $ART/xport BEFORE the bind; STOP ends early; the
#      lifetime cap bounds a lost client)
#
# All roles are CPU (CpuPlant) — no Metal/GPU requirement. Exclusive-window
# job: nothing else may hold the box while the decode waves run.
#
# Env: RIIR_DIST_KEY (64 hex, the same value the amo orchestrator books with).
set -euo pipefail

ART=${I1327_ART:-/tmp/i1327_cell}
MODEL=${BONSAI_PQ2_0_GGUF:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TGT=${I1327_TGT:-/tmp/i1327_tgt}
CTX=33792
# I1327_STAGE=solo runs ONLY the single-box legs (solo pins, profile curve,
# G1 oracle, arm-d replicas) and exits before the cross-box stage; unset or
# "pair" keeps the full run (the pair window books both seats together).
STAGE=${I1327_STAGE:-pair}
HOST=192.168.10.2
LIFETIMES=6
XPORT_BASE=7624

mkdir -p "$ART"
cd "$(dirname "$0")/.."
[ -e "$MODEL" ] || { echo "I1327-ABORT model missing: $MODEL"; exit 3; }
: "${RIIR_DIST_KEY:?RIIR_DIST_KEY must be set by the booking}"
export BONSAI_PQ2_0_GGUF="$MODEL"
export CARGO_TARGET_DIR="$TGT"

echo "[i1327-bmo] build start $(date -u +%FT%TZ)"
cargo build --release -p riir-infer-dist --bin pd_topology_cell --features bonsai2_hadamard
BIN="$TGT/release/pd_topology_cell"

wait_port() { # HOST PORT
  local i
  for i in $(seq 1 120); do
    nc -z "$1" "$2" >/dev/null 2>&1 && return 0
    sleep 1
  done
  return 1
}

# Run a client that dials a listener owned by ALIVE_PID. On refusal (the
# listener died post-bind — the r4 lesson: memory-pressure kills the big new
# process while a co-tenant drains), check the owner: dead ⇒ log LOUD and
# return 1 (retrying cannot help); alive ⇒ one 15 s retry (transient).
run_client() { # ALIVE_PID NAME CMD...
  local alive=$1 name=$2; shift 2
  local try=1 rc
  while [ "$try" -le 2 ]; do
    "$@"; rc=$?
    [ "$rc" -eq 0 ] && return 0
    if ! kill -0 "$alive" 2>/dev/null; then
      echo "[i1327-bmo] $name FAILED (rc=$rc) and its listener process $alive is DEAD — not retrying (the r4 post-bind-death class)"
      return 1
    fi
    echo "[i1327-bmo] $name rc=$rc with the listener alive; retry 2 in 15 s"
    sleep 15
    try=$((try + 1))
  done
  echo "[i1327-bmo] $name FAILED after retries (listener alive but dials keep failing)"
  return 1
}

# ── Stage P: decode-batch-curve profile leg (loopback, D-only, near-t0) ──
n=1
while [ "$n" -le 4 ]; do
  [ -e "$ART/profile_n$n.DONE" ] && { n=$((n + 1)); continue; }
  PORT=$(( 7640 + n ))
  echo "[i1327-bmo] profile leg N=$n port $PORT $(date -u +%FT%TZ)"
  "$BIN" decode --slots "$n" --ctx 4096 --listen "127.0.0.1:$PORT" \
    > "$ART/profile_n$n.decode.pd1" 2> "$ART/profile_n$n.decode.log" &
  DP=$!
  RC=1
  if wait_port 127.0.0.1 "$PORT"; then
    run_client "$DP" "profile prefill N=$n" \
      "$BIN" prefill --connect "127.0.0.1:$PORT" --rate 10 --horizon "$n" \
      --pp-weight 0 --dd-weight 1 --seed $((1327 + n)) --ctx 4096 \
      > "$ART/profile_n$n.prefill.pd1" 2> "$ART/profile_n$n.prefill.log" && RC=0
  else
    echo "[i1327-bmo] profile decode N=$n never bound (logged)"
  fi
  wait "$DP" && [ "$RC" -eq 0 ] && touch "$ART/profile_n$n.DONE"
  n=$((n + 1))
done

# ── Stage G1o: the loopback whole-model oracle (seed 9021, D-only, horizon 1) ──
if [ ! -e "$ART/g1_oracle.DONE" ]; then
  PORT=7650
  echo "[i1327-bmo] G1 loopback oracle port $PORT"
  "$BIN" decode --slots 1 --ctx 4096 --listen "127.0.0.1:$PORT" \
    > "$ART/g1_oracle.decode.pd1" 2> "$ART/g1_oracle.decode.log" &
  DP=$!
  RC=1
  if wait_port 127.0.0.1 "$PORT"; then
    run_client "$DP" "G1 oracle prefill" \
      "$BIN" prefill --connect "127.0.0.1:$PORT" --rate 1.0 --horizon 1 \
      --pp-weight 0 --dd-weight 1 --seed 9021 --ctx 4096 \
      > "$ART/g1_oracle.prefill.pd1" 2> "$ART/g1_oracle.prefill.log" && RC=0
  fi
  wait "$DP" && [ "$RC" -eq 0 ] && touch "$ART/g1_oracle.DONE"
fi

# ── Stage D: arm-(d) replica rounds on bmo (loopback head+tail, rate R/2) ──
r2i=1
for R2 in 0.01 0.025 0.05; do
  [ -e "$ART/d_bmo_r$R2.DONE" ] && { r2i=$((r2i + 1)); continue; }
  PORT=$(( 7660 + r2i ))
  echo "[i1327-bmo] arm-d replica rate $R2 port $PORT"
  "$BIN" tail --split 32 --slots 6 --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/d_bmo_r$R2.tail.log" 2>&1 &
  TP=$!
  RC=1
  if wait_port 127.0.0.1 "$PORT"; then
    run_client "$TP" "arm-d head r=$R2" \
      "$BIN" head --connect "127.0.0.1:$PORT" --split 32 --rate "$R2" --horizon 6 \
      --seed $((1600 + r2i)) --ctx "$CTX" \
      > "$ART/d_bmo_r$R2.pd1" 2> "$ART/d_bmo_r$R2.head.log" && RC=0
  else
    echo "[i1327-bmo] arm-d tail r=$R2 never bound (logged)"
  fi
  wait "$TP" && [ "$RC" -eq 0 ] && touch "$ART/d_bmo_r$R2.DONE"
  r2i=$((r2i + 1))
done

# ── Stage X: cross-box decode lifetimes for the amo orchestrator ──
# solo mode stops here: the single-box half is complete, nothing waits on a peer
if [ "$STAGE" = "solo" ]; then
  touch "$ART/bmo.DONE"
  echo "[i1327-bmo] SOLO HALF DONE $(date -u +%FT%TZ)"
  exit 0
fi
k=1
while [ "$k" -le "$LIFETIMES" ]; do
  [ -e "$ART/STOP" ] && break
  XPORT=$(( XPORT_BASE + (k - 1) % 6 ))
  # publish BEFORE the bind so the client probe-then-connects cleanly
  echo "$XPORT" > "$ART/xport"
  echo "[i1327-bmo] xbox lifetime $k port $XPORT $(date -u +%FT%TZ)"
  # 3h for lifetime 1, 1h after (both seats are booked TOGETHER now — the
  # skew is the drain delta, not a multi-day placeholder); the job timeout
  # is the hard backstop either way
  LT_TIMEOUT=3600
  [ "$k" -eq 1 ] && LT_TIMEOUT=10800
  # client-arrival assertion: a lifetime with NO established peer 15 min in
  # is a starved lifetime — kill it now instead of burning the cap (the r5
  # class: three 1h lifetimes of pure wait with zero dials)
  ( sleep 900
    lsof -iTCP:"$XPORT" -sTCP:ESTABLISHED 2>/dev/null | grep -q . ||
      { echo "[i1327-bmo] lifetime $k: no client 15 min in — starving, killing"; pkill -f "decode --slots 3 --ctx $CTX --listen $HOST:$XPORT" 2>/dev/null; }
  ) &
  WD=$!
  timeout "$LT_TIMEOUT" "$BIN" decode --slots 3 --ctx "$CTX" --listen "$HOST:$XPORT" \
    > "$ART/xbox_$k.decode.pd1" 2> "$ART/xbox_$k.decode.log" ||
    echo "[i1327-bmo] xbox lifetime $k ended nonzero (logged)"
  kill "$WD" 2>/dev/null
  wait "$WD" 2>/dev/null
  touch "$ART/lifetime_$k.DONE"
  k=$((k + 1))
done
echo "$((k - 1))" > "$ART/xbox_lifetimes_served"
SERVED=0
f=""
for f in "$ART"/xbox_*.decode.pd1; do
  [ -s "$f" ] && SERVED=$((SERVED + 1))
done
echo "[i1327-bmo] lifetimes $((k - 1)), decode records in $SERVED lifetime(s) $(date -u +%FT%TZ)"
touch "$ART/bmo.DONE"
echo "[i1327-bmo] DONE $(date -u +%FT%TZ)"
