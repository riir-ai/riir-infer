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
#        I1327_RATES x I1327_HORIZON requests)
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
# the SAME dir bmo books with — the handshake files live there), I1327_STAGE,
# I1327_BIN (optional: run this prebuilt binary instead of building).
set -euo pipefail

ART=${I1327_ART:-/tmp/i1327_cell}
OUT=$HOME/riir-bench/i1327_cell
MODEL=${BONSAI_PQ2_0_GGUF:-/Users/katopz/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf}
TGT=${I1327_TGT:-/tmp/i1327_tgt}
CTX=${I1327_CTX:-4096} # longest request is 2048 + 8 / 1536 + 512; KV is allocated per slot
BACKEND=${I1327_BACKEND:-cpu} # gpu = the GPU stages; both boxes must book the same one
# Offered SYSTEM rates (req/s) and HORIZON = system requests per round. Round i
# uses seed 1500+i in every arm; arm d deals that one trace alternately to the
# two replicas (--share), so the arms differ in topology only.
RATES=${I1327_RATES:-"0.02 0.05 0.1"}
HORIZON=${I1327_HORIZON:-4}
STAGE=${I1327_STAGE:-pair}
BMO=192.168.10.2
# the BMO side artifact dir is ITS OWN I1327_ART — the handshake files (xport,
# lifetime DONE markers) and the fetched artifacts live THERE, not here
BMO_ART=${I1327_BMO_ART:-/tmp/i1327_cell}
BMUSR=katopz
SSH_OPTS="-o ConnectTimeout=5 -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -o BatchMode=yes -n"
# -n: stdin from /dev/null — ssh inside a `while read` loop otherwise EATS
# the loop's redirected file list (the 2026-12-24 fetch-tree bug: .filelist
# had all 57 entries, the first `ssh cat` swallowed the remaining 56)

mkdir -p "$ART" "$OUT"
cd "$(dirname "$0")/.."
[ -e "$MODEL" ] || { echo "I1327-ABORT model missing: $MODEL"; exit 3; }
: "${RIIR_DIST_KEY:?RIIR_DIST_KEY must be set by the booking}"
export BONSAI_PQ2_0_GGUF="$MODEL"
export CARGO_TARGET_DIR="$TGT"

echo "[i1327-amo] build start $(date -u +%FT%TZ)"
if [ -n "${I1327_BIN:-}" ]; then
  # A prebuilt binary, with pd_cell_rehearsal beside it. The build resolves its
  # siblings from live clones, so a rebuild between two halves of one cell can
  # change the binary under the numbers.
  BIN=$I1327_BIN
  REHEARSAL="$(dirname "$BIN")/pd_cell_rehearsal"
  [ -x "$BIN" ] && [ -x "$REHEARSAL" ] || { echo "I1327-ABORT not executable: $BIN or $REHEARSAL"; exit 3; }
else
  FEATURES=bonsai2_hadamard
  [ "$BACKEND" = gpu ] && FEATURES=$FEATURES,gpu
  cargo build --release -p riir-infer-dist --bin pd_topology_cell --example pd_cell_rehearsal --features "$FEATURES"
  BIN="$TGT/release/pd_topology_cell"
  REHEARSAL="$TGT/release/examples/pd_cell_rehearsal"
fi
echo "[i1327-amo] binary $(shasum -a 256 "$BIN" | cut -c1-16)"

# I1327_STAGE=adjudicate: the window's rounds are DONE and only the Stage-F
# fetch + verdict + receipt run (the 2026-12-24 re-adjudication — the pair
# window's cross data is on disk; only the fetch was broken). The build line
# above stays (the verdict subcommand needs $BIN; a warm target is a no-op).
if [ "$STAGE" = "adjudicate" ]; then
  if [ ! -e "$ART/solo.pd1" ] || [ ! -e "$ART/c_r${RATES##* }.prefill.pd1" ]; then
    echo "I1327-ABORT adjudicate: round pd1s missing at $ART — run the pair window first"; exit 5
  fi
  echo "[i1327-amo] ADJUDICATE stage: skipping rehearsal + rounds, straight to Stage F"
fi

# ── Stage A: the hermetic wiring rehearsal (abort before burning window) ──
if [ "$STAGE" != "adjudicate" ]; then
  "$REHEARSAL" > "$ART/rehearsal.log" 2>&1 || {
    echo "I1327-ABORT rehearsal failed"; tail -30 "$ART/rehearsal.log"; exit 4; }
  echo "[i1327-amo] rehearsal PASS $(date -u +%FT%TZ)"
fi

# ── Stage B: the solo pin legs ──
if [ "$STAGE" != "adjudicate" ] && [ ! -e "$ART/solo.DONE" ]; then
  "$BIN" solo --backend "$BACKEND" --ctx "$CTX" --pp-len 2048 > "$ART/solo.pd1" 2> "$ART/solo.log"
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
if [ "$STAGE" != "adjudicate" ]; then
i=1
for R in $RATES; do
  [ -e "$ART/a_r$R.DONE" ] && { i=$((i + 1)); continue; }
  PORT=$(( 7670 + i ))
  echo "[i1327-amo] arm-a rate $R port $PORT"
  "$BIN" tail --backend "$BACKEND" --split 32 --slots "$HORIZON" --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/a_r$R.tail.log" 2>&1 &
  TP=$!
  RC=1
  run_client "$TP" "arm-a r=$R" \
    "$BIN" head --backend "$BACKEND" --connect "127.0.0.1:$PORT" --split 32 --rate "$R" --horizon "$HORIZON" \
    --pp-len 2048 --seed $((1500 + i)) --ctx "$CTX" \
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
fi  # Stage C guard (adjudicate skips)

# ── Stage E: arm-(d) replica rounds on amo — COLOCATED WHOLE-MODEL replicas
# (prefill+decode loopback pairs; the head+tail split pair was the r8
# instrument error — split-wire decode is hours-scale per round) ──
if [ "$STAGE" != "adjudicate" ]; then
di=1
for R in $RATES; do
  [ -e "$ART/d_amo_r$R.DONE" ] && { di=$((di + 1)); continue; }
  PORT=$(( 7680 + di ))
  echo "[i1327-amo] arm-d replica rate $R port $PORT"
  "$BIN" decode --backend "$BACKEND" --slots 4 --ctx "$CTX" --listen "127.0.0.1:$PORT" \
    > "$ART/d_amo_r$R.decode.pd1" 2> "$ART/d_amo_r$R.decode.log" &
  DP=$!
  RC=1
  run_client "$DP" "arm-d prefill r=$R" \
    "$BIN" prefill --backend "$BACKEND" --connect "127.0.0.1:$PORT" --share 0/2 --rate "$R" --horizon "$HORIZON" \
    --pp-len 2048 --seed $((1500 + di)) --ctx "$CTX" \
    > "$ART/d_amo_r$R.pd1" 2> "$ART/d_amo_r$R.prefill.log" && RC=0
  LRC=0
  wait "$DP" || LRC=$?
  if [ "$RC" -eq 0 ] && [ "$LRC" -eq 0 ]; then
    touch "$ART/d_amo_r$R.DONE"
  else
    echo "[i1327-amo] arm-d r=$R leg aborted (client rc=$RC, decode rc=$LRC)"
  fi
  di=$((di + 1))
done
fi  # Stage E guard (adjudicate skips)

# solo mode stops here: the single-box half is complete, nothing waits on a peer
if [ "$STAGE" = "solo" ] || [ "$STAGE" = "adjudicate" ]; then
  if [ "$STAGE" = "solo" ]; then
    echo "[i1327-amo] SOLO HALF DONE $(date -u +%FT%TZ)"
    echo "I1327-AMO-SOLO-DONE"
  fi
  # adjudicate falls THROUGH to Stage F below (it IS the stage's whole point)
  if [ "$STAGE" = "solo" ]; then exit 0; fi
fi

ssh_bmo() { ssh $SSH_OPTS "$BMUSR@$BMO" "$@"; }

# r19 defect (1): the rig-job env's scp fails while ssh cat works — every
# bmo→amo transfer rides ssh_bmo cat, per file, size-checked, loud on miss.
bmo_fetch() { # REMOTE_PATH LOCAL_PATH [ALLOW_EMPTY]
  ssh_bmo "cat $1" > "$2" 2>/dev/null || { echo "[i1327-amo] FETCH FAILED: $1"; return 1; }
  if [ ! -s "$2" ]; then
    if [ "${3:-}" = "allow-empty" ]; then return 0; fi
    echo "[i1327-amo] FETCH EMPTY: $1"; return 1
  fi
}
bmo_fetch_tree() { # REMOTE_DIR LOCAL_DIR — every file under the dir, subdirs preserved
  local rdir=$1 ldir=$2 f
  mkdir -p "$ldir"
  ssh_bmo "cd $rdir && find . -type f | sort" > "$ldir/.filelist" 2>/dev/null ||
    { echo "[i1327-amo] FETCH-TREE LIST FAILED: $rdir"; return 1; }
  local ok=0 bad=0
  while IFS= read -r f; do
    [ -n "$f" ] || continue
    mkdir -p "$ldir/$(dirname "$f")"
    # 0-byte handshake markers (A_READY/STARTED/STOP/X_READY, *.DONE) are
    # honest artifacts — fetched with allow-empty, never counted failed
    case "$f" in
      *DONE|*A_READY|*STARTED|*STOP|*X_READY) em="allow-empty" ;;
      *) em="" ;;
    esac
    if bmo_fetch "$rdir/$f" "$ldir/$f" "$em"; then ok=$((ok + 1)); else bad=$((bad + 1)); fi
  done < "$ldir/.filelist"
  echo "[i1327-amo] fetched $ok file(s) from $rdir ($bad failed)"
  [ "$bad" -eq 0 ]
}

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
  local try=1 P k w rc=1 dial
  rm -f "$ART/$name.rc" "$ART/$name.DONE"
  while [ "$try" -le 3 ]; do
    P=$(xbox_next_port "$XP") || { echo "[i1327-amo] $name: no xbox port"; echo noport > "$ART/$name.rc"; return 1; }
    k=$(( P - 7623 ))
    XP=$P
    echo "[i1327-amo] $name try $try → lifetime $k port $P $(date -u +%FT%TZ)"
    # The port is published before the host loads its slots and binds, so an
    # early dial is refused. Stay on this lifetime while it is still open:
    # moving on would wait for a port that comes only after this one closes.
    for dial in $(seq 1 60); do
      rc=0
      "$BIN" prefill --backend "$BACKEND" --connect "$BMO:$P" --ctx "$CTX" "$@" \
        > "$ART/$name.prefill.pd1" 2> "$ART/$name.prefill.log" || rc=$?
      [ "$rc" -ne 0 ] || break
      grep -q 'Connection refused' "$ART/$name.prefill.log" || break
      if ssh_bmo "test -e $BMO_ART/lifetime_$k.DONE && echo Y || echo N" 2>/dev/null | tail -1 | grep -q Y; then break; fi
      echo "[i1327-amo] $name port $P refused, lifetime $k still open; dial retry $dial/60 in 5 s"
      sleep 5
    done
    [ "$rc" -ne 0 ] || break
    echo "[i1327-amo] $name prefill failed (rc=$rc, logged); next lifetime"
    try=$((try + 1))
  done
  # r19 defect (2): the round's rc is a written marker — a failed round is a
  # named exit (receipt + adjudication read it), never a missing marker.
  echo "$rc" > "$ART/$name.rc"
  [ "$rc" -eq 0 ] || return 1
  for w in $(seq 1 90); do
    if ssh_bmo "test -e $BMO_ART/lifetime_$k.DONE && echo Y || echo N" 2>/dev/null | tail -1 | grep -q Y; then
      break
    fi
    sleep 10
  done
  bmo_fetch "$BMO_ART/xbox_$k.decode.pd1" "$ART/$name.decode.pd1" \
    || echo "[i1327-amo] $name: decode fetch FAILED (loud)"
  touch "$ART/$name.DONE"
}

# ── Stage D0: the pair-alignment wait (queue reality: the two exclusive jobs
# free at different times; the r19-era script burned its cross stages on a
# peer that had not started). amo signals cross-ready by touching A_READY on
# bmo, then waits (bounded) for bmo's X_READY before dialing. ──
if [ "$STAGE" = "pair" ]; then
  ssh_bmo "touch $BMO_ART/A_READY" 2>/dev/null \
    || echo "[i1327-amo] WARN: could not write A_READY to bmo (peer may be down)"
  WAIT=${I1327_PAIR_WAIT_SECS:-21600}
  echo "[i1327-amo] waiting up to ${WAIT}s for bmo X_READY $(date -u +%FT%TZ)"
  waited=0
  while [ "$waited" -lt "$WAIT" ]; do
    if ssh_bmo "test -e $BMO_ART/X_READY && echo Y || echo N" 2>/dev/null | tail -1 | grep -q Y; then
      echo "[i1327-amo] bmo X_READY after ${waited}s $(date -u +%FT%TZ)"
      break
    fi
    sleep 60; waited=$((waited + 60))
  done
  if [ "$waited" -ge "$WAIT" ]; then
    echo "[i1327-amo] PAIR WAIT TIMEOUT: bmo never signalled X_READY in ${WAIT}s — cross stages named-skip (resumable markers kept)"
    touch "$ART/pair_wait.TIMEOUT" "$ART/g1_cross.FAILED"
  fi
fi

# ── Stage D1: the cross-box G1 leg (same seed 9021 as bmo's loopback oracle) ──
if [ ! -e "$ART/g1_cross.DONE" ]; then
  xbox_round g1_cross --rate 1.0 --horizon 1 --pp-weight 0 --dd-weight 1 --seed 9021 ||
    { echo "[i1327-amo] G1 CROSS LEG FAILED rc=$(cat "$ART/g1_cross.rc" 2>/dev/null || echo '?') — named exit; receipt reads g1=notrun"; touch "$ART/g1_cross.FAILED"; }
fi

# ── Stage D2: the arm-(c) phase-split ladder (4 reused slots on bmo) ──
ci=1
for R in $RATES; do
  [ -e "$ART/c_r$R.DONE" ] && { ci=$((ci + 1)); continue; }
  xbox_round "c_r$R" --rate "$R" --horizon "$HORIZON" --pp-len 2048 --seed $((1500 + ci)) ||
    echo "[i1327-amo] arm-c r=$R FAILED (logged)"
  ci=$((ci + 1))
done

# ── Stage F: stop bmo, fetch artifacts, adjudicate ──
ssh_bmo "touch $BMO_ART/STOP" 2>/dev/null || true
rm -rf "$OUT/bmo"; mkdir -p "$OUT/bmo"
bmo_fetch_tree "$BMO_ART" "$OUT/bmo" || echo "[i1327-amo] WARN: bmo artifact tree fetch had failures (named above)"

# G1 verdict: token-dump diff (oracle vs cross) — the decode line carries
# FIVE columns before the token list (seq, import_wall, tpot, …): field 5 is
# the TPOT µs, field 6 is the composed stream. The 2026-12-24 receipt read
# field 5 and called a bit-identical stream a fail; the real comparator is
# field 6, whole lines (the G1 leg is horizon-1: one line each).
# The GPU build prints a banner line before the records, so select the record;
# an unreadable stream is not a divergence and leaves G1 unread.
decode_stream() { awk '$1 == "PD1" && $2 == "decode" { print $6; exit }' "$1" 2>/dev/null; }
G1=""
T1=$(decode_stream "$OUT/bmo/g1_oracle.decode.pd1") || T1=""
T2=$(decode_stream "$ART/g1_cross.decode.pd1") || T2=""
if [ -n "$T1" ] && [ -n "$T2" ]; then
  if [ "$T1" = "$T2" ]; then G1="pass"; else G1="fail"; fi
else
  echo "[i1327-amo] G1 UNREAD: no decode record in the oracle or the cross stream"
fi

ratio_ge() { awk -v s="$1" 'BEGIN{split(s,a,"/"); if (a[2]+0 == 0) exit 1; exit !(a[1]/a[2] >= 0.9)}'; }

# per-round attainment + goodput extraction
# Goodput = the highest rate with every lower rate held too: one lucky round
# above a failed rate does not count.
attained() { # met/total from a round's PD1 files on stdin; $1 = --replica or empty
  "$BIN" verdict ${1:+"$1"} --ctx "$CTX" --pp-len 2048 2>/dev/null | grep '^phase arm: ' |
    sed -E 's/.*: ([0-9]+)\/([0-9]+).*/\1\/\2/'
}
: > "$ART/attain.txt"
GC=0; C_OK=1
GD=0; D_OK=1
for R in $RATES; do
  N=$(cat "$ART/solo.pd1" "$ART/c_r$R.prefill.pd1" "$ART/c_r$R.decode.pd1" 2>/dev/null | attained) || N=""
  if [ "$C_OK" = 1 ] && [ -n "$N" ] && ratio_ge "$N"; then GC=$R; else C_OK=0; fi
  # Each replica against its own box's solo pins; the system attains the sum.
  DA=$(cat "$ART/solo.pd1" "$ART/d_amo_r$R.pd1" "$ART/d_amo_r$R.decode.pd1" 2>/dev/null | attained --replica) || DA=""
  DB=$(cat "$OUT/bmo/solo.pd1" "$OUT/bmo/d_bmo_r$R.pd1" "$OUT/bmo/d_bmo_r$R.decode.pd1" 2>/dev/null | attained --replica) || DB=""
  ND=""
  [ -n "$DA" ] && [ -n "$DB" ] && ND="$((${DA%/*} + ${DB%/*}))/$((${DA#*/} + ${DB#*/}))"
  if [ "$D_OK" = 1 ] && [ -n "$ND" ] && ratio_ge "$ND"; then GD=$R; else D_OK=0; fi
  echo "[i1327-amo] r=$R attain: phase=${N:-no-row} replicas=${ND:-no-row} (amo ${DA:-no-row}, bmo ${DB:-no-row})" |
    tee -a "$ART/attain.txt"
done

# the final verdict: the four bars once per rate, each against arm a's round
# at the same rate (the bin refuses two pooled rounds)
VARGS=(--ctx "$CTX" --pp-len 2048)
if [ "$GC" = "${RATES##* }" ] && [ "$GD" = "${RATES##* }" ]; then
  # Both arms hold the top rate: the grid ended too low to separate them.
  echo "[i1327-amo] G4 NOT ADJUDICATED: both arms hold the top rate $GC — raise I1327_RATES"
else
  VARGS+=(--goodput-c "$GC" --goodput-d "$GD")
fi
[ -n "$G1" ] && VARGS+=(--g1 "$G1")
if [ -s "$OUT/bmo/solo.pd1" ]; then
  VARGS+=(--solo-decode "$OUT/bmo/solo.pd1")
else
  echo "[i1327-amo] WARN: no bmo solo leg — G2 falls back to amo's TPOT, which mixes in the box difference"
fi
: > "$ART/verdict_final.txt"; : > "$ART/verdict_final.log"
for R in $RATES; do
  echo "== rate $R" >> "$ART/verdict_final.txt"
  cat "$ART/solo.pd1" "$ART/c_r$R.prefill.pd1" "$ART/c_r$R.decode.pd1" 2>> "$ART/verdict_final.log" |
    "$BIN" verdict "${VARGS[@]}" --arm-a "$ART/a_r$R.pd1" >> "$ART/verdict_final.txt" 2>> "$ART/verdict_final.log" ||
    echo "[i1327-amo] WARN: verdict at rate $R exited nonzero (logged)"
done

# ── the receipt ──
{
  echo "i1327 cell receipt $(date -u +%FT%TZ)"
  echo "sha: $(git rev-parse HEAD) (script); binary sha256 $(shasum -a 256 "$BIN" | cut -c1-16)"
  echo "key fp: $(printf '%s' "$RIIR_DIST_KEY" | cut -c1-8)"
  echo "rates: $RATES (arm d: the same trace, dealt to two replicas) horizon $HORIZON; G1 leg seed 9021 rate 1.0 horizon 1"
  [ -e "$ART/pair_wait.TIMEOUT" ] && echo "pair wait: TIMEOUT — bmo X_READY never seen (cross stages named-skipped; markers kept for rebooking)"
  [ -e "$ART/g1_cross.FAILED" ] && echo "g1_cross: FAILED rc=$(cat "$ART/g1_cross.rc" 2>/dev/null || echo '?')"
  echo "goodput_c=$GC goodput_d=$GD g1=${G1:-notrun}"
  cat "$ART/attain.txt"
  echo "--- final verdict ---"
  cat "$ART/verdict_final.txt" 2>/dev/null || true
} > "$OUT/receipt.txt"
cp -R "$ART"/. "$OUT/amo/" 2>/dev/null || { mkdir -p "$OUT/amo"; cp -R "$ART"/. "$OUT/amo/"; }
cat "$OUT/receipt.txt"
echo "I1327-CELL-DONE"
