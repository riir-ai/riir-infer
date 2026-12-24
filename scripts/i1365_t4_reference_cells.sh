#!/usr/bin/env bash
# i1365 T4 — opponent-side reference cells, NON-SCORING (never a league row).
# llama-bench decode/prefill for the two Puli GGUF quant classes:
#   dense  Q4_K_M (Puli 1.5, 19.25 GB)  on stock llama.cpp (tag b13685, Metal)
#   ternary PULI_T1 (v1, 7.50 GB)        on the aliuider fork (HEAD recorded at clone)
# Issue: .issues/1367_i1365_t4_puli_reference_cells.md (child of 1365 T4).
# Long-runs law: durable $WORK (never /tmp); downloads resume with -C -.
# bmo rig jobs run with HOME=/Users/kat (not the ssh user's home) — no ~, no
# $HOME anywhere; every path below is absolute.
set -uo pipefail

WORK="/Users/katopz/i1365-t4"
THREADS=8
STOCK_TAG="b13685"
STOCK_REPO="https://github.com/ggml-org/llama.cpp"
FORK_REPO="https://github.com/aliuider/llama.cpp"
DENSE_URL="https://huggingface.co/paulccg/Loyal-Puli-1.5-30B-GGUF/resolve/main/Loyal-Puli-1.5-30B-Q4_K_M.gguf"
TERNARY_URL="https://huggingface.co/aliuider/Loyal-Puli-30B-GGUF/resolve/main/Loyal-Puli-30B-PULI_T1.gguf"

log() { printf '[i1365-t4 %s] %s\n' "$(date -u +%H:%M:%S)" "$*"; }
die() { log "FATAL: $*"; exit 1; }

mkdir -p "$WORK/logs" "$WORK/models"
cd "$WORK" || die "cannot cd $WORK"

# ── Stage 0: box state + gates (the Issue-021 law: box state beside every number) ──
{
  echo "== box state (start) $(date -u +%FT%TZ) =="
  echo "host: $(hostname)  uptime: $(uptime)"
  echo "load: $(sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg)"
  echo "mem:  $(sysctl -n hw.memsize 2>/dev/null || free -h | head -2)"
  echo "power: $(pmset -g batt 2>/dev/null || echo 'n/a')"
  echo "powermode: $(pmset powermode 2>/dev/null || echo 'n/a')"
} | tee logs/box_state.txt

FREE_GB=$(df -g "$WORK" | awk 'NR==2 {print $4}')
log "disk free at $WORK: ${FREE_GB} GB"
[ "$FREE_GB" -ge 45 ] || die "disk gate: ${FREE_GB} GB free < 45 GB"
AC=$(pmset -g batt 2>/dev/null | grep -c 'AC Power' || true)
if [ -n "${AC}" ] && [ "$AC" -eq 0 ]; then log "WARN: not on AC (battery posture) — numbers disclosed as battery-posture"; fi

# ── Stage 1: downloads (resume-able, durable) ──
fetch() { # fetch <url> <out>
  local url="$1" out="$2"
  if [ -f "$out" ] && [ -f "$out.done" ]; then log "skip $out (done marker)"; return 0; fi
  log "downloading $out"
  for attempt in 1 2 3 4 5; do
    if curl -L -C - --retry 3 --retry-delay 5 -o "$out.part" "$url" >>"logs/fetch_$(basename "$out").log" 2>&1; then
      mv "$out.part" "$out"; date -u +%FT%TZ > "$out.done"; return 0
    fi
    log "download attempt $attempt failed; retrying in 20s (resumable)"
    sleep 20
  done
  die "download failed after retries: $out"
}
fetch "$DENSE_URL"   models/Loyal-Puli-1.5-30B-Q4_K_M.gguf
fetch "$TERNARY_URL" models/Loyal-Puli-30B-PULI_T1.gguf
{
  echo "== artifact digests $(date -u +%FT%TZ) =="
  command -v shasum >/dev/null && shasum -a 256 models/*.gguf || sha256sum models/*.gguf
  command -v b3sum >/dev/null && b3sum models/*.gguf || true
} | tee logs/artifact_digests.txt

# ── Stage 2: stock llama.cpp at b13685, Metal ──
if [ ! -x stock/build/bin/llama-bench ]; then
  [ -d stock ] || git clone --depth 1 --branch "$STOCK_TAG" "$STOCK_REPO" stock >>logs/clone_stock.log 2>&1 \
    || die "stock clone failed (tag $STOCK_TAG)"
  STOCK_SHA=$(git -C stock rev-parse HEAD) || die "stock rev-parse failed"
  echo "stock llama.cpp $STOCK_TAG = $STOCK_SHA" | tee -a logs/build_stock.log
  cmake -S stock -B stock/build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release >>logs/build_stock.log 2>&1 \
    || die "stock cmake failed"
  cmake --build stock/build --config Release -j "$THREADS" >>logs/build_stock.log 2>&1 \
    || die "stock build failed"
fi
STOCK_SHA=$(git -C stock rev-parse HEAD)
STOCK_BENCH=stock/build/bin/llama-bench
[ -x "$STOCK_BENCH" ] || die "stock llama-bench missing"
grep -m1 -i 'version: .*' logs/build_stock.log >>logs/versions.txt 2>/dev/null || true
echo "stock: tag=$STOCK_TAG sha=$STOCK_SHA metal=ON" >> logs/versions.txt

# Metal-carry verification: boot the dense GGUF, require a Metal device line.
log "verifying stock Metal carry for muse_glimmer_text"
"$STOCK_BENCH/../llama-cli" -m models/Loyal-Puli-1.5-30B-Q4_K_M.gguf -p "hello" -n 1 -t "$THREADS" \
  > logs/metal_carry_check.log 2>&1 || die "llama-cli boot failed (see logs/metal_carry_check.log)"
if grep -qi 'metal' logs/metal_carry_check.log && grep -qiE 'Metal|GGML_METAL' logs/metal_carry_check.log; then
  log "Metal carry: FOUND (grep hit in boot log)"
else
  log "WARN: no Metal mention in boot log — inspect logs/metal_carry_check.log; cells will disclose backend honestly"
fi

# ── Stage 3: the fork (PULI_T1 support), HEAD recorded at clone ──
if [ ! -x fork/build/bin/llama-bench ]; then
  [ -d fork ] || git clone "$FORK_REPO" fork >>logs/clone_fork.log 2>&1 || die "fork clone failed"
  FORK_SHA=$(git -C fork rev-parse HEAD) || die "fork rev-parse failed"
  echo "fork: $(git -C fork log -1 --format='%h %cs %s' 2>/dev/null | head -c 200)" >> logs/versions.txt
  cmake -S fork -B fork/build -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release >>logs/build_fork.log 2>&1 \
    || { log "fork Metal cmake failed — retrying CPU-only"; cmake -S fork -B fork/build -DGGML_METAL=OFF -DCMAKE_BUILD_TYPE=Release >>logs/build_fork.log 2>&1 || die "fork cmake failed both postures"; }
  cmake --build fork/build --config Release -j "$THREADS" >>logs/build_fork.log 2>&1 || die "fork build failed"
fi
FORK_BENCH=fork/build/bin/llama-bench
[ -x "$FORK_BENCH" ] || die "fork llama-bench missing"

# ── Stage 4: the matrix ──
RESULTS="$WORK/results.md"
: > "$RESULTS"
echo "# i1365 T4 reference cells — llama-bench (opponent-side, NON-SCORING)" >> "$RESULTS"
echo "run: $(date -u +%FT%TZ) · stock tag=$STOCK_TAG sha=$STOCK_SHA (Metal) · fork sha=$(git -C fork rev-parse HEAD 2>/dev/null || echo '?')" >> "$RESULTS"
echo "threads=$THREADS · llama-bench defaults otherwise (disclosed per-build)" >> "$RESULTS"
echo >> "$RESULTS"
echo "## dense Q4_K_M (Puli 1.5) — stock llama.cpp b13685 + Metal" >> "$RESULTS"
"$STOCK_BENCH" -m models/Loyal-Puli-1.5-30B-Q4_K_M.gguf -p 512,2048 -n 128 -t "$THREADS" -r 3 2>&1 | tee -a logs/bench_dense.log >> "$RESULTS" || die "dense bench failed"
echo >> "$RESULTS"
echo "## ternary PULI_T1 (v1) — aliuider fork" >> "$RESULTS"
"$FORK_BENCH" -m models/Loyal-Puli-30B-PULI_T1.gguf -p 512,2048 -n 128 -t "$THREADS" -r 3 2>&1 | tee -a logs/bench_ternary.log >> "$RESULTS" || die "ternary bench failed"
echo >> "$RESULTS"
{
  echo "== box state (end) $(date -u +%FT%TZ) =="
  echo "load: $(sysctl -n vm.loadavg 2>/dev/null || cat /proc/loadavg)"
} >> logs/box_state.txt
cp logs/box_state.txt "$WORK/box_state_final.txt" 2>/dev/null || true

log "COMPLETE — results at $RESULTS"
cat "$RESULTS"
