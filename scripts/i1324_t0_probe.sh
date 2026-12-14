#!/bin/bash
# i1324 T0 pre-booking probe — READ-ONLY (issue 1324, async decode lane).
#
# Locates the pieces the T0 cells (CELL-A ctx 4096/32768, CELL-B ctx 131072)
# need on bmo and prints a facts report; every section runs, a miss prints
# MISSING and the probe still completes. No builds, no git mutations here:
# the main checkout is inspected read-only, the build itself rides CELL-A's
# booking. Runs inside a rig-provisioned worktree at the booking sha, so the
# worktree's sibling layout (../katgpt-rs — riir-infer path-deps it for every
# cargo command) is also probed for the CELL-A build-posture decision.
set -u
cd "$(git rev-parse --show-toplevel 2>/dev/null || pwd)"
echo "== i1324 probe $(date -u +%FT%TZ) host=$(hostname -s) sha=$(git rev-parse --short HEAD 2>/dev/null || echo '?') =="

echo "== main checkout (read-only inspection) =="
REPO=""
for d in /Users/katopz/git/riir-infer "$HOME/git/riir-infer" "$HOME/riir-infer"; do
  if [ -e "$d/.git" ]; then REPO="$d"; break; fi
done
if [ -n "${REPO:-}" ]; then
  echo "checkout: $REPO"
  git --no-optional-locks -C "$REPO" status -sb | head -3
  git --no-pager -C "$REPO" log --oneline -1
  BIN="$REPO/target/release/flashmemory_decode_gate"
  if [ -f "$BIN" ]; then
    echo "gate binary: PRESENT ($(stat -f '%z bytes mtime=%Sm' "$BIN" 2>/dev/null || stat -c '%s bytes' "$BIN"))"
  else
    echo "gate binary: NOT BUILT in the main checkout target/"
  fi
else
  echo "checkout: NOT FOUND in the candidate paths"
fi

echo "== worktree sibling layout (CELL-A build posture) =="
if [ -d "../katgpt-rs" ]; then
  echo "../katgpt-rs PRESENT beside this worktree — a --worktree build resolves path deps"
else
  echo "../katgpt-rs ABSENT — a --worktree build will NOT resolve riir-infer's path deps; CELL-A should build in the main checkout"
fi

echo "== gguf =="
grep -n "DEFAULT_GGUF" crates/riir-infer-gpu/src/bin/flashmemory_decode_gate.rs | head -3 || echo "DEFAULT_GGUF: not found in bin source"
ls -la "$HOME"/git/riir-train/data/*Bonsai*2.5*.gguf 2>/dev/null || echo "no Bonsai-2.5 gguf under ~/git/riir-train/data/"
ls "$HOME/.cache/i1117/"*.gguf 2>/dev/null | head -3 || true
echo "BONSAI_PQ2_0_GGUF env: ${BONSAI_PQ2_0_GGUF:-<unset — bin default>}"

echo "== corpus (the 1214 lane's corpus; CELL-B needs >= 131073 tokens) =="
ls -la "$HOME/.cache/i1117/" 2>/dev/null | head -10 || echo "~/.cache/i1117/ MISSING"
ls -la "$HOME/riir-bench/i1117_128k_metal_bmo/" 2>/dev/null | head -15 || echo "~/riir-bench/i1117_128k_metal_bmo/ MISSING"
python3 -c "
import json, os
p = os.path.expanduser('~/riir-bench/i1117_128k_metal_bmo/recipe.json')
try:
    r = json.load(open(p))
    print('recipe.json keys:', sorted(r.keys()))
    for k, v in r.items():
        if isinstance(v, str) and ('corpus' in k.lower() or '/' in v):
            print(' ', k, '=', v)
except Exception as e:
    print('recipe.json:', e)
"
echo "-- corpus candidate sizes (chars; BPE ~3.5-4 chars/token) --"
find "$HOME/.cache/i1117" -maxdepth 1 -type f \( -name "*.txt" -o -name "*corpus*" \) 2>/dev/null | head -5 | while read -r f; do
  echo "$(wc -c < "$f" | tr -d ' ') chars  $f"
done
find "$HOME/riir-bench/i1117_128k_metal_bmo" -maxdepth 2 -type f \( -name "*.txt" -o -name "*corpus*" \) 2>/dev/null | head -5 | while read -r f; do
  echo "$(wc -c < "$f" | tr -d ' ') chars  $f"
done

echo "== box state (bench_preflight axes, best-effort) =="
uptime
pmset -g ps 2>/dev/null | head -2 || true
echo "== probe done =="
