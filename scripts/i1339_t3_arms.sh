#!/usr/bin/env bash
# i1339 T3 — the 5-arm selector adjudication runner (the SCoL modelless consolidation PoC).
#
# Pre-registration (T3.2) is FIXED HERE, BEFORE any run — an edit to the bars
# after numbers exist is a retune, refused by the lane's own issue text.
#
# Arms (all parameterizations of the LANDED closed_form_write_cell CLI — no
# new Rust; k = 4 everywhere, the selector's k):
#   authored  — flag-off: the cell's own default mid-model window
#               (n_layer/2-2 .. +2 = [10,11,12,13] at 24 layers) — the
#               plan-637 authored battle-band incumbent.
#   lastk     — --layers 20,21,22,23  (the paper's fixed late-layer baseline, last-4)
#   randomk   — --layers 0,8,18,21    (SplitMix64 seed 1339, 4-of-24 distinct,
#               draw order 18,0,8,21 — the seeded control; pre-registered HERE)
#   fisher    — --select-sites 4 --select-arm fisher   (PRIMARY arm)
#   wanda     — --select-sites 4 --select-arm wanda    (Arm B control)
# plus fisher-det: a second fisher invocation — the determinism check
# (timing-stripped stdout byte-identity + envelope digest equality).
#
# Bars (T3.2, verbatim from .issues/1339 §Phase 3):
#   NI     — non-inferiority vs authored: acquisition ≥ authored − 0.05 AND
#            retention fractional ≥ authored − 0.01.
#   STRICT — fisher beats lastk on acquisition by ≥ 0.10 nats/fact with a
#            paired 95% CI (t(4) = 2.776) excluding zero; non-inferiority
#            alone earns nothing.
#   CTRL   — randomk must LOSE to both lastk and fisher on acquisition.
#   TIES   — recorded honestly ("removes authoring", never a gain claim).
# Acquisition metric (pinned): acquisition(f_i) = mean of the phase-C
# armed-vs-baseline Δlogprob over the fact's heldout[f_i] probes; arm
# acquisition = mean over the 5 facts. Retention metric: the phase-D2
# ledger's fractional value. Protect readout (reported, not gated): mean |Δ|
# over the control# probes.
#
# Corpus gate (pre-flight): one --phase-a-only pass; every fact's heldout +
# heldpara probes must read baseline=miss (a base-known fact = no battle =
# invalid corpus, refuse loud).
#
# Environment:
#   GGUF   (default /Users/katopz/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf)
#   REPO   (default: this script's parent dir)
#   FACTS  (default: $REPO/examples/i1339_t3_facts.json)
#   OUT    (default /Users/kat/i1339-t3 — durable, never /tmp)
#   TARGET (default $OUT/target — the isolated CARGO_TARGET_DIR)
#   PAR    (default 3 — concurrent arms; each arm ≈ single-thread SVD + ~4 GB)
#   ARMS   (default "fisher fisher-det wanda authored lastk randomk"; a subset
#           re-run resumes — a completed arm (PASS marker) skips)
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
# box-relative defaults: the checkpoint and the OUT dir follow $HOME (m3=kat, amo/bmo=katopz)
GGUF=""
for c in "$HOME/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf" /Users/kat/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf /Users/katopz/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf; do
  if [ -f "$c" ]; then GGUF=$c; break; fi
done
GGUF=${GGUF:-$HOME/git/riir-train/data/Qwen3.5-0.8B-Base-Q8_0.gguf}
FACTS=${FACTS:-$REPO/examples/i1339_t3_facts.json}
OUT=${OUT:-$HOME/i1339-t3}
TARGET=${TARGET:-$OUT/target}
# PAR=2: one arm process peaked ~20 GB RSS in the preflight (f32 weights +
# vocab + GDN states + scratch); 2 × 20 GB fits every box's free memory, 3 does not.
PAR=${PAR:-2}
ARMS=${ARMS:-"fisher fisher-det wanda authored lastk randomk"}
EXE=$TARGET/release/examples/closed_form_write_cell

mkdir -p "$OUT"
echo "i1339-t3 runner: repo=$REPO out=$OUT par=$PAR arms=[$ARMS]"

[ -f "$GGUF" ] || { echo "REFUSE: GGUF missing: $GGUF"; exit 2; }
[ -f "$FACTS" ] || { echo "REFUSE: facts missing: $FACTS"; exit 2; }
python3 - "$FACTS" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1]))
assert len(doc["facts"]) == 5, f"want 5 facts, got {len(doc['facts'])}"
for i, f in enumerate(doc["facts"]):
    for k in ("train_asks", "heldout_asks", "heldout_para_asks", "contrast_asks"):
        assert f[k], f"fact {i} missing {k}"
print("facts json: 5 facts, probe families present — OK")
PY

if [ ! -x "$EXE" ]; then
  echo "building the cell (release, closed_form_write) → $TARGET"
  CARGO_TARGET_DIR="$TARGET" cargo build --release --manifest-path "$REPO/Cargo.toml" \
    --features closed_form_write --example closed_form_write_cell
fi

# ── corpus pre-flight: phase-A-only pass (minutes; no construct) ──
if [ ! -f "$OUT/preflight.log" ]; then
  echo "preflight: phase-A-only corpus validation"
  "$EXE" --gguf "$GGUF" --facts "$FACTS" --out "$OUT/preflight" --phase-a-only \
    > "$OUT/preflight.log" 2>&1 || { echo "REFUSE: preflight cell failed"; tail -20 "$OUT/preflight.log"; exit 2; }
fi
BAD=$(grep -E '^# recall\[(heldout|heldpara)\[f[0-9]\]' "$OUT/preflight.log" | grep -c 'baseline=hit' || true)
if [ "$BAD" != "0" ]; then
  echo "REFUSE: corpus invalid — $BAD baseline-known probe(s); the base already answers a fact (no battle)"
  grep -E '^# recall\[' "$OUT/preflight.log" | head -10
  exit 2
fi
echo "preflight: all heldout/heldpara probes baseline=miss — battles exist"

# ── the arms ──
arm_flags() {
  case $1 in
    authored)          return 0 ;;                       # flag-off posture
    lastk)             printf '%s' "--layers 20,21,22,23" ;;
    randomk)           printf '%s' "--layers 0,8,18,21" ;;
    fisher|fisher-det) printf '%s' "--select-sites 4 --select-arm fisher" ;;
    wanda)             printf '%s' "--select-sites 4 --select-arm wanda" ;;
    *) echo "REFUSE: unknown arm $1" >&2; return 2 ;;
  esac
}

launch_arm() {  # launch_arm <name> [flags...] — background, resumable via PASS marker
  local name=$1; shift
  if grep -q '^# ==== RESULT: PASS' "$OUT/$name.log" 2>/dev/null; then
    echo "arm $name: already PASS — skip"
    return 0
  fi
  (
    "$EXE" --gguf "$GGUF" --facts "$FACTS" --out "$OUT/$name" "$@" \
      > "$OUT/$name.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && grep -q '^# ==== RESULT: PASS' "$OUT/$name.log"; then
      echo "arm $name: PASS $(date -u +%H:%M:%SZ)"
    else
      echo "ARM FAILED: $name rc=$rc — see $OUT/$name.log"
      touch "$OUT/$name.FAILED"
    fi
  ) &
}

# waves of $PAR, each wave fully drained before the next (conservative;
# each arm is a single-threaded ~2.8 h cell)
WAVE=()
for arm in $ARMS; do
  flags=$(arm_flags "$arm")
  if [ -n "$flags" ]; then
    # shellcheck disable=SC2086
    launch_arm "$arm" $flags
  else
    launch_arm "$arm"
  fi
  WAVE+=("$arm")
  if [ "${#WAVE[@]}" -ge "$PAR" ]; then
    echo "wave [${WAVE[*]}] draining…"
    wait
    WAVE=()
  fi
done
[ "${#WAVE[@]}" -gt 0 ] && { echo "wave [${WAVE[*]}] draining…"; wait; }

FAILED=$(ls "$OUT"/*.FAILED 2>/dev/null | wc -l | tr -d ' ')
if [ "$FAILED" != "0" ]; then
  echo "REFUSE: $FAILED arm(s) FAILED — no adjudication over a failed arm"
  ls "$OUT"/*.FAILED
  exit 1
fi

# ── determinism: fisher vs fisher-det (timing-stripped stdout + envelope digest) ──
if grep -q '^# ==== RESULT: PASS' "$OUT/fisher.log" 2>/dev/null \
   && grep -q '^# ==== RESULT: PASS' "$OUT/fisher-det.log" 2>/dev/null; then
  strip_timings() { grep -vE '(^# [0-9.]+s$|in [0-9.]+s$)' "$1"; }
  DIGESTS_EQUAL=$(python3 -c "
import json
a = json.load(open('$OUT/fisher/manifest.json'))
b = json.load(open('$OUT/fisher-det/manifest.json'))
print(int(a['envelope_digest_hex'] == b['envelope_digest_hex']))
")
  if diff <(strip_timings "$OUT/fisher.log") <(strip_timings "$OUT/fisher-det.log") > "$OUT/determinism.diff" 2>&1 \
     && [ "$DIGESTS_EQUAL" = "1" ]; then
    echo "DETERMINISM: timing-stripped stdout byte-identical + envelope digests equal — PASS"
    DET=PASS
  else
    echo "DETERMINISM: FAILED — see $OUT/determinism.diff (digests_equal=$DIGESTS_EQUAL)"
    DET=FAIL
  fi
else
  echo "DETERMINISM: UNSEEN — one of the fisher arms is missing"
  DET=UNSEEN
fi

# ── the pre-registered adjudication (T3.2 bars) ──
python3 - "$OUT" "$DET" <<'PY'
import json, math, re, sys, pathlib
out = pathlib.Path(sys.argv[1])
det = sys.argv[2]
names = ["authored", "lastk", "randomk", "fisher", "wanda"]

def parse(name):
    log = (out / f"{name}.log").read_text()
    per_fact = {}
    for m in re.finditer(
        r"# heldout\[f(\d+)\]#\d+\s+logprob [+-][\d.]+ → [+-][\d.]+ \(Δ ([+-][\d.]+)\)", log
    ):
        per_fact.setdefault(int(m.group(1)), []).append(float(m.group(2)))
    acq_fact = {i: sum(v) / len(v) for i, v in per_fact.items()}
    acq_mean = sum(acq_fact.values()) / len(acq_fact) if acq_fact else None
    m = re.search(r"# ledger: raw_final_retention=(\S+) fractional=(\S+)", log)
    frac = None
    if m and m.group(2).startswith("Some("):
        frac = float(m.group(2)[len("Some("):-1])
    gained = len(re.findall(
        r"# recall\[heldout\[f\d+\]#\d+\] baseline=\S+\(\S+\) armed=hit\(\S+\) Δgained", log))
    prot = [abs(float(x)) for x in re.findall(
        r"# control#\d+\s+logprob [+-][\d.]+ → [+-][\d.]+ \(Δ ([+-][\d.]+)\)", log)]
    return {
        "acq_mean": acq_mean, "acq_fact": acq_fact, "frac": frac, "gained": gained,
        "protect": sum(prot) / len(prot) if prot else None,
    }

A = {n: parse(n) for n in names}
rows = ["arm        acquisition(nats/probe; mean per-fact heldout Δ)  frac-retention  recall-gained  protect-mean|Δ|"]
for n in names:
    a = A[n]
    rows.append(f"{n:10} {a['acq_mean']!s:>24}  {a['frac']!s:>15}  {a['gained']:>13}  {a['protect']!s:>16}")
rows.append(f"determinism(fisher vs fisher-det): {det}")

verdict = []
for n in names:
    if n == "authored":
        continue
    acq_ok = (A[n]["acq_mean"] is not None and A["authored"]["acq_mean"] is not None
              and A[n]["acq_mean"] >= A["authored"]["acq_mean"] - 0.05)
    fr_ok = (A[n]["frac"] is not None and A["authored"]["frac"] is not None
             and A[n]["frac"] >= A["authored"]["frac"] - 0.01)
    verdict.append(f"NI[{n}] vs authored: acquisition {'PASS' if acq_ok else 'FAIL'}"
                   f" retention-fractional {'PASS' if fr_ok else 'FAIL'}")

paired = [A["fisher"]["acq_fact"][i] - A["lastk"]["acq_fact"][i]
          for i in sorted(A["fisher"]["acq_fact"])]
mean = sum(paired) / len(paired)
sd = math.sqrt(sum((x - mean) ** 2 for x in paired) / (len(paired) - 1)) if len(paired) > 1 else 0.0
half = 2.776 * sd / math.sqrt(len(paired)) if paired else 0.0  # t(4), two-sided 95%
gap = A["fisher"]["acq_mean"] - A["lastk"]["acq_mean"]
strict = gap >= 0.10 and (mean - half) > 0
verdict.append(f"STRICT[fisher vs lastk]: gap={gap:+.4f} mean={mean:+.4f}"
               f" CI95=[{mean - half:+.4f},{mean + half:+.4f}] → {'PASS' if strict else 'FAIL'}")

ctrl = (A["randomk"]["acq_mean"] < A["lastk"]["acq_mean"]
        and A["randomk"]["acq_mean"] < A["fisher"]["acq_mean"])
verdict.append(f"CTRL[randomk loses to lastk+fisher]: {'PASS' if ctrl else 'FAIL'}")

report = "\n".join(rows) + "\n\n" + "\n".join(verdict) + "\n"
print(report)
(out / "adjudication_raw.txt").write_text(report + "\n")
PY

echo "runner complete — adjudication at $OUT/adjudication_raw.txt (T3.4's verdict record lands from this in the morning session)"
