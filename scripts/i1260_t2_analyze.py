#!/usr/bin/env python3
"""riir-infer Issue 1260 T2.3 - the paired analysis of the looped-adapter cell.

Reads the harness rows (`rows.jsonl`, qwen38_looped_t2) and the clippy
verdicts (`clippy_scores.jsonl`, riir-train example i1260_t2_clippy_score)
from one state dir and applies the T2 PRE-REGISTRATION verbatim
(.issues/1260_loop_adapter_consumer_lane.md):

- correctness: quest = the harness's exact-integer `correct`; clippy = the
  RLVR verdict `pass`. An item `unscoreable` in ANY arm is dropped from
  EVERY arm (paired); an item missing from either arm of a pair is dropped
  from that pair only, and the drop counts are printed.
- PRIMARY GATE, per adapter arm cT vs a: quality non-inferiority - the
  one-sided paired bootstrap LB95 (5th percentile, 10 000 resamples, seed
  1260) of the accuracy delta >= -2.0 pp - AND a time-to-answer win - the
  paired bootstrap UB95 of the per-item wall delta (cT - a) < 0.
- FALSIFIER reads: cT fails non-inferiority -> the adapter's quality claim
  does not transfer; cT ~ bT (the cT - bT accuracy CI covers 0 AND bT is
  itself non-inferior) -> the TRAINED adapter adds nothing over the
  modelless damped control.

Usage: python3 scripts/i1260_t2_analyze.py <state-dir> [--json]
Exit 0 always (a report); the verdict is the printed VERDICT line.
"""

import json
import random
import sys
from pathlib import Path

DELTA_PP = 2.0
RESAMPLES = 10_000
SEED = 1260


def read_jsonl(path):
    if not path.exists():
        return []
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def load(state_dir):
    rows = read_jsonl(state_dir / "rows.jsonl")
    clippy = {
        (v["arm"], v["id"]): v["verdict"]
        for v in read_jsonl(state_dir / "clippy_scores.jsonl")
    }
    by_arm = {}
    unscoreable = set()
    unverified = 0
    for r in rows:
        arm, item = r["arm"], r["id"]
        if r.get("kind") == "clippy":
            verdict = clippy.get((arm, item))
            if verdict is None:
                unverified += 1
                continue
            if verdict == "unscoreable":
                unscoreable.add(item)
                continue
            ok = verdict == "pass"
        else:
            ok = bool(r.get("correct"))
        by_arm.setdefault(arm, {})[item] = (
            1.0 if ok else 0.0,
            float(r.get("wall_ms") or 0.0),
            int(r.get("gen_tokens") or 0),
        )
    for arm in by_arm.values():
        for item in unscoreable:
            arm.pop(item, None)
    return by_arm, len(unscoreable), unverified


def percentile(sorted_vals, q):
    # Nearest-rank on a SORTED list; q in [0, 1]. Tail support is printed
    # beside every bound (the percentile-index law).
    idx = min(len(sorted_vals) - 1, max(0, int(q * len(sorted_vals))))
    return sorted_vals[idx]


def paired(by_arm, x, y, field):
    """Per-item deltas x - y over the items both arms carry."""
    common = sorted(set(by_arm[x]) & set(by_arm[y]))
    deltas = [by_arm[x][i][field] - by_arm[y][i][field] for i in common]
    return deltas, len(set(by_arm[x]) ^ set(by_arm[y]))


def bootstrap(deltas, rng):
    n = len(deltas)
    means = []
    for _ in range(RESAMPLES):
        s = 0.0
        for _ in range(n):
            s += deltas[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return means


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return
    state_dir = Path(sys.argv[1]).expanduser()
    as_json = "--json" in sys.argv
    by_arm, n_unscoreable, n_unverified = load(state_dir)
    report = {"state_dir": str(state_dir), "unscoreable_items": n_unscoreable,
              "unverified_clippy_rows": n_unverified, "arms": {}, "gates": {}}
    for arm, items in sorted(by_arm.items()):
        n = len(items)
        report["arms"][arm] = {
            "n": n,
            "accuracy_pct": 100.0 * sum(v[0] for v in items.values()) / max(n, 1),
            "mean_wall_ms": sum(v[1] for v in items.values()) / max(n, 1),
            "mean_gen_tokens": sum(v[2] for v in items.values()) / max(n, 1),
        }
    rng = random.Random(SEED)
    verdicts = []
    for arm in sorted(a for a in by_arm if a.startswith("c")):
        t = arm[1:]
        if "a" not in by_arm:
            continue
        acc, dropped = paired(by_arm, arm, "a", 0)
        wall, _ = paired(by_arm, arm, "a", 1)
        if not acc:
            continue
        acc_means = bootstrap(acc, rng)
        wall_means = bootstrap(wall, rng)
        lb_pp = 100.0 * percentile(acc_means, 0.05)
        wall_ub = percentile(wall_means, 0.95)
        tail = RESAMPLES - int(0.95 * RESAMPLES)
        ni = lb_pp >= -DELTA_PP
        faster = wall_ub < 0.0
        gate = {"n_paired": len(acc), "dropped_unpaired": dropped,
                "acc_delta_pp": 100.0 * sum(acc) / len(acc), "acc_lb95_pp": lb_pp,
                "wall_delta_ms": sum(wall) / len(wall), "wall_ub95_ms": wall_ub,
                "tail_support": tail, "non_inferior": ni, "faster": faster}
        b = "b" + t
        if b in by_arm:
            cb, _ = paired(by_arm, arm, b, 0)
            ba, _ = paired(by_arm, b, "a", 0)
            if cb and ba:
                cb_means = bootstrap(cb, rng)
                ba_means = bootstrap(ba, rng)
                cb_lo, cb_hi = percentile(cb_means, 0.025), percentile(cb_means, 0.975)
                b_ni = 100.0 * percentile(ba_means, 0.05) >= -DELTA_PP
                gate["c_minus_b_ci95_pp"] = [100.0 * cb_lo, 100.0 * cb_hi]
                gate["damped_non_inferior"] = b_ni
                gate["adapter_adds_nothing"] = cb_lo <= 0.0 <= cb_hi and b_ni
        report["gates"][arm] = gate
        verdicts.append("%s:%s" % (arm, "PASS" if (ni and faster) else
                                   ("FAIL-quality" if not ni else "FAIL-time")))
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print("[i1260-t2] state %s | unscoreable items dropped %d | unverified clippy rows %d"
              % (state_dir, n_unscoreable, n_unverified))
        for arm, s in report["arms"].items():
            print("  arm %-3s n %3d  acc %5.1f%%  wall %8.0f ms  gen %6.0f tok"
                  % (arm, s["n"], s["accuracy_pct"], s["mean_wall_ms"], s["mean_gen_tokens"]))
        for arm, g in report["gates"].items():
            print("  gate %s vs a: n %d  dacc %+.2f pp  LB95 %+.2f pp (>= -%.1f: %s)  "
                  "dwall %+.0f ms  UB95 %+.0f ms (faster: %s)  tail %d"
                  % (arm, g["n_paired"], g["acc_delta_pp"], g["acc_lb95_pp"], DELTA_PP,
                     g["non_inferior"], g["wall_delta_ms"], g["wall_ub95_ms"], g["faster"],
                     g["tail_support"]))
            if "c_minus_b_ci95_pp" in g:
                lo, hi = g["c_minus_b_ci95_pp"]
                print("       %s - b: CI95 [%+.2f, %+.2f] pp  damped NI %s  adapter adds nothing: %s"
                      % (arm, lo, hi, g["damped_non_inferior"], g["adapter_adds_nothing"]))
    print("VERDICT %s" % (" ".join(verdicts) if verdicts else "INCOMPLETE (no paired cT/a rows yet)"))


if __name__ == "__main__":
    main()
