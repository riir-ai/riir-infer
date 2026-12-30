"""i1392 G1c standing-read scorer (committed verdict 2aa35077 round 2 bars).

Reads a cell-5 gate_manifest.jsonl (stems `g-s{seed:x}-{tag}-{fx}`, rows
{ok, frames?}) and adjudicates:

  Bar 1 — the 90% CI of the paired NE/CPU geometric-mean duration ratio,
          bootstrapped BY FIXTURE (each fixture contributes its four seed
          pair ratios; bootstrap seed 1392, 10k resamples, percentile CI),
          must sit within [0.90, 1.10].
  Bar 2 — at most 3/96 NE guard trips (each trip is also a garble at G1b).

Pairs only ok/ok rows; a refusal on either arm drops that pair and is
reported (never folded into a ratio). CPU trips are reported, informational.

Usage: python3 scripts/moss_g1c_score.py GATE_MANIFEST_JSONL
"""
import json
import math
import random
import sys

BAR_CI = (0.90, 1.10)
BAR_TRIPS = 3
BOOTSTRAP_SEED = 1392
RESAMPLES = 10_000


def main(path):
    rows = [json.loads(l) for l in open(path)]
    pairs = {}
    ne_trips = 0
    cpu_trips = 0
    dropped = []
    for r in rows:
        stem = r["stem"]  # g-s{seed:x}-{tag}-{fx}
        body = stem[len("g-s"):].split("-")
        seed_hex, tag, fx = body[0], body[1], int(body[2])
        if not r["ok"]:
            err = r.get("error", "")
            if "guard cap" in err:
                if tag == "ne":
                    ne_trips += 1
                else:
                    cpu_trips += 1
            dropped.append((stem, err))
            continue
        pairs.setdefault((seed_hex, fx), {})[tag] = r["frames"]
    ratios_by_fixture = {}
    all_ratios = []
    for (seed_hex, fx), arms in sorted(pairs.items()):
        if "ne" not in arms or "cpu" not in arms:
            dropped.append((f"s{seed_hex}-fx{fx}", "half-paired"))
            continue
        ratio = arms["ne"] / arms["cpu"]
        ratios_by_fixture.setdefault(fx, []).append(ratio)
        all_ratios.append(ratio)
    fixtures = sorted(ratios_by_fixture)
    geo = math.exp(sum(math.log(x) for x in all_ratios) / len(all_ratios))
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(RESAMPLES):
        draw = [x for f in (rng.choice(fixtures) for _ in fixtures) for x in ratios_by_fixture[f]]
        means.append(math.exp(sum(math.log(x) for x in draw) / len(draw)))
    means.sort()
    lo = means[int(0.05 * len(means))]
    hi = means[min(len(means) - 1, int(0.95 * len(means)))]
    n_pairs = len(all_ratios)
    print(f"pairs={n_pairs} fixtures={len(fixtures)} (4 seeds each)")
    print(f"geo-mean paired NE/CPU duration ratio = {geo:.4f}")
    print(f"90% CI (bootstrap by fixture, seed {BOOTSTRAP_SEED}, {RESAMPLES} resamples) = [{lo:.4f}, {hi:.4f}]")
    print(f"NE guard trips = {ne_trips}/96 (bar <= {BAR_TRIPS}); CPU guard trips = {cpu_trips}")
    if dropped:
        print(f"dropped pairs ({len(dropped)}):")
        for stem, err in dropped:
            print(f"  {stem}: {err}")
    bar1 = BAR_CI[0] <= lo and hi <= BAR_CI[1]
    bar2 = ne_trips <= BAR_TRIPS
    verdict = "PASS" if bar1 and bar2 else "FAIL"
    print(f"G1c bar 1 (ratio CI within {BAR_CI}): {'PASS' if bar1 else 'FAIL'}")
    print(f"G1c bar 2 (<= {BAR_TRIPS} NE trips): {'PASS' if bar2 else 'FAIL'}")
    print(f"G1c standing read: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
