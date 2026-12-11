#!/usr/bin/env python3
"""i1305 T3 value-level trace diff — per-site cosine, steps 0/1/2.

Reads the value dumps written by qwen4_parity --trace-values (amo side) and
the oracle script's --trace-values (4090 side), aligns sites, and reports
per-site cosine at each step. The first site at step 1 whose cosine collapses
(step 0 being the clean fresh-state baseline) names the accumulating module;
our attn/moe split inside that layer names the block half.
"""
import json
import math
import struct
import sys

CAP = "/tmp/qwen4-captures"


def load_dump(prefix):
    meta = json.load(open(f"{prefix}.json", encoding="utf-8"))
    raw = open(f"{prefix}.f32", "rb").read()
    vals = {}
    for site in meta["sites"]:
        off = site["offset_elems"] * 4
        n = site["n"] * 4
        if "site" in site:
            key = f"{site['site']}@{site['li']}"
        else:
            key = f"i{site['i']}@i{site['i']}"
        vals[key] = struct.unpack(f"<{site['n']}f", raw[off:off + n])
    return meta, vals


def cos(a, b):
    n = min(len(a), len(b))
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return float("nan")
    return dot / (na * nb)


def ple_i_of(mapping):
    return 2 if mapping == "A" else 4


def okey_in(orc, s, i):
    k = f"i{i}@i{i}"
    return k if k in orc[s] else None


def main():
    steps = [0, 1, 2]
    amo = {}
    orc = {}
    for s in steps:
        amo[s] = load_dump(f"{CAP}/amo_s{s}")[1]
        orc[s] = load_dump(f"{CAP}/oracle_s{s}")[1]

    # oracle module i -> our site label (norm-diff-validated mapping)
    def oracle_key(i):
        return f"i{i}@i{i}"

    rows = []
    # two candidate module orders (both sum to 45 rows):
    #   A: [E, X, PLE, block0..39, GR, L]   -> block li <-> i=3+li, PLE <-> i=2
    #   B: [E, X, block0, block1, PLE, block2..39, GR, L] -> li<2: i=2+li; li>=2: i=5+li; PLE <-> i=4
    # the clean step (0) decides: the true mapping shows high cos everywhere;
    # the wrong one phase-shifts at the PLE row.
    def block_map_a(li):
        return 3 + li

    def block_map_b(li):
        return (2 + li) if li < 2 else (5 + li)

    results = {}
    for name, bmap, ple_i in (("A", block_map_a, 2), ("B", block_map_b, 4)):
        table = []
        for li in range(40):
            oi = bmap(li)
            okey = oracle_key(oi)
            akey = f"moe@{li}"
            cs = {}
            for s in steps:
                if okey in orc[s] and akey in amo[s]:
                    cs[s] = cos(amo[s][akey], orc[s][okey])
            table.append((li, oi, cs))
        ple_cs = {}
        ple_akey = "ple@1"
        for s in steps:
            okey = oracle_key(ple_i)
            if okey in orc[s] and ple_akey in amo[s]:
                ple_cs[s] = cos(amo[s][ple_akey], orc[s][okey])
        c0s = [cs[0] for _, _, cs in table if 0 in cs]
        results[name] = (table, ple_cs, sum(c0s) / max(1, len(c0s)), min(c0s) if c0s else float("nan"))

    best = max(results, key=lambda k: results[k][2])
    print(f"mapping verdict: A mean cos@0 = {results['A'][2]:.4f} (min {results['A'][3]:.4f})   "
          f"B mean cos@0 = {results['B'][2]:.4f} (min {results['B'][3]:.4f})  -> using {best}\n")
    table, ple_cs, _, _ = results[best]
    print(f"{'site':<16} {'cos@0':>8} {'cos@1':>8} {'cos@2':>8}   note")
    first = None
    for label, i, cs in [("ple@1", ple_i_of(best), ple_cs)] + [(f"postblock@li{li}", oi, cs) for li, oi, cs in table]:
        c0, c1, c2 = cs.get(0), cs.get(1), cs.get(2)
        note = ""
        if c1 is not None and c0 is not None and c0 > 0.99 and c1 < 0.98:
            note = "  <-- COLLAPSED at step1"
            if first is None:
                first = (label, i)
        f0 = f"{c0:8.4f}" if c0 is not None else "     n/a"
        f1 = f"{c1:8.4f}" if c1 is not None else "     n/a"
        f2 = f"{c2:8.4f}" if c2 is not None else "     n/a"
        print(f"{label:<16} {f0} {f1} {f2}{note}")

    # embed / final / lm_head rows (mapping-independent)
    for label, okey, akey in (("embed(expanded)", oracle_key(1), "embed@0"),
                              ("final(collapsed)", oracle_key(43), "final@0")):
        cs = {}
        for s in steps:
            if okey in orc[s] and akey in amo[s]:
                cs[s] = cos(amo[s][akey], orc[s][okey])
        print(f"{label:<16} {cs.get(0, float('nan')):8.4f} {cs.get(1, float('nan')):8.4f} {cs.get(2, float('nan')):8.4f}")

    if first:
        label, i = first
        print(f"\nFIRST COLLAPSED SITE: {label} (oracle module i={i})")
        m = best
        li = next((l for l, oi, _ in table if oi == i), None)
        if li is not None:
            print(f"our-side split at li={li} (mapping {m}):")
            for half in ("attn", "moe"):
                key = f"{half}@{li}"
                cs = {}
                for s in steps:
                    if key in amo[s] and okey_in(orc, s, i):
                        cs[s] = cos(amo[s][key], orc[s][okey_in(orc, s, i)])
                print(f"  {key}: cos@0={cs.get(0, float('nan')):.4f} cos@1={cs.get(1, float('nan')):.4f} cos@2={cs.get(2, float('nan')):.4f}")
    else:
        print("\nno single-site collapse — divergence distributed; report covers all sites")


if __name__ == "__main__":
    sys.exit(main())
