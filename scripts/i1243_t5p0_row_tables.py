#!/usr/bin/env python3
"""i1243 T5-p0 row-level sensitivity derivation (report-only).

Repairs the i1319-class malformed headers (two transposed quote/comma pairs,
the exact byte pattern the m3 harness's read-side repair handles), verifies
the digest pins, and derives the per-row paired tables the T5 preregistration
pins its rules on:

  - pooled + median + p95 (tail support) per pair: q6-vs-q4, q6-vs-inc, q4-vs-inc
  - argmax flip census q6-vs-q4 (both fresh files carry argmax ids)
  - flip-likely proxy vs incumbent (|dnll| > 1.0 AND incumbent margin < 1.0)
  - margin + oracle-control (|nll - inc|) distributions per file
  - the |dnll| tail positions (the sensitivity concentration evidence)
"""
import json
import statistics as st
import sys

BASE = "/tmp/i1243_t5p0/"


def repair(path: str) -> dict:
    raw = open(path, "r", encoding="utf-8").read()
    # i1319 class: two transposed quote/comma pairs in the cq3-provenance header.
    fixed = raw.replace(
        'i1188_corpus.txt,"cq3_artifact"', 'i1188_corpus.txt","cq3_artifact"'
    ).replace(
        '"cq3_families":""","stride"', '"cq3_families":"","stride"'
    )
    d = json.loads(fixed)
    return d


def p95_with_support(vals):
    s = sorted(vals)
    n = len(s)
    idx = int(n * 0.95)
    idx = min(idx, n - 1)
    return s[idx], n - idx  # value, tail support


def main() -> int:
    q6 = repair(BASE + "qda_q6_stride1.json")
    q4 = repair(BASE + "qda_q4_stride1.json")
    inc = json.load(open(BASE + "incumbent_q4km_stride1.json", encoding="utf-8"))  # parses clean

    # digest pins (the deciding-read row's three pins)
    pins = {
        "qda_q6": "3b90ff74842223f1",
        "qda_q4": "eb93c04d84222390",
        "incumbent-Q4KM": "8b97d43b8422230d",
    }
    for d in (q6, q4, inc):
        want = pins[d["label"]]
        got = d["digest"]
        assert got == want, f"digest pin MISMATCH {d['label']}: {got} != {want}"
        assert d["scored"] == 2048, f"scored guard {d['label']}: {d['scored']}"
        assert d["stride"] == 1 and d["chunk"] == 512
    print("digest pins VERIFIED (3b90ff74842223f1 / eb93c04d84222390 / 8b97d43b8422230d); "
          "scored 2048/2048 all three; stride 1 chunk 512")

    r6, r4, ri = q6["rows"], q4["rows"], inc["rows"]
    assert len(r6) == len(r4) == len(ri) == 2048
    assert [x["pos"] for x in r6] == [x["pos"] for x in r4] == [x["pos"] for x in ri]

    # oracle-control per file: |nll - inc| (the f64 control rides every row)
    for label, rows in (("q6", r6), ("q4", r4), ("inc", ri)):
        ctl = [abs(x["nll"] - x["inc"]) for x in rows]
        m = max(ctl)
        print(f"oracle-control {label}: max |nll-inc| = {m:.3e}")

    def pooled(vals):
        return st.fmean(vals)

    pairs = {}
    # Convention: dX = candidate X minus its baseline, nats/pos; LOWER = better.
    # (The first derivation mislabeled this pair "q6-vs-q4" while computing
    # q4-q6 — fixed here; magnitudes unchanged, the landed cross-checks hold.)
    d64 = [a["nll"] - b["nll"] for a, b in zip(r6, r4)]   # q6 minus q4
    d6i = [b["nll"] - c["nll"] for b, c in zip(r6, ri)]   # q6 minus incumbent
    d4i = [b["nll"] - c["nll"] for b, c in zip(r4, ri)]   # q4 minus incumbent
    for name, vals in (("q6-vs-q4", d64), ("q6-vs-inc", d6i), ("q4-vs-inc", d4i)):
        av = [abs(v) for v in vals]
        p95, sup = p95_with_support(av)
        pairs[name] = {
            "mean": pooled(vals),
            "median": st.median(vals),
            "p95_abs": p95,
            "p95_tail_support": sup,
            "max_abs": max(av),
        }
        print(f"{name}: mean {pairs[name]['mean']:+.6f}  median {pairs[name]['median']:+.6f}  "
              f"p95|d| {p95:.6f} (support {sup})  max|d| {max(av):.4f}")

    # flip census q6-vs-q4 (both carry argmax)
    flips = [i for i in range(2048) if r6[i]["argmax"] != r4[i]["argmax"]]
    print(f"flips q6-vs-q4: {len(flips)}/2048 = {len(flips)/2048:.3%} at pos {flips[:20]}")

    # flip-likely proxy vs incumbent (the harness rule: |dnll|>1.0 AND inc-margin<1.0)
    for name, vals in (("q6", d6i), ("q4", d4i)):
        fp = [i for i in range(2048) if abs(vals[i]) > 1.0 and ri[i]["margin"] < 1.0]
        print(f"flip-likely proxy {name}-vs-inc: {len(fp)}/2048 at {fp[:10]}")

    # margin distributions (top-1 confidence)
    for label, rows in (("q6", r6), ("q4", r4), ("inc", ri)):
        mg = [x["margin"] for x in rows]
        below1 = sum(1 for m in mg if m < 1.0)
        p95, sup = p95_with_support(mg)
        print(f"margin {label}: median {st.median(mg):.4f}  p95 {p95:.4f} (support {sup})  "
              f"n<1.0 {below1}/2048")

    # |dnll| tail concentration: top-20 positions per pair (the sensitivity evidence)
    for name, vals in (("q6-vs-q4", d64), ("q6-vs-inc", d6i), ("q4-vs-inc", d4i)):
        top = sorted(range(2048), key=lambda i: -abs(vals[i]))[:20]
        line = ", ".join(f"{i}:{vals[i]:+.3f}" for i in top[:10])
        print(f"tail {name}: {line}")

    # corpus-position span of the tail: are tails clustered or spread?
    for name, vals in (("q6-vs-q4", d64), ("q6-vs-inc", d6i)):
        top = sorted(range(2048), key=lambda i: -abs(vals[i]))[:40]
        pos = [i for i in top]
        print(f"tail spread {name}: min {min(pos)} max {max(pos)} "
              f"(deciles {[p // 205 for p in sorted(pos)]})")

    # save the derived table for the prereg row
    out = {"pairs": pairs, "flips_q6_vs_q4": len(flips), "flip_positions": flips}
    with open(BASE + "t5p0_row_tables.json", "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("table saved -> /tmp/i1243_t5p0/t5p0_row_tables.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
