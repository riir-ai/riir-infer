#!/usr/bin/env python3
"""i1305 T3 trace-pair diff (issue 1305, bench 1322 attribution lane).

Aligns the amo per-site trace (`site`,`li`) against the oracle per-module
trace (`i`) at steps 1/2/3 and reports the first divergent site — the
recurrence-accumulation attribution read.

oracle row map (45 rows = module order):
  i=0 Embedding(2048) · i=1 ExpandStreams(8192) · i=2 PLELayer(8192)
  i=3+li block li (post-block, 8192) · i=43 GatedResidual(2048) · i=44 lm_head
amo rows: embed(li=0), ple(li=2), attn(li)/moe(li) per layer, final, logits.

oracle steps come from trace_oracle_step15.jsonl blocks (45 rows each,
block k = forward at step k, 0-indexed).
"""
import json
import sys

CAP = "/tmp/qwen4-captures"


def read_amo(path):
    rows = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line.startswith("[trace]"):
            continue
        rec = json.loads(line[len("[trace]"):])
        if "site" not in rec:
            continue
        if rec["site"] == "logits":
            rows["logits"] = rec
        else:
            rows[(rec["site"], rec["li"])] = rec
    return rows


def read_oracle_blocks(path, blocks):
    out = {}
    rows = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line.startswith("[trace]"):
            continue
        rows.append(json.loads(line[len("[trace]"):]))
    for b in blocks:
        out[b] = rows[b * 45:(b + 1) * 45]
    return out


def aligned(amo, oracle_rows):
    """[(label, amo_rec, oracle_rec)] for comparable norm sites."""
    pairs = [("embed(expanded)", amo[("embed", 0)], oracle_rows[1])]
    if ("ple", 2) in amo and len(oracle_rows) > 2:
        pairs.append(("ple@li2", amo[("ple", 2)], oracle_rows[2]))
    for li in range(40):
        key = ("moe", li)
        oi = 3 + li
        if key in amo and oi < len(oracle_rows) - 1:
            pairs.append((f"postblock@li{li}", amo[key], oracle_rows[oi]))
    pairs.append(("final(collapsed)", amo[("final", 0)], oracle_rows[43]))
    return pairs


def main():
    amo = {
        1: read_amo(f"{CAP}/trace_amo_step1.jsonl"),
        2: read_amo(f"{CAP}/trace_amo_step2_rerun.jsonl"),
        3: read_amo(f"{CAP}/trace_amo_step3_rerun.jsonl"),
    }
    oracle = read_oracle_blocks(f"{CAP}/trace_oracle_step15.jsonl", [1, 2, 3, 4])

    print("== input sanity: embed (post-expand) cross-engine ==")
    for s in (1, 2, 3):
        a = amo[s][("embed", 0)]["norm"]
        o = oracle[s][1]["norm"]
        print(f"  step {s}: amo {a:.6f}  oracle {o:.6f}  ratio {a / o:.4f}")

    print("\n== per-site norm ratio (amo/oracle): step1(clean) step2 step3 ==")
    base = aligned(amo[1], oracle[1])
    s2 = dict((lbl, (a, o)) for lbl, a, o in aligned(amo[2], oracle[2]))
    s3 = dict((lbl, (a, o)) for lbl, a, o in aligned(amo[3], oracle[3]))

    rows = []
    for lbl, a1, o1 in base:
        r1 = a1["norm"] / o1["norm"]
        a2, o2 = s2[lbl]
        a3, o3 = s3[lbl]
        r2 = a2["norm"] / o2["norm"]
        r3 = a3["norm"] / o3["norm"]
        rows.append((lbl, a1["norm"], o1["norm"], r1, a2["norm"], o2["norm"], r2, a3["norm"], o3["norm"], r3))

    # clean-step magnitude class = max |log ratio| over step 1
    clean = max(abs(__import__("math").log(r)) for _, _, _, r, _, _, _, _, _, _ in rows)
    print(f"  clean-step |log ratio| envelope: {clean:.4f}")
    print(f"  {'site':<18} {'r1':>7} {'r2':>7} {'r3':>7}   flag")
    first_flag = None
    for lbl, n1a, n1o, r1, n2a, n2o, r2, n3a, n3o, r3 in rows:
        flag = ""
        # divergent = outside the clean-step envelope by a wide factor at step 2/3
        l2 = abs(__import__("math").log(r2)) if r2 > 0 else 99
        l3 = abs(__import__("math").log(r3)) if r3 > 0 else 99
        if l2 > max(4 * clean, 0.15) or l3 > max(4 * clean, 0.15):
            flag = "  <-- DIVERGENT"
            if first_flag is None:
                first_flag = lbl
        print(f"  {lbl:<18} {r1:7.4f} {r2:7.4f} {r3:7.4f}{flag}")

    print("\n== raw norms around any flagged region (step2) ==")
    if first_flag:
        idx = [r[0] for r in rows].index(first_flag)
        lo = max(0, idx - 2)
        for lbl, n1a, n1o, r1, n2a, n2o, r2, n3a, n3o, r3 in rows[lo:idx + 4]:
            print(f"  {lbl:<18} s1 {n1a:9.3f}/{n1o:9.3f}  s2 {n2a:9.3f}/{n2o:9.3f}  s3 {n3a:9.3f}/{n3o:9.3f}")
    print("\n== argmax ==")
    for s in (1, 2, 3):
        print(f"  step {s}: amo {amo[s]['logits']['argmax']} (top1 {amo[s]['logits']['top1']:.3f})")

    if first_flag:
        print(f"\nFIRST DIVERGENT SITE: {first_flag}")
    else:
        print("\nNO per-site divergence beyond the clean-step envelope — norms too coarse; need value-level diff.")


if __name__ == "__main__":
    sys.exit(main())
