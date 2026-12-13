#!/usr/bin/env python3
"""i1305 plan-643 re-entry-1: the router expert-set match (the moe@11/moe@22
flip-candidate read). Compares the AMO armed trace's per-layer router
selections against the VENDOR probe's (`.raw/i1305_vendor_router_probe.py`
output on the 4090).

Sides:
  --amo <log>     the armed-walk trace: `[moe-t5] sel=[id:w,...]` rows, each
                  followed by its `[trace] {"site":"moe","li":N}` line — the
                  binding law (the sel row names no li itself).
  --vendor <log>  the probe log: `[router] li=N key=K src=S sel=[ids] w=[w]`
                  rows (src=NONE = the probe found no filled buffer for that
                  layer — reported, never folded into a mismatch).

Read (per li, intersection of both sides):
  - EXPERT SET match — the load-bearing row (a flip = the routing class lives).
  - order match + max |w_amo - w_vendor| over common ids (both sides carry
    fp16-rounded routing weights; amo prints 4 decimals — the compare band
    is 2e-3, the raw max delta is printed regardless).
Focus rows li 11 and li 22 (the flip-induced-amplification candidates from
the step-0 walk's local dips) print in full always.

Exit: 0 every common-li set matches · 1 >=1 set mismatch · 2 parse blindness
(zero rows on either side, or the li sets are disjoint) — never a silent pass.
"""
import argparse
import json
import re
import sys

FOCUS_LIS = (11, 22)
W_BAND = 2e-3

AMO_SEL_RE = re.compile(r"^\[moe-t5\] sel=\[([^\]]*)\]")
AMO_MOE_LI_RE = re.compile(r'"site":"moe","li":(\d+)')
VENDOR_RE = re.compile(
    r"^\[router\] li=(\d+) key=(\S+) src=(\S+) sel=(\[.*?\]|NONE)( w=(\[.*?\]))?\s*$")


def _bracket_list(text, cast):
    body = text.strip()[1:-1].strip()
    if not body:
        return []
    return [cast(tok.strip()) for tok in body.split(",")]


def parse_amo(path):
    """Returns {li: {"sel": [ids], "w": [floats]}} — ids/weights in printed
    order (descending routing weight)."""
    out = {}
    pending = None
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = AMO_SEL_RE.match(line)
            if m:
                pairs = [tok.split(":") for tok in m.group(1).split(",") if tok]
                pending = ([int(p[0]) for p in pairs],
                           [float(p[1]) for p in pairs])
                continue
            m = AMO_MOE_LI_RE.search(line)
            if m and pending is not None:
                out[int(m.group(1))] = {"sel": pending[0], "w": pending[1]}
                pending = None
    return out


def parse_vendor(path):
    """Returns {li: {"key":..., "src":..., "sel":[ids] or None, "w":[floats] or None}}."""
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = VENDOR_RE.match(line.strip())
            if not m:
                continue
            li, key, src, sel_txt = int(m.group(1)), m.group(2), m.group(3), m.group(4)
            if sel_txt == "NONE":
                out[li] = {"key": key, "src": src, "sel": None, "w": None}
                continue
            sel = _bracket_list(sel_txt, int)
            w = _bracket_list(m.group(6), float) if m.group(6) else None
            out[li] = {"key": key, "src": src, "sel": sel, "w": w}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--amo", required=True, help="the amo armed-router trace log")
    ap.add_argument("--vendor", required=True, help="the vendor probe log ('-' = stdin)")
    ap.add_argument("--json-out", help="write the comparison record here")
    args = ap.parse_args()

    amo = parse_amo(args.amo)
    vendor = parse_amo_stdin = parse_vendor(
        sys.stdin if args.vendor == "-" else args.vendor)

    if not amo or not vendor:
        print(f"BLINDNESS: amo rows {len(amo)}, vendor rows {len(vendor)} — "
              f"no verdict without both (exit 2)")
        return 2

    common = sorted(set(amo) & set(vendor))
    if not common:
        print(f"BLINDNESS: li sets disjoint — amo {sorted(amo)[:8]}..., "
              f"vendor {sorted(vendor)[:8]}... (exit 2)")
        return 2

    amo_only = sorted(set(amo) - set(vendor))
    vendor_only = sorted(set(vendor) - set(amo))
    src_none = [li for li in common if vendor[li]["sel"] is None]

    rows = []
    set_mismatch = []
    graded = [li for li in common if vendor[li]["sel"] is not None]
    for li in common:
        a, v = amo[li], vendor[li]
        if v["sel"] is None:
            rows.append((li, "vendor-NONE", a["sel"], None, None, v["key"], v["src"]))
            continue
        set_ok = sorted(a["sel"]) == sorted(v["sel"])
        order_ok = a["sel"] == v["sel"]
        wmax = None
        if a["w"] and v["w"]:
            vw = dict(zip(v["sel"], v["w"]))
            deltas = [abs(wa - vw[i]) for i, wa in zip(a["sel"], a["w"]) if i in vw]
            wmax = max(deltas) if deltas else None
        if not set_ok:
            set_mismatch.append(li)
        rows.append((li, "SET-MATCH" if set_ok else "SET-FLIP",
                     a["sel"], v["sel"], wmax, v["key"], v["src"]))
        if (not order_ok or (wmax is not None and wmax > W_BAND)) and set_ok:
            rows[-1] = (li, "SET-MATCH(order/w-delta)", a["sel"], v["sel"],
                        wmax, v["key"], v["src"])

    matched = sum(1 for r in rows if r[1] == "SET-MATCH")
    graded_n = len(graded)
    print(f"i1305 router set-match: {matched}/{graded_n} graded layers SET-MATCH "
          f"(common li {len(common)}; vendor-NONE {len(src_none)}; "
          f"amo-only {amo_only}; vendor-only {vendor_only})")

    for li, verdict, a_sel, v_sel, wmax, key, src in rows:
        if li in FOCUS_LIS or verdict != "SET-MATCH":
            print(f"  li={li} [{verdict}] key={key} src={src}")
            print(f"    amo    sel={a_sel}")
            if v_sel is not None:
                print(f"    vendor sel={v_sel}")
            if wmax is not None:
                print(f"    w max|d| = {wmax:.3e} (band {W_BAND})")

    wworst = max((r[4] for r in rows if r[4] is not None), default=None)
    if wworst is not None:
        print(f"weights: worst max|d| across matched layers = {wworst:.3e} "
              f"(band {W_BAND}; amo prints 4 decimals — ~5e-5 print floor)")

    if set_mismatch:
        print(f"VERDICT: SET FLIP at li {set_mismatch} — the routing class LIVES "
              f"(exit 1); the flip layers join the numerics read as root cause")
        rc = 1
    else:
        print("VERDICT: every graded layer's expert set MATCHES — the router "
              "flip-candidate class is DEAD again (exit 0); the moe@11/moe@22 "
              "dips are numerics (the d_norm amplification), not routing")
        rc = 0

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump({
                "amo_log": args.amo,
                "vendor_log": args.vendor,
                "matched": matched,
                "graded": graded_n,
                "common_lis": common,
                "set_mismatch": set_mismatch,
                "vendor_none": src_none,
                "amo_only": amo_only,
                "vendor_only": vendor_only,
                "worst_w_delta": wworst,
                "verdict": "FLIP" if set_mismatch else "SET-MATCH",
                "rows": [
                    {"li": li, "verdict": verdict, "amo_sel": a, "vendor_sel": v,
                     "w_max_delta": w, "key": k, "src": s}
                    for li, verdict, a, v, w, k, s in rows
                ],
            }, f, indent=1)
    return rc


if __name__ == "__main__":
    sys.exit(main())
