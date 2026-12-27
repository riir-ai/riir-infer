#!/usr/bin/env python3
"""Issue 1263 T4a: one-box compute-width curve that picks the two-box arm.

Rules are pre-registered in Plan 641 section 8; this file only measures and
applies them. Measurement comes from the Issue 1344 L4 driver (same env names).
"""
import json, statistics, sys

import i1344_l4_drift_cell as cell

ARMS = {"C512": 0, "W2048": 2048, "W4096": 4096, "W8192": 8192}
# Balanced over four rounds: within rounds, every arm holds each position once and follows each other arm once.
ORDER = ("C512 W2048 W8192 W4096  W2048 W4096 C512 W8192  "
         "W4096 W8192 W2048 C512  W8192 C512 W4096 W2048").split()
PROMPT = 32768
MAX_SPREAD, MAX_SWAPOUTS, TIE = 1.05, 10000, 1.02


def two_box(median, width, prompt):
    """Projected two-box wall: half the one-box wall, plus one block of pipeline fill."""
    return median / 2 * (1 + (width or 512) / prompt)


def verdict(rows, prompt):
    walls = {a: [r["wall"] for r in rows if r["arm"] == a] for a in ARMS}
    med = {a: statistics.median(w) for a, w in walls.items()}
    proj = {a: two_box(med[a], ARMS[a], prompt) for a in ARMS}
    for a in ARMS:
        print(f"{a}: {walls[a]} median {med[a]:.3f}s spread {max(walls[a]) / min(walls[a]):.3f}x | "
              f"projected two-box {proj[a]:.2f}s, {min(med.values()) / proj[a]:.3f}x of the fastest one-box")
    wide = [a for a in ARMS if max(walls[a]) / min(walls[a]) > MAX_SPREAD]
    swapped = [r["tag"] for r in rows if r["swapouts"] > MAX_SWAPOUTS]
    if wide or swapped:
        return f"T4a: VOID (spread {wide}, swapped {swapped})"
    best = min(proj.values())
    tied = [a for a in ARMS if proj[a] <= best * TIE]
    return f"T4a PICK: {min(tied, key=med.get)} (within 2% of the best projection: {tied})"


def self_test():
    def rows(**walls):
        return [dict(arm=a, tag=f"{a}{i}", wall=w, swapouts=0) for a, ws in walls.items() for i, w in enumerate(ws)]
    flat = rows(C512=[37, 37], W2048=[37, 37], W4096=[37, 37], W8192=[37, 37])
    assert "PICK: C512" in verdict(flat, 32768)
    slow_chunks = rows(C512=[60, 60], W2048=[50, 50], W4096=[45, 45], W8192=[37, 37])
    assert "PICK: W8192" in verdict(slow_chunks, 32768)
    assert "VOID" in verdict(rows(C512=[37, 40], W2048=[37, 37], W4096=[37, 37], W8192=[37, 37]), 32768)
    pairs = [(a, b) for k in range(0, 16, 4) for a, b in zip(ORDER[k:k + 4], ORDER[k + 1:k + 4])]
    assert len(ORDER) == 16 and len(set(pairs)) == 12
    assert all(len({ORDER[k + p] for k in range(0, 16, 4)}) == 4 for p in range(4))
    print("SELF-TEST PASS")


def main(smoke):
    if not smoke and cell.L != PROMPT:
        sys.exit(f"REFUSE: the registered prompt is {PROMPT} tokens, got {cell.L}")
    order = ["C512", "W2048"] if smoke else ORDER
    baseline, rows = cell.prepare(), []
    print(f"=== order {' '.join(order)} ===", flush=True)
    for i, arm in enumerate(order, 1):
        cell.rest(baseline)
        for r in cell.harness(f"t{i}_{arm}", ARMS[arm]):
            rows.append(cell.show(dict(r, arm=arm)))
            print(f"    tensor attention launches {r['attn_launches']}", flush=True)
    json.dump({"baseline_c": baseline, "rows": rows}, open(f"{cell.OUT}/readings.json", "w"), indent=1)
    if smoke:
        return print("SMOKE-DONE (no verdict)")
    print("=== verdict ===")
    print(verdict(rows, cell.L))
    print("I1263-T4A-DONE")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
        sys.exit()
    try:
        main("--smoke" in sys.argv)
    finally:
        for c in cell.children:
            if c.poll() is None:
                c.kill()
