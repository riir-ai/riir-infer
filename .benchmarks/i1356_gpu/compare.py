#!/usr/bin/env python3
"""Issue 1356 P1: every arm's mean cost and the plain NLL within 0.01 nats/token of bench 1379."""
import re, sys
from pathlib import Path
BAR = 0.01
cpu_dir, gpu_dir = map(Path, sys.argv[1:3])
def read(p):
    text = p.read_text(encoding="utf-8")
    rows = {"plain": float(re.search(r"plain_nll=(\S+)", text)[1])}
    for m in re.finditer(r"^arm (.+?) overall=(\S+)", text, re.M):
        rows[m[1]] = float(m[2])
    return rows, [l for l in text.splitlines() if l.startswith(("control", "ordering"))]
bad = 0
for s in ("s1", "s3"):
    for k in ("kvread2", "kvread3", "kvread4"):
        c, cc = read(cpu_dir / f"{s}_{k}.txt")
        g, gc = read(gpu_dir / f"{s}_{k}.gpu-unqualified.txt")
        assert c.keys() == g.keys() and len(c) > 1, (s, k)
        d = {a: abs(c[a] - g[a]) for a in c}
        worst = max(d, key=d.get)
        over = [a for a in d if not d[a] <= BAR]
        bad += len(over)
        print(f"{s} {k}: {len(d)} values, plain diff {d['plain']:.6f}, worst {d[worst]:.6f} ({worst}: cpu {c[worst]:.6f} gpu {g[worst]:.6f}), over bar {len(over)}, controls same={cc == gc}")
        for a in over: print(f"   OVER {a}: cpu {c[a]:.6f} gpu {g[a]:.6f}")
print("P1", "PASS" if bad == 0 else f"FAIL ({bad})")
sys.exit(bad != 0)
