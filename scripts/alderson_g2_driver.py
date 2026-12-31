#!/usr/bin/env python3
"""Alderson G2: interleaved same-box A/B, `alderson-cell` vs ONNX Runtime CPU.

    uv run --with onnxruntime --with numpy python -I alderson_g2_driver.py \
        <alderson-cell> <bundle-dir>

Each round times both arms on the same shape, and the order flips every round so
a drifting box charges both equally. Both arms use their default thread pools.
Prints one JSON line per cell: the median over rounds of each arm's p50.
"""

import json
import pathlib
import statistics
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort

ROUNDS = 6
WARMUP = 5
# (batch, bucket); batch 0 is the state step
CELLS = [(1, 128, 60), (1, 32, 60), (1, 64, 60), (1, 256, 40), (8, 128, 30), (0, 0, 400)]


def main() -> int:
    cell, bundle = sys.argv[1], pathlib.Path(sys.argv[2])
    cpu = ["CPUExecutionProvider"]
    enc = ort.InferenceSession(str(bundle / "onnx/encoder.onnx"), providers=cpu)
    step = ort.InferenceSession(str(bundle / "onnx/state_step.onnx"), providers=cpu)
    rng = np.random.default_rng(1395)
    print(json.dumps({"ort": ort.__version__, "rounds": ROUNDS, "warmup": WARMUP}))
    for batch, bucket, iters in CELLS:
        if batch:
            sess = enc
            feeds = {
                "input_ids": rng.integers(1, 50280, (batch, bucket)),
                "attention_mask": np.ones((batch, bucket), np.int64),
            }
        else:
            sess = step
            feeds = {
                "u_t": np.full((1, 256), 0.1, np.float32),
                "f_t": np.full((1, 28), 0.05, np.float32),
                "dt_t": np.full(1, 60.0, np.float32),
                "state_prev": (np.arange(1024) % 7 * 0.01).astype(np.float32).reshape(1, 4, 256),
                "z_base_t": np.full(1, 0.3, np.float32),
            }

        def ours() -> float:
            args = [cell, "--bench-subprocess", "--bucket", str(bucket), "--batch", str(batch)]
            args += ["--iters", str(iters), "--warmup", str(WARMUP), "--bundle", str(bundle)]
            out = subprocess.run(args, capture_output=True, encoding="utf-8", check=True)
            return json.loads(out.stdout)["p50_ms"]

        def theirs() -> float:
            for _ in range(WARMUP):
                sess.run(None, feeds)
            times = []
            for _ in range(iters):
                t0 = time.perf_counter_ns()
                sess.run(None, feeds)
                times.append((time.perf_counter_ns() - t0) / 1e6)
            return statistics.median(times)

        a, b = [], []
        for r in range(ROUNDS):
            for arm, out in ((ours, a), (theirs, b)) if r % 2 == 0 else ((theirs, b), (ours, a)):
                out.append(arm())
        p, q = statistics.median(a), statistics.median(b)
        print(
            json.dumps(
                {
                    "cell": f"encoder b{batch} s{bucket}" if batch else "state step b1",
                    "ours_ms": round(p, 4),
                    "ort_ms": round(q, 4),
                    "ratio": round(p / q, 3),
                    "ours_rounds": [round(x, 4) for x in a],
                    "ort_rounds": [round(x, 4) for x in b],
                }
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
