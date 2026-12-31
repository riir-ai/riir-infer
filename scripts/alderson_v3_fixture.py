#!/usr/bin/env python3
"""Write the Alderson v3 G1 fixture (Issue 1395 T4) from ONNX Runtime CPU.

    uv run --with onnxruntime --with numpy python -I scripts/alderson_v3_fixture.py \
        <bundle-dir> <out.bin>

Format is the v1 fixture's (u32 header length, JSON header, raw little-endian
arrays in `entries` order), read by `alderson-cell --parity`. The upstream
weights are never written to it: only synthetic inputs and ORT outputs.
"""

import hashlib
import json
import pathlib
import struct
import sys

import numpy as np
import onnxruntime as ort

SEED = 1395
BUCKETS = [32, 48, 64, 80, 96, 128, 192, 256]
N_EVENTS = 64
BATCH = 8
N_STEPS = 64
# Inputs are pinned here as well as in the bundle manifest: the fixture must
# never be regenerated from a drifted download without this file changing.
PINS = {
    "encoder.onnx": "fc412f908893edd69c29fd740a4a3cfa1b534045fa13c72ab1076fab284e6edc",
    "state_step.onnx": "a51aaee6f132f343c693c17bfbaf9ba0e080b556ae53a4e071efa74d62a9cbb7",
}


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    onnx = pathlib.Path(sys.argv[1]) / "onnx"
    for name, pin in PINS.items():
        got = hashlib.sha256((onnx / name).read_bytes()).hexdigest()
        if got != pin:
            print(f"REFUSE: {name} sha256 {got} != pinned {pin}", file=sys.stderr)
            return 1
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    cpu = ["CPUExecutionProvider"]
    enc = ort.InferenceSession(str(onnx / "encoder.onnx"), opts, providers=cpu)
    step = ort.InferenceSession(str(onnx / "state_step.onnx"), opts, providers=cpu)
    rng = np.random.default_rng(SEED)
    entries, blobs = [], []

    def put(name: str, arr: np.ndarray, dtype: str) -> None:
        arr = np.ascontiguousarray(arr.astype(dtype))
        entries.append({"name": name, "shape": list(arr.shape), "dtype": arr.dtype.str})
        blobs.append(arr.tobytes())

    def events(n: int, bucket: int):
        # Lengths cover 1..=bucket; row 0 is the shortest and row 1 full, so
        # partial spans, empty spans and the no-pad path are always present.
        lens = rng.integers(1, bucket + 1, n)
        lens[0], lens[1] = 1, bucket
        mask = (np.arange(bucket) < lens[:, None]).astype(np.int64)
        return rng.integers(1, 50280, (n, bucket)) * mask, mask

    def run(name: str, ids, mask, batch: int) -> None:
        out = [
            enc.run(None, {"input_ids": ids[i : i + batch], "attention_mask": mask[i : i + batch]})
            for i in range(0, len(ids), batch)
        ]
        put(f"{name}.ids", ids, "<i8")
        put(f"{name}.mask", mask, "|u1")
        put(f"{name}.emb", np.concatenate([o[0] for o in out]), "<f4")
        put(f"{name}.base", np.concatenate([o[1] for o in out]), "<f4")

    for s in BUCKETS:
        run(f"enc{s}", *events(N_EVENTS, s), 1)
    batch_buckets = [128, 256]
    for ci, s in enumerate(batch_buckets):
        run(f"batch{ci}", *events(BATCH, s), BATCH)

    # State steps are rolled: each step's state is the previous ORT output, so
    # the memory is populated rather than synthetic noise.
    state = np.zeros((BATCH, 4, 256), np.float32)
    names = ["event_logit", "entity_logit", "stage", "surprise", "next_state"]
    for i in range(N_STEPS):
        feeds = {
            "u_t": rng.standard_normal((BATCH, 256)).astype(np.float32),
            "f_t": rng.standard_normal((BATCH, 28)).astype(np.float32),
            "dt_t": (10.0 ** rng.uniform(-1, 6.6, BATCH)).astype(np.float32),
            "state_prev": state,
            "z_base_t": rng.normal(0, 3, BATCH).astype(np.float32),
        }
        out = step.run(
            ["event_logit", "entity_logit", "stage_logits", "surprise_norm", "next_state"], feeds
        )
        for key, src in [("u", "u_t"), ("f", "f_t"), ("dt", "dt_t"), ("state", "state_prev"), ("z", "z_base_t")]:
            put(f"st{i}.{key}", feeds[src], "<f4")
        for key, val in zip(names, out):
            put(f"st{i}.{key}", val, "<f4")
        state = out[4]

    header = json.dumps(
        {
            "magic": "ALDG1F1",
            "bundle_version": "3.0.0",
            "seed": SEED,
            "n_events": N_EVENTS,
            "buckets": BUCKETS,
            "batch_buckets": batch_buckets,
            "n_steps": N_STEPS,
            "state_batch": BATCH,
            "ort": ort.__version__,
            "pins": PINS,
            "entries": entries,
        }
    ).encode()
    data = struct.pack("<I", len(header)) + header + b"".join(blobs)
    pathlib.Path(sys.argv[2]).write_bytes(data)
    print(f"wrote {sys.argv[2]}: {len(data)} bytes, ort {ort.__version__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
