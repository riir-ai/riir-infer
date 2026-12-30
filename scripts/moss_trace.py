"""Offline 1392 first-frame diagnosis. See issue for pinned packages and invocation."""

import math
import sys
import tempfile
from pathlib import Path

import blake3
import coremltools as ct
import numpy as np

from moss_split import DATA, MODEL, PACKAGE, PINS, FeatureTypes_pb2, Model_pb2

LOCAL = {
    "Manifest.json": "fee92a6cd1cbfcdcaadc3892fefa618a96197bc91e1ac5ec5fb1d8e33095a7e8",
    MODEL: "5619b931971e67f2112701ca10947570b2f577d92157f8b5f95ba47c8f9ec814",
    DATA + "weights/weight.bin": "76321137b53978aa0060ba5a7826f032d6c357ae64e1b4f777bb33f0472da1a2",
}
PROMPTS = [
    "bf75ccd1e6a401d209960a3fa22b82d775d083011743a3ca13f6faf1c7a8feea",
    "7b62d7da20331a5c4694ac25d6bce4cfede280ec8951e7c4ae8372fc9dda08f9",
    "23712fcbe33918dd4a2eb226ad0cf734711f16e964023d3273e5ba35dc94d34a",
]


def checked(path, pin):
    data = path.read_bytes()
    if blake3.blake3(data).hexdigest() != pin:
        raise ValueError(path)
    return data


def expose(blob, books=2):
    model = Model_pb2.Model.FromString(blob)
    desc = next(f for f in model.description.functions if f.name == "frame_16")
    (block,) = model.mlProgram.functions[desc.name].block_specializations.values()
    names = []
    draws = [op.outputs[0].name for op in block.operations
             if op.type == "add" and op.outputs[0].name.startswith("drawn_")]
    for op in [op for op in block.operations if op.type == "topk"][:books]:
        score, indices = op.outputs
        draw = draws[len(names) // 3]
        for name, size in [(op.inputs["x"].arguments[0].name, 1024),
                           (indices.name + "_to_fp16", 32), (draw, 32)]:
            block.outputs.append(name)
            output = desc.output.add()
            output.name = name
            array = output.type.multiArrayType
            array.dataType = FeatureTypes_pb2.ArrayFeatureType.FLOAT16
            array.shape.extend([1, size])
            names.append(name)
    if len(names) != books * 3:
        raise ValueError("missing taps")
    return model.SerializeToString(deterministic=True), names


def inputs(hidden, by_id=False):
    # Match the Rust probe's first draw exactly.
    seed = 1392
    noise = []
    for _ in range(514):
        seed = (seed * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        noise.append(-math.log(-math.log(((seed >> 32) + 0.5) / 2**32)))
    g = np.array(noise, dtype=np.float16)
    audio = g[:512].reshape(16, 32)
    if by_id:
        seed = 0x1392000000000001
        extra = []
        for _ in range(16 * 992):
            seed = (seed * 6364136223846793005 + 1442695040888963407) % (1 << 64)
            extra.append(-math.log(-math.log(((seed >> 32) + 0.5) / 2**32)))
        audio = np.hstack((audio, np.array(extra, np.float16).reshape(16, 992)))
    return dict(hidden=hidden, seen=np.zeros((16, 1024), np.float16),
                settings=np.array([[1, 1.25, 25, 0.95, 1.2, 1/1.2]], np.float16),
                gumbel=audio, text_gumbel=g[512:].reshape(1, 2))


def run(root, prompts, tmp, transform=None):
    glob = tmp / PACKAGE
    local = tmp / "LocalDecoder.mlpackage"
    trace = tmp / "Trace.mlpackage"
    for package, pins in [(glob, PINS), (local, LOCAL)]:
        for name, pin in pins.items():
            path = package / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(checked(root / package.name / name, pin))
    if transform:
        (local / MODEL).write_bytes(transform((local / MODEL).read_bytes()))
    for name in LOCAL:
        dest = trace / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name == MODEL:
            blob, names = expose((local / name).read_bytes(), 16 if transform else 2)
            dest.write_bytes(blob)
        else:
            dest.hardlink_to(local / name)
    ne = ct.ComputeUnit.CPU_AND_NE
    pre = ct.models.MLModel(str(glob), function_name="prefill_256", compute_units=ne)
    cases = []
    for i, pin in enumerate(PROMPTS):
        data = checked(prompts / f"{i}.bin", pin)
        valid = int.from_bytes(data[:4], "little")
        rows = np.frombuffer(data, "<i4", 256*17, 4).reshape(256, 17).copy()
        hidden = pre.predict({"rows": rows})["hidden"][valid-1:valid]
        cases.append(inputs(hidden.copy(), bool(transform)))
    arms = []
    for unit in (ct.ComputeUnit.CPU_ONLY, ne):
        def evaluate(path):
            model = ct.models.MLModel(str(path), function_name="frame_16", compute_units=unit)
            def prepare(case):
                if not transform:
                    return case
                feed = case.copy()
                noise = feed.pop("gumbel")
                feed.update({f"noise_{i}": x.reshape(1, 1024) for i, x in enumerate(noise)})
                return feed
            return [model.predict(prepare(case)) for case in cases]
        base, taps = evaluate(local), evaluate(trace)
        for i, (ref, out) in enumerate(zip(base, taps)):

            if any(not np.array_equal(ref[k], out[k]) for k in ("codes", "end")):
                raise RuntimeError("instrumentation changed output")
        arms.append(taps)
    if transform:
        return masks(arms, names, cases)
    original = ct.models.MLModel(str(local), function_name="frame_16", compute_units=ne)
    print("Unmodified vs instrumented codes and end flags matched on both devices")
    for i, (cpu, ane) in enumerate(zip(*arms)):
        differences = np.flatnonzero(cpu["codes"] != ane["codes"])
        if not differences.size:
            print(i, "identical frame")
            continue
        j = int(differences[0])
        if j >= 2:
            raise ValueError("first divergence outside traced codebooks")
        logits, ids, scores = names[3*j:3*j+3]
        delta = np.abs(cpu[logits].astype(float) - ane[logits])
        a, b = [arm[ids][0].astype(int).tolist() for arm in (cpu, ane)]
        if len(set(a)) != 32 or len(set(b)) != 32 or not np.isfinite(delta).all():
            raise ValueError("invalid taps")
        print("case", i, "book", j, "max delta", delta.max(), "rank changes",
              np.count_nonzero(cpu[ids] != ane[ids]))
        for label, arm, order in [("cpu", cpu, a), ("ne", ane, b)]:
            rank = int(arm[scores].argmax())
            if order[rank] != arm["codes"][0, j]:
                raise ValueError("winning rank does not explain output")
            print(label, "rank", rank, "id", order[rank], "logit", arm[logits][0, order[rank]])
        for token in sorted({a[int(cpu[scores].argmax())], b[int(ane[scores].argmax())]}):
            for label, arm, order in [("cpu", cpu, a), ("ne", ane, b)]:
                if token in order:
                    r = order.index(token)
                    print(label, token, "rank", r, "logit", arm[logits][0, token],
                          "noise", float(cases[i]["gumbel"][j, r]), "draw", arm[scores][0, r])
        # Keep the same noise multiset. Pair unmatched candidates in rank order.
        unused = iter(k for k, token in enumerate(a) if token not in b)
        perm = [a.index(token) if token in a else next(unused) for token in b]
        if sorted(perm) != list(range(32)):
            raise ValueError("noise permutation")
        feed = cases[i].copy()
        feed["gumbel"] = feed["gumbel"].copy()
        feed["gumbel"][j] = cases[i]["gumbel"][j, perm]
        result = original.predict(feed)
        if not np.array_equal(result["codes"][0, :j], ane["codes"][0, :j]):
            raise ValueError("earlier code changed")
        print("paired-noise NE id", int(result["codes"][0, j]),
              "common candidates", len(set(a) & set(b)))
        # Independent mask control. Keep the original rank noise and top-k.
        feed = cases[i].copy()
        feed["settings"] = feed["settings"].copy()
        feed["settings"][0, 3] = 1
        result = original.predict(feed)
        if not np.array_equal(result["codes"][0, :j], ane["codes"][0, :j]):
            raise ValueError("top-p control changed prefix")
        print("top-p=1 NE id", int(result["codes"][0, j]))


def masks(arms, names, cases):
    # Compare only books with equal input prefixes. Later books are conditioned
    # on different codes, so a mask delta there cannot isolate rounding.
    for i, (cpu, ane) in enumerate(zip(*arms)):
        changes = []
        worst = 0.0
        for j in range(16):
            logits, ids, draws = names[3*j:3*j+3]
            kept = []
            for arm in (cpu, ane):
                values = arm[draws][0]
                candidates = arm[ids][0].astype(int)
                # The pinned exporter subtracts 30000 from excluded scores.
                if not np.isfinite(values).all() or len(set(candidates)) != 32:
                    raise ValueError("invalid mask trace")
                accepted = set(candidates[values > -15000])
                if arm["codes"][0, j] not in accepted:
                    raise ValueError("winner masked")
                active = values > -15000
                used = candidates[active]
                expected = (arm[logits][0, used] + cases[i]["gumbel"][j, used]).astype(np.float16)
                residual = float(np.max(np.abs(expected - values[active])))
                if residual > 0.03125:
                    raise ValueError(f"codebook {j} score residual {residual}")
                worst = max(worst, residual)
                kept.append(accepted)
            changes.append(len(kept[0] ^ kept[1]))
            a, b = [int(arm["codes"][0, j]) for arm in (cpu, ane)]
            if a != b:
                print(i, "first difference", j, a, b, "both eligible",
                      {a, b} <= kept[0] & kept[1])
                for arm in (cpu, ane):
                    scores = dict(zip(arm[ids][0].astype(int), arm[draws][0]))
                    print("draw scores CPU winner, NE winner", scores.get(a), scores.get(b))
                break
        print(i, "symmetric differences", changes, "max residual", worst)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as scratch:
        run(Path(sys.argv[1]), Path(sys.argv[2]), Path(scratch))
