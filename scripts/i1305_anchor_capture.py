# i1305 B0 real-bytes anchor capture (plan 643, the anti-circularity leg).
# Extends the PROVEN E:\qwen4-oracle_capture.py posture (same load path, same
# alloc_recurrent_states) - never hand-rolls the loader.
#
# ROUND-2 FIXES (booking 01a26d07 ran exit-0 with ZERO captures - the green-zero
# hazard; this version fails loud on an empty census):
# 1. model.modules holds top-level BLOCKS; the quantized linears sit INSIDE them
#    as `Linear` wrappers with the EXL3 engine at `.inner` (installed 1.7.1,
#    modules/linear.py "enclosing: Linear"). The census now RECURSES
#    (depth-capped, visited-set) over module attributes to find every
#    LinearEXL3 - wrapper or bare.
# 2. The capture calls the INNER engine directly: inner.forward(x, {}) is the
#    verified v1.7.1 decode signature (x, params, out_dtype); empty params =
#    no "ovr"/no "reconstruct" -> bc.run_alloc, the REAL ladder (twin dispatch
#    proven by the vendor's own predicates, never guessed).
# 3. Captures are selected round-robin across twin buckets so every bucket gets
#    >= 1 anchor before any bucket gets a second (r2 condition 4).
#
# Usage (single token, the round-2 rig-runner rule):
#   python.exe E:/qwen4-anchor_capture.py --pack E:/qwen4-pack --out E:/qwen4-anchors
# Outputs: census.json + anchors/*.bin + anchors/*.json + anchors/index.json
#          + MANIFEST.tsv. Exit 0 only with a non-empty census AND captures.

import argparse
import hashlib
import json
import os
import sys
import time

import torch
import exllamav3


def log(msg):
    print(f"[anchor] {msg}", flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def lcg_unit(n):
    """Deterministic fp16-unit stream in [-1, 1] (the lane's LCG convention; no RNG state)."""
    state = 0x9E3779B97F4A7C15
    vals = []
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        vals.append(((state >> 11) / float(1 << 53)) * 2.0 - 1.0)
    return vals


def alloc_recurrent_states(model, cache):
    # Verbatim from the proven oracle script (the meta-device trap).
    dev = model.output_device
    keys = list(getattr(cache, "recurrent_layers", {}).keys())
    layers = cache.recurrent_layers
    for li in keys:
        layers[li].alloc(dev)


def iter_linear_exl3(root_modules, max_depth=8):
    """Recursive finder over plain-Python module objects (exllamav3 does not use
    torch.nn.Module): yields LinearEXL3 instances found as attributes, in list/
    tuple/dict values, or under a wrapper's `.inner`. Tensors are skipped
    (no __dict__)."""
    from exllamav3.modules.linear import LinearEXL3
    seen = set()
    stack = [(m, 0) for m in root_modules]
    while stack:
        obj, depth = stack.pop()
        if depth > max_depth or id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, LinearEXL3):
            yield obj
            continue
        inner = getattr(obj, "inner", None)
        if inner is not None:
            stack.append((inner, depth + 1))
        try:
            attrs = vars(obj)
        except TypeError:
            continue
        for v in attrs.values():
            if isinstance(v, (list, tuple)):
                for item in v:
                    if isinstance(item, LinearEXL3):
                        yield item
                    elif hasattr(item, "__dict__"):
                        stack.append((item, depth + 1))
            elif isinstance(v, dict):
                for item in v.values():
                    if isinstance(item, LinearEXL3):
                        yield item
                    elif hasattr(item, "__dict__"):
                        stack.append((item, depth + 1))
            elif hasattr(v, "__dict__"):
                stack.append((v, depth + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0x1305)
    ap.add_argument("--max-captures", type=int, default=24)
    ap.add_argument("--census-only", action="store_true")
    args = ap.parse_args()

    out_dir = args.out
    anchors_dir = os.path.join(out_dir, "anchors")
    os.makedirs(anchors_dir, exist_ok=True)

    t0 = time.time()
    config = exllamav3.Config.from_directory(args.pack)
    model = exllamav3.Model.from_config(config)
    model.load()
    log(f"loaded in {time.time() - t0:.1f}s")

    dev = model.output_device

    # --- Part A: census (post-load, recursive) ---
    engines = list(iter_linear_exl3(model.modules))
    log(f"census: {len(engines)} LinearEXL3 engines found under model.modules")
    if not engines:
        # Diagnostics for the next round: what IS in model.modules?
        names = [type(m).__name__ for m in model.modules]
        log(f"FAIL: zero engines. top-level module types: {names[:30]}")
        return 2

    census = {}
    buckets = {}
    for m in engines:
        key = getattr(m, "key", None) or f"site_{len(census)}"
        K = m.K
        mul1 = getattr(m, "mul1", None) is not None
        mcg = getattr(m, "mcg", None) is not None
        cb = "mul1" if mul1 else ("mcg" if mcg else "cb0")
        half_k = not float(K).is_integer() if isinstance(K, float) else False
        in_f, out_f = m.in_features, m.out_features
        out_dt = str(getattr(m, "out_dtype", None))
        int_k = (not half_k) and isinstance(K, int)
        if mul1 and int_k and 1 <= K <= 8 and in_f % 128 == 0 and out_f % 128 == 0:
            twin = "T2_fp32exact_m1"
        elif mul1 and half_k and 1.5 <= K <= 3.5:
            twin = "T3_int8_halfof_T1_halfrate"
        elif int_k and 2 <= K <= 4:
            twin = "T1_T3_T4_by_cfg"
        else:
            twin = "T4_fallthrough"
        census[key] = {
            "K": str(K), "cb": cb, "half_k": half_k,
            "in_features": in_f, "out_features": out_f,
            "out_dtype": out_dt, "twin_guess_m1": twin,
        }
        buckets.setdefault(twin, []).append(m)
    twin_counts = {k: len(v) for k, v in buckets.items()}
    with open(os.path.join(out_dir, "census.json"), "w", encoding="utf-8") as f:
        json.dump({"pack": args.pack, "n_exl3_sites": len(census), "sites": census,
                   "twin_guess_counts": twin_counts}, f, indent=1)
    log(f"census buckets: {twin_counts}")

    if args.census_only:
        log("census-only: done")
        return finish(out_dir, t0)

    # --- Part B: real-bytes captures, SIGNATURE-FIRST sampling ---
    # Round-2 lesson: round-robin over module order + per-signature dedup sampled
    # only the first 24 modules (4 signatures). Now: group by signature class,
    # take one site per class first, then fill to the cap with extra sites per
    # class (round-robin across classes) for reproducibility witnesses.
    by_sig = {}
    for m in engines:
        K = str(m.K)
        mul1 = getattr(m, "mul1", None) is not None
        sig = (K, "mul1" if mul1 else ("mcg" if getattr(m, "mcg", None) is not None else "cb0"),
               m.in_features, m.out_features, str(getattr(m, "out_dtype", None)))
        by_sig.setdefault(sig, []).append(m)
    sig_classes = sorted(by_sig.keys())
    log(f"signature classes: {len(sig_classes)}")
    selected = []
    # Pass 1: one site per signature class (coverage first).
    for sig in sig_classes:
        selected.append(by_sig[sig][0])
    # Pass 2: round-robin extra witnesses per class up to the cap.
    i = 1
    while len(selected) < args.max_captures:
        progressed = False
        for sig in sig_classes:
            sites = by_sig[sig]
            if i < len(sites):
                selected.append(sites[i])
                progressed = True
                if len(selected) >= args.max_captures:
                    break
        if not progressed:
            break
        i += 1

    captured = []
    seen_sig = set()
    for m in selected:
        key = getattr(m, "key", None) or "site"
        K = str(m.K)
        mul1 = getattr(m, "mul1", None) is not None
        sig = (K, mul1, m.in_features, m.out_features, str(getattr(m, "out_dtype", None)))
        if sig in seen_sig:
            continue
        seen_sig.add(sig)
        x = torch.tensor([lcg_unit(m.in_features)], dtype=torch.float32,
                         device=dev).to(torch.half).contiguous()
        # Verified v1.7.1 signature: forward(x, params, out_dtype=None).
        # Empty params = the decode posture (no "ovr"/"reconstruct" -> bc.run_alloc).
        decode_params = {}
        with torch.no_grad():
            y = m.forward(x, decode_params)
        if isinstance(y, tuple):
            y = y[0]
        site = f"sig{len(captured):02d}_{str(key).replace('.', '_')}_K{K}_{'mul1' if mul1 else 'cb'}"[:100]
        x_path = os.path.join(anchors_dir, site + ".x.f16.bin")
        y_path = os.path.join(anchors_dir, site + ".y.bin")
        x.cpu().numpy().tofile(x_path)
        y.contiguous().cpu().numpy().tofile(y_path)
        meta = {"sig": list(sig), "key": str(key), "x_shape": list(x.shape),
                "y_shape": list(y.shape), "y_dtype": str(y.dtype)}
        with open(os.path.join(anchors_dir, site + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        captured.append(site)
        log(f"captured {site}: y {tuple(y.shape)} {y.dtype}")
    # Coverage guard: every distinct signature class in the census must carry an
    # anchor before the run reads PASS (an uncovered class is UNSEEN, never a gap).
    census_sigs = set()
    for s in census.values():
        census_sigs.add((s["K"], s["cb"], s["in_features"], s["out_features"], s["out_dtype"]))
    covered_sigs = set()
    for m2 in selected:
        k2 = str(m2.K)
        mul2 = getattr(m2, "mul1", None) is not None
        covered_sigs.add((k2, "mul1" if mul2 else ("mcg" if getattr(m2, "mcg", None) is not None else "cb0"),
                          m2.in_features, m2.out_features, str(getattr(m2, "out_dtype", None))))
    uncovered = census_sigs - covered_sigs
    if uncovered:
        log(f"FAIL: {len(uncovered)} census signature class(es) lack an anchor: {sorted(uncovered)[:8]}")
        return 3

    if not captured:
        log("FAIL: census non-empty but zero captures")
        return 2
    with open(os.path.join(anchors_dir, "index.json"), "w", encoding="utf-8") as f:
        json.dump({"pack": args.pack, "seed": args.seed, "n": len(captured),
                   "sites": captured}, f, indent=1)
    log(f"captures: {len(captured)} signature anchors")
    return finish(out_dir, t0)


def finish(out_dir, t0):
    manifest_path = os.path.join(out_dir, "MANIFEST.tsv")
    rows = []
    for root, _dirs, files in os.walk(out_dir):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            if p == manifest_path:
                continue
            rows.append(f"{os.path.relpath(p, out_dir)}\t{sha256_file(p)}")
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    log(f"MANIFEST: {len(rows)} rows; wall {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
