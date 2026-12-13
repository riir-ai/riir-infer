# i1305 B0 real-bytes anchor capture (plan 643, the anti-circularity leg).
# Extends the PROVEN E:\qwen4-oracle_capture.py posture (same load path, same
# alloc_recurrent_states, same module-walk) - never hand-rolls the loader.
# For each LinearEXL3 site the decode actually exercises: crafted deterministic
# fp16 input -> the vendor's own forward (bc.run_alloc ladder = the real twin
# dispatch incl. fp32-first/int8/fp16 QTIP/fall-through) -> raw output bits.
# One capture per DISTINCT twin signature, plus the pack header census.
#
# Usage (single token, the round-2 rig-runner rule):
#   python.exe E:/qwen4-anchor_capture.py --pack E:/qwen4-pack --out E:/qwen4-anchors
# Outputs: census.json + anchors/*.bin + anchors/index.json + MANIFEST.tsv.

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0x1305)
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

    # --- Part A: census over the loaded modules (authoritative: post-load) ---
    from exllamav3.modules.linear import LinearEXL3  # after the exllamav3 import

    census = {}
    twin_sites = {}
    for m in model.modules:
        if isinstance(m, LinearEXL3):
            key = getattr(m, "key", None) or f"site_{len(census)}"
            K = m.K
            mul1 = bool(getattr(m, "mul1", None) is not None)
            mcg = bool(getattr(m, "mcg", None) is not None)
            cb = "mul1" if mul1 else ("mcg" if mcg else "cb0")
            half_k = not float(K).is_integer() if isinstance(K, float) else False
            in_f, out_f = m.in_features, m.out_features
            out_dt = str(getattr(m, "out_dtype", None))
            # Twin signature under the §1 predicates (Ada, default envs, m=1):
            int_k = (not half_k) and 1 <= int(K) <= 8
            if mul1 and int_k and 128 == in_f % 128 and 128 == out_f % 128:
                twin = "T2_fp32exact_or_T6_mgemm(m=1 ladder: fp32-first unless K==1&&elems>38M)"
            elif mul1 and half_k and 1.5 <= K <= 3.5:
                twin = "T3_int8_or_T1(half-K: fp32 twin refuses; int8 K<=3.5 else T1)"
            elif int_k and 2 <= int(K) <= 4:
                twin = "T1_or_T3_or_T4(per cfg heuristic; int8 for K<=5 where fp32 declined)"
            else:
                twin = "T4_fallthrough"
            census[key] = {
                "K": str(K), "cb": cb, "half_k": half_k,
                "in_features": in_f, "out_features": out_f,
                "out_dtype": out_dt, "twin_guess_m1": twin,
            }
            twin_sites.setdefault(twin, []).append(key)
    with open(os.path.join(out_dir, "census.json"), "w", encoding="utf-8") as f:
        json.dump({"pack": args.pack, "n_exl3_sites": len(census), "sites": census,
                   "twin_guess_counts": {k: len(v) for k, v in twin_sites.items()}}, f, indent=1)
    log(f"census: {len(census)} EXL3 sites, twin_guess buckets: "
        f"{ {k: len(v) for k, v in twin_sites.items()} }")

    if args.census_only:
        log("census-only: done")
        return finish(out_dir, t0)

    # --- Part B: real-bytes captures, ONE PER TWIN BUCKET ---
    # Crafted x per distinct (in_features) so the same x feeds every twin at that
    # width; y captured raw (bytes) + meta. The venv decides the twin via the REAL
    # ladder - the capture proves the twin + its numerics together.
    dev = model.output_device
    captured = []
    seen_signatures = set()
    for m in model.modules:
        if not isinstance(m, LinearEXL3):
            continue
        key = getattr(m, "key", None) or "site"
        K = str(m.K)
        mul1 = bool(getattr(m, "mul1", None) is not None)
        sig = (K, mul1, m.in_features, m.out_features,
               str(getattr(m, "out_dtype", None)))
        # One capture per signature; cap totals per bucket to keep the booking short.
        if sig in seen_signatures:
            continue
        if sum(1 for c in captured if c.startswith("sig")) >= 24:
            log("capture cap (24 signatures) reached")
            break
        seen_signatures.add(sig)
        x = torch.tensor([lcg_unit(m.in_features)], dtype=torch.float32,
                         device=dev).to(torch.half).contiguous()
        # v1.7.1-installed signature: forward(x, params: dict, out_dtype=None).
        # Empty params = the decode posture: no "ovr", no "reconstruct" -> rows <= 144
        # takes bc.run_alloc (the REAL ladder: fp32-first / int8 / fp16 QTIP / fall-through).
        # Verified on-box against the installed 1.7.1 (inspect.signature + NullConfig probe).
        decode_params = {}
        with torch.no_grad():
            y = m.forward(x, decode_params)
        site = f"sig{len(captured):02d}_{key.replace('.', '_')}_K{K}_{'mul1' if mul1 else 'cb'}"[:100]
        x_path = os.path.join(anchors_dir, site + ".x.f16.bin")
        y_path = os.path.join(anchors_dir, site + ".y.bin")
        x.cpu().numpy().tofile(x_path)
        # y dtype recorded in index.json; raw bytes verbatim
        y.contiguous().cpu().numpy().tofile(y_path)
        captured.append(site)
        meta = {"sig": list(sig), "key": key, "x_shape": list(x.shape),
                "y_shape": list(y.shape), "y_dtype": str(y.dtype)}
        with open(os.path.join(anchors_dir, site + ".json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        log(f"captured {site}: y {tuple(y.shape)} {y.dtype}")

    idx_path = os.path.join(anchors_dir, "index.json")
    with open(idx_path, "w", encoding="utf-8") as f:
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
