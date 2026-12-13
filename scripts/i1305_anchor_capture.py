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


def capture_ple(engines_unused, model, dev, anchors_dir, seed):
    """The PLE decode-chain arm (plan 643 B2 re-entry-1 item 1, issue 1326
    addendum 2 class 3). Drives ext.ple_forward_streams_decode — the DECODE
    KERNEL the oracle dispatches at bsz=1 seq=1 — over the REAL PLE layer's
    weights with crafted LCG inputs, plus the vendor's own torch reference
    (forward_streams_reference) as the second witness. Captures BOTH sides'
    end-to-end outputs + the kernel's intermediates (key_buf/val_buf are the
    fp16 at::mm_out outs — the fp16-class anchor) + every input tensor the
    amo-side oracle must replay byte-exactly. Weights saved too: key_w alone
    is ~32 MB half — acceptable; the anchors' purpose is byte-grading.

    The tap-order finding this anchors (plan 643 re-entry row, item 1): the
    kernel pairs the CURRENT value with cw[conv_k-1] and the state
    oldest->newest with cw[0..conv_k-2] (ple.cu:464-470) - identical to
    torch conv1d; the amo arm pairs current<->cw[0] (reversed). A zero
    conv_state would hide the state taps, so the state is LCG-filled.
    Green-zero guard: every output must differ from its input; any empty
    capture fails the run (exit 2).
    """
    import exllamav3
    try:
        from exllamav3.ext import exllamav3_ext as ext
    except ImportError:
        import exllamav3.ext.exllamav3_ext as ext

    ple = None
    for m in model.modules:
        if getattr(m, "ple_embedding", None) is not None:
            ple = m
            break
    if ple is None:
        log("FAIL: no PLELayer found under model.modules (attribute probe: ple_embedding)")
        return 2
    log(f"PLE layer found: key={ple.key!r} conv_state_len={ple.conv_state_len} "
        f"gate_scale={ple.gate_scale:.6f} dilation={ple.conv_dilation}")

    H, D = ple.hc_mult, ple.hidden_size
    hc = H * D
    win = ple.conv_state_len
    eps = float(ple.norm_key.rms_norm_eps)
    bias = float(ple.norm_key.constant_bias)
    gate_scale = float(ple.gate_scale)
    dilation = int(ple.conv_dilation)

    key_w = ple.key_proj.inner.staged_weight()   # (ple_dim, hc) half — the mm layout
    value_w = ple.value_proj.inner.staged_weight()  # (ple_dim, D) half
    ple_dim = int(key_w.shape[0])
    nk_w = ple.norm_key.weight.data
    nq_w = ple.norm_query.weight.data
    nc_w = ple.norm_conv.weight.data if ple.norm_conv is not None else None
    conv_w = ple.conv_w
    if conv_w is None or nc_w is None:
        log("FAIL: PLE layer lacks conv_w / norm_conv (conv_kernel_size == 0 posture?)")
    if conv_w is None:
        return 2
    conv_k = int(conv_w.shape[2])

    # Crafted inputs (LCG, the T2 harness's generator) — fp16 emb + fp32
    # streams + a FILLED fp16 conv state (zeros would hide the state taps).
    def lcg_half(n):
        v = lcg_unit(n)
        return torch.tensor(v, dtype=torch.float32, device=dev).to(torch.half).contiguous()

    emb = lcg_half(ple_dim).view(1, 1, ple_dim)
    streams0 = torch.tensor(lcg_unit(hc), dtype=torch.float32,
                            device=dev).view(1, 1, H, D).contiguous()
    cs0 = lcg_half(win * hc).view(1, hc, win).contiguous() if win else None
    keep_scale = 1.0

    key_buf = torch.empty((1, hc), dtype=torch.half, device=dev)
    val_buf = torch.empty((1, D), dtype=torch.half, device=dev)
    streams_k = streams0.clone().contiguous()
    cs_k = cs0.clone().contiguous() if cs0 is not None else None

    with torch.no_grad():
        # The ext wrapper's conv_state contract is 2-D (hc, >=win) with unit
        # inner stride (ple.cu TORCH_CHECK, both 1.7.1 and 1.7.2); the
        # reference call below keeps the 3-D (1, hc, win) form _short_conv
        # needs — same bytes, different rank.
        cs_k_arg = cs_k.view(hc, win) if cs_k is not None else None
        ext.ple_forward_streams_decode(
            streams_k, emb, key_w, value_w, nk_w, nq_w, nc_w, conv_w, cs_k_arg,
            key_buf, val_buf, eps, bias, gate_scale, dilation, keep_scale,
        )
    # The vendor's own torch reference — the second witness (bounds the
    # kernel-vs-reference fp16/SFU delta; the amo oracle replays both).
    streams_r = streams0.clone().contiguous()
    cs_r = cs0.clone().contiguous() if cs0 is not None else None
    with torch.no_grad():
        delta_r, conv_stream_r = ple.forward_streams_reference(
            streams_r, emb, {}, conv_state=cs_r)

    moved_k = (streams_k - streams0).abs().max().item()
    moved_r = (streams_r - streams0).abs().max().item()
    if moved_k == 0.0 or moved_r == 0.0:
        log(f"FAIL green-zero: kernel delta {moved_k}, reference delta {moved_r}")
        return 2
    log(f"kernel |d|max {moved_k:.6g}, reference |d|max {moved_r:.6g} "
        f"(kernel-vs-reference {abs(moved_k - moved_r):.3g} class)")

    saved = {}
    def dump(name, t):
        p = os.path.join(anchors_dir, name + ".bin")
        t.detach().cpu().contiguous().numpy().tofile(p)
        saved[name] = {"shape": list(t.shape), "dtype": str(t.dtype), "file": name + ".bin"}

    dump("ple_emb", emb)
    dump("ple_streams_in", streams0)
    dump("ple_streams_kernel_out", streams_k)
    dump("ple_streams_ref_out", streams_r)
    dump("ple_conv_state_in", cs0 if cs0 is not None else torch.zeros(1, device=dev))
    dump("ple_conv_state_kernel_out", cs_k if cs_k is not None else torch.zeros(1, device=dev))
    dump("ple_key_buf", key_buf)
    dump("ple_val_buf", val_buf)
    dump("ple_ref_delta", delta_r if isinstance(delta_r, torch.Tensor) else torch.zeros(1, device=dev))
    dump("ple_w_key", key_w)
    dump("ple_w_value", value_w)
    dump("ple_w_norm_key", nk_w)
    dump("ple_w_norm_query", nq_w)
    if nc_w is not None:
        dump("ple_w_norm_conv", nc_w)
    dump("ple_w_conv", conv_w)
    meta = {"class": "ple_decode_chain", "module_key": str(ple.key),
            "H": H, "D": D, "ple_dim": ple_dim, "conv_k": conv_k,
            "conv_dilation": dilation, "conv_state_len": win,
            "rms_eps": eps, "norm_bias": bias, "gate_scale": gate_scale,
            "keep_scale": keep_scale, "kernel_dmax": moved_k,
            "ref_dmax": moved_r, "tensors": saved}
    with open(os.path.join(anchors_dir, "ple_anchor.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    log(f"PLE capture complete: {len(saved)} tensors + ple_anchor.json")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0x1305)
    ap.add_argument("--max-captures", type=int, default=24)
    ap.add_argument("--census-only", action="store_true")
    ap.add_argument("--classes", default="t2,ple",
                    help="csv subset of {t2,ple,t6,t5,grmix}; a requested class "
                         "without an authored arm fails LOUD (never a silent skip)")
    args = ap.parse_args()
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    unknown = [c for c in classes if c not in ("t2", "ple", "t6", "t5", "grmix")]
    if unknown:
        log(f"FAIL: unknown classes {unknown}")
        return 2
    unauthored = [c for c in classes if c in ("t6", "t5", "grmix")]
    if unauthored:
        log(f"FAIL: classes {unauthored} have NO authored arm yet (issue 1326 "
            f"addendum 2; the synthetic-quant construction is the next prep lane) "
            f"- rerun with --classes t2,ple")
        return 2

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

    ple_rc = 0
    if "ple" in classes:
        ple_rc = capture_ple(engines, model, dev, anchors_dir, args.seed)
        if ple_rc != 0:
            return ple_rc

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
