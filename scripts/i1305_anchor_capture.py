# i1305 B0 real-bytes anchor capture (plan 643, the anti-circularity leg).
# Extends the PROVEN E:\qwen4-oracle_capture.py posture (same load path, same
# alloc_recurrent_states) - never hand-rolls the loader.
#
# CLASSES (issue 1326; --classes csv):
#   t2    - the plain LinearEXL3 signature anchors (Part B, always).
#   ple   - the PLE decode-chain arm (capture_ple, re-entry-1 class 3).
#   t6    - the GDN FUSED-CONV bundle arm (capture_t6, class 1): drives the real
#           module's BC_GatedDeltaNetSplit.run_bszN decode posture (bsz=1, R=1)
#           with a standalone GDNLayerState, LCG x / conv-state / recurrent-state;
#           the fused witness is s_qkv staying ZERO (the fused arm writes no fp32
#           qkv) beside non-zero conv_out/z - any s_qkv movement fails the run
#           (the unfused fallback fired; the anchor would misgrade).
#   t5    - the MoE coop dp4a arm (capture_t5, class 2): bsz=1/topk=8 through
#           BC_BlockSparseMLP.run_bszN with a fixed selected-expert set + LCG
#           routing weights; pre-zeroed slot statics then dumped (gu_g/gu_u,
#           act_out, d_out per slot + the merged row incl. the shared merge).
#   grmix - the T12 hc-mix arm (capture_grmix, class 4): ext.gr_mix over the
#           REAL module's proj_h/upx_h/w_h at R=1 in the three decode postures
#           (final-mixer / site fold / site wstreams-norm) + ext.hc_apply in the
#           identity / comb / xw-out forms (the immediate flush the fold arm
#           defers).
#
# Weight sourcing: T6/T5 record module KEYS (the amo oracle re-derives trellis /
# suh / svh from the pack via the load_site pattern, proven by the 11/11 T2
# battery); grmix dumps its transform-products directly (proj_h/upx_h/w_h are
# runtime transforms - cat(down,inject), the lane repack, the +1 norm fold).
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


class _FakeRecurrentCache:
    """The minimal stand-in for the cache object GatedDeltaNet.forward reads
    (rsg[0].cache.get_recurrent_layer((layer_idx, instance))). Holds one
    pre-built GDNLayerState."""

    def __init__(self, rsl):
        self._rsl = rsl

    def get_recurrent_layer(self, _key):
        return self._rsl


class _FakeRecurrentState:
    """The minimal recurrent-state group entry (only .exported and .cache are
    read on the decode path)."""

    exported = False

    def __init__(self, rsl):
        self.cache = _FakeRecurrentCache(rsl)


def lcg_seed_arr(seed, n):
    """Deterministic fp32-unit stream in [-1, 1] from an explicit per-arm seed
    (arms stay order-independent; the T2 Part-B stream is order-stamped instead)."""
    state = (seed * 0x9E3779B97F4A7C15 + 0x13051305) & 0xFFFFFFFFFFFFFFFF
    vals = []
    for _ in range(n):
        state = (state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        vals.append(((state >> 11) / float(1 << 53)) * 2.0 - 1.0)
    return vals


def _module_key(mod):
    k = getattr(mod, "key", None)
    if k is None:
        k = getattr(getattr(mod, "inner", None), "key", None)
    return str(k) if k is not None else "?"


def capture_t6(engines_unused, model, dev, anchors_dir, seed):
    """The T6 fused-conv bundle arm (issue 1326 class 1, plan 643 stage-1 T6).
    Drives the REAL GDN layer's BC decode path at bsz=1/R=1 with crafted inputs;
    captures conv_out (bf16), the z static (fp32), the conv-state ring row
    (pre/post) and the scan's recurrent-state row. The amo oracle replays via
    the fused-conv transcription (i1305_t6_numpy run_bundle + fused_conv1d_step)
    against the pack-re-derived qkv/z trellis - byte-exactness grades the
    mgemm ksplit AND the __expf conv-SiLU emulation on real bytes."""
    import exllamav3
    try:
        from exllamav3.ext import exllamav3_ext as ext
    except ImportError:
        import exllamav3.ext.exllamav3_ext as ext
    from exllamav3.modules.gated_delta_net import GDNLayerState
    from exllamav3.util.tensor import g_tensor_cache

    if os.environ.get("EXL3_GDN_FUSE_CONV", "1") == "0":
        log("FAIL t6: EXL3_GDN_FUSE_CONV=0 disarms the fused path - unset it")
        return 2

    gdn = None
    for m in model.modules:
        if getattr(m, "bc_split", False) and getattr(m, "multi_qkvz", None) is not None:
            gdn = m
            break
    if gdn is None:
        names = []
        for m in model.modules:
            if getattr(m, "bc_split", False):
                names.append((str(getattr(m, "key", "?")),
                              "no-bundle" if getattr(m, "multi_qkvz", None) is None else "?"))
        log(f"FAIL t6: no GDN layer with a qkvz bundle; split layers found: {names[:8]}")
        return 2

    f = int(gdn.fdim_qkv)
    nv, hv = int(gdn.num_v_heads), int(gdn.v_head_dim)
    hidden = int(gdn.hidden_size)
    conv_k = int(gdn.conv_kernel_size)
    mq = gdn.multi_qkvz
    log(f"T6 layer key={gdn.key!r} f={f} nv={nv} hv={hv} conv_k={conv_k} "
        f"bundle slices={mq.num_slices} width={mq.width} K={mq.K}")

    # Standalone recurrent state (the meta-device constructor -> alloc on dev).
    rsl = GDNLayerState(gdn, max_batch_size=1, max_history=1, cache_id=0,
                        state_dtype=torch.half)
    rsl.alloc(dev)
    conv_state, recurrent_state = rsl.get_state_tensors()
    win = int(conv_state.size(2))

    # Crafted, deterministic state: LCG-fill conv ring row 0 (bf16) and
    # recurrent-state pool row 0 (half) - zeros would hide the state taps.
    cs_row = torch.tensor(lcg_seed_arr(seed ^ 0x736, win * f), dtype=torch.float32,
                          device=dev).to(torch.bfloat16).view(1, f, win).contiguous()
    conv_state[0].copy_(cs_row[0])
    rs_row = torch.tensor(lcg_seed_arr(seed ^ 0x737, recurrent_state[0].numel()),
                          dtype=torch.float32, device=dev).to(torch.half)
    recurrent_state[0].copy_(rs_row.view(recurrent_state[0].shape))
    conv_state_pre = conv_state[0].detach().clone().contiguous()
    recurrent_state_pre = recurrent_state[0].detach().clone().contiguous()

    x = torch.tensor(lcg_seed_arr(seed ^ 0x738, hidden), dtype=torch.float32,
                     device=dev).to(torch.half).view(1, 1, hidden).contiguous()

    # Pre-fetch + zero the shared slot statics (per-device g_tensor_cache keys;
    # _bc_configure_slot's get() with identical args returns these same tensors).
    # The KEY form must match the module's own device spelling or the cache
    # allocates fresh tensors and the witness false-fails green-zero.
    gdev = gdn.device
    s_qkv = g_tensor_cache.get(gdev, (1, 1, f), torch.float, "s_qkv")
    s_z = g_tensor_cache.get(gdev, (1, 1, nv, hv), torch.float, "s_z")
    s_conv = g_tensor_cache.get(gdev, (1, 1, f), torch.bfloat16, "s_conv")
    s_qkv.zero_()
    s_z.zero_()
    s_conv.zero_()

    params = {
        "recurrent_states": [_FakeRecurrentState(rsl)],
        "recurrent_slots": torch.tensor([0], dtype=torch.int32, device=dev),
        "recurrent_slots_scan": torch.tensor([0], dtype=torch.int32, device=dev),
    }
    with torch.no_grad():
        y = gdn.forward(x, params)
    if isinstance(y, tuple):
        y = y[0]

    # Fused witness: the fused arm writes NO fp32 qkv - a zero s_qkv beside
    # non-zero conv_out/z proves the fused launch fired; any s_qkv movement is
    # the unfused fallback (exl3_mgemm_gr) - the anchor would misgrade.
    qkv_moved = float(s_qkv.abs().max().item())
    conv_moved = float(s_conv.abs().max().item())
    z_moved = float(s_z.abs().max().item())
    y_moved = float((y.float() - 0).abs().max().item())
    cs_moved = float((conv_state[0].float() - conv_state_pre.float()).abs().max().item())
    rs_moved = float((recurrent_state[0].float() - recurrent_state_pre.float()).abs().max().item())
    if qkv_moved != 0.0:
        log(f"FAIL t6: s_qkv moved {qkv_moved:.3g} - the UNFUSED fallback ran "
            f"(fuse predicate declined; check dtype/contiguity posture)")
        return 2
    for nm, v in (("conv_out", conv_moved), ("s_z", z_moved), ("y", y_moved),
                  ("conv_state", cs_moved), ("recurrent_state", rs_moved)):
        if v == 0.0:
            log(f"FAIL t6 green-zero: {nm} delta 0")
            return 2
    log(f"t6 fused witness GREEN: qkv=0, conv |d|max {conv_moved:.4g}, z |d|max "
        f"{z_moved:.4g}, state |d|max {cs_moved:.4g}")

    saved = {}
    def dump(name, t):
        p = os.path.join(anchors_dir, name + ".bin")
        t.detach().cpu().contiguous().numpy().tofile(p)
        saved[name] = {"shape": list(t.shape), "dtype": str(t.dtype), "file": name + ".bin"}

    dump("t6_x", x)
    dump("t6_y", y)
    dump("t6_conv_w", gdn.conv1d_weight_flat)
    if gdn.conv1d_bias is not None:
        dump("t6_conv_bias", gdn.conv1d_bias)
    dump("t6_conv_state_pre", conv_state_pre)
    dump("t6_conv_state_post", conv_state[0].detach().contiguous())
    dump("t6_recurrent_state_pre", recurrent_state_pre)
    dump("t6_recurrent_state_post", recurrent_state[0].detach().contiguous())
    dump("t6_z_out", s_z)
    dump("t6_conv_out", s_conv)
    dump("t6_qkv_witness", s_qkv)
    meta = {"class": "t6_gdn_fused_bundle", "module_key": str(gdn.key),
            "hidden_size": hidden, "fdim_qkv": f, "num_v_heads": nv,
            "v_head_dim": hv, "conv_kernel_size": conv_k, "conv_win": win,
            "conv_bias": gdn.conv1d_bias is not None,
            "bundle": {"num_slices": int(mq.num_slices), "width": int(mq.width),
                       "K": str(mq.K), "mcg": bool(mq.mcg), "mul1": bool(mq.mul1)},
            "qkv_key": _module_key(gdn.qkv_proj), "z_key": _module_key(gdn.z_proj),
            "o_key": _module_key(gdn.o_proj),
            "qkv_K": str(gdn.qkv_proj.inner.K), "z_K": str(gdn.z_proj.inner.K),
            "beta_scale": float(gdn.beta_scale),
            "state_dtype": "torch.half", "max_history": 1,
            "seed": hex(seed ^ 0x736),
            "dmax": {"qkv": qkv_moved, "conv": conv_moved, "z": z_moved,
                     "y": y_moved, "conv_state": cs_moved, "recurrent_state": rs_moved},
            "tensors": saved}
    with open(os.path.join(anchors_dir, "t6_anchor.json"), "w", encoding="utf-8") as fjson:
        json.dump(meta, fjson, indent=1)
    log(f"T6 capture complete: {len(saved)} tensors + t6_anchor.json")
    return 0


def capture_t5(engines_unused, model, dev, anchors_dir, seed):
    """The T5 MoE coop dp4a arm (issue 1326 class 2, plan 643 stage-2 T5).
    bsz=1 / topk=8 through BC_BlockSparseMLP.run_bszN - the decode twin the
    premise pins name (exl3_moe_coop.cu:184 bsz==1 unconditional). Fixed
    selected-expert set (0..topk-1) + LCG routing weights; the slot statics are
    pre-zeroed then dumped (gu_g/gu_u rows, act_out rows, d_out rows + the
    merged row incl. the sigmoid-gated shared merge). Expert/shared weights are
    re-derived amo-side from the pack via the recorded keys (the T2 battery's
    proven load_site pattern - the routed experts carry per-expert pack keys,
    proven by sig00/sig01)."""
    moe = None
    for m in model.modules:
        if (getattr(m, "bc", None) is not None and getattr(m, "gates", None)
                and getattr(m, "ups", None) and getattr(m, "downs", None)
                and getattr(m, "support_bc_bszn", False)
                and getattr(m, "experts_cfg", None) is not None):
            moe = m
            break
    if moe is None:
        log("FAIL t5: no BlockSparseMLP with a fused BC class + slot cfg found")
        return 2

    topk = int(moe.num_experts_per_tok)
    hidden = int(moe.hidden_size)
    cfg = moe.experts_cfg
    I = int(cfg.interm_g.shape[-1])
    Ho = int(cfg.out_d.shape[-1])
    used = topk  # slots = bsz * topk, bsz = 1
    dump_rows = 16  # power-of-2 margin above `used`; pre-zeroed so written rows self-identify
    log(f"T5 layer key={moe.key!r} topk={topk} hidden={hidden} I={I} Ho={Ho} "
        f"sh_coop={moe.shared_coop_ok()} K_gu={moe.multi_up.K} K_d={moe.multi_down.K}")

    sel = torch.arange(topk, dtype=torch.int64, device=dev).view(1, topk).contiguous()
    rw = torch.tensor(lcg_seed_arr(seed ^ 0x739, topk), dtype=torch.float32,
                      device=dev).to(torch.half).view(1, topk).contiguous()
    y = torch.tensor(lcg_seed_arr(seed ^ 0x73a, hidden), dtype=torch.float32,
                     device=dev).to(torch.half).view(1, hidden).contiguous()

    # Pre-zero the slot statics so post-run dumps contain only kernel-written rows.
    cfg.yh.zero_()
    cfg.interm_g.zero_()
    cfg.interm_u.zero_()
    cfg.interm_a.zero_()
    cfg.out_d.zero_()
    cfg.out_d2.zero_()
    cfg.out_bszn.zero_()

    with torch.no_grad():
        moe.bc.run_bszN(y, sel, rw)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)

    merged_moved = float(cfg.out_bszn[:1].abs().max().item())
    act_moved = float(cfg.interm_a[:used].abs().max().item())
    if merged_moved == 0.0 or act_moved == 0.0:
        log(f"FAIL t5 green-zero: merged {merged_moved:.3g}, act {act_moved:.3g}")
        return 2
    log(f"t5 witness GREEN: merged |d|max {merged_moved:.4g}, act |d|max {act_moved:.4g}")

    saved = {}
    def dump(name, t):
        p = os.path.join(anchors_dir, name + ".bin")
        t.detach().cpu().contiguous().numpy().tofile(p)
        saved[name] = {"shape": list(t.shape), "dtype": str(t.dtype), "file": name + ".bin"}

    dump("t5_x", y)
    dump("t5_sel", sel)
    dump("t5_rw", rw)
    dump("t5_yh_witness", cfg.yh[:dump_rows])
    dump("t5_gu_g", cfg.interm_g[:dump_rows])
    dump("t5_gu_u", cfg.interm_u[:dump_rows])
    dump("t5_act_out", cfg.interm_a[:dump_rows])
    dump("t5_d_out", cfg.out_d[:dump_rows])
    dump("t5_merged", cfg.out_bszn[:1])

    sel_ids = [int(v) for v in sel[0].tolist()]
    def eng(entry):
        inner = getattr(entry, "inner", entry)
        row = {"key": _module_key(entry),
               "quant": str(getattr(entry, "quant_type", None)
                            or getattr(inner, "quant_type", None))}
        # fp16 linears carry no K/mcg probes (the shared gate is the fp16 class)
        if hasattr(inner, "K"):
            row.update({"K": str(inner.K),
                        "mcg": bool(getattr(inner, "mcg", False)),
                        "mul1": bool(getattr(inner, "mul1", False)),
                        "in_features": int(inner.in_features),
                        "out_features": int(inner.out_features)})
        return row
    experts = []
    for e in sel_ids:
        experts.append({"id": e, "gate": eng(moe.gates[e]), "up": eng(moe.ups[e]),
                        "down": eng(moe.downs[e])})
    sh = None
    if getattr(moe, "shared_experts", None):
        def proj(name):
            p = getattr(moe.shared_experts, name, None)
            return eng(p) if p is not None else None
        sh = {"gate": proj("gate_proj"), "up": proj("up_proj"), "down": proj("down_proj"),
              "gate_lin": eng(moe.shared_gate) if getattr(moe, "shared_gate", None) else None}
    meta = {"class": "t5_moe_coop_dp4a", "module_key": str(moe.key),
            "topk": topk, "hidden_size": hidden, "I": I, "Ho": Ho,
            "num_experts": int(moe.num_experts),
            "selected": sel_ids, "rw": [round(float(v), 8) for v in rw[0].tolist()],
            "activation_fn": str(moe.activation_fn), "act_limit": float(moe.act_limit),
            "sh_coop": bool(moe.shared_coop_ok()),
            "K_gu": str(moe.multi_up.K), "K_d": str(moe.multi_down.K),
            "gu_mcg": bool(moe.multi_up.mcg), "gu_mul1": bool(moe.multi_up.mul1),
            "down_mcg": bool(moe.multi_down.mcg), "down_mul1": bool(moe.multi_down.mul1),
            "dump_rows": dump_rows, "used_rows": used,
            "row_order": "slot = t*topk + j assumed (graded per-slot by the amo oracle)",
            "shared": sh, "experts": experts,
            "seed": hex(seed ^ 0x739),
            "dmax": {"merged": merged_moved, "act": act_moved},
            "tensors": saved}
    with open(os.path.join(anchors_dir, "t5_anchor.json"), "w", encoding="utf-8") as fjson:
        json.dump(meta, fjson, indent=1)
    log(f"T5 capture complete: {len(saved)} tensors + t5_anchor.json")
    return 0


def capture_grmix(engines_unused, model, dev, anchors_dir, seed):
    """The T12 hc-mix arm (issue 1326 class 4, plan 643 stage-4 T12). Drives
    ext.gr_mix directly over the REAL module's proj_h / upx_h / w_h at R=1 in
    the three decode postures - final-mixer (post=None), site FOLD (y_prev/
    post_prev given, streams updated in place), site wstreams-norm - plus
    ext.hc_apply in the identity / comb / xw-out forms (the immediate flush the
    fold arm defers; the mul+add-vs-fma law). The rsqrtf + fold-chain classes
    this anchors are graded amo-side by the T12 oracle + vendor_hc arm."""
    import exllamav3
    try:
        from exllamav3.ext import exllamav3_ext as ext
    except ImportError:
        import exllamav3.ext.exllamav3_ext as ext

    hc = None
    for m in model.modules:
        if (hasattr(m, "proj_h") and hasattr(m, "upx_h") and hasattr(m, "w_h")
                and hasattr(m, "rms_eps")):
            hc = m
            break
    if hc is None:
        log("FAIL grmix: no hyperconnections module with proj_h/upx_h/w_h found")
        return 2

    H = int(hc.hc_mult)
    D = int(hc.hidden_size)
    LR = int(hc.upx_h.size(2))
    proj_m = int(hc.proj_m)
    use_combine = bool(hc.use_combine)
    eps = float(hc.rms_eps)
    R = 1
    log(f"grmix module key={hc.key!r} H={H} D={D} LR={LR} proj_m={proj_m} "
        f"use_combine={use_combine} eps={eps:.3g}")
    if H != 4:
        log(f"FAIL grmix: hc_mult {H} != 4 (the kernel's H = 4 only law)")
        return 2

    streams0 = torch.tensor(lcg_seed_arr(seed ^ 0x73b, R * H * D), dtype=torch.float32,
                            device=dev).view(R, H, D).contiguous()
    fn_full = hc.proj_h[:proj_m].contiguous()
    fn_lr = hc.proj_h[:LR].contiguous()

    saved = {}
    def dump(name, t):
        p = os.path.join(anchors_dir, name + ".bin")
        t.detach().cpu().contiguous().numpy().tofile(p)
        saved[name] = {"shape": list(t.shape), "dtype": str(t.dtype), "file": name + ".bin"}

    postures = {}

    # A: final-mixer DEC (post=None, no fold inputs) - the plain dots+finalize.
    fnA = fn_lr if use_combine else fn_full
    sA = streams0.clone()
    dotsA = torch.zeros((R, fnA.size(0) + 1, H), dtype=torch.float32, device=dev)
    mixedA = torch.zeros((R, D), dtype=torch.half, device=dev)
    ext.gr_mix(sA, None, fnA, hc.upx_h, hc.w_h, eps, dotsA, None, mixedA, None, None)
    postures["A"] = {"form": "dec_final_mixer", "fn_rows": int(fnA.size(0)), "post": False}
    dump("grmix_A_streams", sA)
    dump("grmix_A_dots", dotsA)
    dump("grmix_A_mixed", mixedA)
    if float(mixedA.abs().max().item()) == 0.0:
        log("FAIL grmix green-zero: posture A mixed is zero")
        return 2

    # B: site FOLD (y_prev/post_prev given; streams updated IN PLACE).
    fnB = fn_full
    postB = torch.zeros((R, H), dtype=torch.float32, device=dev) if use_combine else None
    y_prevB = torch.tensor(lcg_seed_arr(seed ^ 0x73c, R * D), dtype=torch.float32,
                           device=dev).view(R, D).contiguous()
    post_prevB = torch.tensor(lcg_seed_arr(seed ^ 0x73d, R * H), dtype=torch.float32,
                              device=dev).view(R, H).contiguous()
    sB = streams0.clone()
    dotsB = torch.zeros((R, fnB.size(0) + 1, H), dtype=torch.float32, device=dev)
    mixedB = torch.zeros((R, D), dtype=torch.half, device=dev)
    ext.gr_mix(sB, None, fnB, hc.upx_h, hc.w_h, eps, dotsB, postB, mixedB,
               y_prevB, post_prevB)
    postures["B"] = {"form": "dec_site_fold", "fn_rows": int(fnB.size(0)),
                     "post": use_combine}
    dump("grmix_B_streams_after", sB)
    dump("grmix_B_y_prev", y_prevB)
    dump("grmix_B_post_prev", post_prevB)
    dump("grmix_B_dots", dotsB)
    dump("grmix_B_mixed", mixedB)
    if postB is not None:
        dump("grmix_B_post", postB)
        if float(postB.abs().max().item()) == 0.0:
            log("FAIL grmix green-zero: posture B post is zero")
            return 2
    fold_moved = float((sB - streams0).abs().max().item())
    if fold_moved == 0.0:
        log("FAIL grmix green-zero: posture B streams unmoved (fold did not write back)")
        return 2

    # C: site wstreams-norm (weighted-copy posture; no fold inputs).
    wsC = torch.tensor(lcg_seed_arr(seed ^ 0x73e, R * H * D), dtype=torch.float32,
                       device=dev).view(R, H, D).contiguous()
    sC = streams0.clone()
    dotsC = torch.zeros((R, fnB.size(0) + 1, H), dtype=torch.float32, device=dev)
    mixedC = torch.zeros((R, D), dtype=torch.half, device=dev)
    postC = torch.zeros((R, H), dtype=torch.float32, device=dev) if use_combine else None
    ext.gr_mix(sC, wsC, fnB, hc.upx_h, hc.w_h, eps, dotsC, postC, mixedC, None, None)
    postures["C"] = {"form": "dec_site_wsnorm", "fn_rows": int(fnB.size(0)),
                     "post": use_combine}
    dump("grmix_C_wstreams", wsC)
    dump("grmix_C_streams", sC)
    dump("grmix_C_dots", dotsC)
    dump("grmix_C_mixed", mixedC)
    if postC is not None:
        dump("grmix_C_post", postC)
    if float(dotsC.abs().max().item()) == 0.0:
        log("FAIL grmix green-zero: posture C dots are zero")
        return 2

    # hc_apply: the immediate flush forms (identity / comb / xw-out).
    def apply_form(tag, with_comb, with_xw):
        xh = torch.tensor(lcg_seed_arr(seed ^ (0x73f + ord(tag[0])), R * H * D),
                          dtype=torch.float32, device=dev).view(R, H, D).contiguous()
        yv = torch.tensor(lcg_seed_arr(seed ^ (0x640 + ord(tag[0])), R * D),
                          dtype=torch.float32, device=dev).to(torch.half).view(R, D).contiguous()
        pv = torch.tensor(lcg_seed_arr(seed ^ (0x641 + ord(tag[0])), R * H),
                          dtype=torch.float32, device=dev).view(R, H).contiguous()
        xh_pre = xh.detach().clone()
        comb = None
        if with_comb:
            comb = torch.tensor(lcg_seed_arr(seed ^ (0x642 + ord(tag[0])), R * H * H),
                                dtype=torch.float32, device=dev).view(R, H, H).contiguous()
        wn = hc.w_h if with_xw else None
        xw = torch.zeros((R, H, D), dtype=torch.float32, device=dev) if with_xw else None
        ext.hc_apply(xh, yv, pv, comb, wn, xw)
        dump(f"grmix_apply_{tag}_x_pre", xh_pre)
        dump(f"grmix_apply_{tag}_y", yv)
        dump(f"grmix_apply_{tag}_post", pv)
        dump(f"grmix_apply_{tag}_x_after", xh)
        if comb is not None:
            dump(f"grmix_apply_{tag}_comb", comb)
        if xw is not None:
            dump(f"grmix_apply_{tag}_xw", xw)
            if float(xw.abs().max().item()) == 0.0:
                log(f"FAIL grmix green-zero: hc_apply {tag} xw out is zero")
                return 2
        moved = float((xh.float() - xh_pre.float()).abs().max().item())
        if moved == 0.0:
            log(f"FAIL grmix green-zero: hc_apply {tag} x unmoved")
            return 2
        postures[f"apply_{tag}"] = {"comb": with_comb, "xw": with_xw, "dmax": moved}
        return 0

    for rc in (apply_form("id", False, False), apply_form("comb", True, False),
               apply_form("xw", False, True)):
        if rc != 0:
            return rc

    dump("grmix_fn", fn_full)
    dump("grmix_fn_lr", fn_lr)
    dump("grmix_upx", hc.upx_h)
    dump("grmix_w", hc.w_h)
    dump("grmix_streams_base", streams0)
    meta = {"class": "t12_grmix_decode", "module_key": str(hc.key),
            "H": H, "D": D, "LR": LR, "rank": int(getattr(hc, "rank", -1)),
            "proj_m": proj_m, "use_combine": use_combine, "rms_eps": eps,
            "R": R, "postures": postures,
            "seed": hex(seed ^ 0x73b), "tensors": saved}
    with open(os.path.join(anchors_dir, "grmix_anchor.json"), "w", encoding="utf-8") as fjson:
        json.dump(meta, fjson, indent=1)
    log(f"grmix capture complete: {len(saved)} tensors + grmix_anchor.json")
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
    unauthored = [c for c in classes if c not in ("t2", "ple", "t6", "t5", "grmix")]
    if unauthored:
        log(f"FAIL: unknown classes {unauthored}")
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
    for cls in ("t6", "t5", "grmix"):
        if cls not in classes:
            continue
        rc = {"t6": capture_t6, "t5": capture_t5, "grmix": capture_grmix}[cls](
            engines, model, dev, anchors_dir, args.seed)
        if rc != 0:
            return rc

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
