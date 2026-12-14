"""MegaByte-style local decoder — from-spec torch reference (Issue 1332 T2,
arm C) + its toy-shape golden fixture.

The upstream repo @ `76f78a64` ships NO implementation of this arm (grep
zero: `decoder.py` carries the CPD head only). The architecture is the
TECH_REPORT §6.4 adaptation of MegaByte (Yu et al., NeurIPS 2023),
"adaptation choices, fixed before training from the paper's ratios":
slot-sliced global state, shared projection, previous-byte embedding
addition, patch-local Transformer, cross-patch attention to the previous
patch; modernised blocks (Pre-RMSNorm + SwiGLU + QK-Norm + RoPE) to match
CPD's block family; output head TIED to the local byte embedding; NO
direct byte-0 readout (the local model predicts all K bytes).

Spec-reading decisions this reference pins (the Rust port's contract —
the fixture verifies the Rust against THIS, never the paper):
  * step t predicts patch t+1's K bytes from patch t's trunk state h_t
    (the last CONFIRMED patch — CPD's own information discipline: h_{t+1}
    does not exist at generation time). Scored slots: (t, c) for
    t = 0..P-2, c = 0..K-1 → [b*(P-1)*K, 256] logits — the incumbent's
    exact scored byte set (bytes K..K*P of each row).
  * slot c's input = SharedProj(slice_c(h_t)) + previous-byte embedding;
    slice_c = h_t[c*D_G:(c+1)*D_G], D_G = d_model // K (remainder dims
    unused — their 320→106*3+2 pattern at d_model//K); the previous byte
    is byte c-1 of the SAME (predicted) patch, teacher-forced; slot 0
    uses a learned pad embedding ("a learned pad embedding at slot 0").
  * each block: Pre-RMSNorm → single qkv projection over
    [previous step's final states ; own K states] (cross-patch r=3 = the
    whole previous patch; cross keys carry RoPE positions K..2K-1, own
    keys+queries 0..K-1), QK-Norm per head, causal mask (own slot c sees
    all K cross keys + own slots 0..c), output projection + residual;
    then Pre-RMSNorm → SwiGLU FFN + residual. Biases everywhere (the
    CPD block family carries them).
  * final RMSNorm → tied head: logits_c = x_c @ E^T (E = the local byte
    embedding [256, D_L]).
  * torch-default init (Linear U(±1/√fan_in), Embedding N(0,1),
    RMSNorm 1), seed 1234 for the fixture.

Fixture layout (little-endian):
  magic "MEGAGLD1" | u32 d_model, K, d_g, d_l, d_ff, n_layers, n_heads |
  u32 b, P | f32 theta | f32 hidden [b*P*d_model] | u8 target [b*P*K] |
  f32 weights [total] (the MegaOffs order, documented below) |
  f32 logits_tf [b*(P-1)*K*256]

The weight order matches the Rust port's `MegaOffs` (to land in
riir_infer_bytepatch::megabyte):
  pad_emb [256*d_l] | byte_emb [256*d_l] |
  proj_w [d_l*d_g], proj_b [d_l] |
  per block: n1 [d_l], qkv_w [3dl*dl], qkv_b [3dl], q_norm [dh],
             k_norm [dh], proj_w [dl*dl], proj_b [dl], n2 [dl],
             gate_w [dff*dl], gate_b [dff], up_w [dff*dl], up_b [dff],
             down_w [dl*dff], down_b [dl] |
  norm [d_l]

All Linear weights are torch's native [out, in] row-major — copied
verbatim.

THIS FILE IS THE SPEC — committed beside the fixture it records. The 10M
config in the issue's prep record derives from the same ratios (D_G =
d_model//K at h=64; D_L the report's D_L/D_G ratio round-applied; 10
layers; 4 heads; d_ff = round(1.6*d_l) — the CPD family's ratio).

Recorded on amo (M5 Ultra, macOS 27.2.1), torch 2.15.0, seed 1234.
"""

import json
import os
import struct
import sys
from pathlib import Path

STAGE: dict = {}

import torch
import torch.nn as nn

OUT = Path(__file__).parent / "mega_golden.bin"
META = Path(__file__).parent / "mega_golden.meta.json"
GOUT = Path(__file__).parent / "mega_golden_grads.bin"
GMETA = Path(__file__).parent / "mega_golden_grads.meta.json"

# toy shape (the golden/gradcheck shape — small, exact)
D_MODEL, K, NLAYERS, NHEADS = 18, 3, 2, 3
D_G = D_MODEL // K  # 6; 18 = 6*3, remainder 0 unused at the toy
D_L = 24
D_FF = int(round(1.6 * D_L))  # 38
THETA = 10000.0
B, P = 2, 5  # patches per row


class MegaLocal(nn.Module):
    """The from-spec MegaByte-style local decoder (K slots, one previous
    patch of cross keys, teacher-forced)."""

    def __init__(self, d_model: int, k: int, d_g: int, d_l: int, d_ff: int,
                 n_layers: int, n_heads: int):
        super().__init__()
        assert d_l % n_heads == 0, "d_l must divide by n_heads"
        self.k = k
        self.d_g = d_g
        self.d_l = d_l
        self.d_ff = d_ff
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.dh = d_l // n_heads
        self.pad_emb = nn.Embedding(256, d_l)
        self.byte_emb = nn.Embedding(256, d_l)
        self.proj = nn.Linear(d_g, d_l)
        self.blocks = nn.ModuleList()
        for _ in range(n_layers):
            self.blocks.append(nn.ModuleDict({
                "n1": nn.RMSNorm(d_l),
                "qkv": nn.Linear(d_l, 3 * d_l),
                "q_norm": nn.RMSNorm(self.dh),
                "k_norm": nn.RMSNorm(self.dh),
                "proj": nn.Linear(d_l, d_l),
                "n2": nn.RMSNorm(d_l),
                "gate": nn.Linear(d_l, d_ff),
                "up": nn.Linear(d_l, d_ff),
                "down": nn.Linear(d_ff, d_l),
            }))
        self.norm = nn.RMSNorm(d_l)

    def rope_tables(self, device):
        """Own positions 0..K-1, cross keys K..2K-1; interleaved pairs
        ([f0,f1,f0,f1] — the CPD family's table convention), theta 10000."""
        half = self.dh // 2
        pos = torch.arange(2 * self.k, device=device, dtype=torch.float32)
        freqs = 1.0 / (
            10000.0 ** (torch.arange(half, device=device, dtype=torch.float32) / half)
        )
        ang = torch.outer(pos, freqs)  # [2K, half]
        cos = torch.cat([ang.cos(), ang.cos()], dim=-1)  # [2K, dh]
        sin = torch.cat([ang.sin(), ang.sin()], dim=-1)
        return cos, sin

    def rotate(self, x: torch.Tensor, cos, sin, pos_off: int, k: int) -> torch.Tensor:
        """x [b, H, n, dh] — rotate positions pos_off..pos_off+n-1 against
        the interleaved tables."""
        c = cos[pos_off:pos_off + k]  # [n, dh] — [:, :half] = per-pair angles
        s = sin[pos_off:pos_off + k]
        half = self.dh // 2
        x0, x1 = x[..., 0::2], x[..., 1::2]
        cc = c[:, :half]  # [n, half] (pairs share the angle)
        ss = s[:, :half]
        o0 = x0 * cc - x1 * ss
        o1 = x1 * cc + x0 * ss
        out = torch.empty_like(x)
        out[..., 0::2] = o0
        out[..., 1::2] = o1
        return out

    def forward(self, hidden: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """hidden [b, P, d_model]; target [b, P, K] bytes. Returns
        logits [b*(P-1)*K, 256]: slot (t, c) predicts target[t+1][c]."""
        b, p, _ = hidden.shape
        k = self.k
        d_l = self.d_l
        device = hidden.device
        cos, sin = self.rope_tables(device)
        slices = hidden.reshape(b, p, k, self.d_g)
        proj_all = self.proj(slices)  # [b, P, K, d_l] (per-patch slot inputs)
        prev_states = torch.zeros(b, k, d_l, device=device)
        all_logits = []
        for t in range(p - 1):
            tb = target[:, t + 1]  # [b, K] the patch being predicted
            # slot inputs: slot 0 = pad; slot c = emb(tb[c-1])
            slot_emb = torch.empty(b, k, d_l, device=device)
            slot_emb[:, 0:1, :] = self.pad_emb.weight[torch.zeros(
                b, 1, dtype=torch.long, device=device)]
            if k > 1:
                slot_emb[:, 1:, :] = self.byte_emb(tb[:, :-1].long())
            x = proj_all[:, t] + slot_emb  # [b, K, d_l]
            x = x.reshape(b * k, d_l)
            for bd in self.blocks:
                x = self.block_forward(x, prev_states, cos, sin, bd, b)
            x = self.norm(x)  # [b*K, d_l]
            x3 = x.reshape(b, k, d_l)
            prev_states = x3
            logits = torch.einsum("bkd,ed->bke", x3, self.byte_emb.weight)
            all_logits.append(logits)  # [b, K, 256]
        return torch.cat(all_logits, dim=0).reshape(b * (p - 1) * k, 256)

    def block_forward(self, x, prev_states, cos, sin, bd, b):
        k = self.k
        h = self.n_heads
        dh = self.dh
        d_l = self.d_l
        h1 = bd["n1"](x)  # [b*K, d_l]
        qkv = bd["qkv"](h1)
        q, k_own, v_own = qkv.chunk(3, dim=-1)  # each [b*K, d_l]
        if os.environ.get("MEGA_TRACE_STAGE") and "prevmax" not in STAGE:
            STAGE["prevmax"] = float(prev_states.abs().max())
            print("STAGE prevmax:", STAGE["prevmax"])
        prev_flat = prev_states.reshape(b * k, d_l)
        # the previous states ride the SAME qkv projection (q unused there)
        kv_prev = bd["qkv"](bd["n1"](prev_flat))
        k_prev, _q_unused, v_prev = kv_prev.chunk(3, dim=-1)
        if os.environ.get("MEGA_TRACE_STAGE") and "kall" not in STAGE:
            STAGE["kall_raw0"] = torch.cat(
                [k_prev, k_own], dim=0).reshape(b, 2 * k, d_l)[0, 0].tolist()
            STAGE["bias_kcols"] = bd["qkv"].bias[d_l:2 * d_l].tolist()
            STAGE["h1_is_zero"] = bool((h1 == 0).all().item()) if 'h1' in dir() else None
            print("STAGE kall_raw0:", STAGE["kall_raw0"])
            print("STAGE bias_kcols:", STAGE["bias_kcols"])
        k_all = torch.cat(
            [k_prev.reshape(b, k, d_l), k_own.reshape(b, k, d_l)], dim=1
        )
        v_all = torch.cat(
            [v_prev.reshape(b, k, d_l), v_own.reshape(b, k, d_l)], dim=1
        )
        qh = q.reshape(b, k, h, dh).transpose(1, 2)  # [b, H, K, dh]
        kh = k_all.reshape(b, 2 * k, h, dh).transpose(1, 2)  # [b, H, 2K, dh]
        vh = v_all.reshape(b, 2 * k, h, dh).transpose(1, 2)
        # QK-Norm (per head over dh)
        qh = bd["q_norm"](qh)
        kh = bd["k_norm"](kh)
        # RoPE: own q + own keys at 0..K-1; cross keys at K..2K-1
        if os.environ.get("MEGA_TRACE_STAGE") and "khn" not in STAGE:
            STAGE["khn_cross0"] = kh[0, 0, 0].tolist()
            STAGE["khn_own0"] = kh[0, 0, k].tolist()
            STAGE["v_cross0"] = vh[0, 0, 0].tolist()
            print("STAGE khn_cross0:", STAGE["khn_cross0"])
            print("STAGE khn_own0:", STAGE["khn_own0"])
            print("STAGE v_cross0:", STAGE["v_cross0"])
        qh = self.rotate(qh, cos, sin, 0, k)
        kh = torch.cat(
            [self.rotate(kh[..., :k, :], cos, sin, k, k),
             self.rotate(kh[..., k:, :], cos, sin, 0, k)],
            dim=-2,
        )
        att = qh @ kh.transpose(-1, -2) / (dh ** 0.5)  # [b, H, K, 2K]
        # causal: own slot c sees cross 0..K-1 + own 0..c
        mask = torch.ones(k, 2 * k, dtype=torch.bool, device=x.device)
        own = torch.tril(torch.ones(k, k, dtype=torch.bool, device=x.device))
        mask[:, :k] = True
        mask[:, k:] = own
        if os.environ.get("MEGA_TRACE_STAGE") and "scores" not in STAGE:
            STAGE["scores"] = att[0, 0, 0].tolist()
            print("STAGE scores0:", STAGE["scores"])
        att = att.masked_fill(~mask, float("-inf"))
        att = torch.softmax(att, dim=-1)
        if os.environ.get("MEGA_TRACE_STAGE") and "att" not in STAGE:
            STAGE["att"] = att[0, 0, 0].tolist()
            STAGE["qh0"] = qh[0, 0, 0].tolist()
            STAGE["kh0"] = kh[0, 0, 0].tolist()
            STAGE["kh_cross0"] = kh[0, 0, self.k].tolist()
            STAGE["kown_pre0"] = k_own[0].tolist()
            STAGE["knorm_pre0"] = kh[0, 0, self.k].tolist()
            print("STAGE att0:", STAGE["att"])
            print("STAGE qh0:", STAGE["qh0"])
            print("STAGE kh0:", STAGE["kh0"])
            print("STAGE khcross0:", STAGE["kh_cross0"])
            print("STAGE kown_pre0:", STAGE["kown_pre0"])
            print("STAGE knorm_pre0:", STAGE["knorm_pre0"])
        out = (att @ vh).transpose(1, 2).reshape(b * k, d_l)
        x = x + bd["proj"](out)
        if os.environ.get("MEGA_TRACE_STAGE") and "postatt" not in STAGE:
            STAGE["postatt"] = x.reshape(-1)[:8].tolist()
        h2 = bd["n2"](x)
        gate = bd["gate"](h2)
        up = bd["up"](h2)
        x = x + bd["down"](torch.nn.functional.silu(gate) * up)
        if os.environ.get("MEGA_TRACE_STAGE") and "postffn" not in STAGE:
            STAGE["postffn"] = x.reshape(-1)[:8].tolist()
            print("STAGE postatt:", STAGE["postatt"])
            print("STAGE postffn:", STAGE["postffn"])
        return x


def trace_mode(model, hidden, target):
    """Dump step-0 block-0 stage values (the Rust port's bisect aid)."""
    import os
    b, p = hidden.shape[0], hidden.shape[1]
    k, d_l = model.k, model.d_l
    d_g = model.d_g
    cos, sin = model.rope_tables(hidden.device)
    slices = hidden.reshape(b, p, k, d_g)
    proj_all = model.proj(slices)
    tb = target[:, 1]
    slot_emb = torch.empty(b, k, d_l)
    slot_emb[:, 0:1, :] = model.pad_emb(torch.zeros(b, 1, dtype=torch.long))
    slot_emb[:, 1:, :] = model.byte_emb(tb[:, :-1])
    x = (proj_all[:, 0] + slot_emb).reshape(b * k, d_l)
    out = {"x0": x.reshape(-1)[:8].tolist()}
    prev_states = torch.zeros(b, k, d_l)
    bd = model.blocks[0]
    h1 = bd["n1"](x)
    out["n1"] = h1.reshape(-1)[:8].tolist()
    qkv = bd["qkv"](h1)
    out["qkv_all"] = qkv.reshape(-1)[:8].tolist()
    # full attention sublayer + ffn via a one-block manual run
    x_run = x.clone()
    prev = torch.zeros(b, k, d_l)
    x2 = model.block_forward(x_run, prev, cos, sin, bd, b)
    out["block0_out"] = x2.reshape(-1)[:8].tolist()
    with open(Path(__file__).parent / "mega_trace.json", "w") as f:
        json.dump(out, f)
    print("trace written:", out["x0"][:3], out["block0_out"][:3])


def main():
    torch.manual_seed(1234)
    model = MegaLocal(D_MODEL, K, D_G, D_L, D_FF, NLAYERS, NHEADS)
    g = torch.Generator().manual_seed(7)
    hidden = torch.randn(B, P, D_MODEL, generator=g)
    target = torch.randint(0, 256, (B, P, K), generator=g, dtype=torch.uint8)

    model.eval()
    with torch.no_grad():
        logits = model(hidden, target.long())
        if os.environ.get("MEGA_TRACE"):
            trace_mode(model, hidden, target.long())
            return

    # weight export in the MegaOffs order
    parts: list[torch.Tensor] = [model.pad_emb.weight, model.byte_emb.weight,
                                 model.proj.weight, model.proj.bias]
    for bd in model.blocks:
        parts += [bd["n1"].weight, bd["qkv"].weight, bd["qkv"].bias,
                  bd["q_norm"].weight, bd["k_norm"].weight, bd["proj"].weight,
                  bd["proj"].bias, bd["n2"].weight, bd["gate"].weight,
                  bd["gate"].bias, bd["up"].weight, bd["up"].bias,
                  bd["down"].weight, bd["down"].bias]
    parts.append(model.norm.weight)
    flat = torch.cat([p.detach().reshape(-1) for p in parts])

    total = sum(p.numel() for p in parts)
    assert flat.numel() == total
    with open(OUT, "wb") as f:
        f.write(b"MEGAGLD1")
        for v in (D_MODEL, K, D_G, D_L, D_FF, NLAYERS, NHEADS, B, P):
            f.write(struct.pack("<I", v))
        f.write(struct.pack("<f", THETA))
        f.write(hidden.reshape(-1).to(torch.float32).numpy().tobytes())
        f.write(target.numpy().tobytes())
        f.write(flat.to(torch.float32).numpy().tobytes())
        f.write(logits.to(torch.float32).numpy().tobytes())

    meta = {
        "torch": torch.__version__,
        "seed": 1234,
        "shape": {"d_model": D_MODEL, "k": K, "d_g": D_G, "d_l": D_L,
                  "d_ff": D_FF, "n_layers": NLAYERS, "n_heads": NHEADS,
                  "b": B, "p": P},
        "weight_total": total,
        "logits": int(B * (P - 1) * K * 256),
    }
    META.write_text(json.dumps(meta, indent=2))
    print(f"recorded {OUT.name}: total={total} logits={meta['logits']}")


def main_grads():
    """The trainer backward's torch-autograd golden (the T2 arm-C cross-
    check, the T1 discipline): the SAME model/seed/inputs as the forward
    fixture, the trainer's loss (mean CE over the teacher-forced slots in
    the MEGA row order — slot (t, bi, c) → row (t*b + bi)*K + c), autograd
    backward, per-parameter grads in the MegaOffs order + the trunk-state
    gradient. fp32 (the Rust backward's dtype; the comparison band then
    measures implementation drift, not dtype drift)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(1234)
    model = MegaLocal(D_MODEL, K, D_G, D_L, D_FF, NLAYERS, NHEADS)
    g = torch.Generator().manual_seed(7)
    hidden = torch.randn(B, P, D_MODEL, generator=g)
    target = torch.randint(0, 256, (B, P, K), generator=g, dtype=torch.uint8)

    model.eval()
    hidden_rg = hidden.clone().requires_grad_(True)
    logits = model(hidden_rg, target.long())  # [b*(P-1)*K, 256], step-major

    # the trainer's loss — mean CE, labels in the MEGA row order
    labels = torch.empty(B * (P - 1) * K, dtype=torch.long)
    for t in range(P - 1):
        for bi in range(B):
            for c in range(K):
                labels[(t * B + bi) * K + c] = target[bi, t + 1, c]
    loss = F.cross_entropy(logits, labels, reduction="mean")
    loss.backward()

    # weight grads in the MegaOffs order (the same parts list as main())
    parts: list[torch.Tensor] = [model.pad_emb.weight, model.byte_emb.weight,
                                 model.proj.weight, model.proj.bias]
    for bd in model.blocks:
        parts += [bd["n1"].weight, bd["qkv"].weight, bd["qkv"].bias,
                  bd["q_norm"].weight, bd["k_norm"].weight, bd["proj"].weight,
                  bd["proj"].bias, bd["n2"].weight, bd["gate"].weight,
                  bd["gate"].bias, bd["up"].weight, bd["up"].bias,
                  bd["down"].weight, bd["down"].bias]
    parts.append(model.norm.weight)
    dparams = torch.cat([p.grad.detach().reshape(-1) for p in parts])
    assert dparams.numel() == sum(p.numel() for p in parts)
    assert all(p.grad is not None for p in parts), "every part must carry a grad"
    # the weights themselves (the Rust side rebuilds the model from them)
    flat = torch.cat([p.detach().reshape(-1) for p in parts])

    total = dparams.numel()
    assert hidden_rg.grad is not None and hidden_rg.grad.shape == hidden.shape
    dhidden = hidden_rg.grad.detach().reshape(-1)

    with open(GOUT, "wb") as f:
        f.write(b"MEGAGLDG1")
        for v in (D_MODEL, K, D_G, D_L, D_FF, NLAYERS, NHEADS, B, P):
            f.write(struct.pack("<I", v))
        f.write(struct.pack("<f", THETA))
        f.write(hidden.reshape(-1).to(torch.float32).numpy().tobytes())
        f.write(target.numpy().tobytes())
        f.write(flat.to(torch.float32).numpy().tobytes())
        f.write(dparams.to(torch.float32).numpy().tobytes())
        f.write(dhidden.to(torch.float32).numpy().tobytes())
        f.write(struct.pack("<f", float(loss.item())))

    GMETA.write_text(json.dumps({
        "torch": torch.__version__,
        "seed": 1234,
        "shape": {"d_model": D_MODEL, "k": K, "d_g": D_G, "d_l": D_L,
                  "d_ff": D_FF, "n_layers": NLAYERS, "n_heads": NHEADS,
                  "b": B, "p": P},
        "loss": float(loss.item()),
        "weight_total": total,
        "dhidden": int(B * P * D_MODEL),
        "loss_def": "mean CE over the teacher-forced slots, MEGA row order "
                    "(slot (t,bi,c) -> row (t*b+bi)*K+c); dparams in the "
                    "MegaOffs order; dhidden [b*P*d_model]",
    }, indent=2))
    print(f"recorded {GOUT.name}: total={total} loss={float(loss.item()):.6f}")


if __name__ == "__main__":
    if "--grads" in sys.argv:
        main_grads()
    else:
        main()
