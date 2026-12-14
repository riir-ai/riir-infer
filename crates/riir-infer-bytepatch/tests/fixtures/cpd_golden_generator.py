"""CPD parity-golden generator (Issue 1332 T1).

Records the fixture `tests/fixtures/cpd_golden.bin` FROM the pinned
upstream: CroudGoat/cloudgoat-pixel-decoder @
`76f78a64cb78e09d49c6069d4544af7afd7ee8dd` (MIT). The clone must sit at
`<repo>/.raw/cloudgoat-pixel-decoder` at that pin (the runtime test reads
the fixture, never the upstream).

Run from the crate dir:
    .raw/cloudgoat-pixel-decoder clone at the pin, then
    /path/to/venv/bin/python tests/fixtures/cpd_golden_generator.py

The fixture layout (little-endian):
  magic "CPDGOLD1" | u32 d_model, d_dec, patch_size, n_layers, window,
  n_heads, d_ff, max_pos | f32 theta | u8 utf8_default | u32 b, L |
  f32 hidden [b*L*d_model] | u8 target [b*L*K] |
  f32 weights [total] (in the runtime's CpdOffs order, documented below) |
  f32 logits_tf [b*(L-1)*K*256] | f32 logits_inc [same] |
  u8 patch_greedy [b*K] | f32 logits_greedy [b*K*256]

The weight order matches `riir_infer_bytepatch::cpd::CpdOffs`:
  byte_emb [257*dd] | cond_norm [dm] | proj_c[K] each [dm*dd] |
  per block: n1 [dd], qkv_w [3dd*dd], qkv_b [3dd], q_norm [dh], k_norm [dh],
             proj_w [dd*dd], proj_b [dd], n2 [dd], gate_w [dff*dd],
             gate_b [dff], up_w [dff*dd], up_b [dff], down_w [dd*dff],
             down_b [dd] |
  norm [dd] | r_head_w [256*dm], r_head_b [256] | gb_heads[K-1] each
  ([256*dd], [256])

All Linear weights are torch's native [out, in] row-major — copied
verbatim. The greedy pass drives step_generate with temperature=0 and
utf8_mask=True (the model's own logits; the walk is validated for UTF-8
validity by the Rust gate, not here).

Recorded on amo (M5 Ultra, macOS 27.2.1), torch 2.15.0, seed 1234.
"""

import struct
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[4]  # .../riir-infer
sys.path.insert(0, str(REPO / ".raw" / "cloudgoat-pixel-decoder"))

from cloudgoat_pixel_decoder import CloudGoatPixelDecoder  # noqa: E402

OUT = Path(__file__).parent / "cpd_golden.bin"

D_MODEL, D_DEC, K, NLAYERS, WINDOW, NHEADS = 16, 16, 3, 2, 4, 4
D_FF = int(round(1.6 * D_DEC))  # 26, the upstream default
THETA, MAX_POS = 10000.0, 64
B, L = 2, 7

torch.manual_seed(1234)
dec = CloudGoatPixelDecoder(
    d_model=D_MODEL,
    d_dec=D_DEC,
    patch_size=K,
    n_layers=NLAYERS,
    window=WINDOW,
    n_heads=NHEADS,
    d_ff=D_FF,
    theta=THETA,
    max_pos=MAX_POS,
    utf8_mask=True,
)
dec.eval()

g = torch.Generator().manual_seed(7)
hidden = torch.randn(B, L, D_MODEL, generator=g)
target = torch.randint(0, 256, (B, L, K), generator=g)

# torch 2.15 note: the upstream indexes cached tables with plain list
# sequences, which raises on non-contiguous views under the deprecated
# indexing path — every tensor passed into the decoder is made contiguous.
hidden = hidden.contiguous()
target = target.contiguous()

with torch.no_grad():
    logits_tf = dec(hidden, target)
    logits_inc = dec.forward_incremental(hidden, target)

    # greedy masked generation: prime on patch 0, then step with the
    # trunk states of patches 0..L-2 (no teacher — the mask + argmax walk)
    cache = dec.new_cache()
    dec.prime(cache, hidden[:, :1], target[:, :1])
    patches = []
    logits_cols = []
    for t in range(L - 1):
        patch, logits = dec.step_generate(
            hidden[:, t].contiguous(),
            target[:, t, K - 1].contiguous(),
            cache,
            temperature=0.0,
            top_k=0,
            utf8_mask=True,
        )
        patches.append(patch)
        logits_cols.append(logits)
    patch_greedy = torch.stack(patches, dim=1)  # [B, L-1, K]
    logits_greedy = torch.stack(logits_cols, dim=1)  # [B, L-1, K, 256]
    # keep the FIRST generated patch's logits for the fixture (b*K rows)
    logits_greedy_first = logits_greedy[:, 0]  # [B, K, 256]
    patch_greedy_first = patch_greedy[:, 0]  # [B, K]

# ── weights in the runtime's CpdOffs order ──
sd = dec.state_dict()


def flat(name):
    return sd[name].detach().cpu().contiguous().view(-1)


dh = D_DEC // NHEADS
order = [flat("byte_emb.weight"), flat("cond_norm.weight")]
order += [flat(f"proj_c.{c}.weight") for c in range(K)]
for i in range(NLAYERS):
    p = f"blocks.{i}."
    order += [
        flat(p + "n1.weight"),
        flat(p + "qkv.weight"),
        flat(p + "qkv.bias"),
        flat(p + "q_norm.weight"),
        flat(p + "k_norm.weight"),
        flat(p + "proj.weight"),
        flat(p + "proj.bias"),
        flat(p + "n2.weight"),
        flat(p + "gate.weight"),
        flat(p + "gate.bias"),
        flat(p + "up.weight"),
        flat(p + "up.bias"),
        flat(p + "down.weight"),
        flat(p + "down.bias"),
    ]
order += [flat("norm.weight"), flat("r_head.weight"), flat("r_head.bias")]
for i in range(K - 1):
    order += [flat(f"gb_heads.{i}.weight"), flat(f"gb_heads.{i}.bias")]
weights = torch.cat(order)

buf = bytearray()
buf += b"CPDGOLD1"
for v in (D_MODEL, D_DEC, K, NLAYERS, WINDOW, NHEADS, D_FF, MAX_POS, B, L):
    buf += struct.pack("<I", v)
buf += struct.pack("<f", THETA)
buf += struct.pack("<B", 1)  # utf8_mask_default = True
buf += hidden.detach().cpu().contiguous().view(-1).numpy().astype("<f4").tobytes()
buf += target.detach().cpu().numpy().astype("uint8").tobytes()
buf += weights.numpy().astype("<f4").tobytes()
buf += logits_tf.detach().cpu().contiguous().view(-1).numpy().astype("<f4").tobytes()
buf += logits_inc.detach().cpu().contiguous().view(-1).numpy().astype("<f4").tobytes()
buf += patch_greedy_first.detach().cpu().numpy().astype("uint8").tobytes()
buf += (
    logits_greedy_first.detach().cpu().contiguous().view(-1).numpy().astype("<f4").tobytes()
)

OUT.write_bytes(buf)
print(f"wrote {OUT} ({len(buf)} bytes)")
print(f"torch {torch.__version__}, weights {weights.numel()} f32")
print(f"logits_tf max |v|: {logits_tf.abs().max().item():.4f}")
