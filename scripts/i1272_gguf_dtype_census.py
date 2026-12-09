#!/usr/bin/env python3
"""Tensor-dtype census over a GGUF header (i1272/i1243 loader-coverage guard, v2).

v2 scoping (measured): bartowski Q4_K_M carries Q4_0 tensors ONLY in the
excluded MTP tail (blk.64 = block_count − nextn_predict_layers), which the
dense session never reads (`for i in 0..n_layer`, qwen38_dense_cubecl.rs:120;
the unsloth refusal hit blk.1 = main stream, confirming the read scope).
The refusal therefore covers the MAIN-STREAM namespace only:
  blk.<i>.* with i < n_main · token_embd.* · output.* · norms outside blk tail.
The excluded tail (blk.{n_main}.* / names carrying a `nextn` component) is
censused and REPORTED, never refused (the tail never decodes).

Allowlist = the loader enumeration (1269 base + the i1272 IQ lane,
`f5e28b65`): {0 F32, 1 F16, 8 Q8_0, 10 Q2_K, 11 Q3_K, 12 Q4_K, 13 Q5_K,
14 Q6_K, 20 IQ4_NL, 21 IQ3_S, 23 IQ4_XS, 30 BF16}. The IQ types route
F32 in `QuantWeight::from_gguf` (host-dequant + f32 upload — device
residency is the cell's own gate, measured ≈54 GiB for the UD recipe).

Usage: gguf_dtype_census.py <file.gguf>
Exit 1 = a main-stream tensor outside the enumeration (the cell refuses).
"""
import struct
import sys
from pathlib import Path

ALLOWED = {0, 1, 8, 10, 11, 12, 13, 14, 20, 21, 23, 30}
TYPE_NAMES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
              8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
              13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S",
              23: "IQ4_XS", 24: "IQ1_M", 30: "BF16"}
SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


class R:
    def __init__(self, buf):
        self.buf, self.o = buf, 0

    def take(self, n):
        b = self.buf[self.o:self.o + n]
        if len(b) != n:
            raise SystemExit("header truncated before tensor-info block end — walker bug or giant KV")
        self.o += n
        return b

    def u32(self):
        return struct.unpack("<I", self.take(4))[0]

    def u64(self):
        return struct.unpack("<Q", self.take(8))[0]

    def string(self):
        return self.take(self.u64()).decode("utf-8", "replace")


def skip_value(r, tag):
    if tag == 8:
        r.take(r.u64())
    elif tag == 9:
        elem = r.u32()
        n = r.u64()
        for _ in range(n):
            skip_value(r, elem)
    else:
        r.take(SCALAR_SIZE[tag])


def blk_index(name):
    if not name.startswith("blk."):
        return None
    digits = ""
    for c in name[4:]:
        if c.isdigit():
            digits += c
        else:
            break
    return int(digits) if digits else None


def main():
    path = Path(sys.argv[1])
    with path.open("rb") as fh:
        buf = fh.read(1024 * 1024 * 1024)
    r = R(buf)
    if r.take(4) != b"GGUF":
        raise SystemExit(f"not GGUF: {path}")
    r.take(4)  # version
    tensor_count = r.u64()
    kv_count = r.u64()
    block_count = None
    nextn = 0
    for _ in range(kv_count):
        key = r.string()
        tag = r.u32()
        # capture the two scalars the scoping needs; skip everything else
        if key.endswith("qwen35.block_count") and tag == 4:
            block_count = struct.unpack("<I", r.take(4))[0]
        elif key.endswith("qwen35.nextn_predict_layers") and tag == 4:
            nextn = struct.unpack("<I", r.take(4))[0]
        else:
            skip_value(r, tag)
    if block_count is None:
        raise SystemExit("qwen35.block_count not found — wrong arch or walker bug")
    n_main = block_count - nextn
    main_mix, tail_mix = {}, {}
    bad_main = []
    for _ in range(tensor_count):
        name = r.string()
        ndims = r.u32()
        r.take(ndims * 8)  # dims (u64 each)
        t = r.u32()        # type AFTER dims per the gguf v3 tensor-info layout
        r.u64()            # per-tensor data offset; the census never reads data
        nm = TYPE_NAMES.get(t, f"type{t}")
        idx = blk_index(name)
        is_tail = (idx is not None and idx >= n_main) or ("nextn" in name.split("."))
        mix = tail_mix if is_tail else main_mix
        mix[nm] = mix.get(nm, 0) + 1
        if t not in ALLOWED and not is_tail and len(bad_main) < 5:
            bad_main.append(f"{name}={nm}")
    print(f"# dtype census v2: {path.name} · {tensor_count} tensors · "
          f"block_count={block_count} nextn={nextn} n_main={n_main}")
    print(f"#   main  : " + " ".join(f"{k}={v}" for k, v in sorted(main_mix.items())))
    print(f"#   tail  : " + " ".join(f"{k}={v}" for k, v in sorted(tail_mix.items())) +
          "  (excluded MTP tail — never read by the dense session, never refused)")
    if bad_main:
        print("# REFUSE — main-stream tensor(s) outside the 1269 enumeration: " + ", ".join(bad_main))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
