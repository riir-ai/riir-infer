#!/usr/bin/env python3
"""i1243 T5-p0 evidence census (report-only): QDA-Q6 GGUF header walk.

Walks the GGUF header past the KVs into the tensor-infos section and emits:
  1. the storage-type census (tensor count per GGML type id),
  2. the per-tensor (name, type) list (for family classification),
  3. the data-section base offset (for later scale-stat reads).

Same reader grammar as riir-train/scripts/plan402_gguf_probe.py (stdlib only).
"""
import json
import struct
import sys
from collections import Counter
from pathlib import Path

# GGML type ids (ggml.h / our loader's from_id vocabulary)
GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16",
}

_SCALAR = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
    5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 8: ("<Q", 8), 9: ("<q", 8),
    10: ("<d", 8),
}
T_STRING = 8
T_ARRAY = 9


class Reader:
    def __init__(self, buf: bytes) -> None:
        self.buf = buf
        self.off = 0

    def take(self, n: int) -> bytes:
        if self.off + n > len(self.buf):
            raise EOFError(
                f"GGUF header larger than the {len(self.buf)} bytes read"
            )
        b = self.buf[self.off: self.off + n]
        self.off += n
        return b

    def string(self) -> str:
        n = struct.unpack("<Q", self.take(8))[0]
        return self.take(n).decode("utf-8", errors="backslashreplace")

    def value(self, tag: int):
        if tag == T_STRING:
            return self.string()
        if tag == T_ARRAY:
            elem_tag = struct.unpack("<I", self.take(4))[0]
            n = struct.unpack("<Q", self.take(8))[0]
            if elem_tag == T_STRING:
                head = []
                for _ in range(n):
                    s = self.take(struct.unpack("<Q", self.take(8))[0])
                    if len(head) < 4:
                        head.append(s.decode("utf-8", errors="replace"))
                return {"len": n, "type": "string"}
            fmt, size = _SCALAR[elem_tag]
            self.off += n * size
            return {"len": n, "type": elem_tag}
        fmt, size = _SCALAR[tag]
        return struct.unpack(fmt, self.take(size))[0]


def walk(path: Path, prefix_bytes: int = 64 * 1024 * 1024) -> dict:
    fh = path.open("rb")
    buf = fh.read(prefix_bytes)
    fh.close()
    r = Reader(buf)
    magic = r.take(4)
    if magic != b"GGUF":
        raise SystemExit(f"not a GGUF file (magic {magic!r})")
    version = struct.unpack("<I", r.take(4))[0]
    tensor_count = struct.unpack("<Q", r.take(8))[0]
    kv_count = struct.unpack("<Q", r.take(8))[0]
    for _ in range(kv_count):
        r.string()  # key
        tag = struct.unpack("<I", r.take(4))[0]
        r.value(tag)
    tensors = []
    for _ in range(tensor_count):
        name = r.string()
        n_dims = struct.unpack("<I", r.take(4))[0]
        dims = [struct.unpack("<Q", r.take(8))[0] for _ in range(n_dims)]
        ttype = struct.unpack("<I", r.take(4))[0]
        offset = struct.unpack("<Q", r.take(8))[0]
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": offset})
    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "header_end": r.off,
        "tensors": tensors,
    }


def main() -> int:
    path = Path(sys.argv[1])
    info = walk(path)
    types = Counter(GGML_TYPES.get(t["type"], f"UNK_{t['type']}") for t in info["tensors"])
    out = {
        "file": str(path),
        "version": info["version"],
        "tensor_count": info["tensor_count"],
        "header_end_bytes": info["header_end"],
        "types": dict(types),
        "tensors": [{"name": t["name"], "type": GGML_TYPES.get(t["type"], t["type"])}
                    for t in info["tensors"]],
    }
    json.dump(out, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
