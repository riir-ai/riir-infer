"""Generate teacher-forced fixtures. uv run --with sentencepiece --with blake3 scripts/moss_prompts.py ROOT NEW_DIR"""

import json
import math
import struct
import sys
from pathlib import Path

import blake3
import sentencepiece

PINS = {
    "config.json": "57c22147236d8cd3f9dcae736714e1de77a8eede85af9926cce29e7f834c9357",
    "tokenizer.model": "40880670738c74580a057026c905c41bd07e9b73bbf4c5cea5bf1bb2bee03e30",
    "voices/ava.json": "452ba736f495264d1ce39d0beaa4df86a46b5243f42c90f5ce8523ed901e8cb8",
}


def read(root, name):
    data = (root / name).read_bytes()
    if blake3.blake3(data).hexdigest() != PINS[name]:
        raise ValueError(name)
    return data


def main(root, target):
    cfg = json.loads(read(root, "config.json"))
    codes = json.loads(read(root, "voices/ava.json"))["codes"]
    sp = sentencepiece.SentencePieceProcessor(model_proto=read(root, "tokenizer.model"))
    p, t = cfg["prompt"], cfg["tokens"]
    target.mkdir(exist_ok=False)
    for i, text in enumerate(("Hello world.", "The quick brown fox jumps over the lazy dog.",
                              "One. Two. Three.", "สวัสดีโลก", "Cafe\u0301")):
        before = [t["im_start"], *sp.encode(p["user_prefix"] + p["reference_prefix"]),
                  t["audio_start"]]
        after = [t["audio_end"], *sp.encode(p["after_reference"] + text + p["user_suffix"]),
                 t["im_end"], *sp.encode(p["assistant_prefix"]), t["im_start"],
                 *sp.encode(p["assistant_role"]), t["audio_start"]]
        pad = [cfg["audio_pad_id"]] * 16
        rows = [[token, *pad] for token in before]
        rows.extend([t["audio_user_slot"], *frame] for frame in codes)
        rows.extend([token, *pad] for token in after)
        if not 128 < len(rows) <= 244:
            raise ValueError(len(rows))
        print(i, len(rows), sp.encode(text))
        with (target / f"{i}.bin").open("xb") as out:
            out.write(struct.pack("<I", len(rows)))
            for row in rows + [[t["pad"], *pad]] * (256 - len(rows)):
                out.write(struct.pack("<17i", *row))
            for j, frame in enumerate(codes[:12]):
                pos = len(rows) + j
                out.write(struct.pack("<17i", t["audio_assistant_slot"], *frame))
                angles = [pos * cfg["rope_base"] ** (-k / 32) for k in range(32)] * 2
                for fn in (math.cos, math.sin):
                    out.write(struct.pack("<64e", *map(fn, angles)))
                out.write(struct.pack("<256e", *([0] * pos + [cfg["masked"]] * (256 - pos))))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
