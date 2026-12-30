"""Generate i1392 G1-v2 standing-gate fixtures (fresh texts; the moss_prompts
construction verbatim — before/after token scaffolding + the Ava reference
codes — parameterized by text list). The three G1-v1 fixtures (hello / fox /
counting) and the three diagnostic seeds are EXCLUDED per the verdict: the
standing read uses fresh data only.

Usage: uv run --with sentencepiece --with blake3 scripts/moss_fixtures.py ROOT NEW_DIR
"""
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

TEXTS = [
    "The weather is nice today.",
    "Please close the door behind you.",
    "She sells seashells by the seashore.",
    "Coffee tastes better in the morning.",
    "He reads a book every night.",
    "The train arrives at noon.",
    "Birds sing outside my window.",
    "Turn left at the next street.",
    "Dinner is ready in ten minutes.",
    "The computer needs a restart.",
    "Children love playing in the park.",
    "My phone battery is almost dead.",
    "The mountains look beautiful in winter.",
    "Remember to water the plants.",
    "This movie has excellent reviews.",
    "The meeting starts in five minutes.",
    "Fresh bread smells wonderful.",
    "The ocean waves crash loudly.",
    "Practice makes perfect every day.",
    "The garden needs more sunlight.",
    "Music helps me concentrate better.",
    "Winter arrived earlier this year.",
    "The library closes at nine.",
    "Good friends are hard to find.",
]


def read(root, name):
    data = (root / name).read_bytes()
    if blake3.blake3(data).hexdigest() != PINS[name]:
        raise ValueError(name)
    return data


def main(root, target, texts_file=None):
    # Optional argv[3]: a JSON file with a replacement text list (the G1c
    # standing read's fresh multi-sentence set). Default stays the committed
    # G1-v2 list. Every set must be distinct from the G1-v2 and diagnostic
    # data per the fresh-data rule.
    texts = json.loads(Path(texts_file).read_text()) if texts_file else TEXTS
    cfg = json.loads(read(root, "config.json"))
    codes = json.loads(read(root, "voices/ava.json"))["codes"]
    sp = sentencepiece.SentencePieceProcessor(model_proto=read(root, "tokenizer.model"))
    p, t = cfg["prompt"], cfg["tokens"]
    target.mkdir(exist_ok=False)
    manifest = {"texts": [], "sp_tokens": [], "rows": []}
    for i, text in enumerate(texts):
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
        toks = sp.encode(text)
        print(i, len(rows), toks)
        manifest["texts"].append(text)
        manifest["sp_tokens"].append(toks)
        manifest["rows"].append(len(rows))
        with (target / f"{i}.bin").open("xb") as out:
            out.write(struct.pack("<I", len(rows)))
            for row in rows + [[t["pad"], *pad]] * (256 - len(rows)):
                out.write(struct.pack("<17i", *row))
    (target / "manifest.json").write_text(json.dumps(manifest, indent=1))
    # Flat per-fixture SentencePiece token counts — the gate's duration
    # guard reads this sidecar (naive JSON parsing can't do nested arrays).
    (target / "tokens.json").write_text(json.dumps({"tokens": [len(t) for t in manifest["sp_tokens"]]}))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3] if len(sys.argv) > 3 else None)
