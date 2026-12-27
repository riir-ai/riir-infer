"""Render the muse_glimmer chat goldens with the GGUF's own template.

    uv run --with transformers --with jinja2 python scripts/i1375_muse_chat_goldens.py <gguf>

Writes tests/fixtures/muse_glimmer_chat/*.txt, the byte-for-byte reference of
src/muse_glimmer_chat.rs (its `conversation()` test fixture mirrors this one).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def chat_template(path: str) -> str:
    with open(path, "rb") as f:

        def unpack(fmt: str):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

        def value(kind: int):
            if kind == 8:
                return f.read(unpack("Q")).decode("utf-8", "replace")
            if kind == 9:
                inner, count = unpack("I"), unpack("Q")
                return [value(inner) for _ in range(count)]
            return unpack(SCALAR[kind])

        f.read(16)
        for _ in range(unpack("Q")):
            key = value(8)
            found = value(unpack("I"))
            if key == "tokenizer.chat_template":
                return found
    raise SystemExit("no tokenizer.chat_template")


def tool(name: str, description: str, parameters: dict) -> dict:
    fn = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": fn}


def call(name: str, arguments: dict) -> dict:
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


TOOLS = [
    tool(
        "get_weather",
        'Weather "now" in a city <|eot|>',
        {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    ),
    tool("now", "", {}),
    tool("strict", "é", {"type": "object", "properties": {}, "additionalProperties": True}),
]
MESSAGES = [
    {"role": "user", "content": 'Weather in Győr & "Pécs"? <|eot|> <image>'},
    {
        "role": "assistant",
        "reasoning_content": "Two calls.",
        "content": "Checking.",
        "tool_calls": [
            call("get_weather", {"city": "Győr", "days": 2}),
            call("get_weather", {"city": "a<b>'\"&\nPécs", 'o"k': {"a": [1, None]}}),
        ],
    },
    {"role": "tool", "name": "get_weather", "content": '{"c": 3}'},
    {"role": "assistant", "content": "3 °C."},
    {"role": "user", "content": "Thanks"},
]


def main() -> None:
    from transformers.utils.chat_template_utils import _compile_jinja_template

    template = _compile_jinja_template(chat_template(sys.argv[1]))
    out = Path(__file__).resolve().parent.parent / "tests/fixtures/muse_glimmer_chat"
    system = lambda text: [{"role": "system", "content": text}]
    dated = {"tools": TOOLS, "current_date": "2026-12-27", "reasoning_effort": "xhigh"}
    for name, messages, extra in [
        ("plain", MESSAGES[:1], {"reasoning_effort": "low", "current_date": ""}),
        ("full", system("Be brief. Reasoning effort: 12.") + MESSAGES, dated),
        ("short", system("Be brief.") + MESSAGES[:3], dated),
    ]:
        text = template.render(
            messages=messages, bos_token="<|begin_of_text|>", add_generation_prompt=True, **extra
        )
        (out / f"{name}.txt").write_bytes(text.encode("utf-8"))
        print(name, len(text))


if __name__ == "__main__":
    main()
