"""i1392 G1-v2 ASR probe/scorer (measurement lane; verdict 2aa35077 REVISE).

Converter: fp16 stereo 48 kHz -> mono 16 kHz PCM16 WAV with a windowed-sinc
low-pass BEFORE decimation (the plain ::3 decimation aliased above-8 kHz
content into the speech band and produced a phantom CPU garble — the defect
this file fixes). Self-test: a 12 kHz tone must be killed, a 2 kHz tone must
pass. Whisper model sha256 verified in code. Scoring: mechanical WER after
case/punctuation/numeral normalization; garble = WER > 0; non-termination
and generation errors count as garbles (read from the gate manifest).

Usage:
  uv run --with numpy scripts/moss_asr_probe.py --convert FILE.f16 [FILE...]   (write WAVs + transcribe)
  uv run --with numpy scripts/moss_asr_probe.py --score MANIFEST_DIR           (paired bootstrap gate read)
  uv run --with numpy scripts/moss_asr_probe.py --self-test
"""
import hashlib
import json
import math
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

WHISPER = "/opt/homebrew/bin/whisper-cli"
MODEL = Path.home() / "git/riir-infer/.raw/ggml-base.en.bin"
MODEL_SHA256 = "a03779c86df3323075f5e796cb2ce5029f00ec8869eee3fdfb897afe36c6d002"
SR_IN = 48000
SR_OUT = 16000
CUTOFF_HZ = 7000.0  # below the 8 kHz Nyquist of the 16 kHz output
TAPS = 127

NUMERAL_WORDS = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
    "10": "ten", "11": "eleven", "12": "twelve",
}


def verify_model() -> None:
    if not MODEL.exists():
        raise SystemExit(f"whisper model missing: {MODEL}")
    h = hashlib.sha256()
    with MODEL.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != MODEL_SHA256:
        raise SystemExit(f"whisper model sha256 mismatch: {MODEL}")


def lowpass_fir(x: np.ndarray) -> np.ndarray:
    """Windowed-sinc low-pass at CUTOFF_HZ for SR_IN, applied causally."""
    n = np.arange(TAPS, dtype=np.float64) - (TAPS - 1) / 2
    fc = CUTOFF_HZ / SR_IN
    # h[n] = sin(2*pi*fc*n)/(pi*n); the n=0 limit is 2*fc
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.sin(2 * np.pi * fc * n) / (np.pi * np.where(n == 0, 1, n))
    sinc = np.where(n == 0, 2 * fc, raw)
    window = 0.42 - 0.5 * np.cos(2 * np.pi * np.arange(TAPS) / (TAPS - 1)) + 0.08 * np.cos(4 * np.pi * np.arange(TAPS) / (TAPS - 1))  # Blackman
    kernel = sinc * window
    kernel /= kernel.sum()
    return np.convolve(x, kernel, mode="same")


def f16_to_wav(path: Path, out_wav: Path) -> float:
    raw = path.read_bytes()
    pcm = np.frombuffer(raw, dtype="<f2").astype(np.float32)
    assert pcm.size % 2 == 0, path
    mono = pcm.reshape(-1, 2).mean(axis=1)
    rms = float(np.sqrt(np.mean(mono**2)))
    filtered = lowpass_fir(mono)
    decimated = filtered[:: SR_IN // SR_OUT]
    pcm16 = np.clip(decimated, -1.0, 1.0)
    pcm16 = (pcm16 * 32767).astype("<i2")
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR_OUT)
        w.writeframes(pcm16.tobytes())
    return rms


def transcribe(wav: Path) -> str:
    r = subprocess.run(
        [WHISPER, "-m", str(MODEL), "-f", str(wav), "-nt", "-np"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if r.returncode != 0:
        return f"<whisper exit {r.returncode}: {r.stderr.strip()[:200]}>"
    return " ".join(r.stdout.split()).strip()


def normalize(text: str) -> list[str]:
    t = text.lower()
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    words = []
    for w in t.split():
        words.append(NUMERAL_WORDS.get(w, w))
    return words


def wer(ref: list[str], hyp: list[str]) -> float:
    """Word-level Levenshtein / reference length."""
    if not ref:
        return 0.0 if not hyp else 1.0
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev = d[0]
        d[0] = i
        for j, h in enumerate(hyp, 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
            prev = cur
    return d[len(hyp)] / len(ref)


def self_test() -> None:
    t = np.arange(SR_IN, dtype=np.float64) / SR_IN
    for freq, must_pass in [(12_000.0, False), (2_000.0, True)]:
        tone = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
        out = lowpass_fir(tone)[:: SR_IN // SR_OUT]
        rms_ratio = float(np.sqrt(np.mean(out**2)) / np.sqrt(np.mean(tone**2)))
        ok = (rms_ratio > 0.5) if must_pass else (rms_ratio < 0.02)
        print(f"self-test {freq:.0f} Hz: rms_ratio={rms_ratio:.5f} {'PASS' if ok else 'FAIL'}")
        if not ok:
            raise SystemExit(1)
    print("self-test OK")


def convert(files: list[Path]) -> None:
    verify_model()
    work = files[0].parent / "asr"
    work.mkdir(exist_ok=True)
    rows = []
    for src in files:
        wav = work / (src.stem + ".wav")
        rms = f16_to_wav(src, wav)
        text = transcribe(wav)
        rows.append({"file": src.name, "rms": rms, "text": text})
        print(f"{src.name} rms={rms:.4f} :: {text!r}")
    (work / "transcripts.json").write_text(json.dumps(rows, indent=1))


def bootstrap_self_test() -> None:
    """Multiplicity matters: 3 fixtures × 4 pairs; f1 (cpu 1, ne 0),
    f2 (cpu 0, ne 1), f3 (0, 0). With multiplicity the resampled delta
    varies and UB95 > 0; a deduplicating read gives delta = 0 always."""
    from collections import Counter
    cpu_cnt = Counter({1: 1, 2: 0, 3: 0})
    ne_cnt = Counter({1: 0, 2: 1, 3: 0})
    fx_ids = np.array([1, 2, 3])
    n = 12
    rng = np.random.default_rng(7)
    deltas = []
    dedup = []
    for _ in range(10_000):
        pick = rng.choice(fx_ids, size=3, replace=True)
        deltas.append((sum(ne_cnt[f] for f in pick) - sum(cpu_cnt[f] for f in pick)) / n)
        dedup.append((1 * (2 in set(pick)) - 1 * (1 in set(pick))) / n)
    ub_multi = float(np.quantile(deltas, 0.95))
    ub_dedup = float(np.quantile(dedup, 0.95))
    print(f"bootstrap-self-test: multiplicity UB95={ub_multi:.4f} dedup UB95={ub_dedup:.4f}")
    if not (ub_multi > ub_dedup >= 0.0):
        raise SystemExit("multiplicity self-test FAILED (dedup must understate the bound)")
    print("bootstrap-self-test OK")


def score(manifest_dir: Path) -> None:
    """Paired G1-v2 read: garble = WER > 0 (mechanical), non-termination =
    garble; one-sided bootstrap UB on (NE - CPU) by fixture; absolute NE cap."""
    transcripts = {
        r["file"]: r for r in json.loads((manifest_dir / "asr" / "transcripts.json").read_text())
    }
    manifest = [json.loads(l) for l in (manifest_dir / "gate_manifest.jsonl").read_text().splitlines() if l.strip()]
    per = {}
    for row in manifest:
        stem = row["stem"]  # e.g. g-s<seed>-<arm>-<fixture_idx>
        m = re.match(r"g-s([0-9a-f]+)-(cpu|ne)-(\d+)$", stem)
        if not m:
            continue
        seed, arm, fx = m.group(1), m.group(2), int(m.group(3))
        if row.get("ok"):
            tr = transcripts.get(stem + ".f16")
            if tr is None:
                raise SystemExit(f"no transcript for {stem}")
            ref = normalize(row["text"])
            got = normalize(tr["text"])
            garble = wer(ref, got) > 0.0
        else:
            garble = True  # non-termination / generation error = garble
        per.setdefault(fx, {}).setdefault(seed, {})[arm] = garble

    paired = [(fx, seed, arms) for fx, seeds in per.items() for seed, arms in seeds.items()
              if "cpu" in arms and "ne" in arms]
    unpaired = [(fx, seed, set(arms)) for fx, seeds in per.items() for seed, arms in seeds.items()
                if not ("cpu" in arms and "ne" in arms)]
    n_fx = len(per)
    cpu_g = sum(1 for _, _, a in paired if a["cpu"])
    ne_g = sum(1 for _, _, a in paired if a["ne"])
    n = len(paired)
    print(f"paired={n} fixtures={n_fx} cpu_garble={cpu_g} ne_garble={ne_g} unpaired={len(unpaired)}")
    for fx, seed, arms in unpaired:
        print(f"  unpaired fx={fx} seed={seed} arms={arms}")

    rng = np.random.default_rng(1392)
    fx_ids = np.array(sorted(per.keys()))
    # Per-fixture garble counts, summed WITH multiplicity (a fixture drawn
    # twice contributes twice — the first draft deduplicated via set()
    # while keeping the 96-pair denominator, which understated the bound).
    from collections import Counter
    cpu_cnt: Counter = Counter()
    ne_cnt: Counter = Counter()
    for fx, _, a in paired:
        cpu_cnt[fx] += int(a["cpu"])
        ne_cnt[fx] += int(a["ne"])
    deltas = []
    for _ in range(10_000):
        pick = rng.choice(fx_ids, size=len(fx_ids), replace=True)
        c = sum(cpu_cnt[fx] for fx in pick)
        e = sum(ne_cnt[fx] for fx in pick)
        deltas.append((e - c) / len(paired))
    ub = float(np.quantile(deltas, 0.95))
    ne_rate = ne_g / n
    ABS_CAP = 0.15
    print(f"delta_UB95={ub:.4f} (bar < 0.10)  ne_rate={ne_rate:.4f} (abs cap {ABS_CAP})")
    passed = ub < 0.10 and ne_rate <= ABS_CAP
    print(f"G1b verdict: {'PASS' if passed else 'FAIL'}")
    raise SystemExit(0 if passed else 1)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "--self-test":
        self_test()
    elif args and args[0] == "--bootstrap-self-test":
        bootstrap_self_test()
    elif args and args[0] == "--convert":
        convert([Path(a) for a in args[1:]])
    elif args and args[0] == "--score":
        score(Path(args[1]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
