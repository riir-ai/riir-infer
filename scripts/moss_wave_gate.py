"""Issue 1392 G1. uv run --with numpy scripts/moss_wave_gate.py OUTPUT_DIR"""

import sys
from pathlib import Path

import numpy as np

FRAME = 3840
WINDOW = np.hanning(2048)


def spectrum(x):
    frames = np.lib.stride_tricks.sliding_window_view(x, len(WINDOW))[::480]
    amplitude = np.abs(np.fft.rfft(frames * WINDOW)) * (2 / WINDOW.sum())
    amplitude[:, [0, -1]] *= 0.5
    return 20 * np.log10(np.maximum(1e-4, amplitude))


def compare(a, b):
    if abs(len(a) - len(b)) > FRAME:
        return False, "duration mismatch"
    n = min(len(a), len(b))
    correlation = []
    distance = []
    for x, y in zip(a[:n].T, b[:n].T):
        if min(np.std(x), np.std(y)) == 0:
            return False, "constant channel"
        correlation.append(float(np.corrcoef(x, y)[0, 1]))
        distance.append(float(np.abs(spectrum(x) - spectrum(y)).mean()))
    return min(correlation) >= 0.95 and max(distance) <= 3, (correlation, distance)


def gate(root):
    passed = True
    lengths = []
    for case in range(3):
        codes = []
        audio = []
        for arm in ("cpu", "ne"):
            stem = root / f"{arm}-{case}"
            x = np.fromfile(stem.with_suffix(".f16"), "<f2").reshape(-1, 2).astype(float)
            c = np.fromfile(stem.with_suffix(".codes"), "<i4").reshape(-1, 16)
            if not len(c) or len(x) != FRAME * len(c) or not np.isfinite(x).all():
                raise ValueError(f"{stem}: invalid audio")
            rms = np.sqrt(np.mean(x * x, axis=0))
            print(case, arm, len(c), "frames, RMS", rms)
            passed &= bool(min(rms) > 0.0001)
            codes.append(c)
            audio.append(x)
        lengths.append([len(x) for x in audio])
        first = next((i for i, (x, y) in enumerate(zip(*codes)) if np.any(x != y)), None)
        ok, detail = compare(*audio)
        print(case, "first differing code frame", first, "correlation / dB", detail)
        replay = np.fromfile(root / f"replay-{case}.f16", "<f2").reshape(-1, 2).astype(float)
        if replay.shape != audio[1].shape or not np.isfinite(replay).all():
            raise ValueError("invalid replay")
        print(case, "fixed codes, CPU codec vs NE codec", compare(replay, audio[1]))
        passed &= ok
    scales = all(b > a for a, b in zip(lengths[0], lengths[1]))
    print("fox longer than hello", scales)
    return passed and scales


if __name__ == "__main__":
    signal = np.random.default_rng(1392).uniform(-0.5, 0.5, (FRAME * 3, 2))
    if not compare(signal, signal)[0] or compare(signal, -signal)[0] or compare(
        signal, signal[:FRAME]
    )[0] or compare(signal, signal * 0.001)[0]:
        raise RuntimeError("waveform control failed")
    sys.exit(0 if gate(Path(sys.argv[1])) else 1)
