#!/usr/bin/env python3
"""Issue 1220 T1 — the joule rows via macmon (sudo-free), amo exclusive/quiet window.

Pre-registered in the issue (T1 row): joules per audio-second, idle-subtracted,
ANE vs CPU 4T AND CPU 1T, same fleurs slice. The 2026-12-03 instrument
re-evaluation (commit 45173a8a, bench 1294) dissolved the powermetrics sudoers
gate: `macmon` 0.10.0 reads IOReport power channels sudo-free on the rigs T1
runs on (amo/bmo) — `ane_power` / `cpu_power` / `all_power` / `gpu_power` /
`sys_power` W + `temp.cpu_temp_avg`.

Lane logic is NOT duplicated here: every arm is one PROCESS of the preserved
`p633_t0_rusage.py` (`--arm ane|onnx4t|onnx1t`), so the decode recipes are the
ones T0 validated (P2.5 streaming pipe / P1.2 piecewise-dictation). This script
wraps each arm with a macmon sampler window and integrates:

    net_J_channel = trapz(P_channel(t) - idle_mean_W_channel)   over the arm window
    j_per_audio_s = net_J / audio_s                             (lane summary row)

The whole arm window (lane startup + model load + compute) is the pre-registered
measurement unit; the parseable "model loaded in Xs" line is reported separately
as a startup disclosure (startup wall + its integrated energy), never subtracted.

Arms (fixed order, 60 s cooldown between): ane -> onnx4t -> onnx1t, fleurs-th.

Per-row posture (the m3 re-eval's mandatory preflight, made honest per row):
  * fields PRESENT in the macmon stream is a hard refusal at cell start;
  * non-zero under load is a per-row `posture_ok` flag (ane_power is genuinely
    0 W at idle — the idle check must not refuse), never folded into a verdict.

PROVENANCE per row: the reflex bench_preflight line + macmon version + box
state (loadavg/power/free) at arm start and end. Quiet-box gate: the strict
preflight runs before every arm and REFUSES the cell on a breach (the cooldown
re-run posture T2 proved out).
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.join(HERE, "p633_t0_rusage.py")
PREFLIGHT = "/Users/katopz/git/riir-reflex/scripts/bench_preflight.sh"
DEFAULT_OUT = "/Users/katopz/riir-bench/i1220_t1"
ARMS = ("ane", "onnx4t", "onnx1t")
FAMILY = "fleurs-th"
CHANNELS = ("all_power", "cpu_power", "ane_power", "gpu_power", "sys_power")
REQUIRED = ("all_power", "cpu_power", "ane_power")


def log(*a):
    print("[p633-t1joules]", *a, flush=True)


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def box_state():
    try:
        load1 = os.getloadavg()[0]
    except Exception:
        load1 = None
    free = None
    try:
        st = subprocess.run(["df", "-k", "/"], capture_output=True, text=True).stdout
        free = int(st.strip().splitlines()[-1].split()[3]) // 1024  # MiB
    except Exception:
        pass
    return {"utc": now_iso(), "load_1m": round(load1, 2) if load1 else None,
            "free_mib": free}


def run_preflight_once():
    if not os.path.exists(PREFLIGHT):
        return "PROVENANCE: preflight-missing", True
    r = subprocess.run(["bash", PREFLIGHT], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    out = r.stdout + r.stderr
    prov = next((l for l in out.splitlines() if l.startswith("PROVENANCE:")),
                "PROVENANCE: unparsed")
    if "REFUSE" in out or r.returncode != 0:
        return prov, False
    return prov, True


def run_preflight(max_waits=20, wait_s=60):
    """Wait for the quiet-box gate instead of dying on contact: an exclusive
    admission is precious, so transient sibling storms are WAITED OUT (the
    house preflight is untouched — MAX_LOAD stays 6.0; this loop re-runs it).
    Non-load refusal classes (battery, powermode, ANE busy) refuse immediately:
    only the load clause is transient. Budget: max_waits * wait_s extra, so the
    job timeout still bounds the run."""
    for attempt in range(max_waits + 1):
        prov, ok = run_preflight_once()
        if ok:
            return prov
        m = re.search(r"load=([0-9.]+)", prov)
        load = float(m.group(1)) if m else None
        if load is None:
            log("preflight REFUSED (non-load class) — cell not run:\n",
                prov, "\n", )
            raise SystemExit(3)
        if attempt == max_waits:
            log(f"preflight load wait budget exhausted (load={load} after "
                f"{max_waits}x{wait_s}s) — cell not run")
            raise SystemExit(3)
        log(f"preflight load {load} > bar — waiting {wait_s}s "
            f"({attempt + 1}/{max_waits})")
        time.sleep(wait_s)
    raise SystemExit(3)  # unreachable


def macmon_version():
    r = subprocess.run(["macmon", "--version"], capture_output=True, text=True)
    return (r.stdout or r.stderr).strip()


def assert_macmon_posture(cadence_s, probe_s=6.0):
    """Hard gate: the required channels must be PRESENT in the stream (0.10.0
    reading posture). Value liveness is checked per arm, never here (ANE is 0 W
    at idle — a real reading, not a blind channel)."""
    ver = macmon_version()
    m = re.search(r"(\d+\.\d+\.\d+)", ver)
    ver_tuple = tuple(int(x) for x in m.group(1).split(".")) if m else (0, 0, 0)
    if ver_tuple < (0, 10, 0):
        log(f"macmon posture REFUSED: version {ver!r} is below the verified "
            "0.10.0 reading posture (0.6.1-era channel FILL may be stale/zero)")
        raise SystemExit(3)
    samples = sample_macmon(probe_s, cadence_s)
    if len(samples) < 3:
        log("macmon posture REFUSED: fewer than 3 samples in the probe window")
        raise SystemExit(3)
    missing = [c for c in REQUIRED
               if sum(1 for _, d in samples if c in d) < len(samples) // 2]
    if missing:
        log(f"macmon posture REFUSED: channels missing from the stream: {missing}")
        raise SystemExit(3)
    return ver, len(samples)


def sample_macmon(window_s, cadence_s):
    """Sample `macmon pipe` for window_s; returns [(t_monotonic, sample_dict)]."""
    proc = subprocess.Popen(["stdbuf", "-oL", "macmon", "pipe"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                            text=True)
    samples = []
    deadline = time.monotonic() + window_s
    # macmon's own emit cadence is ~1 s; sleep in cadence-sized slices so the
    # reader never lags the pipe buffer on long windows.
    stop = time.monotonic() + window_s
    t_stop = None

    def reader():
        for line in proc.stdout:
            t = time.monotonic()
            if t > stop:
                break
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                samples.append((t, json.loads(line)))
            except json.JSONDecodeError:
                continue

    th = threading.Thread(target=reader, daemon=True)
    th.start()
    while time.monotonic() < deadline:
        time.sleep(min(cadence_s, max(0.05, deadline - time.monotonic())))
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    th.join(timeout=5)
    return samples


def trapz(samples, channel, idle_mean):
    """∫(P(t) - idle) dt over the sample window, seconds × watts."""
    pts = [(t, d[channel]) for t, d in samples
           if channel in d and isinstance(d[channel], (int, float))]
    if len(pts) < 2:
        return None, None
    t0, t1 = pts[0][0], pts[-1][0]
    window = t1 - t0
    net = 0.0
    for (ta, pa), (tb, pb) in zip(pts, pts[1:]):
        net += 0.5 * ((pa - idle_mean) + (pb - idle_mean)) * (tb - ta)
    return net, window


class Sampler:
    """Continuous macmon sampler with explicit start/stop windows."""

    def __init__(self, cadence_s):
        self.cadence_s = cadence_s
        self.samples = []
        self.proc = None
        self.stop_flag = False
        self.thread = None

    def start(self):
        self.samples = []
        self.stop_flag = False
        self.proc = subprocess.Popen(["stdbuf", "-oL", "macmon", "pipe"],
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)

        def reader():
            for line in self.proc.stdout:
                if self.stop_flag:
                    break
                line = line.strip()
                if not line.startswith("{"):
                    continue
                try:
                    self.samples.append((time.monotonic(), json.loads(line)))
                except json.JSONDecodeError:
                    continue

        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_flag = True
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.thread:
            self.thread.join(timeout=5)
        return self.samples


def idle_baseline(idle_s, cadence_s):
    log(f"idle baseline: sampling macmon for {idle_s}s")
    s = Sampler(cadence_s)
    s.start()
    time.sleep(idle_s)
    samples = s.stop()
    if len(samples) < 5:
        log("REFUSED: idle window produced too few samples")
        raise SystemExit(3)
    base = {}
    for ch in CHANNELS:
        vals = [d[ch] for _, d in samples
                if ch in d and isinstance(d[ch], (int, float))]
        base[ch] = sum(vals) / len(vals) if vals else None
    log("idle W:", {k: (round(v, 3) if v is not None else None)
                    for k, v in base.items()})
    return base, len(samples)


LOAD_RE = re.compile(r"model loaded in ([0-9.]+)s")
SUMMARY_RE = re.compile(r"\[p633-t0\] (\{.*\})")


def run_arm(arm, asr_dir, out_dir, python, threads, idle, cadence_s,
            cooldown_s, prov, arm_timeout_s):
    out_arm = os.path.join(out_dir, f"arm_{arm}")
    os.makedirs(out_arm, exist_ok=True)
    cells = os.path.join(out_arm, "p633_t0_cells.jsonl")
    if os.path.exists(cells):
        os.remove(cells)
    log(f"arm {arm}: cooldown {cooldown_s}s then preflight")
    time.sleep(cooldown_s)
    prov_arm = run_preflight()
    bs0 = box_state()

    cmd = [python, LANE, "--arm", arm, "--asr-dir", asr_dir,
           "--families", FAMILY, "--out-dir", out_arm,
           "--preflight", PREFLIGHT]
    if threads and arm != "ane":
        cmd += ["--threads", str(threads)]
    log("arm", arm, "spawning:", " ".join(cmd))
    sampler = Sampler(cadence_s)
    sampler.start()
    t0 = time.monotonic()
    startup_s = None
    summary = None
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    timed_out = False
    for line in proc.stdout:
        m = LOAD_RE.search(line)
        if m and startup_s is None:
            startup_s = float(m.group(1))
            log(f"arm {arm}: model loaded in {startup_s:.1f}s")
        m = SUMMARY_RE.search(line)
        if m:
            try:
                summary = json.loads(m.group(1))
            except json.JSONDecodeError:
                pass
    try:
        proc.wait(timeout=max(60, arm_timeout_s - (time.monotonic() - t0)))
    except subprocess.TimeoutExpired:
        proc.kill()
        timed_out = True
    wall = time.monotonic() - t0
    samples = sampler.stop()
    bs1 = box_state()

    if timed_out:
        log(f"arm {arm} TIMED OUT after {wall:.0f}s — row voided, cell aborts")
        raise SystemExit(4)
    if summary is None and os.path.exists(cells):
        with open(cells, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        if rows:
            summary = rows[-1]
    if summary is None or "audio_s" not in summary:
        log(f"arm {arm}: no summary row with audio_s — REFUSING (no joules row)")
        raise SystemExit(4)

    channels = {}
    posture_ok = {}
    for ch in CHANNELS:
        net, win = trapz(samples, ch, idle[ch] if idle[ch] is not None else 0.0)
        vals = [d[ch] for _, d in samples
                if ch in d and isinstance(d[ch], (int, float))]
        mean_w = sum(vals) / len(vals) if vals else None
        jpa = (net / summary["audio_s"]) if (net is not None and summary["audio_s"]) else None
        channels[ch] = {"idle_w": idle[ch], "mean_w": mean_w,
                        "net_j": net, "j_per_audio_s": jpa}
        posture_ok[ch] = bool(vals) and max(vals) > 0.0
    missing_live = [c for c in REQUIRED if not posture_ok[c]]
    row = {"cell": "T1-joules", "arm": arm, "family": FAMILY,
           "audio_s": summary["audio_s"], "lane_wall_s": summary.get("wall_s"),
           "window_s": round(wall, 2), "startup_s": startup_s,
           "lane_rtfx_wall": summary.get("rtfx_wall"),
           "lane_cer_prep": summary.get("cer_prep"),
           "channels": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                            for kk, vv in v.items()} for k, v in channels.items()},
           "posture_ok": posture_ok,
           "posture_warn": missing_live,
           "n_samples": len(samples), "timed_out": timed_out,
           "macmon_version": macmon_version(),
           "provenance": prov, "provenance_arm": prov_arm,
           "box_start": bs0, "box_end": bs1, "utc": now_iso()}
    with open(os.path.join(out_dir, "joules_rows.jsonl"), "a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log("joule row:", json.dumps({k: row[k] for k in
                                  ("arm", "audio_s", "window_s", "startup_s")},
                                 ensure_ascii=False))
    for ch in ("all_power", "cpu_power", "ane_power"):
        c = channels[ch]
        log(f"  {ch}: idle={c['idle_w']} mean={c['mean_w']} "
            f"net_j={c['net_j']} J/audio_s={c['j_per_audio_s']}")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-dir", default=os.path.join(HERE, "asr"),
                    help="the .raw/asr lane dir (harness copies live there)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--idle-s", type=int, default=120)
    ap.add_argument("--cooldown-s", type=int, default=60)
    ap.add_argument("--cadence-s", type=float, default=1.0)
    ap.add_argument("--arm-timeout-s", type=int, default=2700)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--threads-1t", type=int, default=1)
    ap.add_argument("--threads-4t", type=int, default=4)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    python = sys.executable
    if not os.path.exists(LANE):
        log(f"REFUSED: lane runner missing: {LANE}")
        raise SystemExit(2)
    prov = run_preflight()
    log("PROVENANCE:", prov)
    ver, nprobe = assert_macmon_posture(args.cadence_s)
    log(f"macmon posture OK: {ver} ({nprobe} probe samples)")

    idle, nidle = idle_baseline(args.idle_s, args.cadence_s)

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    rows = []
    for i, arm in enumerate(arms):
        threads = args.threads_4t if arm == "onnx4t" else args.threads_1t
        rows.append(run_arm(arm, args.asr_dir, args.out_dir, python, threads,
                            idle, args.cadence_s,
                            args.cooldown_s if i else 0, prov,
                            args.arm_timeout_s))

    ane = next((r for r in rows if r["arm"] == "ane"), None)
    verdict = {}
    for arm_row in rows:
        if arm_row is ane:
            continue
        for ch in ("all_power", "cpu_power"):
            a, b = ane["channels"][ch], arm_row["channels"][ch]
            if a["j_per_audio_s"] and b["j_per_audio_s"]:
                verdict[f"ane_vs_{arm_row['arm']}_{ch}_ratio"] = round(
                    a["j_per_audio_s"] / b["j_per_audio_s"], 4)
    report = {"cell": "T1-joules", "utc": now_iso(), "family": FAMILY,
              "idle_window_s": args.idle_s, "idle_samples": nidle,
              "provenance": prov, "macmon_version": ver,
              "rows": rows, "ratios": verdict,
              "note": "net joules = trapz(P - idle_mean) over the arm window; "
                      "whole window (startup + load + compute) is the "
                      "pre-registered unit, startup_s disclosed per row"}
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    log("report:", os.path.join(args.out_dir, "report.json"))
    log("ratios:", json.dumps(verdict))


if __name__ == "__main__":
    main()
