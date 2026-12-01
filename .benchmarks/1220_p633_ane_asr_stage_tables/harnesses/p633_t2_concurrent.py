#!/usr/bin/env python3
"""Issue 1220 T2 — the contention cell: CPU 1T + ANE CONCURRENT on DISJOINT clips.

Re-authored 2026-12-01 (katgpt-rs-52@amo) as a TRACKED harness — the 11-25 driver lived
only in the gitignored `.raw/asr/` lane and died with the P4.4 teardown (`2b939798`)
before its full cell ever ran. Lane logic is NOT duplicated here: every lane is one
PROCESS of the preserved `p633_t0_rusage.py` (`--arm ane|onnx1t`, one family each), so
the decode recipes are the ones T0 validated (P2.5 streaming pipe / P1.2 piecewise).

Arms (the issue's T2 row):
  solo comparators, same window — ane×fleurs, ane×tvspeech, onnx1t×fleurs, onnx1t×tvspeech
  concurrent pairs, disjoint families — C1 = ane-fleurs ∥ cpu1t-tvspeech,
                                         C2 = ane-tvspeech ∥ cpu1t-fleurs

PRE-REGISTRATION (carried verbatim from the 11-25 driver header, issue 1220 T2 row):
  * pass bar  = concurrent total-system RTFx ≥ 1.05 × the serial comparator, both sides
                DRIVER walls (process startup + compute — the same measurement kind;
                compute-only lane walls ride as context, never the bar);
                serial comparator = solo(ane, F_a) + solo(cpu1t, F_c) driver walls.
  * integrity = each concurrent lane's CER within 0.5 pt of its OWN solo CER, on BOTH
                scorer contracts (cer_prep, cer_raw) — a co-tenancy corruption is a FAIL
                regardless of the throughput bar.
  * adjudicated PER PAIR; both pairs reported, never pooled.
  * box law: the driver's top-level preflight is the quiet-box gate at cell start;
    solo lanes keep the strict gate (cooldown-retried on a refusal); CONCURRENT lanes
    pass --allow-load (the co-tenant's own load must not refuse its partner — the
    11-25 C1 rc=3 root cause) and their rows stamp load_waived.
  * watchdog: a lane with no new per-clip row for --watchdog-s is sampled (`sample`)
    THEN killed (the i1219 sample-before-kill lesson); a tripped lane voids its pair.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LANE = os.path.join(HERE, "p633_t0_rusage.py")
PREFLIGHT_DEFAULT = "/Users/katopz/git/riir-reflex/scripts/bench_preflight.sh"
FAMILIES = ("fleurs-th", "tvspeech")
PAIRS = (("c1_ane_fleurs__cpu_tvspeech", "fleurs-th", "tvspeech"),
         ("c2_ane_tvspeech__cpu_fleurs", "tvspeech", "fleurs-th"))
GAIN_BAR = 1.05
CER_TOL = 0.5
REFUSED_RC = 3


def log(*a):
    print("[p633-t2]", *a, flush=True)


def preflight(path):
    if not os.path.exists(path):
        return "PROVENANCE: preflight-missing", True
    r = subprocess.run([path], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = r.stdout + r.stderr
    prov = next((l for l in out.splitlines() if l.startswith("PROVENANCE:")),
                "PROVENANCE: unparsed")
    return prov, ("✗" in out) or ("REFUSE" in out)


class Lane:
    """One p633_t0_rusage.py process; progress = its per-clip jsonl line count."""

    def __init__(self, args, arm, family, tag, allow_load):
        self.arm, self.family, self.tag = arm, family, tag
        self.out = os.path.join(args.out_dir, tag)
        os.makedirs(self.out, exist_ok=True)
        for stale in os.listdir(self.out):
            os.remove(os.path.join(self.out, stale))
        self.clip_file = os.path.join(self.out, f"p633_t0_clip_{arm}_{family}.jsonl")
        self.log_path = os.path.join(self.out, "lane.log")
        cmd = [args.python, LANE, "--arm", arm, "--asr-dir", args.asr_dir,
               "--out-dir", self.out, "--families", family,
               "--max-clips", str(args.max_clips), "--preflight", args.preflight]
        if allow_load:
            cmd.append("--allow-load")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", P633_T0_REV=args.rev)
        self.t0 = time.perf_counter()
        self.fh = open(self.log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.fh, stderr=subprocess.STDOUT, env=env)
        self.last_n, self.last_progress = 0, time.perf_counter()
        self.tripped, self.wall = None, None

    def clips_done(self):
        try:
            with open(self.clip_file, encoding="utf-8") as f:
                return sum(1 for _ in f)
        except FileNotFoundError:
            return 0

    def poll(self, watchdog_s):
        if self.wall is not None:
            return True
        rc = self.proc.poll()
        if rc is not None:
            self.wall = time.perf_counter() - self.t0
            self.fh.close()
            return True
        n = self.clips_done()
        now = time.perf_counter()
        if n != self.last_n:
            self.last_n, self.last_progress = n, now
        elif now - self.last_progress > watchdog_s:
            sample = os.path.join(self.out, "watchdog_sample.txt")
            subprocess.run(["sample", str(self.proc.pid), "5", "-file", sample],
                           capture_output=True)
            self.proc.kill()
            self.proc.wait()
            self.tripped = f"no new clip row for {watchdog_s}s at clip {n} (sample: {sample})"
            log(f"WATCHDOG {self.tag}: {self.tripped}")
            self.wall = time.perf_counter() - self.t0
            self.fh.close()
            return True
        return False

    def row(self):
        p = os.path.join(self.out, "p633_t0_cells.jsonl")
        if self.tripped or self.proc.returncode != 0 or not os.path.exists(p):
            return None
        with open(p, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        return rows[-1] if rows else None


def run_lanes(args, lanes):
    while not all(l.poll(args.watchdog_s) for l in lanes):
        time.sleep(1.0)


def solo(args, arm, family):
    """Strict-gated solo comparator; a load refusal (rc 3) cools down and retries."""
    tag = f"solo_{arm}_{family}"
    for attempt in range(1, args.solo_retries + 1):
        lane = Lane(args, arm, family, tag, allow_load=False)
        run_lanes(args, [lane])
        if lane.proc.returncode == REFUSED_RC and not lane.tripped:
            log(f"{tag}: lane preflight refused (attempt {attempt}) — cooling {args.cooldown_s}s")
            time.sleep(args.cooldown_s)
            continue
        return lane
    sys.exit(f"{tag}: refused {args.solo_retries}× — box never quiet, cell not adjudicable")


def emit(args, row):
    row["rev"] = args.rev
    with open(os.path.join(args.out_dir, "p633_t2_cells.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    log(json.dumps(row, ensure_ascii=False))


def solo_row(lane):
    r = lane.row()
    base = {"t2_arm": f"{lane.arm}_{lane.family}", "family": lane.family,
            "driver_wall_s": round(lane.wall, 3), "tripped": lane.tripped,
            "rc": lane.proc.returncode}
    if r is None:
        return dict(base, ok=False)
    return dict(base, ok=True, n=r["n"], audio_s=r["audio_s"],
                compute_wall_s=r["wall_s"], rtfx_compute=r["rtfx_wall"],
                cer_prep=r["cer_prep"], cer_raw=r["cer_raw"],
                cpu_per_audio=r["cpu_per_audio"], provenance=r["provenance"],
                load_waived=r["load_waived"])


def adjudicate_pair(name, fam_ane, fam_cpu, wall_conc, s_ane, s_cpu, c_ane, c_cpu):
    row = {"pair": name, "family_ane": fam_ane, "family_cpu": fam_cpu,
           "wall_concurrent_s": round(wall_conc, 3),
           "lane_ane": c_ane, "lane_cpu": c_cpu}
    if not all(x["ok"] for x in (s_ane, s_cpu, c_ane, c_cpu)):
        return dict(row, verdict="VOID", reason="a lane failed or tripped — no throughput claim")
    audio = s_ane["audio_s"] + s_cpu["audio_s"]
    serial = s_ane["driver_wall_s"] + s_cpu["driver_wall_s"]
    rtfx_conc, rtfx_ser = audio / wall_conc, audio / serial
    gain = rtfx_conc / rtfx_ser
    deltas = {f"{side}_{k}": round(c[k] - s[k], 2)
              for side, c, s in (("ane", c_ane, s_ane), ("cpu", c_cpu, s_cpu))
              for k in ("cer_prep", "cer_raw")}
    integrity = all(abs(d) <= CER_TOL for d in deltas.values())
    passed = integrity and gain >= GAIN_BAR
    return dict(row, audio_total_s=round(audio, 2), serial_wall_s=round(serial, 3),
                sys_rtfx_concurrent=round(rtfx_conc, 3), sys_rtfx_serial=round(rtfx_ser, 3),
                gain=round(gain, 4), gain_bar=GAIN_BAR,
                serial_compute_s=round(s_ane["compute_wall_s"] + s_cpu["compute_wall_s"], 3),
                concurrent_compute_max_s=round(max(c_ane["compute_wall_s"],
                                                   c_cpu["compute_wall_s"]), 3),
                cer_deltas=deltas, cer_tol=CER_TOL, integrity=integrity,
                verdict="PASS" if passed else "FAIL")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--max-clips", type=int, default=0, help="0 = the full 100-clip slices")
    ap.add_argument("--watchdog-s", type=float, default=600.0)
    ap.add_argument("--cooldown-s", type=float, default=60.0)
    ap.add_argument("--solo-retries", type=int, default=5)
    ap.add_argument("--preflight", default=PREFLIGHT_DEFAULT)
    ap.add_argument("--allow-load", action="store_true",
                    help="waive the TOP-LEVEL quiet gate (smokes only; stamped on every row)")
    ap.add_argument("--rev", default="unknown")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    prov, refused = preflight(args.preflight)
    log(prov)
    if refused and not args.allow_load:
        log("top-level preflight refused — cell not run (exit 3)")
        sys.exit(REFUSED_RC)
    smoke = args.max_clips != 0
    emit(args, {"cell": "T2-header", "provenance": prov, "top_level_waived": refused,
                "smoke": smoke, "max_clips": args.max_clips, "gain_bar": GAIN_BAR,
                "cer_tol": CER_TOL})

    solos = {}
    for arm in ("ane", "onnx1t"):
        for fam in FAMILIES:
            lane = solo(args, arm, fam)
            solos[(arm, fam)] = solo_row(lane)
            emit(args, dict(solos[(arm, fam)], cell="T2-solo", smoke=smoke))

    for name, fam_ane, fam_cpu in PAIRS:
        t0 = time.perf_counter()
        la = Lane(args, "ane", fam_ane, f"{name}_ane", allow_load=True)
        lc = Lane(args, "onnx1t", fam_cpu, f"{name}_cpu", allow_load=True)
        run_lanes(args, [la, lc])
        wall_conc = time.perf_counter() - t0
        row = adjudicate_pair(name, fam_ane, fam_cpu, wall_conc,
                              solos[("ane", fam_ane)], solos[("onnx1t", fam_cpu)],
                              solo_row(la), solo_row(lc))
        emit(args, dict(row, cell="T2-pair", smoke=smoke))


if __name__ == "__main__":
    main()
