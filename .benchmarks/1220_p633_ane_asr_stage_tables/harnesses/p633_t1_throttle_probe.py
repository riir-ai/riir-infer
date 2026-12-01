#!/usr/bin/env python3
"""i1220 T1 throttle probe (sudo-free) — does sustained CPU load throttle M5 Ultra?

Issue 1220 T1's own order: FIRST the throttle probe, THEN the joule rows.
The joule rows need the powermetrics sudoers entry (owner/ops-gated); this probe
needs NO sudo: it samples `pmset -g therm` (the throttle-warning state; empty =
never throttled, verified sudo-free in the issue's T1 precondition survey) and
`ProcessInfo.thermalState` (via `swift -e`, degrade-to-None when swift is
absent) under sustained CPU load arms.

Arms (pre-registered here, in the issue's own 4T/1T shapes):
  baseline_idle  0 threads  120 s   (the never-throttled baseline shape)
  load_4T        4 spin procs 720 s  (sustained 4-core load)
  load_1T        1 spin proc  480 s  (sustained 1-core load)
  recovery_idle  0 threads   60 s   (post-load recovery tail)

Verdict: THROTTLED if any sample shows non-empty `pmset -g therm` output with a
non-100 CPU_*_Limit, or any thermalState > 0 (nominal).  Otherwise
NO-THROTTLE-OBSERVED -> per T1, "V2 collapses to energy-only".

Load source disclosure: the sustained load is a synthetic CPU spin at the 4T/1T
shapes the joule rows will use — NOT the fleurs ASR slice. The ASR env is
amo-local and bmo is binary-only (fleet law); the measured axis here is the
box's thermal response to sustained CPU load, which the synthetic posture
measures faithfully. The joule rows still run the fleurs slice once the
sudoers entry lands on the rig that has both the entry and the env.
`--load-cmd '<cmd>'` swaps the spin for an external command per arm if a
re-run on an env-bearing rig wants the real workload.

PROVENANCE (box state) is stamped into the report: OS build, chip, cores,
power source, memory, loadavg at start/end, disk free at the report path.
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

OUT_DIR = "/tmp/i1220_throttle_probe"
PMSET_CADENCE_S = 5
SWIFT_CADENCE_S = 15

ARMS = [
    # (name, threads, duration_s)
    ("baseline_idle", 0, 120),
    ("load_4T", 4, 720),
    ("load_1T", 1, 480),
    ("recovery_idle", 0, 60),
]

SPIN_SNIPPET = "x = 0\nwhile True:\n    x = (x * 1103515245 + 12345) % (2**64)"


def sh(args, timeout=30):
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except FileNotFoundError:
        return 127, "", "not-found"
    except subprocess.TimeoutExpired:
        return 124, "", "timeout"


def provenance():
    rc_sw, sw, _ = sh(["sw_vers"])
    rc_chip, chip, _ = sh(["sysctl", "-n", "machdep.cpu.brand_string"])
    rc_ncpu, ncpu, _ = sh(["sysctl", "-n", "hw.ncpu"])
    rc_ps, ps, _ = sh(["pmset", "-g", "ps"])
    rc_mem, mem, _ = sh(["sysctl", "-n", "hw.memsize"])
    st = os.statvfs(OUT_DIR)
    return {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "sw_vers": sw if rc_sw == 0 else None,
        "chip": chip if rc_chip == 0 else None,
        "ncpu": ncpu if rc_ncpu == 0 else None,
        "mem_bytes": int(mem) if rc_mem == 0 and mem.isdigit() else None,
        "power_source_lines": ps.splitlines()[:3] if rc_ps == 0 else None,
        "loadavg_start": os.getloadavg(),
        "disk_free_bytes": st.f_bavail * st.f_bsize,
        "load_source": LOAD_CMD if LOAD_CMD else "synthetic-spin",
    }


def sample(pmset_only=False):
    row = {"t_s": round(time.time() - T0, 1), "loadavg": os.getloadavg()}
    _, therm, _ = sh(["pmset", "-g", "therm"])
    row["pmset_therm_raw"] = therm
    limits = {}
    for line in therm.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            k = k.strip()
            v = v.strip()
            if v.isdigit():
                limits[k] = int(v)
    row["pmset_therm_limits"] = limits
    row["pmset_therm_nonempty"] = bool(therm)
    row["throttled_pmset"] = bool(limits) and any(v != 100 for v in limits.values())
    if not pmset_only:
        rc, out, err = sh(
            ["swift", "-e",
             "import Foundation; print(ProcessInfo.processInfo.thermalState.rawValue)"],
            timeout=60,
        )
        if rc == 0 and out.strip().isdigit():
            row["thermal_state"] = int(out.strip().splitlines()[-1])
        else:
            row["thermal_state"] = None
            row["thermal_state_err"] = err.splitlines()[-1] if err else f"rc={rc}"
    return row


def start_load(nthreads):
    procs = []
    for _ in range(nthreads):
        if LOAD_CMD:
            procs.append(subprocess.Popen(LOAD_CMD, shell=True,
                                          stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL))
        else:
            procs.append(subprocess.Popen([sys.executable, "-c", SPIN_SNIPPET],
                                          stdout=subprocess.DEVNULL))
    return procs


def stop_load(procs):
    for p in procs:
        p.kill()
    for p in procs:
        p.wait()


def main():
    global T0, LOAD_CMD
    LOAD_CMD = None
    argv = sys.argv[1:]
    if "--load-cmd" in argv:
        LOAD_CMD = argv[argv.index("--load-cmd") + 1]

    os.makedirs(OUT_DIR, exist_ok=True)
    T0 = time.time()
    report = {"rig_epoch_start": T0, "provenance": provenance(), "arms": []}
    jsonl_path = os.path.join(OUT_DIR, "samples.jsonl")
    ever_throttled_pmset = False
    ever_elevated_state = False
    sensor_note = "ok"

    with open(jsonl_path, "w") as jf:
        for name, nthreads, dur in ARMS:
            procs = start_load(nthreads)
            time.sleep(2)
            samples = []
            last_swift = 0.0
            arm_end = time.time() + dur
            while time.time() < arm_end:
                do_swift = (time.time() - last_swift) >= SWIFT_CADENCE_S
                row = sample(pmset_only=not do_swift)
                if do_swift:
                    last_swift = time.time()
                samples.append(row)
                jf.write(json.dumps({"arm": name, **row}) + "\n")
                jf.flush()
                time.sleep(PMSET_CADENCE_S)
            stop_load(procs)
            armed_rows = [s for s in samples if s.get("thermal_state") is not None]
            arm_throttled = any(s["throttled_pmset"] for s in samples)
            arm_elevated = any(s.get("thermal_state", 0) not in (None, 0) for s in samples)
            ever_throttled_pmset |= arm_throttled
            ever_elevated_state |= arm_elevated
            if samples and samples[0].get("thermal_state") is None \
                    and samples[0].get("thermal_state_err") not in (None, "ok"):
                sensor_note = samples[0]["thermal_state_err"]
            states = sorted({s["thermal_state"] for s in armed_rows})
            report["arms"].append({
                "arm": name,
                "threads": nthreads,
                "duration_s": dur,
                "n_samples": len(samples),
                "n_swift_samples": len(armed_rows),
                "ever_throttled_pmset": arm_throttled,
                "ever_elevated_state": arm_elevated,
                "pmset_therm_nonempty_samples": sum(1 for s in samples if s["pmset_therm_nonempty"]),
                "pmset_therm_limits_distinct": sorted(
                    {json.dumps(s["pmset_therm_limits"]) for s in samples if s["pmset_therm_limits"]}),
                "thermal_states_distinct": states,
                "loadavg_max": max(s["loadavg"][0] for s in samples) if samples else None,
                "samples_head": samples[:2],
                "samples_tail": samples[-2:],
            })

    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["loadavg_end"] = os.getloadavg()
    report["sensor_note"] = sensor_note
    report["probe_verdict"] = (
        "THROTTLED" if (ever_throttled_pmset or ever_elevated_state)
        else "NO-THROTTLE-OBSERVED"
    )
    if report["probe_verdict"] == "NO-THROTTLE-OBSERVED":
        report["t1_scope_note"] = (
            "No throttle observed under sustained 4T/1T CPU load on this rig -> "
            "issue 1220 T1 V2 collapses to energy-only (the joule rows' thermal "
            "half is moot); the powermetrics sudoers entry stays the sole T1 gate."
        )

    rpath = os.path.join(OUT_DIR, "report.json")
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2, default=str)
    print(json.dumps({
        "verdict": report["probe_verdict"],
        "sensor_note": sensor_note,
        "arms": [
            {"arm": a["arm"], "n": a["n_samples"],
             "throttled_pmset": a["ever_throttled_pmset"],
             "states": a["thermal_states_distinct"],
             "pmset_nonempty": a["pmset_therm_nonempty_samples"]}
            for a in report["arms"]
        ],
        "report_path": rpath,
    }, indent=2))
    print("=== FULL REPORT ===")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
