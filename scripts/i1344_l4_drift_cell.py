#!/usr/bin/env python3
"""Issue 1344 L4: W8 against a vehicle whose drift is controlled.

Rules and thresholds are pre-registered in .benchmarks/1373_*.md; this file
only measures and applies them. Prebuilt binaries only (bmo has no toolchain).

Every scored reading is one pass in a fresh process: the vehicle is stopped
after its first pass. All four bench_809 passes take the tensor route when
armed (128 launches each), so the first one is an armed reading.
"""
import json, os, re, signal, socket, statistics, subprocess, sys, threading, time

E = os.environ
BIN, VBIN, MACMON = E["L4_DIST_STAGE"], E.get("L4_BENCH_809", ""), E["L4_MACMON"]
MODEL, OUT = E["L4_MODEL"], E["L4_OUT"]
L = int(E.get("L4_LEN", 32768))
W8 = int(E.get("L4_WIDTH", 8192))
ORDER = E.get("L4_ORDER", "V W W V V W W V").split()
SUSTAINED = int(E.get("L4_SUSTAINED_PASSES", 4))  # plus the binary's 3 warm passes
MIN_REST, MAX_REST = int(E.get("L4_MIN_REST", 60)), int(E.get("L4_MAX_REST", 600))
SETTLE = int(E.get("L4_SETTLE", 180))
MIN_FREE_GB = float(E.get("L4_MIN_FREE_GB", 60))
COOL_MARGIN_C, PORT, RUN_LIMIT = 4.0, 17671, 900

samples, children = [], []


def sampler():
    p = subprocess.Popen([MACMON, "pipe", "-i", "500"], stdout=subprocess.PIPE, text=True)
    children.append(p)
    with open(f"{OUT}/macmon.tsv", "w") as f:
        f.write("t\tgpu_mhz\tgpu_active\tgpu_w\tgpu_c\n")
        for line in p.stdout:
            d = json.loads(line)
            row = (time.time(), d["gpu_freq_mhz"], d["gpu_active_ratio"], d["gpu_power"], d["temp"]["gpu_temp_avg"])
            samples.append(row)
            f.write("\t".join(f"{x:.3f}" for x in row) + "\n")
            f.flush()


def window(t0, t1):
    rows = [s for s in samples if t0 <= s[0] <= t1]
    busy = [s for s in rows if s[2] > 0.5] or rows
    if not busy:
        sys.exit("REFUSE: no clock samples inside a pass")
    return {"mhz": statistics.mean(s[1] for s in busy), "gpu_w": statistics.mean(s[3] for s in busy),
            "c_start": rows[0][4], "c_end": rows[-1][4]}


def swapouts():
    return int(re.search(r"Swapouts:\s+(\d+)", subprocess.check_output(["vm_stat"], text=True)).group(1))


def free_gb():
    v = subprocess.check_output(["vm_stat"], text=True)
    page = int(re.search(r"page size of (\d+)", v).group(1))
    n = sum(int(re.search(rf"Pages {k}:\s+(\d+)", v).group(1)) for k in ("free", "inactive", "speculative"))
    return n * page / 2**30


def rest(baseline):
    t0 = time.time()
    while time.time() - t0 < MAX_REST:
        c = statistics.mean(s[4] for s in samples[-6:])
        if time.time() - t0 >= MIN_REST and c <= baseline + COOL_MARGIN_C:
            break
        time.sleep(2)
    print(f"  rest {time.time() - t0:.0f}s, GPU {statistics.mean(s[4] for s in samples[-6:]):.1f}C (baseline {baseline:.1f}C)", flush=True)


def stop(p):
    if p.poll() is None:
        p.send_signal(signal.SIGKILL)
    p.wait()


def vehicle(tag, passes_wanted):
    """Per-pass readings from one fresh vehicle process, stopped once it has enough."""
    env = dict(E, B809_LENGTHS=str(L), B809_PASSES=str(max(1, passes_wanted - 3)), BONSAI_GGUF=MODEL,
               B809_TENSOR_ARMED="1", RIIR_PREFILL_ATTN_METAL_TENSOR="1", RIIR_METAL_TENSOR_RELAXED="1")
    so, out = swapouts(), []
    p = subprocess.Popen([VBIN, "--ignored", "--nocapture", "--test-threads=1"], env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    children.append(p)
    timer = threading.Timer(RUN_LIMIT, p.kill)
    timer.start()
    armed = False
    with open(f"{OUT}/{tag}.log", "w") as log:
        for line in p.stdout:
            log.write(line)
            armed |= "prefill attention = matmul2d tensor arm" in line
            m = re.match(r"\s*\[(default/warm|cmma/warm|armed/warm|armed)\]\s+([0-9.]+)s", line)
            if m:
                now, wall = time.time(), float(m.group(2))
                out.append(dict(arm="V", tag=tag, n=len(out) + 1, wall=wall, **window(now - wall, now)))
                if len(out) == passes_wanted:
                    break
    timer.cancel()
    stop(p)
    if len(out) != passes_wanted or not armed:
        sys.exit(f"REFUSE: {tag} gave {len(out)}/{passes_wanted} passes, tensor arm {armed}")
    out[-1]["swapouts"] = swapouts() - so
    return out


def stage_env(width, key):
    """Stage environment. width 0 = the chunked path (512-row compute, full-width body off)."""
    # No inherited RIIR_* switch: any of them can change the route being timed.
    env = {k: v for k, v in E.items() if not k.startswith("RIIR_")}
    env.update(RIIR_DIST_KEY=key, RIIR_DIST_TRACE_WIDTH="1")
    if width:
        env.update(RIIR_DIST_FULL_WIDTH="1", RIIR_DIST_FULL_WIDTH_BLOCK=str(width))
    return env


def stage_args(role, address, max_new=1):
    args = [BIN, "--model", MODEL, "--split", "32", "--ctx", str(L + 256), "--backend", "gpu", "--role", role]
    if role == "tail":
        return args + ["--listen", address]
    prompt = ",".join(str((i * 13 + 7) % 32749) for i in range(L))
    return args + ["--connect", address, "--max-new", str(max_new), "--no-eos", "--prefill-chunk", "512", "--prompt", prompt]


def check_dispatch(tag, role, text, width):
    """Tensor attention launches of one stage's prefill, or a refusal if it left the timed route."""
    rows = [x.split()[1:] for x in text.splitlines() if x.startswith("[width-dispatch]")]
    if sum(int(x[1]) for x in rows) != L or any(int(x[2]) or not int(x[3]) for x in rows):
        sys.exit(f"REFUSE: {tag} {role} dispatches are not all f16-B zero-copy over {L} rows")
    if {int(x[1]) for x in rows} != {width or 512}:
        sys.exit(f"REFUSE: {tag} {role} did not compute in {width or 512}-row blocks")
    if any(int(x[4]) == 0 for x in rows):
        sys.exit(f"REFUSE: {tag} {role} has a block with no tensor attention launch")
    return sum(int(x[4]) for x in rows)


def harness(tag, width=W8, max_new=1, dump=None):
    """One cold split-32 prefill with both stages on this box. `dump` keeps the final logits row."""
    env, address = stage_env(width, os.urandom(32).hex()), f"127.0.0.1:{PORT}"
    so = swapouts()
    logs = {r: f"{OUT}/{tag}_{r}.log" for r in ("head", "tail")}
    with open(logs["tail"], "w") as tl, open(logs["head"], "w") as hl:
        tail = subprocess.Popen(stage_args("tail", address) + (["--dump-logits", dump] if dump else []),
                                env=env, stdout=tl, stderr=tl)
        children.append(tail)
        t0 = time.time()
        while "listening on" not in open(logs["tail"], errors="replace").read():
            if tail.poll() is not None or time.time() - t0 > 180:
                sys.exit(f"REFUSE: {tag} tail did not listen")
            time.sleep(0.5)
        head = subprocess.Popen(stage_args("head", address, max_new), env=env, stdout=hl, stderr=hl)
        children.append(head)
        rc = head.wait(timeout=RUN_LIMIT)
        now = time.time()
        tail.wait(timeout=60)
    text = {r: open(p, errors="replace").read() for r, p in logs.items()}
    m = re.search(rf"^prefill {L} tok in ([0-9.]+)s", text["head"], re.M)
    attn = {r: check_dispatch(tag, r, t, width) for r, t in text.items()}
    if rc or not m:
        sys.exit(f"REFUSE: {tag} head rc={rc}, prefill line {bool(m)}")
    wall = float(m.group(1))
    return [dict(arm="W", tag=tag, n=1, wall=wall, attn_launches=attn, swapouts=swapouts() - so, **window(now - wall, now))]


def show(r):
    print("  {tag} pass {n}: {wall:.2f}s  {mhz:.0f} MHz  {gpu_w:.0f} W  {c_start:.1f}->{c_end:.1f}C  swapouts {s}".format(s=r.get("swapouts", "-"), **r), flush=True)
    return r


def verdicts(sustained, scored):
    first, slow = sustained[0], max(sustained[1:], key=lambda r: r["wall"])
    loss = slow["wall"] / first["wall"] - 1
    clock = first["mhz"] / slow["mhz"] - 1
    if loss < 0.10:
        cause = "D: NOT REPRODUCED"
    elif clock >= 0.7 * loss:
        cause = "D: CLOCKS"
    elif clock < 0.3 * loss:
        cause = "D: NOT CLOCKS"
    else:
        cause = "D: MIXED"
    print(f"{cause} (slowest pass +{loss:.1%} wall, clock accounts for +{clock:.1%})")
    v = [r["wall"] for r in scored if r["arm"] == "V"]
    w = [r["wall"] for r in scored if r["arm"] == "W"]
    ratio, spread = statistics.median(v) / statistics.median(w), max(v) / min(v)
    swapped = max(r["swapouts"] for r in scored)
    print(f"V {v} median {statistics.median(v):.2f}s spread {spread:.3f}x | W8 {w} median {statistics.median(w):.2f}s | ratio {ratio:.3f}x | max swapouts {swapped}")
    if spread > 1.05:
        print("P1: VOID (vehicle drift was not controlled)")
    elif swapped > 10000:
        print("P1: VOID (a scored run swapped)")
    else:
        print("P1:", "PASS" if ratio >= 0.95 else "FAIL", f"({ratio:.3f}x against 0.95x)")


def prepare():
    """Admission, sampler and settled idle temperature. Returns the baseline in C."""
    os.makedirs(OUT, exist_ok=True)
    free = free_gb()
    print(f"host {socket.gethostname()} free {free:.1f} GB, swap {subprocess.check_output(['sysctl', '-n', 'vm.swapusage'], text=True).strip()}")
    if free < MIN_FREE_GB:
        sys.exit(f"REFUSE: {free:.1f} GB free, need {MIN_FREE_GB}")
    subprocess.run(["shasum", "-a", "256"] + [b for b in (BIN, VBIN, MACMON) if b], check=True)
    threading.Thread(target=sampler, daemon=True).start()
    time.sleep(SETTLE)  # a previous job's heat must not become the baseline
    if len(samples) < 4:
        sys.exit("REFUSE: macmon gives no samples")
    return statistics.mean(s[4] for s in samples[-10:])


def main():
    baseline = prepare()
    rows = []
    print(f"=== scored, order {' '.join(ORDER)} ===", flush=True)
    for i, arm in enumerate(ORDER, 1):
        rest(baseline)
        rows += map(show, vehicle(f"s{i}_V", 1) if arm == "V" else harness(f"s{i}_W"))
    rest(baseline)
    print("=== sustained vehicle, one process, no rest ===", flush=True)
    sustained = list(map(show, vehicle("sustained", 3 + SUSTAINED)))
    json.dump({"baseline_c": baseline, "scored": rows, "sustained": sustained}, open(f"{OUT}/readings.json", "w"), indent=1)
    print("=== verdicts ===")
    verdicts(sustained, rows)
    print("I1344-L4-DONE")


if __name__ == "__main__":
    try:
        main()
    finally:
        for c in children:
            if c.poll() is None:
                c.kill()
