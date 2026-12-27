#!/usr/bin/env python3
"""Issue 1263 T4b: the two-box prefill cell (amo head, bmo tail).

Rules are pre-registered in Plan 641 section 8; this file only measures and
applies them. One rig job per box walks the same fixed schedule, so the tail
box opens no control port: `T4B_ROLE=tail` on bmo, `T4B_ROLE=head` on amo, with
one shared `T4B_KEY` (the wire's own authentication key). The head never listens
off loopback. bmo takes the packaged executable, never this source.
"""
import json, math, os, re, statistics, struct, subprocess, sys, time

import i1344_l4_drift_cell as cell

WIDTHS = {"C512": 0, "W2048": 2048, "W4096": 4096, "W8192": 8192}
LENGTHS, REPS, DECIDES = (32768, 16384), 3, 32768
BAR, MAX_SPREAD, MAX_SWAPOUTS, MAX_WIRE, MAX_KL, MODEL_BAND = 1.084, 1.05, 10000, 0.01, 1e-4, 0.10
TAIL_ADDR, TAIL_SSH = "192.168.10.2", "katopz@192.168.10.2"
SSH = ["-o", "ConnectTimeout=5", "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3", "-o", "BatchMode=yes"]
PEER_LIMIT = 1800  # the tail sits through the head's one-box runs and rests


def schedule(pick, smoke=False):
    """Every run in order: (tag, arm, length, two_box, check). Arms rotate each round."""
    two = list(dict.fromkeys([pick, "W8192", "C512"]))
    if smoke:
        return [("check_" + pick, pick, 2048, True, True), ("smoke_O", "O", 8192, False, False),
                ("smoke_V", "V", 2048, False, False), ("smoke_" + pick, pick, 2048, True, False)]
    runs = [(f"check_{a}", a, DECIDES, True, True) for a in two]
    arms = two + ["O", "V"]
    for n in LENGTHS:
        for k in range(REPS):
            runs += [(f"L{n}_r{k + 1}_{a}", a, n, a in two, False) for a in arms[k:] + arms[:k]]
    return runs


def leg(text, role, name):
    """Milliseconds of one leg, and the wall, from the role's last step-timing line."""
    m = re.findall(rf"step-timing\[{role}\]: n=\d+ wall=([0-9.]+)ms.*? {name}=([0-9.]+) ", text)
    if not m:
        sys.exit(f"REFUSE: no step timing from the {role}")
    return float(m[-1][1]), float(m[-1][0])


def kl(p_path, q_path):
    """KL(two-box || one-box) in nats over the final logits row."""
    rows = []
    for path in (p_path, q_path):
        raw = open(path, "rb").read()
        x = struct.unpack(f"<{len(raw) // 4}f", raw)
        if not x or not all(map(math.isfinite, x)):
            sys.exit(f"REFUSE: {path} has no finite logits row")
        top = max(x)
        z = top + math.log(math.fsum(math.exp(v - top) for v in x))
        rows.append([v - z for v in x])
    if len(rows[0]) != len(rows[1]):
        sys.exit("REFUSE: the logits rows differ in length")
    return math.fsum(math.exp(a) * (a - b) for a, b in zip(*rows))


def generated(path):
    m = re.search(r"^generated: \[(.*)\]", open(path, errors="replace").read(), re.M)
    return m.group(1).split(", ") if m else []


def remote(*cmd):
    """One bounded single-process command on the tail box."""
    return subprocess.run(["ssh", *SSH, TAIL_SSH, "perl", "-e", "'alarm shift; exec @ARGV'", "20", *cmd],
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=60).stdout


def fetch(name, into):
    subprocess.run(["scp", "-q", *SSH, f"{TAIL_SSH}:{os.environ['T4B_TAIL_OUT']}/{name}", into], check=True, timeout=120)


def wire_probe(tag):
    route = subprocess.check_output(["route", "-n", "get", TAIL_ADDR], text=True)
    ping = subprocess.run(["ping", "-c", "50", "-i", "0.1", "-s", "1400", TAIL_ADDR],
                          stdout=subprocess.PIPE, text=True, timeout=60).stdout
    avg = re.search(r"= [0-9.]+/([0-9.]+)/", ping)
    if "interface: bridge0" not in route or " 0.0% packet loss" not in ping or not avg or float(avg.group(1)) >= 1.0:
        sys.exit(f"REFUSE: {tag} wire is unhealthy (route or ping)\n{ping[-300:]}")
    print(f"  wire: bridge0, 50/50 pings, {avg.group(1)} ms", flush=True)


def preflight():
    p = subprocess.run(["sh", os.environ["T4B_PREFLIGHT"]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=300)
    print(p.stdout, flush=True)
    if p.returncode or "PROVENANCE:" not in p.stdout:
        sys.exit("REFUSE: bench_preflight did not pass")


def tail_side(runs):
    baseline = cell.prepare()
    for i, (tag, arm, n, two_box, check) in enumerate(runs):
        if not two_box:
            continue
        cell.L, width = n, WIDTHS[arm]
        cell.rest(baseline)
        env = dict(cell.stage_env(width, os.environ["T4B_KEY"]), RIIR_DIST_STEP_TIMING="1")
        args = cell.stage_args("tail", f"{TAIL_ADDR}:{cell.PORT + i}")
        if check:
            args += ["--dump-logits", f"{cell.OUT}/{tag}_tail.f32"]
        so, log = cell.swapouts(), f"{cell.OUT}/{tag}_tail.log"
        with open(log, "w") as f:
            p = subprocess.Popen(args, env=env, stdout=f, stderr=f)
            cell.children.append(p)
            rc = p.wait(timeout=PEER_LIMIT)
        text = open(log, errors="replace").read()
        if rc:
            sys.exit(f"REFUSE: {tag} tail rc={rc}")
        send, wall = leg(text, "tail", "send")
        row = dict(tag=tag, attn=cell.check_dispatch(tag, "tail", text, width), swapouts=cell.swapouts() - so, wire=send / wall)
        with open(f"{cell.OUT}/tail.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print(row, flush=True)
    open(f"{cell.OUT}/TAIL-DONE", "w").close()
    print("I1263-T4B-TAIL-DONE")


def two_box_head(tag, i, width, max_new):
    wire_probe(tag)
    t0 = time.time()
    while "listening on" not in remote("grep", "-h", "listening", f"{os.environ['T4B_TAIL_OUT']}/{tag}_tail.log"):
        if time.time() - t0 > PEER_LIMIT:
            sys.exit(f"REFUSE: {tag} the tail never listened")
        time.sleep(3)
    env = dict(cell.stage_env(width, os.environ["T4B_KEY"]), RIIR_DIST_STEP_TIMING="1")
    so, log = cell.swapouts(), f"{cell.OUT}/{tag}_head.log"
    with open(log, "w") as f:
        p = subprocess.Popen(cell.stage_args("head", f"{TAIL_ADDR}:{cell.PORT + i}", max_new), env=env, stdout=f, stderr=f)
        cell.children.append(p)
        t0, looked = time.time(), 0
        while p.poll() is None:
            if time.time() - t0 > cell.RUN_LIMIT:
                sys.exit(f"REFUSE: {tag} head ran past {cell.RUN_LIMIT}s")
            held = subprocess.run(["lsof", "-nP", "-a", "-p", str(p.pid), "-iTCP", "-sTCP:LISTEN"], stdout=subprocess.PIPE, text=True).stdout
            looked += 1
            if held.strip():
                sys.exit(f"REFUSE: {tag} the head box holds a LISTEN socket\n{held}")
            try:
                p.wait(timeout=5)  # returns at exit, so the clock window ends with the run
            except subprocess.TimeoutExpired:
                pass
        now = time.time()
    text = open(log, errors="replace").read()
    m = re.search(rf"^prefill {cell.L} tok in ([0-9.]+)s", text, re.M)
    if p.returncode or not m or not looked:
        sys.exit(f"REFUSE: {tag} head rc={p.returncode}, prefill line {bool(m)}, listen checks {looked}")
    wall, (send, whole) = float(m.group(1)), leg(text, "head", "send")
    return dict(tag=tag, n=1, wall=wall, attn=cell.check_dispatch(tag, "head", text, width), swapouts=cell.swapouts() - so,
                wire=send / whole, **cell.window(now - wall, now))


def head_side(runs, one_box_arm):
    baseline, rows, checks = cell.prepare(), [], []
    for i, (tag, arm, n, two_box, check) in enumerate(runs):
        cell.L = n
        cell.rest(baseline)
        if two_box:
            row = two_box_head(tag, i, WIDTHS[arm], 16 if check else 1)
        elif arm == "V":
            row = cell.vehicle(tag, 1)[0]
        else:
            row = cell.harness(tag, WIDTHS[one_box_arm])[0]
        cell.show(row)
        if not check:
            rows.append(dict(row, arm=arm, length=n))
            continue
        ref = f"{cell.OUT}/{tag}_ref.f32"
        cell.harness(f"{tag}_ref", WIDTHS[arm], 16, ref)
        fetch(f"{tag}_tail.f32", cell.OUT)
        ours, want = generated(f"{cell.OUT}/{tag}_head.log"), generated(f"{cell.OUT}/{tag}_ref_head.log")
        div = kl(f"{cell.OUT}/{tag}_tail.f32", ref)
        checks.append(dict(arm=arm, tokens=ours, same=ours == want and len(ours) == 16, kl=div))
        print(f"  check {arm}: 16 tokens identical {checks[-1]['same']}, first {ours[:1]}, KL {div:.3e}", flush=True)
        if not checks[-1]["same"] or not div <= MAX_KL:
            sys.exit(f"REFUSE: {arm} two-box output does not match one box")
    for _ in range(24):
        if remote("ls", f"{os.environ['T4B_TAIL_OUT']}/TAIL-DONE").strip():
            break
        time.sleep(5)
    else:
        sys.exit("REFUSE: the tail box did not finish")
    fetch("tail.jsonl", cell.OUT)
    tail = {r["tag"]: r for r in map(json.loads, open(f"{cell.OUT}/tail.jsonl"))}
    json.dump(dict(baseline_c=baseline, rows=rows, checks=checks, tail=tail), open(f"{cell.OUT}/readings.json", "w"), indent=1)
    return rows, tail


def verdict(rows, tail, pick, projected):
    two = list(dict.fromkeys([pick, "W8192", "C512"]))
    refused, void, med = [], [], {}
    for n in LENGTHS:
        for a in two + ["O", "V"]:
            mine = [r for r in rows if r["arm"] == a and r["length"] == n]
            walls = [r["wall"] for r in mine]
            if len(walls) != REPS:
                return [f"T4b: VOID ({a} at {n} has {len(walls)} of {REPS} runs)"]
            med[a, n], spread = statistics.median(walls), max(walls) / min(walls)
            print(f"{n} {a}: {walls} median {med[a, n]:.3f}s = {n / med[a, n]:.1f} tok/s, spread {spread:.3f}x")
            if spread > MAX_SPREAD:
                void.append(f"{a}@{n} spread {spread:.3f}x")
            for r in mine:
                sides = [r] + ([tail[r["tag"]]] if a in two else [])
                if max(s["swapouts"] for s in sides) > MAX_SWAPOUTS:
                    void.append(f"{r['tag']} swapped")
                if a in two and max(s["wire"] for s in sides) > MAX_WIRE:
                    refused.append(f"{r['tag']} wire {max(s['wire'] for s in sides):.2%}")
    if void:
        return [f"T4b: VOID ({'; '.join(void)})"]
    if refused:
        return [f"T4b: REFUSED until the wire share is explained ({'; '.join(refused)})"]
    out = []
    for n in LENGTHS:
        best = min(med["O", n], med["V", n])
        ratio = {a: best / med[a, n] for a in two}
        out.append(f"{n}{'' if n == DECIDES else ' (does not decide)'}: against the best one-box "
                   + ", ".join(f"{a} {r:.3f}x" for a, r in ratio.items()))
        if n == DECIDES:
            if ratio[pick] >= BAR:
                out.append(f"T4b: PASS, {pick} {ratio[pick]:.3f}x against {BAR}x (a candidate, not a promotion)")
            else:
                other = [a for a in two if ratio[a] >= BAR]
                out.append(f"T4b: MISS, {pick} {ratio[pick]:.3f}x against {BAR}x"
                           + (f"; {other} cleared it, evidence for a new registration only" if other else "; the split is demoted"))
            po = med["O", n] / med[pick, n]
            out.append(f"pipeline model: {pick}/O {po:.3f}x, T4a projected {projected:.3f}x, "
                       + ("HELD" if abs(po / projected - 1) <= MODEL_BAND else "WRONG"))
            if med["W8192", n] > med["C512", n]:
                out.append("arm B is slower than C512 on two boxes: demote W8192 and the full-width body for this use")
    return out


def self_test():
    for pick, arms in (("W2048", 5), ("C512", 4), ("W8192", 4)):
        runs = schedule(pick)
        assert len(runs) == (arms - 2) + arms * REPS * len(LENGTHS) and len({r[0] for r in runs}) == len(runs)

    def cellrows(p=20.0, b=24.0, o=37.0, **kw):
        w = {"W2048": p, "W8192": b, "C512": 21.0, "O": o, "V": 38.0}
        rows = [dict(tag=f"{a}{n}{k}", arm=a, length=n, wall=x, swapouts=0, wire=0.001)
                for n in LENGTHS for a, x in w.items() for k in range(REPS)]
        rows[0].update(kw)
        return rows, {r["tag"]: dict(swapouts=0, wire=0.001) for r in rows}

    def v(rows, tail, projected=1.88):
        return " | ".join(verdict(rows, tail, "W2048", projected))
    assert "PASS, W2048 1.850x" in v(*cellrows()) and "HELD" in v(*cellrows()) and "demote W8192" in v(*cellrows())
    assert "WRONG" in v(*cellrows(), projected=1.5)
    assert "MISS" in v(*cellrows(p=36.0)) and "new registration" in v(*cellrows(p=36.0))
    assert "VOID" in v(*cellrows(wall=30.0)) and "VOID" in v(*cellrows(swapouts=20000)) and "REFUSED" in v(*cellrows(wire=0.02))
    rows, tail = cellrows()
    tail[rows[0]["tag"]]["swapouts"] = 20000
    assert "VOID" in v(rows, tail) and "VOID" in v(rows[1:], tail)
    line = ("step-timing[head]: n=64 wall=2000.0ms submit=0.0 finish=0.0 send=10.0 recv=5.0 fwd=0.0 pfwd=1.0 enc=2.0 "
            "| per-step ms: submit 0.000 finish 0.000 send 0.156 recv 0.078 fwd 0.000")
    assert leg(line, "head", "send") == (10.0, 2000.0)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        for name, row in (("a", (1.0, 2.0, 3.0)), ("b", (1.0, 2.0, 3.0)), ("c", (3.0, 2.0, 1.0))):
            open(f"{d}/{name}", "wb").write(struct.pack("<3f", *row))
        assert kl(f"{d}/a", f"{d}/b") == 0.0 and abs(kl(f"{d}/a", f"{d}/c") - 1.1504) < 1e-3
    print("SELF-TEST PASS")


def main():
    smoke, role, pick = "--smoke" in sys.argv, os.environ["T4B_ROLE"], os.environ["T4B_PICK"]
    if pick not in WIDTHS or not re.fullmatch("[0-9a-f]{64}", os.environ["T4B_KEY"]):
        sys.exit("REFUSE: T4B_PICK or T4B_KEY is malformed")
    if os.path.isdir(cell.OUT) and os.listdir(cell.OUT):
        sys.exit(f"REFUSE: {cell.OUT} holds an earlier run")  # a stale log would read as a listening tail
    runs = schedule(pick, smoke)
    preflight()
    if role == "tail":
        return tail_side(runs)
    rows, tail = head_side(runs, os.environ["T4B_ONE_BOX"])
    if smoke:
        return print("T4B-SMOKE-DONE (no verdict)")
    print("=== verdict ===")
    print("\n".join(verdict(rows, tail, pick, float(os.environ["T4B_PROJECTED"]))))
    print("I1263-T4B-DONE")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        self_test()
        sys.exit()
    try:
        main()
    finally:
        for c in cell.children:
            if c.poll() is None:
                c.kill()
