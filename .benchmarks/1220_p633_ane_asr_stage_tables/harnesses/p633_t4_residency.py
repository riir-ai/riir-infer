#!/usr/bin/env python3
"""Issue 1220 T4 — warm residency + switch cost (the "cached may help" half, measured).

Three measurements, one process, rows to <out-dir>/p633_t4_cells.jsonl:

  1. STAGE   — what it costs to bring the ANE lane up from a cold process, stage by stage
               (imports → NeMo host model → ChindaASR client → ANE encoder graphs → ANE
               decode tail), with the host RSS after each stage (the MEMORY COST DISCLOSED —
               host-side resident bytes; the ANE device's own residency is not in RSS).
  2. PLAN    — per graph (encoder first/step, dec_step, joint b1/b28/b56/b112): load from
               the .mlpackage (compiled on EVERY load) vs from a cached compiled plan
               (.mlmodelc via CompiledMLModel) — the plan-cache lever — plus first-predict
               and steady-predict latency. Arms INTERLEAVED per repetition (A,B,A,B…; the
               sequential-arm law), median reported with min/max.
  3. SWITCH  — with the lane RESIDENT: one clip's wall back-to-back (warm) vs after idle
               gaps (the clip/utterance-boundary switch the governor would make — a
               resident lane re-entering after the CPU rung held the stream).

Box law: quiet-box preflight at start (refuses rc 3 unless --allow-load, stamped on rows).
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

T_PROC0 = time.perf_counter()
HERE = os.path.dirname(os.path.abspath(__file__))
PREFLIGHT_DEFAULT = "/Users/katopz/git/riir-reflex/scripts/bench_preflight.sh"
GRAPHS = ("enc_first", "enc_step", "dec_step", "joint_b1", "joint_b28", "joint_b56",
          "joint_b112")
REFUSED_RC = 3


def log(*a):
    print("[p633-t4]", *a, flush=True)


def rss_mb():
    out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    return round(int(out.stdout.strip() or 0) / 1024.0, 1)


def preflight(path):
    if not os.path.exists(path):
        return "PROVENANCE: preflight-missing", True
    r = subprocess.run([path], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    out = r.stdout + r.stderr
    prov = next((l for l in out.splitlines() if l.startswith("PROVENANCE:")),
                "PROVENANCE: unparsed")
    return prov, ("✗" in out) or ("REFUSE" in out)


class Sink:
    def __init__(self, out_dir, prov, waived):
        self.path = os.path.join(out_dir, "p633_t4_cells.jsonl")
        self.base = {"provenance": prov, "load_waived": waived}

    def emit(self, row):
        row = dict(row, **self.base)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        log(json.dumps(row, ensure_ascii=False))


def dummy_inputs(spec, np):
    """Zero inputs of the graph's declared shapes/dtypes (a load/latency probe — the
    values never matter; the graph is fixed-shape)."""
    dt = {65568: np.float32, 65552: np.float16, 131104: np.int32}
    ins = {}
    for i in spec.description.input:
        ma = i.type.multiArrayType
        ins[i.name] = np.zeros(list(ma.shape), dtype=dt.get(ma.dataType, np.float32))
    return ins


def stat(xs):
    return {"median_ms": round(statistics.median(xs) * 1e3, 2),
            "min_ms": round(min(xs) * 1e3, 2), "max_ms": round(max(xs) * 1e3, 2),
            "n": len(xs)}


def plan_cell(sink, ane_dir, reps, steady):
    import numpy as np
    import coremltools as ct
    cu = ct.ComputeUnit.CPU_AND_NE
    cache = tempfile.mkdtemp(prefix="p633_t4_plans_")
    try:
        for g in GRAPHS:
            pkg = os.path.join(ane_dir, f"openthai_{g}.mlpackage")
            spec = ct.utils.load_spec(pkg)
            ins = dummy_inputs(spec, np)
            # build the cached plan once (outside every timed region)
            seed = ct.models.MLModel(pkg, compute_units=cu)
            plan = os.path.join(cache, f"{g}.mlmodelc")
            shutil.copytree(seed.get_compiled_model_path(), plan)
            del seed
            arms = {"pkg": {"load": [], "first": []}, "plan": {"load": [], "first": []}}
            for _ in range(reps):
                for arm in ("pkg", "plan"):  # interleaved A,B per repetition
                    t0 = time.perf_counter()
                    m = (ct.models.MLModel(pkg, compute_units=cu) if arm == "pkg"
                         else ct.models.CompiledMLModel(plan, compute_units=cu))
                    arms[arm]["load"].append(time.perf_counter() - t0)
                    t0 = time.perf_counter()
                    m.predict(ins)
                    arms[arm]["first"].append(time.perf_counter() - t0)
                    del m
            m = ct.models.CompiledMLModel(plan, compute_units=cu)
            m.predict(ins)
            st = []
            for _ in range(steady):
                t0 = time.perf_counter()
                m.predict(ins)
                st.append(time.perf_counter() - t0)
            del m
            sink.emit({"cell": "T4-plan", "graph": g,
                       "load_pkg": stat(arms["pkg"]["load"]),
                       "load_plan": stat(arms["plan"]["load"]),
                       "first_predict_pkg": stat(arms["pkg"]["first"]),
                       "first_predict_plan": stat(arms["plan"]["first"]),
                       "steady_predict": stat(st),
                       "plan_bytes": sum(os.path.getsize(os.path.join(dp, f))
                                         for dp, _, fs in os.walk(plan) for f in fs)})
    finally:
        shutil.rmtree(cache, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--reps", type=int, default=5, help="interleaved load reps per arm")
    ap.add_argument("--steady", type=int, default=50, help="steady predicts per graph")
    ap.add_argument("--gaps", default="0,0,0,5,30,120",
                    help="idle seconds before each resident switch clip")
    ap.add_argument("--preflight", default=PREFLIGHT_DEFAULT)
    ap.add_argument("--allow-load", action="store_true")
    ap.add_argument("--rev", default="unknown")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    prov, refused = preflight(args.preflight)
    log(prov)
    if refused and not args.allow_load:
        log("preflight refused — cell not run (exit 3)")
        sys.exit(REFUSED_RC)
    sink = Sink(args.out_dir, prov, refused)
    asr = os.path.abspath(args.asr_dir)
    sys.path.insert(0, os.path.join(asr, "iapp", "serve"))
    sys.path.insert(0, asr)
    sys.path.insert(0, HERE)

    # 1. STAGE — cold process → resident lane
    stages, last = [], [time.perf_counter()]

    def hook(name):
        now = time.perf_counter()
        stages.append({"stage": name, "s": round(now - last[0], 3), "rss_mb": rss_mb()})
        last[0] = now

    rss0 = rss_mb()
    import numpy  # noqa: F401
    import torch  # noqa: F401
    import coremltools  # noqa: F401
    import soundfile as sf
    hook("imports")
    from p633_t0_rusage import AneLane
    from p633_p1 import load_manifest
    from p633_p24 import ANE_DIR
    lane = AneLane(args.threads, stage_hook=hook)
    sink.emit({"cell": "T4-stage", "rss_start_mb": rss0, "stages": stages,
               "process_to_resident_s": round(time.perf_counter() - T_PROC0, 3),
               "rss_resident_mb": rss_mb(), "rev": args.rev})

    # 3. SWITCH — resident lane, one fixed clip per family, idle gaps between
    for family in ("fleurs-th", "tvspeech"):
        c = load_manifest(family)["clips"][0]
        wave, _sr = sf.read(os.path.join(asr, c["path"]), dtype="float32")
        if wave.ndim > 1:
            wave = wave[:, 0]
        rows = []
        for gap in [float(g) for g in args.gaps.split(",") if g]:
            time.sleep(gap)
            t0 = time.perf_counter()
            toks, mel, enc, dec = lane.decode(wave)
            rows.append({"idle_s": gap, "wall_s": round(time.perf_counter() - t0, 4),
                         "enc_s": round(enc, 4), "dec_s": round(dec, 4),
                         "n_tokens": len(toks)})
        sink.emit({"cell": "T4-switch", "family": family, "clip": c["path"],
                   "audio_s": c["audio_s"], "rows": rows,
                   "tokens_identical": len({r["n_tokens"] for r in rows}) == 1,
                   "rev": args.rev})

    # 2. PLAN — per-graph plan-cache lever (fresh model objects; the lane stays resident)
    plan_cell(sink, ANE_DIR, args.reps, args.steady)
    sink.emit({"cell": "T4-end", "rss_end_mb": rss_mb(),
               "total_s": round(time.perf_counter() - T_PROC0, 3), "rev": args.rev})


if __name__ == "__main__":
    main()
