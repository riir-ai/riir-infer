# Bench 1341 — Issue 1328 task-4 dense half: the k4v2-g128 posture vs the Q8KV-class incumbent on the DENSE Gemma 2 control (does the Bench-1335 PASS transfer?)

**Status:** COMPLETE — G-K0 / G-K3 + determinism ×2 PASS; **G-K1 and G-K2 FAIL**, recorded per
the bars' own failure clause. The g128 challenger's aggregate accuracy bill on the dense control
is **+1.7089 ppl — ~16× the q8 incumbent's +0.1047**, over the 1.0967 live bar. The Bench-1335
g128 PASS (+0.0225 on the folded ternary fixture) **does NOT transfer to the dense model** —
the lossy-surface per-model law: any dense-model claim of the g128 posture needs its own
pricing. Task 3's ternary-scoped viability record (Bench 1335) is unchanged; the league gate
(census finding 1's ctx ≥ 16K decode-row trigger) is untouched.

- **Claim lane:** codex-1328@m3, epoch 1797316800 — lease folds at this record (scope
  discharged).
- **Rig job:** amo Shared lane `01a2787c-3988-77a2-ba64-8630ecf95c6d`, exit 0. Retry of
  `01a27871-86af-72f2-b3dd-7f8d68edc81d`, which died at 9 s (exit 101) on a **mirror-cwd bug**:
  the `--mirror` posture runs at the per-job mirror ROOT and the submitted command never
  `cd riir-infer`, so cargo resolved no manifest — nothing ran, no state written. The retry's
  command adds `cd riir-infer` + an explicit empty-gates guard. Pins: riir-infer `523a1dc4` +
  katgpt-rs `42a8ae012` (rig worktree + mirror; per-job mirror targets, torn down by the rig).
  The PRINTED verdicts adjudicate — the process exits 0 because the determinism diff passed;
  the issue's task line pre-warned exactly this shape.
- **Box:** amo (M5 Ultra 96 GB), CPU-only cell (the dense CPU path; no GPU arm), Shared lane,
  cores 8 (`RAYON_NUM_THREADS=8`, `-j 8`; build 20.98 s warm-mirror), `quiet_at_start: false` —
  load disclosed. The scored numbers are load-invariant by construction (per-head parallel sums
  independent, matvecs sequential; proven by the determinism leg: two full runs under different
  instantaneous load, byte-identical gates). NO timing claims ride this cell (the log's wall
  lines are disclosed, never claimed).
- **Binary:** release, `--no-default-features --features spike_census_t3,kvarn_kvq_ternary`,
  bin `spike_census_t3_kv_ab`.
- **Model:** `gemma-2-2b-it-f16.gguf` — the ARCHIVED DENSE CONTROL (amo builder copy,
  5,235,213,856 B; retired from m3's riir-train data per Issue 617). 26 layers ALL
  full-attention (no GDN), n_embd 2304, kv_heads 4 × head_dim 256 → **kv_dim 1024 per layer**
  — the same per-layer geometry the league byte pins price, ×26 layers. A SEPARATE control
  from Bench 1335's folded ternary checkpoint (64 layers, 16 FA): dense-vs-dense within this
  cell (paired plain / f16 / q8 / k4v2g128, one process).
- **Protocol:** the 919-T3 dense harness verbatim (4 passage families × REPEATS 3, cal/eval
  halves, eval 960 scored tokens, seq_len 512, seed 919) + ONE env-armed arm
  `T3_KV_K4V2_G128=1`: K@4 varn (612 B) + V@2 GROUPED g128 (`group_size = Some(128)`, f32
  scale+zp) = **932 B/FA-layer-token** — the same backend posture Bench 1335 priced, through
  the tile-flush mirror (open tiles raw-exact; closed tiles dequantized at the codec's close
  rule, pos % 128 == 127 or final). G-K bars pre-registered in the issue BEFORE any run (the
  same G-K0..K3 as task 2b), computed live same-run. q8 + f16 re-run in the SAME process.

## Arms (ppl | Δppl vs f16 | MAD | early-pos ppl)

| arm | ppl | Δppl | MAD | early ppl |
|---|---|---|---|---|
| plain | 26.2099 | +0.0000 | 0.00000 | 4947.3678 |
| f16 (RawF32) | 26.2099 | +0.0000 | 0.00000 | 4947.3678 |
| q8 (Q8Absmax, 8.5 bpw) | 26.3146 | +0.1047 | 0.02554 | 4940.7388 |
| exempt (9.5 bpw) | 26.1630 | −0.0469 | 0.01604 | 4937.4690 |
| exempt_rand (9.5 bpw) | 26.2552 | +0.0452 | 0.02102 | 4897.9584 |
| **k4v2g128 (932 B/FA-layer-token)** | **27.9188** | **+1.7089** | not printed | **4947.3678** (derived from G-K3's +0.0000) |

## Per-family mean NLL (nats) — k4v2g128−f16 deltas as printed; absolutes derived

| family | f16 | q8−f16 | k4v2g128−f16 | k4v2g128 (derived) |
|---|---|---|---|---|
| passage1 | 3.4487 | −0.0022 | +0.0200 | 3.4687 |
| passage2 | 3.4462 | +0.0140 | **+0.1159** | 3.5621 |
| passage3 | 3.1497 | +0.0017 | +0.0393 | 3.1890 |
| passage4 | 3.0359 | +0.0023 | +0.0757 | 3.1116 |

Family ordering is DISCLOSED, never gated (the G-K2 law): k4v2g128 loses to q8 on **every**
family — consistent ordering, not noise-level reversal.

## Closed-tile diagnostic (per-family mean ΔNLL vs f16, first tile close onward, reset per chunk)

| family | ΔNLL after close | scored closed positions |
|---|---|---|
| passage1 | +0.044107 | 105/232 |
| passage2 | +0.247298 | 112/239 |
| passage3 | +0.083760 | 112/239 |
| passage4 | +0.153868 | 123/250 |

Every family carries scored closed tiles — the comparison is VALID (a family with no scored
closed tile would invalidate it; none did). The bill is the CLOSED-tile dequant, uniformly
positive across families; open-tile reads are raw-exact (G-K3's +0.0000, structural: EARLY_POS
8 < tile 128 — the same disclosed tile-geometry artifact as Benches 1334/1335).

## The pre-registered gates vs measured

| gate | pre-registered bar | measured | verdict |
|---|---|---|---|
| G-K0 paired ceiling | G0 = mean \|Δnll(f16−plain)\| ≤ 1e-4, same run | **0.000e0** | **PASS** |
| G-K1 aggregate parity | Δppl(k4v2g128) ≤ 10×max(\|Δppl(q8)\|, 0.001) + 0.05 = **1.0967** (computed live: q8 +0.1047) | **+1.7089** | **FAIL — the falsifier fired** |
| G-K2 per-family retention | every family ΔNLL ≤ 0.10 nats | max **+0.1159** (passage2) | **FAIL** |
| G-K3 early-pos sink band | Δearly-ppl ≤ 0.15 | +0.0000 (structural) | PASS |
| determinism ×2 | same binary + model + seed → byte-identical | gates1 == gates2 (1056 B each, `diff -u` empty, exit 0); run logs 3372 B each | PASS |

Sidecar: the 919-lane diagonal census `gemma-2-2b-it-f16.kvdiag.json` (533,695 B),
BLAKE3 `054ede9769d301c2f9a05ad206d4821100d13961da5e3ad649298becf9ae410b` (final state dir).
State: `~/.local/state/riir-infer/i1328-523a1dc4/{run1.log,run2.log,gates1,gates2,…}` on amo.

## Findings (decision content)

1. **Dense transfer FAILS (this record's verdict).** The g128 middle posture's accuracy bill on
   dense gemma-2-2b is ~16× the q8 incumbent's and misses the live bar by 0.61 ppl. Bench
   1335's PASS is **ternary-fixture-scoped**; the serving lane's accuracy record stays
   ternary-only. Any future DENSE-model claim of the k4v2g128 posture needs its own pre-registered
   pricing at that model — this cell does not price one.
2. **The dense control is more KV-quant-sensitive overall.** q8's own bill is +0.1047 (MAD
   0.02554) vs +0.0030 on the ternary fixture — the bar formula multiplies the same-run q8
   delta, so the bar itself widened 0.0803 → 1.0967 to absorb it, and the challenger still
   missed. The bill is V@2-dominated (the codec-bite population-dependence), now compounded by
   26 FA layers vs the ternary checkpoint's 16.
3. **G-MAIN measured POSITIVE on dense — corroborating datum, disclosed never gated.** exempt
   −0.0469 < exempt_rand +0.0452 (ppl; MAD 0.01604 vs 0.02102): the measured-diagonal KV
   exemption carries policy value on dense gemma-2, where the ternary qwen35 checkpoint
   measured NEGATIVE twice (Benches 1334/1335 disclosed). Consistent with katgpt-rs Issue 919
   T3's mechanism attribution — QK-norm squashes per-channel scale upstream of the cache
   (the qwen35 league checkpoint is QK-normed; dense gemma-2 is not).
4. **Mechanism hypotheses for the dense FAIL (disclosed, unproven):** the K@4-varn equalization
   was validated on the ternary fixture's distributions; dense gemma-2 (softmax attention, no
   Hadamard fold, its own V-outlier population) reads differently. No mechanism fix is claimed;
   the lane's serving scope stays the ternary checkpoint.
5. **Determinism rode differing load:** run 1 vs run 2 executed under different instantaneous
   box load (shared lane, quiet_at_start false) and produced byte-identical gates — the
   load-invariance construction holds on the dense path too.

## Reproduce

```
agent-mail rig run amo --shared --key i1328-dense-523a1dc4 --cores 8 --mem 16 --est 30m \
  --worktree riir-infer@523a1dc4 --mirror katgpt-rs@42a8ae012 -- \
  'set -eu; cd riir-infer; out=<fresh dir>; T3_KV_K4V2_G128=1 \
   "$CARGO_TARGET_DIR/release/spike_census_t3_kv_ab" \
   --gguf "$HOME/git/riir-train/data/gemma-2-2b-it-f16.gguf" \
   --out "$out" --seq-len 512 --seed 919'
```

(cargo build first: `--release --no-default-features --features spike_census_t3,kvarn_kvq_ternary
--bin spike_census_t3_kv_ab`; ⚠ with `--mirror` the cwd is the mirror ROOT — `cd riir-infer`
first; the failed first attempt is the measured precedent.)
