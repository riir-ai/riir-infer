# 006 — ANE posture governor: PoC spec (issue 1220 T3)

**Status:** SPEC ONLY — authored 2026-12-01 (katgpt-rs-52@amo) after the T0/T2/T4/T5 reads; **NO runtime wiring** (issue 1220 T3 law). The default flip stays owner-gated on the explicit per-family quality acceptance (the lossy-surface rule) and on T1 (energy; sudoers-gated) only if the sustain case (V2) is claimed — the capacity case below does not need T1.

**Scope law:** first and only consumer = the plan 633 ASR lane (`riir-infer-ane` + the p633 harness, `.benchmarks/1220_p633_ane_asr_stage_tables/harnesses/`). No generic "compute-tier governor" engine before a second consumer (the seam law).

## What the measurements changed (the governor's job, restated)

The directive asked for "ANE as warm tier, adaptive when the CPU is too hot". The cells re-shape that:

| read | result | consequence for the governor |
|---|---|---|
| T5 (overlap, n=100) | intra-stream overlap 0.552×/0.669× of CPU 4T — encoder −13/−15% when the decode tail shares the ANE | the ANE is never a SPEED rung; one stream never splits across devices |
| T2 (concurrency, n=100) | ANE ∥ CPU 1T on disjoint streams: **1.875× / 1.383×** total-system, per-lane compute −1.5…+3.1%, CER Δ 0.00 | the ANE is an **ADDITIVE CAPACITY lane** — the decision is *which lane takes the next stream*, not *which posture replaces the other* |
| T0 (rusage) | ANE host CPU 0.0422 vs 0.0589 CPU-s/audio-s (−28%); 6.7× less than CPU 4T | routing a stream to the ANE releases host CPU (V1) |
| V3 (quality, per family) | ANE better than the ONNX incumbent on both families (fleurs prep 9.06 vs 22.69; tvspeech 19.53 vs 20.82 — never pooled), worse than the NeMo reference | a stream's transcript quality depends on its lane → every routing decision is a counted line, never silent |
| T4 (residency, n=5 interleaved) | cold process → resident lane **44.8 s / 7.2 GB host RSS** (NeMo host model 10.8 s +5.4 GB · ChindaASR 10.5 s +0.73 GB · ANE encoder graphs 18.0 s +0.63 GB · decode tail 0.6 s); graph load from `.mlpackage` recompiles EVERY time (encoder 6.6 s/graph), from a STABLE compiled plan **49 ms** after the first device compile (135×; joints 64–82 → 4.5–6.7 ms); resident re-entry after idle costs +4…+14% clip wall (≤ 0.14 s, tvspeech clean rows), tokens identical | the cold cost is the HOST model, not the ANE graphs — keep the host model resident while the service is up; ANE graphs reload cheaply from a stable plan path |

So the governor is a **stream router over two concurrent lanes** (CPU-ONNX at 1–4 threads, ANE pipe), with the thread step-down as the cheap in-lane demote — not a ladder that swaps one posture for another.

## Signals (substrate-first — consume, never re-build)

| signal | source | note |
|---|---|---|
| `load_1m`, power source, power mode | `riir-reflex` `harness::box_state::capture()` | existing; verified no thermal axis there |
| thermal level | `ProcessInfo.thermalState` (nominal/fair/serious/critical → 0..3), sudo-free, in-process | the T1-surveyed candidate; `pmset -g therm` (recorded warning levels) is the out-of-process fallback — on amo it reports "No thermal warning level has been recorded" at idle |
| backlog | pending audio-seconds across admitted streams | the capacity signal — the lane's own queue, no new substrate |
| per-clip refusal | `p633_p24.SpinCapRefusal` (i1219 belt) + the digest kill-list pre-screen | the per-clip demote half |

## Decision (brain + FSM, never a magic threshold)

Drives, each a sigmoid of a normalized signal (`σ((x − center)/scale)`, never softmax), centers/scales as named constants with their measurement cited at the definition:

- `d_backlog = σ((backlog_s / target_s − 1) / 0.2)` — demand beyond what the CPU lane drains at its measured rate (T2 solo CPU 1T: 30–31× RTFx compute).
- `d_cpu = σ((load_1m / cores − c_load) / s_load)` — host contention.
- `d_thermal = σ((thermal_level − 1.5) / 0.25)` — fair→serious crossing.

`a = max(d_backlog, d_cpu, d_thermal)` is the ANE-lane admission drive.

FSM per service (three states, one transition rule each, hysteresis band edges — no per-state special cases):

```
CPU_ONLY  --a ≥ 0.7-->  ANE_ADMIT   (next NEW stream routes to the ANE lane)
ANE_ADMIT --a ≤ 0.3-->  ANE_DRAIN   (no new ANE streams; in-flight ANE streams finish)
ANE_DRAIN --ANE idle--> CPU_ONLY    (lane stays RESIDENT — see residency)
ANE_DRAIN --a ≥ 0.7-->  ANE_ADMIT
```

- **Switch boundary:** a stream is pinned to its lane for its lifetime — the fp16 ANE and fp32 CPU encoder caches are not interchangeable; routing happens only at stream (clip/utterance) admission.
- **In-lane demote:** under `d_cpu` with the ANE lane saturated, the CPU lane steps 4T → 1T (quality-neutral: 22.69 at both).
- **Per-clip fallback:** a kill-listed digest or a `SpinCapRefusal` re-routes THAT clip to the CPU lane with one counted line (drift_guard shape, issue 1182: counted fallback line, latch per family, fail-closed).
- **Admission bar:** the 5% total-system gain floor (Batch 358 split-fit law) — T2 measured 1.38–1.88×, far above it; the governor re-checks the live fit and retires the ANE lane (and forgets its calibration — the lost-breaker law) if a measured window falls under it.

## Residency (T4 — "cached may help", measured)

Measured (Bench 1220 §T4 row; rows `p633_t4_cells.jsonl`, amo job `01a23012`):

| what | cost | resident? |
|---|---|---|
| NeMo host model (mel frontend, streaming buffer, CPU flush tail) | 10.8 s, +5.4 GB RSS | **YES** — the dominant cold cost; resident for the service lifetime whenever the ANE lane may be armed |
| ChindaASR client (buffer + replica) | 10.5 s, +0.73 GB | **YES** (same lifetime) |
| ANE encoder graphs (first/step, 1.18 GB plan each on disk) | 6.6 s/graph from `.mlpackage` (recompiled every load) · **49 ms/graph from a stable compiled plan** after one device compile | load from the content-addressed `.mlmodelc` cache (`riir-infer-ane` `cache.rs` — the stable-path substrate, already shipped); residency optional |
| decode tail (dec_step + 4 joints, 13–21 MB each) | 64–82 ms from package · 4.5–6.7 ms from plan | same |
| resident lane re-entering after idle | +4…+14% clip wall at 5–120 s idle (≤ 0.14 s on a 29 s clip), tokens identical | free at a stream boundary |

Rules the governor inherits: (1) **never cold-start at a switch** — a cold lane costs ≈ 45 s, i.e. ≈ 1,300 audio-seconds of CPU-1T throughput forgone; the ANE lane is brought up at service start (or on the first sustained `ANE_ADMIT`, never per stream); (2) **load ANE graphs only from the stable plan cache** — `.mlpackage` loads recompile every time (6.6 s/encoder graph); (3) `ANE_DRAIN → CPU_ONLY` keeps the host model resident; releasing it is a service-lifecycle decision (7.2 GB host RSS disclosed), not a governor transition.

## Counted lines (the audit trail)

One line per event, stable prefix, never per-token: `[ane-gov] admit stream=<id> lane=ane a=<0.000> drives=(b,c,t)` · `[ane-gov] state <from>→<to> a=<…>` · `[ane-gov] fallback clip=<digest> reason=<killlist|spincap> lane=cpu` · `[ane-gov] retire reason=<fit-under-floor> window=<…>`. Per-family quality deltas are stated on the lane-selection line's family, never pooled.

## Arming

`RIIR_ANE_GOVERNOR=1` (exact `1`, promote-only); unarmed = byte-identical incumbent (CPU-only, no ANE lane loaded). Default flip = owner acceptance of the per-family quality trade (both measured families improve vs the ONNX incumbent; both trail the NeMo reference).

## Tests the implementation must ship (pre-registered)

1. FSM unit tests over synthetic drive traces — hysteresis never flaps inside the band (a sawtooth in [0.31, 0.69] produces zero transitions).
2. Stream pinning — a stream admitted to one lane finishes there across any state change.
3. Per-clip fallback — kill-listed digest and an injected `SpinCapRefusal` each produce exactly one counted line and a CPU-lane transcript.
4. Real-boot progress test — n=100 mixed-family backlog with the governor armed drains ≥ 1.05× faster than CPU-only with CER per family within 0.5 pt of the T2 solo rows.
