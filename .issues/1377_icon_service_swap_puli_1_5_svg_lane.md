# Issue 1377 — the tactics icon-service swap: Loyal Puli 1.5 as the SVG-writer behind the v0 mock (proposal 012 T1a)

**Status:** CLAIMED 2026-12-27T18:22Z (seal-tactics@amo, the seal-tactics proposal 012 v1 swap lane; the iconkit v0 mock prerequisite landed per 063 T2) — filed FIRST per seal-tactics proposal 012 T1a / caveat 1 (mock-first is a promise: the tracked replacement exists BEFORE P-A lands).

**Claimed:** seal-tactics@amo, 1798395731, expires 2026-12-29T18:22Z
## What this is

The tactics vibe-assets lane (seal-tactics `.proposals/012`, ACCEPTED 2026-12-27, verdict `eae09626` r3) ships its icon service **mock-first**: v0 is a deterministic template compositor over a closed per-class parts grammar (`model_id` marks mock output; mock mints are devnet-only, forever). This issue is the **v1 swap**: the REAL generator is **Loyal Puli 1.5** — a text model (1365: dense muse-glimmer arch) whose native output shape is **SVG vector paths** — serving the lane's contract:

- **Contract (never moves across swaps):** job in `{prompt, class knobs, size=256}` → job out `{icon PNG, SVG source, pack (slb), GEN1 receipt}`; the receipt is issued AFTER the deterministic bake and binds `pack_digest`; the user's approve gate sits between icon and bake. Size is a config knob. Style = ONE pinned system prompt whose BLAKE3 digest travels with every mint as provenance.
- **Why Puli fits:** "sharp vector style, not pixel" is literally its native output shape; pixel style stays pixel-it's job downstream. A 1–2K-token SVG ≈ 20–40 s class on the 1365 T4 measured posture (tg128 ≈ 49.5 t/s, m5-class Metal — a benchmark, not a promise; **measure on bmo before quoting latency**). The rasterization to PNG happens in pure Rust (riir-retro law 7) — this lane serves TEXT (SVG), never pixels.
- **v2 continuation:** PULI_T1 (our engine). 1370's both GPU arms are G1-green and 1371 records the 1.5 PULI_T1 GGUF as LANDED; v2 needs the engine-level forward + the quality cell. The 1365 T5 league refusal was a SERVING-THROUGHPUT verdict — a low-QPS paid job lane is out of its scope.

## Dependencies + posture

- Depends on the **Loyal Puli 1.5 lanes**: [1365](1365_muse_glimmer_arch_lane_puli_league_candidate.md) (arch + Q4_K_M GGUF + the T4/T5 cells), [1370](1370_puli_t1_gpu_kernel_lane.md) (the PULI_T1 GPU kernel lane), [1371](1371_puli_quality_cell_ternary_class.md) (the ternary-class quality cell).
- Serving posture: the **bmo job lane** (the headkit T6 shape — worker enqueues, the job fetches one-time, POSTs the pack back under a one-time token; no new public HTTP surface; rate 2 gen/hour/account joins the tactics T8 transport gate; every lane a single HTTP round-trip per the 563 law; status polled).
- Each swap (v0 mock → v1 Puli → v2 PULI_T1) = a service-config + key change; the wire never moves.

## Model-written SVG is hostile input (the lane's hard gate)

Element allowlist (`path/rect/circle/ellipse/line/polyline/polygon/g` + internal `defs`/`use` only), no external references, no scripts, no embedded raster images, byte cap + node cap + parse-time cap; the rasterizer does no I/O. A violating SVG refuses the job typed, before any mint sees it. (The full policy/receipt contracts live in the proposal's R2 — this lane implements, the proposal owns the design.)

## Acceptance

v1 swaps behind the same service contract the mock ships: real-SVG output passes the hostile-input gate, the GEN1 receipt binds pack_digest through the deterministic bake, and a bmo-measured latency row exists before any latency claim is quoted.
