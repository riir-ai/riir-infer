# Issue 1363: the marlin fragment-order repack re-scoped to the prefill mma lane — scoping-first (4090)

**Status:** OPEN — filed 2026-12-24 as the routed successor of issue 1355 (closed premise-vacuous same day; verdict session `ef6cc940`, round 1 AGREE: "file a separate issue for the prefill mma lane if Research 585's lever applies to v10t/v9t, with its own pre-registered gates"). **SCOPING-FIRST — do NOT pre-register gates until T0 confirms the mechanism target.** CLAIMED 2026-12-24T05:2xZ (boss@4090, the 4090 CUDA league lane).
**Claimed:** zed-1f245e65@amo, 1798440869, expires 2026-12-29T06:54Z
(re-claim of the expired boss@4090 lease, epoch 1798265105 — T0 scoping-first: the amo read-only census, no GPU; if GO, T1–T3 pre-registered here then the 4090 cells booked through the rig queue.)
(scope: T0 the mechanism census — read-only, no GPU: the v10t body `GEMM_BODY_V10_Q8` B-operand staging shape, per-tile-class smem B-load counts, the per-fragment-spread-class check, and the GO/NO-GO verdict written into this issue as the receipt; NO-GO closes the lane with the census, GO pre-registers T1-T3 THEN. The authoring lane note: the same 4090 lane holds i1362's census — both are this lane's 1355-successor set, sequenced T0-read first since it needs no GPU.)

## Why the re-scope

Issue 1355's decode premise was vacuous (the league decode GEMV has no smem B-staging — `shared_mem_bytes: 0`, weights stream once per token). The mechanism the infire distill names (marlin fragment-order repack → 4× fewer smem B-loads) targets **mma-GEMM B tiles staged in shared memory with per-fragment spread loads** — a structure that exists only on the PREFILL mma lane:

- The route of record is **v10t** (`RIIR_PREFILL_MMQ_FMT=3`, the shipping default since Issue 917; riir-ai Bench 884: v10t 1.881× vs v4-q8, 1.533× over v9t at bit-identity).
- Bench 884's traffic model names the B-tile staging class on the staged-packed family ("v9t: B tiles 1.39 GB ideal + A codes") — the load-count axis 1355 wanted is plausibly HERE, unverified.

## Tasks

- [ ] **T0 — the mechanism census (read-only, no GPU):** read the v10t body (`GEMM_BODY_V10_Q8` in `crates/riir-infer-gpu/src/gemm_ternary_i8_mma_v6_src.rs`) and pin the exact B-operand staging shape: what one (col,group) tile costs in smem B-load instructions today, whether a per-fragment spread class exists (the analog of infire's "lane j needs nibbles from four words"), and what one "fragment word" is for OUR 2-bit codes. Deliverable: a written census in this issue (counts per tile class) that decides GO/NO-GO. NO-GO closes this lane with the census as the receipt; GO pre-registers T1–T3 in this file.
- [ ] **T1 (GO-gated) — the arm:** fragment-order B-operand pack for the prefill mma lane, applied at mirror-build/load time (the `pack_bitplanes_to_q2` mirror seam), env-gated promote-only per the env-switch law; bit-identity G1 via the mma file's own unit-gate shape (Bench 883 precedent: `bitdiffs 0`, unit × Fused/Strict + CPU-reference row).
- [ ] **T2 (GO-gated) — the count instrument:** ncu smem B-load metric per tile class, repack arm vs v10t incumbent, same shapes; the ≥3× bar adjudicated BEFORE any wall number is quoted (the G2-is-the-mechanism-proof law 1355 carried over).
- [ ] **T3 (GO-gated) — the 4090 cell:** prefill league rows (pp2048/pp4096) interleaved A/B, exclusive window, box-state PROVENANCE; wall bar pre-registered at T0-confirmation time (never after the census is seen).

## Provenance

- Mechanism verbatim (pack permutation + consumer contract): infire `experts.rs` `marlin_repack_int4_row` + `inference.cu` `dequant_experts_int4_tile` header comments, quoted byte-exact in riir-refine `.research/585_infire_cloudflare_cuda_engine.md` at pin `eab00796`.
- The vacuous-decode close that routed here: riir-infer issue 1355 (2026-12-24, verdict session `ef6cc940`).
- v10t incumbency + traffic model: riir-ai `.benchmarks/884_issue884_t4_l2_traffic_rung.md`; Issue 917 promoted default.
- sm_89 scope note: infire's own numbers are sm_90-class provenance, never a bar; the schedule/permutation transcribes, the wgmma body does not.
