# Issue 1363: the marlin fragment-order repack re-scoped to the prefill mma lane — scoping-first (4090)

**Status:** CLOSED 2026-12-28 — T0 executed, verdict **NO-GO** (the census below is the receipt; T1–T3 never pre-registered). Filed 2026-12-24 as the routed successor of issue 1355 (closed premise-vacuous same day; verdict session `ef6cc940`, round 1 AGREE: "file a separate issue for the prefill mma lane if Research 585's lever applies to v10t/v9t, with its own pre-registered gates"). **SCOPING-FIRST — the scoping read itself closed the lane.** First claimed 2026-12-24T05:2xZ (boss@4090, the 4090 CUDA league lane — lease expired 2026-12-28T06:05Z with no T0 landing).
**Lease closed:** zed-1f245e65@amo, 1798440869, expires 2026-12-29T06:54Z — closed at the same session that held it: the T0 census landed in this file (commit of record on develop, 2026-12-28); no GPU was used, no code changed.
(scope: T0 the mechanism census — read-only, no GPU: the v10t body `GEMM_BODY_V10_Q8` B-operand staging shape, per-tile-class smem B-load counts, the per-fragment-spread-class check, and the GO/NO-GO verdict written into this issue as the receipt; NO-GO closes the lane with the census, GO pre-registers T1-T3 THEN. The authoring lane note: the same 4090 lane holds i1362's census — both are this lane's 1355-successor set, sequenced T0-read first since it needs no GPU.)

## Why the re-scope

Issue 1355's decode premise was vacuous (the league decode GEMV has no smem B-staging — `shared_mem_bytes: 0`, weights stream once per token). The mechanism the infire distill names (marlin fragment-order repack → 4× fewer smem B-loads) targets **mma-GEMM B tiles staged in shared memory with per-fragment spread loads** — a structure that exists only on the PREFILL mma lane:

- The route of record is **v10t** (`RIIR_PREFILL_MMQ_FMT=3`, the shipping default since Issue 917; riir-ai Bench 884: v10t 1.881× vs v4-q8, 1.533× over v9t at bit-identity).
- Bench 884's traffic model names the B-tile staging class on the staged-packed family ("v9t: B tiles 1.39 GB ideal + A codes") — the load-count axis 1355 wanted is plausibly HERE, unverified.

## Tasks

- [-] **T0 — the mechanism census (read-only, no GPU):** EXECUTED 2026-12-28 (zed-1f245e65@amo, amo, no GPU) — the census below; verdict NO-GO.
- [-] **T1 (GO-gated) — the arm:** never opened — the GO gate did not fire.
- [-] **T2 (GO-gated) — the count instrument:** never opened — the GO gate did not fire.
- [-] **T3 (GO-gated) — the 4090 cell:** never opened — the GO gate did not fire.

## Provenance

- Mechanism verbatim (pack permutation + consumer contract): infire `experts.rs` `marlin_repack_int4_row` + `inference.cu` `dequant_experts_int4_tile` header comments, quoted byte-exact in riir-refine `.research/585_infire_cloudflare_cuda_engine.md` at pin `eab00796`.
- The vacuous-decode close that routed here: riir-infer issue 1355 (2026-12-24, verdict session `ef6cc940`).
- v10t incumbency + traffic model: riir-ai `.benchmarks/884_issue884_t4_l2_traffic_rung.md`; Issue 917 promoted default.
- sm_89 scope note: infire's own numbers are sm_90-class provenance, never a bar; the schedule/permutation transcribes, the wgmma body does not.

## T0 — the mechanism census (2026-12-28, NO-GO receipt)

Source of record: `GEMM_BODY_V10_Q8` (`crates/riir-infer-gpu/src/gemm_ternary_i8_mma_v6_src.rs:1306-1523`) at `RIIR_PREFILL_MMQ_FMT=3` (the shipping default, `mmq_fmt_mode()` in `gemm_ternary_i8_mma_cuda_raw.rs:2628`). Posture: v10t = TOKS 128, NWARP 16 (512 threads), group = 128 columns. The v9 body (`:1085`) shares the identical operand structure, so the verdict covers the whole staged-packed family (FMT 2 and 3).

**Geometry (derived from the body, verified against the smem allocation):** warp tile = 32 rows × 32 tokens × 128 columns/group; mma = m16n8k32 s8 → 32 mma per warp per group (4 ks × 2 mf × 4 nf).

**The B operand (activations, Q8 in `q_w`) — staging + load shape:**

- Global→smem: cp.async 16-B chunks (`v6_cp_async16`), 32 words (128 B) per token per group into 36-word slots (4-word pad, bank spread), double-buffered; prologue plain LDG/STS, inner loop in flight across the group barrier. Every byte staged exactly once.
- smem→regs: **one `ldmatrix.sync.aligned.m8n8.x2.shared.b16` (`v6_ldmatrix_x2`) per (ks, nf) tile** — 4 ks × 4 nf = **16 ldmatrix.x2 per warp per group**, each gathering 16 DISTINCT 16-B rows (8 token slots × 2 chunk-halves; `bn = (warp_n*32 + nf*8 + (lane&7))*36 + ks*8 + ((lane>>3)&1)*4`) = 256 B, and the produced fragment is exactly one mma's B operand (32k×8n). Across all 16 tiles no byte repeats (ks partitions the 32-word group slice; nf partitions the 32-token share): **B smem byte traffic = 4096 B per warp per group = 1.0× the bytes consumed — the information-theoretic minimum of 16 instructions, zero redundancy.**

**The A operand (weights, Q2_0 codes in `packed_w`) — because the repack mechanism must be adjudicated against both operands:**

- Global→smem: cp.async 16-B × 256 chunks per block per group, 8 code words per row per group (128 cols × 2 bits = 32 B), 1:1 bytes into 12-word slots (8 used + 4 pad).
- smem→regs: 8 scalar `LDS.32` per lane per ks (2 per (mf, rp) row-pair; each lane its own row via `g_id = lane>>2`) — per warp per ks that is 256 LDS.32 issued over **64 distinct words (256 B)**, each word read by a 4-lane quad (**quad-broadcast** = one conflict-free transaction per word, the body's own comment names it conflict-free at the 12-word stride).
- The spread the decode needs lives in ALU, not loads: `v8_decode_pair` prmt-extracts each lane's 4-byte slice from the shared word (`sel = 0x40 + t_id*0x11`, ~5 ALU ops per pair). **Every nibble of every loaded word is consumed exactly once by one lane — zero discarded traffic.** The broadcast is STRUCTURAL: the fragment layout requires the raw code word in each consuming lane's own registers with a t_id-dependent selector; a hardware fragment-distribution instruction (ldmatrix) cannot deliver raw codes for per-lane decode AND decoded fragments in mma order in one step.

**Per-fragment-spread class (the infire/marlin premise "lane j needs nibbles from four words"): ABSENT on both operands.** The mechanism's 4× fewer smem B-loads is a repair for a defect our lane does not have — the module's own history recorded that repair ALREADY LANDED here: the v6 ldmatrix rung replaced the per-word scalar B loads ("loads each B fragment (2×u32/lane) with one ldmatrix.m8n8.x2.shared.b16 (2 LDS → 1)", module doc `:60-67`), and Bench 884's residual-wall note ("4× smem read amplification of BOTH operands") describes the PRE-ldmatrix v6 body, superseded before v10 shipped.

**"One fragment word" for our 2-bit codes:** one u32 Q2_0 code word = 16 weights of one row (a 16-column k-window); a (row, ks) A fragment consumes exactly 2 such words per lane-quad; the mma A-register pair (a0, a2) per lane covers k-slices [t·4, +4) and [t·4+16, +4), assembled by the decode from those 2 words. There is no fragment-word granularity to repack on B (ldmatrix is layout-blind to fragment words — it gathers 16-B rows under the hardware fragment order).

**Adjudication:** a marlin repack here would either do nothing (B: already 1:1 ldmatrix — repacking the global layout changes only the cp.async address pattern, bytes and instruction count unchanged) or go BACKWARDS (A: replacing free quad-broadcasts with per-lane distinct words multiplies distinct smem transactions 4× on a kernel the module itself classifies L2/smem-bandwidth-bound ("L2 76-90% SOL"), while saving only ~5 prmt ops per pair on a tensor-34% ALU profile; the decode-at-stage alternative (pre-expanded i8 A smem + ldmatrix A) is the existing v6/V2 arm — 4× A smem bytes and 4× smem writes on the binding resource, already measured and not the league route). The load-count axis issue 1355 wanted does not exist on this lane.

**Verdict: NO-GO — the lane closes with this census as its receipt. T1–T3 never pre-register; no GPU was used; no code changed.** i1362 (the decode-GEMV wave-tail census, the other 1355-successor) is unaffected — its mechanism target (launch-geometry wave shape) is a different axis and remains open for its own lane.
