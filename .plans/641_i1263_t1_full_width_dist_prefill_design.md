# Plan 641 — Issue 1263 T1 design note: the full-width dist prefill body (bounded frames, block-width compute)

**Status:** IN FLIGHT — T1 design note + the §6 kernel/runner seams LANDED (2026-12-01); T0 probe + T3–T5 execution below, `- [ ]` unchecked, re-bout-gated.
**Issue:** `.issues/1263_2box_record_full_width_dist_prefill_body.md` (T1 deliverable) · Record of record: [Bench 1250](../.benchmarks/1250_i1176_t4_2box_layer_split_ab.md) (§5(viii) structural finding + §8 recipe) · Discipline: [plan 652](../../riir-ai/.plans/652_i1176_t4_layer_split_preregistration.md) §5/§6/§7 · Feeder to: plan 623 T2 (the pipelined-prefill family) · Founding stack findings: `.issues/1264_synth_gpu_tensor_segfault.md`.
**Claim:** amo-idle-i1263@amo, 1796131501, expires 2026-12-04T00:00:00Z (seams landed + execution scope re-claimed in the same window; the T0 lane follows the riir-ai 1263 re-bout baseline).

## §0 The structural facts the design stands on

1. **The width effect is the whole penalty** (Bench 1250 §5(viii)): the vehicle's `fwd.prefill()` full-width body (M=32768 single-call GEMM) runs pp32k at 838.05 tok/s; the chunked dist body (M≤4096 per call) runs the same tokens at 378.76 tok/s — **2.2× worse per token**. Chunk *boundaries* are cheap (w512 ≈ w4096: 80.6 vs 82.6 s) — per-frame overhead is NOT the lever; frame WIDTH is.
2. **The two refusal sites** that make "raise `RIIR_PREFILL_CHUNK_MAX`" the wrong road (Bench 1250's roads-not-taken):
   - Compute: `prefill_range_chunk` asserts `p <= prefill_chunk_max()` (`ternary_deltanet_gpu_forward.rs:10807`; default 4096, the Bench-709 working-set bound; "0" = disable chunking — the escape hatch the VEHICLE cells ride).
   - Wire: a full-width frame is 32768 × 5120 × 4 B = **671 MB** — over `transport::MAX_BODY` (256 MB) and against the T2.1b preallocated-frame-buffer law. The record's "the tail's 671 MB frame fill refuses".
3. **Serialization kills the split's only win**: a serialized head→tail full-width pass does the same total work at vehicle per-layer cost with ZERO wave overlap — it converges to ≈ vehicle parity and can never clear plan-652 §5(i)'s ×1.084 kill bar alone. The chunk-wave overlap (head computes block k+1 while the tail computes block k) is what made the chunked 2-box pass pp16k at 1.154× vehicle. **The design must keep the overlap AND lift the GEMM width.**
4. **The protocol is already frame-bounded and pipelined**: `Prefill` frames carry chunk-width rows (w512 ≈ 11 MB), no round-trip until the last chunk, the tail pre-reserves `frame_bound(chunk, hidden)` (T2.1b), state (KV/GDN/conv) carries across ascending-`base_pos` calls bit-identically (the chunk driver's own law). §3's wire economics (0.17–0.24% share) hold at every length.

## §1 The design: decouple compute-block width W_c from wire-frame width w

Three seams, zero protocol bytes changed:

- **Kernel lane — the block-width range body.** `prefill_range_chunk` gains a full-width posture: when armed, the M-cap assert is replaced by an explicit working-set budget check (`p × n_embd × 4` vs a named budget — refuse LOUD above it, never silently attempt), and the body runs `prefill_tokens_chunk(.., Some(StageChunk))` at the caller's width — the SAME path the vehicle's full-width call takes, so the >4096 arm engaged at pp32k vehicle class is this arm by construction. Posture: **PROMOTE-ONLY** per the env-switch law — `RIIR_DIST_FULL_WIDTH` arms on the exact `1`/`true`/`on`; unset/off = the incumbent byte-identically (the shared 4096 serving default is untouched; feature-gate `dist_full_width` opt-in, never a default, never in serving bins' required-features).
- **Wire lane — nothing changes.** Frames stay w512 (≈11 MB, MAX_BODY untouched, no new `FrameKind`). The head flushes each completed compute block as its ordinary w512 frame sequence; frame counters, `Begin` semantics, the `Prefill`/`Activation` split and the stream-equality comparator are byte-identical.
- **Runner lane — the accumulation seam.** The tail's receive loop accumulates decoded rows into a per-stream row store of W_c × hidden f32, **reserved ONCE at `Begin`** from `prompt_len` (the T2.1b law extended; ≤ 671 MB at pp32k×5120), computes one block call per W_c rows (last block ragged), then resets the store. The head's driver runs per-W_c-block full-width compute locally (it owns the tokens — no wire constraint) and flushes rows per block. The wave overlap survives at block granularity: tail computes block k while the head computes block k+1.

**Memory budget (the named constraint):** tail row store W_c × 5120 × 4 = 167 MB (W_c=8192) / 335 MB (16384) / 671 MB (32768) + the vehicle-class GPU working set (proven on 96 GB M5 Ultra at pp32k). Scoring topology stays amo⇄bmo (both 96 GB); the 24 GB 4090 is OUT of scope for ≥16k cells. The budget check refuses a `prompt_len × n_embd × 4` above a named ceiling (default 1 GiB) before the first frame.

## §2 T0 — the width-curve probe (pre-registered, decides W_c)

- [ ] **T0 — measure per-token prefill cost vs M on the armed stack**: the block-width range body at M ∈ {4096, 8192, 16384, 32768} on amo, Bonsai-2.5 once the re-bout baseline exists (predecessor rows do not transfer — riir-ai Issue 1263's rule; the curve MAY be measured on PQ2_0 for shape, but every scored W_c decision re-reads on 2.5). Engagement proof FIRST (the Issue-1124 T1.5 law): which GEMM arm engages at each M — a silent arm fallback at 8192 would fake the curve. `scripts/bench_preflight.sh` PROVENANCE + `agent-mail rig run --exclusive`. **Decision rule:** W_c = the smallest M whose per-token cost is within 5% of M=32768's; if the curve is flat by 8192, arm B rides W_c=8192 (maximum overlap checkpoints); if it is flat only at 16384+, W_c=16384 and the overlap window shrinks — recorded, never tuned silently.

## §3 The arms (T4's pre-registered ladder — commit BEFORE any cell)

- [ ] **Arm A — serialized full-width (W_c = prompt_len), the parity baseline.** PREDICTION (commit): ≈ vehicle parity at pp16k/pp32k (same work, no overlap; wire ≈ 0.1–0.3 s at TB5). Its job is T3: the 1-box dist oracle runs arm-A width, closing the §5(viii) gate that failed at 0.60×/0.45×. **Arm A is never a promotion candidate** — it cannot exceed ×1.084 by construction (recorded as the honest structural bound).
- [ ] **Arm B — block-pipelined at T0's W_c ∈ {8192, 16384}.** PREDICTION (commit): vehicle GEMM economics + the wave overlap ≥ the chunked 2-box's pp16k 1.154×-of-vehicle class, re-derived on Bonsai-2.5; pp32k must clear the §5(i) max-rule kill bar (×1.084 over the same-window full-width 1-box). Kill criterion: arm B below the chunked 2-box's own same-length median ⇒ the overlap loss ate the GEMM gain — record, demote the arm, keep W_c one step smaller as the follow-up (pre-declared, never re-tuned post-hoc).
- [ ] **T3 re-cell — 1-box harness parity at arm-A width** (the gate before any 2-box read, plan-652 §5(viii) law): dist_stage 1-box armed at W_c = prompt_len vs the same-window vehicle cells; pass = ~1.0× of vehicle class (the 15%-penalty refusal line inherits — inverts: at full width the harness penalty must VANISH, a residual >5% is a defect investigation, not a band).
- [ ] **T4 — the 2-box ≥16k A/B on Bonsai-2.5** per plan-652 §5/§6 carried verbatim: max-rule bar ×1.084, G1 digit-exact stream equality (unchanged comparator), per-stage engagement lines, `T1(f)` LISTEN-probe HARD gate, unsigned-`dist_stage` refusals, exclusive rig jobs BOTH boxes, ABAB per length, 3 passes medians, the v3 wire-health probe discipline (Bench 1250's three-firings lesson), KL ≤ 1e-4 extra check (§5(iii)(d)).
- [ ] **T5 — the 4-box pre-registered row** (the Plan-623 prod posture's bar waits ready): from the §4 pipelining model at stages=4 with the measured 2-box derate as the anchor — same §7 gates; written BEFORE any 4-box cell.

## §4 What does NOT change (the refusal surface)

- The 1-box serving default: `prefill_chunk_max()` stays 4096; `RIIR_DIST_FULL_WIDTH` never arms a serving bin (feature-gated, promote-only).
- Protocol bytes, `MAX_BODY`, `Begin`/`Prefill`/`Activation`/`Token` shapes, frame counters — zero drift (G1's comparator unchanged is the proof).
- Decode paths, multi-stream lane (v1 declines the block posture for `run_head_multi` — single-stream only, refuse typed), ANE-split block-exact posture (out of scope — amo⇄bmo is pure GPU), the length-conditional w128/w512 wire default (the WIRE width stays as landed; only W_c is new).
- f16-B + the dist armed stack inherit as-is (dist-lane defaults; retention on 2.5 re-verified inside the re-bout, never assumed here).

## §5 Risks + pre-registered refusals

1. **Width curve flat only at 16384+** ⇒ arm B's overlap window shrinks to 2–4 checkpoints at pp16k/pp32k; if arm B then loses to the chunked 2-box, the kill criterion (§3) demotes it and the recorded curve stands as the negative — the lane's honest answer is "the split's win is the chunk-wave overlap, and full-width GEMM is a 1-box-only lever".
2. **Tail host memory** +167–671 MB row store: budget-guarded (§1); a 96 GB box passes with orders of magnitude of headroom; the refuse-loud ceiling keeps a smaller box from OOM-by-reallocation.
3. **Arm-selection drift across M**: the T0 engagement proof pins which arm each M takes; a posture that silently changes arm between the T0 probe and the cells voids the cell (the §5(iv) law).
4. **Contamination**: the T0 curve and every cell run exclusive; preflight PROVENANCE quoted beside every figure; never benchmark a BUSY rig (the boss referee; the bmo 1260 T2.3 arm queue holds hours-class exclusive slots — schedule around, never share the window).

## §6 Execution order

- [ ] T0 probe (§2) → W_c decision recorded HERE.
- [x] Kernel seam: the block-width range body + budget refusal + promote-only env (code home: `crates/riir-infer-gpu/src/ternary_deltanet_gpu_forward.rs` — `prefill_range_chunk_width_admission` + the four `dist_full_width_*` helpers, cfg `dist_full_width` = `[ternary_gemm_batched, multi_host]`; the pure env matchers live ONE home in `riir_infer_core::multi_host`). Pins: `tests/full_width_gpu_g1.rs` (GPU width law — see §7's measured refinement) + `tests/full_width_g1.rs` (CPU).
- [x] Runner seam: head block driver + tail accumulation store (code home: `crates/riir-infer-dist/src/runner.rs` — `HeadOptions::full_width_block` + `run_tail_block`/`TailBlock` + `full_width_head_admission`, the wire bytes IDENTICAL to the incumbent loop; admission BEFORE the handshake so a refusal never sends a frame; the multi-stream lane refuses typed; the bin arms from the promote-only envs and refuses LOUD when the feature is compiled out). Tests: `tests/full_width_g1.rs` 6 gates — block-vs-incumbent bit-identity every split (exact + ragged + arm-A), asymmetric head/tail widths, off-grid/sub-frame/budget refusals, the promote-only matchers, the multi-stream typed refusal. 8/8 CPU + 6/6 feature-posture regression green; GPU pin green at the demoted posture.
- [ ] T3 parity re-cell (amo, exclusive) → T4 A/B (amo⇄bmo, Bonsai-2.5) → bench record `.benchmarks/NNN_i1263_*.md` → T5 row.
- [ ] Doc folds: issue 1263 status + HISTORY.md row at the close; the league doc row updates only through the T4 verdict.

## §7 The measured width law (founding GPU pin, 2026-12-01 — refines the §1 premise)

The T1 pin measured the width-identity premise on the synth GPU fixture (`tests/full_width_gpu_g1.rs`; the pre-registered test decided it, per the plan law):

1. **DeltaNet-layer rows: BIT-IDENTICAL across block widths** (range [0,2) rows readback, 512-wide vs 2×256 vs 4×128) — the WIRE PAYLOAD is width-invariant. The load-bearing premise holds: the head's block compute produces the same wire bytes whatever W_c, and the tail's accumulation consumes them unchanged.
2. **Full-range logits: LOSSY across widths** (~1.9e-5 max drift through the attention layer, greedy top-1 agreeing at every width) — the block posture is a LOSSY-vs-vehicle surface at ULP-to-small scale, exactly the class §5's KL ≤ 1e-4 check and the T4 retention treatment pre-registered for. CONFIRMS (does not change) the pre-registered gates: the G1 comparator stays SAME-WIDTH (plan-652 §6 — unchanged), arm-B vs vehicle carries the KL + greedy-stream retention check.
3. **Stack findings the pin uncovered (issue 1264, pre-existing, not this seam):** the PROMOTED tensor-arm stack SEGFAULT on the synth shapes was ROOT-CAUSED + FIXED 2026-12-01 (the pin's fixture had mixed halves — unfolded metadata over the folded escape-set tensors → the loader's zero dummy ternary a/b reached the zero-copy arm → a zero-byte Metal buffer → NIL wrapped unchecked → UB; the sink refuses degenerate matrices + nil allocations typed, the fixture is the folded pair, and the pin now carries BOTH legs — demoted + promoted — green on debug and release; drift across widths reads 0.0 on the folded fixture, the founding ~1.9e-5 was an artifact of the illegal mix). STILL OPEN: the demoted posture's across-stages fresh-stage logit nondeterminism (T4 — re-measure on the folded fixture before chasing) + the sibling unchecked-`new_buffer` nil-wrap class (T2b). The engagement-proof law stays on every T0/T3/T4 cell.

## References

Bench 1250 (the DEMOTE record + §8 recipe) · plan 652 (§5 kill bar, §6 cells, §7 posture gates) · plan 623 (wire laws: recv rings ≤ 3 MB or runtime-probed — the row store is NOT a recv ring, the frame buffers stay w512; UC wire shape; signed `dist_stage`) · Bench 709 (why the 4096 cap exists) · Bench 934/946 (the W-frame/f16-B prefill rungs the full-width arm rides) · Bench 935 (the length-conditional wire width) · Issue 1124 T1.5 (engagement-proof-first) · the env-switch law (promote-only opt-in envs).
