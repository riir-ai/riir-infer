# Issue 1356: KV Layer-Reading Census — causal read-dependence instrument (read-restriction + KV-write lesion)

**Status:** Open — CLAIMED 2026-12-21T03:00Z (zed@m3, expires 2026-12-23T03:00:00Z), POC lane, report-only posture (the census fleet pattern: opt-in feature, offline bins, BLAKE3-pinned canonical artifact, zero serving-path cost)
**Lease closed:** zed@m3, 1797822000, was expires 2026-12-23T03:00:00Z — expired 12h with no 1356 activity (dead-holder proof: m3 rig status 2026-12-23T16:1xZ shows zero 1356-relevant processes; the only riir-infer work on m3 is i1339's closed_form_write_cell, a different lease; no 1356 branch/commits since the 648e067a recording commit — re-claim is a normal re-read).
**Claimed:** zed-amo-i1356-kvcensus@amo, 1798212100, expires 2026-12-25T16:20:00Z

The stale-claim steal per the lease law (expired + dead-holder proof + mail to the old holder queued); T1 started on amo and LANDED 2026-12-23 (bench 1356, the KVREAD1 identity cell PASS at exactly-zero delta on the 0.8B dense control).

**Research:** [riir-infer Research 066](../.research/066_SPS_StateReading_Census.md) (arXiv:2611.36917, the mechanistic source)
**Sibling instrument:** `kv_depth_census` (plan 640 T0.1) — CORRELATIONAL adjacent-pair similarity, closed NOT-MERGEABLE for merging; this census is the CAUSAL depth-axis complement (different operation priced: restricted reads vs merge substitution). NOT a plan-640 re-open.

## Goal

An offline census that prices, per full-attention layer and position band, **what a frozen checkpoint's predictions actually read**: ΔNLL under (a) restricted read REACH (nearest-N positions), (b) restricted read DEPTH (last-m vs first-m+1 KV levels, excluded consumers read the nearest kept level), (c) per-layer KV-WRITE lesions (zero / mean-replace one layer's KV contribution, residual path intact). Plus the per-head role taxonomy (sink/record/matcher) and a token-class loss decomposition. Output: the depth-axis value table that any downstream per-layer KV retention/quantization lane must consult before arming (the published layer-wise-KV-policy family — PyramidKV, LAVa, EntroKV, ReST-KV — ships ASSUMED or proxy shapes; this measures the checkpoint's actual read dependence).

## Arms

- **T1 — capture + identity control (CORE). LANDED 2026-12-23** (amo, bench 1356): feature `kv_read_census` (implies `sink_audit` + `golden_nll`), `src/kv_read_census.rs` + bin `kv-read-census` (required-features rows same commit — the P30 law). The capture posture CONSUMES the sink_audit seam (`SinkAuditQCapture` armed on the census-posture pass + `SinkAuditKVCapture::extract` from the window cache — no new forward hooks); the per-head attention-map reader recomputes probability rows on demand from the capture (deterministic f32 dots + f64 softmax, pinned fold orders — the full O(N²·H) map is never materialized); the identity gate drives the plain forward vs the census posture (`block_size = N` + capture armed) teacher-forced with f64 golden readings — **mean |Δnll| ≤ 1e-4 (the `spike_census_t3_kv_ab` G0 pattern)**, and the real cell read EXACTLY zero on the 0.8B dense control (bench 1356). Fixture battery: 7 lib gates + the bin `--self-test` (5 arms), green debug AND release; canonical KVREAD1 payload + BLAKE3, determinism ×2 byte-identical. G3: the default posture compiles the lane to nothing and the bin refuses by name. **Remaining:** T2–T7 arms (the reach/depth/lesion sweeps consume `run_identity_pair`'s posture-delta shape and `attn_prob_row`).
- **T2 — read-REACH sweep.** Restrict attention reads to nearest N ∈ {16, 64, 256, 1024} positions, TWO replacement arms (mask-to-zero + mean-replace from a held-out calibration mean). ΔNLL per arm per position band. **Control:** mask-vs-mean agreement in ordering — the fleet bar is DELIBERATELY STRICTER than the paper's B.5 precedent (which tolerated one ordering flip: Two-tower 6+6 mean 0.34 < mask 0.40, ruled non-disqualifying as "rules out a masking artifact"): any ordering mismatch indicts the instrument and the run refuses; a tolerated flip must be disclosed per-model with its magnitude.
- **T3 — read-DEPTH sweep.** Last-m vs first-m+1 KV levels kept, excluded consumers read the nearest kept level (read-map `min/max` remap — the `kv_share_align` seam already implements cross-level KV reads). Ratio curve (paper shape: 2.5–5.4× first-cost/last-cost at 12L) per checkpoint. Scope: full-attention layers only (GDN layers have no per-level KV — their state axis belongs to `state_weight_census`).
- **T4 — KV-write lesion.** Zero / mean-replace ONE layer's K/V contribution (cache-policy class, the `ExemptQ8KvCache` shape), sweep all FA layers. Fleet refinement of the paper's lesion arm — the paper zeroes a layer's or module's (attention/MLP) RESIDUAL contribution with mean-ablation from 256 held-out sequences; the KV-write-only split is what isolates read-dependence, and the paper's whole-contribution arm rides the same sweep as the delta arm's denominator. **Positive control:** layer 1 must rank costliest (everything builds on it) — its violation indicts the instrument. Scope note: this control is calibrated to single-stream semantics (correct for the 0.8B dense and Bonsai-FA first cells); at a two-stream read-level cell, a non-propagating cache-level lesion could rank the TOP level costliest — there the control re-adjudicates against the paper's stream-residual lesion instead. **Delta arm:** lesion cost − residual-skip cost (`twt_skip_amputation` posture at the same layer) = the KV-read dependence split ("downstream reads this layer's KV" vs "passes through"). **"Unread layer" detector:** zero-cost lesion = the SPS-top-layer class = a measured KV eviction/compression candidate.
- **T5 — per-head role taxonomy.** Per head: previous-token mass, first-token mass, induction lift (attention to continuations of earlier occurrences of the current token ÷ uniform-causal baseline; synthetic repeated-random corpus for the known-answer arm, lifts 100+ there). Output: sink/record/matcher roster per layer → the head-grain targeting map (feeds per-head KV/quant decisions and extends `readout_screen` from neurons to heads).
- **T6 — token-class decomposition + retrieval arm.** Score ΔNLL/Δaccuracy per class (first-occurrence / repeat-at-distance / induction targets) and a mandatory retrieval arm (multi-key NIAH + passkey by distance band, gold bits/byte beside accuracy). **Standing law this lane hardens:** NLL is not a sufficient statistic for retrieval behavior (the paper's own cautionary cell: loss lead at every band, passkey TRAILING at 16K/32K) — every future KV/architecture lane's gate battery cites this arm.
- **T7 — artifact + replication.** Canonical fixed-precision payload + BLAKE3 pin; self-copy control on every table (the Bench-997 f32-identity law); replication class per headline row (paper's 1.5× taxonomy: replicates-in-sign-and-magnitude / same-sign-varying / not-replicated) over a second context sample. Untrained-init control optional at the 0.8B cell (the architecture-null sibling of the A/A doctrine).

## Pre-registered falsifiers (before any run)

1. **Shape falsifier:** the paper's LATE>EARLY depth shape (later levels worth more) is the EXPECTATION, never the bar — a hybrid/ternary checkpoint may concentrate differently (e.g., GDN-heavy models). The census reports whatever it measures; the lane REFUSES only on control failures (identity, mask-vs-mean ordering, layer-1 positive control, self-copy drift > 1 ULP).
2. **Reliance-vs-redesign disclosure (mandatory artifact line):** eval-time restrictions price what the TRAINED model depends on — never a certificate for a retrained/re-designed read (the paper's +0.68 eval-time swap control is the boundary datum).
3. **Absolute numbers are priors, not transportable constants:** the paper's 0.32–0.40 nats (N=64), 2.5–5.4× (depth ratio), 19.3%/8–14% (token shares) are dense-attention FineWeb-Edu measurements — every fleet cell re-measures its own checkpoint.

## Downstream GOAT cell (recorded now, gated later)

If T3/T4 price early FA layers as causally cheap on a served checkpoint: an asymmetric per-layer KV retention/precision lane (early layers harder-quantized or windowed; late layers full) gates on a paired loss-denominated A/B at equal KV bytes against BOTH the uniform incumbent AND a published-shape baseline (PyramidKV pyramid / LAVa allocator posture) on CRPS-of-loss + the T6 retrieval arm. The census arms the lane; it never IS the promotion evidence.

## First cells

1. **0.8B dense/hybrid control** (qwen3.5-0.8B class): full battery T1–T7, ~minutes-to-hours on M-series/4090.
2. **Bonsai-2.5-27B FA interleave** (league checkpoint): T1–T4 restricted to the FA layer set, `--exclusive` window, box-state PROVENANCE line quoted.
3. Replication sample + artifact publication per T7.

## Seams consumed (all on disk, verified 2026-12-21)

- `kv_share_align` read remap (T3 substitution reads)
- Cache-policy classes (`ExemptQ8KvCache` shape — T4 lesion wrapper)
- `SinkAuditKVCapture` (T1 capture), position classes from `kv_sink_window`
- `twt_skip_amputation` residual-skip posture (T4 delta arm)
- `DiagKvCache` calibration-mean machinery (T2/T4 mean-replace arms)

Feature: `kv_read_census` (opt-in, implies the existing census-capture deps; never joins `production`/serving required-features). Module `src/kv_read_census.rs` + bin `kv-read-census`. Unarmed builds compile the lane to nothing (G3).
