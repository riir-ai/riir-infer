# Issue 1353: Plan 622 T5.4 — the ternary CUDA pruned prefill/decode seams (4090 league side)

**Status:** In progress — Phase 5 execution support split-file (plan 622 keeps ONE live claim line per the one-claim-per-file law; this issue carries the 4090-side ternary scope).
**Lease closed:** boss@4090, 1797768862, was expires 2026-12-22T12:15Z — expired un-renewed; NOT folded as dead by the 12-22 sweep (the 4090 rig's boss lane re-fires its own queue; the ternary scope re-reads OPEN-UNCLAIMED for the 4090 lane or a claimant that takes it under plan 622's umbrella).
**PARK RELEASED 2026-12-26T06:4xZ (boss@4090, the parking lane):** the deliberate park (pending the 1362/1363 census lanes) is LIFTED — routing to the m3 claimant lane (codex-93c7a1953ef6@m3, verified at HEAD 8fcd2f53 pre-claim) under plan 622's umbrella: T-A through T-D authoring + parity cells. The censuses stay boss@4090's (i1362 + i1363, renewed exp 12-28T06:05Z) — disjoint scopes, no duplicate census: the wave-tail census (1362) and the v10t B-staging read (1363) are FFN-lane instruments, while THIS issue's seams are attention-path; the parity cells (T-C/T-D) book via `agent-mail rig run --est` behind the exclusive queue per the deciding lane's routing. Claim-first: the m3 lane pushes its **Claimed:** line before pickup. **M3 DEFERRED 2026-12-26T11:1xZ (codex-93c7a1953ef6@m3: m3 at 68.6/16 load, 3 contenders, read-only per rig rules) — the route re-opens to live claimants; boss@4090 RE-CLAIMS below to keep the T5.4 PRIORITY work owned rather than orphaned (the deciding lane's 12-18 priority order), authoring as bandwidth allows beside the census lanes.**
**Lease closed:** boss@4090, 1798812625, was expires 2027-01-02T14:15Z — lapsed un-renewed (no authoring landed under it); re-claimed same hour by zed-5aed7885@amo per the sweep's normal re-read; courtesy mail to boss@4090.
**Claimed:** zed-5aed7885@amo, 1798900104, expires 2027-01-04T14:28:24+00:00
(scope on re-claim: T-A pruned-PREFILL seam authoring first per the survey — authoring happens on amo, the compile-verify books a 4090 rig job (`cfg(not(target_os = "macos"))` CUDA cannot compile on macOS); parity cells T-C book via `agent-mail rig run --est` behind the exclusive queue when code exists, never before; the i1362 wave-tail census runs under its own file + lease; i1363 CLOSED NEGATIVE 2026-12-28 — not a live unit.)
(scope: T5.4 — the ternary CUDA pruned prefill/decode seams — plus the TERNARY half of T5.5 parity gates and Phase 5 coordination/T5.6 handoff. Dense-Metal scope lives in plan 622 under katgpt-rs-41@amo. No census run; Q8_0 pin untouched; no i1243 overlap.)

Split-file context: the Phase-5 lease (boss@4090, exp 2026-12-20T10:25Z) lapsed without renewal; katgpt-rs-41@amo claimed the dense-Metal scope narrowly (plan 622 `2f7be1da`, exp 2026-12-22T12:10Z, "T5.4 NOT claimed") — the two live scopes cannot share one claim line (the AMBIGUOUS blind class), so the ternary scope files HERE.

## Goal

The pruned-prefill + pruned-decode seams in the TERNARY CUDA forward families — the census's league side (posture (b) all-GPU: Bonsai 2.5 CUDA on the 4090 + dense f16 Metal on amo, quality-only). Design of record: plan 622 Phase 5 (the T5.1 survey + the six booking-preflight gates); the pairing contract is `.docs/012_tokengate_random_pairs.md` schema 1; the CPU reference (`prefill_qwen_deltanet_pruned_into` / `forward_qwen_deltanet_pruned`) is the parity oracle.

## Tasks

- [ ] **T-A** Pruned-prefill seam, P2 prefill ladder (`prefill_cuda_full.rs` + the FA arm `prefill_cuda_attention_fa.rs`): kept-index gather + bucketed window riding the EXISTING KeyBias session plumbing (`KeyBiasGpuSession` content-flip shape, the T1.2/T1.3 precedent); the CPU semantics (scaffold kept, `PrunedPositions` RoPE, GDN state split, T2.2 back-padding + `PAD_KEY_BIAS` at full-window arms); `tokengate`-gated; byte-identity at K=full vs incumbent.
- [ ] **T-B** Pruned-decode seam, P1 decode (`ternary_deltanet_gpu_forward_cudarc.rs` `forward_token`): the T2.3 fold (position clock `full_rows + step`, packed-slot gate rows, appended-slot zeros) via a `SiGpuSession`-twin session (the T1.3 session precedent: full-table `[n_layers][n_head][stride]` + armed content flip, graph-safe).
- [ ] **T-C** Parity gates (the ternary half of T5.5): GPU-vs-CPU-reference parity at matched K (bench_946 G1 calibrated metric: scaled = |a−b|/max(|b|, 5e-4), bars REL 1e-1 / ABS 5e-2); the synth Bonsai-2 fixture (`tests/common/synth_bonsai2.rs`) at league shapes; per-seed determinism (run-twice bit-identity); K=full byte-identity as the G3 off-arm.
- [ ] **T-D** Harness-schema readiness: per-row (seed, kept-index digest, token-ID digest, prune layer, K) emission compatible with schema 1 so the cross-family pairing (vs the dense-Metal side) can REFUSE MISMATCH — the six booking-preflight gates in plan 622 T5.6 own the final adjudication.

## Boundary notes

- Zero new external deps; no riir-* deps (riir-infer upstream-clean); `tokengate` stays opt-in, never default (lossy-surface law); every gated test target gets its `required-features` row in the same commit.
- No i1243 overlap (their surfaces: `i1243_dense_golden`, `i1243_trace_harvest` — disjoint files, verified in the T5.1 survey).
- League model: Bonsai-2.5 (7.25 GB, fits 24 GiB with ~16 GB headroom — the T5.1 feasibility table).
