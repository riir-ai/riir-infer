# Issue 1355: the marlin fragment-order PQ2_0 repack cell — 4× fewer smem B-loads vs the v9t incumbent decode path (4090, pre-registered)
**Status:** CLOSED NEGATIVE — premise-vacuous pre-run 2026-12-24 (verdict session `ef6cc940` r1 AGREE; close `6e563933`, status-cite repair `813241d6`): the league decode path has NO smem B-staging (`shared_mem_bytes: 0` at all three gate/up launch sites; weights stream once per token), so G2's count measures zero and G3 has no mechanism — the cell never ran, nothing implemented (the i1352 premise-vacuous precedent). Successors routed same commit: `.issues/1362` (the gate/up wave-quantization tail) + `.issues/1363` (the marlin repack re-scoped to the prefill mma lane, scoping-first). The close adjudication + all lease folds live at the foot of this file.
Routed to the 4090 CUDA league lane by riir-refine Research 585. Record the lease here before running.
**Lease closed:** boss@4090, 1797787737, was expires 2026-12-22T17:30Z — expired un-renewed; NOT folded as dead by the 12-22 sweep (the 4090 rig's boss lane re-fires its own queue; the cell re-reads OPEN-UNCLAIMED for the 4090 lane). [fold completion 2026-12-26: the claimant's own Claimed line above was deleted — its fold row at the foot (closed by the claimant on the same evidence) is the record; the stale pre-close line made the lease checker read EXPIRED-claimable on a CLOSED issue.]
(scope: T1 repack arm authoring + T2 count instrument + T3 the exclusive cell via rig run + T4 landing — the cell as written, gates pinned above; no duplicate benchmark booked — queue census 2026-12-20T17:3xZ shows zero 1355-class bookings; the T3 exclusive window books through the rig queue respecting the existing i698 exclusive + the queued i720-R0b days-tier cell; T1 is authoring-only, no GPU until T3. Coordinated with issue 1353 (the T5.4 ternary seams — same lane, disjoint code surfaces; the 1355 arm lives in the decode-feeding FFN path, not the attention seams).)

## The hypothesis (offered by the infire distill, Research 585 §follow-up 1)

cloudflareresearch/infire @ `eab00796` (Apache-2.0, transcription-only) repacks PQ2_0-class
expert weights at load so one 32-wide scale group occupies 4 mma-fragment-order words
(`inference.cu:565-581` + `experts.rs:339-352`): the nibble permutation happens ONCE at
pack time, and a (col,group) tile then loads as **1× LDS.128 + 4× STS.128** instead of the
per-fragment spread — **4× fewer shared-memory B-loads** in the expert GEMM/GEMV decode
feeding path.

**Why this is OUR benchable axis and not theirs:** our decode ALU is already ~free
(Bench 882 — the 933→1145 quad-broadcast + PRMT rung priced it), so the binding axis on
the 4090 is smem B-loads. The v9t staged-packed route is the incumbent of record
(Bench 883: v9t 1.224× vs v4-q8 at bit-identity; **L2-bandwidth-bound, L2 SOL 89.8%,
never mma-pipe-bound** — the load count is exactly where its remaining cost lives).
The lever stage: **ffn_gate_up = 28.1%/28.0% of decode** (riir-infer 1139→1145 named
lever; Bench 1295 T0 census CONFIRMED it the top single stage at 28.0% fresh on 2.5,
effective swept bandwidth 310 GB/s — the bandwidth-bound class).

## Pre-registered gates (GOAT law — pinned BEFORE any run; the claimer runs the cell as written)

- **G1 — bit-exact outputs.** The repack is a pure B-operand LAYOUT permutation: the
  decoded expert values must be bit-identical to the incumbent path (same tiles, same
  math, same fold order). ANY bit difference = the repack is wrong, the cell REFUSES —
  never a tolerance band. Witness: the v9t precedent's own unit gate (Bench 883,
  `bitdiffs 0`, unit × Fused/Strict + CPU-reference row) is the acceptance shape.
- **G2 — the mechanism instrument.** Measured smem B-load count per (col,group) tile
  class must drop **≥ 3×** (the hypothesis says 4×; ≥ 3× admits imperfect tile-class
  coverage). Instrument via ncu shared-load metrics (or an equivalent counted proxy) on
  the gate_up GEMV slice, repack arm vs incumbent arm, same shapes. **If the count does
  not drop, the wall result is UNEXPLAINED and the wall claim REFUSES** — the count is
  the mechanism proof, the wall is only the consequence.
- **G3 — the wall bar.** Decode tg128 ratio (repack / incumbent), same box (4090,
  exclusive, verified-idle per the league discipline), same binary env-switch posture:
  **promote bar ≥ 1.02×**; **honest-RED band 0.99–1.02×** (recorded negative, lever
  re-reads); **< 0.99× = regression, demote loud**. Derivation of record: ffn_gate_up is
  28% of decode; a 4× smem-load cut on the B-operand of that stage yields at most ~21% of
  decode IF loads were the whole stage's stall (they are not — the stage also streams
  weights from L2/DRAM), so the realistic band is 2–8%; 1.02× is the floor that survives
  the league's ±1%-class window noise with the i1296-style interleaved arms. **Never
  quote their H100/H200 µs numbers as ours** — sm_90+ margins are provenance, never a bar
  (sm_89 Ada is our box).
- **G4 — no-regression.** Prefill rows (pp2048/pp4096 league cells) unchanged within the
  ±2% band, or better; the repack must not cost the prefill path (the load-time pack step
  is once-per-load, disclosed if it exceeds +5% of warm load wall — the Issue-1208 apply
  cost precedent, 11.1% of warm load wall, is the comparison class).

## Route

The arm is a NEW layout variant beside the incumbent (env-gated opt-in, the env-switch
law — promote-only until G3 promotes it), implemented in this repo's CUDA decode-feeding
FFN path; the cell then runs via `agent-mail rig run 4090 --needs cuda --est <dur>
--exclusive` (never manual ssh; the Windows box's remote-command bounds are the rig's).
Adjudication: G1 first (refuse on any bit diff), G2 second (mechanism proof), G3/G4 the
wall verdict; a G3 promote lands a league-cell row + a promotion call under the standing
GOAT/promotion law; an honest-RED lands the negative and the lever re-read (B-loads were
not binding → the next lever is the read-side floor the Bench-1295 census already names).

## Provenance

- Source: cloudflareresearch/infire @ `eab00796` (Apache-2.0) — the repack mechanism
  transcribed, never pasted; the implementation here is ours (original code, our fixture
  shapes). Full distill verdict + quotes: riir-refine `.research/585_infire_cloudflare_cuda_engine.md`
  (landed as Batch 580; the OFFERED-NOT-FILED row this issue discharges).
- Incumbent + league pins: Bench 883 (v9t 1.224×, bit-identity, L2 SOL 89.8%),
  Bench 1295 (ffn_gate_up 28.0% census, 310 GB/s effective), Bench 1155 (decode tg128
  0.970× era row), Bench 882 (decode ALU ~free — why loads are the axis).
- Model: Ternary-Bonsai-2.5-27B-PQ2_0 (the league checkpoint).

**Status:** CLOSED NEGATIVE — premise-vacuous, pre-run 2026-12-24 (verdict session `ef6cc940`, round 1 AGREE; close commit 6e563933). The cell never ran: static source evidence (below) shows the pre-registered G2 mechanism proof is unsatisfiable and G3 has no mechanism on the league decode path. The two successors are FILED + ROUTED same commit: `.issues/1362` (the gate/up wave-quantization tail, 774→854 GB/s) and `.issues/1363` (the marlin repack re-scoped to the prefill mma lane, scoping-first). **Lease closed:** zed-f25dbc00@amo, epoch 1798085699, was expires 2026-12-26T04:14:59Z — closed by the claimant on the same evidence, nothing implemented (the i1352 premise-vacuous precedent: cancel structurally uninformative cells before the exclusive window burns).

## The close adjudication (2026-12-24, zed-f25dbc00@amo)

Survey verdict + delegated-owner verdict round 1 AGREE (session `ef6cc940`, reviewer source-verified the launch sites + multicol call sites + the empty 1355 queue before agreeing):

1. **The issue's incumbent citation was a triple misnomer.** `gemm_tm128v9t_q8_*` is PREFILL-only (sole serving launch `prefill_cuda_mma.rs:213`, the `RIIR_PREFILL_MMQ_FMT` route; Bench 883 measured it at the p=2048 prefill slab); it is not even the prefill incumbent — v10t is, 1.533× over v9t at bit-identity (riir-ai Bench 884, promoted default Issue 917); the "L2 SOL 89.8%" figure belongs to **v9** per Bench 884's ncu table (v9t 74.7%), grafted onto the wrong kernel and the wrong lane.
2. **The real 4090 league decode path has NO smem B-staging.** The fairness manifest (riir-ai `.benchmarks/rematch/manifests/4090/bonsai-4090-decode-tg128.json`) names `bench_734_t5_decode` ARM 1 → `TernaryDeltanetGpuForwardCudarc` → gate/up via `gemv_ternary_dp4a_multi_persistent` launched with `shared_mem_bytes: 0` (three decode launch sites: `ternary_deltanet_gpu_forward_cudarc.rs:7019/:7105/:7310`; the one nonzero smem site :7928 stages ACTIVATIONS, not a B tile). The row math (`gemv_ternary_cuda_raw.rs:117-206`) is one warp per output row streaming k-ascending: ONE u32 codes-load + ONE int4 act-load per 16 weights, each weight read exactly once per token; tg128 in the league harness is single-sequence generation (batch 1 per GEMV) — no B-tile reuse within any CTA, no (col,group) tile class exists. G2's "smem B-load count per (col,group) tile must drop ≥3×" measures ZERO on both arms — the issue's own clause ("if the count does not drop, the wall claim REFUSES") refuses any wall claim without a run. The multicol port (`gemv_ternary_multicol_cuda_raw.rs`, the only smem-staged decode variant in-tree) has NO call site — unwired, not a reachable arm.
3. **G3 has no mechanism.** The stage is near memory roofline: in-source Issue-697 nsys attribution reads gate/up ≈774 GB/s vs lm_head 854 GB/s (`gemv_ternary_cuda_raw.rs:239-240`); the residual is a wave-quantization tail (launch-shape → successor 1362), not a layout lever. Weights are 2-bit codes read once in a perfectly coalesced 128 B/warp-iteration window (the source itself measured `__ldcs` on it as a 1.2% REGRESSION). ffn_gate_up is 28% of decode because its bytes are ~42% of model bytes — legitimate bandwidth time.
4. **A pack-time permutation alone is NOT a G1 violation** (verdict condition 1, reworded from the survey): the dp4a accumulate is integer, so a code permutation mirrored by an activation permutation stays bit-exact — the survey's original "breaks bit-exactness" framing was wrong. The honest cost statement: the k-ordered qpair↔int4 pairing means a code permutation REQUIRES a mirrored activation permutation (the multicol trade), which adds a launch + staging cost on a kernel already near roofline — extra cost for zero mechanism, never an exactness break.
5. **Reviewer-noted unchecked items (recorded, not blocking):** the i1352 close text was not re-read this pass; the survey's UNVERIFIED marks (2.5-era gate/up roofline %, v10t smem B staging shape, graph capture-membership of GEMV launches) were not independently discharged — none affects the launch-site and call-site facts the close stands on; the first two are re-derived where it matters by successors 1363 (v10t staging, T0) and 1362 (roofline class, T1).

## Tasks

- [x] T1 — REFUSED: the mechanism target does not exist on the decode incumbent (the adjudication above; the re-scope lives in 1363).
- [x] T2 — REFUSED: the incumbent arm measures zero smem B-loads; no tile class to count.
- [x] T3 — CANCELLED pre-run: structurally uninformative (no exclusive window burned; zero 1355-class bookings on the 4090 queue).
- [x] T4 — landed: the close + verdict record + the two routed successors (1362, 1363) in one commit.
