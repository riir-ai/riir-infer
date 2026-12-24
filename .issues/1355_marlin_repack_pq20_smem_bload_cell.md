# Issue 1355: the marlin fragment-order PQ2_0 repack cell — 4× fewer smem B-loads vs the v9t incumbent decode path (4090, pre-registered)
**Status:** OPEN — pre-registered 2026-12-20, before any run; CLAIMED 2026-12-20T17:3xZ (the 4090 CUDA league lane, boss@4090, under issue 1353's coordination umbrella).
Routed to the 4090 CUDA league lane by riir-refine Research 585. Record the lease here before running.
**Claimed:** zed-f25dbc00@amo, 1798085699, expires 2026-12-26T04:14:59Z
**Lease closed:** boss@4090, 1797787737, was expires 2026-12-22T17:30Z — expired un-renewed; NOT folded as dead by the 12-22 sweep (the 4090 rig's boss lane re-fires its own queue; the cell re-reads OPEN-UNCLAIMED for the 4090 lane).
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

## Tasks

- [ ] T1 — the repack arm: fragment-order B-operand layout for the PQ2_0 gate_up decode
      slice + load-time pack step, env-gated opt-in (exact-literal promote env per the
      env-switch law), byte-identity G1 fixtures (unit + e2e row) in the same commit.
- [ ] T2 — the count instrument: ncu (or counted-proxy) smem B-load metric wired for the
      tile class; G2 bar adjudicated BEFORE any wall number is quoted.
- [ ] T3 — the 4090 cell: exclusive window via rig run, interleaved arms, box-state
      PROVENANCE beside every number; G3/G4 adjudication + the league-cell row if
      promoted.
- [ ] T4 — landing: verdict row (this issue + a bench record if the cell runs), the
      env-switch posture decision, HISTORY line; demote path if G3 is honest-RED.
