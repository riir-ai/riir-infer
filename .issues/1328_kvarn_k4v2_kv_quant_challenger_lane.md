# Issue 1328: KVarN-class k4v2 KV quant — Q8KV successor challenger lane on Metal decode
**Status:** WAITING — task-4 dense g128 control MEASURED ([Bench 1341](../.benchmarks/1341_i1328_task4_dense_g128_control_cell.md): dense G-K1/G-K2 FAIL — the Bench-1335 g128 PASS is ternary-fixture-scoped and does not transfer to dense Gemma 2). Tasks 1–2b + the task-4 dense half complete. Task 3 awaits a ≥16K decode league row or 262K use case; task 4's folded half rides task 3. **Re-pricing DONE 2027-01-01 (`5d36b7e2`, below): finding-1's pay-regime numbers void at the f32 league posture (4.7× larger savings); the ctx ≥ 16K trigger STANDS; arm-to-beat = plain Q8 first; finding-3's residency lever quadruples at the f32 baseline (12.50 GiB @100 seats × ctx2048).**
Reproduce on the builder with the archived Gemma 2 fixture and a fresh output directory: [Bench 1341 §Reproduce](../.benchmarks/1341_i1328_task4_dense_g128_control_cell.md) carries the exact rig line (the `cd riir-infer` mirror-cwd fix is in it).
**Trigger check 2026-12-31:** not fired, but the pricing is wrong. It compares k4v2 with a Q8 cache; the league hybrid's Metal decode cache is f32 (Bench 1343). By arithmetic, not measurement, the saving at the existing ctx 2048 row is about 3.2%, not 0.64% (20% at 16K). Re-pricing is claimable now without a rig; a plain Q8 decode cache is the arm to beat.

**Re-pricing DONE 2027-01-01 (1392-refused-pocket-recovery-handoff@amo, the claimed row; first-hand source + header verification, no rig):** (1) the f32 cache posture CONFIRMED AT SOURCE, not just cited — the allocation sites are `ternary_deltanet_gpu_forward.rs:4281-4317` (`kv_cache_zeros = vec![0.0f32; kv_cache_size]` → `create_from_slice(f32::as_bytes(...))`, pre-allocated at `config.block_size` per Issue 864); the 851/854 doc comments the amendment cited are the capture-struct fields of the same posture. (2) Geometry re-derived from the census (16 FA layers × kv_dim 1024 × 4 B × K+V = 128 KB per context token ✓ the amendment's number). (3) THE RE-PRICING TABLE (full-ctx read per token; weights 7.253 GB file proxy / 6.8 GB amendment — both disclosed):

| ctx | KV share of per-token stream | plain-Q8 vs f32 | k4v2-ungrouped vs f32 | k4v2g128 vs f32 |
|---|---:|---:|---:|---:|
| 512 | 0.9–1.0% | 0.40–0.43% | 0.72–0.77% | 0.71–0.75% |
| 2048 | 3.6–3.8% | 1.56–1.66% | **2.81–2.98%** (the row's "about 3.2%" — matches at the amendment's 6.8 GB stream, loosely rounded) | 2.76–2.93% |
| 16384 | 22.8–24.0% | 10.0–10.5% | 18.0–18.9% | 17.7–18.5% |
| 32768 | 37.2–38.7% | 16.3–16.9% | 29.2–30.4% | 28.7–29.9% |
| 131072 | 70.3–71.6% | 30.8–31.3% | 55.3–56.3% | 54.3–55.3% |

(4) The verdict rows: (a) **the old finding-1 pay-regime numbers are VOID at the league serving posture** — they priced k4v2 against the Q8KV incumbent's share (1.04% @ctx2048 → 0.64%), but the league decode cache is f32, so the TRUE per-token-stream saving of ANY KV quant is 4.7× larger than finding 1 priced (0.64% → ~2.8-3.0% at ctx2048; 5.2% → ~18% at 16K; 10.3% → ~29% at 32K). (b) **the trigger row must ALSO re-price**: the ctx ≥ 16K trigger was set when the expected win was "under the league noise floor at today's rows" — at the f32 posture the expected win at ctx 2048 (~2.8-3.0%) is still plausibly under the Bench-1212 wash class, so the TRIGGER STANDS UNCHANGED (this is the honest part: re-priced up 4.7× but still under noise at the league's rows; the discriminator is bandwidth-share arithmetic, not the challenger's identity). (c) **the arm-to-beat changes**: at the f32 league posture the incumbent comparison is f32-cache vs plain-Q8-cache vs k4v2 (any posture) — plain Q8 captures ~56% of k4v2-ungrouped's saving (0.4375/0.786) at 2.6× its bytes, so the marginal win of k4v2 OVER PLAIN Q8 at ctx2048 is only ~1.1-1.3pp of stream share; the challenger must price against BOTH (plain Q8 first: it's the simpler kernel and the accuracy bill is the well-measured Q8KV-class one). (d) capacity lever (finding 3) unchanged — residency pricing was always f32-vs-challenger and grows with seats; the 100-seat numbers in finding 3 used Q8KV residency 7.03 GiB as incumbent — the f32 incumbent's residency is 12.8 GiB @100 seats × ctx2048 (16 layers × 128 KB × 2048 tokens × 100 = 262 GB... recompute: 128 KB/ctx-token × 2048 × 100 = 26.2 GB — finding 3's Q8KV 7.03 GiB vs k4v2 2.67 GiB stays right in SHAPE but the f32 baseline quadruples the lever). VERDICT: the lane's league gate (ctx ≥ 16K) STANDS; the pay-regime row and the arm-to-beat are corrected as above; task 3's booking discipline unchanged (arch-conditional dual pins, Issue-1211 re-pin law).
**Lease closed:** 1392-refused-pocket-recovery-handoff@amo, epoch 1798781995, was expires 2027-01-03T05:39:55Z (claim record: 1392-refused-pocket-recovery-handoff@amo, epoch 1798781995, was expires 2027-01-03T05:39:55Z) — the re-pricing row DISCHARGED same day (`5d36b7e2` + `74e39d61`); tasks 3–4 stay open-unclaimed, league-gated (ctx ≥ 16K). The `**Claimed:**` line folds here.

**Lease closed:** codex-1328@m3, epoch 1797316800, was expires 2026-12-17T06:40:00+00:00 — task-4 dense g128 control DISCHARGED same session (rig retry `01a2787c` on amo after the mirror-cwd first attempt `01a27871`; [Bench 1341](../.benchmarks/1341_i1328_task4_dense_g128_control_cell.md): G-K1 +1.7089 vs bar 1.0967 FAIL, G-K2 max family +0.1159 FAIL, G-K0/G-K3 + determinism ×2 PASS — recorded per the bars' failure clause). Tasks 3–4-folded stay open-unclaimed, league-gated. The `**Claimed:**` line folds here.

Dense comparison uses the same G-K0 through G-K3 bars as task 2b. Require a closed tile and paired plain, f16 and q8 scores on the same sequences.

- [x] Dense Gemma 2 g128 harness and shared parity checks landed in `523a1dc4` (claim `70c08783`). Both T3 binaries report the per-family mean NLL difference from f16 over positions from the first tile close onward, resetting at each chunk. This diagnostic supplements G-K2. A family with no scored closed tile invalidates the comparison. The short-chunk regression and KV fixtures passed (24 scoped tests). Clippy passed for dense g128 alone and both binaries with and without the challenger.
- [x] Dense g128 control cell on amo — DONE 2026-12-15 ([Bench 1341](../.benchmarks/1341_i1328_task4_dense_g128_control_cell.md), retry job `01a2787c`; first attempt `01a27871` died at 9 s on a mirror-cwd bug — the `--mirror` posture runs at the mirror ROOT and the command never `cd riir-infer`; nothing ran, no state). Exit 0 with PRINTED G-K FAILS — the adjudication the task line pre-warned: G-K0 0.000e0 PASS, G-K1 **+1.7089 vs bar 1.0967 FAIL** (~16× the q8 incumbent's +0.1047), G-K2 max family **+0.1159 (p2) FAIL**, G-K3 +0.0000 structural PASS, determinism ×2 byte-identical (kvdiag sidecar BLAKE3 `054ede97…`). Closed-tile diagnostic valid — every family carries scored closed tiles. **The Bench-1335 g128 PASS does NOT transfer to the dense control** — any dense-model claim of the g128 posture needs its own pricing (lossy-surface per-model law). Dense Gemma 2 is a separate control from the folded ternary checkpoint. No Metal performance claim.

**Lease closed:** zed-kvarn2@m3, 1797175406, expires 2026-12-15T17:20:00+00:00 — codec bite executed and folded same session (m3 interactive window, scoped katgpt-kv builds only); the codec half of task 2 is DONE incl. the group-size curve — the Q8KV-parity-on-folded-fixture half and tasks 3–4 remain unowned

**Lease closed:** zed-kvarn@m3 epoch=1797174860 expires=2026-12-15T16:00:00+00:00 — task-1 census executed and folded same session (m3, header+codec arithmetic, zero builds); tasks 2–4 remain unowned (compile+rig-window work)


**Lease closed:** zed-i1328q8kv@amo, 1797176380, was expires 2026-12-15T16:00:00+00:00 (claim record: zed-i1328q8kv@amo, epoch 1797176380, was expires 2026-12-15T16:00:00+00:00) — scope DISCHARGED same day (claim `7edc6ea8` → pins `a0a04988` → impl `dfee563e` → Bench 1334; the G-K1 falsifier FIRED and is recorded per its own failure clause; the backend + flush + bin arm + test-gate row are on develop; tasks 3–4 stay open-unclaimed, league-gated). The `**Claimed:**` line above folds into this row.

**Lease closed:** zed-bc068d25@amo, 1797219409, was expires 2026-12-15T12:00:00+00:00 — task-2b
scope DISCHARGED same session (claim + pre-registered bars `af597e9c` BEFORE any run → impl
`66799940` → [Bench 1335](../.benchmarks/1335_i1328_task2b_g128_parity_cell.md): ALL bars PASS
— G-K1 Δppl(k4v2g128) **+0.0225** vs the 0.0803 bar (the ungrouped posture's +0.0896 FAIL
cleared), G-K2 max family +0.0114, G-K0 0.000e0, G-K3 +0.0000 (the disclosed tile-geometry
structural read), determinism ×2 byte-identical (sidecar BLAKE3 `8155d4a5…`). Task 3's primary
accuracy arm is VIABLE at k4-v@2-g128 (932 B, 2.47×); tasks 3–4 stay open-unclaimed,
league-gated (finding 1's ctx ≥ 16K decode-row trigger unchanged). The `**Claimed:**` line
below folds into this row.

**Cross-box corroboration 2026-12-15:** katgpt-rs [Bench 1004](../../katgpt-rs/.benchmarks/1004_i1272_t3_decisive_pool_cell_negative.md) (the i1272 lane's decisive pool cell, bmo exclusive, `bd077af0f423`) re-ran the k4v2 arm in the UNGROUPED posture (its own arm row: `V@2-ungrouped 264 = 876 B`) and reproduced the Bench-1334 aggregate FAIL exactly — Δppl +0.0896 vs the same 0.0803 bar, G-K0/G-K2/G-K3 PASS — under the identical 919-T3 protocol (seed 919, seq 512, same checkpoint). The ungrouped posture's accuracy bill is now measured-negative on TWO boxes. The g128 GROUPED arm (env-armed `T3_KV_K4V2_G128=1`, 932 B) was NOT exercised in that cell; its all-bars-PASS record (Bench 1335) stands unchanged. Routed to this lane by check-in@amo per the claim law; adjudicated same hour (the +0.0896 match is the ungrouped reproduction, not a g128 contradiction).

Claim scope (task-2b, the g128-V parity arm — Bench-1334 finding 2's named next arm; builder rig, CPU-only): a `k4v2g128` challenger arm through the SAME Bench-1334 harness (`spike_census_t3_kv_ab_ternary`, env-armed `T3_KV_K4V2_G128=1`): K@4 varn unchanged (612 B) + V@2 GROUPED g128 (`group_size = Some(128)`, the codec-bite group-size curve's middle posture; the codec carries f32 scale+zp pairs → 320 B, superseding the census's 288 B f16-scale estimate) = 932 B/FA-layer-token (2.47× vs q8) — the serving-posture accuracy pricing task 3 needs. Paired same-run q8/f16 (the bars compute live in-run). Backend variant + bin arm + byte-pin test + the cell on amo; NO timing claims. League gate UNTOUCHED (census finding 1's ctx ≥ 16K decode-row trigger still solely owns task 3's kernel lane); katgpt-rs 1272's outlier/sink-pool arms OUT of scope (its live lane owns them).

## Task-2b g128-V parity arm — scope + PRE-REGISTERED bars (2026-12-14, written BEFORE any run)

- **G-K0 (paired ceiling, harness):** G0 = mean |Δnll(f16−plain)| ≤ 1e-4 in the same run —
  identical to Bench 1334's gate; a red G0 invalidates every downstream bar.
- **G-K1 (aggregate parity, the task-2b question):** Δppl(k4v2g128 − f16) ≤ 10 × max(|Δppl(q8 −
  f16)|, 0.001) + 0.05 — the SAME formula and constants Bench 1334 pre-registered for the
  challenger family at this cell, computed live from the same-run q8/f16 arms (never cross-run).
  A FAIL records honestly: the g128 middle posture ALSO misses the bound at this cell, task 3's
  primary accuracy arm is REFUTED at g128, and the group-size curve carries its second measured
  point (ungrouped FAIL +0.0896; g128 this cell). A PASS opens task 3 with the g128 posture as
  its primary accuracy arm (still league-gated per finding 1's trigger).
- **G-K2 (per-family retention, the lossy-surface law):** every family's mean-NLL delta
  (k4v2g128 − f16) ≤ 0.10 nats. Family ORDERING vs q8 disclosed, never gated.
- **G-K3 (early-position band):** Δearly-ppl(k4v2g128 − f16) ≤ 0.15 — expected STRUCTURALLY
  exact at this cell's tile 128 (EARLY_POS 8 < tile: pre-close reads are raw-exact, the
  Bench-1334 disclosed artifact, not sink robustness); any nonzero read is a finding.
- **determinism:** same binary + model + seed → byte-identical tables ×2 (one full repeat of
  the run; only the wall-clock lines may differ). CPU-only, load disclosed. NO timing claims.
- **Byte pins:** the backend's g128 constructor asserts K 612 + V 320 = 932 B/FA-layer-token at
  league geometry (kv_dim 1024, tile 128) — a standing test pinning the codec's actual f32
  scale+zp packing; the ungrouped posture's (612, 264) pin unchanged.

Claim scope (task 2's Q8KV-parity half, builder rig): the katgpt-types `QuantizedKVCache` k4v2 backend over katgpt-kv `KVarNKVCache` (per-stream caches per the Issue-907 law: K@4 varn + V@2 UNGROUPED pinned per census finding 2), the tile-flush refresh wired into the ternary mirror lane (the gemma2_quantized TileRefresh shape), pre-registered real-cell retention pins BEFORE the first run, the fixture G1 gates, then the real folded fixture (league checkpoint) cell on amo CPU + the A/B-bin arm. Cross-ref: katgpt-rs 1272 (no live claim at claim time; this lane adds a backend + bin arm, no kvq_ab.rs arm edits).

## Task-2 Q8KV-parity half — scope + PRE-REGISTERED bars (2026-12-14, written BEFORE the first real-cell run)

Claim lane (zed-i1328q8kv@amo): the folded-fixture parity cell on this builder rig. Methodology — the
919-T3 harness protocol (`spike_census_t3_kv_ab_ternary`, Ternary-Bonsai-2.5-27B-PQ2_0, the league
checkpoint = the real folded fixture): same 4 passage families, cal/eval halves, per-family retention
beside the aggregate; ONE new arm `k4v2` (K@4 varn + V@2 UNGROUPED per census finding 2) through the
ternary mirror with the tile-flush refresh; q8 (Q8Absmax, the Q8KV-class incumbent arm) + f16
(RawF32 ceiling) re-run in the SAME process — the parity bars are PAIRED same-run, never cross-run.

Backend posture pins (asserted by the backend's own constructor + tests, census b969c806):
K stream bits=4 / varn ON (skip_varn=false, the bits-4 default) / per-channel RTN scales (group None
→ bits≥3 per-row) / no Hadamard; V stream bits=2 / varn OFF (bits≤2 skip) / UNGROUPED per-token
scales (`group_size = Some(0)`, the storage-sane serving posture — the codec-default g4 at 2-bit
costs 2304 B/layer-token ≈ the whole Q8KV stream and is NOT a serving posture); tile 128 both
streams; per-stream caches (the Issue-907 non-interpolation law). Byte accounting at league geometry
(kv_dim 1024, tile 128): K 612 + V 264 = 876 B/FA-layer-token vs the q8 arm's 2304 — the 2.63×
premise; asserted as a test, not a gate.

Mirror visibility law: open tiles serve RAW (exact — Issue-896 semantics; within-tile logits
bit-identical to the f16 arm), closed tiles serve dequantized; the flush fires at the codec's own
close rule (pos % tile == tile−1, or the final position) — geometry-derived, no backend query.

**Pre-registered bars (no data from this session's runs; derived from Bench 053 + the codec bite):**

- **G-K0 (paired ceiling, harness):** the f16-vs-plain G0 gate (mean |Δnll| ≤ 1e-4) PASSES in the
  same run — the tile-flush machinery rides a run whose control is green (a red G0 invalidates every
  downstream bar).
- **G-K1 (aggregate parity, the task-2 question):** Δppl(k4v2 − f16) ≤ 10 × max(Δppl(q8 − f16),
  0.001) + 0.05. The 10× multiplier = the bits-ratio class (4× the quantization noise of 8-bit at
  MSE) × 2.5 headroom for the ungrouped-V floor class; the 0.05 floor absolves the near-zero q8
  delta (the expected Bonsai-2.5-27B class, where q8 measures ≈ f16). A FAIL records honestly: the
  k4v2 challenger costs more accuracy than the bound allows AT THIS CELL, the lane records it, and
  the fixture-level verdict stays OPT-IN evidence (never a promotion claim — tasks 3–4 are
  league-gated).
- **G-K2 (per-family retention, the lossy-surface law):** every family's mean-NLL delta
  (k4v2 − f16) ≤ 0.10 nats. Family ORDERING (k4v2 vs q8 per family) is DISCLOSED, never gated
  (noise-level reversals are expected where both deltas are ~0).
- **G-K3 (early-position sink band):** early-pos (pos < 8) ppl delta (k4v2 − f16) ≤ 0.15 — the
  sink-token band is the known fragile slice (Issues 981/1250 lineage); a larger early delta with a
  passing G-K1/G-K2 is disclosed as the sink-sensitivity finding, not a lane failure.

Determinism: same binary + same model + same seed → byte-identical tables ×2 (one repeat run of the
k4v2 arm's NLL vector asserted in the record; the forward's reductions are thread-count-invariant —
per-head parallel sums are independent, matvecs sequential — so the number is load-invariant; NO
timing claims ride this cell, CPU-only, load disclosed).

Out of scope (unchanged): task 3's Metal kernel league cell (league-gated: the ctx ≥ 16K decode row
trigger), task 4's per-family conditional retention on the folded path at serving shapes (rides
task 3), the katgpt-rs-side accuracy-mechanism arms (Issue 1272, unclaimed at claim time).

## Task-2 Q8KV-parity half — MEASURED record (2026-12-14, Bench 1334)

Claim scope discharged by zed-i1328q8kv@amo (this lease folds; tasks 3–4 stay open-unclaimed,
league-gated). Full record: `.benchmarks/1334_i1328_k4v2_q8kv_parity_cell.md`; logs + sidecar
torn down at close (the tables live in the bench file).

| gate | bar | measured | verdict |
|---|---|---|---|
| G-K0 | G0 ≤ 1e-4 same-run | 0.000e0 | PASS |
| G-K1 | Δppl ≤ 0.0803 | **+0.0896** | **FAIL — the falsifier fired** |
| G-K2 | family ΔNLL ≤ 0.10 | max +0.0265 | PASS |
| G-K3 | early Δppl ≤ 0.15 | +0.0000 (structural: EARLY_POS 8 < tile 128 — pre-close reads are raw-exact) | PASS |
| determinism | ×2 byte-identical | byte-identical | PASS |

Arms: k4v2 4.9670 (+0.0896 vs f16) · q8 4.8804 (+0.0030) · f16/plain 4.8774 (Δ 0.000e0 — the
tile-flush machinery rode a green control). Byte pins live: 612+264 = 876 vs 2304 (2.63×).

**Findings (decision content):** (1) the bill is the V@2-UNGROUPED floor class — signed mean ΔNLL
≈ +0.018 nats/token on MAD 0.073, the codec bite's population-dependence measured on real text;
(2) the k4-v@2-**g128** arm (≈932 B, 2.47×) is the named next arm for any task-3 claimant (the
group-size curve's middle posture; NOT run here — one arm, the census-pinned posture); (3) the
G-MAIN re-run on this cell measured NEGATIVE again (exempt 4.8798 vs exempt_rand 4.8792) — the
919 lane's verdict, disclosed because the log carries it.

## Task-2 codec bite — scope + PRE-REGISTERED bars (2026-12-13, written BEFORE the first run)

Claim scope (zed-kvarn2@m3, m3 interactive window, load 5.5/16): the KATGPT-KV codec half of
task 2 — (a) the `group_size = 0` (ungrouped per-row) 2-bit quantize-side variant lands in
`katgpt-rs/crates/katgpt-kv` `KVarNConfig` (census finding 2's quantize-side gap; the
dequant side already had the arm); (b) fixture-level G1 tests in `katgpt-kv/src/kvarn/`
with the byte-accounting pins + retention bars below. NOT in this bite: the Q8KV-parity
half on a real folded fixture (riir-infer compile, builder rig) and the asymmetric
single-cache k4v2 mode (K@4+V@2 in one cache — task 3's prerequisite, the serving-kernel
step owns it; Issue-907's non-interpolation law governs any machinery crossing there).
Fixture methodology: per-stream caches (K stream through a b4 cache, V stream through a
b2 cache) — byte math is per-stream (census table), and the 907 law forbids interpolating
V-row quality across bit arms.

Bars, derived from Bench 053's published evidence + the task-1 census arithmetic only
(no data from this session's runs):

- **Byte pins (exact, census b969c806):** league geometry kv_dim 1024 / tile 128 /
  16 FA layers — K @4-bit (varn, per-channel scales): **612 B/FA-layer-token**; V @2-bit
  UNGROUPED: **264 B**; V @2-bit codec-default g4: **2304 B**; ungrouped k4v2 total
  **876 B/layer-token → 14 016 B/token** vs Q8KV incumbent 2304 → 36 864 (**2.63×**).
  Asserted via the public view surface (`key_col_view`/`value_row_view` payload + scale
  lengths), not private fields.
- **Retention bars (fixture, planted outlier/sink structure):** K @4-bit varn cosine
  **≥ 0.98** (Bench-053 4-bit bar; measured 0.9979 there); V @2-bit g4 cosine **≥ 0.98**
  (Bench-053 2-bit champion evidence 0.9894); V @2-bit UNGROUPED cosine **≥ 0.95** (the
  plain-RTN floor class — Bench-053 systematic search measured RTN 0.9563 / VarN 0.9550
  / g4 0.9894 at 2-bit); g4 ≥ g0 weak ordering (finer per-group ranges never widen
  quantization error within the same skip-varn machinery).
- **Accumulation:** pseudo-decode accumulation ratio (last-tile MSE / first-tile MSE)
  **≤ 1.5×** at both the K@4-varn and V@2-ungrouped postures (Bench-053 G2 bar;
  measured 1.0116 there).
- **Determinism:** two fresh caches, same seeded input → byte-identical packed payloads
  and scale vectors (RTN + skip-varn/varn are deterministic; no RNG in the codec path).

A FAILED retention bar records honestly in the issue and the codec arm stays opt-in
config surface (never promoted); the byte pins are arithmetic — a miss means an
implementation defect, not a result.

## Task-2 codec bite — MEASURED record (2026-12-13, katgpt-kv `765a95c64`)

Landed: `KVarNConfig::group_size: Option<usize>` (`Some(0)` = the ungrouped per-row
serving posture; `None` = the unchanged bits-derived defaults — every pre-existing
posture byte-identical, proven by the untouched 895/694/894 suites) + 12 standing
gates in `crates/katgpt-kv/src/kvarn/issue_1328_tests.rs`. Methodology: per-stream
caches (K through a b4 cache, V through a b2 cache) per the Issue-907
non-interpolation law; the asymmetric single-cache k4v2 mode is NOT built (task 3
owns it).

**Bars vs measured (the pre-registration above, first run):**

| bar | pre-registered | measured | verdict |
|---|---|---|---|
| Byte pins (league geometry) | K@4 612 · V@2-g0 264 · V@2-g4 2304 · total 14 016 vs 36 864 (2.63×) | exact, all asserted | **PASS** |
| K@4 varn cosine (outlier fixture) | ≥ 0.98 | **0.9994** (min 0.9971) | **PASS** |
| V@2 g4 cosine (outlier fixture) | ≥ 0.98 | **0.9974** (min 0.9936) | **PASS** |
| V@2 ungrouped (floor class) | ≥ 0.95 | plain fixture **0.9869** (min 0.9853) | **PASS** |
| V@2 ungrouped (outlier fixture) | ≥ 0.95 | **0.9183** (min 0.8429) | **FAILED** — recorded per the failure clause |
| g4 ≥ g0 ordering | weak | 0.9974 ≥ 0.9183 | PASS |
| Accumulation ratio (≤ 1.5×) | K@4 + V@2-g0 | **0.9957 / 1.0031** | **PASS** |
| Determinism | byte-identical | byte-identical | **PASS** |

**The failed bar is decision content (the lane's second finding):** ungrouped 2-bit V
pays a POPULATION-DEPENDENT accuracy bill. On the plain fixture it holds the RTN
floor class comfortably (0.9869 — above Bench-053's RTN 0.9563). On the planted
per-channel-outlier fixture it drops to 0.9183: a per-token single scale is the
wrong shape for per-channel outliers (16/1024 channels at ×20 force the 4-level
grid to step ≈ 6.7 and crush the bulk), while per-channel grouping (g4) absorbs the
same fixture at 0.9974. Consequences for the serving posture: census finding 2's
byte lever is real (2.63×) but its accuracy depends on the stream's outlier
structure — on outlier-heavy streams the 264-vs-2304 trade costs ~5 cosine points.
The pool lane that targets exactly this population is katgpt-rs Issue 1272; a
serving arm that wants BOTH the bytes and outlier robustness would need a
channel-grouped or pool-assisted V variant (out of scope here; the Issue-907 law
classifies it as a different quantizer to be measured, never interpolated).

### The group-size curve (third finding — katgpt-kv `9d176f7e2`, same session)

The general-width grouped dequant landed beside the curve test (the (true,true)
value-row branch had hardwired g=4; wider groups now dequant through a per-element
path, g4 fast path verbatim). The census finding 2's named middle postures, MEASURED
at 2-bit on both fixtures (fixture 22 planted outliers / fixture 23 plain; avg
cosine; B/FA-layer-token):

| posture | B | outlier avg | plain avg |
|---|---|---|---|
| g0 ungrouped | 264 | 0.9183 | 0.9869 |
| **g128** | **320** | **0.9814** | **0.9874** |
| g32 | 512 | 0.9882 | 0.9890 |
| g4 (codec default) | 2304 | 0.9974 | 0.9973 |

Perfectly monotone as groups shrink (asserted standing). **g128 is the standout
middle posture for task 3:** +56 B over ungrouped recovers 0.918 → 0.981 on
outlier-bearing streams (near the floor class) while paying 1/41 of g4's scale
bytes — total 320 vs the incumbent's 2304 is still 7.2× fewer bytes/token. The
serving kernel should price g128-f16 scales (the census's paper-parity posture,
≈288 B with 2-B scales) against g128-f32 (320 B, this table) at the kernel's own
layout; the accuracy column above was measured at f32 scales.

Standing gates at the landing: katgpt-kv `--features kvarn` lib 45/45 (incl. the 12
new gates), clippy `-D`-equivalent clean at default / no-default /
kvarn / kvarn+targeted_precision / kvarn+quant_mode_override+targeted_precision
(all-targets), bench_694 3/3 at `kvarn,mi_probe`, bench_903 SKIPs loud without its
`.raw/vrow` fixture (honest deferral, unchanged), root example + bench literals
compile (`kvarn_goat_proof`, `kvarn_thinking_demo`, `kv_cache_flatten_bench` at its
8-feature set). Scratch `/tmp/i1328-codec` remains for follow-ups; teardown rides
the lane's close.

## Premise

The Q8KV lane (Issue 1211, FOSCAR-folded Q8KV decode attention, DEFAULT-ON) is the incumbent KV
quant on the Metal serving path. Its own follow-ups measured the family's physics: T3b
unpack-once (Bench 1211) −0.8–1.0% and the T6 second-site (Bench 1212) wash — "the Q8KV family on
Metal is bandwidth-governed, not ALU-governed; only load-shape changes move it." **KV BYTES are
the remaining lever**, and a k4v2-class format (4-bit K / 2-bit V ≈ 3 bits avg, ~2.7x fewer bytes
than Q8) is the named challenger class.

## Upstream evidence (what the challenger must beat or transcend)

- KVarN (arXiv:2606.03458; huawei-csl/KVarN; vLLM PR #46812 open + needs-rebase): the ONLY sub-8-bit
  KV backend sustaining memory-bound throughput ≥ FP16 (+9.4% Qwen3-14B, +17.6% GLM-4.5-Air ~106B)
  while TurboQuant lands 15–41% below; FP16-lossless AIME at k4v2. Named mechanism: cheap dequant
  makes the capacity gain net positive. katgpt-rs corroboration: kvarn dequant 293ns vs turboquant
  1753ns (katgpt-rs Bench 455).
- Sub-8-bit KV is landing upstream regardless (Octave KV, native 3-bit AMD, #59774 MERGED).

## Why the lane is plausible HERE — and what it costs

- The league checkpoint is a hybrid (Bonsai-2.5-27B ternary folded, GDN + full-attention). Upstream
  hybrid support compresses full-attention KV only and leaves linear-attention state untouched — the
  same shape; the GDN delta-roll state stays out of scope.
- Metal decode attention is bandwidth-governed (this repo's own finding), so byte reduction is
  exactly the class of change the lane responds to.
- Cost: Metal/wgpu kernels for store (Hadamard + log-domain Sinkhorn VarN + asymmetric RTN) and
  decode (fused dequant + inverse-Hadamard attention). Triton does not run on Metal — real kernel
  work; the katgpt-kv CPU codec is reference/oracle, not a serving path. The ternary KV seam
  already exists (`src/deltanet/ternary_kvq.rs` + the `spike_census_t3_kv_ab_ternary` bin — the
  Issue-919 T3 lane's deferred arm), so the census/A-B plumbing on the folded path is wiring, not
  new construction.
- Lossy-surface law applies: per-family retention + conditional retention gates (dense AND the
  folded ternary path, never aggregate-only), drift-guard composition (`RIIR_DRIFT_GUARD` protects
  the same lossy arm it serves), GOAT bars G1–G4 vs the Q8KV incumbent, real-decode walk pins
  (FNV/argmax) at both postures. Specdec interplay: upstream commits a quantized-cache block only
  once all its tokens are accepted — the same discipline the 1253-T5 MTP lane already carries.

## Tasks

- [x] Pre-flight census: full-attention-layer KV bytes at the league serving shapes
      (pp512/pp4096 + decode tg128) — **DONE 2026-12-13**, the census section below (geometry,
      incumbent/challenger byte math, pay-regime + config-hazard findings)
- [x] Fixture-level G1: k4v2 codec (CPU oracle = katgpt-kv `kvarn`) vs the Q8KV parity harness on a
      folded fixture; retention walk pins pre-registered before the first real cell. ⚠ Pin the
      UNGROUPED V posture per census finding 2 before any retention walk
      — **DONE 2026-12-14, both halves**: codec (katgpt-kv `765a95c64` + `9d176f7e2`) + the real folded
      fixture cell (Bench 1334: the pre-registered G-K1 falsifier FIRED — Δppl(k4v2) +0.0896 vs the
      0.0803 bar, ≈30× the q8 incumbent's +0.0030; G-K0/G-K2/G-K3 PASS; determinism ×2; the parity
      answer is a measured NO at the ungrouped serving posture, g128-V the named next arm). Backend +
      tile-flush on develop: `quant::kvarn_kvq` + `TernaryTileRefresh`, opt-in `kvarn_kvq_ternary`,
      test-gate row added.
- [x] Task-2b: the k4-v@2-g128 parity arm (Bench-1334 finding 2's named next arm) — backend
      variant + bin arm + byte-pin test + the CPU cell on amo; G-K bars pre-registered above
      — **DONE 2026-12-14, ALL BARS PASS** ([Bench 1335](../.benchmarks/1335_i1328_task2b_g128_parity_cell.md):
      Δppl +0.0225 vs bar 0.0803; the group-size curve reads ungrouped FAIL → g128 PASS;
      backend `new_with_v_group` + `T3_KV_K4V2_G128=1` bin arm + byte-pin/view-shape tests on
      develop `66799940`)
- [ ] Metal store/dequant kernels + the league cell (exclusive amo/bmo window,
      bench_preflight PROVENANCE quoted); GOAT gate vs the Q8KV incumbent; demote the loser per
      the league discipline
- [ ] Accuracy: end-to-end walk + per-family retention (dense + ternary folded) — the
      lossy-surface promotion rule, conditional retention per family. ⚠ Outlier-handling caveat
      (katgpt-rs Issue 919 T3 + Research 605): measured-channel KV EXEMPTION was NO-GO on
      QK-normed archs at Q8 ("QK-norm squashes per-channel scale upstream of the cache") and the
      Qwen-derived league checkpoint is QK-normed — evaluate KVarN's accuracy mechanism as
      VarN-first (whole-tile equalization), and carry any pool/exemption arm with the
      seeded-random equal-budget control (see katgpt-rs Issue 1272)

## Task 1 census — DONE 2026-12-13 (m3; header + codec arithmetic, no kernel work)

**Geometry** (read direct from the league checkpoint header `../riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf`):
arch `qwen35`, 64 blocks, `qwen35.full_attention_interval = 4` → **16 full-attention layers**
(layers 3,7,…,63 — the 15 consecutive pairs the kv-depth-census already pins), GQA 24q:4kv,
key_length = value_length = 256 → kv_dim D = 4×256 = **1024 elems per FA layer per token**.
Decode weight stream ≈ **7.253 GB = 6917 MiB/token** (file size, the league accounting proxy).
GDN layers' recurrent state out of scope (per the premise). Sidecar kvdiag files not needed:
this is byte arithmetic, not a spike census.

**Incumbent — Q8KV (Issue 1211 Metal serving posture):** Q8_0 g32 blocks with GPU-side f32 scale
(`crates/riir-infer-gpu/src/qwen_prefill_q8kv_cubecl.rs` L17–24 layout contract + L82–89
`buffer_bytes`; 32 B qs + 4 B f32 scale per block, decode-compatible `Q8KVBuffers` strides) →
1152 B per K stream + 1152 B per V stream = **2304 B/FA-layer-token → 36 864 B/token across
16 FA layers**. fp16 KV reference: 4096 → 65 536 B/token (f32 doubles that).

**Challenger — kvarn codec layout** (τ = 128-token tiles, f32 scales/zps,
`katgpt-rs/crates/katgpt-kv/src/kvarn/kv_cache.rs` `with_config` defaults + `dequant.rs`
per-bits scale reads):
- K @4-bit (varn ON — `skip_varn = bits ≤ 2` is false at 4): payload 512 B + per-channel rtn
  scale+zp 8 B×1024/128 = 64 B + varn s_row 32 B + s_col 4 B = **612 B/layer-token**.
- V @2-bit **ungrouped** (`group_size = 0`): payload 256 B + per-token scale+zp 8 B = **264 B**.
- V @2-bit **codec default grouped g4** (`with_config` assigns group_size = 4 at bits ≤ 2):
  payload 256 B + 256 groups/token × 8 B scale+zp = 2048 B → **2304 B** — the default 2-bit V
  alone costs as much as the entire Q8KV K+V stream.

| posture | B/FA-layer-token | ×16 layers | T=512 | T=2048 | T=32768 | T=262144 (header max) |
|---|---|---|---|---|---|---|
| fp16 KV | 4096 | 65 536 | 32 MiB | 128 MiB | 2.0 GiB | 16 GiB |
| Q8KV incumbent | 2304 | 36 864 | 18 MiB | 72 MiB | 1.125 GiB | 9.0 GiB |
| k4v2, ungrouped V | 876 | 14 016 | 6.8 MiB | 27.4 MiB | 438 MiB | 3.42 GiB |
| k4v2, codec-default g4 V | 2916 | 46 656 | 22.8 MiB | 91.1 MiB | 1.43 GiB | 11.66 GiB |

Ungrouped k4v2 = **2.63× fewer bytes than the Q8KV incumbent** (the premise's ~2.7× confirmed
at our geometry), 4.7× fewer than fp16. Cache = KV bytes at cache length T (decode reads this
every token; per-token reads at pp shapes are the same numbers mid-fill).

**Findings (decision content):**

1. **Pay regime — the lever does NOT pay at the league's current serving shapes.** Decode reads
   the whole cache per token against a 6917 MiB weight stream (bandwidth-governed, Issues
   1211/1212). Q8KV's share of the per-token stream: 0.26% @ctx512, 1.04% @ctx2048 (the league
   decode rows top out here), 8.3% @16K, 16.7% @32K, 133% @262K. The k4v2 saving caps at
   **0.16% @ctx512 / 0.64% @ctx2048 / 5.2% @16K / 10.3% @32K / 35% of the combined stream
   @262K** — under the league noise floor at today's rows (the Bench-1212 wash class), real
   only at long-context decode. Prefill (pp512/pp4096) is compute-gated; KV writes are noise.
   **Trigger to arm the kernel lane: a ctx ≥ 16K decode league row (or a 262K-class use case)
   enters the league — until then the expected win is under noise.**
2. **Config hazard (load-bearing for task 2):** the storage-sane serving posture is the
   **ungrouped** V (or coarser groups: g32-f32 = 512 B, g128-f16 paper-parity ≈ 288 B); the
   codec's DEFAULT grouped-g4 2-bit V makes k4v2 *heavier than the Q8KV incumbent* (46 656 vs
   36 864 B/token) while carrying the Bench-053 accuracy evidence. These are genuinely
   different cells: accuracy arms (katgpt-rs Issue 1272) legitimately measure the grouped
   posture; a serving arm must pin `group_size = 0` (or g≥32 amortized scales) and measure
   retention AT THAT posture — the grouped-posture accuracy result does not transfer (the
   lossy-surface law's per-family/conditional form, applied to quantization groups). The
   quantize side needs a group_size=0 2-bit variant (the dequant side already has the
   `(skip_varn=true, group=0)` arm).
3. **Capacity is the second lever, independent of decode bandwidth:** at 100 seats × ctx2048,
   Q8KV residency is 7.03 GiB vs 2.67 GiB k4v2 (−4.4 GiB per 100 seats); at ctx 262K (header
   max) 9.0 vs 3.4 GiB per sequence — concurrency roughly doubles before bandwidth ever
   matters. The CCU/container lanes price this, not the decode league rows.

## Routing

Codec-side accuracy mechanism (fp16 outlier/sink pool) → katgpt-rs Issue 1272. NOTE for claimants:
1272's measurement tasks 1–2 edit RIIR-INFER code (`src/quant/kvq_ab.rs` arms) — whoever claims
1272 must leave a cross-ref/lease note on the riir-infer side (this issue or a sibling) so
riir-infer lanes see the edits; only the `kvarn/eval.rs` codec arm belongs to katgpt-rs. This
issue owns the SERVING lane only. Unclaimed (tasks 2–4; task-1 census DONE above) —
league-gated work needing an exclusive window and the Issue-1211 re-pin discipline
(arch-conditional dual pins; never a re-typed pin); task 2's fixture must pin the UNGROUPED V
posture per census finding 2 before any retention walk.

## References

- katgpt-rs Research 159 §6 (delta 2026-12-13) · katgpt-rs Bench 053 / Bench 455
- katgpt-rs Research 605 + Issue 919 records (the KV-exemption NO-GO + its QK-norm cause;
  the `ternary_kvq.rs` seam is 919 T3's deferred ternary arm)
- riir-infer Issue 1211 + Benches 1211/1212 (the bandwidth-governed finding)
- arXiv:2606.03458 · vLLM RFC #46613 / PR #46812 / RFC #44578 · Octave KV #59774
