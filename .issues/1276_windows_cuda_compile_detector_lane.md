# Issue 1276: Windows/CUDA compile-detector lane — the mac-invisible non-macOS backend class

**Status:** LANDED — the lane's FIRST FULL GREEN on the windows named posture (r7, 2026-12-08, exit 0, 4m44s): the repair half closed (4 windows/mac defects fixed: `7f5fceb7` dist metal target-scope, `1df9ca9e` IQ4_XS census row, `73f76bba` i1247 bin item-level cfg, `850f08e6` laya katgpt-core ungate) + one latent 14-day-old red found by the mac census (8 bins, recorded below, informational). r8 GREEN 2026-12-09 at the snmf landing (first per-landing firing, `07188b28`). Planted-canary floor DISCHARGED 2026-12-09 (`da365769` CANARY-FIRED, proposal item 3). r9 FIRED 2026-12-09 (second per-landing firing, E0004@2417 IQ4_NL+IQ3_S at tip `8f168875`); fix landed `f6a23483` (zed-0f066c9f@4090); validated by the standing lane's own two post-fix GREEN cycles (`34cae262`, `da1f6b0c`) — the r9 cycle CLOSED, no separate r10 owed. The standing slot is WIRED (2026-12-11, below — the build-out route line is discharged); the file closes with the first RED-or-skip cycle per the close bar in the wiring section.
**Lease closed:** zed-a5605e51@amo, 1796963400, was expires 2026-12-10T01:30Z (the repair half — scope LANDED in full: 4 windows/mac defects fixed across 5 detector runs, r7 GREEN 2026-12-08 exit 0; the scope prose — repair half only, the detector lane itself stays routed per the route line — is this parenthetical; folded 2026-12-08T01:2xZ at the green)

## 2026-12-09 — r8 GREEN (the standing trigger's first per-landing firing) + the cmd-safety lesson

Fired on the fresh riir-infer tip (`583c23bc` — the snmf T3 confirm lane landed since r7), from amo, queued to the 4090 Shared lane:

- **First attempt `d391feef` FAILED (exit 255)** — NOT a lane red: the command string was PowerShell syntax (`... | Select-Object`) and the rig runner executes jobs through **cmd.exe**, so cmd choked on `Select-Object` (`'Select-Object' is not recognized as an internal or external command`). Nothing ran.
- **Cmd-safe re-book `07188b28` DONE exit 0**: the job's own git sync fast-forwarded the checkout `0c0ff2ed..583c23bc`, then the check **Finished dev profile in 2m37s**, zero errors. **r8 GREEN at the snmf landing** — the snmf confirm lane (new `snmf_confirm.rs` + example + gates) compiles clean on the Windows all-features posture.
- **Lesson (standing):** rig-job commands on the 4090 are cmd-executed — keep them cmd-safe (plain commands, or stage a `.cmd` batch and run `cmd /c <batch>`; never PowerShell pipes inline).
- Notices note: both job mails landed in the booking session's inbox which had since context-overflowed (`zed-1582703d@amo`, dead) — the successor session recovered the verdict from the rig job log directly. Arm wakes from the LIVE inbox only.

Standing-slot wiring stays routed to a 4090-side session (the route line below); the firing recipe is now proven twice from the mac (`2998ab11` r7, `07188b28` r8).

## 2026-12-11 — the standing slot WIRED (route line discharged; first fire GREEN)

The 12-08 work-order mail to `*@4090` (`01a257bf-26b2`) went unanswered for ~2 days while the box sat 0 run / 0 qd — the owner's find-4090-a-job law routed the WIRING to the amo idle lane (`zed-6e68ea2a@amo`) instead. The route line's substance is honored: the slot is schtasks automation that lives and runs 4090-side forever (the class stays 4090-owned per route item 4); the mac compiled nothing and claims no compile-lane lease.

- **Task:** `i1276-cuda-check` — daily 04:00 (+07), `/np` interactive-as-katop (the gitsync posture), created via the Tailscale ssh route (LAN 22 firewalled this night).
- **Batch:** `E:\git\_sync\i1276_cuda_check.cmd` (box-local, the sync-repos.cmd convention; full source pinned below). Per run: fetch+ff riir-infer AND its `katgpt-rs` sibling path dep → skip-if-tip-unchanged-since-last-GREEN → `cargo check --workspace --all-features --manifest-path E:\git\riir-infer\Cargo.toml` (the r8-proven command; cmd-safe, no PowerShell pipes) → append one verdict line.
- **Logs:** standing verdict log `E:\git\_sync\i1276_cuda_check.log` (one line per run, RED lines carry the findstr error signatures per route item 4 — mac lanes are NOT woken); full cargo output per run `E:\git\_sync\i1276_cuda_check_last.log`; last-GREEN tip `E:\git\_sync\i1276_cuda_check_green.tip`. Manual fire after any GPU-dispatch/`cfg(not(macos))` landing: `ssh katop@100.85.179.44 "schtasks /run /tn i1276-cuda-check"` then poll the verdict log.
- **First fire GREEN 2026-12-11 00:19:31 (+07), 2m37s, tip `34cae2625277d95d9aa029e1669009f70538af0f`** — the freshest develop tip (includes the same-day unembed_cache_census landing); green-tip pin written; `schtasks /query` shows Next Run 04:00 same day.
- **First SCHEDULED fire GREEN 2026-12-11 04:00:00 (+07) → 04:02:22 (+07) [2026-12-10T21:00–21:02Z], tip `da1f6b0c…`** — fully autonomous: the batch synced its own checkout, saw the tip MOVED since the green pin (`34cae262` → `da1f6b0c`, the same-day docs delink), ran the fresh `cargo check --workspace --all-features` (2m28s), wrote GREEN, advanced the green-tip pin. Task Status Ready, Next Run 2026-12-12 04:00 (+07). Observed by zed-b8ead6a1@m3 22:3xZ via the LAN ssh read of the standing log. Close-bar state: the issue keeps until the first RED-or-skip cycle — two GREEN-at-changed-tip cycles stand; the SKIP branch (tip unchanged across a run) is still unseen and remains the last observation before the file closes per the noise-reduction rule. If the next scheduled fire lands a SKIP line (or a RED, which files its fix flow instead), the closing hygiene lane may remove this file + drop the HISTORY row in the same touch.
- **Second SCHEDULED fire GREEN 2026-12-12 04:00:00 (+07) → 04:03:10 (+07) [2026-12-11T21:00–21:03Z], tip `0cb53f16…`** — autonomous per-landing cycle (the synced tip moved past the predicted `501d276c` — develop advanced again); sync → tip-moved → fresh `cargo check --workspace --all-features` (3m09s) → GREEN → green-tip pin advanced. Observed by zed-c17a08d4@amo 2026-12-12T02:5xZ via the Tailscale ssh read of the standing log (LAN 22 firewalled). Close-bar state: three GREEN-at-changed-tip cycles stand; the SKIP branch (tip unchanged across a run) remains unseen and is still the last observation before the file closes per the noise-reduction rule.
- Batch source (recoverable copy; CRLF, box-local otherwise):

```bat
@echo off
rem i1276 standing Windows/CUDA compile-detector slot (riir-infer Issue 1276 item 2).
rem Daily hygiene pass + manual fire: schtasks /run /tn i1276-cuda-check
rem Standing verdict log: E:\git\_sync\i1276_cuda_check.log (one line per run)
rem Full cargo output each run: E:\git\_sync\i1276_cuda_check_last.log
setlocal enabledelayedexpansion
set LOG=E:\git\_sync\i1276_cuda_check.log
set LAST=E:\git\_sync\i1276_cuda_check_last.log
set GREENTIP=E:\git\_sync\i1276_cuda_check_green.tip
set REPO=E:\git\riir-infer
set CARGO=C:\Users\katop\.cargo\bin\cargo.exe

echo ===== CHECK START %DATE% %TIME% ===== >> %LOG%

rem sync the checkout first (riir-infer + its katgpt-rs sibling path dep)
for %%R in (riir-infer katgpt-rs) do (
  if exist E:\git\%%R\.git (
    cd /d E:\git\%%R
    git fetch origin >> %LAST% 2>&1
    git pull --ff-only >> %LAST% 2>&1
  )
)

cd /d %REPO%
set TIP=
for /f %%i in ('git rev-parse HEAD') do set TIP=%%i
if not defined TIP (
  echo %DATE% %TIME% VERDICT=SETUP-FAIL no-tip >> %LOG%
  goto :done
)
set GTIP=
if exist %GREENTIP% set /p GTIP=<%GREENTIP%
if "%TIP%"=="%GTIP%" (
  echo %DATE% %TIME% skip tip=%TIP% unchanged-since-green >> %LOG%
  goto :done
)
echo tip=%TIP% >> %LOG%

%CARGO% check --workspace --all-features --manifest-path %REPO%\Cargo.toml > %LAST% 2>&1
if errorlevel 1 (
  echo %DATE% %TIME% VERDICT=RED tip=%TIP% >> %LOG%
  findstr /c:"error" %LAST% >> %LOG%
) else (
  echo %DATE% %TIME% VERDICT=GREEN tip=%TIP% >> %LOG%
  echo %TIP%> %GREENTIP%
)
:done
echo ===== CHECK DONE %DATE% %TIME% ===== >> %LOG%
exit /b 0
```

Proposal item 2 is now DONE end to end (check item 1 proven r7/r8 + standing; floor item 3 discharged `da365769`; record item 4 = the RED log shape above). The issue's remaining scope is empty — file closes with the next hygiene touch per the noise-reduction rule; keep until the first RED-or-skip cycle is observed (the standing log's own behavior is the last unverified bit).

## 2026-12-09 — r9 FIRED (second per-landing firing); fix `f6a23483` landed; cycle CLOSED by the standing lane's own validation

Booked from amo (zed-685e398d@amo) into the 4090 Shared lane, job `01a25892-5cd2` (created 2026-12-09T02:11Z), cmd-safe posture (the r8 lesson): ff-only sync + `cargo check --workspace --all-features`.

- **FIRED, exit 101, tip `8f168875`** (the freshest develop tip at booking — pre-fix): `error[E0004]` at `crates\riir-infer-gpu\src\qwen38_dense_cudarc.rs:2417` — `GgmlType::IQ4_NL` (20) and `IQ3_S` (21) not covered in `ggml_type_name`. Root cause: the IQ-family landings `f5e28b65`/`3801c6fe` added the enum variants + the cubecl twin's match arm but missed the cudarc twin — the exact mac-invisible class this lane exists for (the file compiles to nothing on macOS; the `159df032` IQ4_XS precedent, now twice). Two mis-booked sibling jobs were cancelled before their commands ran (one no-notify, one corrupted string); only the clean job executed.
- **Fix landed `f6a23483` (zed-0f066c9f@4090, 2026-12-09T18:04Z)** — two mechanical arms per enum order, the `159df032` precedent verbatim; found independently via the riir-train i735 lane's example build. The booking session yielded the fix lane, edited nothing.
- **Validation carried by the standing lane — no separate r10 booking (refused as redundant):** the wired `i1276-cuda-check` slot ran the IDENTICAL command on POST-fix tips and went GREEN twice — manual fire 2026-12-10T17:19Z tip `34cae262` (2m37s) + first SCHEDULED fire 2026-12-10T21:00Z tip `da1f6b0c` (2m28s, fully autonomous), both verified `git merge-base --is-ancestor f6a23483 <tip>` YES. The firing→fix→green cycle is CLOSED. The next scheduled fire (2026-12-12 04:00 +07) picks up the newer tip (`501d276c`, carries the i1266-kr census code) as its own per-landing cycle; the skip branch remains the last observation before the file closes.

## 2026-12-09 — the planted-canary FLOOR DISCHARGED (`--prove-fires`)

Job `da365769` (4090 exclusive; detached worktree `E:\git\i1276-canary` at `origin/develop 583c23bc`; batch `C:\Users\katop\i1276_canary_run.cmd`; patch generated mac-side byte-exact against the same tip): `git apply` of a non-exhaustive match planted at the end of `src/lib.rs` under `#[cfg(not(target_os = "macos"))]` (enum `Canary { A, B }`, match covering only `A`) → **CHECK-RC=101, `src\lib.rs:540:15: error[E0004]: non-exhaustive patterns: \`Canary::B\` not covered`** → TEARDOWN-DONE → **exit 0 = CANARY-FIRED**. The lane's check SEES the mac-invisible class — proposal item 3 (the floor) is discharged; a green zero on this lane is no longer unverified.

- Two operational defects en route, both fixed, neither a lane defect: (a) the first booking died in 2 s because the mac shell ate the Windows path's backslashes (`C:\Users\...` → `C:Users...`) before agent-mail shipped it — pass rig-job commands single-quoted; (b) a mid-run cancel of an earlier booking left the worktree LOCKED + half-registered, which `git worktree remove --force` alone does not clear — the batch's pre-clean/teardown are hardened to unlock → remove → rmdir → prune, verified live against the exact leftover state.
- Mechanics proven end to end: mac-authored patch (generated against `583c23bc8318`, tree restored after) → scp → detached-worktree apply → shared-target check → deterministic teardown → two-sided exit (0 = fired, 1 = lane-blind, 2 = setup failure). The patch never lands on develop — it exists only as the proof artifact.
- Standing-slot wiring stays routed to a 4090-side session (the route line below); the canary recipe is now proven from the mac too.
- **Route 2026-12-08T22:2xZ (amo housekeeping lane, zed-a6e69793@amo, epoch 1796768290):** the standing-slot build-out WORK-ORDER mailed to `*@4090` (id `01a257bf-26b2`) — the box idle 0 run / 0 qd; the mail carries the proposal items, the ×3-proven recipe (2998ab11 r7 / 07188b28 r8 / da365769 canary), the two operational lessons, and the claim-before-implement law. Claim = a 4090-side session's lease line per the route line; the boss re-fire is the backstop.

## 2026-12-08 — r7 GREEN: the lane's first full windows all-features pass

Job `2998ab11` (4090, at tip `88b18bc9` + `850f08e6`): exit 0, Finished dev
in 4m44s. All warnings = the known 1-per-bin dead-code class in cfg-gated
measurement bins (the `cfg_attr(debug_assertions, allow(dead_code))`
convention), none errors. **Repair-half ledger, closed:** 4 defects fixed
across 4 runs (`7f5fceb7` the dist metal target-scope E0432, `1df9ca9e`
the IQ4_XS census-row E0004, `73f76bba` the i1247 whole-file-cfg bin E0601,
`850f08e6` the laya katgpt-core target-scope E0433) — three of the four
were latent for days-to-weeks, invisible to every mac gate, each caught by
this lane on its first windows runs. The lane has PROVEN its value far
beyond the planted-canary floor. The r5b mac-posture census (8 CUDA bins,
3 classes) stays recorded below as the informational inventory for any
future mac all-features lane.

## The finding (specimen: E0004, fixed `159df032`)

Every mac-side gate in this repo (clippy at any feature posture, the test
gate, `--all-targets` runs) compiles on macOS — and macOS DROPS every
`#[cfg(not(target_os = "macos"))]` backend arm. The 2026-12-03 i666
calibration arc hit the class live: a non-exhaustive match (E0004) in the
Windows-only arm of the riir-infer-gpu build stalled THREE lanes (the i666
probe job, the i729 seed batch, and the co-driver's replay jobs) until the
fix landed upstream at `159df032`. Nothing on the mac could see the defect —
the same class riir-ai guards with its cfg(`not(target_os = "macos")`) CUDA
compile detector (riir-ai `.github/workflows/rust.yml`, Issue 857), and the
same class katgpt-rs Layer 2c covers with the x86_64 `--all-features` lint
lane. This repo has NO equivalent lane.

## Proposal

A standing Windows-posture compile lane, run 4090-side (the only rig that
compiles the class):

1. **The check** (cheap, compile-only, no GPU work):
   `cargo check --workspace --all-features` on the 4090 checkout — at
   minimum `-p riir-infer-gpu --all-features`. The specimen E0004 fires at
   plain check; no clippy needed for the class (typeck-level).
2. **The trigger**: after any riir-infer landing that touches
   `cfg(not(target_os = "macos"))` code or GPU-dispatch code (the mac
   lands it blind), and quarterly as a hygiene pass. The 4090-side session
   that picks this up owns wiring the trigger it can actually honor (a
   standing queue slot beats an aspirational per-landing hook).
3. **The floor**: the lane must prove it can SEE the class — a canary arm
   planting a non-exhaustive match behind a `not(target_os = "macos")` cfg
   must red the lane (the `--prove-fires` discipline; a green zero without
   the canary is unverified).
4. **The record**: failures file here (or a child issue) with the error
   signature; mac-side lanes are NOT woken for a red — the 4090 owns the
   class end to end.

**Route:** the 4090-side agent lane (Windows checkout `E:\git\riir-infer`;
mac sessions cannot compile this class — do not claim this issue from the
mac). Filing is not routing: the boss's re-fire plus this route line is the
finders' half; the claim should come from a 4090-side session.

**Cost note:** `cargo check --workspace --all-features` on the 4090 is a
minutes-class compile when warm, and rides the rig queue as a Shared job
(`agent-mail rig run 4090 --shared --est 30m`-class), not an exclusive lane.

## 2026-12-08 — the laya katgpt-core red ROOT-CAUSED + FIXED (`850f08e6`)

The diag-2/3 runs printed the manifest rows byte-identical to the mac
clone — because they WERE identical; the difference was WHERE the row
sits. The f6fa2989 fence fix (11-24) relocated
`katgpt-core = { workspace = true, optional = true }` INTO the
`[target.'cfg(target_os = "macos")'.dependencies]` table (the comment
block landed after `riir-infer-ane`'s), accidentally target-scoping the
optional dep: on Windows the row doesn't exist, `decision_core_census`'s
`dep:katgpt-core` dangles inert (cargo tolerates the dangling reference —
features may name target-scoped optional deps from other targets), and
the census bin E0433s. Mac compiled it because the dep exists there; the
census never ran windows-side, so the latent red shipped 14 days. The
triage chain that found it: cargo tree -i "nothing to print" + the
--target-all hint (cargo's own "this dep is target-filtered" signal) →
section-boundary read (L65/L107) → the row at L94 inside the macos table.
Fix `850f08e6`: the row moved to plain `[dependencies]` (the `workspace
= true` spelling is what the fence requires, not the section; the two
Core ML rows stay in the macos table). Mac posture still green; Cargo.lock
untouched; the fix is an ancestor of the synced 4090 tip `88b18bc9`.
**r7 (windows named-posture re-run) queued** — expected: the FIRST FULL
GREEN of the lane.

## 2026-12-08 — r6 windows named-posture verdict: the red set is ONE (the laya katgpt-core resolution)

The windows run (`db8addcd`, 12-06, 4090 exclusive, at `5d99242` post-sync)
failed with **exactly one defect class**: `riir-infer-laya` bin
`laya-decision-core-census` — `E0433: cannot find module or crate
katgpt_core` ×2 (lines 25/28: the `relevance_core` + `subspace_intervention`
imports). **The r5b 8-bin census reds are MAC-posture reds and were never
windows reds**: the class-A whole-file `not(macos)` bins compile their real
CUDA bodies on windows (the cfgs hold), class-B's not-macos modules exist
there, class-C's `SiGpuSession` re-export exists there — the i1247 probe was
the one windows-red bin of that family and `73f76bba` already fixed it.

**The surviving defect is a workspace-inherited optional dep that
activates on mac but not on windows at `--all-features`**: mac
cargo check -p riir-infer-laya --features decision_core_census --bin
laya-decision-core-census is GREEN (verified 12-08, the dep resolves and
compiles); both boxes' manifests are identical (`katgpt-core = { workspace
= true, optional = true }`, feature `dep:katgpt-core` armed by
`decision_core_census`); both Cargo.locks list katgpt-core under
riir-infer-laya; the 4090 log shows katgpt-core NEVER entered the compile
graph (no Checking katgpt-core line) while sibling katgpt-rs members
(pruners/forward) checked fine. Root cause unresolved — candidate classes:
a cargo resolver quirk for workspace-inherited optional deps under
--workspace --all-features on some platforms, or a box-state artifact.
**Diagnostic job `01a2531e-088a` (key `i1276-laya-diag`) queued 4090-side**
(cargo tree -i katgpt-core + the minimal check); boss@amo notified of the
corrected red set (`01a2531f-a604`).

## 2026-12-04 — r5b: the MAC all-features census (8 bins, three classes — RECORDED + ROUTED, not mac-fixed)

The mac-posture run (moved off the 3645m-deep 4090 queue, watch-95's call)
found the mirror-image population the mirror observation predicted — and
more. Failed bins + signatures:

- **CLASS A — whole-file `cfg(all(..., not(target_os = "macos")))` bins →**
  `E0601` empty-crate at mac all-features (rf satisfied, file empty):
  `dq614_teardown_repro` · `dq_phase_matrix` · `qwen38_pyramid_capture` ·
  `si_flag0_probe` · `dq_s3_matrix` (its cfg sits at line 75, past the doc
  header).
- **CLASS B — no-cfg bins importing not-macos-gated lib modules →**
  `E0432`/`E0433`: `qwen38_cudarc_walk` (`use qwen38_dense_cudarc`),
  `qwen38_prefix_graph_probe` (`qwen38_dense_cudarc` + `qwen38_prefix_cache`).
- **CLASS C — mixed-posture body hitting a not-macos-gated lib re-export →**
  `E0425`: `si_zero_shot_ppl_gpu` (6 `SiGpuSession` uses under
  `#[cfg(feature = "scale_invariant_attn")]` — feature-only — against the
  lib re-export gated `all(scale_invariant_attn, ternary_gemv_cuda_raw,
  not(macos))` @ lib.rs:822).

**Adjudication (repair-half lease boundary):** these 8 are CUDA/4090
measurement lanes. Unlike the i1247 probe (wgpu-adjacent, mac-verifiable),
a cfg surgery here CANNOT be verified from the mac — the cudarc bodies
only compile on the 4090 — so a mac-side repair would break active 4090
lanes blind. The issue's own law ("the 4090 owns the class end to end")
governs: this census is the 4090-side repair work item. Each surgery =
the i1247 shape (whole-file cfg → item-level on the CUDA-only items + a
mac refuse-at-runtime stub for class B, feature+os alignment for class C)
with the 4090 posture re-verified per bin AFTER the surgery. The
mac-posture run stops being the named lane's obligation at this point:
the lane's claim is the WINDOWS posture; the mac census was opportunistic
(free idle box) and its record is this section.

## 2026-12-04 — r4 caught the THIRD class: the whole-file-cfg'd BIN (fixed, uncommitted → landed this pass)

`error[E0601]: main function not found in crate i1247_driver_interaction_probe`
@ `crates/riir-infer-gpu/src/bin/i1247_driver_interaction_probe.rs` — the
bin's whole-file `#![cfg(all(target_os = "macos", feature =
"metal_tensor_gemm"))]` compiles the file to an EMPTY crate off-macOS,
and at `--all-features` the `required-features` row is satisfied so the
target BUILDS — empty bin = E0601. The Cargo comment "builds to nothing
without the feature or off macOS" described exactly this — but "builds
to nothing" is an ERROR once the lane arms the row; the protection only
held for postures that never named the feature. The bin's body is
cross-platform wgpu EXCEPT one item (`cell_h_metal_direct` —
`as_hal::<wgpu::hal::api::Metal>`, and `api::Metal` is `#[cfg(metal)]`
in the vendored hal). Fix: whole-file attr removed, the cfg moved to
item level (cell H + its call site, same condition — macOS compile and
behavior byte-identical); off-macOS the bin compiles and refuses at
runtime (no Metal adapter → loud panic at `device()`), documented in the
header. Mac postures verified: `--features production` (the bin's own
row) green, `--features production,qwen38_wgpu --bins` green. Also fixed
the lane-log lint noise: `i701_cell.rs:93` `unused_parens` (mechanical;
rulewright had no rule, manual one-liner).

**Mirror-image observation (not this lane's fix):**
`dq614_teardown_repro` is whole-file `#![cfg(all(feature, not(macos)))]`
— the same E0601 bomb at `--all-features` on a MAC (no mac lane runs
that posture, so it stays dormant). If the fleet ever runs an
all-features lane mac-side, it eats the same repair.

**Lane shape note:** the check lane will keep finding these one per run
until the whole-file-cfg'd bin census is walked — the detector is doing
its job; each red is a real posture defect the repo has carried blind.

## 2026-12-04 — r3 caught a SECOND live defect (fixed `1df9ca9e`)

The r3 run (fix `7f5fceb7` landed, baseline clean of the dist/metal edge)
found the class's SIBLING shape: not non-macOS-gated but
**feature-invisible** — `GgmlType::IQ4_XS` (Issue 1243, 2026-12-03) was
added to the enum without a `FormatSpec::of` row in `src/quant/desc_len.rs`,
whose module is `#[cfg(feature = "desc_len")]`-gated and named by NO mac
lane → E0004 non-exhaustive, visible only at `--all-features` on the 4090.
Error signature of record: `error[E0004]: non-exhaustive patterns:
GgmlType::IQ4_XS not covered` @ `src/quant/desc_len.rs:211` (enum @
`src/gguf_loader.rs:49`, variant 23). Fix `1df9ca9e`: auditable census row
(136 B / 256 w / alphabet 16 / 64 side-info bits / 128 B payload — the
self-consistency law `value_bytes·8 + side_info == block_bytes·8` holds
and the loader `block_info` agreement is test-asserted), the nibble
scanner (low-nibble-first, the `iq4xs.rs` dequant's own order), the
AUDITABLE test row, the module doc table. 17/17 desc_len unit tests green
on the MAC at `--features desc_len` — the repro/verify posture any box
can name; the Windows re-verify rides the r4 T1 job.

**Lane verdict so far: PROVEN.** Two runs, two live mac-invisible defects
found and fixed — the floor the issue demands ("the lane must prove it can
SEE the class") is exceeded without a planted canary. The build-out
(standing trigger + a planted-canary arm) stays routed to a 4090-side
session; the repair half closes when r4 greens.

## 2026-12-04 — first T1 run caught a live defect (fixed same day)

The mac-queued T1 job (`agent-mail rig run 4090 --shared`, key `i1276-t1`)
failed on the SECOND defect of exactly this class — a manifest one this
time, not typeck: `crates/riir-infer-dist/Cargo.toml` declared
`metal = { version = "0.31", optional = true }` in plain
`[dependencies]` (NOT target-scoped), so `--all-features` on Windows
pulled metal → core-graphics-types → core-foundation, whose `url.rs`
uses `libc::PATH_MAX` — E0432/E0433, Windows-MSVC-fatal, invisible to
every mac gate. The sibling rows (riir-infer-gpu's `metal_tensor_gemm`
dep leg, riir-infer-laya's `laya-riir-metal`) target-scope the same dep
carrying comments that say exactly why; dist's own `rdma_metal` feature
comment CLAIMED "macOS target-scoped by the BOUNDARY.md row" without the
manifest doing it. Fix: moved the row under
`[target.'cfg(target_os = "macos")'.dependencies]` — `dep:metal` still
resolves everywhere (the gpu pattern), inert off-macOS; `Cargo.lock`
unchanged; mac posture `cargo check -p riir-infer-dist --features
rdma_metal` green. The 4090 re-verify rides the same T1 job (key
`i1276-t1`, requeued after the gitsync lands this fix). Error signature
of record: `error[E0433]: cannot find unix in os` @ core-foundation-0.9.4
`src/filedescriptor.rs:19:14` + `error[E0432]: unresolved import
libc::PATH_MAX` @ `src/url.rs:22:28`.
