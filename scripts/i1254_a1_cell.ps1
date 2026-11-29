# i1254 A1 cell - donor capture (27B CPU ternary) -> recipient capture (3B
# CPU llama) -> eval bin (fits + val selection + test arms + G1 verdict).
# Issue 1254 rig lane. Everything resumable: the capture stores are
# append-only (each fact keyed), the eval stages are per-file. A killed
# run re-enters and resumes, never restarts (owner compute decree).
# Build split from exec (the 566-cell law): build once up front, then run
# the prebuilt binaries; a transient compile-child failure kills the
# BUILD stage only - re-run the script and it resumes at the exec stages.
#
#   agent-mail rig run --exclusive --est 20h --timeout 22h -- \
#     powershell -NoProfile -ExecutionPolicy Bypass -File E:\git\riir-infer\scripts\i1254_a1_cell.ps1
#
# Session: zed-1a84f019@4090, 1795934655

$ErrorActionPreference = 'Continue'
$wt = 'E:\git\wt-i1254'
$tgt = 'E:\tmp\i1254tgt'          # the warm build tree (hard-link noise on exFAT is cosmetic)
$state = 'E:\tmp\i1254_state'     # the capture stores (per-fact resumable)
$out = 'E:\tmp\i1254_out'         # the eval stage files + report
$donor = 'E:\git\riir-train\data\Ternary-Bonsai-2.5-27B-PQ2_0.gguf'
$recipient = 'E:\git\riir-train\data\Llama-3.2-3B-Base.Q8_0.gguf'
$log = 'E:\tmp\i1254_cell_run.log'

function Log($m) {
  $line = ("{0} {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m)
  Write-Output $line
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

New-Item -ItemType Directory -Force -Path $state, $out | Out-Null

Log "=== i1254 A1 cell START (pid $PID) ==="

# -- Stage B: build both binaries (release, split from exec) --------------
# Donor capture needs the ternary feature; eval needs i1254_fit. One
# feature set covers both.
# Toolchain pinned via env: rustup resolves rust-toolchain.toml from the
# process CWD, never from --manifest-path - the runner's spawn cwd has no
# toolchain-file ancestor, so the default (1.93.0 stable) ran and failed
# the workspace's 1.99.0 MSRV pins (fc7e0278 run #1, rc=101). The env
# override is cwd-independent.
$env:RUSTUP_TOOLCHAIN = '1.99.0-x86_64-pc-windows-msvc'
$env:CARGO_TARGET_DIR = $tgt
Log "BUILD: cargo build --release --features i1254_fit,deltanet_ternary_inference (i1254_capture + i1254_eval)"
& cargo build --release --manifest-path "$wt\Cargo.toml" --features i1254_fit,deltanet_ternary_inference,bonsai2_hadamard --bin i1254_capture --bin i1254_eval 2>&1 | Select-Object -Last 5 | ForEach-Object { Log "BUILD: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: build failed rc=$LASTEXITCODE (re-run the script - the stores resume)"; exit 2 }
Log "BUILD: OK"

# -- Stage 1: donor capture (27B ternary CPU; resumable per fact) ---------
$capExe = Join-Path $tgt 'release\i1254_capture.exe'
if (-not (Test-Path $capExe)) { Log "FATAL: $capExe missing after build"; exit 2 }
Log "STAGE1: donor capture start"
& $capExe --side donor --donor $donor --state $state --ctx 512 2>&1 | ForEach-Object { Log "DONOR: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: donor capture rc=$LASTEXITCODE (resumable - re-run)"; exit 3 }
Log "STAGE1: donor capture DONE"

# -- Stage 2: recipient capture (3B llama CPU; resumable per fact) --------
Log "STAGE2: recipient capture start"
& $capExe --side recipient --recipient $recipient --state $state --ctx 512 2>&1 | ForEach-Object { Log "RECIP: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: recipient capture rc=$LASTEXITCODE (resumable - re-run)"; exit 3 }
Log "STAGE2: recipient capture DONE"

# -- Stage 3: eval (fits + val selection + test arms + G1) ----------------
$evalExe = Join-Path $tgt 'release\i1254_eval.exe'
if (-not (Test-Path $evalExe)) { Log "FATAL: $evalExe missing"; exit 2 }
Log "STAGE3: eval start"
& $evalExe --recipient $recipient --state $state --out $out 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE (resumable - re-run)"; exit 4 }
Log "STAGE3: eval DONE"

Log "=== i1254 A1 cell COMPLETE - grep the log for G1_OUTCOME ==="
exit 0
