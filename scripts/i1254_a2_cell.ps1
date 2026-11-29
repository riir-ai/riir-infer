# i1254 A2 cell - the same-architecture reverse arm: donor = Bonsai-2.5-27B
# (ternary, the A1 donor of record), recipient = Bonsai-2-27B (ternary 2.0,
# d=5120 both sides -> the square fit). The ternary-side replace hook (the
# A2 enablement) applies the swap on the qwen35 packed-ternary path.
#
# Store plan: the donor capture is IDENTICAL to A1's (same model, facts,
# ctx), so this cell SEEDS the a2 state by copying A1's donor side
# (rows_donor.jsonl + meta_donor.json + keys/donor/) from the A1 state dir,
# verifies the row count, and falls back to a resumable donor capture only
# if the copy is short. The recipient side is captured fresh (the ternary
# recipient arm). NEVER share the A1 state dir itself: its rows_recipient
# is the LLAMA capture and would poison the ternary capture's resume skip.
#
# Everything resumable: the capture stores are append-only (each fact
# keyed, validated before skip), the eval stages are per-file. A killed
# run re-enters and resumes, never restarts (owner compute decree).
# Build split from exec (the 566-cell law): build once up front, then run
# the prebuilt binaries (the A1 job warms the same target tree; queue
# order guarantees it ran first).
#
#   agent-mail rig run --exclusive --est 18h --timeout 20h -- \
#     powershell -NoProfile -ExecutionPolicy Bypass -File E:\git\riir-infer\scripts\i1254_a2_cell.ps1
#
# Session: zed-1a84f019@4090, 1795974227

$ErrorActionPreference = 'Continue'
$wt = 'E:\git\wt-i1254'
$tgt = 'E:\tmp\i1254tgt'              # the warm build tree (A1's job warms it first)
$state = 'E:\tmp\i1254_state_a2'      # the A2 capture stores (fresh dir)
$a1state = 'E:\tmp\i1254_state'       # the A1 stores (donor side copied from here)
$out = 'E:\tmp\i1254_out_a2'
$donor = 'E:\git\riir-train\data\Ternary-Bonsai-2.5-27B-PQ2_0.gguf'
$recipient = 'E:\git\riir-train\data\Ternary-Bonsai-2-27B-PQ2_0.gguf'
$log = 'E:\tmp\i1254_a2_cell_run.log'
$expectedFacts = 1387

function Log($m) {
  $line = ("{0} {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m)
  Write-Output $line
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

New-Item -ItemType Directory -Force -Path $state, $out | Out-Null

Log "=== i1254 A2 cell START (pid $PID) ==="

# -- Stage B: build both binaries (release, split from exec) --------------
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

$capExe = Join-Path $tgt 'release\i1254_capture.exe'
$evalExe = Join-Path $tgt 'release\i1254_eval.exe'
if (-not (Test-Path $capExe)) { Log "FATAL: $capExe missing after build"; exit 2 }
if (-not (Test-Path $evalExe)) { Log "FATAL: $evalExe missing"; exit 2 }

# -- Stage 0: seed the donor side from the A1 state ------------------------
$a1rows = Join-Path $a1state 'rows_donor.jsonl'
$a1meta = Join-Path $a1state 'meta_donor.json'
$a1keys = Join-Path $a1state 'keys\donor'
if (Test-Path $a1rows) {
  Log "SEED: copying donor side from $a1state"
  Copy-Item -LiteralPath $a1rows -Destination (Join-Path $state 'rows_donor.jsonl') -Force
  if (Test-Path $a1meta) { Copy-Item -LiteralPath $a1meta -Destination (Join-Path $state 'meta_donor.json') -Force }
  if (Test-Path $a1keys) { New-Item -ItemType Directory -Force -Path (Join-Path $state 'keys') | Out-Null; Copy-Item -LiteralPath $a1keys -Destination (Join-Path $state 'keys\donor') -Recurse -Force }
  $n = (Get-Content -LiteralPath (Join-Path $state 'rows_donor.jsonl') | Measure-Object -Line).Lines
  Log "SEED: donor rows copied: $n"
} else {
  Log "SEED: no A1 donor rows found at $a1rows - the donor capture below runs fresh"
}
# Verify: every fact must have a donor row; a short store falls back to the
# resumable donor capture (each present fact is skipped after keys validation).
$donorRows = 0
if (Test-Path (Join-Path $state 'rows_donor.jsonl')) {
  $donorRows = (Get-Content -LiteralPath (Join-Path $state 'rows_donor.jsonl') | Measure-Object -Line).Lines
}
if ($donorRows -lt $expectedFacts) {
  Log "STAGE0: donor store short ($donorRows < $expectedFacts) - resumable donor capture fills the gap"
  & $capExe --side donor --donor $donor --state $state --ctx 512 2>&1 | ForEach-Object { Log "DONOR: $_" }
  if ($LASTEXITCODE -ne 0) { Log "FATAL: donor capture rc=$LASTEXITCODE (resumable - re-run)"; exit 3 }
  Log "STAGE0: donor capture DONE"
} else {
  Log "STAGE0: donor store complete ($donorRows rows) - capture skipped"
}

# -- Stage 1: recipient capture (27B ternary 2.0 CPU; resumable per fact) --
Log "STAGE1: recipient ternary capture start ($recipient)"
& $capExe --side recipient --ternary --recipient $recipient --state $state --ctx 512 2>&1 | ForEach-Object { Log "RECIP: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: recipient capture rc=$LASTEXITCODE (resumable - re-run)"; exit 3 }
Log "STAGE1: recipient capture DONE"

# -- Stage 2: eval (the qwen35 header selects the A2 arm) ------------------
Log "STAGE2: eval start"
& $evalExe --recipient $recipient --state $state --out $out 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE (resumable - re-run)"; exit 4 }
Log "STAGE2: eval DONE"

Log "=== i1254 A2 cell COMPLETE - grep the log for G1_OUTCOME ==="
exit 0
