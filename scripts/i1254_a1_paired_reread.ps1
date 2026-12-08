# i1254 A1 paired re-read - the Bench 1308 pre-registered diagnostic
# (Bench 1298's named follow-up). Robocopy the v8 out dir (the record of
# record stays pristine), fast-forward the diag worktree to the pinned
# tip, rebuild the eval in the warm diag tree, re-run the FOUR TEST ARMS
# ONLY with --dump-items (join/grid/selection/dark/ceiling resume from
# the copied stage files), quote the PAIRED_READ + arm lines.
#
#   agent-mail rig run 4090 --shared --cores 16 --est 3h --timeout 5h -- \
#     powershell -NoProfile -ExecutionPolicy Bypass -File <wt>/scripts/i1254_a1_paired_reread.ps1
#
# Pre-registration: .benchmarks/1308_i1254_a1_paired_reread_preregistration.md (develop)
# Diag tip pin: f8963661 (the instrument the pre-registration names).
# Session: zed-79e25f86@amo (katgpt-rs-eb), 1796738211

$ErrorActionPreference = 'Continue'
$repo = 'E:/git/riir-infer'
$tgt = 'E:/tmp/i1254diagtgt'
# THE v8 GROUND (Amendment 1 of Bench 1308): the assembled a1v2 state -
# "A1v2: state assembled (donor v2 hybrid + recipient A1 llama)" per v8's
# own job log. NOT i1254_state_v2: that dir pairs the same donor (byte-
# identical rows_donor.jsonl) with the WRONG recipient capture (the
# 1254-arc Nov-30 18:58 store, baselines 0.9011/0.9252/0.8824) where v8
# ran the Nov-30 14:10 A1 capture (baselines 0.9051/0.8972/0.8651) -
# v2 read it and the pools moved 368/44/102 -> 372/47/105, failing the
# frozen pre-check (run killed for cause).
$state = 'E:/tmp/i1254_state_a1v2'
$v8out = 'E:/tmp/i1254_out_a1v2'
$diagout = 'E:/tmp/i1254_out_a1diag'
$recipient = 'E:/git/riir-train/data/Llama-3.2-3B-Base.Q8_0.gguf'
$log = 'E:/tmp/i1254_reread_run.log'
$expectedTip = 'f8963661'

function Log($m) {
  $line = ("{0} {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m)
  Write-Output $line
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

Log "=== i1254 A1 paired re-read START (pid $PID) ==="

# -- Stage 0: locate + ff the diag worktree (self-locating) ---------------
# the 4090 worktree is E:/git/wt-i1254diag (no dash, detached) - match the path
$wtLine = & git -C $repo worktree list | Select-String -Pattern 'i1254diag' | Select-Object -First 1
if ($null -eq $wtLine) { Log "FATAL: no i1254-diag worktree found via git -C $repo worktree list"; exit 2 }
$wt = ($wtLine.ToString() -split '\s+')[0].Trim()
Log "WORKTREE: $wt"
& git -C $wt fetch origin i1254-diag 2>&1 | ForEach-Object { Log "FETCH: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: fetch rc=$LASTEXITCODE"; exit 2 }
& git -C $wt checkout i1254-diag 2>&1 | ForEach-Object { Log "CHECKOUT: $_" }
& git -C $wt reset --hard origin/i1254-diag 2>&1 | ForEach-Object { Log "RESET: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: reset rc=$LASTEXITCODE"; exit 2 }
& git -C $wt merge-base --is-ancestor $expectedTip HEAD
if ($LASTEXITCODE -ne 0) { Log "FATAL: HEAD does not descend from the pinned instrument $expectedTip"; exit 3 }
$tip = (& git -C $wt rev-parse --short=8 HEAD).Trim()
Log "TIP: $tip (descends from pinned $expectedTip)"

# -- Stage 1: robocopy the v8 out dir (idempotent; dest-only files kept) --
Log "COPY: $v8out -> $diagout"
robocopy $v8out $diagout /E /NJH /NJS /NDL /NFL | Out-Null
if ($LASTEXITCODE -ge 8) { Log "FATAL: robocopy rc=$LASTEXITCODE (>=8 is failure)"; exit 4 }
Log "COPY: ok (rc $LASTEXITCODE)"

# -- Stage 2: build (warm diag tree, split from exec) ---------------------
$env:RUSTUP_TOOLCHAIN = '1.99.0-x86_64-pc-windows-msvc'
$env:CARGO_TARGET_DIR = $tgt
Log "BUILD: cargo build --release --features i1254_fit --bin i1254_eval"
& cargo build --release --manifest-path "$wt/Cargo.toml" --features i1254_fit --bin i1254_eval 2>&1 | Select-Object -Last 3 | ForEach-Object { Log "BUILD: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: build failed rc=$LASTEXITCODE"; exit 5 }
$exe = Join-Path $tgt 'release/i1254_eval.exe'
if (-not (Test-Path $exe)) { Log "FATAL: $exe missing after build"; exit 5 }
Log "BUILD: OK"

# -- Stage 3: the run (arms only re-run; dark + ceiling resume) -----------
Log "RUN: i1254_eval --dump-items start"
& $exe --recipient $recipient --state $state --out $diagout --dump-items 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE"; exit 6 }

# -- Stage 4: the summary (quote the artifacts, never re-adjudicate) ------
Log "=== SUMMARY ==="
$pr = Join-Path $diagout 'test_arms/paired_re_read.json'
if (Test-Path $pr) { Get-Content -LiteralPath $pr | ForEach-Object { Log "PAIRED: $_" } } else { Log "MISSING: paired_re_read.json" }
foreach ($a in @('transfer', 'identity', 'random_rotation', 'shuffled')) {
  $f = Join-Path $diagout "test_arms/$a.json"
  if (Test-Path $f) { Log "ARM $a : $((Get-Content -LiteralPath $f -Raw).Trim())" }
}
Log "=== i1254 A1 paired re-read DONE ==="
