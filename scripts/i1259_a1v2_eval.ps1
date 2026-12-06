# i1259 A1v2 - the cross-arch re-eval at the HYBRID posture (the pre-registered
# recipe, claim note zed-39c1a0c6 12-03, executed by zed-3054d07a@amo 12-05):
# (1) fresh state dir E:\tmp\i1254_state_a1v2 = donor side FROM E:\tmp\i1254_state_v2
#     (rows_donor + meta_donor + keys/donor, the hybrid store) + recipient side FROM
#     E:\tmp\i1254_state (rows_recipient + meta_recipient + keys/recipient, the llama
#     3B capture) - copy-only seed, no state dir shared with any capture;
# (2) eval bin at diag tip 10732474929a (the 6a5b378 band-cart join fix MERGED into
#     i1254-diag — the v5 booking proved a1f145a6 did NOT contain it: the eval ran and
#     FATALed the band-mismatch bail 6a5b378 had removed; merge 10732474929a composes
#     part 1 (the join fix) with the diag branch's slot fixes 9a78754/0d83fa2/a1f145a6
#     (part 2), built
#     --features i1254_fit,deltanet_ternary_inference,bonsai2_hadamard;
# (3) i1254_eval --recipient Llama-3.2-3B-Base.Q8_0.gguf --state a1v2 --out
#     E:\tmp\i1254_out_a1v2 - mode auto-selects A1 from the llama header; NO
#     --skip-dark (hour-class CPU leg).
$ErrorActionPreference = 'Continue'
$R = 'E:\git\riir-infer'
$v2 = 'E:\tmp\i1254_state_v2'
$a1 = 'E:\tmp\i1254_state'
$a1v2 = 'E:\tmp\i1254_state_a1v2'
$out = 'E:\tmp\i1254_out_a1v2'
$recipient = 'E:\git\riir-train\data\Llama-3.2-3B-Base.Q8_0.gguf'
$diag = 'E:\tmp\i1259_diag_a1v2'

function Log($m) { Write-Output $m }

# --- sync the infer clone (the recipe's eval tip a1f145a6 rides origin/i1254-diag)
git -C $R fetch origin 2>&1 | Out-Null
git -C $R pull --ff-only origin develop 2>&1 | Add-Content "$out.log"
if ($LASTEXITCODE -ne 0) { Log "PULL-FAIL riir-infer develop"; exit 2 }

# --- (1) the copy-only seed
if (-not (Test-Path $v2)) { Log "FATAL: donor store missing: $v2"; exit 5 }
if (-not (Test-Path $a1)) { Log "FATAL: A1 recipient store missing: $a1"; exit 5 }
New-Item -ItemType Directory -Force -Path $a1v2, (Join-Path $a1v2 'keys'), $out | Out-Null
Copy-Item -LiteralPath (Join-Path $v2 'rows_donor.jsonl') -Destination (Join-Path $a1v2 'rows_donor.jsonl') -Force
Copy-Item -LiteralPath (Join-Path $v2 'meta_donor.json') -Destination (Join-Path $a1v2 'meta_donor.json') -Force
Copy-Item -LiteralPath (Join-Path $a1 'rows_recipient.jsonl') -Destination (Join-Path $a1v2 'rows_recipient.jsonl') -Force
Copy-Item -LiteralPath (Join-Path $a1 'meta_recipient.json') -Destination (Join-Path $a1v2 'meta_recipient.json') -Force
if (Test-Path (Join-Path $v2 'keys\donor')) {
  Copy-Item -LiteralPath (Join-Path $v2 'keys\donor') -Destination (Join-Path $a1v2 'keys\donor') -Recurse -Force
}
if (Test-Path (Join-Path $a1 'keys\recipient')) {
  Copy-Item -LiteralPath (Join-Path $a1 'keys\recipient') -Destination (Join-Path $a1v2 'keys\recipient') -Recurse -Force
}
Log "A1v2: state assembled (donor v2 hybrid + recipient A1 llama)"

# --- (2) the eval bin at diag tip a1f145a6
# The worktree MUST sit BESIDE the sibling repos (E:\git\wt-i1259_a1v2, not E:\tmp\):
# the diag branch's manifest resolves katgpt-core via ../katgpt-rs relative to the
# worktree — under E:\tmp that is E:\tmp\katgpt-rs (missing) and cargo dies rc=101
# with the error on stderr (which PS 5.1's 2>&1|Select-Object pipeline swallowed).
# Proven on amo 2026-12-06: /tmp-placed worktree = manifest-load failure; sibling-
# beside worktree = build PASS, i1254_eval produced. (The T0 compile-gate lane used
# the same shape — its worktree resolved siblings.)
$diagWt = 'E:\git\wt-i1259_a1v2'
if (-not (Test-Path $R)) { Log "FATAL: infer clone missing"; exit 5 }
git -C $R worktree remove --force $diagWt 2>$null
git -C $R worktree add $diagWt a790d470bdae 2>&1 | Log
if (-not (Test-Path $diagWt)) { Log "FATAL: diag worktree failed"; exit 6 }
New-Item -ItemType Directory -Force -Path $diag | Out-Null
Set-Location $diagWt
# i1254_eval is a BIN of the root package (src/bin/i1254_eval.rs,
# required-features i1254_fit); the a1_cell feature set per the claim note.
# CARGO_TARGET_DIR EXPLICIT — the first booking's FATAL was the missing-env class:
# the build put the bin in the worktree's own target\ while the check read $diag (the
# v4-booking pitfall, same class, driver-side this time).
$env:CARGO_TARGET_DIR = $diag
cargo build --release --features i1254_fit,deltanet_ternary_inference,bonsai2_hadamard --bin i1254_eval 2>&1 | Select-Object -Last 2 | Log
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval build rc=$LASTEXITCODE"; exit 7 }
$eval = Join-Path $diag 'release\i1254_eval.exe'
if (-not (Test-Path $eval)) { Log "FATAL: eval bin missing after build"; exit 7 }

# --- (3) the eval (hour-class CPU leg; NO --skip-dark)
Log "A1v2: eval start"
& $eval --recipient $recipient --state $a1v2 --out $out 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE"; exit 8 }
Log "=== i1259 A1v2 COMPLETE - grep the log for G1_OUTCOME + pool lines ==="
git -C $R worktree remove --force $diagWt 2>$null
exit 0
