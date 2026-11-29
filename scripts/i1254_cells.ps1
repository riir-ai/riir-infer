# i1254 combined cell driver - A1 then A2 in ONE exclusive window.
# The rig queue does not preserve submission order, so the two cells run
# under one job: A1 (donor 27B capture -> llama 3B recipient -> eval),
# then A2 (donor store seeded from A1 + ternary 27B recipient -> eval).
# Each cell script is resumable and logs its own markers; the combined
# log carries both G1_OUTCOME lines (one per eval).
#
#   agent-mail rig run 4090 --exclusive --est 34h --timeout 38h \
#     --notify zed-1a84f019@4090 -- \
#     powershell -NoProfile -ExecutionPolicy Bypass -File E:/git/riir-infer/scripts/i1254_cells.ps1
#
# Session: zed-1a84f019@4090, 1795976533

$ErrorActionPreference = 'Continue'
$log = 'E:\tmp\i1254_cells_run.log'

function Log($m) {
  $line = ("{0} {1}" -f (Get-Date -Format 'MM-dd HH:mm:ss'), $m)
  Write-Output $line
  Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

Log "=== i1254 combined START (pid $PID) ==="

Log "=== DRIVER: A1 cell begin ==="
& powershell -NoProfile -ExecutionPolicy Bypass -File E:/git/riir-infer/scripts/i1254_a1_cell.ps1 2>&1 | ForEach-Object { Log "A1| $_" }
$a1 = $LASTEXITCODE
Log "=== DRIVER: A1 cell rc=$a1 ==="

Log "=== DRIVER: A2 cell begin ==="
& powershell -NoProfile -ExecutionPolicy Bypass -File E:/git/riir-infer/scripts/i1254_a2_cell.ps1 2>&1 | ForEach-Object { Log "A2| $_" }
$a2 = $LASTEXITCODE
Log "=== DRIVER: A2 cell rc=$a2 ==="

if ($a1 -ne 0 -or $a2 -ne 0) { Log "=== i1254 combined COMPLETE with failures (a1=$a1 a2=$a2) - re-run resumes ==="; exit 1 }
Log "=== i1254 combined COMPLETE - grep the log for G1_OUTCOME (two lines, one per arm) ==="
exit 0
