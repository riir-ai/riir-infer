# i1259 R2 eval re-run (the FitMeta slot fix, 9a78754) - the donor re-capture
# (R1) is complete in E:/tmp/i1254_state_v2 (1387 rows at the hybrid posture);
# this runs ONLY the eval on the v2 dir with the FIXED binary, resuming the
# crashed run's per-combo val artifacts. Session: zed-16f9afad@4090, epoch 1796040500
$ErrorActionPreference = 'Continue'
$v2 = 'E:\tmp\i1254_state_v2'
$a2recipient = 'E:\git\riir-train\data\Ternary-Bonsai-2-27B-PQ2_0.gguf'
$out = 'E:\tmp\i1254_out_v2'
$eval = 'E:\tmp\i1259_diag_tgt\release\i1254_eval.exe'

function Log($m) { Write-Output $m }
Log "R2v2: eval start (FitMeta slot fix)"
& $eval --recipient $a2recipient --state $v2 --out $out 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE"; exit 4 }
Log "R2v2: eval DONE"
Log "=== i1259 A2 eval COMPLETE - grep the log for G1_OUTCOME ==="
exit 0
