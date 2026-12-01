# i1259 re-capture driver v2 (R1+R2 of the pre-registration, commit 6c91353),
# A2 posture: copy the unchanged A2 recipient store (Bonsai-2-27B, protocol
# never changed) into the v2 state dir, donor re-capture at the HYBRID
# posture verbatim, then the A2 eval (same-arch - no band issue; the
# qwen35 header selects the A2 arm). The A1 re-eval rides the band-cart
# fix lane separately (cross-arch), pre-registered in the issue.
# Session: zed-16f9afad@4090, epoch 1796036000
$ErrorActionPreference = 'Continue'
$a2state = 'E:\tmp\i1254_state_a2'   # run #4's A2 stores (Bonsai-2 recipient complete)
$v2 = 'E:\tmp\i1254_state_v2'        # the re-capture state dir (fresh)
$exe = 'E:\tmp\i1259_diag_tgt\release\i1254_capture.exe'
$donor = 'E:\git\riir-train\data\Ternary-Bonsai-2.5-27B-PQ2_0.gguf'
$a2recipient = 'E:\git\riir-train\data\Ternary-Bonsai-2-27B-PQ2_0.gguf'
$out = 'E:\tmp\i1254_out_v2'

function Log($m) { Write-Output $m }

New-Item -ItemType Directory -Force -Path $v2, $out | Out-Null

# R1a: the A2 recipient store copies in UNCHANGED.
Copy-Item -LiteralPath (Join-Path $a2state 'rows_recipient.jsonl') -Destination (Join-Path $v2 'rows_recipient.jsonl') -Force
Copy-Item -LiteralPath (Join-Path $a2state 'meta_recipient.json') -Destination (Join-Path $v2 'meta_recipient.json') -Force
if (Test-Path (Join-Path $a2state 'keys\recipient')) {
  New-Item -ItemType Directory -Force -Path (Join-Path $v2 'keys') | Out-Null
  Copy-Item -LiteralPath (Join-Path $a2state 'keys\recipient') -Destination (Join-Path $v2 'keys\recipient') -Recurse -Force
}
Log "R1a: A2 recipient store copied"

# R1b: donor re-capture at the HYBRID posture verbatim (full corpus, no limit).
Log "R1b: donor re-capture start"
& $exe --side donor --state $v2 --donor $donor --ctx 512 --few-shot 5 --few-shot-rels co,an,cs,ct,lg,pm,sa --eos-suppress-window 6 --dump-continuations E:\tmp\i1254_diag_cont_v2.jsonl 2>&1 | ForEach-Object { Log "DONOR: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: donor re-capture rc=$LASTEXITCODE"; exit 3 }
Log "R1b: donor re-capture DONE"

# R2: the A2 eval on the v2 dir (the pre-registered gates verbatim).
Log "R2: eval start"
$eval = 'E:\tmp\i1254tgt\release\i1254_eval.exe'
if (-not (Test-Path $eval)) { Log "FATAL: eval bin missing at $eval"; exit 5 }
& $eval --recipient $a2recipient --state $v2 --out $out 2>&1 | ForEach-Object { Log "EVAL: $_" }
if ($LASTEXITCODE -ne 0) { Log "FATAL: eval rc=$LASTEXITCODE"; exit 4 }
Log "R2: eval DONE"
Log "=== i1259 A2 re-capture cell COMPLETE - grep the log for G1_OUTCOME ==="
exit 0
