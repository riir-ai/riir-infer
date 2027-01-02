# i1353 T-A.1 gate driver - the synth Bonsai-2 pruned-prefill G1 on the 4090.
# ASCII-only (the BOM-less .ps1 lesson); one line per step, loud exit codes.
$ErrorActionPreference = "Continue"
Set-Location E:\git\riir-infer
$Env:CARGO_TARGET_DIR = "F:\tgt-p622t54"
$Env:RUST_BACKTRACE = "1"
Write-Host "[t54] building + running plan622_ternary_cuda_pruned (release, gated posture)"
cargo test -p riir-infer-gpu --release --features tokengate_ternary_cuda,ternary_deltanet_chunked_prefill,ternary_attention_batched_prefill --test plan622_ternary_cuda_pruned -- --nocapture
$rc = $LASTEXITCODE
Write-Host "[t54] cargo test rc=$rc"
exit $rc
