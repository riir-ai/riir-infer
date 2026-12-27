# Issue 1367 CUDA leg: llama-bench on PULI_T1 1.5, puli-fork CUDA build, 4090.
# Opponent-side reference, NON-SCORING (the 1365 law). Run as an isolated rig job.
# Reuses the i1371 T1a build tree and adds only the llama-bench target; the
# server binaries that lane pinned are hashed before and after.
$ErrorActionPreference = 'Continue'
$repo  = 'D:\tmp\puli-fork'
$bin   = Join-Path $repo 'build\bin\Release'
$bench = Join-Path $bin 'llama-bench.exe'
$model = 'D:\tmp\models\Loyal-Puli-1.5-30B-PULI_T1.gguf'
$pin   = '80478e053'
$pinned = 'llama-server-impl.dll', 'llama.dll', 'ggml-cuda.dll', 'ggml-base.dll'

function Get-Pins { $pinned | ForEach-Object { (Get-FileHash (Join-Path $bin $_) -Algorithm SHA256).Hash } }

$head = git -C $repo rev-parse HEAD
Write-Output "FORK_HEAD=$head"
if (-not "$head".StartsWith($pin)) { Write-Output "PIN_MISMATCH want=$pin"; exit 2 }
if (-not (Test-Path $model)) { Write-Output 'MODEL_MISSING'; exit 3 }
$len = (Get-Item $model).Length
Write-Output "MODEL_LEN=$len"
if ($len -ne 7485182176) { Write-Output 'MODEL_LEN_MISMATCH'; exit 3 }

$before = Get-Pins
if (-not (Test-Path $bench)) {
    $log = Join-Path $repo 'build\i1367_bench_build.log'
    cmake --build (Join-Path $repo 'build') --config Release -j 4 --target llama-bench *> $log
    $rc = $LASTEXITCODE
    Write-Output "BUILD_EXIT=$rc"
    if ($rc -ne 0) { Get-Content $log -Tail 20; exit 4 }
}
$after = Get-Pins
if (Compare-Object $before $after -SyncWindow 0) { Write-Output 'WARN: server-side DLLs were relinked (tell the i1371 lane)' }
else { Write-Output 'SERVER_DLLS_UNCHANGED' }

$q = 'name,driver_version,memory.used,memory.free,utilization.gpu,power.limit,clocks.sm'
Write-Output "GPU_BEFORE $(nvidia-smi --query-gpu=$q --format=csv,noheader)"
$free = [int](nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | Select-Object -First 1)
if ($free -lt 12000) { Write-Output "VRAM_BUSY free=$free"; exit 5 }

# Two independent invocations: their spread is the cell's noise read.
foreach ($i in 1, 2) {
    Write-Output "=== RUN $i"
    & $bench -m $model -ngl 999 -p '512,2048' -n 128 -r 3 -o md 2>&1 | ForEach-Object { "$_" }
    $rc = $LASTEXITCODE
    Write-Output "BENCH_EXIT=$rc"
    if ($rc -ne 0) { exit 6 }
    Write-Output "GPU_AFTER $(nvidia-smi --query-gpu=$q --format=csv,noheader)"
}
Write-Output 'I1367_DONE'
