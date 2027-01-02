# i1362 T1 - the gate/up vs lm_head wave-tail census (ncu, one exclusive window).
#
# COUNTS-ONLY instrument: the census reads launch__waves_per_multiprocessor +
# sm__warps_active + launch geometry off ncu. Wall-clock numbers from this run
# are NOT evidence (ncu replay + cache control shift timing) and must never be
# quoted as performance.
#
# ASCII-ONLY file: Windows PowerShell 5.1 reads BOM-less .ps1 as ANSI and the
# mangled multibyte breaks parsing (the 2027-01-02 first-booking lesson).
#
# Vehicle: riir-ai bench_734_t5_decode ARM 1 (forward_token_graph_argmax, the
# shipping decode) at the league posture, Ternary-Bonsai-2.5-27B-PQ2_0.
# Expected launch shapes (from source, sanity-check the report):
#   gemv_ternary_dp4a_multi_persistent  gate/up  grid 4352 (34816 rows / 8 per block, 256 threads)
#   gemv_ternary_dp4a_multi_persistent  qkv+z   (different grid - split the CSV by grid_size)
#   gemv_ternary_dp4a (single)          down    grid 832 (6656 rows)   ~1.08 waves
#   gemv_ternary_dp4a (single)          lm_head grid 31040 (248320 rows) ~40.4 waves
# 4090: 128 SMs, 6 blocks/SM at 256 threads -> 768 blocks per full wave.
#
# Exit codes: 0 census collected, 2 environment refusal (ncu missing, model
# missing, binary missing, build failed, metric set refused, counter
# permission denied) - never a silent green.

$ErrorActionPreference = "Continue"

$Stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$OutDir = "F:/tgt-1362/census_$Stamp"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$Log = Join-Path $OutDir "census_log.txt"

function Log([string]$msg) {
    $line = "[i1362] $msg"
    Write-Host $line
    Add-Content -Path $Log -Value $line
}

function Die2([string]$why) {
    Log "REFUSAL (exit 2): $why"
    exit 2
}

# ---- locate the model --------------------------------------------------------
$Model = "E:/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf"
if (-not (Test-Path $Model)) {
    Die2 "league model missing: $Model"
}
Log "model: $Model"

# ---- locate ncu --------------------------------------------------------------
$ncu = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Compute*" -Recurse -Filter "ncu.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $ncu) {
    $ncu = Get-Command ncu.exe -ErrorAction SilentlyContinue
}
if (-not $ncu) {
    Die2 "ncu.exe not found under Nsight Compute* nor on PATH - install Nsight Compute or file back"
}
$NcuExe = $ncu.FullName
Log "ncu: $NcuExe"

# ---- build the census driver -------------------------------------------------
$RiirInfer = "E:/git/riir-infer"
$DriverSrc = Join-Path $RiirInfer "crates/riir-infer-gpu/examples/i1362_census_decode.rs"
if (-not (Test-Path $DriverSrc)) {
    Die2 "census driver missing: $DriverSrc"
}
$Tgt = "F:/tgt-1362"
$Env:CARGO_TARGET_DIR = $Tgt
Log "building i1362_census_decode (release, cudarc league decode posture) ..."
$buildOut = Join-Path $OutDir "build.txt"
# PS 5.1 NativeCommandError trap: under ErrorActionPreference=Stop, cargo's
# stderr progress lines terminate the script when stderr is redirected. Drop
# to Continue for the native calls and re-check $LASTEXITCODE explicitly.
$ErrorActionPreference = "Continue"
Push-Location $RiirInfer
& cargo build -p riir-infer-gpu --release --example i1362_census_decode --features ternary_gemv_cuda_raw,ternary_gemm_batched,cuda_graphs_forward,riir-infer-core/bonsai2_hadamard 2>&1 | Tee-Object -FilePath $buildOut | Select-Object -Last 3
$buildRc = $LASTEXITCODE
Pop-Location
if ($buildRc -ne 0) {
    Die2 "driver build failed (rc=$buildRc) - see $buildOut"
}

$exe = Get-ChildItem (Join-Path $Tgt "release/examples") -Filter "i1362_census_decode.exe" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $exe) {
    Die2 "bench exe not found under $Tgt/release/deps/"
}
$ExePath = $exe.FullName
$mb = [math]::Round($exe.Length / 1048576, 1)
Log "bench exe: $ExePath ($mb MB)"

# ---- box state (the disclosure law - beside the numbers, not IN them) --------
Log "PROVENANCE: nvidia-smi at census start:"
$smi = & nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,clocks.sm,clocks.mem --format=csv,noheader,nounits 2>&1
foreach ($row in $smi) { Log "  $row" }
# GPU-memory pre-flight: the league weights need ~7.3 GB resident (the T5.1
# feasibility table) plus KV/scratch; a co-tenant holding VRAM is an OOM at
# load, not a census. Refuse BEFORE building/loading.
$memUsed = 0
if ($smi -match "^\s*") { $cols = ($smi | Select-Object -First 1) -split "," ; $memUsed = [int]($cols[2].Trim()) }
if ($memUsed -gt 4096) {
    Die2 "GPU memory co-tenant: $memUsed MiB used at census start (the league load needs ~8+ GB free) - book the window when the card is clear"
}

# ---- the census --------------------------------------------------------------
$MetricsPrimary = "launch__waves_per_multiprocessor,launch__grid_size,launch__block_size,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum"
$MetricsMinimal = "launch__waves_per_multiprocessor,launch__grid_size,launch__block_size,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum"

# Launch arithmetic (from source): 8 warmup tokens then scored rounds; each
# token launches per layer qkv+z multi + gate/up multi (128 multi_persistent)
# + down single + at the tail lm_head single (65 single). Skip 8 tokens' worth
# of filtered launches, then profile about 1.5 tokens (each layer shape recurs).
$KernelRegex = "regex:gemv_ternary_dp4a_multi_persistent|gemv_ternary_dp4a"
$Skip = 1600
$Count = 300

$Env:BONSAI_GGUF = $Model
# The census driver carries NO exclusivity gate (this binary IS the profiled
# app, inside the rig's exclusive window; the launch shapes are static, no
# timing quoted). B734_* harness knobs do not apply.

# The census driver takes NO args (env-driven); no harness flags.
$benchArgs = @()

function Invoke-Census {
    param([string]$tag, [string]$metrics, [string[]]$extra)
    $runCsv = Join-Path $OutDir "i1362_ncu_$tag.csv"
    $runLog = Join-Path $OutDir "ncu_$tag.log"
    Log "ncu pass '$tag': profiling $Count launches, skipping $Skip"
    Log "  metrics: $metrics"
    $ncuArgs = @("--metrics", $metrics) + $extra + @(
        "--kernel-name", $KernelRegex,
        "--launch-skip", "$Skip",
        "--launch-count", "$Count",
        "--clock-control", "none",
        "--cache-control", "none",
        "--target-processes", "all",
        "--csv",
        "--log-file", $runCsv,
        $ExePath) + $benchArgs
    & $NcuExe @ncuArgs 2>&1 | Tee-Object -FilePath $runLog | Select-Object -Last 5 | ForEach-Object { Log "  ncu: $_" }
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        Log "ncu pass '$tag' rc=$rc"
        # ncu's own ==ERROR== text lands in the CSV log-file, not on the
        # console (r12: the console showed only the app's stdout) - scan BOTH.
        $denied = $false
        foreach ($f in @($runLog, $runCsv)) {
            if (Test-Path $f) {
                if (Select-String -Path $f -Pattern "ERR_NVGPUCTRPERM","does not have permission","insufficient permissions" -Quiet -ErrorAction SilentlyContinue) { $denied = $true }
            }
        }
        if ($denied) {
            Die2 "ncu denied GPU performance counters (ERR_NVGPUCTRPERM) - Windows gates the counters to elevated users by default; enable NVIDIA Control Panel > Developer > 'Allow access to the GPU performance counter to all users' (or run ncu elevated) - a one-time machine setting, then re-book the census"
        }
        return $rc
    }
    if (-not (Test-Path $runCsv)) {
        Log "ncu pass '$tag' produced no CSV (graphs may be invisible on this ncu without graph-node profiling)"
        return 1
    }
    $lineCount = (Get-Content $runCsv | Measure-Object -Line).Lines
    Log "ncu pass '$tag' OK: $lineCount CSV lines"
    return 0
}

$rc1 = Invoke-Census -tag "primary" -metrics $MetricsPrimary -extra @()
$csvFile = $null
if ($rc1 -eq 0) {
    $candidate = Join-Path $OutDir "i1362_ncu_primary.csv"
    if (Test-Path $candidate) { $csvFile = $candidate }
}
if (-not $csvFile) {
    Log "primary pass failed (rc=$rc1) - retrying minimal set without --graph-profiling"
    $rc2 = Invoke-Census -tag "minimal" -metrics $MetricsMinimal -extra @()
    if ($rc2 -ne 0) {
        Die2 "both ncu passes failed (primary rc=$rc1, minimal rc=$rc2) - see $OutDir"
    }
    $candidate = Join-Path $OutDir "i1362_ncu_minimal.csv"
    if (Test-Path $candidate) { $csvFile = $candidate }
}
if (-not $csvFile) {
    Die2 "no ncu CSV landed in either pass"
}

# ---- the read: split shapes, print the census table ---------------------------
Log "reading $csvFile"
# Keep only quoted CSV lines (ncu may banner the file head); write the clean
# file only when at least one data row survived.
$csvLines = Get-Content $csvFile | Where-Object { $_.StartsWith('"') }
if (-not $csvLines -or $csvLines.Count -lt 2) {
    Die2 "ncu CSV has no quoted data rows (raw: $((Get-Content $csvFile | Measure-Object -Line).Lines) lines) - graphs likely invisible or kernel filter matched nothing; census refused"
}
$tmpCsv = Join-Path $OutDir "i1362_clean.csv"
$csvLines | Set-Content $tmpCsv
$rows = Import-Csv $tmpCsv
if ($rows.Count -eq 0) {
    Die2 "ncu CSV has no data rows - graphs likely invisible or kernel filter matched nothing; census refused"
}
Log "profiled launches: $($rows.Count)"

$cols = $rows[0].PSObject.Properties.Name
function Col([string]$like) { ($cols | Where-Object { $_ -like "*$like*" } | Select-Object -First 1) }
$kernelCol = Col "Kernel Name"
$waveCol = Col "waves_per_multiprocessor"
$gridCol = Col "Grid Size"
$blockCol = Col "Block Size"
$actCol = Col "warps_active"
if (-not $kernelCol -or -not $waveCol) {
    Die2 "CSV columns unrecognizable; present: $($cols -join ' | ')"
}

$summary = Join-Path $OutDir "census_summary.txt"
"SUPER-SUMMARY (counts only - no wall numbers):" | Set-Content $summary
$shapes = $rows | Group-Object { "$($_.$kernelCol) | grid=$($_.$gridCol) block=$($_.$blockCol)" }
foreach ($g in ($shapes | Sort-Object Count -Descending)) {
    $waves = $g.Group | ForEach-Object { [double]($_.$waveCol) } | Measure-Object -Average -Minimum -Maximum
    $extraTxt = ""
    if ($actCol) {
        $act = $g.Group | ForEach-Object { [double]($_.$actCol) } | Measure-Object -Average
        $extraTxt = "  warps_active avg={0:N1}%" -f $act.Average
    }
    $line = "{0}  n={1}  waves avg={2:N3} min={3:N3} max={4:N3}{5}" -f $g.Name, $g.Count, $waves.Average, $waves.Minimum, $waves.Maximum, $extraTxt
    $line | Tee-Object -FilePath $summary -Append | Write-Host
}
Log "census CSVs + summary in $OutDir"
Log "DONE (exit 0) - the GO/NO-GO read compares gate/up waves vs lm_head waves and the warps_active fill"
exit 0
