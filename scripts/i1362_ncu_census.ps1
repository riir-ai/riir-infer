# i1362 T1 — the gate/up vs lm_head wave-tail census (ncu, one exclusive window).
#
# Counts-only instrument: the census reads launch__waves_per_multiprocessor +
# sm__warps_active + launch geometry off ncu. Wall-clock numbers from this run
# are NOT evidence (ncu replay + cache control shift timing) and must never be
# quoted as performance.
#
# Vehicle: riir-ai bench_734_t5_decode ARM 1 (forward_token_graph_argmax, the
# shipping decode) at the league posture, Ternary-Bonsai-2.5-27B-PQ2_0.
# Expected launch shapes (from source, to sanity-check the report):
#   gemv_ternary_dp4a_multi_persistent  gate/up  grid 4352 (34816 rows / 8 per block, 256 threads)
#   gemv_ternary_dp4a_multi_persistent  qkv+z   (different grid — split the CSV by grid_size)
#   gemv_ternary_dp4a (single)          down    grid 832 (6656 rows)   ~1.08 waves
#   gemv_ternary_dp4a (single)          lm_head grid 31040 (248320 rows) ~40.4 waves
# 4090: 128 SMs, 6 blocks/SM at 256 threads -> 768 blocks per full wave.
#
# Exit codes: 0 census collected · 2 environment refusal (ncu missing, model
# missing, binary missing, build failed, metric set refused) — never a silent
# green. A driver-permission failure (ERR_NVGPUCTRPERM class) is a loud 2.

$ErrorActionPreference = "Stop"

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

# ── locate the model ─────────────────────────────────────────────────────────
$Model = "E:/git/riir-train/data/Ternary-Bonsai-2.5-27B-PQ2_0.gguf"
if (-not (Test-Path $Model)) {
    Die2 "league model missing: $Model (BONSAI_GGUF would override, but the census wants the league file)"
}
Log "model: $Model"

# ── locate ncu ───────────────────────────────────────────────────────────────
$ncu = Get-ChildItem "C:\Program Files\NVIDIA Corporation\Nsight Compute*\ncu.exe" -ErrorAction SilentlyContinue |
    Sort-Object FullName -Descending | Select-Object -First 1
if (-not $ncu) {
    $ncu = Get-Command ncu.exe -ErrorAction SilentlyContinue
}
if (-not $ncu) {
    Die2 "ncu.exe not found under 'C:\Program Files\NVIDIA Corporation\Nsight Compute*' nor on PATH — install Nsight Compute or file back (the census cannot run without it)"
}
$NcuExe = $ncu.FullName
Log "ncu: $NcuExe"

# ── build the bench binary ───────────────────────────────────────────────────
$RiirAi = "E:/git/riir-ai"
if (-not (Test-Path "$RiirAi/crates/riir-gpu/tests/bench_734_t5_decode.rs")) {
    Die2 "bench source missing: $RiirAi/crates/riir-gpu/tests/bench_734_t5_decode.rs"
}
$Tgt = "F:/tgt-1362"
$Env:CARGO_TARGET_DIR = $Tgt
Log "building bench_734_t5_decode (release, bonsai2_hadamard,cuda_graphs_forward) ..."
$buildOut = Join-Path $OutDir "build.txt"
Push-Location $RiirAi
& cargo test -p riir-gpu --release --features bonsai2_hadamard,cuda_graphs_forward `
    --test bench_734_t5_decode --no-run 2>&1 | Tee-Object -FilePath $buildOut
$buildRc = $LASTEXITCODE
Pop-Location
if ($buildRc -ne 0) {
    Die2 "bench build failed (rc=$buildRc) — see $buildOut"
}

# newest matching test exe in the target dir
$exe = Get-ChildItem "$Tgt/release/deps/bench_734_t5_decode-*.exe" -ErrorAction SilentlyContinue |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1
if (-not $exe) {
    Die2 "bench exe not found under $Tgt/release/deps/"
}
$ExePath = $exe.FullName
Log "bench exe: $ExePath ($([math]::Round($exe.Length/1MB,1)) MB)"

# ── box state (the disclosure law — beside the numbers, not IN them) ─────────
Log "PROVENANCE: nvidia-smi at census start:"
& nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,clocks.sm,clocks.mem --format=csv 2>&1 | ForEach-Object { Log "  $_" }

# ── the census ───────────────────────────────────────────────────────────────
# Metric sets: primary + a minimal fallback for older ncu versions that refuse
# a name. Wave shape is the load-bearing metric; the rest is context.
$MetricsPrimary = "launch__waves_per_multiprocessor,launch__grid_size,launch__block_size,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.sum"
$MetricsMinimal = "launch__waves_per_multiprocessor,launch__grid_size,launch__block_size,sm__warps_active.avg.pct_of_peak_sustained_active,gpu__time_duration.sum"

# Launch arithmetic (from source): 8 warmup tokens then scored rounds; each
# token launches per layer qkv+z multi + gate/up multi (128 multi_persistent)
# + down single + at the tail lm_head single (65 single). Skip 8 tokens' worth
# of filtered launches, then profile ~1.5 tokens (each layer shape recurs).
$KernelRegex = "regex:gemv_ternary_dp4a_multi_persistent|gemv_ternary_dp4a"
$Skip = 1600
$Count = 300

$Csv = Join-Path $OutDir "i1362_ncu.csv"

$common = @(
    "--kernel-name", $KernelRegex,
    "--launch-skip", "$Skip",
    "--launch-count", "$Count",
    "--clock-control", "none",
    "--cache-control", "none",
    "--target-processes", "all",
    "--csv",
    "--log-file", $Csv
)

# B734_ROUNDS=1 + WARM_SECONDS=0 keeps the filtered stream short; the census
# needs shape samples, not scored rounds.
$Env:BONSAI_GGUF = $Model
$Env:B734_ROUNDS = "1"
$Env:B734_WARM_SECONDS = "0"

$benchArgs = @("--ignored", "--nocapture", "--test-threads=1")
$benchCmd = "$ExePath $($benchArgs -join ' ')"

function Invoke-Census([string[]]$metrics, [string[]]$extra, [string]$tag) {
    $runCsv = Join-Path $OutDir "i1362_ncu_$tag.csv"
    $runLog = Join-Path $OutDir "ncu_$tag.log"
    $args = @("--metrics", ($metrics -join ",")) + $extra + $common + @("--log-file", $runCsv)
    Log "ncu pass '$tag': profiling $Count launches, skipping $Skip (metrics: $($metrics -join ','))"
    $ncuArgs = @("profile") + $args + @($ExePath) + $benchArgs
    & $NcuExe @ncuArgs 2>&1 | Tee-Object -FilePath $runLog | Select-Object -Last 5 | ForEach-Object { Log "  ncu: $_" }
    $rc = $LASTEXITCODE
    if ($rc -ne 0) {
        Log "ncu pass '$tag' rc=$rc"
        if (Select-String -Path $runLog -Pattern "ERR_NVGPUCTRPERM|The user does not have permission|insufficient permissions" -Quiet -ErrorAction SilentlyContinue) {
            Die2 "ncu denied GPU performance counters (ERR_NVGPUCTRPERM class) — Windows needs admin/'DisablePerformanceCounters' fix or ncu run elevated; census refused, not green"
        }
        return $rc
    }
    if (-not (Test-Path $runCsv)) {
        Log "ncu pass '$tag' produced no CSV (graphs may be invisible on this ncu without --graph-profiling node)"
        return 1
    }
    $rows = (Get-Content $runCsv | Measure-Object -Line).Lines
    Log "ncu pass '$tag' OK: $rows CSV lines -> $runCsv"
    return 0
}

# Pass 1: graph-node profiling + primary metrics.
$rc1 = Invoke-Census $MetricsPrimary.Split(",") @("--graph-profiling", "node") "primary"
if ($rc1 -ne 0) {
    # Retry without the graph flag (old ncu) with the minimal metric set.
    Log "primary pass failed (rc=$rc1) — retrying minimal set without --graph-profiling"
    $rc2 = Invoke-Census $MetricsMinimal.Split(",") @() "minimal"
    if ($rc2 -ne 0) {
        Die2 "both ncu passes failed (primary rc=$rc1, minimal rc=$rc2) — see $OutDir"
    }
}

# ── the read: split shapes, print the census table ──────────────────────────
$csvFile = if (Test-Path (Join-Path $OutDir "i1362_ncu_primary.csv")) { Join-Path $OutDir "i1362_ncu_primary.csv" } else { Join-Path $OutDir "i1362_ncu_minimal.csv" }
Log "reading $csvFile"
$rows = Import-Csv $csvFile
if ($rows.Count -eq 0) {
    Die2 "ncu CSV has no data rows — graphs likely invisible (no --graph-profiling support) or kernel filter matched nothing; census refused"
}
Log "profiled launches: $($rows.Count)"

# ncu CSV columns vary by version; find the wave + kernel columns robustly.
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

$shapes = $rows | Group-Object { "$($_.$kernelCol) | grid=$($_.$gridCol) block=$($_.$blockCol)" }
$summary = Join-Path $OutDir "census_summary.txt"
"SUPER-SUMMARY (counts only — no wall numbers):" | Set-Content $summary
foreach ($g in ($shapes | Sort-Object Count -Descending)) {
    $waves = $g.Group | ForEach-Object { [double]($_.$waveCol) } | Measure-Object -Average -Minimum -Maximum
    $act = if ($actCol) { $g.Group | ForEach-Object { [double]($_.$actCol) } | Measure-Object -Average } else { $null }
    $line = "{0}  n={1}  waves avg={2:N3} min={3:N3} max={4:N3}{5}" -f `
        $g.Name, $g.Count, $waves.Average, $waves.Minimum, $waves.Maximum,
        $(if ($act) { "  warps_active avg={0:N1}%" -f $act.Average } else { "" })
    $line | Tee-Object -FilePath $summary -Append | ForEach-Object { Log $_ }
}
Log "census CSVs + summary in $OutDir"
Log "DONE (exit 0) — the GO/NO-GO read compares gate/up waves vs lm_head waves and the warps_active fill"
exit 0
