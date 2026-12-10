param(
    [switch]$KeepLog
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $log = Join-Path $env:TEMP "qwen4_sm75_build_check.log"
    Write-Host "[check_build] Compiling qwen4-sm75.exe (SM75 + AVX2 + -Xptxas -v)..."
    cmd /c "call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat >nul && E:\strata-setup\cuda-portable\bin\nvcc.exe -O3 --use_fast_math -std=c++17 -arch=sm_75 -Xptxas -v -diag-suppress 177,550 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 src\gguf.cpp src\repack.cpp src\ple_ram.cpp src\cpu_moe.cpp src\tiered_kv.cpp src\sm75_gemm.cu src\qwen4_ops.cu src\dflash2_sm75.cu src\engine.cu src\main.cpp -o qwen4-sm75.exe" > $log 2>&1
    $ec = $LASTEXITCODE
    if ($ec -ne 0) {
        Write-Host "[check_build] FAILED (BUILD_EXIT=$ec):" -ForegroundColor Red
        Get-Content $log -Tail 60
        exit $ec
    }
    $spills = Select-String -Path $log -Pattern "[1-9][0-9]* bytes spill" -Context 3,2
    $nSpills = ($spills | Measure-Object).Count
    Write-Host "[check_build] BUILD_EXIT=0 | NONZERO_SPILLS=$nSpills" -ForegroundColor $(if ($nSpills -eq 0) { "Green" } else { "Red" })
    if ($nSpills -gt 0) {
        $spills | ForEach-Object { Write-Host $_ -ForegroundColor Yellow }
        exit 2
    }
    if (-not $KeepLog) { Remove-Item -Force $log -ErrorAction SilentlyContinue }
} finally {
    Pop-Location
}
