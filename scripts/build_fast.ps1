param(
    [switch]$Clean
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    $objDir = Join-Path $env:TEMP "qwen4_sm75_v10_obj"
    if ($Clean -and (Test-Path $objDir)) { Remove-Item -Recurse -Force $objDir }
    New-Item -ItemType Directory -Force -Path $objDir | Out-Null

    $srcs = @(
        "src\gguf.cpp",
        "src\repack.cpp",
        "src\ple_ram.cpp",
        "src\cpu_moe.cpp",
        "src\sm75_gemm.cu",
        "src\qwen4_ops.cu",
        "src\dflash2_sm75.cu",
        "src\engine.cu",
        "src\main.cpp"
    )
    if (Test-Path "src\tiered_kv.cpp") { $srcs += "src\tiered_kv.cpp" }

    # Header timestamp check: if any header is newer than an .obj, rebuild that .obj
    $hdrs = Get-ChildItem -Path "src" -Include "*.hpp","*.cuh","*.h" -Recurse
    $maxHdr = ($hdrs | Measure-Object -Property LastWriteTimeUtc -Maximum).Maximum

    $toBuild = @()
    $objs = @()
    foreach ($s in $srcs) {
        $base = [System.IO.Path]::GetFileNameWithoutExtension($s)
        $obj  = Join-Path $objDir "$base.obj"
        $objs += $obj
        $need = $Clean -or (-not (Test-Path $obj))
        if (-not $need) {
            $oTime = (Get-Item $obj).LastWriteTimeUtc
            $sTime = (Get-Item $s).LastWriteTimeUtc
            if ($sTime -gt $oTime -or $maxHdr -gt $oTime) { $need = $true }
        }
        if ($need) { $toBuild += @{ Src = $s; Obj = $obj; Base = $base } }
    }

    if ($toBuild.Count -gt 0) {
        Write-Host "[build_fast] Compiling $($toBuild.Count) unit(s) in parallel (SM75 + AVX2 + -Xptxas -v)..."
        $jobs = @()
        foreach ($item in $toBuild) {
            $s = $item.Src; $o = $item.Obj; $b = $item.Base
            $log = Join-Path $objDir "$b.log"
            $isCu = $s.EndsWith(".cu")
            $flags = if ($isCu) {
                "-O3 --use_fast_math -std=c++17 -arch=sm_75 -Xptxas -v -diag-suppress 177,550 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 -c `"$s`" -o `"$o`""
            } else {
                "-O3 -std=c++17 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 -c `"$s`" -o `"$o`""
            }
            $cmdLine = "call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat >nul && E:\strata-setup\cuda-portable\bin\nvcc.exe $flags"
            $p = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "$cmdLine > `"$log`" 2>&1" -PassThru -NoNewWindow
            $null = $p.Handle
            $jobs += @{ Proc = $p; Src = $s; Log = $log; IsCu = $isCu }
        }
        $failed = $false
        $totSpills = 0
        foreach ($j in $jobs) {
            $j.Proc.WaitForExit()
            if ($j.Proc.ExitCode -ne 0) {
                Write-Host "[build_fast] FAILED compiling $($j.Src) (exit=$($j.Proc.ExitCode)):" -ForegroundColor Red
                Get-Content $j.Log -Tail 40
                $failed = $true
            } elseif ($j.IsCu) {
                $sp = Select-String -Path $j.Log -Pattern "[1-9][0-9]* bytes spill" -Context 3,2
                $cnt = ($sp | Measure-Object).Count
                if ($cnt -gt 0) {
                    Write-Host "[build_fast] SPILL DETECTED in $($j.Src) ($cnt):" -ForegroundColor Red
                    $sp | ForEach-Object { Write-Host $_ -ForegroundColor Yellow }
                    $totSpills += $cnt
                }
            }
        }
        if ($failed) { exit 1 }
        if ($totSpills -gt 0) { exit 2 }
    } else {
        Write-Host "[build_fast] All objects up-to-date."
    }

    $objArgs = ($objs | ForEach-Object { "`"$_`"" }) -join " "
    $linkLog = Join-Path $objDir "link.log"
    Write-Host "[build_fast] Linking qwen4-sm75.exe..."
    cmd /c "call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat >nul && E:\strata-setup\cuda-portable\bin\nvcc.exe -arch=sm_75 $objArgs -o qwen4-sm75.exe" > $linkLog 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[build_fast] LINK FAILED:" -ForegroundColor Red
        Get-Content $linkLog -Tail 40
        exit $LASTEXITCODE
    }
    Write-Host "[build_fast] OK | BUILD_EXIT=0 | NONZERO_SPILLS=0" -ForegroundColor Green
} finally {
    Pop-Location
}
