param(
    [switch]$Clean,
    [switch]$Fat,
    [string]$Arch = "sm_75",
    [string]$Out = "qwen4-sm75.exe",
    [switch]$NoStackCheck
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
try {
    # Auto-detect CUDA (QWEN4_CUDA_HOME -> CUDA_PATH -> PATH -> portable fallback)
    $nvcc = $null
    $cuobjdump = $null
    $cudaBins = @()
    if ($env:QWEN4_CUDA_HOME) { $cudaBins += (Join-Path $env:QWEN4_CUDA_HOME "bin") }
    if ($env:CUDA_PATH)       { $cudaBins += (Join-Path $env:CUDA_PATH "bin") }
    $nvccCmd = Get-Command nvcc.exe -ErrorAction SilentlyContinue
    if ($nvccCmd)             { $cudaBins += (Split-Path -Parent $nvccCmd.Source) }
    $cudaBins += "E:\strata-setup\cuda-portable\bin"
    foreach ($b in $cudaBins) {
        if (-not $nvcc -and (Test-Path (Join-Path $b "nvcc.exe"))) {
            $nvcc = Join-Path $b "nvcc.exe"
            $cuobjdump = Join-Path $b "cuobjdump.exe"
            break
        }
    }
    if (-not $nvcc) { throw "nvcc.exe not found. Install CUDA Toolkit 12.4+ or set CUDA_PATH." }
    if (-not (Test-Path $cuobjdump)) { $cuobjdump = "cuobjdump.exe" }

    # Auto-detect MSVC vcvars64.bat (QWEN4_VCVARS -> vswhere -> standard VS 2022/2019 -> portable fallback)
    $vcvars = $env:QWEN4_VCVARS
    if (-not ($vcvars -and (Test-Path $vcvars))) {
        $vcvars = $null
        $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
        if (Test-Path $vswhere) {
            $vsInst = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
            if ($vsInst) {
                $cand = Join-Path $vsInst "VC\Auxiliary\Build\vcvars64.bat"
                if (Test-Path $cand) { $vcvars = $cand }
            }
        }
    }
    if (-not $vcvars) {
        $vcCands = @(
            "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        )
        foreach ($c in $vcCands) { if (Test-Path $c) { $vcvars = $c; break } }
    }
    if (-not $vcvars) { throw "vcvars64.bat not found. Install Visual Studio BuildTools or set QWEN4_VCVARS." }

    # Detect CUDA version for dynamic Fatbin gencode generation
    $verOut = (& $nvcc --version 2>&1) -join "`n"
    $cudaMaj = 12; $cudaMin = 4
    if ($verOut -match "release\s+(\d+)\.(\d+)") {
        $cudaMaj = [int]$Matches[1]
        $cudaMin = [int]$Matches[2]
    }

    if ($Fat -or $Arch -eq "fat") {
        $archList = @("sm_75", "sm_80", "sm_86", "sm_89")
        $ptxFallback = "compute_89"
        if (($cudaMaj -gt 12) -or ($cudaMaj -eq 12 -and $cudaMin -ge 8)) {
            $archList += @("sm_90", "sm_120")
            $ptxFallback = "compute_120"
        }
        $gencodeArr = @()
        foreach ($a in $archList) {
            $cc = $a -replace "^sm_", ""
            $gencodeArr += "-gencode arch=compute_$cc,code=sm_$cc"
        }
        $gencodeArr += "-gencode arch=$ptxFallback,code=$ptxFallback"
        $gencodeStr = $gencodeArr -join " "
        $archTag = "fat_" + ($archList -join "_")
        $archDesc = "FATBIN ($($archList -join ',') + $ptxFallback PTX | CUDA $cudaMaj.$cudaMin)"
    } else {
        $archList = @($Arch.Split(",") | ForEach-Object { $_.Trim() } | Where-Object { $_ -ne "" })
        if ($archList.Count -eq 1) {
            $gencodeStr = "-arch=$($archList[0])"
        } else {
            $gencodeArr = @()
            foreach ($a in $archList) {
                $cc = $a -replace "^sm_", ""
                $gencodeArr += "-gencode arch=compute_$cc,code=sm_$cc"
            }
            $gencodeStr = $gencodeArr -join " "
        }
        $archTag = $archList -join "_"
        $archDesc = "$($archList -join ',') (CUDA $cudaMaj.$cudaMin)"
    }

    $objDir = Join-Path $env:TEMP "qwen4_v20_obj_$archTag"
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
        Write-Host "[build_fast] Compiling $($toBuild.Count) unit(s) in parallel [$archDesc + AVX2 + -Xptxas -v]..."
        $jobs = @()
        $nvccThreads = if ($archList.Count -gt 1) { "--threads 4" } else { "" }
        foreach ($item in $toBuild) {
            $s = $item.Src; $o = $item.Obj; $b = $item.Base
            $log = Join-Path $objDir "$b.log"
            $isCu = $s.EndsWith(".cu")
            $flags = if ($isCu) {
                "-O3 --use_fast_math -std=c++17 $nvccThreads $gencodeStr -Xptxas -v -diag-suppress 177,550 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 -c `"$s`" -o `"$o`""
            } else {
                "-O3 -std=c++17 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 -c `"$s`" -o `"$o`""
            }
            $cmdLine = "call `"$vcvars`" >nul && `"$nvcc`" $flags"
            $p = Start-Process -FilePath "cmd.exe" -ArgumentList "/c", "$cmdLine > `"$log`" 2>&1" -PassThru -NoNewWindow
            $null = $p.Handle
            $jobs += @{ Proc = $p; Src = $s; Log = $log; IsCu = $isCu }
        }
        $failed = $false
        $totSpills = 0
        $archSpills = @{}
        foreach ($a in $archList) { $archSpills[$a] = 0 }

        foreach ($j in $jobs) {
            $j.Proc.WaitForExit()
            if ($j.Proc.ExitCode -ne 0) {
                Write-Host "[build_fast] FAILED compiling $($j.Src) (exit=$($j.Proc.ExitCode)):" -ForegroundColor Red
                Get-Content $j.Log -Tail 50
                $failed = $true
            } elseif ($j.IsCu) {
                $curArch = $archList[0]
                $curFunc = ""
                foreach ($ln in (Get-Content $j.Log)) {
                    if ($ln -match "Compiling entry function '([^']+)' for '(sm_\d+)'") {
                        $curFunc = $Matches[1]
                        $curArch = $Matches[2]
                        if (-not $archSpills.ContainsKey($curArch)) { $archSpills[$curArch] = 0 }
                    } elseif ($ln -match "[1-9][0-9]* bytes spill") {
                        Write-Host "[build_fast] SPILL [$curArch] in $($j.Src) ($curFunc): $ln" -ForegroundColor Yellow
                        $totSpills++
                        $archSpills[$curArch] = $archSpills[$curArch] + 1
                    }
                }
            }
        }
        if ($failed) { exit 1 }
        $spillSummary = ($archList | ForEach-Object { "$_=$($archSpills[$_])" }) -join " "
        if ($totSpills -gt 0) {
            Write-Host "[build_fast] SPILL GATE FAILED | TOTAL=$totSpills ($spillSummary)" -ForegroundColor Red
            exit 2
        }
        Write-Host "[build_fast] Per-arch ptxas spills: $spillSummary" -ForegroundColor Cyan
    } else {
        Write-Host "[build_fast] All objects up-to-date [$archDesc]."
    }

    $objArgs = ($objs | ForEach-Object { "`"$_`"" }) -join " "
    $linkLog = Join-Path $objDir "link.log"
    Write-Host "[build_fast] Linking $Out [$archDesc]..."
    cmd /c "call `"$vcvars`" >nul && `"$nvcc`" $gencodeStr $objArgs -o `"$Out`"" > $linkLog 2>&1
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[build_fast] LINK FAILED:" -ForegroundColor Red
        Get-Content $linkLog -Tail 40
        exit $LASTEXITCODE
    }

    $totStacks = 0
    if (-not $NoStackCheck) {
        $dumpOut = & $cuobjdump --dump-resource-usage $Out 2>&1
        $curArch = "unknown"
        $archStacks = @{}
        foreach ($a in $archList) { $archStacks[$a] = 0 }
        foreach ($ln in $dumpOut) {
            if ($ln -match "arch\s*=\s*(sm_\d+)") {
                $curArch = $Matches[1]
                if (-not $archStacks.ContainsKey($curArch)) { $archStacks[$curArch] = 0 }
            } elseif ($ln -match "STACK:[1-9]") {
                Write-Host "[build_fast] STACK [$curArch]: $ln" -ForegroundColor Yellow
                $totStacks++
                if ($archStacks.ContainsKey($curArch)) { $archStacks[$curArch]++ }
            }
        }
        $stackSummary = ($archList | ForEach-Object { "$_=$($archStacks[$_])" }) -join " "
        if ($totStacks -gt 0) {
            Write-Host "[build_fast] STACK GATE FAILED | TOTAL=$totStacks ($stackSummary)" -ForegroundColor Red
            exit 3
        }
        Write-Host "[build_fast] Per-arch cuobjdump stacks: $stackSummary" -ForegroundColor Cyan
    }

    Write-Host "[build_fast] OK | OUT=$Out | ARCH=$archDesc | BUILD_EXIT=0 | NONZERO_SPILLS=0 | NONZERO_STACKS=$totStacks" -ForegroundColor Green
} finally {
    Pop-Location
}
