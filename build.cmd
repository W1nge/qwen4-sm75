@echo off
setlocal EnableDelayedExpansion

rem Auto-detect MSVC vcvars64.bat (env override -> vswhere -> standard VS 2022/2019 -> portable fallback)
set "VCVARS=%QWEN4_VCVARS%"
if not defined VCVARS (
  set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
  if exist "!VSWHERE!" (
    for /f "usebackq delims=" %%i in (`"!VSWHERE!" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
      if exist "%%i\VC\Auxiliary\Build\vcvars64.bat" set "VCVARS=%%i\VC\Auxiliary\Build\vcvars64.bat"
    )
  )
)
if not defined VCVARS (
  for %%p in (
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
    "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
    "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat"
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
    "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
  ) do (
    if not defined VCVARS if exist %%~p set "VCVARS=%%~p"
  )
)
if not defined VCVARS (
  echo [build] ERROR: Could not locate vcvars64.bat. Install Visual Studio BuildTools or set QWEN4_VCVARS.
  exit /b 1
)

rem Auto-detect nvcc.exe (env override -> CUDA_PATH -> PATH -> portable fallback)
set "NVCC="
if defined QWEN4_CUDA_HOME if exist "%QWEN4_CUDA_HOME%\bin\nvcc.exe" set "NVCC=%QWEN4_CUDA_HOME%\bin\nvcc.exe"
if not defined NVCC if defined CUDA_PATH if exist "%CUDA_PATH%\bin\nvcc.exe" set "NVCC=%CUDA_PATH%\bin\nvcc.exe"
if not defined NVCC (
  for /f "delims=" %%i in ('where nvcc.exe 2^>nul') do if not defined NVCC set "NVCC=%%i"
)
if not defined NVCC if exist "E:\strata-setup\cuda-portable\bin\nvcc.exe" set "NVCC=E:\strata-setup\cuda-portable\bin\nvcc.exe"
if not defined NVCC (
  echo [build] ERROR: Could not locate nvcc.exe. Install CUDA Toolkit 12.4+ or set CUDA_PATH.
  exit /b 1
)

call "!VCVARS!" >nul
if errorlevel 1 exit /b 1
"!NVCC!" -O3 --use_fast_math -std=c++17 -arch=sm_75 -diag-suppress 177,550 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 ^
  src\gguf.cpp src\repack.cpp src\ple_ram.cpp src\cpu_moe.cpp src\tiered_kv.cpp src\sm75_gemm.cu src\qwen4_ops.cu src\dflash2_sm75.cu src\engine.cu src\main.cpp ^
  -o qwen4-sm75.exe
exit /b %errorlevel%
