@echo off
setlocal
call C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat >nul
if errorlevel 1 exit /b 1
E:\strata-setup\cuda-portable\bin\nvcc.exe -O3 --use_fast_math -std=c++17 -arch=sm_75 -diag-suppress 177,550 -Xcompiler /O2 -Xcompiler /arch:AVX2 -Xcompiler /utf-8 ^
  src\gguf.cpp src\repack.cpp src\ple_ram.cpp src\cpu_moe.cpp src\sm75_gemm.cu src\qwen4_ops.cu src\dflash2_sm75.cu src\engine.cu src\main.cpp ^
  -o qwen4-sm75.exe
exit /b %errorlevel%
