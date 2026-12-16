@echo off
title Qwen4-35B-A3B SM75 Engine v9 "Project Flatline" (Crazy FWHT-IQ2_S + Q8_0 262K + Quest Flatline)
cd /d "%~dp0"
set "PY=C:\ProgramData\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo ============================================================================
echo  Qwen4-35B-A3B SM75 First-Principles Engine v9 "Project Flatline" (RTX 2080 Ti 22GB)
echo  Mode     : --crazy --kv-q8 --qsa-sparse 101 --max-ctx 262144
echo             + 68-SM Radix Quest Block-Sparse QSA: 162 t/s Bare / 249-316 t/s Hybrid @ 48K-261K!
echo             + 68-SM IMMA Q8_0 Verify + Full-Rate HMMA.F16 Prefill (904-2,088 t/s)
echo             + 100%% 3/3 Multi-Needle (4K-261K), diffs=0, gt50=0, 3.8 GiB VRAM free!
echo             Tip: drop --qsa-sparse 101 for 100%% exact dense Q8_0 (100 t/s @ 204K, 88 t/s @ 261K),
echo                  or run Lossless 262K via: --kv-q8 --max-ctx 262144 --cold-exp-ram 18 --full-draft-head
echo  Console  : http://127.0.0.1:8080/  (auto-opens in browser; --no-ui to skip)
echo  Endpoint : http://127.0.0.1:8080/v1/chat/completions
echo ============================================================================
"%PY%" server.py --host 127.0.0.1 --port 8080 --crazy --kv-q8 --qsa-sparse 101 --prefix-cache-mb 4096 --draft hybrid --draft-cap 8 --cursor-cap 16 --draft-conf 0.35 --max-ctx 262144 %*
pause
