@echo off
title Qwen4-35B-A3B SM75 Engine (Lossless UD-IQ4_XS + Hybrid DFlash2/Cursor)
cd /d "%~dp0"
set "PY=C:\ProgramData\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo ============================================================================
echo  Qwen4-35B-A3B SM75 First-Principles Engine (RTX 2080 Ti 22GB)
echo  Mode     : 100%% Lossless UD-IQ4_XS + 100%% RAM PLE + SM75 TC DFlash2 + Cursor
echo  Console  : http://127.0.0.1:8080/  (auto-opens in browser; --no-ui to skip)
echo  Endpoint : http://127.0.0.1:8080/v1/chat/completions
echo ============================================================================
"%PY%" server.py --host 127.0.0.1 --port 8080 --draft hybrid --draft-cap 8 --cursor-cap 16 --draft-conf 0.35 --max-ctx 4096 %*
pause
