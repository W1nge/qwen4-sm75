@echo off
title Qwen4-35B-A3B SM75 Engine (Turbo Q4K-Top7 + Hybrid DFlash2/Cursor)
cd /d "%~dp0"
set "PY=C:\ProgramData\anaconda3\python.exe"
if not exist "%PY%" set "PY=python"
echo ============================================================================
echo  Qwen4-35B-A3B SM75 First-Principles Engine (RTX 2080 Ti 22GB)
echo  Mode     : --turbo (Q4K Dense/HC/LM + Core-152k + Scaled FP16 GDN + Top-7 MoE)
echo             Pass --moe-topk 8 to keep all 8/8 MoE experts intact!
echo  Console  : http://127.0.0.1:8080/  (auto-opens in browser; --no-ui to skip)
echo  Endpoint : http://127.0.0.1:8080/v1/chat/completions
echo ============================================================================
"%PY%" server.py --host 127.0.0.1 --port 8080 --turbo --draft hybrid --draft-cap 8 --cursor-cap 16 --draft-conf 0.35 --max-ctx 8192 %*
pause
