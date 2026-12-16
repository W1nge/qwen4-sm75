@echo off
chcp 65001 >nul
setlocal EnableDelayedExpansion
title Qwen4-35B-A3B V20 Omni-Silicon Engine (12GB-80GB Auto-VRAM)
cd /d "%~dp0"

rem 1. Auto-detect Python 3.10+
set "PY="
for /f "delims=" %%i in ('where python.exe 2^>nul') do (
    if not defined PY (
        echo %%i | findstr /i "WindowsApps" >nul
        if errorlevel 1 set "PY=%%i"
    )
)
if not defined PY (
    where py.exe >nul 2>&1
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
    for %%p in (
        "%LOCALAPPDATA%\Programs\Python\Python313\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "%USERPROFILE%\miniconda3\python.exe"
        "%USERPROFILE%\anaconda3\python.exe"
        "C:\ProgramData\anaconda3\python.exe"
        "C:\ProgramData\miniconda3\python.exe"
    ) do (
        if not defined PY if exist %%~p set "PY=%%~p"
    )
)
if not defined PY (
    echo.
    echo [ERROR] 未检测到 Python 3.10+ 运行环境。
    echo 请先安装 Python（勾选 "Add Python to PATH"），或直接运行以下命令安装：
    echo.
    echo     winget install Python.Python.3.12
    echo.
    echo 官网下载：https://www.python.org/downloads/
    echo.
    pause
    exit /b 1
)

rem 2. Auto-check & install Python dependencies (tokenizers + numpy)
"%PY%" -c "import tokenizers, numpy" >nul 2>&1
if errorlevel 1 (
    echo [Start-Qwen4] 首次运行：正在安装 Python 依赖 ^(tokenizers, numpy^)...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [Start-Qwen4] 官方源安装失败，尝试使用国内镜像源 ^(TUNA^)...
        "%PY%" -m pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
        if errorlevel 1 (
            echo [ERROR] 依赖安装失败，请检查网络连接后重试：
            echo     "%PY%" -m pip install -r requirements.txt
            pause
            exit /b 1
        )
    )
)

rem 3. Auto-locate Omni-Silicon Fatbin or native engine executable
set "ENGINE="
if exist "%~dp0qwen4-omni-fat.exe" set "ENGINE=%~dp0qwen4-omni-fat.exe"
if not defined ENGINE if exist "%~dp0qwen4-sm75.exe" set "ENGINE=%~dp0qwen4-sm75.exe"

echo ============================================================================
echo  Qwen4-35B-A3B V20 Omni-Silicon Engine (Turing / Ampere / Ada / Hopper+)
echo  Auto-VRAM: 自动适配 12 GB - 80 GB 显存（零参数开箱即用）
echo  Web 监视台: http://127.0.0.1:8080/  ^(首次启动自动打开浏览器向导^)
echo  OpenAI API: http://127.0.0.1:8080/v1/chat/completions
echo ============================================================================

if defined ENGINE (
    "%PY%" server.py --engine "%ENGINE%" --host 127.0.0.1 --port 8080 %*
) else (
    "%PY%" server.py --host 127.0.0.1 --port 8080 %*
)
if errorlevel 1 pause
