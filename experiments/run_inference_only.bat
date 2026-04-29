@echo off
chcp 65001 >nul
set HF_HUB_OFFLINE=1
set HF_ENDPOINT=https://hf-mirror.com
set PYTHON_CMD=D:\python_env\Anaconda3\python.exe

echo =======================================================
echo   [4/4] Run inference and evaluation (run_inference.py)
echo =======================================================
%PYTHON_CMD% -u experiments\run_inference.py

echo.
echo =======================================================
echo   Inference completed!
echo =======================================================
