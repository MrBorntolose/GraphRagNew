@echo off
chcp 65001 >nul
set HF_HUB_OFFLINE=1
set HF_ENDPOINT=https://hf-mirror.com
set PYTHON_CMD=D:\python_env\Anaconda3\python.exe
set PYTHONIOENCODING=utf-8

echo =======================================================
echo   Standalone evaluation of predictions.json
echo =======================================================
%PYTHON_CMD% -u -c "import sys, io; sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace'); sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace'); exec(open('experiments/eval_standalone.py', encoding='utf-8').read())"
