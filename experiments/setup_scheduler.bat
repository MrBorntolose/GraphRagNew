@echo off
REM ====================================================================
REM Setup Windows Task Scheduler for GFM-RAG Experiment Optimization
REM Creates 3 scheduled tasks: 09:00, 14:00, 20:00 daily
REM Run this script AS ADMINISTRATOR (right-click -> Run as administrator)
REM ====================================================================

set PROJECT_DIR=C:\Users\ASUS\Downloads\2wikimultihop-main\2wikimultihop-main
set SCRIPT_PATH=%PROJECT_DIR%\experiments\scheduled_run.bat
set TASK_NAME_PREFIX=GFM-RAG-Experiment

echo Setting up scheduled tasks for GFM-RAG experiment optimization...
echo.

REM Check if running as administrator
net session >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] This script must be run as Administrator!
    echo Right-click this file and select "Run as administrator"
    pause
    exit /b 1
)

REM Delete existing tasks if they exist
schtasks /delete /tn "%TASK_NAME_PREFIX%-Morning" /f >nul 2>&1
schtasks /delete /tn "%TASK_NAME_PREFIX%-Afternoon" /f >nul 2>&1
schtasks /delete /tn "%TASK_NAME_PREFIX%-Evening" /f >nul 2>&1

REM Create Morning task - 09:00
schtasks /create /tn "%TASK_NAME_PREFIX%-Morning" /tr "\"%SCRIPT_PATH%\"" /sc daily /st 09:00 /rl HIGHEST
if %errorlevel% equ 0 (
    echo [OK] Morning task created: 09:00 daily
) else (
    echo [FAIL] Failed to create Morning task
)

REM Create Afternoon task - 14:00
schtasks /create /tn "%TASK_NAME_PREFIX%-Afternoon" /tr "\"%SCRIPT_PATH%\"" /sc daily /st 14:00 /rl HIGHEST
if %errorlevel% equ 0 (
    echo [OK] Afternoon task created: 14:00 daily
) else (
    echo [FAIL] Failed to create Afternoon task
)

REM Create Evening task - 20:00
schtasks /create /tn "%TASK_NAME_PREFIX%-Evening" /tr "\"%SCRIPT_PATH%\"" /sc daily /st 20:00 /rl HIGHEST
if %errorlevel% equ 0 (
    echo [OK] Evening task created: 20:00 daily
) else (
    echo [FAIL] Failed to create Evening task
)

echo.
echo ====================================================================
echo Setup complete! Scheduled tasks:
echo   - %TASK_NAME_PREFIX%-Morning   : 09:00 daily
echo   - %TASK_NAME_PREFIX%-Afternoon : 14:00 daily
echo   - %TASK_NAME_PREFIX%-Evening   : 20:00 daily
echo.
echo To verify: Open Task Scheduler (taskschd.msc) and look for "%TASK_NAME_PREFIX%"
echo To delete all: run  schtasks /delete /tn "%TASK_NAME_PREFIX%-Morning" /f  etc.
echo ====================================================================
pause
