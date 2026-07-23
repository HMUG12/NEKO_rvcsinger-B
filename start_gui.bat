@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM ═══════════════════════════════════════════════
REM   RVC Studio - GUI 桌面界面启动
REM ═══════════════════════════════════════════════

REM 自动检测 RVC_ROOT
if not defined RVC_ROOT (
    set "bat_dir=%~dp0"
    set "bat_dir=!bat_dir:~0,-1!"
    cd /d "!bat_dir!\.." 2>nul && (set "RVC_ROOT=!CD!" & cd /d "%~dp0")
)
set "RVC_ROOT=%RVC_ROOT%"

set PY=%RVC_ROOT%\runtime\python.exe
set SCRIPT=%RVC_ROOT%\RVCStudio\rvc_studio_gui_new.py

if not exist "%PY%" (
    echo [ERROR] Python not found: %PY%
    pause
    exit /b 1
)
if not exist "%SCRIPT%" (
    echo [ERROR] Script not found: %SCRIPT%
    pause
    exit /b 1
)

echo RVC Studio GUI 启动中...
echo.

"%PY%" "%SCRIPT%"

pause
