@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM ═══════════════════════════════════════════════
REM   RVC Studio - 服务端启动
REM ═══════════════════════════════════════════════

REM 自动检测 RVC_ROOT
if not defined RVC_ROOT (
    set "bat_dir=%~dp0"
    set "bat_dir=!bat_dir:~0,-1!"
    cd /d "!bat_dir!\.." 2>nul && (set "RVC_ROOT=!CD!" & cd /d "%~dp0")
)
set "RVC_ROOT=%RVC_ROOT%"

set "API_HOST=127.0.0.1"
set "API_PORT=19877"

set PY=%RVC_ROOT%\runtime\python.exe
set SCRIPT=%RVC_ROOT%\RVCStudio\rvc_studio_server.py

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

REM 杀掉端口占用
for /f "tokens=5" %%a in ('netstat -ano ^| findstr ":%API_PORT% " ^| findstr "LISTENING"') do (
    echo 端口 %API_PORT% 被进程 PID %%a 占用，正在释放...
    taskkill /PID %%a /F >nul 2>&1
    timeout /t 1 /nobreak >nul
)

echo RVC Studio 启动中... http://%API_HOST%:%API_PORT%
echo 按 Ctrl+C 可停止
echo.

"%PY%" "%SCRIPT%" --host %API_HOST% --port %API_PORT% --rvc-root "%RVC_ROOT%" --no-gui

pause
