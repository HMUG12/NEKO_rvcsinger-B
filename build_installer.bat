@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

echo ============================================
echo   RVC Studio 分步安装包构建工具 (Inno Setup)
echo ============================================
echo.

set "SCRIPT_DIR=%~dp0"
set "ROOT_DIR=%~dp0.."
set "ISS_FILE=%SCRIPT_DIR%setup.iss"
set "DIST_DIR=%SCRIPT_DIR%dist"

:: === 1. 检查 Inno Setup 编译器 ===
echo [1/2] 检查 Inno Setup 编译器...

:: 常见安装路径检查
set "ISCC="

:: 先从 PATH 找
where iscc >nul 2>&1
if %errorlevel% equ 0 (
    for /f "delims=" %%i in ('where iscc 2^>nul') do set "ISCC=%%i"
    echo   [OK] Inno Setup 已加入 PATH
    goto :found_iscc
)

:: 再搜常见安装目录 (按优先级: IS 7 > IS 6 > IS 5)
for %%d in (
    "C:\Program Files\InnoSetup7"
    "C:\Program Files (x86)\InnoSetup7"
    "C:\Program Files\Inno Setup 7"
    "C:\Program Files (x86)\Inno Setup 7"
    "C:\Program Files (x86)\Inno Setup 6"
    "C:\Program Files\Inno Setup 6"
    "C:\Program Files (x86)\Inno Setup 5"
    "C:\Program Files\Inno Setup 5"
) do (
    if exist "%%~d\ISCC.exe" (
        set "ISCC=%%~d\ISCC.exe"
        echo   [OK] 找到: %%~d\ISCC.exe
        goto :found_iscc
    )
)

:: 没找到
echo   [错误] 未找到 Inno Setup 编译器 (ISCC.exe)
echo.
echo   请从以下地址安装 Inno Setup:
echo     https://jrsoftware.org/isinfo.php
echo.
echo   或者安装后手动将 ISCC 所在目录加入 PATH:
echo     C:\Program Files (x86)\Inno Setup 6
echo.
pause
exit /b 1

:found_iscc

:: === 2. 构建安装包 ===
echo.
echo [2/2] 开始编译安装包...
echo.
echo   安装类型:
echo     [完整] 全部 5 个组件       ~14 GB
echo     [精简] 仅必装 3 个组件     ~13.5 GB
echo     [自定义] 手动选择组件
echo.
echo   组件列表:
echo     [必装] 核心服务器 (B 端)    ~14 MB
echo     [必装] Python 运行时        ~6.6 GB
echo     [必装] 推理模型权重        ~6.8 GB
echo     [可选] 训练好的模型         ~603 MB
echo     [可选] 音视频工具 ffmpeg   ~167 MB
echo.
echo   正在生成 RVC_Studio_Setup_v1.0.0.exe ...
echo   (约 14 GB 总源文件，压缩中请耐心等待...)
echo.

:: 确保 dist 目录存在
if not exist "%DIST_DIR%" mkdir "%DIST_DIR%"

:: 编译: pushd 到 ROOT_DIR 以便 .iss 中的 Source 路径正确
:: .iss 在 RVCStudio/ 下，其中的 Source 路径以此为基
pushd "%ROOT_DIR%"
"%ISCC%" /O"%DIST_DIR%" "RVCStudio\setup.iss"
set ISCC_RESULT=!errorlevel!
popd

echo.
if %ISCC_RESULT% equ 0 (
    echo ============================================
    echo   [成功] 安装包已生成!
    echo.
    echo   文件: dist\RVC_Studio_Setup_v1.0.0.exe
    echo         (如有 .bin 分卷需一并分享)
    echo.
    echo   安装向导流程:
    echo     欢迎页 -> 许可协议 -> 安装类型 ->
    echo     组件选择 -> 安装目录 -> 开始菜单 ->
    echo     准备安装 -> 安装进度 -> 完成
    echo.
    echo   A 端连接说明:
    echo     - 安装完成后启动 B 端服务器
    echo     - 在 NEKO 中加载 rvc_singer 插件
    echo     - 插件自动连接 http://127.0.0.1:19877
    echo ============================================
) else (
    echo ============================================
    echo   [失败] ISCC 编译出错，请检查:
    echo   1. 源文件路径是否正确
    echo   2. Inno Setup 版本是否 >= 6.0
    echo   3. setup.iss 语法是否正确
    echo ============================================
)

echo.
pause
exit /b %ISCC_RESULT%
