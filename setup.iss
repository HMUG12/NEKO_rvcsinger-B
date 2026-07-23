;======================================================================
; RVC Studio 分步安装包
; 要求: Inno Setup >= 6.1 (需支持 WizardStyle=modern 和 IconFilename)
;
; 架构说明:
;   A 端 (rvc_singer NEKO 插件) - 不包含在本安装包中
;   B 端 (RVCStudio 服务器)   - 本安装包部署
;   A 端启动后通过 http://127.0.0.1:19877 自动连接 B 端
;
; 组件 (5 步):
;   1. 核心服务器 (B 端)       - 必装  ~14 MB
;   2. Python 运行时           - 必装  ~6.6 GB
;   3. 推理模型权重           - 必装  ~6.8 GB
;   4. 训练好的模型 (checkpoints) - 可选  ~603 MB
;   5. 音视频工具 (ffmpeg)   - 可选  ~167 MB
;
; 构建:
;   iscc setup.iss          (输出到 dist\)
;   或双击 build_installer.bat
;======================================================================

#define AppName        "RVC Studio"
#define AppVersion     "1.0.0"
#define AppPublisher   "RVC Team"
#define AppURL         "https://github.com/RVC-Project"
#define OutputDir      "dist"

[Setup]
; --- 基本信息 ---
AppId={{A1B2C3D4-E5F6-7890-ABCD-EF1234567890}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher={#AppPublisher}
AppPublisherURL={#AppURL}
AppSupportURL={#AppURL}
AppUpdatesURL={#AppURL}
VersionInfoVersion={#AppVersion}

; --- 安装路径 ---
DefaultDirName={commonpf64}\RVCStudio
DefaultGroupName={#AppName}
; 作为独立安装包，不依赖任何已有安装
; 允许修改安装目录
DirExistsWarning=yes

; --- 权限 ---
PrivilegesRequired=admin
; 64-bit 安装模式
ArchitecturesInstallIn64BitMode=x64compatible

; --- 压缩 ---
; 14 GB 源文件，lzma/lzma2 都容易内存耗尽闪退，
; 改用 zip 压缩，稳定且速度快，最终包大约 10-12 GB
Compression=zip
SolidCompression=no
; 超过 4.2 GB 自动分卷 (.exe + .bin)
DiskSpanning=yes
DiskSliceSize=max

; 输出文件
OutputDir={#OutputDir}
OutputBaseFilename=RVC_Studio_Setup_v{#AppVersion}

; --- 外观 (Inno Setup 6.x modern 风格) ---
WizardStyle=modern
; 如果有 .ico 可以启用: SetupIconFile=..\assets\icon.ico

; 向导页面控制
DisableWelcomePage=no
DisableDirPage=no
DisableProgramGroupPage=no
DisableReadyPage=no
DisableFinishedPage=no

; 卸载
UninstallDisplayName={#AppName} {#AppVersion}
UninstallDisplayIcon={app}\unins000.exe

[Languages]
Name: "chinese"; MessagesFile: "compiler:Languages\ChineseSimplified.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

;======================================================================
; 安装类型 (快速选择)
;   full    = 所有组件预选，不可修改
;   compact = 仅必装组件，不可修改
;   custom  = 自由勾选 (iscustom 标识)
;======================================================================
[Types]
Name: "full";      Description: "完整安装 (推荐) - 包含所有组件"
Name: "compact";   Description: "精简安装 - 仅必装组件 (不含 checkpoints 和 ffmpeg)"
Name: "custom";    Description: "自定义安装 - 手动选择组件";                     Flags: iscustom

;======================================================================
; 组件定义 (5 步)
;   fixed = 必装 (灰色复选框，不可取消)
;   disablenouninstallwarning = 卸载时不单独警告
;======================================================================
[Components]
; 步骤 1: 核心服务器 (必装)
Name: "core";           Description: "核心服务器 (B 端)";  Types: full compact custom; Flags: fixed disablenouninstallwarning
; 步骤 2: Python 运行时 (必装)
Name: "runtime";        Description: "Python 运行时 (~6.6 GB)"; Types: full compact custom; Flags: fixed disablenouninstallwarning
; 步骤 3: 推理模型权重 (必装)
Name: "models";         Description: "推理模型权重 (~6.8 GB)"; Types: full compact custom; Flags: fixed disablenouninstallwarning
; 步骤 4: 训练好的模型 (可选)
Name: "checkpoints";    Description: "训练好的模型 / Checkpoints (~603 MB)"; Types: full custom
; 步骤 5: 音视频工具 (可选)
Name: "tools";          Description: "音视频工具 ffmpeg (~167 MB)"; Types: full custom

;======================================================================
; 文件安装
;
; Source 路径说明:
;   本 .iss 在 RVCStudio/ 下
;   RVCStudio/ 内文件用 "*.py" 等当前目录相对路径
;   assets/ infer/ 等用 "..\" 上溯到项目根
;
; Flags 说明:
;   recursesubdirs  = 递归复制子目录
;   createallsubdirs = 自动创建目标子目录
;   ignoreversion    = 覆盖已存在的文件
;======================================================================
[Files]

;----------------------------------------------------------------------
; 步骤 1: 核心服务器 (B 端) - Components: core
;----------------------------------------------------------------------

; --- Python 脚本 ---
Source: "*.py";                     DestDir: "{app}\RVCStudio";   Components: core; Flags: ignoreversion
; --- 启动脚本 ---
Source: "*.bat";                    DestDir: "{app}\RVCStudio";   Components: core; Flags: ignoreversion
; --- 模型配置 ---
Source: "models\*";                 DestDir: "{app}\RVCStudio\models"; Components: core; Flags: ignoreversion recursesubdirs createallsubdirs
; --- 工具模块 ---
Source: "utils\*";                  DestDir: "{app}\RVCStudio\utils";  Components: core; Flags: ignoreversion recursesubdirs createallsubdirs

; --- RVC 推理引擎 ---
Source: "..\infer\*";               DestDir: "{app}\infer";       Components: core; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "*.pyc"

; --- 模型配置 ---
Source: "..\configs\*";             DestDir: "{app}\configs";     Components: core; Flags: ignoreversion recursesubdirs createallsubdirs

; --- 国际化 ---
Source: "..\i18n\*";                DestDir: "{app}\i18n";        Components: core; Flags: ignoreversion recursesubdirs createallsubdirs

; --- 根目录文档 ---
Source: "..\requirements.txt";      DestDir: "{app}";             Components: core; Flags: ignoreversion
Source: "..\README.md";             DestDir: "{app}";             Components: core; Flags: ignoreversion
Source: "..\LICENSE";               DestDir: "{app}";             Components: core; Flags: ignoreversion

;======================================================================
; 步骤 2: Python 运行时 (必装) - Components: runtime
;======================================================================
Source: "..\runtime\*";             DestDir: "{app}\runtime";     Components: runtime; Flags: ignoreversion recursesubdirs createallsubdirs; Excludes: "*.pyc"

;======================================================================
; 步骤 3: 推理模型权重 (必装) - Components: models
;======================================================================
; HuBERT 特征提取 (~180 MB)
Source: "..\assets\hubert\*";       DestDir: "{app}\assets\hubert";   Components: models; Flags: ignoreversion recursesubdirs createallsubdirs
; RMVPE 音高提取 (~518 MB)
Source: "..\assets\rmvpe\*";        DestDir: "{app}\assets\rmvpe";    Components: models; Flags: ignoreversion recursesubdirs createallsubdirs
; UVR5 人声分离 (~473 MB)
Source: "..\assets\uvr5_weights\*"; DestDir: "{app}\assets\uvr5_weights"; Components: models; Flags: ignoreversion recursesubdirs createallsubdirs
; 自定义 RVC 模型权重 (~5.6 GB)
Source: "..\assets\weights\*";      DestDir: "{app}\assets\weights";  Components: models; Flags: ignoreversion recursesubdirs createallsubdirs

;======================================================================
; 步骤 4: 训练好的模型 / Checkpoints (可选) - Components: checkpoints
;======================================================================
; 根目录 .index 文件
Source: "..\logs\*.index";          DestDir: "{app}\logs";             Components: checkpoints; Flags: ignoreversion
; mute 模型
Source: "..\logs\mute\*";           DestDir: "{app}\logs\mute";        Components: checkpoints; Flags: ignoreversion recursesubdirs createallsubdirs
; yui-pro 模型 - 逐个指定避免拖入旧数据
Source: "..\logs\yui-pro\config.json";      DestDir: "{app}\logs\yui-pro";  Components: checkpoints; Flags: ignoreversion
Source: "..\logs\yui-pro\G_2333333.pth";    DestDir: "{app}\logs\yui-pro";  Components: checkpoints; Flags: ignoreversion
Source: "..\logs\yui-pro\*.index";          DestDir: "{app}\logs\yui-pro";  Components: checkpoints; Flags: ignoreversion
Source: "..\logs\yui-pro\total_fea.npy";    DestDir: "{app}\logs\yui-pro";  Components: checkpoints; Flags: ignoreversion
Source: "..\logs\yui-pro\filelist.txt";     DestDir: "{app}\logs\yui-pro";  Components: checkpoints; Flags: ignoreversion
; F0 特征文件
Source: "..\logs\yui-pro\2a_f0\*";         DestDir: "{app}\logs\yui-pro\2a_f0";    Components: checkpoints; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\logs\yui-pro\2b-f0nsf\*";      DestDir: "{app}\logs\yui-pro\2b-f0nsf"; Components: checkpoints; Flags: ignoreversion recursesubdirs createallsubdirs

;======================================================================
; 步骤 5: 音视频工具 (可选) - Components: tools
;======================================================================
Source: "..\ffmpeg.exe";            DestDir: "{app}";             Components: tools; Flags: ignoreversion
Source: "..\ffprobe.exe";           DestDir: "{app}";             Components: tools; Flags: ignoreversion

;======================================================================
; 开始菜单 + 桌面快捷方式
;======================================================================
[Icons]
; 开始菜单 - 前台启动 (带控制台)
Name: "{group}\启动 RVC Studio 服务器"; \
    Filename: "{app}\runtime\python.exe"; \
    Parameters: "RVCStudio\rvc_studio_server.py --no-gui --host 127.0.0.1 --port 19877 --rvc-root ""{app}"""; \
    WorkingDir: "{app}"; \
    IconFilename: "{app}\runtime\python.exe"; \
    Comment: "启动 RVC Studio 推理服务器 (B 端)"

; 开始菜单 - GUI 桌面界面
Name: "{group}\启动 RVC Studio GUI"; \
    Filename: "{app}\runtime\python.exe"; \
    Parameters: "RVCStudio\rvc_studio_gui_new.py --rvc-root ""{app}"""; \
    WorkingDir: "{app}"; \
    IconFilename: "{app}\runtime\python.exe"; \
    Comment: "启动 RVC Studio 桌面界面"

; 桌面快捷方式 - 服务器
Name: "{commondesktop}\RVC Studio Server"; \
    Filename: "{app}\start_server.bat"; \
    WorkingDir: "{app}"; \
    Comment: "启动 RVC Studio 推理服务器"

; 桌面快捷方式 - GUI
Name: "{commondesktop}\RVC Studio GUI"; \
    Filename: "{app}\start_gui.bat"; \
    WorkingDir: "{app}"; \
    Comment: "启动 RVC Studio 桌面界面"

; 开始菜单 - 卸载
Name: "{group}\卸载 RVC Studio"; \
    Filename: "{uninstallexe}"

;======================================================================
; 安装后运行选项
;======================================================================
[Run]
; 完成后提供启动选项 (默认不勾选)
Filename: "{app}\runtime\python.exe"; \
    Parameters: "RVCStudio\rvc_studio_server.py --no-gui --host 127.0.0.1 --port 19877 --rvc-root ""{app}"""; \
    WorkingDir: "{app}"; \
    Description: "立&即启动 RVC Studio 服务器"; \
    Flags: nowait postinstall skipifsilent unchecked

Filename: "{app}\runtime\python.exe"; \
    Parameters: "RVCStudio\rvc_studio_gui_new.py --rvc-root ""{app}"""; \
    WorkingDir: "{app}"; \
    Description: "立&即启动 RVC Studio 桌面界面"; \
    Flags: nowait postinstall skipifsilent unchecked

;======================================================================
; 卸载时删除
;======================================================================
[UninstallDelete]
; 清理运行时生成的缓存文件 (安装包不包含，运行时自动生成)
Type: filesandordirs; Name: "{app}\RVCStudio\logs"
Type: filesandordirs; Name: "{app}\RVCStudio\temp"
Type: filesandordirs; Name: "{app}\RVCStudio\exports"
Type: filesandordirs; Name: "{app}\RVCStudio\output"
Type: filesandordirs; Name: "{app}\RVCStudio\songs"
Type: filesandordirs; Name: "{app}\RVCStudio\__pycache__"
; 卸载启动脚本
Type: files; Name: "{app}\start_server.bat"
Type: files; Name: "{app}\start_gui.bat"

;======================================================================
; 安装时预创建运行时目录
;======================================================================
[Dirs]
Name: "{app}\RVCStudio\temp"
Name: "{app}\RVCStudio\logs"
Name: "{app}\RVCStudio\exports"
Name: "{app}\RVCStudio\output"
Name: "{app}\RVCStudio\songs"

;======================================================================
; Pascal 代码: 安装完成后生成启动脚本
;======================================================================
[Code]

// 安装完成后的操作
procedure CurStepChanged(CurStep: TSetupStep);
var
  BatPath: String;
  BatContent: String;
  AppPath: String;
begin
  if CurStep = ssPostInstall then
  begin
    AppPath := ExpandConstant('{app}');

    // --- 生成 start_server.bat ---
    BatPath := AppPath + '\start_server.bat';
    BatContent :=
      '@echo off' + #13#10 +
      'cd /d "' + AppPath + '"' + #13#10 +
      'echo ==============================================' + #13#10 +
      'echo   RVC Studio Server' + #13#10 +
      'echo   地址: http://127.0.0.1:19877' + #13#10 +
      'echo   按 Ctrl+C 可停止' + #13#10 +
      'echo ==============================================' + #13#10 +
      'echo.' + #13#10 +
      '"runtime\python.exe" "RVCStudio\rvc_studio_server.py" --no-gui --host 127.0.0.1 --port 19877 --rvc-root "' + AppPath + '"' + #13#10 +
      'pause' + #13#10;
    try
      SaveStringToFile(BatPath, BatContent, False);
    except
    end;

    // --- 生成 start_gui.bat ---
    BatPath := AppPath + '\start_gui.bat';
    BatContent :=
      '@echo off' + #13#10 +
      'cd /d "' + AppPath + '"' + #13#10 +
      'echo ==============================================' + #13#10 +
      'echo   RVC Studio GUI' + #13#10 +
      'echo ==============================================' + #13#10 +
      'echo.' + #13#10 +
      '"runtime\python.exe" "RVCStudio\rvc_studio_gui_new.py" --rvc-root "' + AppPath + '"' + #13#10 +
      'pause' + #13#10;
    try
      SaveStringToFile(BatPath, BatContent, False);
    except
    end;
  end;
end;

// 卸载时清理
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usPostUninstall then
  begin
    // 如果安装目录已清空，尝试删除
    if DirExists(ExpandConstant('{app}')) then
    begin
      DelTree(ExpandConstant('{app}'), True, True, True);
    end;
  end;
end;

// 强制用户接受许可协议
function InitializeSetup: Boolean;
begin
  Result := True;
end;
