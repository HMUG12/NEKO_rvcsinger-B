"""RVC Studio - AI Singing Voice Studio

独立的 RVC 歌声合成桌面程序，通过 HTTP API 与 NEKO 插件对接。

目录结构:
  RVCStudio/
  ├── rvc_studio_server.py      # 主服务端（API + RVC引擎 + 音频处理管线）
  ├── rvc_studio_gui_new.py     # 桌面 GUI（新版 PySide6）
  ├── rvc_studio_gui.py         # [已废弃] 旧版桌面 GUI，不再使用
  ├── _fairseq_compat.py        # Python 3.13 fairseq 兼容补丁
  ├── i18n.py                   # 国际化模块
  ├── check_setup.py            # 环境检查脚本
  ├── start_rvc_studio.bat      # 完整模式启动（Server + GUI）
  ├── start_rvc_studio_no_gui.bat  # 仅 API 模式启动
  ├── output/                   # 输出音频文件
  └── temp/                     # 临时文件
"""
