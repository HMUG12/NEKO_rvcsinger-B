"""
RVC Studio — 独立桌面程序（后端引擎 + HTTP API）

架构：
  NEKO Plugin A ←→ HTTP API (本文件) ←→ RVC Engine ←→ RVC 项目

功能：
  1. HTTP API 服务器（供 NEKO 插件调用）
  2. RVC 推理引擎（音色转换）
  3. UVR5 人声分离（歌曲→人声+伴奏）
  4. 音频合成（转换后的人声 + 原伴奏 → 完整歌曲）
  5. 歌词解析 + Viseme 口型数据生成
  6. 模型管理
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import librosa
import soundfile as sf
from aiohttp import web

# ── 高频噪声平滑（RVC 模型 16kHz+ 伪影抑制） ──
try:
    from scipy.signal import butter, sosfiltfilt
    _HAS_SCIPY_SIGNAL = True
except ImportError:
    _HAS_SCIPY_SIGNAL = False

# ═══════════════ 日志配置 ═══════════════

import logging

def _has_disk_space(target: Path, min_bytes: int = 50 * 1024 * 1024) -> bool:
    """检查目标路径所在磁盘是否有足够空间。默认至少 50MB。"""
    try:
        # 找到 target 所在的盘符
        drive = target.drive if target.drive else Path.cwd().drive
        stat = os.statvfs(drive + os.sep if drive else str(target))
        block_size = stat.f_frsize or stat.f_bsize  # Windows 上 f_frsize 可能为 0
        free = block_size * stat.f_bavail
        return free >= min_bytes
    except Exception:
        return True  # 无法检查时乐观放行


# 日志目录：优先使用环境变量（可指向 C 盘等空间充裕的分区），否则在 RVCStudio/logs/
_LOG_DIR = Path(os.environ.get("RVC_LOGS_DIR", str(Path(__file__).parent / "logs")))

_LOG_FILE = _LOG_DIR / "rvc_studio.log"


def _setup_logging(quiet: bool = False):
    """配置文件日志 + 控制台双输出。
    磁盘满时自动降级为纯控制台，避免日志写入导致崩溃。
    quiet=True 时仅写文件，不输出到控制台（后台静默模式）。
    """
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    _file_handler = None

    # 尝试文件 handler — 记录所有级别（10MB 轮转 × 3 备份）
    if _has_disk_space(_LOG_DIR, 100 * 1024 * 1024):
        try:
            _LOG_DIR.mkdir(parents=True, exist_ok=True)
            from logging.handlers import RotatingFileHandler
            _file_handler = RotatingFileHandler(
                str(_LOG_FILE), maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8"
            )
            _file_handler.setLevel(logging.DEBUG)
            _file_handler.setFormatter(logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            ))
            root.addHandler(_file_handler)
        except OSError:
            _file_handler = None

    # 控制台 handler — 只显示 INFO 以上（quiet 模式跳过）
    if not quiet:
        _console_handler = logging.StreamHandler()
        _console_handler.setLevel(logging.INFO)
        _console_handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        root.addHandler(_console_handler)


_setup_logging(quiet=("--quiet" in sys.argv))
logger = logging.getLogger("RVCStudio")


# ═══════════════ 路径配置 ═══════════════
def _resolve_rvc_root() -> Path:
    """自动解析 RVC_ROOT，优先级：环境变量 → 脚本所在目录的父目录"""
    if "RVC_ROOT" in os.environ:
        return Path(os.environ["RVC_ROOT"])
    # 脚本位于 RVCStudio/ 内，父目录即为 RVC_ROOT
    return Path(__file__).resolve().parent.parent


RVC_ROOT = _resolve_rvc_root()
RVC_STUDIO_DIR = Path(os.environ.get("RVC_STUDIO_DIR", str(RVC_ROOT / "RVCStudio")))
OUTPUT_DIR = RVC_STUDIO_DIR / "output"
TEMP_DIR = RVC_STUDIO_DIR / "temp"
# 歌曲库目录（8.9 起统一收纳到 RVCStudio/songs/，替代散落在项目根的 neko/）
SONGS_DIR = Path(os.environ.get("RVC_SONGS_DIR", str(RVC_STUDIO_DIR / "songs")))
WEIGHTS_DIR = RVC_ROOT / "assets" / "weights"
INDEX_DIR = RVC_ROOT / "logs"
MODELS_DIR = RVC_ROOT / "logs"
RMVPE_DIR = RVC_ROOT / "assets" / "rmvpe"

# ── NEKO 插件目录检测 ──
def _find_neko_plugin_dir() -> Optional[Path]:
    """自动探测 NEKO rvc_singer 插件目录，优先级：
    1. 环境变量 NEKO_PLUGIN_DIR
    2. RVC_ROOT 下 rvc_singer/ 直接安装
    3. RVC_ROOT 下 N.E.K.O-main*/.../rvc_singer 嵌套路径
    """
    if "NEKO_PLUGIN_DIR" in os.environ:
        p = Path(os.environ["NEKO_PLUGIN_DIR"])
        if p.exists():
            return p
    # rvc_singer 直接在 RVC_ROOT 下（本地开发模式）
    direct = RVC_ROOT / "rvc_singer"
    if direct.exists() and (direct / "plugin.toml").exists():
        return direct
    # 自动扫描 N.E.K.O-main* 目录
    for neko_dir in sorted(RVC_ROOT.glob("N.E.K.O-main*")):
        candidate = neko_dir / "N.E.K.O-main" / "plugin" / "plugins" / "rvc_singer"
        if candidate.exists() and (candidate / "plugin.toml").exists():
            return candidate
        # 新版本 NEKO 可能直接用 neko_dir 作为根
        candidate2 = neko_dir / "plugin" / "plugins" / "rvc_singer"
        if candidate2.exists() and (candidate2 / "plugin.toml").exists():
            return candidate2
    return None


_NEKO_PLUGIN_DIR = _find_neko_plugin_dir()

# ── HuggingFace 镜像（国内网络加速模型下载）──
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

# ── 搜索源配置 ──
SERVER_CONFIG_FILE = RVC_STUDIO_DIR / "rvc_studio_config.json"
DEFAULT_SEARCH_CONFIG = {
    "enabled": ["youtube", "netease", "bilibili"],
    "priority": ["youtube", "bilibili", "netease"],
    "auto_detect_chinese": True,
    "netease_yt_dl_fallback": True,   # 网易云试听片段时自动用 YouTube 搜完整版
}


def _load_server_config() -> dict:
    """加载服务端配置文件，不存在则返回默认。"""
    try:
        if SERVER_CONFIG_FILE.exists():
            raw = json.loads(SERVER_CONFIG_FILE.read_text(encoding="utf-8"))
            cfg = DEFAULT_SEARCH_CONFIG.copy()
            if isinstance(raw.get("search_sources"), dict):
                src = raw["search_sources"]
                if isinstance(src.get("enabled"), list):
                    cfg["enabled"] = [s for s in src["enabled"] if isinstance(s, str)]
                if isinstance(src.get("priority"), list):
                    cfg["priority"] = [s for s in src["priority"] if isinstance(s, str)]
                if isinstance(src.get("auto_detect_chinese"), bool):
                    cfg["auto_detect_chinese"] = src["auto_detect_chinese"]
                if isinstance(src.get("netease_yt_dl_fallback"), bool):
                    cfg["netease_yt_dl_fallback"] = src["netease_yt_dl_fallback"]
            return cfg
    except Exception as e:
        logger.warning("加载服务端配置失败: %s，使用默认", e)
    return DEFAULT_SEARCH_CONFIG.copy()


def _save_server_config(cfg: dict) -> None:
    """保存服务端配置文件。"""
    SERVER_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
    # 只保存搜索源配置部分（未来可扩展其他配置）
    to_save = {}
    raw = {}
    try:
        if SERVER_CONFIG_FILE.exists():
            raw = json.loads(SERVER_CONFIG_FILE.read_text(encoding="utf-8"))
    except Exception:
        pass
    raw["search_sources"] = cfg
    SERVER_CONFIG_FILE.write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf-8")

# 设置 RVC 需要的环境变量（必须在导入 VC 模块之前设置）
os.environ["weight_root"] = str(WEIGHTS_DIR)
os.environ["index_root"] = str(INDEX_DIR)
os.environ["rmvpe_root"] = str(RMVPE_DIR)
os.environ["weight_uvr5_root"] = str(RVC_ROOT / "assets" / "uvr5_weights")

# 确保目录存在
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
TEMP_DIR.mkdir(parents=True, exist_ok=True)
SONGS_DIR.mkdir(parents=True, exist_ok=True)

# 添加 RVC 路径
sys.path.insert(0, str(RVC_ROOT))
sys.path.insert(0, str(RVC_STUDIO_DIR))


# ═══════════════ 工具函数 ═══════════════

def _cleanup_output_dir(max_files: int = 50):
    """清理 OUTPUT_DIR，保留最近 max_files 个文件（含 .wav/.mp3 等输出产物）"""
    try:
        files = []
        for pattern in ("*.wav", "*.mp3"):
            files.extend(OUTPUT_DIR.glob(pattern))
        files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        for old_file in files[max_files:]:
            old_file.unlink()
    except Exception:
        pass  # 清理失败不影响主流程


def _migrate_legacy_neko_dir():
    """8.9 文件整理：把旧 RVC_ROOT/neko/ 中的音频/歌词迁入 SONGS_DIR（同名跳过）。

    songs.db 只存 filename，因此迁移无需改数据库。
    迁移完成后若旧目录已空则删除。
    """
    legacy = RVC_ROOT / "neko"
    if not legacy.exists() or legacy.resolve() == SONGS_DIR.resolve():
        return 0
    moved = 0
    exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".lrc"}
    try:
        for f in sorted(legacy.iterdir()):
            if not f.is_file() or f.suffix.lower() not in exts:
                continue
            dest = SONGS_DIR / f.name
            if dest.exists():
                continue  # 同名不覆盖
            try:
                shutil.move(str(f), str(dest))
                moved += 1
            except Exception as e:
                logger.warning("迁移失败 %s: %s", f.name, e)
        # 旧目录清空则移除
        if not any(legacy.iterdir()):
            legacy.rmdir()
            logger.info("旧 neko/ 目录已清空并删除")
    except Exception as e:
        logger.warning("neko/ 迁移异常: %s", e)
    if moved:
        logger.info("歌曲迁移: %d 个文件 %s → %s", moved, legacy, SONGS_DIR)
    return moved


def _cleanup_stale_files(temp_max_age_days: int = 7):
    """8.9 启动清理：删除 temp/ 中超龄文件 + RVCStudio 根下遗留的 server_*.log 死文件"""
    removed, freed = 0, 0
    now = time.time()
    cutoff = temp_max_age_days * 86400
    try:
        for f in TEMP_DIR.iterdir():
            try:
                if f.is_file() and (now - f.stat().st_mtime) > cutoff:
                    freed += f.stat().st_size
                    f.unlink()
                    removed += 1
            except Exception:
                pass
    except Exception:
        pass
    # 历史遗留的重定向日志（已无代码写入）
    for name in ("server_startup.log", "server_stderr.log", "server_stdout.log"):
        p = RVC_STUDIO_DIR / name
        try:
            if p.exists():
                freed += p.stat().st_size
                p.unlink()
                removed += 1
        except Exception:
            pass
    if removed:
        logger.info("启动清理: 删除 %d 个过期文件，释放 %.1f MB", removed, freed / 1024 / 1024)
    return removed, freed


# ═══════════════ 延迟导入 RVC 模块 ═══════════════
_rvc_import_error: str | None = None
_rvc_modules: dict[str, Any] = {}

def _import_rvc_modules():
    """延迟导入 RVC 模块（避免启动时的长时间加载）"""
    global _rvc_import_error, _rvc_modules
    if _rvc_import_error:
        raise ImportError(_rvc_import_error)
    if _rvc_modules:
        return _rvc_modules

    try:
        os.chdir(str(RVC_ROOT))

        # 设置环境
        os.environ["TEMP"] = str(TEMP_DIR)

        # 保存原始 sys.argv，RVC 的 config.py 会解析命令行参数
        # 但 RVC Studio 的参数（--host, --rvc-root, --no-gui）config.py 不认识
        # 使用 argparse.parse_known_args() 分离已知/未知参数（更健壮）
        _orig_argv = sys.argv[:]
        
        # 定义 RVC 原生支持的参数（从 RVC 的 config.py 提取）
        import argparse
        rvc_parser = argparse.ArgumentParser(add_help=False)
        rvc_parser.add_argument("--port", type=int, default=None)
        rvc_parser.add_argument("--pycmd", type=str, default=None)
        rvc_parser.add_argument("--colab", action="store_true")
        rvc_parser.add_argument("--noparallel", action="store_true")
        rvc_parser.add_argument("--noautoopen", action="store_true")
        rvc_parser.add_argument("--dml", action="store_true")
        
        # 解析：只提取 RVC 支持的参数，未知参数被忽略
        rvc_args, unknown = rvc_parser.parse_known_args(_orig_argv[1:])
        
        # 重构 sys.argv：保留 RVC 支持的参数，丢弃未知的
        _rvc_argv = [_orig_argv[0]]
        if rvc_args.port is not None:
            _rvc_argv.extend(["--port", str(rvc_args.port)])
        if rvc_args.pycmd:
            _rvc_argv.extend(["--pycmd", rvc_args.pycmd])
        if rvc_args.colab:
            _rvc_argv.append("--colab")
        if rvc_args.noparallel:
            _rvc_argv.append("--noparallel")
        if rvc_args.noautoopen:
            _rvc_argv.append("--noautoopen")
        if rvc_args.dml:
            _rvc_argv.append("--dml")
        
        sys.argv = _rvc_argv

        # 导入配置
        from configs.config import Config
        config = Config()

        # 恢复原始 sys.argv
        sys.argv = _orig_argv

        # ── Python 3.13 兼容补丁 ──
        # fairseq 在 Python 3.13 上有 dataclass mutable default 问题
        try:
            import _fairseq_compat  # noqa: F401 - 必须在导入 RVC 模块之前加载
        except ImportError:
            pass  # 非 Python 3.13 环境无需此补丁

        # 导入 VC 模块
        from infer.modules.vc.modules import VC
        vc = VC(config)

        # 导入 UVR5 模块
        from infer.modules.uvr5.modules import uvr as uvr_module

        # 导入音频工具
        from infer.lib.audio import load_audio as rvc_load_audio

        _rvc_modules = {
            "config": config,
            "vc": vc,
            "uvr": uvr_module,
            "load_audio": rvc_load_audio,
        }
        return _rvc_modules
    except Exception as e:
        _rvc_import_error = f"RVC模块导入失败: {e}\n{traceback.format_exc()}"
        raise ImportError(_rvc_import_error)




# ═══════════════ 高频噪声平滑（RVC 模型 16kHz+ 伪影抑制） ═══════════════

def _smooth_rvc_audio(audio: np.ndarray, sr: int, cutoff: float = 18000.0) -> np.ndarray:
    """轻量高频平滑：用零相位 Butterworth 低通滤除 RVC 模型高频伪影。

    RVC 模型推理后在 16-22 kHz 频段常出现嘶嘶/粗糙伪影，
    本函数用 3 阶 IIR 前向+反向（零相位）滤波做温和平滑。

    Args:
        audio:  int16 或 float32 音频数组
        sr:     采样率 (Hz)
        cutoff: 截止频率，默认 18kHz

    Returns:
        与原 audio dtype 相同的滤波后数组
    """
    if sr <= 16000:
        return audio
    if not _HAS_SCIPY_SIGNAL:
        return audio  # scipy 不可用时静默跳过
    nyq = sr / 2.0
    cutoff = min(cutoff, nyq * 0.95)
    if cutoff >= nyq * 0.97:
        return audio  # 截止太靠近 Nyquist，跳过
    try:
        sos = butter(N=3, Wn=cutoff / nyq, btype='low', output='sos')
        audio_f = audio.astype(np.float64)
        filtered = sosfiltfilt(sos, audio_f)
        return filtered.astype(audio.dtype)
    except Exception:
        return audio


# ═══════════════ 数据结构 ═══════════════

@dataclass
class TaskInfo:
    """任务信息"""
    task_id: str
    song_name: str
    model_name: str
    pitch_shift: int = 0
    auto_mix: bool = True
    # 推理参数（与 ConvertPage 一致）
    f0_method: str = "rmvpe"
    index_rate: float = 0.75
    protect: float = 0.33
    filter_radius: int = 3
    resample_sr: int = 0
    rms_mix_rate: float = 0.55
    index_path: str = ""
    status: str = "pending"  # pending, processing, completed, failed
    progress: float = 0.0
    step: str = ""
    error: str = ""
    created_at: float = field(default_factory=time.time)
    # A 端直接传入的歌词（优先级高于本地 .lrc 文件）
    lyrics_text: str = ""
    # 结果
    output_audio_path: str = ""
    output_mp3_path: str = ""
    output_vocal_path: str = ""
    lyrics: str = ""
    viseme_data: list = field(default_factory=list)
    lyric_lines: list = field(default_factory=list)  # 供 Static UI 面板使用
    mouth_open_y_data: list = field(default_factory=list)  # RMS 能量包络 mouthOpenY 时间序列
    duration_seconds: float = 0.0
    # P2: 中间预览（RVC 转换完成后、混音前的干声试听）
    preview_url: str = ""
    # P1-3: 歌词来源标记（provided/lrc/asr/placeholder）
    lyrics_source: str = ""
    # P2: 多模型对比（kind="compare" 时使用）
    kind: str = "sing"  # sing / compare
    compare_models: list = field(default_factory=list)
    compare_results: list = field(default_factory=list)  # [{model, url, error}]
    clip_seconds: int = 30
    # P2: 音效后处理预设（none = 跳过）
    postprocess: str = "none"
    # S2: 取消令牌 — process_song/process_compare 周期性检查此标志可提前退出
    cancel_requested: bool = False


# ═══════════════ P2: 音效后处理预设（ffmpeg 滤镜链，零新依赖） ═══════════════
# 傻瓜化设计：只暴露预设 key，滤镜参数集中在此维护。
# loudnorm 统一收尾做响度归一（EBU R128, -14 LUFS 流媒体标准）。
POSTPROCESS_PRESETS: dict[str, dict] = {
    "none": {
        "label": "无",
        "description": "不做音效处理，仅做响度归一",
        "filters": "loudnorm=I=-14:TP=-1.5:LRA=11",
    },
    "studio": {
        "label": "录音棚",
        "description": "轻降噪 + 高频提亮 + 压缩 + 响度归一，人声更干净紧实",
        "filters": (
            "afftdn=nr=10:nf=-25,"
            "equalizer=f=3000:t=q:w=1:g=2,"
            "acompressor=threshold=-18dB:ratio=3:attack=20:release=250,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
    "live": {
        "label": "现场",
        "description": "轻混响 + 空气感高频，模拟舞台现场氛围",
        "filters": (
            "aecho=0.8:0.9:40|80:0.25|0.15,"
            "equalizer=f=8000:t=q:w=1:g=1.5,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
    "ktv": {
        "label": "KTV",
        "description": "较重混响 + 低频增强，经典 KTV 话筒效果",
        "filters": (
            "aecho=0.8:0.88:60|120:0.3|0.2,"
            "bass=g=2,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
    "bright": {
        "label": "明亮",
        "description": "高频整体提升，声音更清脆通透",
        "filters": (
            "treble=g=3,"
            "equalizer=f=10000:t=q:w=2:g=2,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
    "warm": {
        "label": "温暖",
        "description": "低频增强 + 高频微收，声音更厚实柔和",
        "filters": (
            "bass=g=3,"
            "equalizer=f=250:t=q:w=1:g=1.5,"
            "treble=g=-1,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
    "denoise": {
        "label": "纯净",
        "description": "强降噪 + 响度归一，最大程度去除底噪",
        "filters": (
            "afftdn=nr=20:nf=-30,"
            "loudnorm=I=-14:TP=-1.5:LRA=11"
        ),
    },
}



@dataclass
class StudioState:
    """Studio 全局状态"""
    models: list[str] = field(default_factory=list)
    tasks: dict[str, TaskInfo] = field(default_factory=dict)
    processing: bool = False
    rvc_ready: bool = False
    rvc_error: str = ""
    # P1: 演唱任务排队队列（存 task_id，FIFO）
    task_queue: list = field(default_factory=list)
    uvr_ready: bool = False


state = StudioState()
_server_start_time: float = 0.0
_API_PORT: int = 19877  # 由 main() 中的 args.port 覆盖


# ═══════════════ 歌词解析 ═══════════════

# 音素到 viseme 映射（简化版，基于常见中文发音）
PHONEME_TO_VISEME = {
    # 开口音
    "a": "aa", "ia": "aa", "ua": "aa",
    # 齐齿音
    "i": "ih", "yi": "ih",
    # 合口音
    "u": "uw", "wu": "uw",
    # 撮口音
    "v": "uw", "yu": "uw", "y": "uw",
    # 前鼻音
    "an": "aa", "en": "eh",
    # 后鼻音
    "ang": "aa", "eng": "eh",
    # 其他
    "o": "oh", "e": "eh", "er": "er",
    "ai": "aa", "ei": "eh", "ao": "aa", "ou": "oh",
    # 辅音（闭嘴或接近闭嘴）
    "b": "pp", "p": "pp", "m": "pp",
    "f": "ff", "d": "dd", "t": "dd",
    "n": "nn", "l": "nn",
    "g": "kk", "k": "kk", "h": "kk",
    "j": "ch", "q": "ch", "x": "ch",
    "zh": "ch", "ch": "ch", "sh": "ch", "r": "ch",
    "z": "ss", "c": "ss", "s": "ss",
}


# Viseme 到 Live2D 参数映射
VISEME_TO_LIVE2D = {
    "aa": {"ParamMouthOpenY": 0.8, "ParamMouthForm": 0.3},
    "ih": {"ParamMouthOpenY": 0.4, "ParamMouthForm": 0.8},
    "uw": {"ParamMouthOpenY": 0.3, "ParamMouthForm": 0.5},
    "eh": {"ParamMouthOpenY": 0.5, "ParamMouthForm": 0.6},
    "oh": {"ParamMouthOpenY": 0.6, "ParamMouthForm": 0.4},
    "er": {"ParamMouthOpenY": 0.5, "ParamMouthForm": 0.5},
    "pp": {"ParamMouthOpenY": 0.05, "ParamMouthForm": 0.0},
    "ff": {"ParamMouthOpenY": 0.1, "ParamMouthForm": 0.2},
    "dd": {"ParamMouthOpenY": 0.1, "ParamMouthForm": 0.1},
    "nn": {"ParamMouthOpenY": 0.15, "ParamMouthForm": 0.1},
    "kk": {"ParamMouthOpenY": 0.2, "ParamMouthForm": 0.3},
    "ch": {"ParamMouthOpenY": 0.25, "ParamMouthForm": 0.6},
    "ss": {"ParamMouthOpenY": 0.15, "ParamMouthForm": 0.4},
}


def parse_lrc_lyrics(lrc_text: str) -> list[dict]:
    """解析 LRC 格式歌词
    
    返回: [{"time": float(秒), "text": "歌词"}, ...]
    """
    import re
    lines = []
    pattern = re.compile(r'\[(\d+):(\d+(?:\.\d+)?)\](.*)')

    for line_text in lrc_text.strip().split("\n"):
        match = pattern.match(line_text.strip())
        if match:
            minutes = int(match.group(1))
            seconds = float(match.group(2))
            text = match.group(3).strip()
            if text:
                time_sec = minutes * 60 + seconds
                lines.append({"time": time_sec, "text": text})

    lines.sort(key=lambda x: x["time"])
    return lines


# ═══════════════════ mouthOpenY RMS 能量包络 ═══════════════════
MOUTH_FPS = 30  # 口型帧率


def _compute_mouth_open_y(audio_data: np.ndarray, sr: int,
                          fps: int = MOUTH_FPS) -> list[dict]:
    """从音频波形计算 RMS 能量包络，映射为 mouthOpenY 时间序列。

    算法：
    1. 按 fps 分帧（每帧= sr/fps 个采样点）
    2. 每帧求 RMS = sqrt(mean(x²))
    3. 对数域平滑，映射到 0.0-1.0（静音→0, 峰值→1）

    Returns:
        [{"time": 0.0, "value": 0.52}, {"time": 0.033, "value": 0.48}, ...]
    """
    if audio_data is None or len(audio_data) == 0:
        return []

    frame_length = max(1, sr // fps)
    num_frames = len(audio_data) // frame_length
    if num_frames < 1:
        return []

    rms_values = np.zeros(num_frames, dtype=np.float64)
    for i in range(num_frames):
        chunk = audio_data[i * frame_length:(i + 1) * frame_length]
        rms = np.sqrt(np.mean(np.square(chunk.astype(np.float64))))
        rms_values[i] = rms

    # 用 dbFS 风格的对数映射：避免静音段被压得过死
    epsilon = 1e-8
    rms_db = 20 * np.log10(np.maximum(rms_values, epsilon))
    db_min = np.min(rms_db)
    db_max = np.max(rms_db)
    db_range = db_max - db_min
    if db_range < 1.0:
        # 整体音量太平，用线性映射兜底
        raw_max = np.max(rms_values)
        if raw_max < 1e-5:
            return [{"time": i / fps, "value": 0.3} for i in range(num_frames)]
        normalized = rms_values / raw_max
    else:
        # 对数域归一化到 0-1，再压到一个合理区间 [0.08, 1.0]
        normalized = (rms_db - db_min) / db_range
        normalized = 0.08 + normalized * 0.92

    # 简单移动平均平滑
    window = max(1, fps // 10)  # ~100ms 窗口
    if window > 1:
        kernel = np.ones(window) / window
        normalized = np.convolve(normalized, kernel, mode="same")

    result = []
    for i in range(num_frames):
        t = i / fps
        val = float(np.clip(normalized[i], 0.0, 1.0))
        result.append({"time": round(t, 3), "value": round(val, 4)})
    return result


def generate_viseme_from_text(text: str, duration: float) -> list[dict]:
    """从文本生成简单的 viseme 口型数据
    
    每个字符生成一个 viseme 时间点，默认用开口音
    """
    if not text or duration <= 0:
        return []

    chars = list(text.replace(" ", "").replace("\n", ""))
    if not chars:
        return []

    visemes = []
    char_duration = duration / len(chars)

    for i, char in enumerate(chars):
        start_time = i * char_duration
        # 简单判断：中文字符用开口，标点用闭嘴
        if '\u4e00' <= char <= '\u9fff' or '\u3040' <= char <= '\u30ff':
            viseme = "aa"  # 默认开口
        else:
            viseme = "pp"  # 标点闭嘴

        visemes.append({
            "time": round(start_time, 3),
            "char": char,
            "viseme": viseme,
            "params": VISEME_TO_LIVE2D.get(viseme, VISEME_TO_LIVE2D["aa"]),
        })

    return visemes


def _text_to_visemes(text: str, total_ms: int) -> list[dict]:
    """文本转简化 viseme 口型序列（供 Static UI 面板使用）。

    返回格式：[{"time_ms": int, "viseme": int}, ...]
    viseme 级别：0=闭嘴, 1=微张, 2=半开, 3=全开
    """
    if not text or total_ms <= 0:
        return [{"time_ms": 0, "viseme": 0}]

    chars = list(text)
    # 开口音字符
    open_chars = set("啊阿呀哈哇哦噢嗷安昂a")
    half_open = set("呢了得着个可和么呢格eou")
    step_ms = max(total_ms // len(chars), 50)  # 每个字符至少 50ms

    visemes = []
    for i, c in enumerate(chars):
        if c in open_chars:
            v = 3
        elif c in half_open:
            v = 2
        elif c.strip():
            v = 1
        else:
            v = 0
        visemes.append({"time_ms": i * step_ms, "viseme": v})

    visemes.append({"time_ms": total_ms, "viseme": 0})  # 结束闭嘴
    return visemes


def _build_lyric_lines(lyrics_text: str, total_duration_ms: float) -> list[dict]:
    """把歌词文本转成带时间戳的行列表（供 Static UI 面板使用）。

    返回格式：
    [{
        "text": str,
        "line_num": int,
        "start_ms": int,
        "end_ms": int,
        "duration_ms": int,
        "visemes": [{"time_ms": int, "viseme": int}, ...],
    }, ...]
    """
    if not lyrics_text or total_duration_ms <= 0:
        return []

    lines = [l.strip() for l in lyrics_text.split("\n") if l.strip()]
    if not lines:
        return []

    line_duration = total_duration_ms / len(lines)
    result = []
    elapsed = 0.0

    for i, line in enumerate(lines):
        start = round(elapsed)
        end = round(elapsed + line_duration)
        result.append({
            "text": line,
            "line_num": i + 1,
            "start_ms": start,
            "end_ms": end,
            "duration_ms": round(line_duration),
            "visemes": _text_to_visemes(line, round(line_duration)),
        })
        elapsed += line_duration

    return result


# ═══════════════ RVC 引擎 ═══════════════

class RvcEngine:
    """RVC 推理引擎封装

    P1-2 性能优化：
      - 模型常驻显存缓存：同名模型跳过重复加载（首唱后提速 5-15 秒/次）
      - 索引路径缓存：避免每次全盘 rglob 扫描
      - unload_model()：手动/闲置释放 GPU 显存，为 NEKO Live2D 渲染让路
    """

    def __init__(self):
        self._vc = None
        self._config = None
        self._ready = False
        self._error = ""
        # ── P1-2: 性能优化状态 ──
        self._loaded_model: str = ""            # 当前常驻显存的模型文件名（.pth）
        self._index_cache: dict[str, str] = {}  # model_stem -> index 文件路径
        self._last_used_ts: float = 0.0         # 最近一次推理时间（供闲置卸载）
        self._model_lock = threading.Lock()     # 模型加载/卸载互斥（线程池中执行）

    @property
    def ready(self) -> bool:
        return self._ready

    @property
    def error(self) -> str:
        return self._error

    @property
    def loaded_model(self) -> str:
        """当前常驻显存的模型名（空串表示未加载）"""
        return self._loaded_model

    @property
    def last_used_ts(self) -> float:
        return self._last_used_ts

    def initialize(self):
        """初始化 RVC 引擎（加载模型等，可能较慢）"""
        try:
            modules = _import_rvc_modules()
            self._vc = modules["vc"]
            self._config = modules["config"]
            self._ready = True
            state.rvc_ready = True
            logger.info("RVC 引擎初始化完成")
        except Exception as e:
            self._error = str(e)
            state.rvc_error = self._error
            logger.error("RVC 引擎初始化失败: %s", e)

    def convert_voice(
        self,
        input_audio_path: str,
        model_name: str,
        pitch_shift: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.75,
        protect: float = 0.33,
        filter_radius: int = 3,
        resample_sr: int = 0,
        rms_mix_rate: float = 0.55,
        f0_file: str | None = None,
        index_path_override: str | None = None,
    ) -> tuple[int, np.ndarray] | None:
        """音色转换

        Returns:
            (采样率, 音频数据) 或 None
        """
        if not self._ready:
            raise RuntimeError("RVC 引擎未初始化")

        # 防御：model_name 为空或 None
        if not model_name:
            raise ValueError("模型名称不能为空，请指定一个有效的模型名称")

        # 获取模型路径
        # 如果 model_name 已带 .pth 后缀则直接用，否则自动追加
        model_name_pth = model_name if model_name.endswith(".pth") else f"{model_name}.pth"
        model_path = WEIGHTS_DIR / model_name_pth
        if not model_path.exists():
            available = [p.stem for p in WEIGHTS_DIR.glob("*.pth")]
            raise FileNotFoundError(
                f"模型文件不存在: {model_path}\n"
                f"可用模型: {', '.join(available[:10])}"
            )

        # 获取索引路径（P1-2: 带缓存，避免每次全盘 rglob 扫描）
        if index_path_override and Path(index_path_override).exists():
            index_path = index_path_override
        else:
            model_stem = model_name_pth.replace(".pth", "")
            cached = self._index_cache.get(model_stem)
            if cached and Path(cached).exists():
                index_path = cached
            else:
                index_path = None
                for idx_file in INDEX_DIR.rglob(f"*{model_stem}*v2*.index"):
                    if "added_" in idx_file.name:
                        index_path = str(idx_file)
                        break
                if index_path:
                    self._index_cache[model_stem] = index_path

        # 模型常驻显存缓存 — 同名模型跳过重复加载（省 5-15 秒/次）
        # 注：convert_voice 通过 asyncio.to_thread 调用，已在独立线程中执行，
        # 可直接同步调用 _load_model_if_needed，无需再嵌套 run_in_executor
        self._load_model_if_needed(model_name_pth, model_name)
        self._last_used_ts = time.time()

        # 使用 VC 模块进行推理
        try:
            result = self._vc.vc_single(
                sid=0,
                input_audio_path=input_audio_path,
                f0_up_key=pitch_shift,
                f0_file=f0_file,
                f0_method=f0_method,
                file_index=index_path or "",
                file_index2="",
                index_rate=index_rate,
                filter_radius=filter_radius,
                resample_sr=resample_sr,
                rms_mix_rate=rms_mix_rate,
                protect=protect,
            )
            info, audio_data = result
            if audio_data and audio_data[1] is not None:
                sr, audio = audio_data
                # 高频平滑：抑制 RVC 模型 16kHz+ 嘶嘶/粗糙伪影
                audio = _smooth_rvc_audio(audio, sr)
                return (sr, audio)
            else:
                raise RuntimeError(f"转换失败: {info}")
        except Exception as e:
            raise RuntimeError(f"RVC 推理失败: {e}")

    def _load_model_if_needed(self, model_name_pth: str, model_name: str) -> None:
        """线程安全地按需加载模型（在 run_in_executor 的线程中调用）"""
        with self._model_lock:
            if self._loaded_model == model_name_pth:
                logger.debug("模型缓存命中，跳过加载: %s", model_name_pth)
                return
            try:
                t0 = time.time()
                self._vc.get_vc(model_name_pth)
                self._loaded_model = model_name_pth
                logger.info("模型已加载至显存: %s (%.1fs)", model_name_pth, time.time() - t0)
            except Exception as e:
                self._loaded_model = ""
                raise RuntimeError(f"模型加载失败 ({model_name}): {e}") from e

    def unload_model(self) -> bool:
        """卸载当前常驻显存的模型，释放 GPU 显存（为 NEKO Live2D 渲染让路）

        Returns:
            True 表示实际执行了卸载，False 表示本来就没有已加载模型
        """
        with self._model_lock:
            if not self._loaded_model:
                return False
            model_name = self._loaded_model
            try:
                # RVC 的 VC.get_vc 传入空串/None 时走"清理协议"，释放 net_g/hubert
                if self._vc is not None:
                    try:
                        self._vc.get_vc("")
                    except Exception:
                        # 某些版本不支持空串清理协议，手动置空内部引用
                        for attr in ("net_g", "hubert_model", "pipeline", "cpt"):
                            if hasattr(self._vc, attr):
                                try:
                                    setattr(self._vc, attr, None)
                                except Exception:
                                    pass
                self._loaded_model = ""
            except Exception as e:
                logger.warning("卸载模型时出现异常（继续清理显存）: %s", e)
                self._loaded_model = ""
            # 强制回收 GPU 显存
            try:
                import gc
                gc.collect()
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception as e:
                logger.debug("empty_cache 失败（可能无 CUDA）: %s", e)
            logger.info("模型已从显存卸载: %s", model_name)
            return True

    def maybe_idle_unload(self, idle_seconds: float = 300.0) -> bool:
        """若引擎闲置超过 idle_seconds 且未在处理任务，则自动卸载模型"""
        if not self._loaded_model or state.processing:
            return False
        if self._last_used_ts and (time.time() - self._last_used_ts) > idle_seconds:
            logger.info("引擎闲置 %.0f 秒，自动卸载模型释放显存", time.time() - self._last_used_ts)
            return self.unload_model()
        return False

    def separate_vocals(
        self,
        input_audio_path: str,
        output_dir: str,
        model_name: str = "HP5_only_main_vocal",
        agg: int = 10,
        format0: str = "wav",
        vocal_root: str | None = None,
        ins_root: str | None = None,
    ) -> dict:
        """UVR5 人声分离

        重要修复：UVR5 的 uvr() 会处理 inp_root 目录下的**所有音频文件**，
        所以必须把目标文件复制到单独的临时目录中，避免处理无关文件。
        """
        if not self._ready:
            raise RuntimeError("RVC 引擎未初始化")

        modules = _import_rvc_modules()
        uvr_func = modules["uvr"]

        # ── 创建临时隔离目录 ──
        temp_dir = Path(output_dir) / f"_uvr5_temp_{uuid.uuid4().hex[:8]}"

        try:
            temp_dir.mkdir(parents=True, exist_ok=True)

            inp = Path(input_audio_path)
            base_name = inp.stem

            # 输出目录优先级: 用户指定 > 自动生成
            vocal_dir = Path(vocal_root) if vocal_root else (Path(output_dir) / f"{base_name}_vocal")
            inst_dir = Path(ins_root) if ins_root else (Path(output_dir) / f"{base_name}_instrument")
            vocal_dir.mkdir(parents=True, exist_ok=True)
            inst_dir.mkdir(parents=True, exist_ok=True)

            # 复制目标音频到临时隔离目录
            if inp.is_file():
                temp_audio = temp_dir / inp.name
                shutil.copy2(str(inp), str(temp_audio))
                inp_root = str(temp_dir)
                paths = [str(temp_audio)]
            elif inp.is_dir():
                # 如果输入本身是目录，仍然复制所有音频文件到临时目录
                for audio_ext in ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a"):
                    for f in Path(inp).glob(audio_ext):
                        shutil.copy2(str(f), str(temp_dir / f.name))
                inp_root = str(temp_dir)
                paths = []
            else:
                raise FileNotFoundError(f"输入路径不存在: {input_audio_path}")

            # 调用 UVR5 — 此时它只会处理临时目录里的目标文件
            list(uvr_func(
                model_name=model_name,
                inp_root=inp_root,
                save_root_vocal=str(vocal_dir),
                paths=paths,
                save_root_ins=str(inst_dir),
                agg=agg,
                format0=format0,
            ))

            # 查找输出文件
            vocal_file = next(vocal_dir.glob(f"*{base_name}*vocal*.{format0}"), None) or \
                         next(vocal_dir.glob(f"*{base_name}*.{format0}"), None)
            inst_file = next(inst_dir.glob(f"*{base_name}*instrument*.{format0}"), None) or \
                        next(inst_dir.glob(f"*{base_name}*.{format0}"), None)

            if not vocal_file and not inst_file:
                # 回退：在子目录里查找任何文件
                vocal_file = next(vocal_dir.glob(f"*.{format0}"), None) or next(vocal_dir.glob("*.wav"), None)
                inst_file = next(inst_dir.glob(f"*.{format0}"), None) or next(inst_dir.glob("*.wav"), None)

            return {
                "vocal": str(vocal_file) if vocal_file else "",
                "instrument": str(inst_file) if inst_file else "",
            }
        except Exception as e:
            raise RuntimeError(f"人声分离失败: {e}")
        finally:
            # 清理临时目录（无论成功失败都清理）
            shutil.rmtree(temp_dir, ignore_errors=True)

    def mix_audio(self, vocal_path: str, instrument_path: str, output_path: str):
        """混合人声和伴奏"""
        vocal, sr1 = librosa.load(vocal_path, sr=None, mono=True)
        inst, sr2 = librosa.load(instrument_path, sr=None, mono=True)

        if len(vocal) == 0 or len(inst) == 0:
            raise ValueError("混音失败: 人声或伴奏音频为空")

        # 统一采样率
        target_sr = min(sr1, sr2)
        if sr1 != target_sr:
            vocal = librosa.resample(y=vocal, orig_sr=sr1, target_sr=target_sr)
        if sr2 != target_sr:
            inst = librosa.resample(y=inst, orig_sr=sr2, target_sr=target_sr)

        # 对齐长度
        min_len = min(len(vocal), len(inst))
        vocal = vocal[:min_len]
        inst = inst[:min_len]

        # 混合（人声 88%，伴奏 72%）— 人声突出、伴奏衬托的翻唱风格
        mixed = vocal * 0.88 + inst * 0.72

        # 防止削波
        max_val = np.abs(mixed).max()
        if max_val > 0.99:
            mixed = mixed / max_val * 0.95

        sf.write(output_path, mixed, target_sr)
        return output_path

    def scan_models(self) -> list[str]:
        """扫描可用模型"""
        models = []
        if WEIGHTS_DIR.exists():
            for pth_file in WEIGHTS_DIR.glob("*.pth"):
                # 过滤掉训练中间文件（如 mi-test_e5_s305.pth）
                name = pth_file.stem
                # 注意：pth_file.stem 已去掉扩展名，name 不可能以 .pth 结尾
                # 判断逻辑：不含 _e数字 的是最终模型
                if not any(
                    part.startswith("e") and part[1:].isdigit()
                    for part in name.split("_")
                ):
                    models.append(name)
        return sorted(models)


# 全局引擎实例
engine = RvcEngine()


# ═══════════════ 歌曲处理管线 ═══════════════

def _source_fingerprint(path: Path) -> str:
    """源文件指纹：路径+大小+修改时间 的 md5（避免读全文件，快）"""
    st = path.stat()
    raw = f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode("utf-8")
    return hashlib.md5(raw).hexdigest()[:16]


def _uvr5_cache_dir() -> Path:
    d = TEMP_DIR / "uvr5_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _uvr5_cache_lookup(src: Path) -> dict | None:
    """查找 UVR5 分离缓存。命中返回 {"vocal": ..., "instrument": ...}"""
    try:
        fp = _source_fingerprint(src)
    except OSError:
        return None
    cache_dir = _uvr5_cache_dir()
    vocal = cache_dir / f"{fp}_vocal.wav"
    inst = cache_dir / f"{fp}_instrument.wav"
    if vocal.exists() and vocal.stat().st_size > 0:
        return {
            "vocal": str(vocal),
            "instrument": str(inst) if inst.exists() and inst.stat().st_size > 0 else "",
        }
    return None


def _uvr5_cache_store(src: Path, vocal_path: str, inst_path: str):
    """将 UVR5 分离结果写入缓存（复制文件）"""
    try:
        fp = _source_fingerprint(src)
        cache_dir = _uvr5_cache_dir()
        if vocal_path and Path(vocal_path).exists():
            shutil.copy2(vocal_path, str(cache_dir / f"{fp}_vocal.wav"))
        if inst_path and Path(inst_path).exists():
            shutil.copy2(inst_path, str(cache_dir / f"{fp}_instrument.wav"))
        # 缓存上限：保留最近 20 组（40 个文件），按修改时间清理
        files = sorted(cache_dir.glob("*.wav"), key=lambda f: f.stat().st_mtime, reverse=True)
        for old in files[40:]:
            try:
                old.unlink()
            except OSError:
                pass
    except Exception as e:
        logger.debug("UVR5 缓存写入失败（非致命）: %s", e)


# ── P1-3: ASR 歌词自动提取（faster-whisper 优先，openai-whisper 兜底）──

_ASR_MODEL = None
_ASR_MODEL_LOCK = threading.Lock()
_ASR_BACKEND = ""  # "faster-whisper" | "whisper" | ""


def _get_asr_model():
    """懒加载 ASR 模型（进程内单例）。返回 (backend, model) 或 (\"\", None)"""
    global _ASR_MODEL, _ASR_BACKEND
    if _ASR_MODEL is not None:
        return _ASR_BACKEND, _ASR_MODEL
    with _ASR_MODEL_LOCK:
        if _ASR_MODEL is not None:
            return _ASR_BACKEND, _ASR_MODEL
        # 优先 faster-whisper（CTranslate2，显存友好、速度快）
        try:
            from faster_whisper import WhisperModel
            try:
                import torch
                _gpu_available = torch.cuda.is_available()
            except Exception:
                _gpu_available = False

            # 先尝试 GPU（PyTorch CUDA 可用不代表 cublas64_12.dll 存在）
            if _gpu_available:
                try:
                    model = WhisperModel("small", device="cuda", compute_type="float16")
                    # —— GPU 验证：fast-whisper 模型对象构造时不触发 cublas，
                    #    先用 1 秒静默音频跑一次实际推理，确认 cublas64_12.dll 真正可用 ——
                    try:
                        import numpy as np
                        _dummy = np.zeros(16000, dtype=np.float32)
                        list(model.transcribe(_dummy, beam_size=1)[0])
                        logger.debug("faster-whisper GPU 推理验证通过 (cublas OK)")
                    except Exception as infer_err:
                        cublas_msg = str(infer_err)
                        if "cublas" in cublas_msg.lower() or "cannot be loaded" in cublas_msg:
                            logger.warning(
                                "faster-whisper GPU 推理失败（cublas64_12.dll 缺失，降级 CPU）"
                            )
                        else:
                            logger.warning(
                                "faster-whisper GPU 推理验证失败（降级 CPU）: %s", infer_err
                            )
                        raise infer_err  # 抛到外层进入 CPU fallback
                    _ASR_MODEL, _ASR_BACKEND = model, "faster-whisper"
                    logger.info("ASR 已加载 faster-whisper small (cuda/float16)")
                    return _ASR_BACKEND, _ASR_MODEL
                except Exception as gpu_err:
                    logger.warning("faster-whisper GPU 加载失败（降级 CPU）: %s", gpu_err)

            # GPU 不可用或加载失败 → CPU
            model = WhisperModel("small", device="cpu", compute_type="int8")
            _ASR_MODEL, _ASR_BACKEND = model, "faster-whisper"
            logger.info("ASR 已加载 faster-whisper small (cpu/int8)")
            return _ASR_BACKEND, _ASR_MODEL
        except ImportError:
            pass
        except Exception as e:
            logger.warning("faster-whisper 加载失败: %s", e)
        # 兜底 openai-whisper
        try:
            import whisper as _openai_whisper
            model = _openai_whisper.load_model("small")
            _ASR_MODEL, _ASR_BACKEND = model, "whisper"
            logger.info("ASR 已加载 openai-whisper small")
            return _ASR_BACKEND, _ASR_MODEL
        except ImportError:
            logger.info("未安装 faster-whisper / openai-whisper，跳过 ASR 歌词提取"
                        "（pip install faster-whisper 可启用）")
        except Exception as e:
            logger.warning("openai-whisper 加载失败: %s", e)
        return "", None


def _asr_transcribe_vocal(vocal_path: str) -> list[dict]:
    """对分离后的人声做 ASR，返回带时间戳的歌词段落

    Returns:
        [{"time": 开始秒, "end": 结束秒, "text": "歌词"}, ...]；不可用时返回 []
    """
    backend, model = _get_asr_model()
    if not model:
        return []
    lines: list[dict] = []
    try:
        if backend == "faster-whisper":
            segments, _info = model.transcribe(
                vocal_path,
                vad_filter=True,           # 过滤纯伴奏/静音段
                beam_size=5,
            )
            for seg in segments:
                text = seg.text.strip()
                if text:
                    lines.append({"time": round(seg.start, 2), "end": round(seg.end, 2), "text": text})
        else:  # openai-whisper
            result = model.transcribe(vocal_path)
            for seg in result.get("segments", []):
                text = str(seg.get("text", "")).strip()
                if text:
                    lines.append({
                        "time": round(float(seg.get("start", 0)), 2),
                        "end": round(float(seg.get("end", 0)), 2),
                        "text": text,
                    })
    except Exception as e:
        # ── 兜底重试：GPU 测试推理可能通过但真实长音频仍然缺 cublas ──
        err_str_lower = str(e).lower()
        if ("cublas" in err_str_lower or "cannot be loaded" in err_str_lower) and backend != "whisper":
            logger.warning("GPU 转录失败，降级 CPU 重试: %s", e)
            global _ASR_MODEL, _ASR_BACKEND
            _ASR_MODEL, _ASR_BACKEND = None, ""
            backend2, model2 = _get_asr_model()
            if model2 and backend2:
                return _asr_transcribe_vocal(vocal_path)
        logger.warning("ASR 转录失败（降级为占位歌词）: %s", e)
        return []
    logger.info("ASR 转录完成: %d 段 (%s)", len(lines), backend)
    return lines


def _asr_lines_to_lrc(lines: list[dict], song_name: str) -> str:
    """把 ASR 段落转成标准 LRC 文本（供缓存复用）"""
    out = [f"[ti:{song_name}]", "[by:RVC Studio ASR]"]
    for ln in lines:
        t = float(ln.get("time", 0))
        minutes = int(t // 60)
        seconds = t - minutes * 60
        out.append(f"[{minutes:02d}:{seconds:05.2f}]{ln['text']}")
    return "\n".join(out)


# ── 搜索别名缓存（跨语言歌名映射：中文搜索词 → 日文/英文保存名）──
_SEARCH_ALIASES: dict[str, str] = {}
_ALIASES_FILE = SONGS_DIR / ".song_aliases.json"


def _load_search_aliases() -> dict[str, str]:
    """从 JSON 文件加载搜索别名映射"""
    if _ALIASES_FILE.exists():
        try:
            with open(_ALIASES_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_search_alias(query_name: str, saved_name: str):
    """保存搜索词→保存名的映射，供后续 sing_song 模糊匹配使用"""
    key = query_name.lower().strip()
    val = saved_name.lower().strip()
    if not key or not val or key == val:
        return
    global _SEARCH_ALIASES
    _SEARCH_ALIASES = _load_search_aliases()
    _SEARCH_ALIASES[key] = val
    try:
        with open(_ALIASES_FILE, "w", encoding="utf-8") as f:
            json.dump(_SEARCH_ALIASES, f, ensure_ascii=False, indent=2)
        logger.info("📝 别名已保存: %s → %s", key, val)
    except Exception as e:
        logger.debug("别名保存失败: %s", e)


def _find_song_file(song_name: str) -> tuple[Path | None, list[str]]:
    """按歌曲名在 songs/ 歌曲库查找音频文件（三级匹配 + 别名缓存）。

    返回 (匹配文件, 可用歌曲名列表)。找不到时匹配文件为 None。
    策略：严格按歌曲名匹配，绝不用随机文件替代，避免张冠李戴。
    """
    neko_dir = SONGS_DIR
    audio_exts = (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4")

    song_name_lower = song_name.lower().strip()

    # Step 0: 搜索别名缓存（如中文搜索「怪物之歌」→ 日文保存名「バケモノの唄」）
    global _SEARCH_ALIASES
    if not _SEARCH_ALIASES:
        _SEARCH_ALIASES = _load_search_aliases()
    if song_name_lower in _SEARCH_ALIASES:
        lookup = _SEARCH_ALIASES[song_name_lower]
        song_files = [
            f for f in neko_dir.glob("*")
            if f.is_file() and f.suffix.lower() in audio_exts
            and f.stem.lower() == lookup
        ]
        if song_files:
            logger.info("📝 别名命中: 「%s」→「%s」", song_name, song_files[0].stem)
            return song_files[0], []

    # Step 1: 精确匹配 — 文件名包含歌曲名的所有音频文件
    song_files = [
        f for f in neko_dir.glob("*")
        if f.is_file() and f.suffix.lower() in audio_exts
        and song_name_lower in f.stem.lower()
    ]

    # Step 2: 精确匹配不到时，把歌曲名拆词再匹配（如"周杰伦-青花瓷"匹配"青花瓷"）
    if not song_files:
        name_parts = song_name_lower.replace("-", " ").replace("_", " ").replace("·", " ").split()
        name_parts = [p for p in name_parts if len(p) >= 2]  # 过滤太短的词，避免过度匹配
        if name_parts:
            song_files = [
                f for f in neko_dir.glob("*")
                if f.is_file() and f.suffix.lower() in audio_exts
                and all(part in f.stem.lower() for part in name_parts)
            ]

    if not song_files:
        available = [f.stem for f in sorted(neko_dir.glob("*"))
                     if f.is_file() and f.suffix.lower() in audio_exts]
        return None, available

    # 多个匹配时取文件名最短的（最可能精准匹配）
    song_files.sort(key=lambda f: len(f.stem))
    return song_files[0], []


async def process_song(task: TaskInfo):
    """完整的歌曲处理管线"""
    task.status = "processing"
    state.processing = True
    vocal_path = inst_path = input_audio = asr_future = None  # finally 块统一清理/取消

    try:
        # Step 1: 加载或使用已有音频
        task.step = "准备音频"
        task.progress = 5

        input_audio = TEMP_DIR / f"{task.task_id}_input.wav"

        # ─── 查找歌曲文件（两级匹配，见 _find_song_file）───
        neko_dir = SONGS_DIR
        src, available = _find_song_file(task.song_name)

        if src is None:
            # 严格模式：找不到匹配文件就报错，绝不用随机文件替代
            task.status = "failed"
            task.error = (
                f"未找到歌曲《{task.song_name}》的音频文件。\n"
                f"请通过 search_and_download_song 自动从网络下载，或手动将音频放入：\n"
                f"  {neko_dir}/\n"
                f"支持格式：wav, mp3, flac, m4a, ogg, mp4\n"
                + (f"\n当前已有歌曲：\n  " + "\n  ".join(available[:20]) if available else "\n（目录为空，将自动联网下载）")
            )
            state.processing = False
            return

        logger.info("找到歌曲: %s (匹配关键词: %s)", src.name, task.song_name)

        
        if src.suffix.lower() == ".mp4":
            # 需要提取音频
            import av
            container = av.open(str(src))
            try:
                audio_stream = container.streams.audio[0]
                resampler = av.audio.resampler.AudioResampler(
                    format="s16", layout="mono", rate=44100
                )
                frames = []
                for frame in container.decode(audio_stream):
                    for resampled in resampler.resample(frame):
                        frames.append(resampled.to_ndarray())
                if frames:
                    audio_data = np.concatenate(frames).flatten().astype(np.float32) / 32768.0
                    sf.write(str(input_audio), audio_data, 44100)
            finally:
                container.close()
        else:
            shutil.copy(str(src), str(input_audio))

        # Step 2: UVR5 人声分离（带结果缓存：同一源文件重唱直接命中，省 1-3 分钟）
        task.step = "人声分离"
        task.progress = 15

        vocal_path = TEMP_DIR / f"{task.task_id}_vocal.wav"
        inst_path = TEMP_DIR / f"{task.task_id}_instrument.wav"

        cached_sep = _uvr5_cache_lookup(src)
        if cached_sep:
            shutil.copy(cached_sep["vocal"], str(vocal_path))
            if cached_sep.get("instrument"):
                shutil.copy(cached_sep["instrument"], str(inst_path))
            logger.info("UVR5 缓存命中，跳过人声分离: %s", src.name)
            task.step = "人声分离(缓存命中)"
        else:
            try:
                # 重要：使用原始源文件路径（src）而非 temp 副本，
                # 因为 UVR5 内部会基于输入文件的父目录来搜索文件
                sep_result = await asyncio.to_thread(
                    engine.separate_vocals,
                    str(src),       # ← 使用原始路径，不用 input_audio (temp 副本)
                    str(TEMP_DIR),
                )
                if sep_result.get("vocal") and Path(sep_result["vocal"]).exists():
                    shutil.copy(sep_result["vocal"], str(vocal_path))
                    logger.info("UVR5 分离成功: vocal=%s", sep_result["vocal"])
                else:
                    # UVR5 返回空结果，降级使用原始音频
                    logger.warning("UVR5 未返回有效 vocal 文件，使用原始音频")
                    shutil.copy(str(input_audio), str(vocal_path))

                if sep_result.get("instrument") and Path(sep_result["instrument"]).exists():
                    shutil.copy(sep_result["instrument"], str(inst_path))

                # 写入缓存（仅当分离真正成功时）
                if sep_result.get("vocal") and Path(sep_result["vocal"]).exists():
                    _uvr5_cache_store(src, str(vocal_path), str(inst_path) if inst_path.exists() else "")
            except Exception as e:
                # UVR5 异常时，使用原始音频作为人声
                logger.warning("UVR5 分离失败，使用原始音频: %s", e)
                shutil.copy(str(input_audio), str(vocal_path))

        task.progress = 35

        # Step 3: RVC 音色转换
        task.step = "音色转换"
        task.progress = 40

        _check_cancel(task)  #  取消令牌检查点

        converted_path = TEMP_DIR / f"{task.task_id}_converted.wav"

        try:
            audio_data = await asyncio.to_thread(
                engine.convert_voice,
                str(vocal_path),
                task.model_name,
                task.pitch_shift,
                f0_method=task.f0_method,
                index_rate=task.index_rate,
                protect=task.protect,
                filter_radius=task.filter_radius,
                resample_sr=task.resample_sr,
                rms_mix_rate=task.rms_mix_rate,
                index_path_override=task.index_path or None,
            )
            if audio_data:
                sr, audio = audio_data
                sf.write(str(converted_path), audio, sr)
        except Exception as e:
            task.status = "failed"
            task.error = f"音色转换失败: {e}"
            state.processing = False
            return

        task.progress = 70

        _check_cancel(task)  #  取消令牌检查点（混音前）

        # ── P2: 中间预览 — 混音前先把转换后的干声转成低码率 MP3 供试听 ──
        task.step = "生成试听预览"
        _ffmpeg = shutil.which("ffmpeg") or os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "ffmpeg.exe"
        )
        preview_path = OUTPUT_DIR / f"preview_{task.task_id}.mp3"
        if os.path.isfile(_ffmpeg):
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    [_ffmpeg, "-y", "-i", str(converted_path), "-b:a", "192k", str(preview_path)],
                    check=True, capture_output=True, timeout=60,
                )
                if preview_path.exists():
                    task.preview_url = f"/output/{preview_path.name}"
                    logger.info("干声预览已生成: %s", task.preview_url)
            except Exception as pv_err:
                logger.debug("预览生成失败（非致命）: %s", pv_err)

        # ── P1-3: 提前判定歌词来源；无现成歌词时启动 ASR（与混音并行跑）──
        lrc_text = ""
        lyrics_source = ""
        if task.lyrics_text:
            lrc_text = task.lyrics_text
            lyrics_source = "provided"
            logger.info("使用 A 端传入的歌词 (长度: %d)", len(lrc_text))
        else:
            # P0 加固：优先查 SONGS_DIR，兜底兼容旧 neko/ 目录迁移前的文件
            lrc_glob_dirs = [SONGS_DIR, RVC_ROOT / "neko"]
            for lrc_dir in lrc_glob_dirs:
                for lrc_file in lrc_dir.glob(f"*{task.song_name}*.lrc"):
                    lrc_text = lrc_file.read_text(encoding="utf-8", errors="replace")
                    lyrics_source = "lrc"
                    logger.info("使用本地 LRC 歌词: %s (from %s)", lrc_file.name, lrc_dir.name)
                    break
                if lyrics_source:
                    break
            # （原硬编码单路径已替换为上述双目录查找）

        asr_future: asyncio.Task | None = None
        if not lrc_text:
            # 无现成歌词 → 对分离出的干声做 ASR（与 Step 4 混音并行，不增加总时长）
            asr_future = asyncio.create_task(
                asyncio.to_thread(_asr_transcribe_vocal, str(vocal_path))
            )

        # Step 4: 混合人声和伴奏
        task.step = "音频合成"
        task.progress = 80

        _check_cancel(task)  #  取消令牌检查点

        output_path = OUTPUT_DIR / f"output_{task.task_id}.wav"

        try:
            if task.auto_mix and inst_path.exists():
                await asyncio.to_thread(
                    engine.mix_audio,
                    str(converted_path),
                    str(inst_path),
                    str(output_path),
                )
            else:
                shutil.copy(str(converted_path), str(output_path))
        except Exception as e:
            task.status = "failed"
            task.error = f"音频合成失败: {e}"
            state.processing = False
            # 清理中间文件
            for p in (converted_path, output_path):
                if p and p.exists():
                    try:
                        p.unlink(missing_ok=True)
                    except OSError:
                        pass
            return

        task.output_vocal_path = str(converted_path)
        task.output_audio_path = str(output_path)

        # ── Step 4.5: 音效后处理（P2，可选，非致命）──
        # ffmpeg 滤镜链预设（EQ/混响/降噪/响度归一），失败继续用原混音输出
        preset = POSTPROCESS_PRESETS.get(task.postprocess or "none")
        if preset and preset["filters"] and os.path.isfile(_ffmpeg):
            _check_cancel(task)  #  取消令牌检查点
            task.step = f"音效后处理({preset['label']})"
            task.progress = 84
            post_path = TEMP_DIR / f"{task.task_id}_post.wav"
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    [_ffmpeg, "-y", "-i", str(output_path),
                     "-af", preset["filters"], str(post_path)],
                    check=True, capture_output=True, timeout=120,
                )
                if post_path.exists() and post_path.stat().st_size > 1024:
                    shutil.move(str(post_path), str(output_path))
                    logger.info("音效后处理完成: preset=%s(%s)",
                                task.postprocess, preset["label"])
                else:
                    logger.warning("后处理输出无效（过小/不存在），保留原混音输出")
            except Exception as pp_err:
                logger.warning("音效后处理失败（非致命，保留原混音输出）: %s: %s",
                               type(pp_err).__name__, pp_err)
                post_path.unlink(missing_ok=True)
        elif task.postprocess and task.postprocess != "none" and not os.path.isfile(_ffmpeg):
            logger.warning("请求了后处理 preset=%s 但 ffmpeg 不可用，跳过", task.postprocess)

        # ── P1-2: MP3 转码与歌词/口型生成并行执行 ──
        task.step = "转码 MP3 + 生成歌词口型"
        task.progress = 88

        # 获取音频时长（歌词/viseme 需要）
        try:
            audio_data, sr = librosa.load(str(output_path), sr=None)
            task.duration_seconds = len(audio_data) / sr
        except Exception as e:
            logger.warning("librosa 读取输出文件失败（非致命，跳过歌词/viseme）: %s: %s",
                           type(e).__name__, e)
            task.duration_seconds = 0.0
            audio_data = None

        # ── mouthOpenY RMS 能量包络计算 ──
        if audio_data is not None and sr > 0:
            try:
                task.mouth_open_y_data = _compute_mouth_open_y(audio_data, sr)
                logger.info("mouthOpenY 计算完成: %d 帧 (%.1fs)",
                            len(task.mouth_open_y_data), task.duration_seconds)
            except Exception as moe:
                logger.warning("mouthOpenY 计算失败（非致命）: %s", moe)
                task.mouth_open_y_data = []

        mp3_path = OUTPUT_DIR / f"output_{task.task_id}.mp3"

        async def _do_mp3_transcode():
            """并行分支 1：WAV → MP3"""
            try:
                logger.info("ffmpeg 路径: %s, 存在: %s", _ffmpeg, os.path.isfile(_ffmpeg))
                if os.path.isfile(_ffmpeg):
                    await asyncio.to_thread(
                        subprocess.run,
                        [_ffmpeg, "-y", "-i", str(output_path), "-b:a", "320k", str(mp3_path)],
                        check=True, capture_output=True, timeout=120,
                    )
                    if mp3_path.exists():
                        task.output_mp3_path = str(mp3_path)
                        logger.info(
                            "MP3 转码成功: %s (%.1f MB)",
                            mp3_path, mp3_path.stat().st_size / (1024 * 1024),
                        )
                    else:
                        logger.error("ffmpeg 执行完成但 MP3 文件不存在: %s", mp3_path)
                else:
                    logger.warning("ffmpeg 未找到（路径=%s），跳过 MP3 转码", _ffmpeg)
            except Exception as mp3_err:
                logger.warning("MP3 转码失败（非致命）: %s: %s", type(mp3_err).__name__, mp3_err)

        async def _do_lyrics_and_visemes():
            """并行分支 2：歌词（含 ASR 结果回收）+ viseme + lyric_lines"""
            nonlocal lrc_text, lyrics_source

            # 等待 ASR 结果（若已启动；它早已在混音期间并行跑）
            #   P: 使用 asyncio.wait（非 wait_for）—
            #   超时后不取消底层线程任务，ASR 在后台继续跑完并缓存 .lrc，
            #   下次同一首歌即可秒命中。避免 wait_for 取消线程导致的锁卡死。
            if asr_future is not None:
                try:
                    done, pending = await asyncio.wait([asr_future], timeout=10.0)
                    if done:
                        asr_lines = done.pop().result()
                    else:
                        logger.warning(
                            "ASR 未在 10s 内完成（模型首次加载/下载中），降级为占位歌词（后台继续缓存）"
                        )
                        asr_lines = []
                except Exception as asr_err:
                    logger.warning("ASR 任务异常: %s", asr_err)
                    asr_lines = []
                if asr_lines:
                    lrc_text = _asr_lines_to_lrc(asr_lines, task.song_name)
                    lyrics_source = "asr"
                    # 保存 .lrc 到 neko/ 目录，下次同一首歌直接命中，无需再 ASR
                    try:
                        lrc_save = SONGS_DIR / f"{src.stem}.lrc"
                        lrc_save.write_text(lrc_text, encoding="utf-8")
                        logger.info("ASR 歌词已缓存: %s (%d 段)", lrc_save.name, len(asr_lines))
                    except Exception as save_err:
                        logger.debug("保存 ASR 歌词失败（非致命）: %s", save_err)

            task.lyrics_source = lyrics_source or "placeholder"

            if lrc_text:
                lyric_lines_parsed = parse_lrc_lyrics(lrc_text)
                lyrics_text = "\n".join([f"[{l['time']:.1f}s] {l['text']}" for l in lyric_lines_parsed])
                task.lyrics = lyrics_text

                # 基于歌词生成 Live2D 格式 viseme
                visemes = []
                if lyrics_source == "asr":
                    # ASR 路径：每行自带精确起止时间，viseme 按真实时长对齐
                    parsed_map = {round(l["time"], 2): l for l in lyric_lines_parsed}
                    for line in lyric_lines_parsed:
                        # 行时长 = 下一行开始 - 本行开始（末行用平均值兜底）
                        idx = lyric_lines_parsed.index(line)
                        if idx + 1 < len(lyric_lines_parsed):
                            line_dur = max(lyric_lines_parsed[idx + 1]["time"] - line["time"], 0.5)
                        else:
                            line_dur = max(task.duration_seconds - line["time"], 0.5)
                        line_visemes = generate_viseme_from_text(line["text"], line_dur)
                        for v in line_visemes:
                            v["time"] += line["time"]
                        visemes.extend(line_visemes)
                else:
                    # 传统路径：均分时长（与旧逻辑一致）
                    for line in lyric_lines_parsed:
                        line_visemes = generate_viseme_from_text(
                            line["text"],
                            task.duration_seconds / max(len(lyric_lines_parsed), 1),
                        )
                        for v in line_visemes:
                            v["time"] += line["time"]
                        visemes.extend(line_visemes)
                task.viseme_data = visemes

                # 构建 lyric_lines（供 Static UI 面板使用）
                total_duration_ms = task.duration_seconds * 1000
                task.lyric_lines = _build_lyric_lines(lyrics_text, total_duration_ms)
                logger.info(
                    "生成 lyric_lines: %d 行, 总时长 %.1fs, 歌词来源=%s",
                    len(task.lyric_lines), task.duration_seconds, task.lyrics_source,
                )
            else:
                # 无歌词时生成简单数据
                task.lyrics = f"《{task.song_name}》"
                task.viseme_data = generate_viseme_from_text(
                    task.song_name * 20,
                    task.duration_seconds,
                )
                total_duration_ms = task.duration_seconds * 1000
                placeholder_line = f"♪ 《{task.song_name}》 ♪"
                task.lyric_lines = _build_lyric_lines(placeholder_line, total_duration_ms) if total_duration_ms > 0 else []

        # 两个分支并行跑（ffmpeg 子进程 与 Python 歌词处理互不阻塞）
        _check_cancel(task)  #  取消令牌检查点
        await asyncio.gather(_do_mp3_transcode(), _do_lyrics_and_visemes())

        task.progress = 100
        task.step = "完成"
        task.status = "completed"

    except _TaskCancelledError:
        # 取消挂起的 ASR 后台任务（节约 GPU/CPU 资源）
        if asr_future is not None:
            asr_future.cancel()
        raise  #  取消信号向上传播，由 _run_task_then_next 统一处理
    except Exception as e:
        task.status = "failed"
        task.error = f"处理异常: {str(e)}\n{traceback.format_exc()}"
    finally:
        state.processing = False
        # 清理临时中间文件（正常/异常/取消路径统一回收）
        for _f in [input_audio, vocal_path, inst_path]:
            try:
                if _f is not None and _f.exists():
                    _f.unlink(missing_ok=True)
            except Exception:
                pass
        _cleanup_output_dir(max_files=50)


# ═══════════════ P2: 多模型对比 / A/B 试听 ═══════════════

def _ffmpeg_bin() -> str:
    """定位 ffmpeg 可执行文件"""
    return shutil.which("ffmpeg") or os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "runtime", "ffmpeg.exe"
    )


async def process_compare(task: TaskInfo):
    """多模型对比管线：同一人声片段用多个模型转换，生成 A/B 试听 MP3。

    流程：找歌 → UVR5 分离（带缓存）→ 截取片段（约 1/3 处起 clip_seconds 秒）
          → 逐模型 RVC 转换 → 96kbps MP3 → compare_results
    单个模型失败不中断整体，结果中携带 error 字段。
    """
    task.status = "processing"
    state.processing = True
    vocal_path = clip_path = None  # finally 块统一清理

    try:
        # Step 1: 查找歌曲
        task.step = "准备音频"
        task.progress = 3
        neko_dir = SONGS_DIR
        src, available = _find_song_file(task.song_name)
        if src is None:
            task.status = "failed"
            task.error = (
                f"未找到歌曲《{task.song_name}》的音频文件。\n"
                f"请先下载或将音频放入: {neko_dir}/\n"
                + (f"当前已有歌曲:\n  " + "\n  ".join(available[:20]) if available else "（目录为空）")
            )
            return
        logger.info("[对比] 找到歌曲: %s", src.name)
        _check_cancel(task)  #  取消令牌检查点

        # Step 2: UVR5 人声分离（带缓存）
        task.step = "人声分离"
        task.progress = 10
        vocal_path = TEMP_DIR / f"{task.task_id}_cmp_vocal.wav"

        cached_sep = _uvr5_cache_lookup(src)
        if cached_sep:
            shutil.copy(cached_sep["vocal"], str(vocal_path))
            task.step = "人声分离(缓存命中)"
            logger.info("[对比] UVR5 缓存命中: %s", src.name)
        else:
            try:
                sep_result = await asyncio.to_thread(
                    engine.separate_vocals, str(src), str(TEMP_DIR),
                )
                if sep_result.get("vocal") and Path(sep_result["vocal"]).exists():
                    shutil.copy(sep_result["vocal"], str(vocal_path))
                    inst = sep_result.get("instrument", "")
                    _uvr5_cache_store(src, str(vocal_path), inst if inst and Path(inst).exists() else "")
                else:
                    logger.warning("[对比] UVR5 未返回有效 vocal，使用原始音频")
                    shutil.copy(str(src), str(vocal_path))
            except Exception as e:
                logger.warning("[对比] UVR5 分离失败，使用原始音频: %s", e)
                shutil.copy(str(src), str(vocal_path))

        task.progress = 30
        _check_cancel(task)  #  取消令牌检查点

        # Step 3: 截取试听片段（从约 1/3 处开始，副歌概率更高）
        task.step = "截取试听片段"
        clip_sec = max(10, min(int(task.clip_seconds or 30), 60))
        clip_path = TEMP_DIR / f"{task.task_id}_cmp_clip.wav"
        _ffmpeg = _ffmpeg_bin()
        try:
            info = sf.info(str(vocal_path))
            total_sec = info.frames / info.samplerate if info.samplerate else 0
        except Exception:
            total_sec = 0

        if total_sec > clip_sec + 5:
            start_sec = max(0, total_sec / 3 - 2)
            if start_sec + clip_sec > total_sec:
                start_sec = max(0, total_sec - clip_sec)
        else:
            start_sec = 0  # 歌太短，从头开始

        if os.path.isfile(_ffmpeg) and total_sec > clip_sec + 5:
            try:
                await asyncio.to_thread(
                    subprocess.run,
                    [_ffmpeg, "-y", "-ss", f"{start_sec:.1f}", "-t", str(clip_sec),
                     "-i", str(vocal_path), "-acodec", "pcm_s16le", str(clip_path)],
                    check=True, capture_output=True, timeout=120,
                )
            except Exception as e:
                logger.warning("[对比] 片段截取失败，使用完整人声: %s", e)
                clip_path = vocal_path
        else:
            clip_path = vocal_path  # 无 ffmpeg 或歌太短：直接用整段

        task.progress = 35

        # Step 4: 逐模型转换（进度 35→90 均分）
        models = task.compare_models or []
        n = len(models)
        results: list[dict] = []
        span = 55.0 / max(n, 1)

        for i, model in enumerate(models):
            _check_cancel(task)  #  取消令牌检查点（每个模型转换前）
            task.step = f"音色转换 [{i + 1}/{n}] {model}"
            task.progress = 35 + span * i
            entry = {"model": model, "url": "", "error": ""}
            wav_tmp: Path | None = None  # 预声明，异常时统一清理
            try:
                audio_data = await asyncio.to_thread(
                    engine.convert_voice,
                    str(clip_path),
                    model,
                    task.pitch_shift,
                    f0_method=task.f0_method,
                    index_rate=task.index_rate,
                    protect=task.protect,
                    filter_radius=task.filter_radius,
                    resample_sr=task.resample_sr,
                    rms_mix_rate=task.rms_mix_rate,
                )
                if not audio_data:
                    raise RuntimeError("转换返回空结果")
                sr, audio = audio_data
                wav_tmp = TEMP_DIR / f"{task.task_id}_cmp_{i}.wav"
                sf.write(str(wav_tmp), audio, sr)

                # 转 96kbps MP3 到 output/（无 ffmpeg 时直接用 wav）
                safe_model = re.sub(r"[^\w\-]", "_", model)[:40]
                if os.path.isfile(_ffmpeg):
                    out_file = OUTPUT_DIR / f"compare_{task.task_id}_{i}_{safe_model}.mp3"
                    await asyncio.to_thread(
                        subprocess.run,
                        [_ffmpeg, "-y", "-i", str(wav_tmp), "-b:a", "96k", str(out_file)],
                        check=True, capture_output=True, timeout=60,
                    )
                    wav_tmp.unlink(missing_ok=True)
                else:
                    out_file = OUTPUT_DIR / f"compare_{task.task_id}_{i}_{safe_model}.wav"
                    shutil.move(str(wav_tmp), str(out_file))

                entry["url"] = f"/output/{out_file.name}"
                logger.info("[对比] 模型 %s 完成: %s", model, entry["url"])
            except Exception as e:
                entry["error"] = str(e)[:300]
                # 清理泄漏的临时 wav 文件
                if wav_tmp is not None and wav_tmp.exists():
                    try:
                        wav_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
                logger.warning("[对比] 模型 %s 转换失败: %s", model, e)
            results.append(entry)
            task.compare_results = list(results)  # 边跑边可见（轮询/SSE 可实时看到已完成项）

        # Step 5: 收尾
        ok_count = sum(1 for r in results if r["url"])
        if ok_count == 0:
            task.status = "failed"
            task.error = "所有模型转换均失败:\n" + "\n".join(
                f"  {r['model']}: {r['error']}" for r in results
            )
        else:
            task.progress = 100
            task.step = f"完成（{ok_count}/{n} 个模型成功）"
            task.status = "completed"

    except _TaskCancelledError:
        raise  #  取消信号向上传播，由 _run_task_then_next 统一处理
    except Exception as e:
        task.status = "failed"
        task.error = f"对比处理异常: {str(e)}\n{traceback.format_exc()}"
    finally:
        state.processing = False
        # 清理临时中间文件（正常/异常/取消路径统一回收）
        for _f in [vocal_path, clip_path]:
            try:
                if _f is not None and isinstance(_f, Path) and _f.exists() and _f.parent == TEMP_DIR:
                    _f.unlink(missing_ok=True)
            except Exception:
                pass
        _cleanup_output_dir(max_files=50)


# ═══════════════ HTTP API ═══════════════


async def handle_root(request: web.Request) -> web.Response:
    """根路由 - API 信息页"""
    return web.json_response({
        "service": "RVC Studio API",
        "version": "2.1.0",
        "endpoints": {
            "health": "/api/health",
            "status": "/api/status",
            "compare": "/api/compare (POST)",
            "dashboard": "/api/dashboard",
            "stats": "/api/stats",
            "models": "/api/models",
            "songs": "/api/songs",
            "sing": "/api/sing (POST)",
            "task_status": "/api/task/{task_id}",
            "tasks_list": "/api/tasks",
            "task_cancel": "/api/task/{task_id}/cancel (POST)",
            "upload": "/api/upload (POST)",
            "search_and_download": "/api/search_and_download (POST)",
            "separate": "/api/separate (POST)",
            "infer_convert": "/api/infer_convert (POST)",
            "infer_convert_batch": "/api/infer_convert_batch (POST)",
            "infer_refresh": "/api/infer_refresh (GET)",
            "infer_clean": "/api/infer_clean (GET)",
            "train_preprocess": "/api/train/preprocess (POST)",
            "train_extract": "/api/train/extract (POST)",
            "train_start": "/api/train/start (POST)",
            "train_index": "/api/train/index (POST)",
            "train_status": "/api/train/status (GET)",
            "train_all": "/api/train/all (POST)",
            "ckpt_merge": "/api/ckpt_merge (POST)",
            "ckpt_modify": "/api/ckpt_modify (POST)",
            "ckpt_show": "/api/ckpt_show (POST)",
            "ckpt_extract": "/api/ckpt_extract (POST)",
            "export_onnx": "/api/export_onnx (POST)",
            "neko_status": "/api/neko/status",
            "config": "/api/config",
            "audio_download": "/api/audio/{filename}",
            "output_files": "/output/",
        },
        "docs": "RVC Studio backend API. Use the desktop GUI or NEKO plugin to access.",
    })


async def handle_health(request: web.Request) -> web.Response:
    """健康检查"""
    return web.json_response({
        "status": "ok",
        "rvc_ready": engine.ready,
        "models": engine.scan_models() if engine.ready else [],
    })


async def handle_status(request: web.Request) -> web.Response:
    """获取状态"""
    return web.json_response({
        "online": True,
        "status": "ready" if engine.ready else "initializing",
        "rvc_ready": engine.ready,
        "rvc_error": engine.error,
        "models": engine.scan_models() if engine.ready else [],
        "processing": state.processing,
        "queue_length": len(state.task_queue),  # P1: 当前排队数
        "active_tasks": len([t for t in state.tasks.values() if t.status == "processing"]),
        "auth_enabled": bool(_API_KEY),  # P2: 鉴权是否启用（不泄露 key 本体）
    })


_MAX_QUEUE_SIZE = 10  # P1: 排队上限，防止无限堆积


def _queue_position(task_id: str) -> int:
    """返回任务在队列中的位置（1-based），不在队列返回 0"""
    try:
        return state.task_queue.index(task_id) + 1
    except ValueError:
        return 0


def _trim_old_tasks(max_keep: int = 200):
    """定期清理老旧已完成/失败任务，防止 state.tasks 无限膨胀。

    保留最近 max_keep 个 terminal 状态的任务，以及所有非 terminal 任务。
    """
    terminal_statuses = {"completed", "failed"}
    # 按创建顺序找到 terminal 任务
    terminal_tasks = [
        (tid, t) for tid, t in state.tasks.items()
        if t.status in terminal_statuses
    ]
    if len(terminal_tasks) <= max_keep:
        return
    # 保留最新 max_keep 个，删除其余的
    excess = len(terminal_tasks) - max_keep
    terminal_tasks.sort(key=lambda x: getattr(x[1], "created_at", ""))
    to_remove = terminal_tasks[:excess]
    for tid, _ in to_remove:
        state.tasks.pop(tid, None)
    if to_remove:
        logger.debug("清理 %d 个老旧任务记录", len(to_remove))


class _TaskCancelledError(Exception):
    """内部信号：任务已被取消，提前退出"""


def _check_cancel(task: TaskInfo):
    """在每个耗时阶段前调用：若取消令牌被设置则立即抛出，避免无效工作"""
    if task.cancel_requested:
        task.status = "failed"
        task.error = "用户取消"
        raise _TaskCancelledError(task.task_id)


async def _run_task_then_next(task: TaskInfo):
    """P1: 执行任务，结束后自动消费队列中的下一个任务"""
    try:
        if task.kind == "compare":
            await process_compare(task)
        else:
            await process_song(task)
    except _TaskCancelledError as e:
        logger.info("任务 %s 主动取消执行", e)
        if task.status != "failed":
            task.status = "failed"
            task.error = str(e)
    except Exception:
        logger.exception("任务 %s 执行异常", task.task_id)
        if task.status not in ("completed", "failed"):
            task.status = "failed"
            task.error = f"服务器内部错误: {task.task_id}"
    finally:
        state.processing = False
        while state.task_queue:
            next_id = state.task_queue.pop(0)
            next_task = state.tasks.get(next_id)
            if next_task and next_task.status == "queued":
                next_task.status = "pending"
                next_task.step = "排队完成，开始处理"
                state.processing = True  #  抢占信号，关闭 TOCTOU 窗口
                logger.info("队列消费: 开始处理任务 %s（剩余 %d 个排队）",
                            next_id, len(state.task_queue))
                asyncio.create_task(_run_task_then_next(next_task))
                break



async def handle_sing(request: web.Request) -> web.Response:
    """提交唱歌任务（P1: 忙时自动排队，不再拒绝）"""
    if not engine.ready:
        return web.json_response(
            {"error": "RVC 引擎未就绪，请等待初始化完成"},
            status=503,
        )

    # 队列上限保护：超出才拒绝（保留 429 语义，A 端已有重试逻辑）
    if len(state.task_queue) >= _MAX_QUEUE_SIZE:
        return web.json_response({
            "error": f"任务队列已满（{_MAX_QUEUE_SIZE} 个），请稍后再提交",
            "queue_length": len(state.task_queue),
        }, status=429)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    song_name = data.get("song_name", "").strip()
    model_name = data.get("model_name", "yui-pro").strip()
    pitch_shift = int(data.get("pitch_shift", 0))
    auto_mix = data.get("auto_mix", True)
    lyrics_text = str(data.get("lyrics", "")).strip()  # A 端传入的歌词
    # 推理参数
    f0_method = data.get("f0_method", "rmvpe")
    index_rate = float(data.get("index_rate", 0.75))
    protect = float(data.get("protect", 0.33))
    filter_radius = int(data.get("filter_radius", 3))
    resample_sr = int(data.get("resample_sr", 0))
    rms_mix_rate = float(data.get("rms_mix_rate", 0.55))
    index_path = data.get("index_path", "")
    # P2: 音效后处理预设（不在预设表中则回退 none）
    postprocess = str(data.get("postprocess", "none")).strip().lower()
    if postprocess not in POSTPROCESS_PRESETS:
        postprocess = "none"

    if not song_name:
        return web.json_response({"error": "请提供歌曲名称"}, status=400)

    task_id = str(uuid.uuid4())[:12]
    task = TaskInfo(
        task_id=task_id,
        song_name=song_name,
        model_name=model_name,
        pitch_shift=pitch_shift,
        auto_mix=auto_mix,
        f0_method=f0_method,
        index_rate=index_rate,
        protect=protect,
        filter_radius=filter_radius,
        resample_sr=resample_sr,
        rms_mix_rate=rms_mix_rate,
        index_path=index_path,
        lyrics_text=lyrics_text,  # ← 传入 A 端歌词
        postprocess=postprocess,  # ← P2: 音效后处理
        status="pending",
    )
    state.tasks[task_id] = task
    _trim_old_tasks()  # S4: 避免 state.tasks 无限膨胀

    # P1: 忙时入队，空闲直接执行
    if state.processing or state.task_queue:
        task.status = "queued"
        state.task_queue.append(task_id)
        pos = len(state.task_queue)
        task.step = f"排队中（第 {pos} 位）"
        logger.info("任务 %s 已入队（第 %d 位）: 《%s》", task_id, pos, song_name)
        return web.json_response({
            "task_id": task_id,
            "status": "queued",
            "queue_position": pos,
            "message": f"《{song_name}》已加入队列（第 {pos} 位），前面的任务完成后自动开始",
        })

    # 启动后台处理（带队列消费链）
    asyncio.create_task(_run_task_then_next(task))

    return web.json_response({
        "task_id": task_id,
        "status": "pending",
        "message": f"开始处理《{song_name}》",
    })


async def handle_compare(request: web.Request) -> web.Response:
    """P2: 多模型对比试听 — 同一人声片段用 2~4 个模型各转一遍"""
    if not engine.ready:
        return web.json_response(
            {"error": "RVC 引擎未就绪，请等待初始化完成"}, status=503,
        )

    if len(state.task_queue) >= _MAX_QUEUE_SIZE:
        return web.json_response({
            "error": f"任务队列已满（{_MAX_QUEUE_SIZE} 个），请稍后再提交",
            "queue_length": len(state.task_queue),
        }, status=429)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    song_name = str(data.get("song_name", "")).strip()
    models = data.get("models", [])
    if not song_name:
        return web.json_response({"error": "请提供歌曲名称"}, status=400)
    if not isinstance(models, list):
        return web.json_response({"error": "models 必须为数组"}, status=400)

    # 去重保序 + 数量校验
    models = list(dict.fromkeys(str(m).strip() for m in models if str(m).strip()))
    if not 2 <= len(models) <= 4:
        return web.json_response({"error": "请选择 2~4 个模型进行对比"}, status=400)

    known = set(engine.scan_models())
    unknown = [m for m in models if m not in known]
    if unknown:
        return web.json_response({
            "error": f"以下模型不存在: {', '.join(unknown)}",
            "available_models": sorted(known),
        }, status=400)

    task_id = str(uuid.uuid4())[:12]
    task = TaskInfo(
        task_id=task_id,
        song_name=song_name,
        model_name=models[0],  # 占位（对比任务以 compare_models 为准）
        pitch_shift=int(data.get("pitch_shift", 0)),
        f0_method=data.get("f0_method", "rmvpe"),
        index_rate=float(data.get("index_rate", 0.75)),
        protect=float(data.get("protect", 0.33)),
        filter_radius=int(data.get("filter_radius", 3)),
        resample_sr=int(data.get("resample_sr", 0)),
        rms_mix_rate=float(data.get("rms_mix_rate", 0.55)),
        kind="compare",
        compare_models=models,
        clip_seconds=int(data.get("clip_seconds", 30)),
        status="pending",
    )
    state.tasks[task_id] = task
    _trim_old_tasks()  # S4: 避免 state.tasks 无限膨胀

    # 与演唱任务共用队列（同为 GPU 密集任务，互斥执行）
    if state.processing or state.task_queue:
        task.status = "queued"
        state.task_queue.append(task_id)
        pos = len(state.task_queue)
        task.step = f"排队中（第 {pos} 位）"
        logger.info("[对比] 任务 %s 已入队（第 %d 位）: 《%s》 x %d 模型",
                    task_id, pos, song_name, len(models))
        return web.json_response({
            "task_id": task_id,
            "status": "queued",
            "queue_position": pos,
            "message": f"《{song_name}》对比任务已加入队列（第 {pos} 位）",
        })

    asyncio.create_task(_run_task_then_next(task))
    return web.json_response({
        "task_id": task_id,
        "status": "pending",
        "message": f"开始对比《{song_name}》: {', '.join(models)}",
    })



async def handle_postprocess_presets(request: web.Request) -> web.Response:
    """P2: 音效后处理预设列表 — GET /api/postprocess/presets

    供 GUI 下拉框 / A 端 Agent 查询可用预设（key + 中文名 + 描述）。
    """
    presets = [
        {"key": key, "label": p["label"], "description": p["description"]}
        for key, p in POSTPROCESS_PRESETS.items()
    ]
    return web.json_response({"presets": presets, "default": "none"})


async def handle_task_status(request: web.Request) -> web.Response:
    """查询任务状态"""
    task_id = request.match_info.get("task_id", "")
    task = state.tasks.get(task_id)

    if not task:
        return web.json_response({"error": "任务不存在"}, status=404)

    # 构建 audio_url（供 NEKO 插件使用，通过 /output 静态路由暴露）
    audio_url = ""
    if task.output_audio_path:
        filename = Path(task.output_audio_path).name
        # 相对 URL，rvc_singer 插件会拼接完整 URL
        audio_url = f"/output/{filename}"

    return web.json_response({
        "task_id": task.task_id,
        "song_name": task.song_name,
        "model_name": task.model_name,
        "status": task.status,
        "progress": task.progress,
        "step": task.step,
        "queue_position": _queue_position(task.task_id),  # P1: 排队位置（0=未排队）
        "error": task.error,
        "kind": task.kind,                        # P2: sing / compare
        "compare_results": task.compare_results,  # P2: [{model, url, error}]
        "postprocess": task.postprocess,          # P2: 音效后处理预设
        # 推理参数（供控制台/调试查看）
        "pitch_shift": task.pitch_shift,
        "f0_method": task.f0_method,
        "index_rate": task.index_rate,
        "protect": task.protect,
        "filter_radius": task.filter_radius,
        "resample_sr": task.resample_sr,
        "rms_mix_rate": task.rms_mix_rate,
        "auto_mix": task.auto_mix,
        "index_path": task.index_path,
        "output_audio_path": task.output_audio_path,
        "output_mp3_path": task.output_mp3_path,
        "output_vocal_path": task.output_vocal_path,
        "audio_url": audio_url,
        "preview_url": task.preview_url,      # P2: 混音前干声试听
        "lyrics_source": task.lyrics_source,  # P1-3: provided/lrc/asr/placeholder
        "lyrics": task.lyrics,
        "viseme_data": task.viseme_data,
        "mouth_open_y_data": task.mouth_open_y_data,  # P2: RMS 能量包络

        "lyric_lines": task.lyric_lines,  # 供 Static UI 面板
        "duration_seconds": task.duration_seconds,
    })


async def handle_task_stream(request: web.Request) -> web.Response:
    """P2: SSE 流式进度推送 — GET /api/task/{task_id}/stream

    以 Server-Sent Events 持续推送任务状态，直到 completed/failed。
    事件格式: data: {json}\n\n；结束事件: event: done
    """
    task_id = request.match_info.get("task_id", "")
    task = state.tasks.get(task_id)
    if not task:
        return web.json_response({"error": "任务不存在"}, status=404)

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        },
    )
    await resp.prepare(request)

    last_payload = ""
    try:
        while True:
            snapshot = {
                "task_id": task.task_id,
                "song_name": task.song_name,
                "model_name": task.model_name,
                "status": task.status,
                "progress": task.progress,
                "step": task.step,
                "pitch_shift": task.pitch_shift,
                "f0_method": task.f0_method,
                "preview_url": task.preview_url,
                "compare_results": task.compare_results,  # P2: 对比任务实时结果
                "error": task.error,
            }
            payload = json.dumps(snapshot, ensure_ascii=False)
            if payload != last_payload:
                await resp.write(f"data: {payload}\n\n".encode("utf-8"))
                last_payload = payload
            if task.status in ("completed", "failed"):
                final = {
                    **snapshot,
                    "audio_url": f"/output/{Path(task.output_audio_path).name}" if task.output_audio_path else "",
                    "mp3_url": f"/output/{Path(task.output_mp3_path).name}" if task.output_mp3_path else "",
                    "lyrics_source": task.lyrics_source,
                    "duration_seconds": task.duration_seconds,
                }
                await resp.write(
                    f"event: done\ndata: {json.dumps(final, ensure_ascii=False)}\n\n".encode("utf-8")
                )
                break
            await asyncio.sleep(1.0)
    except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError,
            asyncio.CancelledError, OSError):
        pass  # 客户端断开或写端已关闭
    finally:
        with contextlib_suppress(Exception):
            await resp.write_eof()
    return resp


from contextlib import contextmanager as _contextmanager

@_contextmanager
def contextlib_suppress(*exceptions):
    """上下文管理器：静默忽略指定异常（零依赖替代 contextlib.suppress）"""
    try:
        yield
    except exceptions:
        pass


async def handle_tasks_list(request: web.Request) -> web.Response:
    """列出所有任务（支持可选筛选）"""
    filter_status = request.query.get("status", "")
    tasks = list(state.tasks.values())
    if filter_status:
        tasks = [t for t in tasks if t.status == filter_status]

    # 按创建时间倒序
    tasks.sort(key=lambda t: t.created_at, reverse=True)

    return web.json_response({
        "total": len(tasks),
        "tasks": [
            {
                "task_id": t.task_id,
                "song_name": t.song_name,
                "model_name": t.model_name,
                "status": t.status,
                "progress": t.progress,
                "step": t.step,
                "error": t.error,
                "duration_seconds": t.duration_seconds,
                "created_at": t.created_at,
                "pitch_shift": t.pitch_shift,
                "f0_method": t.f0_method,
                "index_rate": t.index_rate,
            }
            for t in tasks
        ],
    })


async def handle_task_cancel(request: web.Request) -> web.Response:
    """取消指定任务（P1: 支持取消排队中的任务）"""
    task_id = request.match_info.get("task_id", "")
    task = state.tasks.get(task_id)

    if not task:
        return web.json_response({"error": "任务不存在"}, status=404)
    if task.status not in ("pending", "processing", "queued"):
        return web.json_response({"error": f"任务状态为 {task.status}，无法取消"}, status=400)

    if task.status == "queued":
        # 排队中：直接移出队列即可，不影响正在处理的任务
        try:
            state.task_queue.remove(task_id)
        except ValueError:
            pass
        task.status = "failed"
        task.error = "用户取消（排队中）"
        return web.json_response({"status": "cancelled", "task_id": task_id})

    # 处理中/待处理：设置取消令牌，让异步任务自行检查并退出；
    # state.processing 由执行链的 finally 统一复位，避免误置 False 导致并行执行
    task.cancel_requested = True
    task.step = "正在取消..." if task.step else task.step
    logger.info("向任务 %s 发出取消信号（当前步骤: %s）", task_id, task.step)
    return web.json_response({"status": "cancelling", "task_id": task_id})


async def handle_dashboard(request: web.Request) -> web.Response:
    """综合仪表盘数据"""
    # 任务统计
    all_tasks = list(state.tasks.values())
    completed_count = sum(1 for t in all_tasks if t.status == "completed")
    failed_count = sum(1 for t in all_tasks if t.status == "failed")
    processing_count = sum(1 for t in all_tasks if t.status == "processing")
    pending_count = sum(1 for t in all_tasks if t.status == "pending")

    # 最近任务
    recent_tasks = sorted(all_tasks, key=lambda t: t.created_at, reverse=True)[:10]

    # 磁盘信息
    try:
        output_files = list(OUTPUT_DIR.glob("*.wav"))
        output_total_size = sum(f.stat().st_size for f in output_files)
    except Exception:
        output_files = []
        output_total_size = 0

    # NEKO 连接状态
    neko_plugin_dir = _NEKO_PLUGIN_DIR
    neko_connected = neko_plugin_dir is not None and neko_plugin_dir.exists() and (neko_plugin_dir / "plugin.toml").exists()

    return web.json_response({
        "engine": {
            "rvc_ready": engine.ready,
            "rvc_error": engine.error,
            "uvr_ready": engine.ready,  # UVR5 与 RVC 同引擎
        },
        "models": {
            "available": engine.scan_models() if engine.ready else [],
            "count": len(engine.scan_models()) if engine.ready else 0,
        },
        "tasks": {
            "total": len(all_tasks),
            "completed": completed_count,
            "failed": failed_count,
            "processing": processing_count,
            "pending": pending_count,
            "recent": [
                {
                    "task_id": t.task_id,
                    "song_name": t.song_name,
                    "model_name": t.model_name,
                    "status": t.status,
                    "progress": t.progress,
                    "step": t.step,
                    "created_at": t.created_at,
                    "pitch_shift": t.pitch_shift,
                    "f0_method": t.f0_method,
                    "index_rate": t.index_rate,
                }
                for t in recent_tasks
            ],
        },
        "system": {
            "output_dir": str(OUTPUT_DIR),
            "output_files_count": len(output_files),
            "output_total_size_mb": round(output_total_size / 1024 / 1024, 2),
            "temp_dir": str(TEMP_DIR),
            "rvc_root": str(RVC_ROOT),
        },
        "neko": {
            "connected": neko_connected,
            "plugin_dir": str(neko_plugin_dir) if neko_plugin_dir else "",
            "studio_url": f"http://127.0.0.1:19877" if request.host.startswith("127.0.0.1") else f"http://{request.host}",
        },
    })


async def handle_stats(request: web.Request) -> web.Response:
    """聚合统计信息"""
    all_tasks = list(state.tasks.values())
    completed = [t for t in all_tasks if t.status == "completed"]
    total_duration = sum(t.duration_seconds for t in completed)

    return web.json_response({
        "uptime_seconds": round(time.time() - _server_start_time, 1) if _server_start_time > 0 else 0,
        "total_tasks": len(all_tasks),
        "completed_tasks": len(completed),
        "failed_tasks": sum(1 for t in all_tasks if t.status == "failed"),
        "total_audio_duration": round(total_duration, 1),
        "engine_ready": engine.ready,
        "models_available": len(engine.scan_models()) if engine.ready else 0,
        "processing_now": state.processing,
        "train_running": _train_state.get("running", False),
    })


async def handle_neko_status(request: web.Request) -> web.Response:
    """NEKO 插件连接状态（详细检查）"""
    neko_plugin_dir = _NEKO_PLUGIN_DIR

    checks = {}

    # 检查各项
    checks["plugin_dir_exists"] = neko_plugin_dir is not None and neko_plugin_dir.exists()
    checks["plugin_toml_exists"] = (neko_plugin_dir / "plugin.toml").exists() if checks.get("plugin_dir_exists") else False
    checks["plugin_init_exists"] = (neko_plugin_dir / "__init__.py").exists() if checks.get("plugin_dir_exists") else False

    # 解析 plugin.toml 中的 entry
    entry_value = ""
    if checks["plugin_toml_exists"]:
        try:
            with open(neko_plugin_dir / "plugin.toml", "r", encoding="utf-8") as f:
                for line in f:
                    if "entry" in line and "=" in line and not line.strip().startswith("#"):
                        entry_value = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        except Exception:
            pass
    checks["plugin_entry"] = entry_value

    # 检查 RVC Studio server 自身
    checks["rvc_studio_server_running"] = True
    checks["rvc_engine_ready"] = engine.ready
    checks["rvc_engine_error"] = engine.error

    # 网络地址
    checks["studio_api_url"] = f"http://{request.host}"

    all_ok = all(v for v in checks.values() if isinstance(v, bool))

    return web.json_response({
        "status": "connected" if all_ok else "partial",
        "all_checks_passed": all_ok,
        "checks": checks,
        "neko_plugin_dir": str(neko_plugin_dir) if neko_plugin_dir else "",
    })


# ── NEKO A 端日志桥接 ──
_neko_log_buffer: list[dict] = []
_neko_log_max = 500


async def handle_neko_log_post(request: web.Request) -> web.Response:
    """接收 NEKO A 端推送的日志条目"""
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"status": "error", "message": "invalid json"}, status=400)

    level = body.get("level", "info")
    message = body.get("message", "")
    source = body.get("source", "rvc_singer_a")
    timestamp = body.get("timestamp", datetime.now().isoformat())

    entry = {
        "timestamp": timestamp,
        "level": level,
        "source": source,
        "message": message,
    }
    _neko_log_buffer.append(entry)
    if len(_neko_log_buffer) > _neko_log_max:
        _neko_log_buffer[:] = _neko_log_buffer[-_neko_log_max:]

    logger.debug(f"[NEKO-A日志] [{level}] {message}")
    return web.json_response({"status": "ok", "total_logs": len(_neko_log_buffer)})


async def handle_neko_log_get(request: web.Request) -> web.Response:
    """返回最近的 NEKO A 端日志"""
    limit = int(request.query.get("limit", "100"))
    level_filter = request.query.get("level", "")

    entries = list(_neko_log_buffer)
    if level_filter:
        entries = [e for e in entries if e["level"] == level_filter]
    entries = entries[-limit:]

    return web.json_response({
        "count": len(entries),
        "total": len(_neko_log_buffer),
        "logs": entries,
    })


# ═══════════════ 歌曲库 SQLite ═══════════════

import sqlite3 as _sqlite3
from datetime import datetime as _dt

_SONG_DB: _sqlite3.Connection | None = None
_SONG_DB_LOCK = threading.Lock()
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".wma", ".webm"})


def _get_song_db() -> _sqlite3.Connection:
    """获取或创建歌曲库数据库连接（线程安全）"""
    global _SONG_DB
    if _SONG_DB is not None:
        return _SONG_DB
    with _SONG_DB_LOCK:
        if _SONG_DB is not None:
            return _SONG_DB
        db_path = RVC_STUDIO_DIR / "songs.db"
        _SONG_DB = _sqlite3.connect(str(db_path), check_same_thread=False)
        _SONG_DB.row_factory = _sqlite3.Row
        _SONG_DB.execute("PRAGMA journal_mode=WAL")
        _SONG_DB.execute("PRAGMA foreign_keys=ON")
        _SONG_DB.execute("""
            CREATE TABLE IF NOT EXISTS songs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL UNIQUE,
                title TEXT NOT NULL,
                artist TEXT DEFAULT '',
                album TEXT DEFAULT '',
                duration_sec REAL DEFAULT 0,
                format TEXT DEFAULT '',
                file_size_mb REAL DEFAULT 0,
                lyrics_path TEXT DEFAULT '',
                source TEXT DEFAULT 'local',
                tags TEXT DEFAULT '',
                has_instrumental INTEGER DEFAULT 1,
                created_at TEXT DEFAULT '',
                updated_at TEXT DEFAULT ''
            )
        """)
        _SONG_DB.execute("CREATE INDEX IF NOT EXISTS idx_songs_title ON songs(title)")
        _SONG_DB.execute("CREATE INDEX IF NOT EXISTS idx_songs_artist ON songs(artist)")
        _SONG_DB.execute("CREATE INDEX IF NOT EXISTS idx_songs_source ON songs(source)")
        _SONG_DB.commit()
        logger.info(f"歌曲库数据库已初始化: {db_path}")
        return _SONG_DB


def _auto_index_neko_dir():
    """自动扫描 neko/ 目录，将新文件索引到数据库"""
    neko_dir = SONGS_DIR
    if not neko_dir.exists():
        return 0

    db = _get_song_db()
    indexed = 0
    now = _dt.now().isoformat()

    for f in neko_dir.iterdir():
        if not f.is_file() or f.suffix.lower() not in _AUDIO_EXTS:
            continue

        filename = f.name
        # 检查是否已存在
        row = db.execute("SELECT id FROM songs WHERE filename = ?", (filename,)).fetchone()
        if row:
            continue

        # 自动解析：从文件名提取标题和歌手
        stem = f.stem
        title = stem
        artist = ""
        # 常见格式: "歌手 - 歌名" 或 "歌名"
        for sep in (" - ", " — ", "_-_", "-"):
            if sep in stem:
                parts = stem.split(sep, 1)
                artist = parts[0].strip()
                title = parts[1].strip() if len(parts) > 1 else stem
                break

        format_ext = f.suffix.lower().lstrip(".")
        file_size = round(f.stat().st_size / 1024 / 1024, 2)

        # 尝试获取时长（使用 ffprobe）
        duration = 0
        try:
            result = subprocess.run(
                ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
                 "-of", "csv=p=0", str(f)],
                capture_output=True, text=True, timeout=10,
            )
            if result.returncode == 0 and result.stdout.strip():
                duration = round(float(result.stdout.strip()), 1)
        except Exception:
            pass

        db.execute("""
            INSERT INTO songs (filename, title, artist, duration_sec, format, file_size_mb,
                               source, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, 'local', ?, ?)
        """, (filename, title, artist, duration, format_ext, file_size, now, now))
        indexed += 1

    if indexed > 0:
        db.commit()
        logger.info(f"自动索引完成: 新增 {indexed} 首歌曲")
    return indexed


def _index_song_file(filepath: str | Path, source: str = "local", 
                     title_override: str = "", artist_override: str = ""):
    """将单个文件索引到歌曲库"""
    filepath = Path(filepath)
    if not filepath.exists() or not filepath.is_file():
        return None

    db = _get_song_db()
    filename = filepath.name

    # 检查重复
    row = db.execute("SELECT id FROM songs WHERE filename = ?", (filename,)).fetchone()
    if row:
        return dict(row)

    stem = filepath.stem
    title = title_override or stem
    artist = artist_override

    if not title_override:
        for sep in (" - ", " — ", "_-_", "-"):
            if sep in stem:
                parts = stem.split(sep, 1)
                artist = parts[0].strip()
                title = parts[1].strip() if len(parts) > 1 else stem
                break

    format_ext = filepath.suffix.lower().lstrip(".")
    file_size = round(filepath.stat().st_size / 1024 / 1024, 2)

    duration = 0
    try:
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
             "-of", "csv=p=0", str(filepath)],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode == 0 and result.stdout.strip():
            duration = round(float(result.stdout.strip()), 1)
    except Exception:
        pass

    now = _dt.now().isoformat()
    db.execute("""
        INSERT INTO songs (filename, title, artist, duration_sec, format, file_size_mb,
                           source, created_at, updated_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (filename, title, artist, duration, format_ext, file_size, source, now, now))
    db.commit()
    logger.info(f"歌曲已索引: {filename} (title={title}, artist={artist})")

    row = db.execute("SELECT * FROM songs WHERE filename = ?", (filename,)).fetchone()
    return dict(row) if row else None


# ── 歌曲库 API 端点 ──

async def handle_songs_db_list(request: web.Request) -> web.Response:
    """列出歌曲库（支持搜索、筛选、排序）

    Query params:
        q=关键词      模糊搜索标题/歌手
        artist=歌手名  按歌手筛选
        source=来源    按来源筛选 (local/youtube/bilibili/upload)
        sort=字段      排序字段 (title/artist/duration/created_at)
        order=asc|desc 排序方向 (默认 asc)
        limit=数量     每页数量 (默认 50)
        offset=偏移    分页偏移 (默认 0)
    """
    q = request.query.get("q", "").strip()
    artist_filter = request.query.get("artist", "").strip()
    source_filter = request.query.get("source", "").strip()
    sort_by = request.query.get("sort", "created_at")
    order = request.query.get("order", "desc").lower()
    limit = min(int(request.query.get("limit", "50")), 200)
    offset = max(int(request.query.get("offset", "0")), 0)

    # 白名单排序字段
    allowed_sorts = {"title", "artist", "duration_sec", "file_size_mb", "created_at", "source"}
    if sort_by not in allowed_sorts:
        sort_by = "created_at"
    if order not in ("asc", "desc"):
        order = "desc"

    db = _get_song_db()

    where_clauses = []
    params = []

    if q:
        like_q = f"%{q}%"
        where_clauses.append("(title LIKE ? OR artist LIKE ? OR tags LIKE ?)")
        params.extend([like_q, like_q, like_q])

    if artist_filter:
        where_clauses.append("artist LIKE ?")
        params.append(f"%{artist_filter}%")

    if source_filter:
        where_clauses.append("source = ?")
        params.append(source_filter)

    where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""

    # 计数
    count_row = db.execute(
        f"SELECT COUNT(*) as cnt FROM songs {where_sql}", params
    ).fetchone()
    total = count_row["cnt"] if count_row else 0

    # 查询
    rows = db.execute(
        f"SELECT * FROM songs {where_sql} ORDER BY {sort_by} {order} LIMIT ? OFFSET ?",
        params + [limit, offset]
    ).fetchall()

    songs = [dict(r) for r in rows]

    return web.json_response({
        "songs": songs,
        "total": total,
        "limit": limit,
        "offset": offset,
        "count": len(songs),
    })


async def handle_songs_db_get(request: web.Request) -> web.Response:
    """获取单首歌曲详情"""
    song_id = request.match_info.get("id", "")
    db = _get_song_db()
    row = db.execute("SELECT * FROM songs WHERE id = ?", (int(song_id),)).fetchone()
    if not row:
        return web.json_response({"error": "歌曲不存在"}, status=404)
    return web.json_response(dict(row))


async def handle_songs_db_update(request: web.Request) -> web.Response:
    """更新歌曲元数据"""
    song_id = request.match_info.get("id", "")
    db = _get_song_db()
    row = db.execute("SELECT id FROM songs WHERE id = ?", (int(song_id),)).fetchone()
    if not row:
        return web.json_response({"error": "歌曲不存在"}, status=404)

    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": "invalid json"}, status=400)

    allowed = {"title", "artist", "album", "tags", "source", "lyrics_path"}
    updates = {}
    for key in allowed:
        if key in body:
            updates[key] = str(body[key])

    if not updates:
        return web.json_response({"error": "没有可更新的字段"}, status=400)

    updates["updated_at"] = _dt.now().isoformat()
    set_clauses = [f"{k} = ?" for k in updates]
    values = list(updates.values()) + [int(song_id)]

    db.execute(f"UPDATE songs SET {', '.join(set_clauses)} WHERE id = ?", values)
    db.commit()

    row = db.execute("SELECT * FROM songs WHERE id = ?", (int(song_id),)).fetchone()
    return web.json_response({"status": "ok", "song": dict(row)})


async def handle_songs_db_delete(request: web.Request) -> web.Response:
    """删除歌曲（从数据库和磁盘）"""
    song_id = request.match_info.get("id", "")
    db = _get_song_db()
    row = db.execute("SELECT * FROM songs WHERE id = ?", (int(song_id),)).fetchone()
    if not row:
        return web.json_response({"error": "歌曲不存在"}, status=404)

    song = dict(row)
    filename = song["filename"]

    # 删除磁盘文件
    neko_dir = SONGS_DIR
    filepath = neko_dir / filename
    deleted_file = False
    if filepath.exists():
        filepath.unlink()
        deleted_file = True

    # 删除数据库记录
    db.execute("DELETE FROM songs WHERE id = ?", (int(song_id),))
    db.commit()

    return web.json_response({
        "status": "ok",
        "deleted": {"id": int(song_id), "filename": filename, "file_deleted": deleted_file},
    })


async def handle_songs_db_stats(request: web.Request) -> web.Response:
    """歌曲库统计信息"""
    db = _get_song_db()
    stats = {}

    # 总数
    stats["total"] = db.execute("SELECT COUNT(*) as cnt FROM songs").fetchone()["cnt"]

    # 按来源统计
    src_rows = db.execute(
        "SELECT source, COUNT(*) as cnt FROM songs GROUP BY source"
    ).fetchall()
    stats["by_source"] = {r["source"]: r["cnt"] for r in src_rows}

    # 按格式统计
    fmt_rows = db.execute(
        "SELECT format, COUNT(*) as cnt FROM songs GROUP BY format"
    ).fetchall()
    stats["by_format"] = {r["format"]: r["cnt"] for r in fmt_rows}

    # 总时长
    dur_row = db.execute("SELECT SUM(duration_sec) as total_dur FROM songs").fetchone()
    stats["total_duration_sec"] = round(dur_row["total_dur"] or 0, 1)

    # 最近添加
    recent = db.execute(
        "SELECT id, title, artist, created_at FROM songs ORDER BY created_at DESC LIMIT 5"
    ).fetchall()
    stats["recent_added"] = [dict(r) for r in recent]

    return web.json_response(stats)


async def handle_songs_db_rescan(request: web.Request) -> web.Response:
    """重新扫描 neko/ 目录，索引入库"""
    count = _auto_index_neko_dir()
    return web.json_response({
        "status": "ok",
        "newly_indexed": count,
        "message": f"扫描完成，新增 {count} 首歌曲" if count else "没有新歌曲",
    })


async def handle_config(request: web.Request) -> web.Response:
    """返回服务器配置信息（只读）"""
    return web.json_response({
        "rvc_root": str(RVC_ROOT),
        "songs_dir": str(SONGS_DIR),
        "output_dir": str(OUTPUT_DIR),
        "temp_dir": str(TEMP_DIR),
        "logs_dir": str(_LOG_DIR),
        "weights_dir": str(WEIGHTS_DIR),
        "index_dir": str(INDEX_DIR),
        "models_dir": str(MODELS_DIR),
        "rmvpe_dir": str(RMVPE_DIR),
        "auth_enabled": bool(_API_KEY),
        "version": "2.2.0",
        "api_port": _API_PORT,
    })


async def handle_cleanup(request: web.Request) -> web.Response:
    """手动清理临时文件

    Body(JSON, 可选): {"scope": "temp"|"all"}
      temp（默认）— 删除 temp/ 全部文件（UVR5 指纹缓存除外由调用方决定，这里全清）
      all         — 额外清理 output/ 只保留最近 20 个文件
    """
    scope = "temp"
    try:
        if request.can_read_body:
            data = await request.json()
            scope = str(data.get("scope", "temp")).lower()
    except Exception:
        pass

    removed, freed = 0, 0
    # temp/ 全清
    try:
        for f in TEMP_DIR.iterdir():
            try:
                if f.is_file():
                    freed += f.stat().st_size
                    f.unlink()
                    removed += 1
                elif f.is_dir():
                    freed += sum(p.stat().st_size for p in f.rglob("*") if p.is_file())
                    shutil.rmtree(f, ignore_errors=True)
                    removed += 1
            except Exception:
                pass
    except Exception as e:
        return web.json_response({"error": f"清理失败: {e}"}, status=500)

    if scope == "all":
        try:
            files = sorted(
                [p for p in OUTPUT_DIR.iterdir() if p.is_file()],
                key=lambda p: p.stat().st_mtime, reverse=True,
            )
            for old in files[20:]:
                try:
                    freed += old.stat().st_size
                    old.unlink()
                    removed += 1
                except Exception:
                    pass
        except Exception:
            pass

    freed_mb = round(freed / 1024 / 1024, 1)
    logger.info("手动清理(%s): 删除 %d 个文件，释放 %.1f MB", scope, removed, freed_mb)
    return web.json_response({
        "status": "ok", "scope": scope,
        "removed": removed, "freed_mb": freed_mb,
        "message": f"已删除 {removed} 个文件，释放 {freed_mb} MB",
    })


# ═══════════════ 搜索源配置 ═══════════════

# ── 支持的搜索引擎类型 ──
_SEARCH_ENGINE_META = {
    "youtube":    {"label": "YouTube",    "icon": "▶️", "desc": "全球最大视频/音乐平台，歌曲覆盖最广（yt-dlp）"},
    "netease":    {"label": "网易云音乐", "icon": "🎵", "desc": "中文歌曲搜歌精准，外链可能为试听片段"},
    "bilibili":   {"label": "Bilibili",   "icon": "📺", "desc": "B站有大量中文歌曲翻唱/现场版/搬运"},
    "soundcloud": {"label": "SoundCloud", "icon": "☁️", "desc": "独立音乐人/电子音乐丰富"},
}


async def handle_search_config_get(request: web.Request) -> web.Response:
    """获取搜索引擎配置 — GET /api/config/search_sources"""
    cfg = _load_server_config()
    return web.json_response({
        "status": "ok",
        "search_sources": cfg,
        "available_engines": _SEARCH_ENGINE_META,
    })


async def handle_search_config_put(request: web.Request) -> web.Response:
    """更新搜索引擎配置 — PUT /api/config/search_sources

    Body: {
        "enabled": ["youtube", "netease"],
        "priority": ["youtube", "netease", "bilibili"],
        "auto_detect_chinese": true,
        "netease_yt_dl_fallback": true
    }
    """
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"status": "failed", "error": "无效 JSON"}, status=400)

    # 只接受合法引擎名
    valid = set(_SEARCH_ENGINE_META.keys())
    enabled = [s for s in (data.get("enabled", []) or []) if s in valid]
    priority = [s for s in (data.get("priority", []) or []) if s in valid]

    # 补全：priority 中缺失的 enabled 引擎追加到末尾
    for eng in enabled:
        if eng not in priority:
            priority.append(eng)
    # 移除不在 enabled 中的引擎
    priority = [s for s in priority if s in enabled]

    if not enabled:
        return web.json_response({"status": "failed", "error": "至少需要启用一个搜索引擎"}, status=400)

    new_cfg = {
        "enabled": enabled,
        "priority": priority,
        "auto_detect_chinese": bool(data.get("auto_detect_chinese", True)),
        "netease_yt_dl_fallback": bool(data.get("netease_yt_dl_fallback", True)),
    }
    _save_server_config(new_cfg)

    logger.info("搜索源配置已更新: enabled=%s, priority=%s", enabled, priority)
    return web.json_response({
        "status": "ok",
        "search_sources": new_cfg,
        "message": "搜索引擎配置已保存",
    })


async def handle_audio_download(request: web.Request) -> web.Response:
    """直接下载输出音频文件"""
    filename = request.match_info.get("filename", "")
    # 安全检查：防止路径穿越
    if ".." in filename or "/" in filename or "\\" in filename:
        return web.json_response({"error": "无效的文件名"}, status=400)

    filepath = OUTPUT_DIR / filename
    if not filepath.exists():
        return web.json_response({"error": "文件不存在"}, status=404)

    # 按扩展名返回正确的 MIME（修复：此前硬编码 audio/wav 导致 MP3 被错误标注）
    _mime_map = {
        ".wav": "audio/wav", ".mp3": "audio/mpeg", ".flac": "audio/flac",
        ".ogg": "audio/ogg", ".m4a": "audio/mp4", ".opus": "audio/opus",
        ".aac": "audio/aac", ".zip": "application/zip",
    }
    content_type = _mime_map.get(filepath.suffix.lower(), "application/octet-stream")

    return web.FileResponse(
        path=str(filepath),
        headers={
            "Content-Type": content_type,
            "Content-Disposition": f'attachment; filename="{filename}"',
        },
    )


async def handle_engine_unload(request: web.Request) -> web.Response:
    """P1-2: 手动卸载模型释放 GPU 显存 — POST /api/engine/unload"""
    #   TOCTOU 防护：检查 → 短暂等待确认无并发写入 → 二次检查
    if state.processing:
        return web.json_response(
            {"status": "busy", "message": "正在处理任务，不能卸载模型"}, status=409,
        )
    await asyncio.sleep(0.1)  # 让出控制权，等待可能正在提交的任务
    if state.processing or state.task_queue:
        return web.json_response(
            {"status": "busy", "message": "检测到正在进行的任务，不能卸载模型"}, status=409,
        )
    unloaded = await asyncio.to_thread(engine.unload_model)
    return web.json_response({
        "status": "ok",
        "unloaded": unloaded,
        "message": "模型已从显存卸载" if unloaded else "当前没有已加载的模型",
    })


# ═══════════════ P2: 模型导入导出（zip） ═══════════════

async def handle_model_export(request: web.Request) -> web.Response:
    """导出模型为 zip 包 — POST /api/model/export {"model_name": "xxx"}

    打包内容：weights/{model}.pth + 匹配的 added_*.index
    输出到 OUTPUT_DIR，通过 /output/ 或 /api/audio/ 下载。
    """
    import zipfile

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_name = str(data.get("model_name", "")).strip()
    if not model_name:
        return web.json_response({"error": "请提供 model_name"}, status=400)

    model_stem = model_name[:-4] if model_name.endswith(".pth") else model_name
    pth_path = WEIGHTS_DIR / f"{model_stem}.pth"
    if not pth_path.exists():
        available = [p.stem for p in WEIGHTS_DIR.glob("*.pth")]
        return web.json_response({
            "error": f"模型不存在: {model_stem}",
            "available": available[:20],
        }, status=404)

    # 查找配套 index 文件（改进：支持多个版本索引，选择最新）
    index_files: list[Path] = []
    collected = {}  # 按版本收集索引文件
    
    for idx in sorted(INDEX_DIR.rglob(f"*{model_stem}*.index")):
        if "added_" in idx.name or "trained_" in idx.name:
            # 提取版本号（v1/v2/v3...）
            ver_match = re.search(r'_v(\d+)\.', idx.name)
            version = int(ver_match.group(1)) if ver_match else 0
            
            # 保留最新版本的索引（按修改时间）
            if version not in collected or idx.stat().st_mtime > collected[version].stat().st_mtime:
                collected[version] = idx
                logger.debug("索引候选: %s (版本%d)", idx.name, version)
    
    # 按版本倒序添加（新版本优先）
    for version in sorted(collected.keys(), reverse=True):
        index_files.append(collected[version])
        logger.debug("导出索引: %s (v%d)", collected[version].name, version)

    zip_name = f"{model_stem}_export.zip"
    zip_path = OUTPUT_DIR / zip_name

    def _do_zip():
        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED) as zf:
            zf.write(str(pth_path), arcname=f"weights/{pth_path.name}")
            for idx in index_files:
                zf.write(str(idx), arcname=f"index/{idx.name}")
            manifest = {
                "model_name": model_stem,
                "exported_at": _dt.now().isoformat(),
                "files": [f"weights/{pth_path.name}"] + [f"index/{i.name}" for i in index_files],
                "rvc_studio_version": "2.1.0",
                "index_versions": [int(re.search(r'_v(\d+)\.', i.name).group(1)) if re.search(r'_v(\d+)\.', i.name) else 0 for i in index_files],
            }
            zf.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))

    try:
        await asyncio.to_thread(_do_zip)
    except Exception as e:
        return web.json_response({"error": f"打包失败: {e}"}, status=500)

    size_mb = round(zip_path.stat().st_size / 1024 / 1024, 2)
    logger.info("模型已导出: %s (%.2f MB, 索引数=%d)", zip_name, size_mb, len(index_files))
    return web.json_response({
        "status": "ok",
        "model_name": model_stem,
        "zip_path": str(zip_path),
        "download_url": f"/output/{zip_name}",
        "size_mb": size_mb,
        "has_index": bool(index_files),
        "index_count": len(index_files),
        "message": f"模型 {model_stem} 已导出 ({size_mb} MB, {len(index_files)} 个索引)",
    })


async def handle_model_import(request: web.Request) -> web.Response:
    """从 zip 导入模型 — POST /api/model/import

    支持两种模式：
    1. JSON: {"zip_path": "本地绝对路径"}
    2. Multipart: 字段名 file 直接上传 zip
    zip 内容约定：*.pth → weights/；*.index → logs/{model}/
    （兼容任意目录结构，按扩展名识别）
    """
    import zipfile

    content_type = request.content_type or ""
    tmp_zip: Path | None = None

    if "application/json" in content_type:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)
        zip_path_str = str(data.get("zip_path", "")).strip()
        if not zip_path_str or not Path(zip_path_str).exists():
            return web.json_response({"error": f"zip 文件不存在: {zip_path_str}"}, status=404)
        src_zip = Path(zip_path_str)
    elif "multipart" in content_type:
        reader = await request.multipart()
        field = await reader.next()
        while field is not None and field.name != "file":
            field = await reader.next()
        if field is None:
            return web.json_response({"error": "缺少 file 字段"}, status=400)
        tmp_zip = TEMP_DIR / f"import_{uuid.uuid4().hex[:8]}.zip"
        try:
            with open(tmp_zip, "wb") as f:
                while True:
                    chunk = await field.read_chunk()
                    if not chunk:
                        break
                    f.write(chunk)
        except OSError as e:
            logger.error(f"导入模型写入失败(磁盘满?): {e}")
            try:
                tmp_zip.unlink(missing_ok=True)
            except Exception:
                pass
            return web.json_response({
                "error": f"写入文件失败（磁盘可能已满）: {e}",
                "error_code": "DISK_FULL",
            }, status=507)
        src_zip = tmp_zip
    else:
        return web.json_response({"error": "请使用 JSON {zip_path} 或 multipart 上传"}, status=400)

    imported_pth: list[str] = []
    imported_index: list[str] = []

    def _validate_zip_content(zf: zipfile.ZipFile) -> tuple[bool, str]:
        """验证 zip 包内容完整性"""
        has_pth = False
        has_manifest = False
        has_valid_files = False
        
        for info in zf.infolist():
            name = Path(info.filename).name
            if name.endswith(".pth"):
                has_pth = True
                has_valid_files = True
            elif name.endswith(".index"):
                has_valid_files = True
            elif name == "manifest.json":
                has_manifest = True
                try:
                    manifest_data = json.loads(zf.read(info).decode("utf-8"))
                    if not isinstance(manifest_data.get("files"), list):
                        return False, "manifest.json 格式无效（缺少 files 字段）"
                except json.JSONDecodeError as e:
                    return False, f"无法解析 manifest.json: {e}"
        
        if not has_valid_files:
            return False, "zip 中未找到有效的 .pth 或 .index 文件"
        
        if not has_pth:
            return False, "zip 中未找到 .pth 模型文件（必需）"
        
        return True, ""

    def _do_extract():
        with zipfile.ZipFile(str(src_zip), "r") as zf:
            # 先验证内容
            is_valid, error_msg = _validate_zip_content(zf)
            if not is_valid:
                raise ValueError(error_msg)
            
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = Path(info.filename).name
                # 安全：跳过路径穿越
                if ".." in info.filename:
                    logger.warning("跳过可疑路径: %s", info.filename)
                    continue
                if name.endswith(".pth"):
                    target = WEIGHTS_DIR / name
                    try:
                        with zf.open(info) as srcf, open(target, "wb") as dstf:
                            shutil.copyfileobj(srcf, dstf)
                        imported_pth.append(name)
                        logger.info("导入模型: %s", name)
                    except OSError as e:
                        logger.error(f"导入模型写入失败(磁盘满?): {e} → {name}")
                        # 清理可能的不完整文件
                        try:
                            target.unlink(missing_ok=True)
                        except Exception:
                            pass
                elif name.endswith(".index"):
                    # 改进：index 放入 logs/{model_stem}/ 目录（与训练输出一致）
                    # RVC 命名规范: added_IVF{n}_Flat_nprobe_{k}_{model}_{version}.index
                    m = re.match(
                        r"(?:added_|trained_)?IVF\d+_Flat_nprobe_\d+_(.+?)(?:_v\d+)?\.index$",
                        name)
                    if m:
                        stem_guess = m.group(1)
                    else:
                        stem_guess = Path(name).stem or "imported"
                    
                    idx_dir = INDEX_DIR / stem_guess
                    idx_dir.mkdir(parents=True, exist_ok=True)
                    target = idx_dir / name
                    
                    # 冲突处理：同名索引重命名
                    if target.exists():
                        timestamp = _dt.now().strftime("%Y%m%d_%H%M%S")
                        new_name = f"{Path(name).stem}_{timestamp}.index"
                        target = idx_dir / new_name
                        logger.warning("索引文件已存在，重命名为: %s", new_name)
                    
                    with zf.open(info) as srcf, open(target, "wb") as dstf:
                        try:
                            shutil.copyfileobj(srcf, dstf)
                        except OSError as e:
                            logger.error(f"导入索引写入失败(磁盘满?): {e} → {name}")
                            try:
                                target.unlink(missing_ok=True)
                            except Exception:
                                pass
                            continue
                    imported_index.append(target.name)
                    logger.info("导入索引: %s → %s", name, stem_guess)

    try:
        await asyncio.to_thread(_do_extract)
    except ValueError as e:
        # 自定义校验错误
        return web.json_response({
            "error": "zip 包验证失败",
            "details": str(e)
        }, status=422)
    except OSError as e:
        # 磁盘写入失败
        logger.error(f"导入模型写入失败(磁盘满?): {e}")
        return web.json_response({
            "error": f"写入文件失败（磁盘可能已满）: {e}",
            "error_code": "DISK_FULL",
        }, status=507)
    except zipfile.BadZipFile:
        return web.json_response({"error": "不是有效的 zip 文件"}, status=400)
    except Exception as e:
        return web.json_response({"error": f"导入失败: {e}"}, status=500)
    finally:
        if tmp_zip and tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    if not imported_pth and not imported_index:
        return web.json_response({"error": "zip 中未找到可导入的文件"}, status=422)

    # 清空索引缓存，让新模型立即可被发现
    engine._index_cache.clear()
    models = engine.scan_models() if engine.ready else []
    logger.info("模型导入完成: pth=%s, index=%s", imported_pth, imported_index)
    return web.json_response({
        "status": "ok",
        "imported_models": imported_pth,
        "imported_indexes": imported_index,
        "models": models,
        "message": f"导入完成: {len(imported_pth)} 个模型, {len(imported_index)} 个索引",
    })


async def handle_models(request: web.Request) -> web.Response:
    """获取模型列表"""
    models = engine.scan_models() if engine.ready else []
    return web.json_response({"models": models})


async def handle_upload_song(request: web.Request) -> web.Response:
    """上传歌曲文件

    支持两种模式：
    1. JSON 模式：{"file_path": "...", "song_name": "..."} — 从本地路径复制文件
    2. Multipart 模式：直接上传文件二进制
    """
    neko_dir = SONGS_DIR

    # 磁盘空间预检
    if not _has_disk_space(neko_dir, 200 * 1024 * 1024):  # 至少 200MB
        return web.json_response({
            "error": (
                "磁盘空间不足，无法上传文件。"
                "请清理 E 盘空间后重试。"
                "当前可用空间可能少于 200MB。"
            ),
            "error_code": "DISK_FULL",
        }, status=507)  # 507 Insufficient Storage

    neko_dir.mkdir(parents=True, exist_ok=True)

    content_type = request.content_type or ""

    # 模式 1: JSON — 从本地路径复制
    if "application/json" in content_type:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        file_path = data.get("file_path", "").strip()
        song_name = data.get("song_name", "").strip()

        if not file_path:
            return web.json_response({"error": "请提供文件路径"}, status=400)

        src_path = Path(file_path)
        if not src_path.exists():
            return web.json_response({"error": f"文件不存在: {file_path}"}, status=400)
        if not src_path.is_file():
            return web.json_response({"error": f"路径不是文件: {file_path}"}, status=400)

        # 音频扩展名检查
        audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4"}
        if src_path.suffix.lower() not in audio_exts:
            return web.json_response({
                "error": f"不支持的音频格式: {src_path.suffix}，支持: {', '.join(audio_exts)}"
            }, status=400)

        # 确定目标文件名
        if song_name:
            dest_name = f"{song_name}{src_path.suffix}"
        else:
            dest_name = src_path.name

        dest_path = neko_dir / dest_name
        try:
            shutil.copy2(str(src_path), str(dest_path))
        except OSError as e:
            logger.error(f"上传写入失败(磁盘满?): {e}")
            return web.json_response({
                "error": f"写入文件失败（磁盘可能已满）: {e}",
                "error_code": "DISK_FULL",
            }, status=507)

        # 自动索引到歌曲库
        try:
            _index_song_file(str(dest_path), source="upload",
                             title_override=song_name if song_name else "",
                             artist_override="")
        except Exception as idx_err:
            logger.warning(f"歌曲库索引失败: {idx_err}")

        return web.json_response({
            "status": "ok",
            "filename": dest_name,
            "path": str(dest_path),
            "message": f"歌曲《{song_name or src_path.stem}》已上传成功",
        })

    # 模式 2: Multipart — 直接上传文件
    reader = await request.multipart()
    field = await reader.next()
    if not field:
        return web.json_response({"error": "未收到文件"}, status=400)

    filename = field.filename or "song.wav"
    save_path = neko_dir / filename

    try:
        with open(str(save_path), "wb") as f:
            while True:
                chunk = await field.read_chunk()
                if not chunk:
                    break
                f.write(chunk)
    except OSError as e:
        logger.error(f"上传写入失败(磁盘满?): {e}")
        # 清理不完整的文件
        try:
            save_path.unlink(missing_ok=True)
        except Exception:
            pass
        return web.json_response({
            "error": f"写入文件失败（磁盘可能已满）: {e}",
            "error_code": "DISK_FULL",
        }, status=507)

    # 自动索引到歌曲库
    try:
        _index_song_file(str(save_path), source="upload")
    except Exception as idx_err:
        logger.warning(f"歌曲库索引失败: {idx_err}")

    return web.json_response({
        "status": "ok",
        "filename": filename,
        "path": str(save_path),
    })


async def handle_list_songs(request: web.Request) -> web.Response:
    """列出 neko/ 目录中的所有歌曲"""
    neko_dir = SONGS_DIR
    audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4"}

    songs = []
    if neko_dir.exists():
        for f in sorted(neko_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in audio_exts:
                songs.append({
                    "name": f.stem,
                    "filename": f.name,
                    "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
                })

    return web.json_response({
        "songs": songs,
        "count": len(songs),
        "message": f"共有 {len(songs)} 首歌曲" if songs else "还没有上传歌曲，请通过 upload_song 上传",
    })


# ═══════════════ 联网歌词（lrclib.net）═══════════════

async def _fetch_lrc_from_lrclib(song_name: str, artist: str) -> str:
    """从 lrclib.net 获取 LRC 时间轴歌词。

    返回 syncedLyrics（LRC 格式）；没有则返回 plainLyrics；都没有返回 ""。
    自动尝试去括号版本（如 '晴天(深情版)' → '晴天'）提高匹配率。
    """
    import urllib.request, urllib.parse, json as _json

    def _do_fetch(track: str, art: str) -> str:
        """同步 HTTP 请求（跑在线程池里）"""
        params = urllib.parse.urlencode({
            "artist_name": art,
            "track_name": track,
        })
        url = f"https://lrclib.net/api/get?{params}"
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": "RVC-Studio/2.1 (lyrics fetcher)",
            })
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = _json.loads(resp.read().decode("utf-8"))
        except Exception:
            return ""

        if not isinstance(data, dict):
            return ""

        synced = data.get("syncedLyrics", "")
        if synced and isinstance(synced, str) and synced.strip():
            return synced.strip()

        plain = data.get("plainLyrics", "")
        if plain and isinstance(plain, str) and plain.strip():
            lines = [f"[00:00.00]{line}" for line in plain.strip().split("\n") if line.strip()]
            return "\n".join(lines) if lines else ""
        return ""

    # 第一次：用原始歌名
    lrc = await asyncio.to_thread(_do_fetch, song_name, artist)
    if lrc:
        return lrc

    # 第二次：用去括号版本（如 "晴天(深情版)" → "晴天"）
    stripped = _strip_song_suffix(song_name)
    if stripped != song_name:
        logger.info("LRC 重试去括号版本: %s → %s", song_name, stripped)
        lrc2 = await asyncio.to_thread(_do_fetch, stripped, artist)
        if lrc2:
            return lrc2

    return ""


# ═══════════════ 网易云音乐下载（urllib 直调 API）═══════════════

def _sanitize_filename(name: str) -> str:
    """安全化文件名：保留 Unicode（中文等），仅剔除文件系统禁止的字符 + 控制字符。"""
    import re as _re
    # Windows 禁止: < > : " / \ | ? *  + 控制字符(0x00-0x1F, 0x7F)
    name = _re.sub(r'[\x00-\x1f\x7f<>:"/\\|?*]', '_', name)
    # 去掉首尾空格和点
    name = name.strip(". ")
    return name[:120] if name else "unknown_song"


def _strip_song_suffix(title: str) -> str:
    """去掉歌名中的括号后缀，用于搜索/歌词匹配。
    e.g. '晴天(深情版)' → '晴天'
         'Give Me Your Love (Live)' → 'Give Me Your Love'
    """
    import re as _re
    # 匹配末尾的全角/半角括号及内容
    cleaned = _re.sub(r'\s*[（(][^）)]*[）)]\s*$', '', title)
    return cleaned.strip() if cleaned.strip() else title.strip()


async def _download_from_netease(song_name: str, artist: str, output_dir: str,
                                 yt_fallback: bool = True) -> dict:
    """从网易云音乐搜索并下载歌曲（零外部依赖，urllib 直调）。

    Step 1: 搜索 → 返回候选列表
    Step 2: 逐个尝试外链下载 mp3（/song/media/outer/url）
    Step 3: 检测试听片段（<0.5MB）→ 自动 yt-dlp 兜底（可由 yt_fallback 控制）
    Step 4: 全部失败时 → yt-dlp 搜索兜底（可由 yt_fallback 控制）

    Args:
        yt_fallback: 是否在网易云外链失败/试听片段时用 yt-dlp 兜底下载完整版

    返回: {"status": "ok"/"failed", "candidates": [...], ...}
    """
    import re as _re
    import urllib.request, urllib.parse, json as _json, subprocess as _sp
    import ssl as _ssl

    search_query = f"{artist} {song_name}" if artist else song_name
    safe_name = _sanitize_filename(song_name)

    # 最小文件大小阈值：大于此值的 mp3 才认为是完整歌曲
    MIN_FILE_BYTES = 512 * 1024  # 0.5MB

    # ── Step 1: 搜索 ──
    search_data = urllib.parse.urlencode({
        "s": search_query,
        "type": 1,     # 1=单曲
        "limit": 3,
        "offset": 0,
    }).encode("utf-8")

    ctx = _ssl.create_default_context()

    try:
        req = urllib.request.Request(
            "https://music.163.com/api/search/get",
            data=search_data,
            headers={
                "Referer": "https://music.163.com/",
                "Content-Type": "application/x-www-form-urlencoded",
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            },
        )
        with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
            search_res = _json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        logger.warning("网易云搜索失败: %s", e)
        return {"status": "failed", "error": f"网易云搜索失败: {e}"}

    songs = (search_res.get("result", {}) or {}).get("songs", []) or []
    if not songs:
        return {"status": "failed", "error": f"网易云未搜到《{song_name}》，试试换关键词或手动上传？"}

    # ── 构建候选列表 ──
    candidates = []
    for s in songs[:5]:
        sid = s.get("id")
        if not sid:
            continue
        title = s.get("name", "")
        artists_str = ", ".join(a.get("name", "") for a in (s.get("artists", []) or []))
        dur = int(s.get("duration", 0) or 0) // 1000
        candidates.append({
            "song_id": sid,
            "title": title,
            "artist": artists_str,
            "duration_sec": dur,
            "album": (s.get("album", {}) or {}).get("name", ""),
        })

    if not candidates:
        return {"status": "failed", "error": f"网易云搜索结果无效，无法下载《{song_name}》"}

    logger.info("网易云找到 %d 个候选: %s", len(candidates),
                 ", ".join(f"{c['title']}-{c['artist']}" for c in candidates[:3]))

    # ── 外链下载函数 ──
    def _download_from_url(url: str, dest: Path) -> bool:
        """用 urllib 下载文件，返回是否成功"""
        try:
            dl_req = urllib.request.Request(url, headers={
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://music.163.com/",
            })
            with urllib.request.urlopen(dl_req, timeout=120, context=ctx) as dl_resp:
                content_type = dl_resp.headers.get("Content-Type", "")
                if "json" in content_type or "text/html" in content_type:
                    first_bytes = dl_resp.read(512)
                    if first_bytes.startswith(b"{"):
                        return False
                    with open(dest, "wb") as f:
                        f.write(first_bytes)
                        while True:
                            chunk = dl_resp.read(65536)
                            if not chunk:
                                break
                            f.write(chunk)
                else:
                    with open(dest, "wb") as f:
                        while True:
                            chunk = dl_resp.read(65536)
                            if not chunk:
                                break
                            f.write(chunk)
            return dest.exists() and dest.stat().st_size > 1024
        except Exception as e:
            logger.debug("URL 下载失败: %s → %s", url, e)
            return False

    # ── yt-dlp 兜底下载函数 ──
    def _ytdlp_fallback(song_id: int, dest_stem: str) -> bool:
        """用 yt-dlp 从网易云页面下载完整音频"""
        ytdlp_exe = str(RVC_ROOT / "runtime" / "Scripts" / "yt-dlp.exe")
        if not os.path.isfile(ytdlp_exe):
            ytdlp_exe = "yt-dlp"
        ncm_url = f"https://music.163.com/song?id={song_id}"
        try:
            env = os.environ.copy()
            ffmpeg_path = RVC_ROOT / "ffmpeg.exe"
            if ffmpeg_path.exists():
                env["PATH"] = str(ffmpeg_path.parent) + os.pathsep + env.get("PATH", "")
            out_tpl = str(Path(output_dir) / f"{dest_stem}.%(ext)s")
            proc = _sp.run(
                [ytdlp_exe, ncm_url, "-f", "bestaudio", "--extract-audio",
                 "--audio-format", "mp3", "--audio-quality", "0",
                 "-o", out_tpl,
                 "--no-playlist", "--no-warnings", "--socket-timeout", "30",
                 "--retries", "3", "--max-filesize", "100m"],
                capture_output=True, text=True, timeout=300, env=env,
            )
            expected = Path(output_dir) / f"{dest_stem}.mp3"
            return proc.returncode == 0 and expected.exists() and expected.stat().st_size > 1024
        except Exception as e:
            logger.warning("yt-dlp 兜底异常: %s", e)
            return False

    # ── 逐个候选尝试下载（外链 → 检测试听 → yt-dlp 兜底）──
    for idx, cand in enumerate(candidates):
        cid = cand["song_id"]
        ctitle = cand["title"]
        cartist = cand["artist"]
        cdur = cand["duration_sec"]

        c_safe = _sanitize_filename(ctitle) if ctitle else f"netease_{cid}"
        mp3_path = Path(output_dir) / f"{c_safe}.mp3"

        logger.info("尝试 #%d: %s - %s (id=%s, %ds)", idx + 1, ctitle, cartist, cid, cdur)

        # Step A: 外链下载
        outer_url = f"https://music.163.com/song/media/outer/url?id={cid}.mp3"
        ok = await asyncio.to_thread(_download_from_url, outer_url, mp3_path)

        # Step B: 检测试听片段（改进：结合文件大小+比特率判定，避免短歌误判）
        if ok:
            fsize = mp3_path.stat().st_size
            # 改进检测逻辑：结合文件大小 + 网易云 API 时长 + 比特率
            is_preview = (
                fsize < MIN_FILE_BYTES and        # < 0.5MB
                cdur > 120 and                    # > 120s（调整至120s，避免短歌误判）
                (fsize / max(1, cdur)) < 8000     # 平均比特率 < 64kbps（典型试听）
            )
            if is_preview:
                bitrate_kbps = (fsize * 8 / 1024) / cdur if cdur > 0 else 0
                if yt_fallback:
                    logger.info("检测到试听片段（%.2fMB, %.1f kbps），改用 yt-dlp 下载完整版", 
                               fsize / 1024 / 1024, bitrate_kbps)
                    mp3_path.unlink(missing_ok=True)
                    ok = await asyncio.to_thread(_ytdlp_fallback, cid, c_safe)
                    if ok:
                        logger.info("yt-dlp 下载完整版成功: %s", c_safe)
                else:
                    logger.info("检测到试听片段（%.2fMB, %.1f kbps），yt_fallback=False 跳过",
                               fsize / 1024 / 1024, bitrate_kbps)
                    ok = False

        # Step C: 外链失败 → yt-dlp 兜底
        if not ok and yt_fallback:
            mp3_path.unlink(missing_ok=True)
            logger.info("外链失败，尝试 yt-dlp: music.163.com/song?id=%s", cid)
            ok = await asyncio.to_thread(_ytdlp_fallback, cid, c_safe)

        if ok:
            final_size = round(mp3_path.stat().st_size / 1024 / 1024, 2)
            logger.info("网易云下载成功: %s (%.2fMB)", c_safe, final_size)
            return {
                "status": "ok",
                "filename": f"{c_safe}.mp3",
                "path": str(mp3_path),
                "song_name": ctitle,
                "artist": cartist,
                "duration": cdur,
                "size_mb": final_size,
                "source": "netease",
                "candidates": candidates,
                "message": f"已从网易云下载《{ctitle}》（{final_size}MB）",
            }

        # 这个候选失败，试下一个
        mp3_path.unlink(missing_ok=True)

    # ── 全部候选失败 ──
    return {
        "status": "failed",
        "error": f"网易云《{song_name}》全部 {len(candidates)} 个候选下载失败（外链+yt-dlp兜底均未成功）",
        "candidates": candidates,
        "message": (
            f"喵～网易云上的《{song_name}》都下载失败了…\n"
            f"已尝试: {', '.join(c['title'] for c in candidates)}\n"
            f"试试换关键词搜索，或通过 upload_song 手动上传歌曲文件。"
        ),
    }


# ═══════════════ 搜索下载主处理函数 ═══════════════

async def handle_search_and_download(request: web.Request) -> web.Response:
    """联网搜索并下载歌曲音频（多引擎可配置）。

    请求体：
    {
        "song_name": "歌曲名称",     // 必填
        "artist": "歌手名",         // 可选
        "source": "auto",           // 可选: "auto" | "netease" | "youtube" | "bilibili" | "soundcloud"
        "max_duration": 600,        // 可选: 最大时长（秒），默认 600
    }

    auto 策略（从服务端配置读取）：
    - 按配置的 enabled + priority 顺序逐个尝试
    - auto_detect_chinese=True 时：中文歌名→netease优先，否则youtube优先
    - netease_yt_dl_fallback=True 时：网易云试听片段自动用YouTube搜完整版
    source 强制指定时仅用指定源。
    """
    import re

    neko_dir = SONGS_DIR
    neko_dir.mkdir(parents=True, exist_ok=True)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({
            "status": "failed",
            "error": "无效的 JSON 格式",
            "message": "请求体不是合法的 JSON，请检查编码（需 UTF-8）",
        }, status=400)

    song_name = data.get("song_name", "").strip()
    artist = data.get("artist", "").strip()
    source = str(data.get("source", "auto")).strip().lower()
    max_duration = int(data.get("max_duration", 600))

    if not song_name:
        return web.json_response({
            "status": "failed",
            "error": "请提供歌曲名称",
            "message": "喵～还没有告诉我要搜什么歌呢，请在 song_name 字段填写歌曲名。",
        }, status=400)

    valid_sources = {"auto", "netease", "youtube", "bilibili", "soundcloud"}
    if source not in valid_sources:
        return web.json_response({
            "status": "failed",
            "error": f"不支持的搜索源: {source}",
            "message": f"搜索源「{source}」不支持，可选: {', '.join(sorted(valid_sources))}",
        }, status=400)

    # ── 读取服务端配置 ──
    search_cfg = _load_server_config()

    # ── 检测输入乱码 ──
    if re.search(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', song_name):
        return web.json_response({
            "status": "failed",
            "error": "歌曲名包含非法字符",
            "message": (
                "歌曲名编码异常（可能不是 UTF-8），请确认请求的 Content-Type 为 "
                "application/json; charset=utf-8"
            ),
        }, status=400)

    # 先检查本地是否已有这首歌
    audio_exts = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus", ".aac", ".mp4"}
    song_name_lower = song_name.lower().strip()
    for f in neko_dir.glob("*"):
        if f.is_file() and f.suffix.lower() in audio_exts:
            fn_lower = f.stem.lower()
            if song_name_lower == fn_lower or song_name_lower in fn_lower or fn_lower in song_name_lower:
                try:
                    _index_song_file(str(f), source="local")
                except Exception:
                    pass
                return web.json_response({
                    "status": "already_exists",
                    "filename": f.name,
                    "path": str(f),
                    "song_name": f.stem,
                    "message": f"歌曲《{f.stem}》已经在本地啦，无需重复下载 💿",
                })

    # ── 判断搜索策略 ──
    has_chinese = bool(re.search(r'[\u4e00-\u9fff]', song_name))

    def _pick_order(req_source: str) -> list[str]:
        """根据请求的源和配置，返回尝试顺序"""
        enabled = search_cfg.get("enabled", ["youtube", "netease"])
        priority = search_cfg.get("priority", enabled)

        # 用户强制指定了某个源
        if req_source != "auto":
            if req_source in enabled:
                return [req_source]
            return []  # 被禁用，返回空

        # auto 模式：从配置的 priority 中筛选启用的
        order = [s for s in priority if s in enabled]

        # 中文自动检测：netease 排最前
        if has_chinese and search_cfg.get("auto_detect_chinese", True) and "netease" in order:
            order.remove("netease")
            order.insert(0, "netease")

        return order

    search_query = f"{artist} {song_name}" if artist else song_name
    tried: list[str] = []
    ok_results: list[dict] = []
    all_candidates: list[dict] = []
    last_error = "所有搜索源均未找到歌曲"

    # ── 遍历所有搜索引擎，全部试一遍 ──
    for eng in _pick_order(source):
        logger.info("🔍 搜索《%s》(%s)", song_name, eng)
        if eng == "netease":
            result = await _download_from_netease(
                song_name, artist, str(neko_dir),
                yt_fallback=search_cfg.get("netease_yt_dl_fallback", True),
            )
        elif eng == "youtube":
            result = await _download_with_ytdlp(
                search_query=search_query, output_dir=str(neko_dir),
                song_name=song_name, max_duration=max_duration,
                search_prefix="ytsearch",
            )
        elif eng == "bilibili":
            result = await _download_with_ytdlp(
                search_query=search_query, output_dir=str(neko_dir),
                song_name=song_name, max_duration=max_duration,
                search_prefix="bilisearch",
            )
        elif eng == "soundcloud":
            result = await _download_with_ytdlp(
                search_query=search_query, output_dir=str(neko_dir),
                song_name=song_name, max_duration=max_duration,
                search_prefix="scsearch",
            )
        tried.append(eng)
        if result.get("status") == "ok":
            ok_results.append(result)
        else:
            if result.get("candidates"):
                all_candidates.extend(result.get("candidates", []))
            if result.get("error"):
                last_error = result.get("error", last_error)

    # ── 有成功的结果：比较文件大小，选最大的（规避版权截断） ──
    if ok_results:
        from pathlib import Path as _Path
        best = ok_results[0]
        best_bytes = -1
        for r in ok_results:
            rpath = r.get("path", "")
            try:
                fsize = _Path(rpath).stat().st_size if rpath else 0
                r["_fsize_bytes"] = fsize
            except Exception:
                r["_fsize_bytes"] = 0
            if r["_fsize_bytes"] > best_bytes:
                best_bytes = r["_fsize_bytes"]
                best = r

        # 淘汰较小的文件（跳过同名路径：不同源可能写入同一文件导致覆盖）
        best_path = best.get("path", "")
        for r in ok_results:
            if r is not best:
                rpath = r.get("path", "")
                if rpath and rpath != best_path:
                    try:
                        _Path(rpath).unlink(missing_ok=True)
                        logger.info("🗑️ 淘汰较小文件 (%s %.2fMB): %s",
                                   r.get("source", "?"), r.get("_fsize_bytes", 0) / 1024 / 1024, rpath)
                    except Exception as e:
                        logger.debug("淘汰文件失败: %s", e)
                elif rpath == best_path:
                    logger.info("跳过同名路径淘汰 (%s, 同文件已作为最优保留)", r.get("source", "?"))
            # 清理临时字段
            r.pop("_fsize_bytes", None)
        best.pop("_fsize_bytes", None)

        # ── 索引入库 ──
        downloaded_path = best.get("path", "")
        src_label = best.get("source", tried[0] if tried else "unknown")
        try:
            _index_song_file(downloaded_path, source=src_label,
                             title_override=best.get("song_name", song_name),
                             artist_override=best.get("artist", artist))
        except Exception as idx_err:
            logger.warning("歌曲库索引失败: %s", idx_err)

        # ── 保存搜索别名（跨语言歌名映射，方便后续 sing_song 直接命中）──
        query = best.get("query_name", song_name)
        saved = best.get("song_name", song_name)
        if query != saved:
            _save_search_alias(query, saved)

        # ── 联网获取 LRC 歌词 ──
        lyrics_text = ""
        try:
            lrc = await _fetch_lrc_from_lrclib(
                best.get("song_name", song_name),
                best.get("artist", artist),
            )
            if lrc:
                lyrics_text = "\n".join(
                    item["text"] for item in parse_lrc_lyrics(lrc) if item["text"]
                )
                best["lrc"] = lrc
                best["lyrics"] = lyrics_text
                logger.info("📝 LRC 歌词获取成功 (%d 行)", len(lyrics_text.split("\n")) if lyrics_text else 0)
            else:
                logger.info("📝 未找到在线歌词（lrclib.net 无匹配）")
        except Exception as lrc_err:
            logger.debug("歌词获取异常（非致命）: %s", lrc_err)

        best["source"] = src_label
        # ── 明确区分搜索词和实际保存名 ──
        best["query_name"] = song_name
        best["song_name"] = best.get("song_name", song_name)
        size_mb = best.get("size_mb", 0)
        artist_info = best.get("artist", "")
        artist_str = f" - {artist_info}" if artist_info else ""
        download_count = len(ok_results)
        multi_hint = f" | 从{download_count}个源中选了最大的" if download_count > 1 else ""
        best["message"] = f"🎵 已下载《{best['song_name']}》{artist_str}（{size_mb}MB）{multi_hint}"
        return web.json_response(best)

    # ── 全部失败 ──
    tried_str = " → ".join(tried)
    candidate_hint = ""
    if all_candidates:
        names = [f"《{c['title']}》-{c['artist']}" for c in all_candidates[:5]]
        candidate_hint = f"\n搜索到以下结果但下载失败: {', '.join(names)}"

    enabled_engines = ', '.join(search_cfg.get("enabled", []))
    return web.json_response({
        "status": "failed",
        "error": last_error,
        "song_name": song_name,
        "tried_sources": tried,
        "candidates": all_candidates,
        "enabled_engines": enabled_engines,
        "message": (
            f"喵～没能从网上找到《{song_name}》的可用音频呢 😿\n"
            f"已尝试: {tried_str}{candidate_hint}\n"
            f"当前启用引擎: {enabled_engines}\n"
            f"建议: 1) 试试换关键词  2) 指定歌手名  3) 在设置中调整搜索引擎  4) 通过 upload_song 手动上传"
        ),
    }, status=502)


async def _download_with_ytdlp(
    search_query: str,
    output_dir: str,
    song_name: str,
    max_duration: int = 600,
    search_prefix: str = "ytsearch",  # 新增：支持可配置的搜索前缀
) -> dict:
    """使用 yt-dlp 搜索并下载音频
    
    Args:
        search_query: 搜索关键词
        output_dir: 输出目录
        song_name: 歌曲名称（用于生成文件名）
        max_duration: 最大时长（秒）
        search_prefix: 搜索前缀（ytsearch=YouTube, bilibisearch=B站, soundcloudsearch=SoundCloud）
    """
    import re
    import subprocess as _sp

    # 安全的文件名（去除可能导致问题的字符）+ 来源后缀避免覆盖
    safe_song_name = re.sub(r'[<>:"/\\|?*]', '_', song_name)[:70]
    _src_tag = {"ytsearch": "youtube", "bilisearch": "bilibili", "scsearch": "soundcloud"}.get(search_prefix, search_prefix)
    output_template = os.path.join(output_dir, f"{safe_song_name}_{_src_tag}.%(ext)s")

    # 用绝对路径调用 yt-dlp（runtime/Scripts/ 不一定在 PATH）
    _ytdlp_exe = str(RVC_ROOT / "runtime" / "Scripts" / "yt-dlp.exe")
    if not os.path.isfile(_ytdlp_exe):
        _ytdlp_exe = "yt-dlp"  # 回退到系统 PATH

    try:
        # 先搜索获取视频信息
        search_cmd = [
            _ytdlp_exe,
            f"{search_prefix}1:{search_query}",  # 使用参数而非硬编码
            "--dump-json",
            "--no-playlist",
            "--no-warnings",
            "--socket-timeout", "15",
        ]

        logger.info("从 %s 搜索: %s", search_prefix, search_query)
        proc = await asyncio.to_thread(
            _sp.run, search_cmd,
            capture_output=True, text=True,
            timeout=30,
        )

        if proc.returncode != 0:
            error_msg = proc.stderr or "无详细错误信息"
            # 记录完整错误便于调试
            logger.debug("yt-dlp 详细错误输出:\n%s", error_msg)
            return {
                "status": "failed",
                "error": f"{search_prefix} 搜索失败 (代码: {proc.returncode})",
                "details": error_msg[-1000:] if error_msg else "",  # 最后1000字符
                "hint": "检查网络连接、关键词、yt-dlp版本等"
            }
        
        if not proc.stdout.strip():
            return {
                "status": "failed",
                "error": "搜索无结果（无有效的JSON输出）",
                "hint": f"关键词《{search_query}》在{search_prefix}上可能无结果，试试换源"
            }

        # 解析搜索结果
        try:
            info = json.loads(proc.stdout.strip().split("\n")[0])
        except (json.JSONDecodeError, IndexError):
            # 可能有多行，取第一行有效 JSON
            lines = proc.stdout.strip().split("\n")
            info = None
            for line in lines:
                try:
                    info = json.loads(line)
                    break
                except json.JSONDecodeError:
                    continue
            if info is None:
                logger.error("无法解析yt-dlp输出JSON，原始内容: %s", proc.stdout[:500])
                return {"status": "failed", "error": "解析搜索结果失败，yt-dlp输出格式异常"}

        video_title = info.get("title", search_query)
        video_url = info.get("webpage_url", "") or info.get("url", "")
        duration = info.get("duration", 0) or 0

        if duration > max_duration:
            return {
                "status": "failed",
                "error": f"视频时长 {duration}s 超过限制 {max_duration}s",
                "video_title": video_title,
                "duration": duration,
            }

        logger.info("找到: %s (%ds)", video_title, duration)

        # 下载音频
        download_cmd = [
            _ytdlp_exe,
            video_url or f"ytsearch1:{search_query}",
            "-f", "bestaudio[ext=m4a]/bestaudio/best",
            "--extract-audio",
            "--audio-format", "mp3",
            "--audio-quality", "0",
            "-o", output_template,
            "--no-playlist",
            "--no-warnings",
            "--socket-timeout", "30",
            "--retries", "3",
            "--max-filesize", "100m",
            "--no-mtime",
        ]

        # Windows 下优先用 ffmpeg 所在目录
        env = os.environ.copy()
        ffmpeg_path = RVC_ROOT / "ffmpeg.exe"
        if ffmpeg_path.exists():
            env["PATH"] = str(ffmpeg_path.parent) + os.pathsep + env.get("PATH", "")

        logger.info("开始下载: %s", video_title)
        proc = await asyncio.to_thread(
            _sp.run, download_cmd,
            capture_output=True, text=True,
            timeout=300,
            env=env,
        )

        if proc.returncode != 0:
            return {
                "status": "failed",
                "error": f"下载失败: {proc.stderr[:500] if proc.stderr else 'unknown error'}",
                "video_title": video_title,
            }

        # 查找下载的文件（output_template = {safe_song_name}_{_src_tag}.{ext}）
        downloaded_file = None
        # 第一轮：精确匹配（带来源后缀 + 不带来源后缀两种 pattern）
        for ext in [".mp3", ".m4a", ".webm", ".opus", ".ogg", ".wav", ".flac"]:
            for pattern in (f"{safe_song_name}_{_src_tag}{ext}", f"{safe_song_name}{ext}"):
                candidate = os.path.join(output_dir, pattern)
                if os.path.exists(candidate):
                    downloaded_file = candidate
                    break
            if downloaded_file:
                break

        if not downloaded_file:
            # 第二轮：模糊搜索（兜底）
            for f in os.listdir(output_dir):
                if safe_song_name[:20] in f and any(f.endswith(e) for e in [".mp3", ".m4a", ".webm", ".opus"]):
                    downloaded_file = os.path.join(output_dir, f)
                    break

        if downloaded_file:
            file_size_mb = round(os.path.getsize(downloaded_file) / 1024 / 1024, 2)
            logger.info("下载成功: %s (%.2fMB)", os.path.basename(downloaded_file), file_size_mb)
            return {
                "status": "ok",
                "filename": os.path.basename(downloaded_file),
                "path": str(downloaded_file),
                "song_name": song_name,
                "video_title": video_title,
                "duration": duration,
                "size_mb": file_size_mb,
                "message": f"已下载《{video_title}》（{file_size_mb}MB）",
            }
        else:
            return {
                "status": "failed",
                "error": "下载完成但未找到输出文件",
                "video_title": video_title,
            }

    except _sp.TimeoutExpired:
        return {"status": "failed", "error": "下载超时（5分钟）"}
    except FileNotFoundError:
        return {
            "status": "failed",
            "error": (
                "yt-dlp 未安装。请运行: pip install yt-dlp\n"
                "yt-dlp 用于从 YouTube/Bilibili 等平台搜索和下载歌曲音频。"
            )
        }
    except Exception as e:
        return {"status": "failed", "error": f"下载异常: {str(e)}"}


async def handle_separate(request: web.Request) -> web.Response:
    """独立人声分离"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    input_path = data.get("input_path", "")
    model_name = data.get("model_name", "HP5_only_main_vocal")
    agg = int(data.get("agg", 10))
    format0 = data.get("format", "wav")
    vocal_root = data.get("vocal_root") or None
    ins_root = data.get("ins_root") or None

    if not input_path or not Path(input_path).exists():
        return web.json_response({"error": "输入文件不存在"}, status=400)

    try:
        result = await asyncio.to_thread(
            engine.separate_vocals,
            input_path, str(TEMP_DIR),
            model_name=model_name,
            agg=agg,
            format0=format0,
            vocal_root=vocal_root,
            ins_root=ins_root,
        )
        return web.json_response({
            "status": "ok",
            "vocal_path": result.get("vocal", ""),
            "instrument_path": result.get("instrument", ""),
        })
    except Exception as e:
        return web.json_response({"error": f"分离失败: {e}"}, status=500)


# ═══════════════ 推理 API（独立单次/批量转换） ═══════════════

async def handle_infer_refresh(request: web.Request) -> web.Response:
    """刷新模型列表和索引"""
    models = engine.scan_models()
    return web.json_response({"models": models})


async def handle_infer_clean(request: web.Request) -> web.Response:
    """卸载当前音色"""
    try:
        # 清理 VC 的 pipeline
        if engine._vc:
            engine._vc.pipeline = None
            engine._vc.net_g = None
            engine._vc.tgt_sr = None
            engine._vc.cpt = None
            engine._vc.version = None
            engine._vc.if_f0 = None
        return web.json_response({"status": "ok", "message": "Model unloaded"})
    except Exception as e:
        return web.json_response({"error": str(e)}, status=500)


async def handle_infer_convert(request: web.Request) -> web.Response:
    """单次音色转换"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    input_path = data.get("input_path", "")
    model_name = (data.get("model_name") or "").strip()
    pitch_shift = int(data.get("pitch_shift", 0))
    f0_method = data.get("f0_method", "rmvpe")
    index_rate = float(data.get("index_rate", 0.75))
    protect = float(data.get("protect", 0.33))
    filter_radius = int(data.get("filter_radius", 3))
    resample_sr = int(data.get("resample_sr", 0))
    rms_mix_rate = float(data.get("rms_mix_rate", 0.55))
    f0_file = data.get("f0_file", None)
    index_path = data.get("index_path", None)

    if not input_path or not Path(input_path).exists():
        return web.json_response({"error": "输入文件不存在"}, status=400)
    if not model_name:
        return web.json_response({"error": "请提供模型名称"}, status=400)

    try:
        audio_data = await asyncio.to_thread(
            engine.convert_voice,
            input_path, model_name, pitch_shift,
            f0_method, index_rate, protect,
            filter_radius, resample_sr, rms_mix_rate,
            f0_file, index_path,
        )
        if audio_data:
            sr, audio = audio_data
            output_path = TEMP_DIR / f"infer_{uuid.uuid4().hex[:8]}.wav"
            sf.write(str(output_path), audio, sr)
            return web.json_response({
                "status": "ok",
                "output_path": str(output_path),
                "sample_rate": sr,
                "duration": len(audio) / sr,
            })
        else:
            return web.json_response({"error": "转换失败"}, status=500)
    except Exception as e:
        return web.json_response({"error": f"转换失败: {e}"}, status=500)


async def handle_infer_convert_batch(request: web.Request) -> web.Response:
    """批量音色转换"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    input_dir = data.get("input_dir", "")
    model_name = (data.get("model_name") or "").strip()
    pitch_shift = int(data.get("pitch_shift", 0))
    f0_method = data.get("f0_method", "rmvpe")
    index_rate = float(data.get("index_rate", 0.75))
    protect = float(data.get("protect", 0.33))
    filter_radius = int(data.get("filter_radius", 3))
    resample_sr = int(data.get("resample_sr", 0))
    rms_mix_rate = float(data.get("rms_mix_rate", 1.0))
    output_format = data.get("format", "wav")
    output_dir = data.get("output_dir", "")

    if not input_dir or not Path(input_dir).exists():
        return web.json_response({"error": "输入目录不存在"}, status=400)
    if not model_name:
        return web.json_response({"error": "请提供模型名称"}, status=400)

    out_dir = Path(output_dir) if output_dir else OUTPUT_DIR / f"batch_{uuid.uuid4().hex[:8]}"
    out_dir.mkdir(parents=True, exist_ok=True)

    audio_exts = [".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus"]
    input_files = [f for f in Path(input_dir).glob("*") if f.suffix.lower() in audio_exts]

    results = []
    for f in input_files:
        try:
            audio_data = await asyncio.to_thread(
                engine.convert_voice,
                str(f), model_name, pitch_shift,
                f0_method, index_rate, protect,
                filter_radius, resample_sr, rms_mix_rate,
            )
            if audio_data:
                sr, audio = audio_data
                out_name = f"{f.stem}_converted.{output_format}"
                out_path = out_dir / out_name
                sf.write(str(out_path), audio, sr)
                results.append({"input": str(f), "output": str(out_path), "status": "ok"})
            else:
                results.append({"input": str(f), "status": "failed", "error": "转换失败"})
        except Exception as e:
            results.append({"input": str(f), "status": "failed", "error": str(e)})

    return web.json_response({
        "status": "ok",
        "output_dir": str(out_dir),
        "total": len(input_files),
        "success": sum(1 for r in results if r["status"] == "ok"),
        "results": results,
    })


# ═══════════════ CKPT 处理 API ═══════════════

async def handle_ckpt_merge(request: web.Request) -> web.Response:
    """模型融合"""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_a = data.get("model_a", "")
    model_b = data.get("model_b", "")
    alpha = float(data.get("alpha", 0.5))
    sample_rate = data.get("sample_rate", "40k")
    f0 = data.get("f0", True)
    version = data.get("version", "v2")
    info = data.get("info", "")
    save_name = data.get("save_name", "")

    if not model_a or not model_b:
        return web.json_response({"error": "请提供两个模型路径"}, status=400)

    try:
        import subprocess
        pycmd = sys.executable
        merge_script = RVC_ROOT / "tools" / "ckpt_merge.py"
        if not merge_script.exists():
            # Fallback: use infer-web.py's built-in merge
            merge_script = RVC_ROOT / "tools" / "app.py"

        cmd = [
            pycmd, str(merge_script),
            model_a, model_b,
            str(alpha), sample_rate,
            "True" if f0 else "False",
            info, save_name, version,
        ]
        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=300,
        )
        return web.json_response({
            "status": "ok",
            "message": "模型融合完成",
            "output": result.stdout[-1000:] if result.stdout else "",
        })
    except Exception as e:
        return web.json_response({"error": f"融合失败: {e}"}, status=500)


async def handle_ckpt_modify(request: web.Request) -> web.Response:
    """修改模型信息"""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_path = data.get("model_path", "")
    info = data.get("info", "")
    save_name = data.get("save_name", "")

    if not model_path or not info:
        return web.json_response({"error": "请提供模型路径和新信息"}, status=400)

    try:
        import torch
        ckpt = torch.load(model_path, map_location="cpu")
        ckpt["info"] = info
        if not save_name:
            save_name = Path(model_path).stem
        save_path = Path(model_path).parent / f"{save_name}.pth"
        torch.save(ckpt, str(save_path))
        return web.json_response({
            "status": "ok",
            "message": f"模型信息已修改，保存至 {save_path}",
        })
    except Exception as e:
        return web.json_response({"error": f"修改失败: {e}"}, status=500)


async def handle_ckpt_show(request: web.Request) -> web.Response:
    """查看模型信息"""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_path = data.get("model_path", "")
    if not model_path or not Path(model_path).exists():
        return web.json_response({"error": "模型文件不存在"}, status=400)

    try:
        import torch
        ckpt = torch.load(model_path, map_location="cpu")
        info = ckpt.get("info", "N/A")
        sr = ckpt.get("sr", "N/A")
        f0 = ckpt.get("f0", "N/A")
        version = ckpt.get("version", "N/A")
        epoch = ckpt.get("epoch", "N/A")
        step = ckpt.get("step", "N/A")
        return web.json_response({
            "status": "ok",
            "info": info,
            "sample_rate": sr,
            "f0": f0,
            "version": version,
            "epoch": epoch,
            "step": step,
        })
    except Exception as e:
        return web.json_response({"error": f"读取失败: {e}"}, status=500)


async def handle_ckpt_extract(request: web.Request) -> web.Response:
    """从大模型提取小模型"""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_path = data.get("model_path", "")
    save_name = data.get("save_name", "")
    sample_rate = data.get("sample_rate", "40k")
    f0 = data.get("f0", True)
    version = data.get("version", "v2")
    info = data.get("info", "")

    if not model_path or not Path(model_path).exists():
        return web.json_response({"error": "模型文件不存在"}, status=400)

    try:
        import torch
        from collections import OrderedDict

        ckpt = torch.load(model_path, map_location="cpu")
        if "model" in ckpt:
            ckpt = ckpt["model"]

        opt = OrderedDict()
        opt["weight"] = {}
        for key in ckpt.keys():
            if "enc_q" in key:
                continue
            opt["weight"][key] = ckpt[key].half()

        # Hardcoded config per sr/version, matching extract_small_model in process_ckpt.py
        if sample_rate == "40k":
            opt["config"] = [
                1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
                [3, 7, 11],
                [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                [10, 10, 2, 2],
                512,
                [16, 16, 4, 4],
                109, 256, 40000,
            ]
        elif sample_rate == "48k":
            if version == "v1":
                opt["config"] = [
                    1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
                    [3, 7, 11],
                    [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                    [10, 6, 2, 2, 2],
                    512,
                    [16, 16, 4, 4, 4],
                    109, 256, 48000,
                ]
            else:
                opt["config"] = [
                    1025, 32, 192, 192, 768, 2, 6, 3, 0, "1",
                    [3, 7, 11],
                    [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                    [12, 10, 2, 2],
                    512,
                    [24, 20, 4, 4],
                    109, 256, 48000,
                ]
        elif sample_rate == "32k":
            if version == "v1":
                opt["config"] = [
                    513, 32, 192, 192, 768, 2, 6, 3, 0, "1",
                    [3, 7, 11],
                    [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                    [10, 4, 2, 2, 2],
                    512,
                    [16, 16, 4, 4, 4],
                    109, 256, 32000,
                ]
            else:
                opt["config"] = [
                    513, 32, 192, 192, 768, 2, 6, 3, 0, "1",
                    [3, 7, 11],
                    [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
                    [10, 8, 2, 2],
                    512,
                    [20, 16, 4, 4],
                    109, 256, 32000,
                ]

        if not info:
            info = "Extracted model."
        opt["info"] = info
        opt["version"] = version
        opt["sr"] = sample_rate
        opt["f0"] = int(f0) if isinstance(f0, (int, bool)) else int(f0)

        if not save_name:
            save_name = f"{Path(model_path).stem}_extracted"
        save_path = WEIGHTS_DIR / f"{save_name}.pth"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(opt, str(save_path))
        return web.json_response({
            "status": "ok",
            "message": f"小模型已提取，保存至 {save_path}",
            "output_path": str(save_path),
        })
    except Exception as e:
        return web.json_response({"error": f"提取失败: {e}"}, status=500)


async def handle_export_onnx(request: web.Request) -> web.Response:
    """导出 ONNX 模型"""
    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_path = data.get("model_path", "")
    output_path = data.get("output_path", "")

    if not model_path:
        return web.json_response({"error": "请提供模型路径"}, status=400)
    if not output_path:
        output_path = str(Path(model_path).with_suffix(".onnx"))

    try:
        import subprocess
        pycmd = sys.executable
        export_script = RVC_ROOT / "infer" / "modules" / "onnx" / "export.py"
        if not export_script.exists():
            export_script = RVC_ROOT / "tools" / "onnx_export.py"

        cmd = [
            pycmd, str(export_script),
            model_path, output_path,
        ]
        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=300,
        )
        return web.json_response({
            "status": "ok",
            "message": f"ONNX 导出完成，保存至 {output_path}",
            "output": result.stdout[-1000:] if result.stdout else "",
        })
    except Exception as e:
        return web.json_response({"error": f"导出失败: {e}"}, status=500)


# ═══════════════ 训练 API ═══════════════

# 训练状态
_train_state: dict[str, Any] = {
    "running": False,
    "step": "",
    "progress": 0,
    "message": "",
    "error": "",
}
_train_lock: asyncio.Lock = asyncio.Lock()


async def handle_train_preprocess(request: web.Request) -> web.Response:
    """训练 Step 1: 预处理"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)
    async with _train_lock:
        if _train_state["running"]:
            return web.json_response({"error": "已有训练任务在运行中", "step": _train_state["step"]}, status=409)
        _train_state["running"] = True
        _train_state["step"] = "预处理"
        _train_state["progress"] = 0

    try:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        model_name = (data.get("model_name") or "").strip()
        dataset_path = (data.get("dataset_path") or "").strip()
        sample_rate = data.get("sample_rate", "40k")
        version = data.get("version", "v2")
        if_f0 = str(data.get("if_f0", True)).lower() in ("true", "1", "yes")
        n_cpu = int(data.get("n_cpu", 3))
        spk_id = int(data.get("spk_id", 0))

        if not model_name:
            return web.json_response({"error": "请提供模型名称"}, status=400)
        if not dataset_path:
            return web.json_response({"error": "请提供数据集路径"}, status=400)

        import subprocess
        pycmd = sys.executable

        preprocess_script = RVC_ROOT / "infer" / "modules" / "train" / "preprocess.py"
        cmd = [
            pycmd, str(preprocess_script),
            str(RVC_ROOT / "TEMP" / model_name),
            str(sample_rate),
            str(version),
            "True" if if_f0 else "False",
            str(n_cpu),
        ]

        temp_dataset = RVC_ROOT / "TEMP" / model_name
        if temp_dataset.exists():
            shutil.rmtree(str(temp_dataset))
        shutil.copytree(dataset_path, str(temp_dataset))

        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True, cwd=str(RVC_ROOT),
            timeout=600,
        )

        _train_state["progress"] = 100
        _train_state["message"] = result.stdout[-500:] if result.stdout else "预处理完成"

        return web.json_response({
            "status": "ok",
            "message": "预处理完成",
            "output": result.stdout[-1000:] if result.stdout else "",
            "error_output": result.stderr[-500:] if result.stderr else "",
        })
    except subprocess.TimeoutExpired:
        return web.json_response({"error": "预处理超时"}, status=500)
    except Exception as e:
        return web.json_response({"error": f"预处理失败: {e}"}, status=500)
    finally:
        _train_state["running"] = False


async def handle_train_extract(request: web.Request) -> web.Response:
    """训练 Step 2: 特征提取"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)
    async with _train_lock:
        if _train_state["running"]:
            return web.json_response({"error": "已有训练任务在运行中", "step": _train_state["step"]}, status=409)
        _train_state["running"] = True
        _train_state["step"] = "特征提取"
        _train_state["progress"] = 0

    try:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        model_name = (data.get("model_name") or "").strip()
        f0_method = data.get("f0_method", "rmvpe")
        sample_rate = data.get("sample_rate", "40k")
        version = data.get("version", "v2")
        if_f0 = str(data.get("if_f0", True)).lower() in ("true", "1", "yes")
        gpus = data.get("gpus", "0")
        n_cpu = int(data.get("n_cpu", 3))
        gpus_rmvpe = data.get("gpus_rmvpe", gpus)

        if not model_name:
            return web.json_response({"error": "请提供模型名称"}, status=400)

        import subprocess
        pycmd = sys.executable

        exp_dir = RVC_ROOT / "logs" / model_name

        if if_f0:
            extract_f0_script = RVC_ROOT / "infer" / "modules" / "train" / "extract_f0_print.py"
            cmd_f0 = [
                pycmd, str(extract_f0_script),
                str(exp_dir), str(n_cpu), f0_method,
            ]
            result_f0 = await asyncio.to_thread(
                subprocess.run, cmd_f0, capture_output=True, text=True,
                cwd=str(RVC_ROOT), timeout=600,
            )
            _train_state["progress"] = 50
        else:
            result_f0 = None
            _train_state["progress"] = 50

        extract_feat_script = RVC_ROOT / "infer" / "modules" / "train" / "extract_feature_print.py"
        config_path = RVC_ROOT / "configs" / f"{version}" / f"{sample_rate}.json"

        cmd_feat = [
            pycmd, str(extract_feat_script),
            "1", gpus, "0", str(config_path), str(version),
            "True", "True", str(exp_dir), str(n_cpu),
        ]
        result_feat = await asyncio.to_thread(
            subprocess.run, cmd_feat, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=600,
        )

        _train_state["progress"] = 100
        _train_state["message"] = "特征提取完成"

        return web.json_response({
            "status": "ok",
            "message": "特征提取完成",
            "f0_output": result_f0.stdout[-500:] if result_f0 and result_f0.stdout else "",
            "feat_output": result_feat.stdout[-500:] if result_feat.stdout else "",
        })
    except subprocess.TimeoutExpired:
        return web.json_response({"error": "特征提取超时"}, status=500)
    except Exception as e:
        return web.json_response({"error": f"特征提取失败: {e}"}, status=500)
    finally:
        _train_state["running"] = False


async def handle_train_start(request: web.Request) -> web.Response:
    """训练 Step 3: 开始模型训练"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)
    async with _train_lock:
        if _train_state["running"]:
            return web.json_response({"error": "已有训练任务在运行中", "step": _train_state["step"]}, status=409)
        _train_state["running"] = True
        _train_state["step"] = "模型训练"
        _train_state["progress"] = 0

    try:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        model_name = (data.get("model_name") or "").strip()
        total_epoch = int(data.get("total_epoch", 500))
        batch_size = int(data.get("batch_size", 8))
        save_every = int(data.get("save_every", 50))
        sample_rate = data.get("sample_rate", "40k")
        version = data.get("version", "v2")
        if_f0 = str(data.get("if_f0", True)).lower() in ("true", "1", "yes")
        gpus = data.get("gpus", "0")
        pretrained_g = data.get("pretrained_g", "")
        pretrained_d = data.get("pretrained_d", "")
        if_save_latest = str(data.get("if_save_latest", False)).lower() in ("true", "1", "yes")
        if_cache_gpu = str(data.get("if_cache_gpu", False)).lower() in ("true", "1", "yes")
        if_save_every_weights = str(data.get("if_save_every_weights", False)).lower() in ("true", "1", "yes")

        if not model_name:
            return web.json_response({"error": "请提供模型名称"}, status=400)

        import subprocess
        pycmd = sys.executable

        train_script = RVC_ROOT / "infer" / "modules" / "train" / "train.py"
        exp_dir = RVC_ROOT / "logs" / model_name

        config_path = exp_dir / "config.json"
        if not config_path.exists():
            template_config = RVC_ROOT / "configs" / version / f"{sample_rate}.json"
            if template_config.exists():
                config_content = template_config.read_text(encoding="utf-8")
                config_path.write_text(config_content, encoding="utf-8")

        cmd = [
            pycmd, str(train_script),
            "-se", str(save_every),
            "-te", str(total_epoch),
            "-bs", str(batch_size),
            "-e", str(exp_dir),
            "-sr", sample_rate,
            "-f0", "1" if if_f0 else "0",
            "-l", "1" if if_save_latest else "0",
            "-c", "1" if if_cache_gpu else "0",
            "-sw", "1" if if_save_every_weights else "0",
            "-v", version,
        ]
        if pretrained_g:
            cmd += ["-pg", pretrained_g]
        if pretrained_d:
            cmd += ["-pd", pretrained_d]
        if gpus:
            cmd += ["-g", gpus]

        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=36000,
        )

        _train_state["progress"] = 100
        _train_state["message"] = "训练完成"

        return web.json_response({
            "status": "ok",
            "message": "训练完成",
            "output": result.stdout[-2000:] if result.stdout else "",
        })
    except subprocess.TimeoutExpired:
        return web.json_response({"error": "训练超时"}, status=500)
    except Exception as e:
        return web.json_response({"error": f"训练失败: {e}"}, status=500)
    finally:
        _train_state["running"] = False


async def handle_train_index(request: web.Request) -> web.Response:
    """训练 Step 4: 索引训练"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)
    async with _train_lock:
        if _train_state["running"]:
            return web.json_response({"error": "已有训练任务在运行中", "step": _train_state["step"]}, status=409)
        _train_state["running"] = True
        _train_state["step"] = "索引训练"
        _train_state["progress"] = 0

    try:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        model_name = (data.get("model_name") or "").strip()
        version = data.get("version", "v2")

        if not model_name:
            return web.json_response({"error": "请提供模型名称"}, status=400)

        import subprocess
        pycmd = sys.executable

        index_script = RVC_ROOT / "infer" / "modules" / "train" / "train_index.py"
        exp_dir = RVC_ROOT / "logs" / model_name

        cmd = [
            pycmd, str(index_script),
            str(exp_dir), version,
        ]
        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=600,
        )

        _train_state["progress"] = 100
        _train_state["message"] = "索引训练完成"

        return web.json_response({
            "status": "ok",
            "message": "索引训练完成",
            "output": result.stdout[-500:] if result.stdout else "",
        })
    except subprocess.TimeoutExpired:
        return web.json_response({"error": "索引训练超时"}, status=500)
    except Exception as e:
        return web.json_response({"error": f"索引训练失败: {e}"}, status=500)
    finally:
        _train_state["running"] = False


async def handle_train_all(request: web.Request) -> web.Response:
    """一键训练：预处理 → 特征提取 → 训练 → 索引"""
    if not engine.ready:
        return web.json_response({"error": "RVC 引擎未就绪"}, status=503)
    async with _train_lock:
        if _train_state["running"]:
            return web.json_response({"error": "已有训练任务在运行中", "step": _train_state["step"]}, status=409)
        _train_state["running"] = True
        _train_state["step"] = "一键训练"
        _train_state["progress"] = 0

    try:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)

        model_name = (data.get("model_name") or "").strip()
        if not model_name:
            return web.json_response({"error": "请提供模型名称"}, status=400)

        messages = []

        # Step 1: 预处理
        _train_state["step"] = "一键训练-预处理"
        dataset_path = data.get("dataset_path", "").strip()
        if not dataset_path:
            return web.json_response({"error": "请提供数据集路径"}, status=400)

        messages.append("Step 1/4: 预处理开始...")
        _train_state["step"] = "一键训练-Step1-预处理"
        _train_state["progress"] = 0

        import subprocess
        pycmd = sys.executable
        preprocess_script = RVC_ROOT / "infer" / "modules" / "train" / "preprocess.py"
        sample_rate = data.get("sample_rate", "48k")
        version = data.get("version", "v2")
        # v2 官方无 40k 配置：configs/<version>/<sr>.json 不存在时自动回退，避免训练失败
        if not (RVC_ROOT / "configs" / version / f"{sample_rate}.json").exists():
            _fallback = "48k" if (RVC_ROOT / "configs" / version / "48k.json").exists() else "32k"
            logger.warning("配置 configs/%s/%s.json 不存在，自动回退为 %s", version, sample_rate, _fallback)
            messages.append(f"提示: {version} 不支持 {sample_rate}，已自动切换为 {_fallback}")
            sample_rate = _fallback
        if_f0 = str(data.get("if_f0", True)).lower() in ("true", "1", "yes")
        n_cpu = int(data.get("n_cpu", 3))

        temp_dataset = RVC_ROOT / "TEMP" / model_name
        if temp_dataset.exists():
            shutil.rmtree(str(temp_dataset))
        shutil.copytree(dataset_path, str(temp_dataset))

        cmd = [pycmd, str(preprocess_script),
               str(temp_dataset), str(sample_rate), str(version),
               "True" if if_f0 else "False", str(n_cpu)]
        result = await asyncio.to_thread(
            subprocess.run, cmd, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=600,
        )
        messages.append(f"预处理完成: {result.stdout[-200:] if result.stdout else 'OK'}")
        _train_state["progress"] = 25

        # Step 2: 特征提取
        messages.append("Step 2/4: 特征提取开始...")
        _train_state["step"] = "一键训练-Step2-特征提取"
        exp_dir = RVC_ROOT / "logs" / model_name
        f0_method = data.get("f0_method", "rmvpe")

        if if_f0:
            extract_f0_script = RVC_ROOT / "infer" / "modules" / "train" / "extract_f0_print.py"
            cmd_f0 = [pycmd, str(extract_f0_script), str(exp_dir), str(n_cpu), f0_method]
            await asyncio.to_thread(
                subprocess.run, cmd_f0, capture_output=True, text=True,
                cwd=str(RVC_ROOT), timeout=600,
            )
            _train_state["progress"] = 40

        extract_feat_script = RVC_ROOT / "infer" / "modules" / "train" / "extract_feature_print.py"
        config_path = RVC_ROOT / "configs" / f"{version}" / f"{sample_rate}.json"
        gpus = data.get("gpus", "0")
        cmd_feat = [pycmd, str(extract_feat_script),
                    "1", gpus, "0", str(config_path), str(version),
                    "True", "True", str(exp_dir), str(n_cpu)]
        await asyncio.to_thread(
            subprocess.run, cmd_feat, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=600,
        )
        messages.append("特征提取完成")
        _train_state["progress"] = 50

        # Step 3: 训练模型
        messages.append("Step 3/4: 模型训练开始...")
        _train_state["step"] = "一键训练-Step3-训练模型"
        train_script = RVC_ROOT / "infer" / "modules" / "train" / "train.py"
        total_epoch = int(data.get("total_epoch", 20))
        batch_size = int(data.get("batch_size", 4))
        save_every = int(data.get("save_every", 5))
        pretrained_g = data.get("pretrained_g", "")
        pretrained_d = data.get("pretrained_d", "")
        if_save_latest = str(data.get("if_save_latest", False)).lower() in ("true", "1", "yes")
        if_cache_gpu = str(data.get("if_cache_gpu", False)).lower() in ("true", "1", "yes")
        if_save_every_weights = str(data.get("if_save_every_weights", False)).lower() in ("true", "1", "yes")

        # 确保配置文件存在
        config_path = exp_dir / "config.json"
        if not config_path.exists():
            template_config = RVC_ROOT / "configs" / version / f"{sample_rate}.json"
            if template_config.exists():
                config_content = template_config.read_text(encoding="utf-8")
                config_path.write_text(config_content, encoding="utf-8")

        cmd_train = [pycmd, str(train_script),
                     "-se", str(save_every), "-te", str(total_epoch),
                     "-bs", str(batch_size), "-e", str(exp_dir),
                     "-sr", sample_rate,
                     "-f0", "1" if if_f0 else "0",
                     "-l", "1" if if_save_latest else "0",
                     "-c", "1" if if_cache_gpu else "0",
                     "-sw", "1" if if_save_every_weights else "0",
                     "-v", version]
        if pretrained_g:
            cmd_train += ["-pg", pretrained_g]
        if pretrained_d:
            cmd_train += ["-pd", pretrained_d]
        if gpus:
            cmd_train += ["-g", gpus]

        await asyncio.to_thread(
            subprocess.run, cmd_train, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=36000,
        )
        messages.append("模型训练完成")
        _train_state["progress"] = 80

        # Step 4: 索引训练
        messages.append("Step 4/4: 索引训练开始...")
        _train_state["step"] = "一键训练-Step4-索引训练"
        index_script = RVC_ROOT / "infer" / "modules" / "train" / "train_index.py"
        cmd_idx = [pycmd, str(index_script), str(exp_dir), version]
        await asyncio.to_thread(
            subprocess.run, cmd_idx, capture_output=True, text=True,
            cwd=str(RVC_ROOT), timeout=600,
        )
        messages.append("索引训练完成")
        _train_state["progress"] = 100
        _train_state["message"] = "一键训练全流程完成"

        return web.json_response({
            "status": "ok",
            "message": "一键训练全流程完成",
            "steps": messages,
        })
    except Exception as e:
        return web.json_response({"error": f"一键训练失败: {e}"}, status=500)
    finally:
        _train_state["running"] = False


async def handle_train_status(request: web.Request) -> web.Response:
    """查询训练状态"""
    return web.json_response(_train_state)


# ═══════════════ P1: 训练曲线可视化（解析 train.log） ═══════════════

_LOSS_LINE_RE = re.compile(
    r"loss_disc=([\d.]+),\s*loss_gen=([\d.]+),\s*loss_fm=([\d.]+),\s*"
    r"loss_mel=([\d.]+),\s*loss_kl=([\d.]+)"
)
_EPOCH_LINE_RE = re.compile(r"Train Epoch:\s*(\d+)")
_STEP_LINE_RE = re.compile(r"^\[(\d+),\s*([\d.eE+-]+)\]$")
_CKPT_LINE_RE = re.compile(r"saving ckpt (\S+?):Success")
_EPOCH_DONE_RE = re.compile(r"====> Epoch:\s*(\d+)")


def _parse_train_log(log_path: Path, max_points: int = 500) -> dict:
    """解析 RVC train.log，提取 loss 曲线数据点与 checkpoint 记录

    日志格式（tab 分隔，第 4 段为消息体）：
      Train Epoch: 4 [28%]
      [200, 9.996e-05]
      loss_disc=3.954, loss_gen=3.896, loss_fm=8.767,loss_mel=16.423, loss_kl=1.815
      saving ckpt mi-test_e5:Success.
      ====> Epoch: 5 [...] | (0:01:05)
    """
    points: list[dict] = []
    checkpoints: list[dict] = []
    current_epoch = 0
    current_step = 0
    current_lr = 0.0
    epochs_done = 0

    with open(log_path, "r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            msg = raw.rsplit("\t", 1)[-1].strip() if "\t" in raw else raw.strip()

            m = _EPOCH_LINE_RE.search(msg)
            if m:
                current_epoch = int(m.group(1))
                continue

            m = _STEP_LINE_RE.match(msg)
            if m:
                current_step = int(m.group(1))
                try:
                    current_lr = float(m.group(2))
                except ValueError:
                    pass
                continue

            m = _LOSS_LINE_RE.search(msg)
            if m:
                points.append({
                    "epoch": current_epoch,
                    "step": current_step,
                    "lr": current_lr,
                    "loss_disc": float(m.group(1)),
                    "loss_gen": float(m.group(2)),
                    "loss_fm": float(m.group(3)),
                    "loss_mel": float(m.group(4)),
                    "loss_kl": float(m.group(5)),
                })
                continue

            m = _CKPT_LINE_RE.search(msg)
            if m:
                checkpoints.append({"epoch": current_epoch, "name": m.group(1)})
                continue

            m = _EPOCH_DONE_RE.search(msg)
            if m:
                epochs_done = max(epochs_done, int(m.group(1)))

    # 点数过多时均匀抽样，避免响应过大
    if len(points) > max_points:
        stride = len(points) / max_points
        points = [points[int(i * stride)] for i in range(max_points)]

    return {
        "points": points,
        "checkpoints": checkpoints[-50:],
        "epochs_done": epochs_done,
        "total_points": len(points),
    }


async def handle_train_loss(request: web.Request) -> web.Response:
    """P1: 训练损失曲线数据 — GET /api/train/loss/{model_name}"""
    model_name = request.match_info.get("model_name", "").strip()
    if not model_name or "/" in model_name or "\\" in model_name or ".." in model_name:
        return web.json_response({"error": "非法模型名"}, status=400)

    log_path = RVC_ROOT / "logs" / model_name / "train.log"
    if not log_path.exists():
        available = sorted(
            d.name for d in (RVC_ROOT / "logs").iterdir()
            if d.is_dir() and (d / "train.log").exists()
        )
        return web.json_response({
            "error": f"未找到 {model_name} 的训练日志",
            "available": available,
        }, status=404)

    try:
        data = await asyncio.to_thread(_parse_train_log, log_path)
    except Exception as e:
        return web.json_response({"error": f"解析训练日志失败: {e}"}, status=500)

    data["model_name"] = model_name
    data["log_size_kb"] = round(log_path.stat().st_size / 1024, 1)
    data["training_now"] = _train_state.get("running", False)
    return web.json_response(data)


# ═══════════════ 训练模型导出/导入（checkpoint 迁移 + 继续训练） ═══════════════

# 训练导出目录（独立于 OUTPUT_DIR，不受 _cleanup_output_dir 自动清理影响）
EXPORTS_DIR = RVC_STUDIO_DIR / "exports"
EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

# 预处理数据集子目录（继续训练必需）
_TRAIN_DATASET_SUBDIRS = (
    "0_gt_wavs", "1_16k_wavs", "2a_f0", "2b-f0nsf",
    "3_feature256", "3_feature768", "eval",
)

# 已压缩的二进制扩展名（zip 时直接存储，加快打包速度）
_STORED_EXTS = {".pth", ".npy", ".wav", ".index", ".0"}


def _safe_model_name(name: str) -> bool:
    """模型名合法性校验（防路径穿越）"""
    return bool(name) and not any(c in name for c in ("/", "\\", "..", ":"))


def _rewrite_filelist_paths(filelist_path: Path, model_name: str) -> int:
    """重写 filelist.txt 中的绝对路径前缀为本机 RVC_ROOT（跨机器迁移核心）

    filelist 每行格式（| 分隔）：{gt_wav}|{feature}|{f0}|{f0nsf}|{spk_id}
    源机器路径（如 D:/rvc/logs/xxx/0_gt_wavs/1_0.wav）按关键子目录名
    重建为本机 logs/{model}/{subdir}/{filename}；
    RVC 自带静音样本行（logs/mute/…）重建为本机 logs/mute/…。
    返回重写的字段数。
    """
    if not filelist_path.exists():
        return 0
    root = RVC_ROOT.as_posix()
    rewritten = 0
    new_lines = []
    for raw in filelist_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = line.split("|")
        new_parts = []
        for part in parts:
            p = part.replace("\\\\", "/").replace("\\", "/")
            seg = None
            if "/mute/" in p:
                tail = p.split("/mute/", 1)[1]
                seg = f"{root}/logs/mute/{tail}"
            else:
                for sub in _TRAIN_DATASET_SUBDIRS:
                    marker = f"/{sub}/"
                    if marker in p:
                        fname = p.split(marker, 1)[1]
                        seg = f"{root}/logs/{model_name}/{sub}/{fname}"
                        break
            if seg is not None:
                if seg != part:
                    rewritten += 1
                new_parts.append(seg)
            else:
                new_parts.append(part)
        new_lines.append("|".join(new_parts))
    filelist_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    return rewritten


async def handle_train_export(request: web.Request) -> web.Response:
    """导出训练模型包 — POST /api/train/export

    请求: {"model_name": "xxx", "include_dataset": true, "include_tensorboard": false}
    打包 logs/{model}/ 完整训练状态（G/D checkpoint、config、filelist、
    train.log、index、数据集），可迁移到其他机器继续训练。
    zip 结构以 logs/{model}/ 为前缀，另附 weights/{model}.pth（若存在）。
    """
    import zipfile

    try:
        data = await request.json()
    except json.JSONDecodeError:
        return web.json_response({"error": "无效的 JSON"}, status=400)

    model_name = str(data.get("model_name", "")).strip()
    include_dataset = str(data.get("include_dataset", True)).lower() in ("true", "1", "yes")
    include_tb = str(data.get("include_tensorboard", False)).lower() in ("true", "1", "yes")

    if not _safe_model_name(model_name):
        return web.json_response({"error": "请提供合法的 model_name"}, status=400)
    if _train_state.get("running"):
        return web.json_response({"error": "训练进行中，请等待完成后再导出"}, status=409)

    exp_dir = RVC_ROOT / "logs" / model_name
    if not exp_dir.is_dir():
        available = sorted(
            d.name for d in (RVC_ROOT / "logs").iterdir()
            if d.is_dir() and d.name != "mute"
        )
        return web.json_response({
            "error": f"训练目录不存在: logs/{model_name}",
            "available": available[:30],
        }, status=404)

    # ── 收集打包文件 ──
    files: list[Path] = []
    for f in sorted(exp_dir.iterdir()):
        if f.is_file():
            if f.name.startswith("events.out.tfevents") and not include_tb:
                continue
            files.append(f)
    if include_dataset:
        for sub in _TRAIN_DATASET_SUBDIRS:
            sub_dir = exp_dir / sub
            if sub_dir.is_dir():
                files.extend(p for p in sorted(sub_dir.rglob("*")) if p.is_file())

    if not files:
        return web.json_response({"error": f"logs/{model_name} 目录为空"}, status=422)

    weights_pth = WEIGHTS_DIR / f"{model_name}.pth"
    has_weights = weights_pth.exists()

    ts = _dt.now().strftime("%Y%m%d_%H%M%S")
    zip_name = f"{model_name}_train_{ts}.zip"
    zip_path = EXPORTS_DIR / zip_name

    def _do_zip():
        manifest = {
            "type": "rvc_train_export",
            "model_name": model_name,
            "exported_at": _dt.now().isoformat(),
            "include_dataset": include_dataset,
            "include_tensorboard": include_tb,
            "has_weights": has_weights,
            "rvc_studio_version": "2.1.0",
            "files": [],
        }
        with zipfile.ZipFile(str(zip_path), "w", zipfile.ZIP_DEFLATED, compresslevel=1) as zf:
            for f in files:
                arc = f"logs/{model_name}/{f.relative_to(exp_dir).as_posix()}"
                ctype = zipfile.ZIP_STORED if f.suffix.lower() in _STORED_EXTS \
                    else zipfile.ZIP_DEFLATED
                zf.write(str(f), arcname=arc, compress_type=ctype)
                manifest["files"].append(arc)
            if has_weights:
                arc = f"weights/{weights_pth.name}"
                zf.write(str(weights_pth), arcname=arc, compress_type=zipfile.ZIP_STORED)
                manifest["files"].append(arc)
            zf.writestr("train_manifest.json",
                        json.dumps(manifest, ensure_ascii=False, indent=2))

    try:
        await asyncio.to_thread(_do_zip)
    except Exception as e:
        zip_path.unlink(missing_ok=True)
        return web.json_response({"error": f"打包失败: {e}"}, status=500)

    size_mb = round(zip_path.stat().st_size / 1024 / 1024, 2)
    ckpts = [f.name for f in files if f.name.startswith(("G_", "D_")) and f.suffix == ".pth"]
    logger.info("训练模型已导出: %s (%.2f MB, %d 文件, dataset=%s)",
                zip_name, size_mb, len(files), include_dataset)
    return web.json_response({
        "status": "ok",
        "model_name": model_name,
        "zip_path": str(zip_path),
        "download_url": f"/exports/{zip_name}",
        "size_mb": size_mb,
        "file_count": len(files) + (1 if has_weights else 0),
        "checkpoints": ckpts,
        "include_dataset": include_dataset,
        "has_weights": has_weights,
        "message": f"训练包 {model_name} 已导出 ({size_mb} MB)，可迁移到其他机器继续训练",
    })


async def handle_train_import(request: web.Request) -> web.Response:
    """导入训练模型包 — POST /api/train/import

    支持两种模式：
    1. JSON: {"zip_path": "...", "model_name": "重命名(可选)", "overwrite": false}
    2. Multipart: file 字段上传 zip + 可选 model_name/overwrite 字段
    解压 logs/{src}/ → logs/{dst}/，weights/*.pth → assets/weights/，
    并重写 filelist.txt 绝对路径，导入后可直接继续训练。
    """
    import zipfile

    if _train_state.get("running"):
        return web.json_response({"error": "训练进行中，请等待完成后再导入"}, status=409)

    content_type = request.content_type or ""
    tmp_zip: Path | None = None
    dst_name = ""
    overwrite = False

    if "application/json" in content_type:
        try:
            data = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "无效的 JSON"}, status=400)
        zip_path_str = str(data.get("zip_path", "")).strip()
        if not zip_path_str or not Path(zip_path_str).exists():
            return web.json_response({"error": f"zip 文件不存在: {zip_path_str}"}, status=404)
        src_zip = Path(zip_path_str)
        dst_name = str(data.get("model_name", "")).strip()
        overwrite = str(data.get("overwrite", False)).lower() in ("true", "1", "yes")
    elif "multipart" in content_type:
        reader = await request.multipart()
        field = await reader.next()
        while field is not None:
            if field.name == "file":
                tmp_zip = TEMP_DIR / f"train_import_{uuid.uuid4().hex[:8]}.zip"
                with open(tmp_zip, "wb") as f:
                    while True:
                        chunk = await field.read_chunk()
                        if not chunk:
                            break
                        f.write(chunk)
            elif field.name == "model_name":
                dst_name = (await field.text()).strip()
            elif field.name == "overwrite":
                overwrite = (await field.text()).strip().lower() in ("true", "1", "yes")
            field = await reader.next()
        if tmp_zip is None:
            return web.json_response({"error": "缺少 file 字段"}, status=400)
        src_zip = tmp_zip
    else:
        return web.json_response({"error": "请使用 JSON {zip_path} 或 multipart 上传"}, status=400)

    stats = {"files": 0, "weights": [], "checkpoints": [], "filelist_rewritten": 0}

    def _do_import() -> tuple[str, str]:
        """返回 (dst_model, error)；error 非空表示失败"""
        nonlocal dst_name
        with zipfile.ZipFile(str(src_zip), "r") as zf:
            names = [n.replace("\\", "/") for n in zf.namelist()]

            # ── 1. 确定源模型名：manifest > logs/ 前缀 > zip 文件名 ──
            src_model = ""
            if "train_manifest.json" in names:
                try:
                    mf = json.loads(zf.read("train_manifest.json").decode("utf-8"))
                    src_model = str(mf.get("model_name", "")).strip()
                except Exception:
                    pass
            if not src_model:
                for n in names:
                    if n.startswith("logs/") and n.count("/") >= 2:
                        src_model = n.split("/")[1]
                        break
            if not src_model:
                src_model = src_zip.stem.split("_train_")[0]
            if not _safe_model_name(src_model):
                return "", f"无法识别合法的模型名: {src_model!r}"

            dst = dst_name or src_model
            if not _safe_model_name(dst):
                return "", f"目标模型名非法: {dst!r}"

            dst_dir = RVC_ROOT / "logs" / dst
            if dst_dir.exists() and any(dst_dir.iterdir()) and not overwrite:
                return "", (f"目标训练目录已存在: logs/{dst}，"
                            "如需覆盖请设置 overwrite=true 或指定新 model_name")
            dst_dir.mkdir(parents=True, exist_ok=True)

            # ── 2. 解压（路径穿越防护 + 目录重映射） ──
            root_resolved = RVC_ROOT.resolve()
            for info in zf.infolist():
                if info.is_dir():
                    continue
                name = info.filename.replace("\\", "/")
                if ".." in name or name == "train_manifest.json":
                    continue
                if name.startswith("logs/"):
                    rel = name.split("/", 2)
                    if len(rel) < 3:
                        continue
                    target = dst_dir / rel[2]
                elif name.startswith("weights/") and name.endswith(".pth"):
                    fname = Path(name).name
                    stem = Path(fname).stem
                    # 源同名推理模型跟随重命名
                    new_name = f"{dst}.pth" if stem == src_model else fname
                    target = WEIGHTS_DIR / new_name
                    stats["weights"].append(new_name)
                elif "/" not in name:
                    # 兼容手工打包：根级散落文件放入训练目录
                    target = dst_dir / name
                else:
                    continue
                target_resolved = target.resolve()
                if not str(target_resolved).startswith(str(root_resolved)):
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as srcf, open(target, "wb") as dstf:
                    shutil.copyfileobj(srcf, dstf, length=1024 * 1024)
                stats["files"] += 1
                bn = target.name
                if bn.startswith(("G_", "D_")) and bn.endswith(".pth"):
                    stats["checkpoints"].append(bn)

            # ── 3. 重写 filelist.txt 绝对路径（跨机器迁移关键） ──
            stats["filelist_rewritten"] = _rewrite_filelist_paths(
                dst_dir / "filelist.txt", dst)
            return dst, ""

    try:
        dst_model, err = await asyncio.to_thread(_do_import)
    except zipfile.BadZipFile:
        return web.json_response({"error": "不是有效的 zip 文件"}, status=400)
    except Exception as e:
        return web.json_response({"error": f"导入失败: {e}"}, status=500)
    finally:
        if tmp_zip and tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)

    if err:
        status = 409 if "已存在" in err else 422
        return web.json_response({"error": err}, status=status)

    # 清空索引缓存，让新模型立即可被发现
    engine._index_cache.clear()
    models = engine.scan_models() if engine.ready else []
    logger.info("训练模型导入完成: %s (%d 文件, ckpt=%s, weights=%s)",
                dst_model, stats["files"], stats["checkpoints"], stats["weights"])
    return web.json_response({
        "status": "ok",
        "model_name": dst_model,
        "imported_files": stats["files"],
        "checkpoints": stats["checkpoints"],
        "imported_weights": stats["weights"],
        "filelist_rewritten": stats["filelist_rewritten"],
        "models": models,
        "message": (f"训练包已导入到 logs/{dst_model}（{stats['files']} 个文件），"
                    "在训练页使用相同模型名/采样率/版本设置即可继续训练"),
    })


async def handle_train_exports_list(request: web.Request) -> web.Response:
    """列出已导出的训练包 — GET /api/train/exports"""
    items = []
    for f in sorted(EXPORTS_DIR.glob("*.zip"), key=lambda p: p.stat().st_mtime, reverse=True):
        items.append({
            "name": f.name,
            "size_mb": round(f.stat().st_size / 1024 / 1024, 2),
            "created_at": _dt.fromtimestamp(f.stat().st_mtime).isoformat(),
            "download_url": f"/exports/{f.name}",
            "zip_path": str(f),
        })
    return web.json_response({"exports": items, "dir": str(EXPORTS_DIR)})


# ═══════════════ 应用工厂 ═══════════════

# P2: API Key 鉴权（空 = 不启用，行为与历史版本完全一致；main() 里由 --api-key/环境变量赋值）
_API_KEY: str = ""

# 鉴权豁免（player.html 纯静态页与 <audio> 标签无法携带自定义请求头）：
#   OPTIONS 预检 / 根欢迎页 / GET health·status·neko日志 / /output/* 静态音频
_AUTH_EXEMPT_GET = {"/api/health", "/api/status", "/api/neko/log"}


def create_app() -> web.Application:
    """创建 aiohttp 应用"""
    app = web.Application()

    # CORS 中间件（增强版：支持 SSE 流式推送、文件下载等）
    @web.middleware
    async def cors_middleware(request: web.Request, handler):
        if request.method == "OPTIONS":
            resp = web.Response()
        else:
            resp = await handler(request)
        
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, PUT, DELETE, OPTIONS"
        # 补充 SSE/文件下载必需的请求头支持
        resp.headers["Access-Control-Allow-Headers"] = (
            "Content-Type, X-API-Key, Authorization, Accept, "
            "Accept-Language, Content-Language, Last-Event-ID, Range"
        )
        # 暴露响应头给浏览器（重要：用于流式传输监控）
        resp.headers["Access-Control-Expose-Headers"] = (
            "Content-Type, Content-Length, Content-Range, "
            "X-Custom-Header, X-Task-Progress"
        )
        # SSE 流式响应特殊处理
        if "text/event-stream" in resp.headers.get("Content-Type", ""):
            resp.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
            resp.headers["Pragma"] = "no-cache"
            resp.headers["Expires"] = "0"
            resp.headers["X-Accel-Buffering"] = "no"  # 禁用代理缓存
        
        resp.headers["Access-Control-Max-Age"] = "86400"
        return resp

    app.middlewares.append(cors_middleware)

    # P2: API Key 鉴权中间件（在 cors 内层：401 响应仍会被 cors 补头）
    @web.middleware
    async def auth_middleware(request: web.Request, handler):
        if not _API_KEY:  # 未启用鉴权 → 全放行（本地模式）
            return await handler(request)
        if request.method == "OPTIONS":
            return await handler(request)
        path = request.path
        if path == "/" or path.startswith("/output/"):
            return await handler(request)
        if request.method == "GET" and path in _AUTH_EXEMPT_GET:
            return await handler(request)
        supplied = request.headers.get("X-API-Key", "")
        if not supplied:
            auth = request.headers.get("Authorization", "")
            if auth.startswith("Bearer "):
                supplied = auth[7:].strip()
        if supplied and hmac.compare_digest(supplied, _API_KEY):
            return await handler(request)
        return web.json_response({
            "error": "unauthorized: 缺少或错误的 API Key",
            "hint": ("请求需携带 X-API-Key 或 Authorization: Bearer 头。"
                     "NEKO 端：调用 update_config 设置 api_key；"
                     "GUI/脚本：设置环境变量 RVC_STUDIO_API_KEY 后重启"),
        }, status=401)

    app.middlewares.append(auth_middleware)

    # 路由
    app.router.add_get("/", handle_root)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/dashboard", handle_dashboard)
    app.router.add_get("/api/stats", handle_stats)
    app.router.add_get("/api/neko/status", handle_neko_status)
    app.router.add_post("/api/neko/log", handle_neko_log_post)
    app.router.add_get("/api/neko/log", handle_neko_log_get)
    app.router.add_get("/api/config", handle_config)
    app.router.add_post("/api/cleanup", handle_cleanup)  # 8.9: 手动清理临时文件
    app.router.add_get("/api/config/search_sources", handle_search_config_get)  # 引擎配置读取
    app.router.add_put("/api/config/search_sources", handle_search_config_put)   # 引擎配置保存
    app.router.add_get("/api/audio/{filename}", handle_audio_download)
    app.router.add_post("/api/sing", handle_sing)
    app.router.add_post("/api/compare", handle_compare)  # P2: 多模型对比试听
    app.router.add_get("/api/postprocess/presets", handle_postprocess_presets)  # P2: 音效预设
    app.router.add_get("/api/task/{task_id}", handle_task_status)

    app.router.add_get("/api/task/{task_id}/stream", handle_task_stream)  # P2: SSE 流式进度
    app.router.add_get("/api/tasks", handle_tasks_list)
    app.router.add_post("/api/task/{task_id}/cancel", handle_task_cancel)
    app.router.add_get("/api/models", handle_models)
    app.router.add_post("/api/engine/unload", handle_engine_unload)       # P1-2: 手动释放显存
    app.router.add_post("/api/model/export", handle_model_export)        # P2: 模型导出 zip
    app.router.add_post("/api/model/import", handle_model_import)        # P2: 模型导入 zip
    app.router.add_get("/api/songs", handle_songs_db_list)
    app.router.add_get("/api/songs/stats", handle_songs_db_stats)
    app.router.add_get("/api/songs/rescan", handle_songs_db_rescan)
    app.router.add_get("/api/songs/{id}", handle_songs_db_get)
    app.router.add_put("/api/songs/{id}", handle_songs_db_update)
    app.router.add_delete("/api/songs/{id}", handle_songs_db_delete)
    app.router.add_post("/api/upload", handle_upload_song)
    app.router.add_post("/api/search_and_download", handle_search_and_download)
    app.router.add_post("/api/separate", handle_separate)

    # 推理相关 API
    app.router.add_get("/api/infer_refresh", handle_infer_refresh)
    app.router.add_get("/api/infer_clean", handle_infer_clean)
    app.router.add_post("/api/infer_convert", handle_infer_convert)
    app.router.add_post("/api/infer_convert_batch", handle_infer_convert_batch)

    # 训练相关 API
    app.router.add_post("/api/train/preprocess", handle_train_preprocess)
    app.router.add_post("/api/train/extract", handle_train_extract)
    app.router.add_post("/api/train/start", handle_train_start)
    app.router.add_post("/api/train/index", handle_train_index)
    app.router.add_post("/api/train/all", handle_train_all)
    app.router.add_get("/api/train/status", handle_train_status)
    app.router.add_get("/api/train/loss/{model_name}", handle_train_loss)  # P1: loss 曲线
    app.router.add_post("/api/train/export", handle_train_export)          # 8.11: 训练包导出（继续训练迁移）
    app.router.add_post("/api/train/import", handle_train_import)          # 8.11: 训练包导入
    app.router.add_get("/api/train/exports", handle_train_exports_list)    # 8.11: 已导出训练包列表

    # CKPT 处理 API
    app.router.add_post("/api/ckpt_merge", handle_ckpt_merge)
    app.router.add_post("/api/ckpt_modify", handle_ckpt_modify)
    app.router.add_post("/api/ckpt_show", handle_ckpt_show)
    app.router.add_post("/api/ckpt_extract", handle_ckpt_extract)

    # ONNX 导出 API
    app.router.add_post("/api/export_onnx", handle_export_onnx)

    # 静态文件（输出音频）
    app.router.add_static("/output", str(OUTPUT_DIR))
    # 静态文件（训练导出包下载）
    app.router.add_static("/exports", str(EXPORTS_DIR))

    # ── P1-2: 闲置自动卸载模型（每 60 秒检查，闲置 5 分钟释放显存给 Live2D）──
    async def _idle_unload_loop(app_):
        try:
            while True:
                await asyncio.sleep(60)
                try:
                    await asyncio.to_thread(engine.maybe_idle_unload, 300.0)
                except Exception as e:
                    logger.debug("闲置卸载检查异常: %s", e)
        except asyncio.CancelledError:
            pass

    async def _start_bg_tasks(app_):
        app_["idle_unload_task"] = asyncio.create_task(_idle_unload_loop(app_))

    async def _stop_bg_tasks(app_):
        # 取消闲置卸载定时器
        t = app_.get("idle_unload_task")
        if t:
            t.cancel()
            with contextlib_suppress(asyncio.CancelledError):
                await t

        # S6: 优雅关闭 — 等待正在处理的任务（最多 10 秒）
        if state.processing:
            logger.info("正在等待当前任务完成（最多等待 10 秒）...")
            for _ in range(100):
                if not state.processing:
                    break
                await asyncio.sleep(0.1)
            if state.processing:
                logger.warning("超时：存在未完成的任务，将强制退出")

        #   S6: 卸载模型，释放 GPU 显存
        try:
            await asyncio.to_thread(engine.unload_model)
            logger.info("GPU 模型已卸载")
        except Exception as e:
            logger.debug("模型卸载异常（可能未加载）: %s", e)

    app.on_startup.append(_start_bg_tasks)
    app.on_cleanup.append(_stop_bg_tasks)

    return app


# ═══════════════ 主入口 ═══════════════

def main():
    """启动 RVC Studio"""
    global RVC_ROOT, RVC_STUDIO_DIR, OUTPUT_DIR, TEMP_DIR, SONGS_DIR, WEIGHTS_DIR, INDEX_DIR, _server_start_time, _API_KEY, _NEKO_PLUGIN_DIR, _API_PORT

    # Windows: 用 SelectorEventLoop 避免 asyncio ProactorEventLoop 的 WinError 10054 噪音
    if sys.platform == "win32":
        try:
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        except Exception:
            pass

    import argparse

    # 记录启动时间
    _server_start_time = time.time()

    parser = argparse.ArgumentParser(description="RVC Studio - AI Singing Voice Studio")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=19877, help="监听端口")
    parser.add_argument("--rvc-root", default=str(RVC_ROOT), help="RVC 项目根目录")
    parser.add_argument("--no-gui", action="store_true", help="仅启动 API 服务，不启动 GUI")
    parser.add_argument("--quiet", action="store_true", help="静默模式：不输出控制台日志")
    # ── P2: 远程连接加固（默认取环境变量；均为空 = 本地模式，行为不变）──
    parser.add_argument("--api-key", default=os.environ.get("RVC_STUDIO_API_KEY", ""),
                        help="API Key 鉴权（空=不启用）；亦可用环境变量 RVC_STUDIO_API_KEY")
    parser.add_argument("--ssl-cert", default=os.environ.get("RVC_STUDIO_SSL_CERT", ""),
                        help="HTTPS 证书路径（须与 --ssl-key 同时提供）")
    parser.add_argument("--ssl-key", default=os.environ.get("RVC_STUDIO_SSL_KEY", ""),
                        help="HTTPS 私钥路径（须与 --ssl-cert 同时提供）")
    args = parser.parse_args()

    # 更新全局
    _API_PORT = args.port
    # 更新全局路径
    RVC_ROOT = Path(args.rvc_root)
    RVC_STUDIO_DIR = RVC_ROOT / "RVCStudio"
    OUTPUT_DIR = RVC_STUDIO_DIR / "output"
    TEMP_DIR = RVC_STUDIO_DIR / "temp"
    SONGS_DIR = Path(os.environ.get("RVC_SONGS_DIR", str(RVC_STUDIO_DIR / "songs")))
    WEIGHTS_DIR = RVC_ROOT / "assets" / "weights"
    INDEX_DIR = RVC_ROOT / "logs"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    SONGS_DIR.mkdir(parents=True, exist_ok=True)

    # 重新计算 NEKO 插件目录（因为 RVC_ROOT 可能在命令行被覆盖）
    _NEKO_PLUGIN_DIR = _find_neko_plugin_dir()

    logger.info("RVC Root: %s", RVC_ROOT)
    logger.info("Output: %s", OUTPUT_DIR)
    logger.info("Songs: %s", SONGS_DIR)

    # ── 8.9 文件整理：旧 neko/ 迁移 + 过期临时文件清理 ──
    _migrate_legacy_neko_dir()
    _cleanup_stale_files()

    # ── P2: API Key 鉴权 ──
    _API_KEY = (args.api_key or "").strip()
    if _API_KEY:
        logger.info("API Key 鉴权: 已启用（豁免: OPTIONS / GET health·status·neko日志 / output 静态）")
    else:
        logger.info("API Key 鉴权: 未启用（本地模式；远程部署请设置 --api-key 或 RVC_STUDIO_API_KEY）")

    # ── P2: HTTPS ──
    ssl_ctx = None
    scheme = "http"
    if args.ssl_cert or args.ssl_key:
        if not (args.ssl_cert and args.ssl_key):
            logger.error("HTTPS 配置不完整: --ssl-cert 与 --ssl-key 必须同时提供")
            sys.exit(2)
        ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        try:
            ssl_ctx.load_cert_chain(args.ssl_cert, args.ssl_key)
        except Exception as e:
            logger.error("加载 SSL 证书失败: %s（cert=%s, key=%s）", e, args.ssl_cert, args.ssl_key)
            sys.exit(2)
        scheme = "https"
        logger.info("HTTPS: 已启用（cert=%s）", args.ssl_cert)

    # 初始化 RVC 引擎（后台线程，不阻塞）
    logger.info("正在初始化 RVC 引擎...（首次导入 PyTorch/RVC 库可能需要 2~5 分钟）")
    init_thread = threading.Thread(target=engine.initialize, daemon=True)
    init_thread.start()

    # 等待引擎就绪（最长 300 秒 = 5 分钟，首次导入 PyTorch + RVC 库非常耗时）
    logger.info("等待引擎就绪（最长 300 秒，首次启动请耐心等待）...")
    engine_ready_timeout = 300
    for i in range(engine_ready_timeout * 2):
        time.sleep(0.5)
        if engine.ready:
            logger.info("RVC 引擎就绪（耗时约 %.0f 秒）", i * 0.5)
            break
        # 每 10 秒输出一次进度，避免用户以为卡死
        if i > 0 and i % 20 == 0:
            logger.info("引擎仍在初始化中...（已等待 %d 秒）", i // 2)
    else:
        logger.warning("RVC 引擎初始化未在 %d 秒内完成，将继续启动（推理功能不可用）", engine_ready_timeout)

    # 创建应用
    app = create_app()

    logger.info("API 服务启动: %s://%s:%s", scheme, args.host, args.port)
    logger.info("健康检查: %s://%s:%s/api/health", scheme, args.host, args.port)

    # 启动 GUI（如果未禁用）
    if not args.no_gui:
        logger.info("正在启动桌面 GUI...")
        gui_thread = threading.Thread(
            target=launch_gui,
            args=(args.host, args.port, _API_KEY, scheme == "https"),
            daemon=True,
            name="RVCStudio-GUI",
        )
        gui_thread.start()
        # 给 GUI 一个小的启动窗口，避免和 aiohttp 抢占资源
        time.sleep(0.3)

    # 启动 aiohttp 主服务
    try:
        web.run_app(app, host=args.host, port=args.port, ssl_context=ssl_ctx)
    except OSError as e:
        if getattr(e, "winerror", None) == 10048 or "address" in str(e).lower():
            logger.error("端口 %s 已被占用，请先关闭其他 RVC Studio 实例或更换端口（--port）", args.port)
        else:
            logger.error("启动服务失败: %s", e)
        sys.exit(3)


def launch_gui(host: str, port: int, api_key: str = "", use_https: bool = False):
    """启动桌面 GUI (PySide6) — 仅使用新版 rvc_studio_gui_new
    
    注意：当从 rvc_studio_server.py 内部启动 GUI 时，API 服务已在当前进程中运行，
    必须使用 start_server=False，否则 GUI 会尝试 kill 当前服务的端口并重启新的子进程，造成端口冲突。
    """
    import traceback
    try:
        from rvc_studio_gui_new import run_gui
        logger.info("启动新版 GUI (rvc_studio_gui_new)")
        run_gui(host, port, api_key=api_key, use_https=use_https, start_server=False)
    except ImportError as e:
        logger.warning("新版 GUI 模块不可用，仅运行 API 模式: %s", e)
    except Exception as e:
        logger.error("GUI 启动失败: %s\n%s", e, traceback.format_exc())




if __name__ == "__main__":
    main()
