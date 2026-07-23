"""
路径工具 — 跨平台路径处理、目录管理
"""

import os
import shutil
from pathlib import Path
from typing import Optional


def ensure_dir(path: Path | str) -> Path:
    """确保目录存在（不存在则创建）"""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_remove_tree(path: Path | str, ignore_errors: bool = True) -> None:
    """安全删除目录树"""
    try:
        p = Path(path)
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=ignore_errors)
        elif p.is_file():
            p.unlink()
    except Exception:
        if not ignore_errors:
            raise


def cleanup_old_files(directory: Path | str, max_files: int = 50, 
                     pattern: str = "*") -> int:
    """清理目录中多余的旧文件（按修改时间）
    
    返回删除文件数
    """
    d = Path(directory)
    if not d.is_dir():
        return 0
    
    files = sorted(d.glob(pattern), key=lambda p: p.stat().st_mtime, reverse=True)
    
    deleted = 0
    for f in files[max_files:]:
        try:
            f.unlink()
            deleted += 1
        except Exception:
            pass
    
    return deleted


def get_relative_path(path: Path | str, base: Path | str) -> Path:
    """获取相对路径"""
    try:
        return Path(path).relative_to(base)
    except ValueError:
        return Path(path)


def sanitize_path(path: str) -> str:
    """清理路径中的不安全字符（防止路径穿越）"""
    # 禁止使用 ..
    if ".." in path:
        raise ValueError(f"路径包含 '..'（不允许）: {path}")
    
    # 禁止绝对路径
    if os.path.isabs(path):
        raise ValueError(f"不允许绝对路径: {path}")
    
    return path
