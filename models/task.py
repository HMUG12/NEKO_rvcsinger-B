"""
任务数据模型 — TaskInfo 和相关结构定义
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional
from datetime import datetime


class TaskType(Enum):
    """任务类型"""
    SING = "sing"
    COMPARE = "compare"
    SEPARATE = "separate"
    TRAIN = "train"
    EXPORT = "export"


class TaskStatus(Enum):
    """任务状态"""
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class TaskInfo:
    """歌曲演唱/对比任务信息"""
    
    task_id: str
    task_type: TaskType
    status: TaskStatus = TaskStatus.QUEUED
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # 公共字段
    song_name: str = ""
    model_name: str = ""
    
    # 演唱任务特有
    pitch_shift: int = 0
    postprocess_preset: str = "normal"
    custom_postprocess: Optional[dict] = None
    
    # 对比任务特有
    model_list: list[str] = field(default_factory=list)
    
    # 输出
    output_mp3_path: str = ""
    merged_audio_url: str = ""
    preview_url: str = ""
    lyrics: Optional[dict] = None
    viseme_data: Optional[list[dict]] = None
    
    # 进度和状态
    progress: int = 0  # 0-100
    current_step: str = ""
    error_message: Optional[str] = None
    
    # 元数据
    metadata: dict = field(default_factory=dict)
    
    def to_dict(self) -> dict:
        """转为 JSON 序列化的字典"""
        return {
            "task_id": self.task_id,
            "task_type": self.task_type.value,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "song_name": self.song_name,
            "model_name": self.model_name,
            "pitch_shift": self.pitch_shift,
            "postprocess_preset": self.postprocess_preset,
            "output_mp3_path": self.output_mp3_path,
            "merged_audio_url": self.merged_audio_url,
            "preview_url": self.preview_url,
            "lyrics": self.lyrics,
            "viseme_data": self.viseme_data,
            "progress": self.progress,
            "current_step": self.current_step,
            "error_message": self.error_message,
        }
    
    def mark_running(self, step: str = "") -> None:
        """标记为运行中"""
        self.status = TaskStatus.RUNNING
        self.current_step = step
        self.updated_at = datetime.now()
    
    def mark_completed(self) -> None:
        """标记为完成"""
        self.status = TaskStatus.COMPLETED
        self.progress = 100
        self.updated_at = datetime.now()
    
    def mark_failed(self, error: str) -> None:
        """标记为失败"""
        self.status = TaskStatus.FAILED
        self.error_message = error
        self.updated_at = datetime.now()
    
    def set_progress(self, progress: int, step: str = "") -> None:
        """更新进度"""
        self.progress = max(0, min(100, progress))
        if step:
            self.current_step = step
        self.updated_at = datetime.now()
