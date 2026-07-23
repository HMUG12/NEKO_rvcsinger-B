"""
RVC Studio — Desktop GUI (New)
PySide6 + QFluentWidgets

三卡片设计：连接 / 设置 / 关于
+ 系统托盘（最小化到托盘 / 关闭）
+ 启动时询问 RVC 根文件夹
+ NEKO 自动发现 + 双向连接
+ 模型导入/导出
+ 歌曲库管理
"""
from __future__ import annotations

import json, os, sys, subprocess, threading, time, urllib.request, urllib.error, urllib.parse
from datetime import datetime
from pathlib import Path
from typing import Any
from queue import Queue, Empty

# 确保脚本所在目录在 sys.path 最前面
_script_dir = os.path.dirname(os.path.abspath(__file__))
if _script_dir not in sys.path:
    sys.path.insert(0, _script_dir)

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QRect, QStringListModel, QPropertyAnimation, QEasingCurve, QPoint
from PySide6.QtGui import (
    QFont, QAction, QColor, QPainter, QPen, QBrush, QPainterPath,
    QIcon, QPixmap,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame, QStackedWidget, QFileDialog,
    QStatusBar, QSizePolicy, QScrollArea, QGridLayout,
    QListWidget, QListWidgetItem, QDialog, QCompleter,
    QProgressBar, QGraphicsDropShadowEffect, QTextEdit,
    QCheckBox, QSystemTrayIcon, QMenu, QMessageBox,
    QSpacerItem, QSplitter, QStyledItemDelegate, QLineEdit,
    QStyle,
)

from qfluentwidgets import (
    FluentIcon, InfoBar, InfoBarPosition, PushButton, PrimaryPushButton,
    ComboBox, LineEdit, Slider, ProgressBar, TextEdit,
    CardWidget, TitleLabel, BodyLabel, CaptionLabel, StrongBodyLabel,
    SubtitleLabel, ToolButton, TransparentToolButton,
    SwitchButton, CheckBox, SpinBox, DoubleSpinBox,
    setTheme, Theme, qconfig, isDarkTheme,
    ScrollArea, SmoothScrollArea, MessageBox,
    TeachingTip, TeachingTipTailPosition,
    Pivot, Flyout, InfoBarIcon, RoundMenu, Action,
)

from i18n import I18n, tr

setTheme(Theme.LIGHT)
qconfig.set(qconfig.themeMode, Theme.LIGHT)


# ═══════════════════ 设计令牌 ═══════════════════
class Tokens:
    PRIMARY       = "#3b82f6"
    PRIMARY_LIGHT = "#60a5fa"
    ACCENT        = "#3b82f6"
    ACCENT_LIGHT  = "#93c5fd"
    SUCCESS       = "#16a34a"
    WARNING       = "#f59e0b"
    ERROR         = "#dc2626"
    BG_MAIN       = "#f0f4f8"
    BG_SURFACE    = "#ffffff"
    BG_RAISED     = "#f8fafc"
    BG_HOVER      = "#e2e8f0"
    BG_CARD       = "#fafbfc"
    TEXT_MAIN     = "#1e293b"
    TEXT_DIM      = "#475569"
    TEXT_MUTED    = "#94a3b8"
    BORDER        = "#e2e8f0"
    RADIUS_SM     = 6
    RADIUS_MD     = 8
    RADIUS_LG     = 12


# ═══════════════════ 工具函数 ═══════════════════
def _icon_btn(text="", flat=False, color=Tokens.PRIMARY):
    """快速创建小型按钮"""
    cls = TransparentToolButton if flat else ToolButton
    btn = cls()
    btn.setText(text)
    btn.setStyleSheet(f"""
        {cls.__name__} {{
            color: {color};
            font-weight: 600;
            border-radius: 6px;
            padding: 4px 10px;
        }}
        {cls.__name__}:hover {{
            background: {Tokens.BG_HOVER};
        }}
    """)
    return btn


# ═══════════════════ 动画辅助 ═══════════════════
class AnimatedCard(QFrame):
    """带 hover 缩放动画的卡片"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setStyleSheet(f"""
            QFrame {{
                background: {Tokens.BG_SURFACE};
                border: 1px solid {Tokens.BORDER};
                border-radius: {Tokens.RADIUS_LG}px;
            }}
        """)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(20)
        shadow.setOffset(0, 4)
        shadow.setColor(QColor(0, 0, 0, 30))
        self.setGraphicsEffect(shadow)
        self._scale = 1.0

    def enterEvent(self, event):
        self._scale = 1.01

    def leaveEvent(self, event):
        self._scale = 1.0


class PulseIndicator(QWidget):
    """脉冲动画状态指示灯"""
    def __init__(self, parent=None, color=Tokens.SUCCESS):
        super().__init__(parent)
        self._color = QColor(color)
        self._alpha = 255
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._pulse)
        self._increasing = False
        self.setFixedSize(12, 12)

    def start(self):
        self._timer.start(30)

    def stop(self):
        self._timer.stop()
        self.update()

    def set_color(self, color: str):
        self._color = QColor(color)
        self.update()

    def _pulse(self):
        if self._increasing:
            self._alpha += 8
            if self._alpha >= 255:
                self._alpha = 255
                self._increasing = False
        else:
            self._alpha -= 8
            if self._alpha <= 80:
                self._alpha = 80
                self._increasing = True
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        c = QColor(self._color)
        c.setAlpha(self._alpha)
        p.setBrush(QBrush(c))
        p.setPen(Qt.NoPen)
        p.drawEllipse(1, 1, 10, 10)
        p.end()


# ═══════════════════ API 客户端 ═══════════════════
class ApiClient:
    """与 B 端 HTTP API 通信的客户端"""

    def __init__(self, base_url="http://127.0.0.1:19877", api_key=""):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key

    @property
    def _base(self):
        return self.base_url

    def _req(self, endpoint: str, method="GET", data=None, timeout=10):
        url = f"{self.base_url}{endpoint}"
        body = None
        if data is not None:
            body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, method=method)
        req.add_header("Content-Type", "application/json")
        if self.api_key:
            req.add_header("X-API-Key", self.api_key)
        try:
            resp = urllib.request.urlopen(req, timeout=timeout)
            return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                return json.loads(body)
            except Exception:
                return {"error": f"HTTP {e.code}: {body[:200]}"}
        except Exception as e:
            return {"error": str(e)}

    def health(self):
        return self._req("/api/health", timeout=3)

    def status(self):
        return self._req("/api/status")

    def config(self):
        return self._req("/api/config")

    def models(self):
        return self._req("/api/models")

    def refresh_models(self):
        return self._req("/api/infer_refresh")

    def unload_model(self):
        return self._req("/api/infer_clean")

    def songs(self, q="", **kwargs):
        params = []
        if q:
            params.append(f"q={urllib.parse.quote(q)}")
        for k, v in kwargs.items():
            if v:
                params.append(f"{k}={urllib.parse.quote(str(v))}")
        qs = "?" + "&".join(params) if params else ""
        return self._req(f"/api/songs{qs}")

    def songs_stats(self):
        return self._req("/api/songs/stats")

    def songs_rescan(self):
        return self._req("/api/songs/rescan")

    def song_delete(self, song_id):
        return self._req(f"/api/songs/{song_id}", method="DELETE")

    def song_update(self, song_id, data):
        return self._req(f"/api/songs/{song_id}", method="PUT", data=data)

    def model_export(self, model_name):
        return self._req("/api/model/export", method="POST",
                        data={"model_name": model_name})

    def model_import_json(self, zip_path):
        return self._req("/api/model/import", method="POST",
                        data={"zip_path": zip_path})

    def model_import_upload(self, filepath):
        """Multipart 上传 zip 导入模型"""
        url = f"{self.base_url}/api/model/import"
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        with open(filepath, "rb") as f:
            file_data = f.read()
        body = (
            f"------WebKitFormBoundary7MA4YWxkTrZu0gW\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{os.path.basename(filepath)}"\r\n'
            f"Content-Type: application/zip\r\n\r\n"
        ).encode() + file_data + b"\r\n------WebKitFormBoundary7MA4YWxkTrZu0gW--\r\n"
        req = urllib.request.Request(url, data=body)
        req.add_header("Content-Type",
                       f"multipart/form-data; boundary=----WebKitFormBoundary7MA4YWxkTrZu0gW")
        if self.api_key:
            req.add_header("X-API-Key", self.api_key)
        try:
            resp = urllib.request.urlopen(req, timeout=60)
            return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            try:
                return json.loads(body)
            except Exception:
                return {"error": f"HTTP {e.code}: {body[:300]}"}

    def cleanup(self):
        return self._req("/api/cleanup", method="POST")

    def neko_status(self):
        return self._req("/api/neko/status")

    def dashboard(self):
        return self._req("/api/dashboard")

    def search_sources_config(self):
        return self._req("/api/config/search_sources")

    def update_search_sources(self, data):
        return self._req("/api/config/search_sources", method="PUT", data=data)

    def postprocess_presets(self):
        return self._req("/api/postprocess/presets")

    def sing(self, song_name, model_name, pitch_shift=0, auto_mix=True,
             f0_method="rmvpe", index_rate=0.75, protect=0.33,
             filter_radius=3, resample_sr=0, rms_mix=0.3,
             index_path="", postprocess="none"):
        data = {
            "song_name": song_name,
            "model_name": model_name,
            "pitch_shift": pitch_shift,
            "auto_mix": auto_mix,
            "f0_method": f0_method,
            "index_rate": index_rate,
            "protect": protect,
            "filter_radius": filter_radius,
            "resample_sr": resample_sr,
            "rms_mix": rms_mix,
            "index_path": index_path,
            "postprocess": postprocess,
        }
        return self._req("/api/sing", method="POST", data=data, timeout=15)

    def task_status(self, task_id):
        return self._req(f"/api/task/{task_id}")

    def task_cancel(self, task_id):
        return self._req(f"/api/task/{task_id}/cancel", method="POST")


# ═══════════════════ 工作线程 ═══════════════════
class StatusPoller(QThread):
    """轮询 API 状态"""
    status_update = Signal(dict)
    error_occurred = Signal(str)

    def __init__(self, api: ApiClient, interval=10000):
        super().__init__()
        self.api = api
        self._interval = interval
        self._active = True

    def run(self):
        while self._active:
            try:
                result = self.api.status()
                self.status_update.emit(result)
            except Exception as e:
                self.error_occurred.emit(str(e))
            for _ in range(int(self._interval / 100)):
                if not self._active:
                    break
                time.sleep(0.1)

    def stop(self):
        self._active = False
        if not self.wait(5000):
            self.terminate()
            self.wait()

    def set_interval(self, ms):
        if ms >= 2000:
            self._interval = ms


class TaskPoller(QThread):
    """轮询单个任务进度"""
    progress_update = Signal(dict)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, api: ApiClient, task_id, interval_ms=3000):
        super().__init__()
        self.api = api
        self.task_id = task_id
        self._interval_ms = interval_ms
        self._active = True

    def run(self):
        while self._active:
            try:
                result = self.api.task_status(self.task_id)
                status = result.get("status", "unknown")
                if status == "completed":
                    self.completed.emit(result)
                    return
                elif status == "failed":
                    self.failed.emit(result.get("error", "未知错误"))
                    return
                else:
                    self.progress_update.emit(result)
            except Exception as e:
                self.failed.emit(str(e))
                return
            for _ in range(int(self._interval_ms / 100)):
                if not self._active:
                    break
                time.sleep(0.1)

    def stop(self):
        self._active = False


# ═══════════════════ 磁盘用量圆环 ═══════════════════
class DiskRingWidget(QWidget):
    """动态圆环表示模型路径空间占用"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self._usage_pct = 0
        self._total_gb = 0
        self._used_gb = 0
        self._anim_timer = QTimer(self)
        self._anim_timer.timeout.connect(self._animate)
        self._anim_target = 0
        self._anim_current = 0
        self.setFixedSize(140, 140)

    def set_usage(self, used_bytes, total_bytes):
        self._total_gb = total_bytes / (1024**3)
        self._used_gb = used_bytes / (1024**3)
        if total_bytes > 0:
            self._anim_target = int((used_bytes / total_bytes) * 100)
        else:
            self._anim_target = 0
        if not self._anim_timer.isActive():
            self._anim_timer.start(16)

    def _animate(self):
        diff = self._anim_target - self._anim_current
        if abs(diff) < 0.5:
            self._anim_current = self._anim_target
            self._anim_timer.stop()
        else:
            self._anim_current += diff * 0.1
        self._usage_pct = int(self._anim_current)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        cx, cy = w / 2, h / 2
        r = min(w, h) / 2 - 14

        color_map = [
            (65, Tokens.SUCCESS),
            (85, Tokens.WARNING),
            (101, Tokens.ERROR),
        ]
        arc_color = Tokens.SUCCESS
        for threshold, col in color_map:
            if self._usage_pct < threshold:
                arc_color = col
                break

        bg = QColor(Tokens.BG_MAIN)
        p.setPen(QPen(bg, 10))
        p.drawEllipse(cx - r, cy - r, r * 2, r * 2)

        if self._usage_pct > 0:
            pen = QPen(QColor(arc_color), 10, Qt.SolidLine, Qt.RoundCap)
            p.setPen(pen)
            span = int(-360 * self._usage_pct / 100 * 16)
            p.drawArc(cx - r, cy - r, r * 2, r * 2, 90 * 16, span)

        p.setPen(QPen(QColor(Tokens.TEXT_MAIN)))
        font = QFont("Segoe UI", 13, QFont.Bold)
        p.setFont(font)
        p.drawText(QRect(0, cy - 14, w, 20), Qt.AlignCenter, f"{self._usage_pct}%")

        font2 = QFont("Segoe UI", 8)
        p.setFont(font2)
        p.setPen(QPen(QColor(Tokens.TEXT_MUTED)))
        p.drawText(
            QRect(0, cy + 10, w, 16), Qt.AlignCenter,
            f"{self._used_gb:.1f} / {self._total_gb:.1f} GB"
        )
        p.end()


# ═══════════════════ 卡片基类 ═══════════════════
def _make_card_section(title: str, icon: str = "") -> QVBoxLayout:
    """创建带标题的卡片 section，返回 layout 便于往里加 widgets"""
    layout = QVBoxLayout()
    layout.setSpacing(10)
    header_label = SubtitleLabel(f"{icon} {title}".strip())
    header_label.setStyleSheet("font-size:15px; font-weight:700; padding:0 0 4px 0;")
    layout.addWidget(header_label)
    return layout


# ═══════════════════ 连接卡片页面 ═══════════════════
class ConnectionPage(QWidget):
    """连接选项卡：NEKO 连接状态、重连、B 端状态信息"""

    def __init__(self, api: ApiClient, t: I18n, parent=None):
        super().__init__(parent)
        self.api = api
        self.t = t

        scroll = SmoothScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background: transparent; border: none; }}")

        container = QWidget()
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── 标题 ──
        title = TitleLabel(self.t("连接状态"))
        title.setStyleSheet("font-size:20px; font-weight:700;")
        main_layout.addWidget(title)
        main_layout.addWidget(CaptionLabel(self.t("管理 RVC Studio 与 NEKO 的连接")))

        # ── 连接状态卡片 ──
        conn_card = AnimatedCard()
        card_layout = QVBoxLayout(conn_card)
        card_layout.setContentsMargins(20, 16, 20, 16)
        card_layout.setSpacing(10)

        status_lyt = QHBoxLayout()
        self._status_indicator = PulseIndicator()
        self._status_indicator.start()
        self._status_label = StrongBodyLabel(self.t("正在检测连接..."))
        self._status_label.setStyleSheet("font-size:13px;")
        status_lyt.addWidget(self._status_indicator)
        status_lyt.addWidget(self._status_label)
        status_lyt.addStretch()
        card_layout.addLayout(status_lyt)

        self._server_info_label = CaptionLabel("")
        self._server_info_label.setStyleSheet(f"color:{Tokens.TEXT_DIM}; padding:0 0 4px 20px;")
        card_layout.addWidget(self._server_info_label)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(10)
        self._reconnect_btn = PrimaryPushButton(self.t("🔗 重新连接"))
        self._reconnect_btn.clicked.connect(self._reconnect)
        self._test_btn = PushButton(self.t("🩺 测试连接"))
        self._test_btn.clicked.connect(self._test_connection)
        btn_row.addWidget(self._reconnect_btn)
        btn_row.addWidget(self._test_btn)
        btn_row.addStretch()
        card_layout.addLayout(btn_row)

        main_layout.addWidget(conn_card)

        # ── NEKO 信息卡片 ──
        neko_card = AnimatedCard()
        neko_lyt = QVBoxLayout(neko_card)
        neko_lyt.setContentsMargins(20, 16, 20, 16)
        neko_lyt.setSpacing(8)
        neko_lyt.addWidget(SubtitleLabel(self.t("🔌 NEKO 插件信息")))
        self._neko_info_label = BodyLabel(self.t("等待 NEKO 连接..."))
        self._neko_info_label.setStyleSheet(f"color:{Tokens.TEXT_DIM};")
        self._neko_info_label.setWordWrap(True)
        neko_lyt.addWidget(self._neko_info_label)
        main_layout.addWidget(neko_card)

        # ── 服务器信息卡片 ──
        server_card = AnimatedCard()
        server_lyt = QVBoxLayout(server_card)
        server_lyt.setContentsMargins(20, 16, 20, 16)
        server_lyt.setSpacing(8)
        server_lyt.addWidget(SubtitleLabel(self.t("🖥 服务器信息")))
        self._server_detail = BodyLabel("")
        self._server_detail.setStyleSheet(f"color:{Tokens.TEXT_DIM};")
        self._server_detail.setWordWrap(True)
        server_lyt.addWidget(self._server_detail)
        main_layout.addWidget(server_card)

        main_layout.addStretch()

        scroll.setWidget(container)
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(scroll)

        # 定时刷新
        self._refresh_timer = QTimer(self)
        self._refresh_timer.timeout.connect(self.refresh)
        self._refresh_timer.start(5000)

    def showEvent(self, event):
        super().showEvent(event)
        self.refresh()

    def refresh(self):
        """刷新连接状态"""
        try:
            h = self.api.health()
            if h.get("status") == "ok":
                self._status_indicator.set_color(Tokens.SUCCESS)
                self._status_label.setText(self.t("✅ B 端 API 在线"))
                self._status_label.setStyleSheet(f"font-size:13px; color:{Tokens.SUCCESS};")
                s = self.api.status()
                models = s.get("models", [])
                models_text = ""
                if models:
                    models_text = self.t("模型: ") + ", ".join(models[:3])
                    if len(models) > 3:
                        models_text += f" +{len(models)-3}"
                self._server_detail.setText(
                    f"{self.t('主机')}: {self.api.base_url}\n"
                    f"{self.t('状态')}: {s.get('status', self.t('未知'))}\n"
                    f"{models_text}"
                )
                rvc_ready = h.get("rvc_ready", False)
                self._server_info_label.setText(
                    f"RVC Studio vC0.01  |  {self.t('RVC 引擎就绪') if rvc_ready else self.t('RVC 引擎初始化中')}"
                )
            else:
                self._set_disconnected(self.t("API 响应异常"))
        except Exception:
            self._set_disconnected(self.t("无法连接到 B 端 API"))

        # 检查 NEKO 状态
        try:
            ns = self.api.neko_status()
            if ns.get("status") == "connected":
                checks = ns.get("checks", {})
                neko_lines = [
                    self.t("✅ NEKO 已连接"),
                    self.t("全部检查通过") + ": " + str(ns.get("all_checks_passed", False)),
                ]
                self._neko_info_label.setText("\n".join(neko_lines))
                self._neko_info_label.setStyleSheet(f"color:{Tokens.SUCCESS};")
            else:
                self._neko_info_label.setText(self.t("⏳ 等待 NEKO 连接中..."))
                self._neko_info_label.setStyleSheet(f"color:{Tokens.WARNING};")
        except Exception:
            self._neko_info_label.setText(self.t("⏳ 等待 NEKO 连接中..."))
            self._neko_info_label.setStyleSheet(f"color:{Tokens.WARNING};")

    def _set_disconnected(self, msg):
        self._status_indicator.set_color(Tokens.ERROR)
        self._status_label.setText(self.t("❌ 离线"))
        self._status_label.setStyleSheet(f"font-size:13px; color:{Tokens.ERROR};")
        self._server_detail.setText(msg)
        self._server_info_label.setText("")

    def _reconnect(self):
        self.refresh()
        InfoBar.success(self.t("已尝试重新连接"), "", duration=2000,
                        parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _test_connection(self):
        try:
            h = self.api.health()
            if h.get("status") == "ok":
                InfoBar.success(self.t("连接成功！"), f"API 正常响应 (v{h.get('version','?')})",
                                duration=3000, parent=self, position=InfoBarPosition.TOP_RIGHT)
            else:
                InfoBar.warning(self.t("连接异常"), str(h), duration=3000,
                                parent=self, position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error(self.t("连接失败"), str(e), duration=5000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def cleanup(self):
        self._refresh_timer.stop()


# ═══════════════════ 设置卡片页面 ═══════════════════
class SettingsPage(QWidget):
    """设置选项卡：RVC 根目录、模型管理、歌曲库、搜索配置、托盘行为"""

    def __init__(self, api: ApiClient, t: I18n, parent=None):
        super().__init__(parent)
        self.api = api
        self.t = t

        scroll = SmoothScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background: transparent; border: none; }}")

        container = QWidget()
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── 标题 ──
        title = TitleLabel(self.t("设置"))
        title.setStyleSheet("font-size:20px; font-weight:700;")
        main_layout.addWidget(title)

        # ── RVC 根目录 ──
        self._build_root_section(main_layout)

        # ── 模型管理 ──
        self._build_model_section(main_layout)

        # ── 歌曲库管理 ──
        self._build_song_section(main_layout)

        # ── 搜索配置 ──
        self._build_search_section(main_layout)

        # ── 托盘行为 ──
        self._build_tray_section(main_layout)

        main_layout.addStretch()

        scroll.setWidget(container)
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(scroll)

    def _build_root_section(self, parent_layout):
        card = AnimatedCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        sec = _make_card_section(self.t("📁 RVC 根目录"))
        self._root_label = BodyLabel(self.t("未配置"))
        self._root_label.setStyleSheet(f"font-size:12px; color:{Tokens.TEXT_DIM}; "
                                         "padding:6px 10px; background:#f1f5f9; border-radius:6px;")
        self._root_label.setWordWrap(True)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        change_btn = PushButton(self.t("📂 更改目录"))
        change_btn.clicked.connect(self._change_root)
        open_btn = PushButton(self.t("📂 打开目录"))
        open_btn.clicked.connect(self._open_root)
        btn_row.addWidget(change_btn)
        btn_row.addWidget(open_btn)
        btn_row.addStretch()

        layout.addLayout(sec)
        layout.addWidget(self._root_label)
        layout.addLayout(btn_row)
        parent_layout.addWidget(card)

    def _build_model_section(self, parent_layout):
        card = AnimatedCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        sec = _make_card_section(self.t("🎤 模型管理"))

        # 模型列表
        self._model_list = QListWidget()
        self._model_list.setMaximumHeight(160)
        self._model_list.setStyleSheet(f"""
            QListWidget {{
                background: {Tokens.BG_MAIN};
                border: 1px solid {Tokens.BORDER};
                border-radius: 6px;
                font-size: 12px;
            }}
            QListWidget::item {{
                padding: 4px 8px;
            }}
            QListWidget::item:selected {{
                background: {Tokens.PRIMARY_LIGHT};
                color: white;
            }}
        """)
        layout.addLayout(sec)
        layout.addWidget(self._model_list)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        refresh_btn = PushButton(self.t("🔄 刷新列表"))
        refresh_btn.clicked.connect(self._refresh_models)
        import_zip_btn = PrimaryPushButton(self.t("📥 导入模型 (.zip)"))
        import_zip_btn.clicked.connect(self._import_model)
        export_btn = PushButton(self.t("📤 导出选中模型"))
        export_btn.clicked.connect(self._export_model)
        btn_row.addWidget(refresh_btn)
        btn_row.addWidget(import_zip_btn)
        btn_row.addWidget(export_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        parent_layout.addWidget(card)

    def _build_song_section(self, parent_layout):
        card = AnimatedCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        sec = _make_card_section(self.t("🎵 歌曲库管理"))

        self._song_stats_label = CaptionLabel(self.t("加载中..."))
        self._song_stats_label.setStyleSheet(f"color:{Tokens.TEXT_DIM};")
        layout.addLayout(sec)
        layout.addWidget(self._song_stats_label)

        # 搜索栏
        search_row = QHBoxLayout()
        self._song_search_input = QLineEdit()
        self._song_search_input.setPlaceholderText(self.t("搜索歌曲..."))
        self._song_search_input.setStyleSheet(f"""
            QLineEdit {{
                padding:6px 12px;
                border:1px solid {Tokens.BORDER};
                border-radius:6px;
                font-size:12px;
                background:{Tokens.BG_SURFACE};
            }}
            QLineEdit:focus {{
                border-color:{Tokens.PRIMARY};
            }}
        """)
        search_btn = PushButton(self.t("🔍"))
        search_btn.clicked.connect(self._search_songs)
        search_row.addWidget(self._song_search_input)
        search_row.addWidget(search_btn)
        layout.addLayout(search_row)

        # 歌曲列表
        self._song_list = QListWidget()
        self._song_list.setMaximumHeight(200)
        self._song_list.setStyleSheet(f"""
            QListWidget {{
                background: {Tokens.BG_MAIN};
                border: 1px solid {Tokens.BORDER};
                border-radius: 6px;
                font-size: 12px;
            }}
            QListWidget::item {{
                padding: 4px 8px;
            }}
            QListWidget::item:selected {{
                background: {Tokens.PRIMARY_LIGHT};
                color: white;
            }}
        """)
        self._song_list.setContextMenuPolicy(Qt.CustomContextMenu)
        self._song_list.customContextMenuRequested.connect(self._song_context_menu)
        layout.addWidget(self._song_list)

        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(8)
        refresh_song_btn = PushButton(self.t("🔄 刷新"))
        refresh_song_btn.clicked.connect(self._refresh_songs)
        rescan_btn = PushButton(self.t("🔁 重新扫描"))
        rescan_btn.clicked.connect(self._rescan_songs)
        btn_row2.addWidget(refresh_song_btn)
        btn_row2.addWidget(rescan_btn)
        btn_row2.addStretch()
        layout.addLayout(btn_row2)
        parent_layout.addWidget(card)

    def _build_search_section(self, parent_layout):
        card = AnimatedCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        sec = _make_card_section(self.t("🔍 联网搜索配置"))

        # 搜索结果格式偏好
        fmt_row = QHBoxLayout()
        fmt_row.addWidget(BodyLabel(self.t("下载格式: ")))
        self._search_fmt_combo = ComboBox()
        self._search_fmt_combo.addItems(["mp3", "flac", "wav", "ogg"])
        self._search_fmt_combo.setCurrentIndex(0)
        fmt_row.addWidget(self._search_fmt_combo)
        fmt_row.addStretch()
        layout.addLayout(sec)
        layout.addLayout(fmt_row)

        # 音质滑块
        qual_row = QHBoxLayout()
        qual_row.addWidget(BodyLabel(self.t("音质偏好: ")))
        self._quality_slider = Slider(Qt.Horizontal)
        self._quality_slider.setRange(0, 2)
        self._quality_slider.setValue(1)
        self._quality_slider.setFixedWidth(150)
        self._quality_label = BodyLabel(self.t("标准"))
        self._quality_slider.valueChanged.connect(lambda v: self._quality_label.setText(
            [self.t("低"), self.t("标准"), self.t("高")][v]))
        qual_row.addWidget(self._quality_slider)
        qual_row.addWidget(self._quality_label)
        qual_row.addStretch()
        layout.addLayout(qual_row)

        save_btn = PushButton(self.t("💾 保存搜索设置"))
        save_btn.clicked.connect(self._save_search_config)
        layout.addWidget(save_btn)
        parent_layout.addWidget(card)

    def _build_tray_section(self, parent_layout):
        card = AnimatedCard()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        sec = _make_card_section(self.t("🔔 系统托盘"))

        tray_row = QHBoxLayout()
        tray_row.addWidget(BodyLabel(self.t("关闭主窗口时: ")))
        self._tray_combo = ComboBox()
        self._tray_combo.addItems([self.t("最小化到托盘"), self.t("直接退出")])
        current_behavior = load_gui_settings().get("tray_behavior", "minimize")
        self._tray_combo.setCurrentIndex(0 if current_behavior == "minimize" else 1)
        self._tray_combo.currentIndexChanged.connect(self._on_tray_behavior_changed)
        tray_row.addWidget(self._tray_combo)
        tray_row.addStretch()

        layout.addLayout(sec)
        layout.addLayout(tray_row)
        parent_layout.addWidget(card)

    # ── 根目录 ──
    def set_root_path(self, path: str):
        self._root_label.setText(path)

    def _change_root(self):
        d = QFileDialog.getExistingDirectory(self, self.t("选择 RVC 根目录"),
                                               self._root_label.text())
        if d:
            self._root_label.setText(d)
            save_gui_settings({"rvc_root": d})

    def _open_root(self):
        p = self._root_label.text()
        if p and os.path.isdir(p):
            os.startfile(p)

    # ── 模型管理 ──
    def refresh_models(self):
        self._refresh_models()

    def _refresh_models(self):
        try:
            result = self.api.models()
            models = result.get("models", []) or result.get("data", []) or []
            self._model_list.clear()
            for m in models:
                if isinstance(m, dict):
                    name = m.get("name", m.get("model_name", str(m)))
                else:
                    name = str(m)
                self._model_list.addItem(name)
            InfoBar.success(self.t("模型列表已刷新"), f"{len(models)} {self.t('个模型')}",
                            duration=2000, parent=self, position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error(self.t("刷新失败"), str(e), duration=3000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _import_model(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, self.t("导入模型 (.zip)"), "",
            self.t("ZIP 文件 (*.zip);;所有文件 (*)")
        )
        if not filepath:
            return
        try:
            result = self.api.model_import_upload(filepath)
            if "error" in result and "success" not in str(result).lower():
                InfoBar.error(self.t("导入失败"), str(result.get("error", "")),
                              duration=5000, parent=self,
                              position=InfoBarPosition.TOP_RIGHT)
            else:
                InfoBar.success(self.t("模型导入成功！"),
                                result.get("message", ""),
                                duration=3000, parent=self,
                                position=InfoBarPosition.TOP_RIGHT)
                self._refresh_models()
        except Exception as e:
            InfoBar.error(self.t("导入失败"), str(e), duration=5000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _export_model(self):
        items = self._model_list.selectedItems()
        if not items:
            InfoBar.warning(self.t("请先选择一个模型"), "",
                            duration=2000, parent=self,
                            position=InfoBarPosition.TOP_RIGHT)
            return
        model_name = items[0].text()
        save_path, _ = QFileDialog.getSaveFileName(
            self, self.t("导出模型"), f"{model_name}_export.zip",
            self.t("ZIP 文件 (*.zip)")
        )
        if not save_path:
            return
        try:
            result = self.api.model_export(model_name)
            if "error" in result:
                InfoBar.error(self.t("导出失败"), str(result["error"]),
                              duration=5000, parent=self,
                              position=InfoBarPosition.TOP_RIGHT)
            else:
                # 服务器生成 zip，需要下载
                zip_url = result.get("url", result.get("download_url", ""))
                if zip_url:
                    import shutil
                    full_url = zip_url if zip_url.startswith("http") else \
                               f"{self.api.base_url}{zip_url}"
                    try:
                        urllib.request.urlretrieve(full_url, save_path)
                        InfoBar.success(self.t("导出成功！"), save_path,
                                        duration=3000, parent=self,
                                        position=InfoBarPosition.TOP_RIGHT)
                    except Exception as e:
                        InfoBar.warning(
                            self.t("导出完成但无法下载"),
                            self.t("服务器已生成文件，但下载失败: ") + str(e),
                            duration=5000, parent=self,
                            position=InfoBarPosition.TOP_RIGHT)
                else:
                    InfoBar.success(self.t("导出请求成功"),
                                    result.get("message", ""),
                                    duration=3000, parent=self,
                                    position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error(self.t("导出失败"), str(e), duration=5000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    # ── 歌曲库管理 ──
    def refresh_songs(self):
        self._refresh_songs()

    def _refresh_songs(self):
        try:
            songs = self.api.songs()
            stats = self.api.songs_stats()
            song_list = songs.get("songs", []) or songs.get("data", []) or []
            self._song_stats_label.setText(
                f"{self.t('歌曲总数')}: {stats.get('total', len(song_list))}  |  "
                f"{self.t('总时长')}: {self._fmt_duration(stats.get('total_duration_sec', 0))}"
            )
            self._song_list.clear()
            for s in song_list:
                if isinstance(s, dict):
                    title = s.get("title", s.get("song_name", "?"))
                    artist = s.get("artist", "")
                    dur = self._fmt_duration(s.get("duration_sec", 0))
                    item_text = f"{title}" + (f" - {artist}" if artist else "") + \
                                f"  [{dur}]"
                else:
                    item_text = str(s)
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, s)
                self._song_list.addItem(item)
        except Exception as e:
            self._song_stats_label.setText(self.t("加载失败: ") + str(e))

    def _search_songs(self):
        q = self._song_search_input.text().strip()
        try:
            songs = self.api.songs(q=q)
            song_list = songs.get("songs", []) or songs.get("data", []) or []
            self._song_list.clear()
            for s in song_list:
                if isinstance(s, dict):
                    title = s.get("title", s.get("song_name", "?"))
                    artist = s.get("artist", "")
                    dur = self._fmt_duration(s.get("duration_sec", 0))
                    item_text = f"{title}" + (f" - {artist}" if artist else "") + \
                                f"  [{dur}]"
                else:
                    item_text = str(s)
                item = QListWidgetItem(item_text)
                item.setData(Qt.UserRole, s)
                self._song_list.addItem(item)
            InfoBar.info(self.t("搜索结果"), f"{len(song_list)} {self.t('首歌曲')}",
                         duration=2000, parent=self,
                         position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error(self.t("搜索失败"), str(e), duration=3000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _rescan_songs(self):
        try:
            self.api.songs_rescan()
            InfoBar.info(self.t("正在重新扫描歌曲库..."), "",
                         duration=3000, parent=self,
                         position=InfoBarPosition.TOP_RIGHT)
            QTimer.singleShot(3000, self._refresh_songs)
        except Exception as e:
            InfoBar.error(self.t("扫描失败"), str(e), duration=3000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _song_context_menu(self, pos):
        item = self._song_list.itemAt(pos)
        if not item:
            return
        song_data = item.data(Qt.UserRole)
        if not isinstance(song_data, dict):
            return
        song_id = song_data.get("id") or song_data.get("song_id")
        song_name = song_data.get("title", song_data.get("song_name", "?"))

        menu = QMenu(self)
        info_action = menu.addAction(self.t("📋 查看信息"))
        rename_action = menu.addAction(self.t("✏️ 重命名"))
        delete_action = menu.addAction(self.t("🗑 删除"))

        action = menu.exec(self._song_list.mapToGlobal(pos))

        if action == info_action:
            info_text = "\n".join(f"{k}: {v}" for k, v in song_data.items()
                                    if v is not None)
            msg = QMessageBox(self)
            msg.setWindowTitle(self.t("歌曲信息"))
            msg.setText(f"**{song_name}**\n\n{info_text}")
            msg.exec()
        elif action == rename_action:
            new_name, ok = QFileDialog.getSaveFileName(
                self, self.t("重命名歌曲"), song_name, self.t("音频文件 (*.mp3 *.wav *.flac)")
            )
            if ok and new_name:
                try:
                    self.api.song_update(song_id, {"new_title": os.path.basename(new_name)})
                    InfoBar.success(self.t("已重命名"), "", duration=2000,
                                    parent=self, position=InfoBarPosition.TOP_RIGHT)
                    self._refresh_songs()
                except Exception as e:
                    InfoBar.error(self.t("重命名失败"), str(e), duration=3000,
                                  parent=self, position=InfoBarPosition.TOP_RIGHT)
        elif action == delete_action:
            reply = QMessageBox.question(
                self, self.t("确认删除"),
                self.t("确定要删除歌曲: ") + song_name + "?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                try:
                    self.api.song_delete(song_id)
                    InfoBar.success(self.t("已删除"), song_name, duration=2000,
                                    parent=self, position=InfoBarPosition.TOP_RIGHT)
                    self._refresh_songs()
                except Exception as e:
                    InfoBar.error(self.t("删除失败"), str(e), duration=3000,
                                  parent=self, position=InfoBarPosition.TOP_RIGHT)

    # ── 搜索配置 ──
    def _save_search_config(self):
        fmt = self._search_fmt_combo.currentText()
        qual = self._quality_slider.value()
        config_data = {
            "format": fmt,
            "quality": ["low", "medium", "high"][qual],
        }
        try:
            self.api.update_search_sources(config_data)
            InfoBar.success(self.t("搜索设置已保存"), "", duration=2000,
                            parent=self, position=InfoBarPosition.TOP_RIGHT)
        except Exception as e:
            InfoBar.error(self.t("保存失败"), str(e), duration=3000,
                          parent=self, position=InfoBarPosition.TOP_RIGHT)

    def _on_tray_behavior_changed(self, index):
        behavior = "minimize" if index == 0 else "close"
        save_gui_settings({"tray_behavior": behavior})
        # 同步更新主窗口的 _tray_behavior（设置页的 parent 是 tab → 主窗口）
        main_win = None
        try:
            main_win = self.parent().parent()
        except Exception:
            pass
        if main_win is not None and hasattr(main_win, '_tray_behavior'):
            main_win._tray_behavior = behavior

    @staticmethod
    def _fmt_duration(seconds):
        if not seconds:
            return "0:00"
        m, s = divmod(int(seconds), 60)
        return f"{m}:{s:02d}"

    def cleanup(self):
        pass


# ═══════════════════ 关于卡片页面 ═══════════════════
class AboutPage(QWidget):
    """关于选项卡：版本、作者、开源协议、模型空间占用"""

    VERSION = "C0.01"
    AUTHOR = "未知之致"
    LICENSE = "MIT"
    RVC_VERSION = "RVC1006Nvidia"

    def __init__(self, api: ApiClient, t: I18n, parent=None):
        super().__init__(parent)
        self.api = api
        self.t = t

        scroll = SmoothScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setStyleSheet(f"QScrollArea {{ background: transparent; border: none; }}")

        container = QWidget()
        main_layout = QVBoxLayout(container)
        main_layout.setContentsMargins(24, 20, 24, 20)
        main_layout.setSpacing(16)

        # ── 标题 ──
        title = TitleLabel(self.t("关于 RVC Studio"))
        title.setStyleSheet("font-size:20px; font-weight:700;")
        main_layout.addWidget(title)

        # ── 版本信息卡片 ──
        info_card = AnimatedCard()
        info_lyt = QVBoxLayout(info_card)
        info_lyt.setContentsMargins(20, 16, 20, 16)
        info_lyt.setSpacing(8)

        info_lyt.addWidget(SubtitleLabel("RVC Studio"))
        info_lyt.addWidget(BodyLabel(
            f"{self.t('版本')}: {self.VERSION}\n"
            f"{self.t('作者')}: {self.AUTHOR}\n"
            f"{self.t('RVC 版本')}: {self.RVC_VERSION}\n"
            f"{self.t('开源协议')}: {self.LICENSE}"
        ))
        main_layout.addWidget(info_card)

        # ── 空间占用卡片（动态圆环）──
        disk_card = AnimatedCard()
        disk_lyt = QVBoxLayout(disk_card)
        disk_lyt.setContentsMargins(20, 16, 20, 16)
        disk_lyt.setSpacing(8)
        disk_lyt.addWidget(SubtitleLabel(self.t("💾 模型路径空间占用")))

        ring_center = QHBoxLayout()
        ring_center.setAlignment(Qt.AlignCenter)
        self._disk_ring = DiskRingWidget()
        ring_center.addWidget(self._disk_ring)
        disk_lyt.addLayout(ring_center)

        self._disk_detail = CaptionLabel(self.t("加载中..."))
        self._disk_detail.setStyleSheet(f"color:{Tokens.TEXT_DIM};")
        self._disk_detail.setAlignment(Qt.AlignCenter)
        disk_lyt.addWidget(self._disk_detail)

        main_layout.addWidget(disk_card)

        # ── 刷新按钮 ──
        refresh_btn = PushButton(self.t("🔄 刷新空间占用"))
        refresh_btn.clicked.connect(self._refresh_disk)
        main_layout.addWidget(refresh_btn)

        # ── 开源协议卡片 ──
        license_card = AnimatedCard()
        license_lyt = QVBoxLayout(license_card)
        license_lyt.setContentsMargins(20, 16, 20, 16)
        license_lyt.setSpacing(8)
        license_lyt.addWidget(SubtitleLabel(self.t("📜 开源协议")))

        license_text = TextEdit()
        license_text.setReadOnly(True)
        license_text.setMaximumHeight(120)
        license_text.setStyleSheet(f"""
            QTextEdit {{
                background: {Tokens.BG_MAIN};
                border: 1px solid {Tokens.BORDER};
                border-radius: 6px;
                font-size: 11px;
                padding: 8px;
            }}
        """)
        license_text.setPlainText(
            "MIT License\n\n"
            "Copyright (c) 2024 未知之致\n\n"
            "Permission is hereby granted, free of charge, to any person obtaining a copy\n"
            "of this software and associated documentation files (the \"Software\"), to deal\n"
            "in the Software without restriction, including without limitation the rights\n"
            "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell\n"
            "copies of the Software, and to permit persons to whom the Software is\n"
            "furnished to do so, subject to the following conditions:\n\n"
            "The above copyright notice and this permission notice shall be included in\n"
            "all copies or substantial portions of the Software."
        )
        license_lyt.addWidget(license_text)
        main_layout.addWidget(license_card)

        main_layout.addStretch()

        scroll.setWidget(container)
        page_layout = QVBoxLayout(self)
        page_layout.setContentsMargins(0, 0, 0, 0)
        page_layout.addWidget(scroll)

    def showEvent(self, event):
        super().showEvent(event)
        self._refresh_disk()

    def _refresh_disk(self):
        """刷新模型占用空间"""
        try:
            config = self.api.config()
            weights_dir = config.get("weights_dir", "")
            logs_dir = config.get("logs_dir", "")

            total_bytes = 0
            for d in [weights_dir, logs_dir]:
                if d and os.path.isdir(d):
                    for root, dirs, files in os.walk(d):
                        for f in files:
                            fp = os.path.join(root, f)
                            try:
                                total_bytes += os.path.getsize(fp)
                            except OSError:
                                pass

            # 获取磁盘总容量
            if weights_dir and os.path.exists(weights_dir):
                import shutil
                disk_usage = shutil.disk_usage(weights_dir)
                total_disk = disk_usage.total
            else:
                total_disk = total_bytes * 2  # fallback

            self._disk_ring.set_usage(total_bytes, total_disk)
            used_gb = total_bytes / (1024**3)
            total_gb = total_disk / (1024**3)
            self._disk_detail.setText(
                self.t("模型文件占用: ") + f"{used_gb:.2f} GB / {total_gb:.2f} GB"
            )
        except Exception as e:
            self._disk_detail.setText(self.t("获取失败: ") + str(e))

    def cleanup(self):
        pass


# ═══════════════════ 主窗口 ═══════════════════
class RvcStudioMainWindow(QMainWindow):
    """RVC Studio 主窗口 - 三卡片设计 + 系统托盘"""

    MIN_WIDTH = 800
    MIN_HEIGHT = 560

    def __init__(self, api_host="127.0.0.1", api_port=19877, api_key="",
                 use_https=False):
        super().__init__()
        self.api = ApiClient(
            f"{'https' if use_https else 'http'}://{api_host}:{api_port}",
            api_key
        )
        self.t = I18n()
        self.t.set_lang("zh")

        # 读取设置
        self._gui_settings = load_gui_settings()
        self._tray_behavior = self._gui_settings.get("tray_behavior", "minimize")

        self.setWindowTitle("RVC Studio")
        self.setMinimumSize(self.MIN_WIDTH, self.MIN_HEIGHT)
        self.resize(900, 640)

        self._poller: StatusPoller | None = None

        self._setup_ui()
        self._setup_tray()
        self._setup_shortcuts()
        self._start_polling()

    def _setup_ui(self):
        """构建 UI：顶部导航栏 + 三卡片页面"""
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # ── 顶部导航栏 ──
        nav = QFrame()
        nav.setFixedHeight(48)
        nav.setStyleSheet(f"""
            QFrame {{
                background: {Tokens.BG_SURFACE};
                border-bottom: 1px solid {Tokens.BORDER};
                padding: 0 16px;
            }}
        """)
        nav_lyt = QHBoxLayout(nav)
        nav_lyt.setContentsMargins(16, 0, 16, 0)
        nav_lyt.setSpacing(4)

        # 品牌名
        brand = QLabel("RVC Studio")
        brand.setStyleSheet(f"font-size:15px; font-weight:700; color:{Tokens.PRIMARY}; "
                            "padding-right:16px;")

        # 导航按钮
        self._nav_btns = {}
        for idx, (key, label) in enumerate([
            ("connection", "连接"),
            ("settings", "设置"),
            ("about", "关于"),
        ]):
            btn = PushButton(label)
            btn.setCheckable(True)
            btn.setStyleSheet(f"""
                PushButton {{
                    border: none;
                    background: transparent;
                    padding: 6px 14px;
                    font-weight: 600;
                    font-size: 13px;
                    color: {Tokens.TEXT_DIM};
                    border-radius: 6px;
                }}
                PushButton:hover {{
                    background: {Tokens.BG_HOVER};
                    color: {Tokens.TEXT_MAIN};
                }}
                PushButton:checked {{
                    background: {Tokens.PRIMARY};
                    color: white;
                }}
            """)
            btn.clicked.connect(lambda checked, i=idx: self._switch_page(i))
            self._nav_btns[key] = btn
            nav_lyt.addWidget(btn)

        nav_lyt.addStretch()

        # 语言切换
        self._lang_btn = PushButton("EN")
        self._lang_btn.setFixedSize(40, 28)
        self._lang_btn.setStyleSheet(f"""
            PushButton {{
                border: 1px solid {Tokens.BORDER};
                background: transparent;
                font-size: 11px;
                border-radius: 6px;
                padding: 2px 6px;
                color: {Tokens.TEXT_DIM};
            }}
            PushButton:hover {{
                border-color: {Tokens.PRIMARY};
                color: {Tokens.PRIMARY};
            }}
        """)
        self._lang_btn.clicked.connect(self._toggle_lang)
        nav_lyt.addWidget(self._lang_btn)

        # 状态指示灯
        self._pulse = PulseIndicator()
        self._pulse.start()
        nav_lyt.addWidget(self._pulse)

        main_layout.addWidget(nav)

        # ── 页面容器 ──
        self._stack = QStackedWidget()
        self._stack.setStyleSheet(f"background: {Tokens.BG_MAIN};")

        self._connection_page = ConnectionPage(self.api, self.t)
        self._settings_page = SettingsPage(self.api, self.t)
        self._about_page = AboutPage(self.api, self.t)

        self._stack.addWidget(self._connection_page)
        self._stack.addWidget(self._settings_page)
        self._stack.addWidget(self._about_page)

        main_layout.addWidget(self._stack)

        # 默认选中连接页
        self._nav_btns["connection"].setChecked(True)

        # ── 状态栏 ──
        self._status_bar = QStatusBar()
        self._status_bar.setStyleSheet(f"""
            QStatusBar {{
                background: {Tokens.BG_SURFACE};
                border-top: 1px solid {Tokens.BORDER};
                padding: 2px 12px;
                font-size: 11px;
                color: {Tokens.TEXT_MUTED};
            }}
        """)
        self._status_label = QLabel("RVC Studio vC0.01")
        self._status_label.setStyleSheet(f"color:{Tokens.TEXT_MUTED};")
        self._status_bar.addPermanentWidget(self._status_label)
        self.setStatusBar(self._status_bar)

    def _setup_tray(self):
        """设置系统托盘"""
        self._tray = QSystemTrayIcon(self)
        self._tray.setIcon(
            self.style().standardIcon(QStyle.StandardPixmap.SP_MediaVolume)
        )
        self._tray.setToolTip("RVC Studio")

        menu = QMenu()
        show_action = menu.addAction("显示主窗口")
        show_action.triggered.connect(self._show_from_tray)
        menu.addSeparator()
        quit_action = menu.addAction("退出")
        quit_action.triggered.connect(self._quit_app)
        self._tray.setContextMenu(menu)

        self._tray.activated.connect(self._on_tray_activated)
        self._tray.show()

    def _setup_shortcuts(self):
        self._shortcut_esc = QAction(self)
        self._shortcut_esc.setShortcut("Esc")
        self._shortcut_esc.triggered.connect(self.close)
        self.addAction(self._shortcut_esc)

    def _switch_page(self, index):
        self._stack.setCurrentIndex(index)
        for k, btn in self._nav_btns.items():
            btn.setChecked(False)
        keys = list(self._nav_btns.keys())
        if index < len(keys):
            self._nav_btns[keys[index]].setChecked(True)

        # 切换页面时刷新内容
        page = self._stack.widget(index)
        if hasattr(page, 'refresh'):
            page.refresh()
        if hasattr(page, 'refresh_models'):
            page.refresh_models()
        if hasattr(page, 'refresh_songs'):
            page.refresh_songs()

    def _toggle_lang(self):
        current = self.t.current_lang
        new_lang = "en" if current == "zh" else "zh"
        self.t.set_lang(new_lang)
        self._lang_btn.setText("EN" if new_lang == "en" else "ZH")

    def _start_polling(self):
        self._poller = StatusPoller(self.api, interval=10000)
        self._poller.status_update.connect(self._on_poll_status)
        self._poller.error_occurred.connect(self._on_poll_error)
        self._poller.start()

    def _on_poll_status(self, data):
        rvc_ready = data.get("rvc_ready", False)
        models = data.get("models", [])
        if rvc_ready and models:
            self._pulse.set_color(Tokens.SUCCESS)
            self._status_label.setText(f"RVC Studio vC0.01  |  模型: {models[0]}")
        elif rvc_ready:
            self._pulse.set_color(Tokens.WARNING)
            self._status_label.setText("RVC Studio vC0.01  |  无模型加载")
        else:
            self._pulse.set_color(Tokens.WARNING)
            self._status_label.setText("RVC Studio vC0.01  |  引擎初始化中...")

    def _on_poll_error(self, err):
        self._pulse.set_color(Tokens.ERROR)
        self._status_label.setText("离线")

    def _on_tray_activated(self, reason):
        if reason == QSystemTrayIcon.DoubleClick:
            self._show_from_tray()

    def _show_from_tray(self):
        self.show()
        self.raise_()
        self.activateWindow()

    def _clean_and_quit(self):
        """统一退出清理：poller + pages + tray → quit"""
        if self._poller:
            self._poller.stop()
        self._connection_page.cleanup()
        self._settings_page.cleanup()
        self._about_page.cleanup()
        self._tray.hide()
        QApplication.quit()

    def _quit_app(self):
        """从托盘菜单触发退出"""
        self._clean_and_quit()

    def closeEvent(self, event):
        """关闭行为：最小化到托盘 或 直接退出"""
        if self._tray_behavior == "minimize" and self._tray.isVisible():
            event.ignore()
            self.hide()
            self._tray.showMessage(
                "RVC Studio",
                "程序已最小化到系统托盘，双击托盘图标可恢复窗口。",
                QSystemTrayIcon.Information,
                2000
            )
        else:
            event.accept()
            self._clean_and_quit()


# ═══════════════════ 启动屏 ═══════════════════
class SplashScreen(QWidget):
    """启动屏：Logo + 渐入动画 + 脉动进度条 + 状态文字"""
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Dialog
        )
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(480, 260)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            (screen.width() - self.width()) // 2,
            (screen.height() - self.height()) // 2,
        )
        container = QFrame(self)
        container.setGeometry(0, 0, 480, 260)
        container.setStyleSheet(f"""
            QFrame {{
                background: {Tokens.BG_SURFACE};
                border: 1px solid {Tokens.BORDER};
                border-radius: 12px;
            }}
        """)
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(40)
        shadow.setOffset(0, 6)
        shadow.setColor(QColor(0, 0, 0, 80))
        container.setGraphicsEffect(shadow)

        layout = QVBoxLayout(container)
        layout.setContentsMargins(36, 32, 36, 24)
        layout.setSpacing(10)

        title = QLabel("RVC Studio")
        title.setStyleSheet(f"font-size:26px;font-weight:800;color:{Tokens.PRIMARY};")
        title.setAlignment(Qt.AlignCenter)
        subtitle = QLabel("兼容适配器 — B 端")
        subtitle.setStyleSheet(f"font-size:13px;color:{Tokens.TEXT_DIM};")
        subtitle.setAlignment(Qt.AlignCenter)
        layout.addWidget(title)
        layout.addWidget(subtitle)
        layout.addSpacing(14)

        self._progress = QProgressBar()
        self._progress.setFixedHeight(8)
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setTextVisible(False)
        self._progress.setStyleSheet(f"""
            QProgressBar {{
                background: {Tokens.BG_MAIN};
                border: none;
                border-radius: 4px;
            }}
            QProgressBar::chunk {{
                background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 {Tokens.PRIMARY}, stop:0.5 {Tokens.PRIMARY_LIGHT}, stop:1 {Tokens.PRIMARY});
                border-radius: 4px;
            }}
        """)
        layout.addWidget(self._progress)

        self._msg_label = QLabel("正在初始化...")
        self._msg_label.setStyleSheet(f"font-size:12px;color:{Tokens.TEXT_MUTED};")
        self._msg_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(self._msg_label)

        layout.addStretch()

        version_label = QLabel("vC0.01  ·  N 卡专用")
        version_label.setStyleSheet(f"font-size:10px;color:{Tokens.TEXT_MUTED};")
        version_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(version_label)

        # ── 渐入动画 ──
        self._anim = QPropertyAnimation(self, b"windowOpacity")
        self._anim.setDuration(400)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)

        # ── 进度条脉动定时器 ──
        self._pulse_timer = QTimer(self)
        self._pulse_timer.setInterval(60)
        self._pulse_phase = 0
        self._pulse_timer.timeout.connect(self._pulse_tick)

    def _pulse_tick(self):
        """给未完成的进度条添加微小的呼吸脉动"""
        self._pulse_phase = (self._pulse_phase + 1) % 360
        # 仅做视觉反馈，不改变实际值

    def showEvent(self, event):
        super().showEvent(event)
        self._anim.start()
        self._pulse_timer.start()

    def set_progress(self, pct: int, msg: str = ""):
        self._progress.setValue(pct)
        if msg:
            self._msg_label.setText(msg)
        QApplication.processEvents()

    def closeEvent(self, event):
        self._pulse_timer.stop()
        super().closeEvent(event)


# ═══════════════════ 欢迎信 ═══════════════════
_WELCOME_KEY = "welcome_shown_v2"

_WELCOME_MESSAGE = """\
<h2 style="color:#3b82f6;">致使用者的一封信</h2>

<p>感谢您使用 <b>RVC Studio 兼容适配器</b>（B 端）。</p>
<p>当前版本 <b>C0.01</b> 为测试版本，部分功能不够完善和 bug 请您谅解。</p>

<br>
<h3 style="color:#1e293b;">这个我能用来干什么？</h3>
<p>RVC Studio 是用于适配 <b>RVC 整合包</b>（花儿不哭大佬制作）和 <b>NEKO 插件</b>（A 端）连接以及处理混音的 B 端程序。</p>

<br>
<h3 style="color:#1e293b;">当前版本注意事项</h3>
<ol style="line-height:1.8;">
    <li>仅兼容 <b style="color:#dc2626;">N 卡 GPU</b>（NVIDIA），不支持 A 卡 / I 卡</li>
    <li><b>训练模型</b>请在 RVC 整合包内训练，当前适配器暂不支持此功能</li>
    <li>如遇问题，请查看调试控制台日志或联系开发者</li>
</ol>

<br>
<p style="color:#94a3b8;font-size:12px;">勾选「不再显示」后，此信将在后续启动时跳过。</p>"""


class WelcomeDialog(QDialog):
    """首次启动时显示的欢迎对话框"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("欢迎使用 RVC Studio")
        self.setFixedSize(540, 440)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowContextHelpButtonHint)
        screen = QApplication.primaryScreen().availableGeometry()
        self.move(
            (screen.width() - self.width()) // 2,
            (screen.height() - self.height()) // 2,
        )
        self.setStyleSheet(f"""
            QDialog {{
                background: {Tokens.BG_SURFACE};
                border: 1px solid {Tokens.BORDER};
                border-radius: 12px;
            }}
        """)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(12)

        # 内容
        content = QLabel(_WELCOME_MESSAGE)
        content.setWordWrap(True)
        content.setTextFormat(Qt.RichText)
        content.setStyleSheet(f"color:{Tokens.TEXT_MAIN};font-size:13px;")
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(content)
        scroll.setStyleSheet(f"""
            QScrollArea {{
                border: none;
                background: transparent;
            }}
            QScrollArea > QWidget > QWidget {{
                background: transparent;
            }}
        """)
        layout.addWidget(scroll)

        # 底部：不再显示 + 确定
        bottom = QHBoxLayout()
        self._dont_show = QCheckBox("不再显示")
        self._dont_show.setStyleSheet(f"color:{Tokens.TEXT_MUTED};font-size:12px;")
        bottom.addWidget(self._dont_show)
        bottom.addStretch()
        btn = PrimaryPushButton("知道了")
        btn.setFixedWidth(100)
        btn.clicked.connect(self.accept)
        bottom.addWidget(btn)
        layout.addLayout(bottom)

    def accept(self):
        if self._dont_show.isChecked():
            save_gui_settings({_WELCOME_KEY: True})
        super().accept()


def show_welcome_if_needed(parent=None) -> bool:
    """首次启动显示欢迎信，返回 True 表示显示了"""
    if load_gui_settings().get(_WELCOME_KEY, False):
        return False
    dlg = WelcomeDialog(parent)
    dlg.exec()
    return True
_debug_queue = Queue()
_debug_console = None


class DebugConsole(QDialog):
    """调试命令窗口"""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("RVC Studio — 调试控制台")
        self.resize(760, 420)
        self.setMinimumSize(500, 250)
        self.setAttribute(Qt.WA_DeleteOnClose, False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        header = QHBoxLayout()
        title_lbl = QLabel("  Debug Console")
        title_lbl.setStyleSheet("font-weight:700; font-size:13px; color:#cdd6f4;")
        self._auto_scroll_cb = QCheckBox("自动滚动")
        self._auto_scroll_cb.setChecked(True)
        self._auto_scroll_cb.setStyleSheet("color:#a6adc8;")
        header.addWidget(title_lbl)
        header.addStretch()
        header.addWidget(self._auto_scroll_cb)
        layout.addLayout(header)

        self._text = QTextEdit()
        self._text.setReadOnly(True)
        self._text.setFont(QFont("Consolas", 10))
        self._text.setStyleSheet("""
            QTextEdit {
                background: #1e1e2e;
                color: #cdd6f4;
                border: 1px solid #313244;
                border-radius: 6px;
                padding: 6px 8px;
                selection-background: #45475a;
            }
        """)
        layout.addWidget(self._text)

        btn_layout = QHBoxLayout()
        clear_btn = QPushButton("清空")
        clear_btn.clicked.connect(self._text.clear)
        hide_btn = QPushButton("隐藏")
        hide_btn.clicked.connect(self.hide)
        btn_layout.addStretch()
        btn_layout.addWidget(clear_btn)
        btn_layout.addWidget(hide_btn)
        layout.addLayout(btn_layout)

        self._poll_timer = QTimer(self)
        self._poll_timer.timeout.connect(self._drain_queue)
        self._poll_timer.start(200)

        self._append_raw("═" * 48)
        self._append_raw("  RVC Studio Debug Console")
        self._append_raw(f"  启动时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        self._append_raw(f"  Python:    {sys.version}")
        self._append_raw(f"  工作目录:  {os.getcwd()}")
        self._append_raw("═" * 48)

    def _drain_queue(self):
        try:
            while True:
                line = _debug_queue.get_nowait()
                self._append_raw(line)
        except Empty:
            pass

    def _append_raw(self, text: str):
        self._text.append(text)
        if self._auto_scroll_cb.isChecked():
            sb = self._text.verticalScrollBar()
            sb.setValue(sb.maximum())

    def closeEvent(self, event):
        event.ignore()
        self.hide()


def _debug_write(line: str):
    print(line, flush=True)
    _debug_queue.put(line)


def show_debug_console():
    global _debug_console
    if _debug_console is None:
        _debug_console = DebugConsole()
    _debug_console.show()
    _debug_console.raise_()
    _debug_console.activateWindow()


# ═══════════════════ 设置持久化 ═══════════════════
_GUI_SETTINGS_PATH = Path(__file__).parent / "gui_settings.json"


def load_gui_settings() -> dict:
    try:
        if _GUI_SETTINGS_PATH.exists():
            with open(_GUI_SETTINGS_PATH, "r", encoding="utf-8") as f:
                d = json.load(f)
            if isinstance(d, dict):
                return d
    except Exception:
        pass
    return {}


def save_gui_settings(d: dict):
    """合并写入：读取现有设置，更新传入的 key，写回"""
    current = load_gui_settings()
    current.update(d)
    with open(_GUI_SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(current, f, indent=2, ensure_ascii=False)


# ═══════════════════ 启动工具函数 ═══════════════════
def _start_api_server(host: str, port: int, rvc_root: str,
                      api_key: str = "", ssl_cert: str = "",
                      ssl_key: str = "") -> subprocess.Popen:
    server_script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                  "rvc_studio_server.py")
    env = os.environ.copy()
    env["RVC_ROOT"] = rvc_root
    if api_key:
        env["RVC_STUDIO_API_KEY"] = api_key

    cmd = [
        sys.executable, "-u", server_script,
        "--no-gui",
        "--host", host,
        "--port", str(port),
        "--rvc-root", rvc_root,
    ]
    if api_key:
        cmd += ["--api-key", api_key]
    if ssl_cert and ssl_key:
        cmd += ["--ssl-cert", ssl_cert, "--ssl-key", ssl_key]

    _debug_write(f"[CMD] {' '.join(cmd)}")

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1, env=env)

    def _reader():
        try:
            for line in proc.stdout:
                stripped = line.rstrip("\n\r")
                if stripped:
                    _debug_write(f"[API] {stripped}")
        except Exception:
            pass
        finally:
            try:
                proc.stdout.close()
            except Exception:
                pass

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    return proc


def _kill_old_port(port: int):
    if sys.platform != "win32":
        return
    try:
        import subprocess as _sp
        result = _sp.run(["netstat", "-ano"], capture_output=True, text=True, timeout=5)
        for line in result.stdout.splitlines():
            if f":{port}" in line and "LISTENING" in line:
                parts = line.strip().split()
                pid = int(parts[-1])
                _sp.run(["taskkill", "/F", "/PID", str(pid)],
                        capture_output=True, timeout=5)
                _debug_write(f"[端口] 已终止占用端口 {port} 的进程 PID={pid}")
                time.sleep(0.5)
    except Exception as e:
        _debug_write(f"[端口] 检查端口时出错: {e}")


def _wait_api_ready(host: str, port: int, timeout_sec: int = 300,
                    splash: "SplashScreen | None" = None) -> bool:
    """轮询 API 健康检查，返回是否就绪（默认 5 分钟，首次加载 PyTorch 可能很慢）"""
    scheme = "https" if os.environ.get("RVC_STUDIO_USE_HTTPS") == "1" else "http"
    url = f"{scheme}://{host}:{port}/api/health"
    _debug_write(f"[等待] 正在轮询 {url}（最长 {timeout_sec}s）...")
    for i in range(timeout_sec):
        try:
            req = urllib.request.Request(url, method="GET")
            resp = urllib.request.urlopen(req, timeout=2)
            if resp.status == 200:
                _debug_write(f"[ OK ] API 健康检查通过 ({i + 1}s)")
                if splash:
                    splash.set_progress(90, "API 服务已就绪")
                return True
        except Exception:
            pass
        if splash:
            pct = 10 + int(min(i, timeout_sec - 1) / max(timeout_sec - 1, 1) * 75)
            splash.set_progress(pct, f"等待 API 就绪 ({i + 1}s)...")
        if (i + 1) % 10 == 0:
            _debug_write(f"[等待] 仍在等待 API ({i + 1}s/{timeout_sec}s)...")
        time.sleep(1)
    _debug_write(f"[错误] API 超时，{timeout_sec}s 内未能就绪")
    return False


def _install_global_opener(api_key: str = "", allow_self_signed: bool = False):
    handlers = []
    if allow_self_signed:
        import ssl as _ssl
        handlers.append(urllib.request.HTTPSHandler(
            context=_ssl._create_unverified_context()))
    opener = urllib.request.build_opener(*handlers)
    if api_key:
        opener.addheaders = list(opener.addheaders) + [("X-api-key", api_key)]
    urllib.request.install_opener(opener)


# ═══════════════════ 启动入口 ═══════════════════
def run_gui(api_host="127.0.0.1", api_port=19877, api_key=None, use_https=False,
            start_server: bool = True) -> int:
    if api_key is None:
        api_key = os.environ.get("RVC_STUDIO_API_KEY", "")
    api_key = (api_key or "").strip()
    if api_key or use_https:
        _install_global_opener(api_key, allow_self_signed=use_https)

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setFont(QFont("Segoe UI", 10))
    app.setQuitOnLastWindowClosed(False)  # 托盘模式下不退出

    # 自动检测 RVC_ROOT
    rvc_root = os.environ.get("RVC_ROOT", "")
    if not rvc_root:
        rvc_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # 检查是否已保存 RVC 根路径
    saved = load_gui_settings()
    if saved.get("rvc_root"):
        rvc_root = saved["rvc_root"]

    server_proc: subprocess.Popen | None = None

    # ── 显示调试控制台 ──
    show_debug_console()

    if start_server:
        _debug_write("")
        _debug_write("═══ 启动 RVC Studio (本地模式) ═══")
        _debug_write(f"  API 地址:   {api_host}:{api_port}")
        _debug_write(f"  RVC_ROOT:   {rvc_root}")
        _debug_write(f"  Python:     {sys.executable}")
        _debug_write(f"  使用 HTTPS: {use_https}")
        _debug_write("")

        splash = SplashScreen()
        splash.show()
        app.processEvents()

        _debug_write("[步骤1] 检查端口占用...")
        splash.set_progress(5, "正在检查端口...")
        _kill_old_port(api_port)

        _debug_write("[步骤2] 启动 API 子进程...")
        splash.set_progress(10, "正在启动 API 服务...")
        app.processEvents()

        try:
            server_proc = _start_api_server(api_host, api_port, rvc_root,
                                            api_key=api_key)
            _debug_write(f"[步骤2] API 子进程已启动 PID={server_proc.pid}")
        except Exception as e:
            _debug_write(f"[错误] 无法启动 API 服务: {e}")
            splash.close()
            from qfluentwidgets import MessageBox as _Mb
            _Mb("启动失败", f"无法启动 API 服务:\n{e}", None).exec()
            return 1

        _debug_write("[步骤3] 等待 API 初始化 RVC 引擎...")
        splash.set_progress(15, "正在初始化 RVC 引擎...")
        app.processEvents()

        api_ready = _wait_api_ready(api_host, api_port, timeout_sec=300, splash=splash)

        if not api_ready:
            _debug_write("[错误] API 启动超时，请检查上方日志")
            splash.set_progress(100, "API 启动超时，请检查端口或日志")
            time.sleep(1.5)
            splash.close()
            if server_proc:
                server_proc.terminate()
            from qfluentwidgets import MessageBox as _Mb
            _Mb("启动超时",
                f"API 服务未能在 300 秒内就绪。\n请确认端口 {api_port} 未被占用，或查看调试控制台日志。",
                None).exec()
            return 1

        _debug_write("[步骤4] 加载主窗口界面...")
        splash.set_progress(95, "正在加载界面...")
        app.processEvents()

    # ── 创建主窗口 ──
    window = RvcStudioMainWindow(api_host, api_port, api_key=api_key,
                                  use_https=use_https)

    # 传递 RVC 根路径到设置页
    window._settings_page.set_root_path(rvc_root)
    window._settings_page.refresh_models()
    window._settings_page.refresh_songs()

    # ── 退出清理 ──
    if server_proc is not None:
        def _cleanup_server():
            _debug_write("[退出] 正在终止 API 子进程...")
            if server_proc.poll() is None:
                server_proc.terminate()
                try:
                    server_proc.wait(timeout=5)
                    _debug_write("[退出] API 子进程已终止")
                except subprocess.TimeoutExpired:
                    server_proc.kill()
                    _debug_write("[退出] API 子进程已强制终止")
        app.aboutToQuit.connect(_cleanup_server)
        _orig_close = window.closeEvent
        def _close_with_cleanup(event):
            _orig_close(event)
            if event.isAccepted():
                _cleanup_server()
        window.closeEvent = _close_with_cleanup

    if start_server:
        _debug_write("[完成] 启动流程完成，显示主窗口")
        time.sleep(0.2)
        splash.close()
    window.show()

    # 首次启动显示欢迎信
    show_welcome_if_needed(window)

    return app.exec()


def main():
    saved = load_gui_settings()
    env_https = os.environ.get("RVC_STUDIO_USE_HTTPS", "").strip().lower() in \
                ("1", "true", "yes")
    host = saved.get("api_host") or "127.0.0.1"
    port = int(saved.get("api_port") or 19877)
    api_key = saved.get("api_key") if saved.get("api_key") is not None else None
    use_https = bool(saved.get("use_https", env_https))
    start_server = (host in ("127.0.0.1", "localhost", "0.0.0.0"))
    return run_gui(host, port, api_key=api_key, use_https=use_https,
                   start_server=start_server)


if __name__ == "__main__":
    sys.exit(main())
