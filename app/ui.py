"""One-screen UI: webcam left, red-to-green behavioral-signal meter right."""
import math
import time

from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import (QHBoxLayout, QLabel, QMainWindow, QPushButton,
                               QVBoxLayout, QWidget)

from . import models as models_mod
from .audio import AudioWorker
from .config import CFG
from .engine import Engine
from .video import VideoWorker

TITLE = "HOW GOOD ARE YOU AT LYING?"
GREEN, AMBER, RED = (46, 204, 113), (241, 196, 15), (231, 76, 60)


def _lerp(a, b, f):
    return tuple(int(a[i] + (b[i] - a[i]) * f) for i in range(3))


def gauge_color(frac):
    return QColor(*(_lerp(GREEN, AMBER, frac * 2) if frac < 0.5
                    else _lerp(AMBER, RED, (frac - 0.5) * 2)))


class Bus(QObject):
    error = Signal(str)


class LoaderThread(QThread):
    done = Signal(object)
    failed = Signal(str)

    def run(self):
        try:
            self.done.emit(models_mod.load_all(log=lambda s: None))
        except Exception as exc:
            self.failed.emit(str(exc))


class VideoWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.img = None
        self.recording = False
        self.placeholder = "Camera is off.\nPress START ANALYSIS."
        self.setMinimumSize(480, 320)

    def set_frame(self, img):
        self.img = img
        self.update()

    def clear(self, text=None):
        self.img = None
        if text:
            self.placeholder = text
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.fillRect(self.rect(), QColor(8, 11, 15))
        if self.img is not None:
            sc = self.img.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
            x, y = (self.width() - sc.width()) // 2, (self.height() - sc.height()) // 2
            p.drawImage(x, y, sc)
        else:
            p.setPen(QColor(120, 130, 145))
            p.setFont(QFont("Segoe UI", 14))
            p.drawText(self.rect(), Qt.AlignCenter, self.placeholder)
        if self.recording:
            on = int(time.time() * 1.6) % 2 == 0
            p.setBrush(QColor(231, 76, 60) if on else QColor(110, 40, 35))
            p.setPen(Qt.NoPen)
            p.drawEllipse(QPointF(30, 30), 8, 8)
            p.setPen(QColor(240, 240, 240))
            p.setFont(QFont("Segoe UI", 11, QFont.Bold))
            p.drawText(46, 36, "REC - ANALYZING")


class MeterWidget(QWidget):
    def __init__(self):
        super().__init__()
        self.target = None
        self.shown = 0.0
        self.caption = "BEHAVIORAL SIGNAL ACTIVITY INDEX"
        self.setMinimumSize(380, 300)
        t = QTimer(self)
        t.timeout.connect(self._animate)
        t.start(16)

    def set_value(self, v, caption):
        self.target, self.caption = v, caption

    def _animate(self):
        if self.target is not None:
            self.shown += (self.target - self.shown) * 0.12
        elif abs(self.shown) > 0.1:
            self.shown *= 0.9
        self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        w, h = self.width(), self.height()
        r = min(w * 0.45, h * 0.58)
        cx, cy = w / 2, h * 0.64
        pw = r * 0.17
        rect = QRectF(cx - r + pw / 2, cy - r + pw / 2, 2 * r - pw, 2 * r - pw)
        active = self.target is not None
        steps, step = 60, 3.0
        for i in range(steps):
            col = gauge_color((i + 0.5) / steps) if active else QColor(48, 56, 68)
            p.setPen(QPen(col, pw, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(rect, int((180 - (i + 1) * step) * 16), int(step * 16) + 6)
        p.setPen(QColor(130, 140, 155))
        p.setFont(QFont("Segoe UI", 9))
        p.drawText(QRectF(cx - r, cy + 4, pw * 2, 18), Qt.AlignLeft, "0 - LOW")
        p.drawText(QRectF(cx + r - pw * 2.6, cy + 4, pw * 2.6, 18), Qt.AlignRight, "100 - HIGH")
        if active:
            a = math.radians(180 - self.shown / 100 * 180)
            tip = QPointF(cx + (r - pw * 1.1) * math.cos(a), cy - (r - pw * 1.1) * math.sin(a))
            p.setPen(QPen(QColor(245, 245, 245), 4, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(QPointF(cx, cy), tip)
            p.setBrush(QColor(245, 245, 245))
            p.drawEllipse(QPointF(cx, cy), 9, 9)
        px = int(min(r * 0.5, h * 0.2))
        p.setFont(QFont("Bahnschrift", 10, QFont.Bold))
        f = p.font()
        f.setPixelSize(px)
        p.setFont(f)
        p.setPen(gauge_color(self.shown / 100) if active else QColor(110, 120, 135))
        p.drawText(QRectF(0, cy + 14, w, px * 1.3), Qt.AlignCenter,
                   f"{round(self.shown)}" if active else "--")
        p.setPen(QColor(150, 160, 175))
        p.setFont(QFont("Segoe UI", 9, QFont.Bold))
        p.drawText(QRectF(0, h - 26, w, 20), Qt.AlignCenter, self.caption)


STYLE = """
QMainWindow, QWidget#root { background: #0b0f14; }
QLabel { color: #d7dde6; }
QLabel#title { color: #f2f5f9; font: 700 28px 'Bahnschrift','Segoe UI'; letter-spacing: 3px; }
QLabel#interp { font: 600 16px 'Segoe UI'; color: #f2f5f9; }
QLabel#small { font: 12px 'Segoe UI'; color: #8d99ab; }
QPushButton { font: 700 15px 'Segoe UI'; padding: 14px 22px; border-radius: 8px; border: 0; color: white; }
QPushButton#start { background: #1f9d55; } QPushButton#start:hover { background: #27b866; }
QPushButton#stop { background: #c0392b; } QPushButton#stop:hover { background: #d9473a; }
QPushButton:disabled { background: #232b36; color: #667283; }
"""


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(TITLE)
        self.resize(1280, 720)
        self.setStyleSheet(STYLE)
        self.engine = Engine(CFG["calibration_seconds"])
        self.models = None
        self.video = None
        self.audio = None
        self.bus = Bus()
        self.bus.error.connect(self._on_error)

        root = QWidget()
        root.setObjectName("root")
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(24, 16, 24, 12)
        title = QLabel(TITLE)
        title.setObjectName("title")
        outer.addWidget(title)

        row = QHBoxLayout()
        row.setSpacing(24)
        self.videow = VideoWidget()
        row.addWidget(self.videow, 3)
        right = QVBoxLayout()
        self.meter = MeterWidget()
        right.addWidget(self.meter, 1)
        self.interp = QLabel("Loading pretrained models...")
        self.interp.setObjectName("interp")
        self.interp.setWordWrap(True)
        self.interp.setMinimumHeight(60)
        right.addWidget(self.interp)
        self.status = QLabel("")
        self.status.setObjectName("small")
        self.status.setTextFormat(Qt.RichText)
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        btns = QHBoxLayout()
        self.b_start = QPushButton("START ANALYSIS")
        self.b_start.setObjectName("start")
        self.b_stop = QPushButton("STOP")
        self.b_stop.setObjectName("stop")
        btns.addWidget(self.b_start, 2)
        btns.addWidget(self.b_stop, 1)
        right.addLayout(btns)
        row.addLayout(right, 2)
        outer.addLayout(row, 1)
        foot = QLabel("Measures behavioral signals (face, voice, body) relative to your own baseline. "
                      "It does not detect lies - a high reading is not evidence of deception. "
                      "Everything runs locally; nothing is recorded or uploaded.")
        foot.setObjectName("small")
        foot.setWordWrap(True)
        outer.addWidget(foot)

        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(False)
        self.b_start.clicked.connect(self.start_analysis)
        self.b_stop.clicked.connect(self.stop_analysis)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self._refresh)
        self.timer.start(500)

        self.loader = LoaderThread()
        self.loader.done.connect(self._models_ready)
        self.loader.failed.connect(lambda m: self.interp.setText(f"Setup problem: {m}"))
        self.loader.start()

    # ----------------------------------------------------------------- setup
    def _models_ready(self, models):
        self.models = models
        self.b_start.setEnabled(True)
        self.interp.setText(self.engine_text())
        if CFG["preview_on_launch"]:
            self._ensure_video()

    def engine_text(self):
        return self.engine.snapshot()["text"]

    def _ensure_video(self):
        if self.video is not None and not self.video.isRunning():
            self.video = None
        if self.video is None:
            self.video = VideoWorker(self.engine, self.models)
            self.video.frame_ready.connect(self.videow.set_frame)
            self.video.error.connect(self._on_error)
            self.video.start()

    def _on_error(self, msg):
        self.status.setText(f"<span style='color:#e8a33d'>{msg}</span>")
        if "webcam" in msg.lower() or "face tracking" in msg.lower():
            self.videow.clear(msg)
            self.engine.set_available(face=False, body=False)

    # --------------------------------------------------------------- controls
    def start_analysis(self):
        if self.models is None:
            return
        self.engine.start(time.monotonic())
        have_voice = True
        try:
            import sounddevice  # noqa: F401
        except Exception:
            have_voice = False
            self.engine.set_available(voice=False)
            self._on_error("sounddevice is not installed - voice analysis is off.")
        self._ensure_video()
        if have_voice:
            self.audio = AudioWorker(self.engine, self.models, self.bus.error.emit)
            self.audio.start()
        self.videow.recording = True
        self.b_start.setEnabled(False)
        self.b_stop.setEnabled(True)

    def stop_analysis(self):
        self._shutdown_workers(keep_preview=CFG["preview_on_launch"])
        self.engine.stop()
        self.videow.recording = False
        self.b_start.setEnabled(self.models is not None)
        self.b_stop.setEnabled(False)
        self.videow.update()
        self.meter.set_value(None, "BEHAVIORAL SIGNAL ACTIVITY INDEX")
        self.interp.setText(self.engine_text())
        self.status.setText("")

    def _shutdown_workers(self, keep_preview=False):
        if self.audio:
            self.audio.stop()
            self.audio = None
        if self.video and not keep_preview:
            self.video.stop()
            self.video = None
            self.videow.clear("Camera is off.\nPress START ANALYSIS.")

    def closeEvent(self, e):
        self._shutdown_workers()
        e.accept()

    # ---------------------------------------------------------------- refresh
    def _refresh(self):
        if not self.engine.running:
            return
        self.engine.tick(time.monotonic())
        s = self.engine.snapshot()
        cap = {"calibrating": f"CALIBRATING  {s['remaining']}s",
               "insufficient": "INCONCLUSIVE - INSUFFICIENT DATA"}.get(
            s["state"], "BEHAVIORAL SIGNAL ACTIVITY INDEX (0-100)")
        self.meter.set_value(s["index"] if s["state"] == "ok" else None, cap)
        self.interp.setText(s["text"])

        def dot(name, st, off=("-", "off")):
            good = st in ("tracking", "speech")
            col = "#2ecc71" if good else ("#59646f" if st in off else "#e8a33d")
            return f"<span style='color:{col}'>&#9679;</span> {name}: {st}"

        ch, meta = s["channels"], s["meta"]
        lines = [" &nbsp;&nbsp; ".join([dot("Face", ch["face"]), dot("Voice", ch["voice"]),
                                        dot("Body", ch["body"])])]
        if meta.get("emotion"):
            lines.append(f"Vocal emotion: {meta['emotion']}")
        lines += [f"<span style='color:#e8a33d'>{n}</span>" for n in s["notes"]]
        if self.models and self.models.notes:
            lines.append(self.models.notes[0])
        self.status.setText("<br>".join(lines))
