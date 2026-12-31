"""SIRAG Arabic OCR — Modern Arabic RTL Desktop Application (PySide6).

Harmonized with the official SIRAG Brand Kit (#062F28 Deep Emerald, #0B4D2C Forest Green,
#C08A14/#E7B94B Gold, #F8F5E9 Warm Parchment) featuring:
- Automatic hardware detection (CPU cores, free RAM, ONNX accelerator) with zero manual guesswork
- Master-Detail multi-file workflow: click any file in the queue to inspect its own outputs,
  extracted Arabic text preview (with search & zoom), and live color-coded operation log
- Clean zero-horizontal-scroll file cards with smart middle-elision and per-file live status badges
- Unified "الإعدادات" (Settings) dialog with QSettings persistence, model selector (v2 / v2-int8),
  Excel (.xlsx) table export, max-accuracy TTA mode, and smart-locked interdependent options
- Fixed quick image-to-text mode (including Ctrl+V clipboard paste) and full 7-model offline parity
"""

from __future__ import annotations

import contextlib
import html
import logging
import os
import shutil
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QPoint, QRect, QRectF, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QFontMetrics,
    QIcon,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
    QTextCharFormat,
    QTextCursor,
    QTextDocument,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGraphicsDropShadowEffect,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import (
    APP_NAME,
    APP_NAME_AR,
    DEVELOPER_NAME_AR,
    DEVELOPER_NAME_EN,
    GITHUB_PROFILE_URL,
    GITHUB_REPO_URL,
    HUGGINGFACE_URL,
    PORTFOLIO_URL,
    PROJECT_PAGE_URL,
    __version__,
)
from .book.arabic_post import clean_arabic_text
from .book.source import IMAGE_SUFFIXES, parse_page_range
from .bundled import available_reader_versions, bundled_inventory, bundled_model_dir
from .hardware import HardwareProfile, detect_hardware

SUPPORTED_SUFFIXES = {".pdf", *IMAGE_SUFFIXES}


class _UserCancelled(Exception):
    """Raised cleanly when the user requests cancellation."""


@dataclass
class EngineOptions:
    """Engine settings (initialized to best-quality defaults and persisted via QSettings)."""

    mode: str = "book"  # "book" | "image" | "lines"
    version: str = "v2"  # "v2" | "v2-int8" | ...
    perf_mode: str = "auto"  # "auto" | "eco" | "max" | "custom"
    workers: int = 4  # custom worker override (used when perf_mode == "custom")
    multi_file_mode: str = "separate"  # "separate" | "merged"
    hybrid_digital: bool = True
    preserve_layout: bool = True
    compress_images: bool = True
    force_searchable_pdf: bool = True
    page_breaks: bool = True
    english: bool = True
    xlsx: bool = True
    tta: bool = False
    crop: bool = True
    split: bool = True
    title: str = ""
    profile: str | None = None  # None | "strict" | "visual" | "reflow"

    def effective_workers(self, hw: HardwareProfile) -> int:
        return hw.resolve_workers(self.perf_mode, self.workers)


@dataclass
class FileJobState:
    """Per-file runtime state driving the queue row and the left Master-Detail results pane."""

    path: Path
    file_type: str  # "PDF" | "صورة"
    meta_text: str
    status: str = "pending"  # "pending" | "running" | "done" | "error" | "cancelled"
    status_text: str = "جاهز"
    progress_current: int = 0
    progress_total: int = 0
    out_dir: Path | None = None
    artifacts: dict[str, Path] = field(default_factory=dict)
    preview_text: str = ""
    logs: list[tuple[str, str, str]] = field(default_factory=list)  # (ts, level, msg)
    error_message: str = ""
    is_merged_result: bool = False
    merged_count: int = 1


@dataclass
class RunConfig:
    inputs: list[Path]
    mode: str  # "book" | "image" | "lines"
    multi_file_mode: str  # "separate" | "merged"
    output_dir: Path | None
    title: str | None
    pages_spec: str
    version: str
    workers: int
    page_breaks: bool
    preserve_layout: bool
    compress_images: bool
    force_searchable_pdf: bool
    hybrid_digital: bool
    diacritics_mode: str  # "preserve" | "strip"
    english: bool
    xlsx: bool
    tta: bool
    crop: bool
    split: bool
    profile: str | None = None


# ---------------------------------------------------------------- Settings Persistence (QSettings)


def _settings_store() -> QSettings:
    return QSettings("SIRAG", "SIRAG-Arabic-OCR")


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(val, (int, float)):
        return bool(val)
    return default


def load_saved_options(hw: HardwareProfile) -> tuple[EngineOptions, str]:
    """Load persisted EngineOptions + diacritics mode from QSettings with safe validation."""
    versions = available_reader_versions()
    opts = EngineOptions(
        version=versions[0],
        workers=hw.recommended_workers,
    )
    diacritics = "preserve"
    try:
        s = _settings_store()
        mode = str(s.value("engine/mode", opts.mode))
        if mode in ("book", "image", "lines"):
            opts.mode = mode
        ver = str(s.value("engine/version", opts.version))
        if ver in versions:
            opts.version = ver
        perf = str(s.value("engine/perf_mode", opts.perf_mode))
        if perf in ("auto", "eco", "max", "custom"):
            opts.perf_mode = perf
        try:
            w = int(s.value("engine/workers", hw.recommended_workers))
            opts.workers = max(1, min(hw.max_safe_workers, w))
        except Exception:
            opts.workers = hw.recommended_workers
        mfm = str(s.value("engine/multi_file_mode", opts.multi_file_mode))
        if mfm in ("separate", "merged"):
            opts.multi_file_mode = mfm
        opts.hybrid_digital = _as_bool(s.value("engine/hybrid_digital", opts.hybrid_digital), True)
        opts.preserve_layout = _as_bool(s.value("engine/preserve_layout", opts.preserve_layout), True)
        opts.compress_images = _as_bool(s.value("engine/compress_images", opts.compress_images), True)
        opts.force_searchable_pdf = _as_bool(
            s.value("engine/force_searchable_pdf", opts.force_searchable_pdf), True
        )
        opts.page_breaks = _as_bool(s.value("engine/page_breaks", opts.page_breaks), True)
        opts.english = _as_bool(s.value("engine/english", opts.english), True)
        opts.xlsx = _as_bool(s.value("engine/xlsx", opts.xlsx), True)
        opts.tta = _as_bool(s.value("engine/tta", opts.tta), False)
        prof = str(s.value("engine/profile", "") or "").strip()
        opts.profile = prof if prof in ("strict", "visual", "reflow", "academic") else None
        diac = str(s.value("ui/diacritics", "preserve"))
        if diac in ("preserve", "strip"):
            diacritics = diac
    except Exception:
        pass
    return opts, diacritics


def save_options(opts: EngineOptions, diacritics_mode: str) -> None:
    try:
        s = _settings_store()
        s.setValue("engine/mode", opts.mode)
        s.setValue("engine/version", opts.version)
        s.setValue("engine/perf_mode", opts.perf_mode)
        s.setValue("engine/workers", opts.workers)
        s.setValue("engine/multi_file_mode", opts.multi_file_mode)
        s.setValue("engine/hybrid_digital", opts.hybrid_digital)
        s.setValue("engine/preserve_layout", opts.preserve_layout)
        s.setValue("engine/compress_images", opts.compress_images)
        s.setValue("engine/force_searchable_pdf", opts.force_searchable_pdf)
        s.setValue("engine/page_breaks", opts.page_breaks)
        s.setValue("engine/english", opts.english)
        s.setValue("engine/xlsx", opts.xlsx)
        s.setValue("engine/tta", opts.tta)
        s.setValue("engine/profile", opts.profile or "")
        s.setValue("ui/diacritics", diacritics_mode)
        s.sync()
    except Exception:
        pass


# ---------------------------------------------------------------- Helpers & Vector Icons


def _format_size(num_bytes: int) -> str:
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.0f} KB"
    return f"{num_bytes / (1024 * 1024):.1f} MB"


def _describe_input_file(path: Path) -> tuple[str, str]:
    """Return ``(file_type_ar, meta_text)`` quickly without decoding full documents."""
    try:
        size_str = _format_size(path.stat().st_size)
    except OSError:
        size_str = ""
    if path.suffix.lower() == ".pdf":
        pages_str = ""
        try:
            import pypdfium2 as pdfium

            doc = pdfium.PdfDocument(str(path))
            try:
                n = len(doc)
            finally:
                doc.close()
            pages_str = f"{n} صفحة" if n != 1 else "صفحة واحدة"
        except Exception:
            pages_str = "PDF"
        meta = " • ".join(p for p in (pages_str, size_str) if p)
        return "PDF", meta
    dims_str = ""
    try:
        from PIL import Image

        with Image.open(path) as im:
            dims_str = f"{im.width}×{im.height} px"
    except Exception:
        dims_str = path.suffix.upper().lstrip(".")
    meta = " • ".join(p for p in (dims_str, size_str) if p)
    return "صورة", meta


_SVG_ICONS: dict[str, str] = {
    "upload": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        '<polyline points="17 8 12 3 7 8"/><line x1="12" y1="3" x2="12" y2="15"/></svg>'
    ),
    "file_plus": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="12" y1="18" x2="12" y2="12"/>'
        '<line x1="9" y1="15" x2="15" y2="15"/></svg>'
    ),
    "folder": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M22 19a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h5l2 3h9a2 2 0 0 1 2 2z"/></svg>'
    ),
    "trash": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<polyline points="3 6 5 6 21 6"/><path d="M19 6l-1 14a2 2 0 0 1-2 2H8a2 2 0 0 1-2-2L5 6"/>'
        '<path d="M10 11v6"/><path d="M14 11v6"/><path d="M9 6V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v2"/></svg>'
    ),
    "settings": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="3"/>'
        '<path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 '
        '1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 '
        '0 0 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 '
        '0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 '
        '1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 '
        '2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 '
        '0 0-1.51 1z"/></svg>'
    ),
    "play": (
        '<svg viewBox="0 0 24 24" fill="{c}" stroke="{c}" stroke-width="1.5" stroke-linejoin="round">'
        '<polygon points="6 4 20 12 6 20 6 4"/></svg>'
    ),
    "stop": (
        '<svg viewBox="0 0 24 24" fill="{c}" stroke="{c}" stroke-width="1.5" stroke-linejoin="round">'
        '<rect x="6" y="6" width="12" height="12" rx="2"/></svg>'
    ),
    "copy": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="9" y="9" width="13" height="13" rx="2"/>'
        '<path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>'
    ),
    "save": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z"/>'
        '<polyline points="17 21 17 13 7 13 7 21"/><polyline points="7 3 7 8 15 8"/></svg>'
    ),
    "doc": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/>'
        '<line x1="16" y1="17" x2="8" y2="17"/></svg>'
    ),
    "check_shield": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><polyline points="9 12 11 14 15 10"/></svg>'
    ),
    "open_ext": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M18 13v6a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h6"/>'
        '<polyline points="15 3 21 3 21 9"/><line x1="10" y1="14" x2="21" y2="3"/></svg>'
    ),
    "cpu": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
        '<line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/>'
        '<line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/>'
        '<line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/>'
        '<line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>'
    ),
    "search": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>'
    ),
    "info": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/>'
        '<line x1="12" y1="8" x2="12.01" y2="8"/></svg>'
    ),
    "globe": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/>'
        '<path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>'
    ),
}


def _svg_icon(name: str, color: str = "#0B4D2C", size: int = 18) -> QIcon:
    svg_str = _SVG_ICONS[name].format(c=color)
    renderer = QSvgRenderer(QByteArray(svg_str.encode("utf-8")))
    pix = QPixmap(size * 2, size * 2)
    pix.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pix)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    renderer.render(painter)
    painter.end()
    pix.setDevicePixelRatio(2.0)
    return QIcon(pix)


def _apply_shadow(widget: QWidget, blur: int = 16, y_off: int = 2, alpha: int = 22) -> None:
    eff = QGraphicsDropShadowEffect(widget)
    eff.setBlurRadius(blur)
    eff.setOffset(0, y_off)
    eff.setColor(QColor(6, 47, 40, alpha))
    widget.setGraphicsEffect(eff)


# ---------------------------------------------------------------- Modern Custom Controls


class ElidedLabel(QLabel):
    """Single-line label that cleanly middle-elides long file names so items never overflow."""

    def __init__(
        self,
        text: str = "",
        mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._full_text = text
        self._elide_mode = mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(40)
        self._update_elide()

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = text
        self._update_elide()

    def full_text(self) -> str:
        return self._full_text

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._update_elide()

    def _update_elide(self) -> None:
        avail = max(40, self.width() - 4)
        fm = QFontMetrics(self.font())
        elided = fm.elidedText(self._full_text, self._elide_mode, avail)
        super().setText(elided)


class ToggleSwitch(QAbstractButton):
    """Smooth modern pill toggle switch."""

    def __init__(self, checked: bool = True, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCheckable(True)
        self.setChecked(checked)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedSize(44, 24)

    def sizeHint(self) -> QSize:
        return QSize(44, 24)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        checked = self.isChecked()
        enabled = self.isEnabled()

        track_color = (
            QColor("#0B4D2C")
            if (checked and enabled)
            else QColor("#94A39B")
            if (checked and not enabled)
            else QColor("#D5D0C3")
            if enabled
            else QColor("#E5E1D8")
        )
        p.setPen(QPen(QColor("#C08A14"), 1.2) if (checked and enabled) else Qt.PenStyle.NoPen)
        p.setBrush(track_color)
        p.drawRoundedRect(QRectF(1, 1, self.width() - 2, self.height() - 2), 11, 11)

        knob_d = 18
        x = (self.width() - knob_d - 3) if checked else 3
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#FFFFFF"))
        p.drawEllipse(QRectF(x, 3, knob_d, knob_d))
        p.end()


class SegmentedControl(QFrame):
    """Modern pill segmented toggle control."""

    changed = Signal(str)

    def __init__(self, options: list[tuple[str, str]], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SegContainer")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 3, 3, 3)
        lay.setSpacing(3)

        self._buttons: list[tuple[str, QPushButton]] = []
        self._value = options[0][1] if options else ""

        for label, val in options:
            btn = QPushButton(label)
            btn.setObjectName("SegBtn")
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            btn.clicked.connect(lambda _c=False, v=val: self.set_value(v))
            lay.addWidget(btn)
            self._buttons.append((val, btn))

        self.set_value(self._value, emit=False)

    def value(self) -> str:
        return self._value

    def set_value(self, val: str, *, emit: bool = True) -> None:
        self._value = val
        for v, btn in self._buttons:
            btn.setChecked(v == val)
        if emit:
            self.changed.emit(val)

    def set_label(self, val: str, text: str) -> None:
        for v, btn in self._buttons:
            if v == val:
                btn.setText(text)
                break


class NumberStepper(QFrame):
    """Clean modern numeric stepper (- [ 4 ] +)."""

    value_changed = Signal(int)

    def __init__(self, value: int, minimum: int = 1, maximum: int = 8, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StepperBox")
        self._min = minimum
        self._max = maximum
        self._val = max(minimum, min(maximum, value))

        lay = QHBoxLayout(self)
        lay.setContentsMargins(3, 2, 3, 2)
        lay.setSpacing(6)

        self._btn_minus = QPushButton("−")
        self._btn_minus.setObjectName("StepBtn")
        self._btn_minus.setFixedSize(26, 26)
        self._btn_minus.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_minus.clicked.connect(lambda: self.set_value(self._val - 1))

        self._lbl = QLabel(str(self._val))
        self._lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._lbl.setFixedWidth(28)
        self._lbl.setStyleSheet("background: transparent; font-weight: 700; color: #062F28; font-size: 10.5pt;")

        self._btn_plus = QPushButton("+")
        self._btn_plus.setObjectName("StepBtn")
        self._btn_plus.setFixedSize(26, 26)
        self._btn_plus.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_plus.clicked.connect(lambda: self.set_value(self._val + 1))

        lay.addWidget(self._btn_minus)
        lay.addWidget(self._lbl)
        lay.addWidget(self._btn_plus)
        self._sync()

    def value(self) -> int:
        return self._val

    def set_value(self, v: int) -> None:
        nv = max(self._min, min(self._max, v))
        if nv != self._val:
            self._val = nv
            self._sync()
            self.value_changed.emit(nv)

    def _sync(self) -> None:
        self._lbl.setText(str(self._val))
        self._btn_minus.setEnabled(self._val > self._min)
        self._btn_plus.setEnabled(self._val < self._max)


class FileRowWidget(QFrame):
    """Clean, non-overflowing card for each queued file with type badge, elided name, live status, and remove."""

    remove_clicked = Signal(Path)

    _STATUS_STYLES: dict[str, str] = {
        "pending": "background-color: #F1EFE8; color: #4B5E55; border: 1px solid #DCD6C6;",
        "running": "background-color: #FEF6E0; color: #9A6B06; border: 1px solid #F0D38A;",
        "done": "background-color: #E5F4EC; color: #0B4D2C; border: 1px solid #B6DEC9;",
        "error": "background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FCA5A5;",
        "cancelled": "background-color: #F3F4F6; color: #6B7280; border: 1px solid #D1D5DB;",
    }

    def __init__(self, state: FileJobState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = state.path
        self.setObjectName("FileItemCard")
        self.setProperty("selected", False)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(60)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(9, 7, 9, 7)
        lay.setSpacing(8)

        # File type badge (PDF / IMG)
        is_pdf = state.file_type == "PDF"
        self.badge_type = QLabel("PDF" if is_pdf else "صورة")
        self.badge_type.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.badge_type.setFixedSize(36, 36)
        self.badge_type.setStyleSheet(
            (
                "background-color: #FDF2F2; color: #B91C1C; border: 1px solid #F8CACA;"
                if is_pdf
                else "background-color: #EDF5F0; color: #0B4D2C; border: 1px solid #C2DCD0;"
            )
            + " border-radius: 8px; font-weight: 700; font-size: 7.8pt;"
        )
        lay.addWidget(self.badge_type)

        # Center text column (elided filename + metadata & status)
        mid = QVBoxLayout()
        mid.setContentsMargins(0, 0, 0, 0)
        mid.setSpacing(3)

        self.lbl_name = ElidedLabel(state.path.name, Qt.TextElideMode.ElideMiddle)
        self.lbl_name.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 8.9pt;")
        self.lbl_name.setToolTip(str(state.path))
        mid.addWidget(self.lbl_name)

        sub_row = QHBoxLayout()
        sub_row.setContentsMargins(0, 0, 0, 0)
        sub_row.setSpacing(6)

        self.lbl_meta = ElidedLabel(state.meta_text, Qt.TextElideMode.ElideRight)
        self.lbl_meta.setStyleSheet("background: transparent; color: #6B7E75; font-size: 7.9pt;")
        sub_row.addWidget(self.lbl_meta, 1)

        self.lbl_status = QLabel(state.status_text)
        self.lbl_status.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        sub_row.addWidget(self.lbl_status)
        mid.addLayout(sub_row)

        lay.addLayout(mid, 1)

        # Remove button
        self.btn_remove = QPushButton("×")
        self.btn_remove.setObjectName("RowRemoveBtn")
        self.btn_remove.setFixedSize(22, 22)
        self.btn_remove.setToolTip("إزالة هذا الملف من القائمة")
        self.btn_remove.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_remove.clicked.connect(lambda: self.remove_clicked.emit(self._path))
        lay.addWidget(self.btn_remove)

        self.update_state(state)

    def set_selected(self, selected: bool) -> None:
        if self.property("selected") != selected:
            self.setProperty("selected", selected)
            self.style().unpolish(self)
            self.style().polish(self)

    def set_removable(self, enabled: bool) -> None:
        self.btn_remove.setEnabled(enabled)

    def update_state(self, state: FileJobState) -> None:
        self.lbl_status.setText(state.status_text)
        st = self._STATUS_STYLES.get(state.status, self._STATUS_STYLES["pending"])
        self.lbl_status.setStyleSheet(st + " border-radius: 8px; padding: 1px 7px; font-size: 7.7pt; font-weight: 700;")
        if state.error_message:
            self.setToolTip(f"{state.path}\nخطأ: {state.error_message}")
        else:
            self.setToolTip(str(state.path))


class DropStrip(QFrame):
    """Always-visible compact drop target at the top of the queue panel."""

    clicked_add = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropStrip")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)

        ic = QLabel()
        ic.setPixmap(_svg_icon("upload", "#0B4D2C", 18).pixmap(18, 18))
        ic.setStyleSheet("background: transparent;")
        lay.addWidget(ic)

        txt = QVBoxLayout()
        txt.setSpacing(0)
        t1 = QLabel("اسحب ملفات PDF أو صوراً هنا")
        t1.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 8.9pt;")
        t2 = QLabel("أو اضغط لإضافة ملفات (PDF • PNG / JPG / TIFF / WEBP)")
        t2.setStyleSheet("background: transparent; color: #64748B; font-size: 7.9pt;")
        txt.addWidget(t1)
        txt.addWidget(t2)
        lay.addLayout(txt, 1)

    def mousePressEvent(self, event) -> None:
        self.clicked_add.emit()
        super().mousePressEvent(event)


class ArtifactCardButton(QPushButton):
    """Rich output file button showing Arabic title, file size, and extension pill."""

    def __init__(self, title: str, ext_badge: str, path: Path, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("ArtifactCardBtn")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(str(path))
        self.setMinimumHeight(54)

        try:
            size_txt = f"الحجم: {_format_size(path.stat().st_size)}"
        except OSError:
            size_txt = path.name

        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(8)

        ic = QLabel()
        ic.setPixmap(_svg_icon("doc", "#0B4D2C", 16).pixmap(16, 16))
        ic.setStyleSheet("background: transparent;")
        ic.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(ic)

        col = QVBoxLayout()
        col.setSpacing(1)
        lt = ElidedLabel(title, Qt.TextElideMode.ElideRight)
        lt.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 8.8pt;")
        lt.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        ls = QLabel(size_txt)
        ls.setStyleSheet("background: transparent; color: #6B7E75; font-size: 7.9pt;")
        ls.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        col.addWidget(lt)
        col.addWidget(ls)
        lay.addLayout(col, 1)

        pill = QLabel(ext_badge)
        pill.setStyleSheet(
            "background-color: #FFFFFF; color: #0B4D2C; border: 1px solid #C5DDD1;"
            "border-radius: 6px; padding: 2px 6px; font-family: Consolas, monospace; font-size: 7.8pt; font-weight: 700;"
        )
        pill.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        lay.addWidget(pill)


# ---------------------------------------------------------------- Instant Screen-Snip OCR (Text & Equations)


class ScreenSnipOverlay(QDialog):
    """Full-screen rubber-band crosshair selector for instant Arabic text & equation snipping."""

    def __init__(self, desktop_pixmap: QPixmap, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pix = desktop_pixmap
        self._origin: QPoint | None = None
        self._current: QPoint | None = None
        self._cropped: QPixmap | None = None
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setCursor(Qt.CursorShape.CrossCursor)
        screen = QApplication.primaryScreen()
        if screen is not None:
            self.setGeometry(screen.geometry())

    def cropped_pixmap(self) -> QPixmap | None:
        return self._cropped

    def _selection_rect(self) -> QRect:
        if self._origin is None or self._current is None:
            return QRect()
        return QRect(self._origin, self._current).normalized()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.drawPixmap(0, 0, self._pix)
        p.fillRect(self.rect(), QColor(6, 47, 40, 105))

        sel = self._selection_rect()
        if sel.width() > 4 and sel.height() > 4:
            dpr = self._pix.devicePixelRatio()
            src_rect = QRect(
                int(sel.x() * dpr),
                int(sel.y() * dpr),
                int(sel.width() * dpr),
                int(sel.height() * dpr),
            )
            p.drawPixmap(sel, self._pix, src_rect)
            p.setPen(QPen(QColor("#E7B94B"), 2.2))
            p.drawRect(sel)
        else:
            banner = QRect(self.width() // 2 - 230, 32, 460, 42)
            p.setBrush(QColor(6, 47, 40, 225))
            p.setPen(QPen(QColor("#E7B94B"), 1.4))
            p.drawRoundedRect(banner, 10, 10)
            p.setPen(QColor("#F8F5E9"))
            p.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            p.drawText(banner, Qt.AlignmentFlag.AlignCenter, "اسحب لاقتطاع نص عربي أو معادلة رياضية — Esc للإلغاء")
        p.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._origin = event.position().toPoint()
            self._current = self._origin
            self.update()
        elif event.button() == Qt.MouseButton.RightButton:
            self.reject()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._origin is not None:
            self._current = event.position().toPoint()
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._origin is not None:
            self._current = event.position().toPoint()
            sel = self._selection_rect()
            if sel.width() >= 12 and sel.height() >= 10:
                dpr = self._pix.devicePixelRatio()
                crop_rect = QRect(
                    int(sel.x() * dpr),
                    int(sel.y() * dpr),
                    int(sel.width() * dpr),
                    int(sel.height() * dpr),
                )
                self._cropped = self._pix.copy(crop_rect)
                self.accept()
            else:
                self.reject()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if event.key() == Qt.Key.Key_Escape:
            self.reject()


def recognize_snip_file(image_path: Path, *, version: str = "v2") -> str:
    """Fast offline OCR for a screen snip: detects 2D fraction equations (-> LaTeX) or multi-line Arabic/bilingual text."""
    try:
        import numpy as np
        from PIL import Image

        from .book.equations import decompose_visual_equation_crop
        from .book.image_preprocess import open_image_safe, preprocess_standalone_image
        from .ocr import SiragOCR

        bdir = bundled_model_dir()
        if bdir is None:
            return ""
        model_file = bdir / "models" / f"{version}.onnx"
        if not model_file.is_file():
            model_file = bdir / "models" / "v2.onnx"
        lines_file = bdir / "book" / "lines.onnx"
        ocr = SiragOCR(model_file, lines=lines_file if lines_file.is_file() else None)

        raw_im, _ = open_image_safe(image_path)
        prepped, _ = preprocess_standalone_image(raw_im, deskew=False, dewarp=False)
        gray_arr = np.asarray(prepped.convert("L"))

        # Check if snip is a 2D fraction equation first
        def _read_sub(arr: np.ndarray) -> str:
            if arr.size == 0 or min(arr.shape[:2]) < 8:
                return ""
            return ocr.read(Image.fromarray(arr), crop=True, split=False).strip()

        tex, eq_num = decompose_visual_equation_crop(gray_arr, _read_sub)
        if "\\frac{" in tex:
            tag = f" \\tag{{{eq_num.strip('()[] ')}}}" if eq_num else ""
            return f"$${tex}{tag}$$"

        text = ocr.read(prepped, crop=True, split=True).strip()
        return clean_arabic_text(text)
    except Exception:
        return ""


# ---------------------------------------------------------------- Settings Dialog ("الإعدادات")


class SettingsDialog(QDialog):
    """Unified Settings dialog ('الإعدادات') with auto hardware detection & smart-linked toggles."""

    def __init__(
        self,
        opts: EngineOptions,
        parent: QWidget | None = None,
        hw: HardwareProfile | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("إعدادات محرك سِرَاج للتعرف الضوئي العربي")
        self.setModal(True)
        self.resize(610, 680)
        self._opts = opts
        self._hw = hw or detect_hardware()

        # Track the user's own toggle choices independently from profile-enforced locks
        self._user_toggles: dict[str, bool] = {
            "preserve_layout": opts.preserve_layout,
            "hybrid_digital": opts.hybrid_digital,
            "xlsx": opts.xlsx,
            "force_searchable_pdf": opts.force_searchable_pdf,
            "compress_images": opts.compress_images,
            "english": opts.english,
            "page_breaks": opts.page_breaks,
            "tta": opts.tta,
        }
        self._toggle_widgets: dict[str, ToggleSwitch] = {}
        self._toggle_reasons: dict[str, QLabel] = {}
        self._syncing_locks = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Branded dialog header strip
        hdr_box = QFrame()
        hdr_box.setObjectName("HeaderBar")
        hl = QVBoxLayout(hdr_box)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(3)
        hdr = QLabel("إعدادات المحرك والأداء وجودة الإخراج")
        hdr.setStyleSheet("background: transparent; color: #F8F5E9; font-size: 12pt; font-weight: 700;")
        sub = QLabel("تُحفظ الإعدادات تلقائياً • جميع الأوامر أدناه متصلة مباشرةً بالمحرك والنماذج المدمجة.")
        sub.setWordWrap(True)
        sub.setStyleSheet("background: transparent; color: #C5DDD1; font-size: 8.5pt;")
        hl.addWidget(hdr)
        hl.addWidget(sub)
        root.addWidget(hdr_box)

        scroll = QScrollArea()
        scroll.setObjectName("TransparentWrap")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget()
        body.setObjectName("TransparentWrap")
        b_lay = QVBoxLayout(body)
        b_lay.setContentsMargins(2, 2, 6, 2)
        b_lay.setSpacing(8)

        # ---- Hardware Auto-Detection & Performance Card ----
        hw_card = QFrame()
        hw_card.setObjectName("HwCard")
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(12, 10, 12, 10)
        hw_lay.setSpacing(8)

        hw_top = QHBoxLayout()
        hw_top.setSpacing(8)
        hw_ic = QLabel()
        hw_ic.setPixmap(_svg_icon("cpu", "#0B4D2C", 20).pixmap(20, 20))
        hw_ic.setStyleSheet("background: transparent;")
        hw_top.addWidget(hw_ic)

        hw_txt = QVBoxLayout()
        hw_txt.setSpacing(1)
        hw_title = QLabel("العتاد المكتشف تلقائياً على جهازك")
        hw_title.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.3pt;")
        hw_detail = QLabel(self._hw.summary_ar())
        hw_detail.setWordWrap(True)
        hw_detail.setStyleSheet("background: transparent; color: #2D5242; font-size: 8.3pt;")
        hw_txt.addWidget(hw_title)
        hw_txt.addWidget(hw_detail)
        hw_top.addLayout(hw_txt, 1)
        hw_lay.addLayout(hw_top)

        perf_row = QHBoxLayout()
        perf_row.setSpacing(8)
        l_perf = QLabel("سرعة المعالجة:")
        l_perf.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9pt;")
        self.seg_perf = SegmentedControl(
            [
                ("تلقائي (مُوصى به)", "auto"),
                (f"هادئ ({self._hw.resolve_workers('eco')})", "eco"),
                (f"أقصى سرعة ({self._hw.max_safe_workers})", "max"),
                ("مخصص", "custom"),
            ]
        )
        self.seg_perf.set_value(opts.perf_mode, emit=False)
        self.seg_perf.changed.connect(self._on_perf_mode_changed)
        perf_row.addWidget(l_perf)
        perf_row.addWidget(self.seg_perf, 1)
        hw_lay.addLayout(perf_row)

        self.custom_workers_row = QWidget()
        self.custom_workers_row.setObjectName("TransparentWrap")
        cw_lay = QHBoxLayout(self.custom_workers_row)
        cw_lay.setContentsMargins(0, 2, 0, 0)
        l_cw = QLabel(f"عدد المسارات المتوازية (الحد الآمن لجهازك: {self._hw.max_safe_workers}):")
        l_cw.setStyleSheet("background: transparent; color: #3B4E45; font-size: 8.5pt; font-weight: 600;")
        self.stepper_workers = NumberStepper(
            opts.workers, minimum=1, maximum=max(1, self._hw.max_safe_workers)
        )
        self.stepper_workers.value_changed.connect(lambda _v: self._update_perf_hint())
        cw_lay.addWidget(l_cw, 1)
        cw_lay.addWidget(self.stepper_workers)
        hw_lay.addWidget(self.custom_workers_row)

        self.lbl_perf_hint = QLabel()
        self.lbl_perf_hint.setWordWrap(True)
        self.lbl_perf_hint.setStyleSheet("background: transparent; color: #3B5E4E; font-size: 8.2pt;")
        hw_lay.addWidget(self.lbl_perf_hint)
        b_lay.addWidget(hw_card)

        # ---- Model, Mode & Profile Card ----
        core_card = QFrame()
        core_card.setObjectName("PropRow")
        pl = QGridLayout(core_card)
        pl.setContentsMargins(12, 10, 12, 10)
        pl.setHorizontalSpacing(10)
        pl.setVerticalSpacing(8)

        # Reader version selector (v2 / v2-int8)
        l_ver = QLabel("نموذج القراءة:")
        l_ver.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.2pt;")
        versions = available_reader_versions()
        ver_labels = {
            "v2": "النموذج الرئيسي v3 (أعلى دقة)",
            "v2-int8": "النموذج السريع INT8 (خفيف)",
            "v1": "v1 (كلاسيكي)",
            "v1-int8": "v1-int8",
        }
        ver_opts = [(ver_labels.get(v, v), v) for v in versions]
        self.seg_version = SegmentedControl(ver_opts)
        self.seg_version.set_value(opts.version if opts.version in versions else versions[0], emit=False)
        pl.addWidget(l_ver, 0, 0)
        pl.addWidget(self.seg_version, 0, 1)

        l_mode = QLabel("نوع المعالجة:")
        l_mode.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.2pt;")
        self.seg_mode = SegmentedControl(
            [("كتاب / PDF", "book"), ("صورة لنص (سريع)", "image"), ("سطور منفردة", "lines")]
        )
        self.seg_mode.set_value(opts.mode, emit=False)
        self.seg_mode.changed.connect(lambda _m: self._sync_toggle_locks())
        pl.addWidget(l_mode, 1, 0)
        pl.addWidget(self.seg_mode, 1, 1)

        l_profile = QLabel("ملف تعريف التخطيط:")
        l_profile.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.2pt;")
        self.seg_profile = SegmentedControl(
            [
                ("مخصص", ""),
                ("أكاديمي", "academic"),
                ("صارم 1:1", "strict"),
                ("بصري", "visual"),
                ("تدفق", "reflow"),
            ]
        )
        self.seg_profile.set_value(opts.profile or "", emit=False)
        self.seg_profile.changed.connect(lambda _p: self._sync_toggle_locks())
        pl.addWidget(l_profile, 2, 0)
        pl.addWidget(self.seg_profile, 2, 1)

        self.lbl_profile_hint = QLabel()
        self.lbl_profile_hint.setWordWrap(True)
        self.lbl_profile_hint.setStyleSheet(
            "background-color: #FAF9F5; color: #53665E; border: 1px solid #EAE5D8;"
            "border-radius: 7px; padding: 5px 8px; font-size: 8.2pt;"
        )
        pl.addWidget(self.lbl_profile_hint, 3, 0, 1, 2)

        l_title = QLabel("عنوان مخصص:")
        l_title.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.2pt;")
        self.edit_title = QLineEdit(opts.title)
        self.edit_title.setPlaceholderText("اختياري — الافتراضي اسم الملف الأصلي")
        pl.addWidget(l_title, 4, 0)
        pl.addWidget(self.edit_title, 4, 1)

        b_lay.addWidget(core_card)

        # ---- Smart-Linked Feature Toggles ----
        def add_toggle_row(key: str, title: str, desc: str) -> ToggleSwitch:
            row_card = QFrame()
            row_card.setObjectName("PropRow")
            rl = QHBoxLayout(row_card)
            rl.setContentsMargins(12, 9, 12, 9)
            rl.setSpacing(10)
            txt_col = QVBoxLayout()
            txt_col.setSpacing(2)

            title_row = QHBoxLayout()
            title_row.setSpacing(6)
            lt = QLabel(title)
            lt.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.2pt;")
            reason_lbl = QLabel()
            reason_lbl.setVisible(False)
            reason_lbl.setStyleSheet(
                "background-color: #EFECE3; color: #41554C; border-radius: 7px;"
                "padding: 1px 7px; font-size: 7.7pt; font-weight: 700;"
            )
            title_row.addWidget(lt)
            title_row.addWidget(reason_lbl)
            title_row.addStretch(1)

            ld = QLabel(desc)
            ld.setWordWrap(True)
            ld.setStyleSheet("background: transparent; color: #64748B; font-size: 8.3pt;")
            txt_col.addLayout(title_row)
            txt_col.addWidget(ld)

            sw = ToggleSwitch(self._user_toggles[key])
            sw.toggled.connect(lambda checked, k=key: self._on_user_toggle(k, checked))
            rl.addLayout(txt_col, 1)
            rl.addWidget(sw)
            b_lay.addWidget(row_card)
            self._toggle_widgets[key] = sw
            self._toggle_reasons[key] = reason_lbl
            return sw

        self.sw_layout = add_toggle_row(
            "preserve_layout",
            "حفظ نسق الصفحات 1-إلى-1 (الأعمدة، الجداول، القوائم)",
            "يثبّت الأعمدة ويدمج خلايا جداول Word ويفصل البنود ويحافظ على رقم الصفحة الأصلي.",
        )
        self.sw_hybrid = add_toggle_row(
            "hybrid_digital",
            "المحرك الهجين الذكي (رقمي نظيف + OCR عصبي)",
            "يستخرج النص الرقمي السليم مباشرة بدقة 100% ويتحول تلقائياً للمسح العصبي في الصفحات الممسوحة.",
        )
        self.sw_xlsx = add_toggle_row(
            "xlsx",
            "تصدير الجداول المستخرجة إلى Excel (.xlsx)",
            "ينشئ ملف book.xlsx تلقائياً يحتوي على الجداول المكتشفة في المستند كأوراق عمل منظمة.",
        )
        self.sw_pdf = add_toggle_row(
            "force_searchable_pdf",
            "إنتاج PDF قابل للبحث دائماً (Searchable PDF)",
            "يحافظ على الشكل البصري الأصلي 100% مع طبقة نص عربي نظيفة للبحث والنسخ.",
        )
        self.sw_compress = add_toggle_row(
            "compress_images",
            "ضغط الصور الذكي لتقليص حجم Word و EPUB (~85%)",
            "يحافظ على وضوح الصور والخرائط مع تقليل حجم الملفات النهائية بشكل كبير.",
        )
        self.sw_english = add_toggle_row(
            "english",
            "القارئ المساعد للنصوص الإنجليزية واللاتينية",
            "يعزز دقة المراجع والمصطلحات الإنجليزية داخل الكتب والتقارير العربية.",
        )
        self.sw_breaks = add_toggle_row(
            "page_breaks",
            "الحفاظ على فواصل الصفحات الدقيقة (Page Breaks)",
            "إبقاء كل ورقة في صفحتها المستقلة؛ تُفعَّل تلقائياً عند تفعيل نسق 1-إلى-1.",
        )
        self.sw_tta = add_toggle_row(
            "tta",
            "وضع الدقة القصوى للخطوط الصعبة (TTA — أبطأ 3×)",
            "يقرأ كل سطر بثلاث درجات تباين ويأخذ المتوسط — مفيد للمخطوطات والطبعات الباهتة.",
        )

        b_lay.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Footer buttons
        btns = QHBoxLayout()
        btn_reset = QPushButton("استعادة الإعدادات المثلى")
        btn_reset.setObjectName("GhostBtn")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(self._reset_best)

        btn_cancel = QPushButton("إلغاء")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)

        btn_ok = QPushButton("حفظ الإعدادات")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ok.clicked.connect(self.accept)

        btns.addWidget(btn_reset)
        btns.addStretch(1)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_ok)
        root.addLayout(btns)

        self._on_perf_mode_changed(self.seg_perf.value())
        self._sync_toggle_locks()

    def _on_perf_mode_changed(self, mode: str) -> None:
        self.custom_workers_row.setVisible(mode == "custom")
        self._update_perf_hint()

    def _update_perf_hint(self) -> None:
        mode = self.seg_perf.value()
        resolved = self._hw.resolve_workers(mode, self.stepper_workers.value())
        if mode == "auto":
            txt = (
                f"الوضع التلقائي: يضبط البرنامج {resolved} مسار(ات) متوازية تلقائياً "
                f"لأفضل توازن بين السرعة وذاكرة جهازك بدون الحاجة لأي ضبط يدوي."
            )
        elif mode == "eco":
            txt = f"الوضع الهادئ: يعمل على {resolved} مسار(ات) فقط لإبقاء جهازك خفيفاً أثناء عملك على برامج أخرى."
        elif mode == "max":
            txt = (
                f"أقصى سرعة: يستخدم حتى {resolved} مسار(ات) متوازية مع مراقبة تلقائية للذاكرة لمنع التهنيج."
            )
        else:
            txt = f"وضع مخصص: سيعمل المحرك بـ {resolved} مسار(ات) متوازية (الحد الأقصى الآمن لجهازك: {self._hw.max_safe_workers})."
        self.lbl_perf_hint.setText(txt)

    def _on_user_toggle(self, key: str, checked: bool) -> None:
        if self._syncing_locks:
            return
        self._user_toggles[key] = checked
        if key == "preserve_layout":
            self._sync_toggle_locks()

    def _sync_toggle_locks(self) -> None:
        self._syncing_locks = True
        try:
            mode = self.seg_mode.value()
            prof = self.seg_profile.value()
            book_only = {"preserve_layout", "hybrid_digital", "xlsx", "force_searchable_pdf", "compress_images", "page_breaks"}

            profile_notes = {
                "": "الوضع المخصص: يمكنك التحكم بحرية في جميع المفاتيح أدناه، وتُفعّل فواصل الصفحات تلقائياً مع نسق 1-إلى-1.",
                "academic": "ملف «أكاديمي» للباحثين: يوصل الفقرات والجداول عبر الصفحات مع توثيق [ص N]، وينسق المراجع والهوامش، ويحوّل المعادلات إلى Word OMML وLaTeX.",
                "strict": "ملف «صارم 1:1»: يُفعّل تلقائياً نسق 1-إلى-1 + الهجين الذكي + فواصل الصفحات، ويُنبّه صراحةً عند تجاوز الصفحة.",
                "visual": "ملف «بصري»: يُفعّل تلقائياً نسق 1-إلى-1 + المسح العصبي الكامل + فواصل الصفحات، ويكتب التقرير في book.layout.json.",
                "reflow": "ملف «تدفق»: يُعطّل نسق 1-إلى-1 لإنتاج نص متدفق مرن مناسب للتحرير السريع.",
            }
            self.lbl_profile_hint.setText(profile_notes.get(prof, profile_notes[""]))

            for key, sw in self._toggle_widgets.items():
                reason = ""
                locked = False
                eff_val = self._user_toggles[key]

                if mode != "book" and key in book_only:
                    locked = True
                    reason = "لوضع «كتاب / PDF» فقط"
                elif mode == "lines" and key == "english":
                    locked = True
                    reason = "للكتب والصور الكاملة فقط"
                elif mode == "book":
                    if prof == "strict" and key in ("preserve_layout", "hybrid_digital", "page_breaks"):
                        eff_val = True
                        locked = True
                        reason = "مُدار بواسطة «صارم 1:1»"
                    elif prof == "visual":
                        if key in ("preserve_layout", "page_breaks"):
                            eff_val = True
                            locked = True
                            reason = "مُدار بواسطة «بصري»"
                        elif key == "hybrid_digital":
                            eff_val = False
                            locked = True
                            reason = "مُعطّل في «بصري»"
                    elif prof == "reflow" and key == "preserve_layout":
                        eff_val = False
                        locked = True
                        reason = "مُعطّل في «تدفق»"
                    elif prof == "academic":
                        if key in ("preserve_layout", "page_breaks"):
                            eff_val = False
                            locked = True
                            reason = "وصل أكاديمي عبر الصفحات"
                        elif key == "hybrid_digital":
                            eff_val = True
                            locked = True
                            reason = "مُدار بواسطة «أكاديمي»"
                    elif prof == "" and key == "page_breaks" and self._user_toggles["preserve_layout"]:
                        eff_val = True
                        locked = True
                        reason = "مفعّل تلقائياً مع نسق 1-إلى-1"

                sw.setChecked(eff_val)
                sw.setEnabled(not locked)
                r_lbl = self._toggle_reasons[key]
                r_lbl.setText(reason)
                r_lbl.setVisible(bool(reason))
        finally:
            self._syncing_locks = False

    def _reset_best(self) -> None:
        self._user_toggles.update(
            {
                "preserve_layout": True,
                "hybrid_digital": True,
                "xlsx": True,
                "force_searchable_pdf": True,
                "compress_images": True,
                "english": True,
                "page_breaks": True,
                "tta": False,
            }
        )
        self.seg_perf.set_value("auto", emit=True)
        self.stepper_workers.set_value(self._hw.recommended_workers)
        versions = available_reader_versions()
        self.seg_version.set_value(versions[0], emit=False)
        self.seg_mode.set_value("book", emit=False)
        self.seg_profile.set_value("", emit=False)
        self.edit_title.clear()
        self._sync_toggle_locks()

    def apply_to(self, opts: EngineOptions) -> None:
        opts.perf_mode = self.seg_perf.value()
        opts.workers = self.stepper_workers.value()
        opts.version = self.seg_version.value()
        opts.mode = self.seg_mode.value()
        opts.profile = self.seg_profile.value() or None
        opts.title = self.edit_title.text().strip()
        opts.preserve_layout = self._user_toggles["preserve_layout"]
        opts.hybrid_digital = self._user_toggles["hybrid_digital"]
        opts.xlsx = self._user_toggles["xlsx"]
        opts.force_searchable_pdf = self._user_toggles["force_searchable_pdf"]
        opts.compress_images = self._user_toggles["compress_images"]
        opts.english = self._user_toggles["english"]
        opts.page_breaks = self._user_toggles["page_breaks"]
        opts.tta = self._user_toggles["tta"]


# Backwards-compatible alias for tests/importers
PropertiesDialog = SettingsDialog


# ---------------------------------------------------------------- About Dialog ("عن البرنامج")


class AboutDialog(QDialog):
    """Branded 'عن البرنامج' dialog with official logo, capabilities overview, and developer links."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"عن البرنامج — {APP_NAME_AR}")
        self.setModal(True)
        self.resize(520, 490)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(12)

        # Header with official SIRAG emblem
        hdr = QFrame()
        hdr.setObjectName("HeaderBar")
        hl = QHBoxLayout(hdr)
        hl.setContentsMargins(16, 14, 16, 14)
        hl.setSpacing(14)

        logo_path = (
            _find_asset("sirag-ocr-emblem-512.png")
            or _find_asset("sirag_ocr_logo.png")
            or _find_asset("sirag-ocr-emblem.svg")
        )
        if logo_path is not None:
            lbl_logo = QLabel()
            pix = QPixmap(str(logo_path)).scaled(
                64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_logo.setPixmap(pix)
            hl.addWidget(lbl_logo)

        h_txt = QVBoxLayout()
        h_txt.setSpacing(3)
        t_row = QHBoxLayout()
        t_row.setSpacing(8)
        lt = QLabel(APP_NAME_AR)
        lt.setStyleSheet("background: transparent; color: #E7B94B; font-size: 14pt; font-weight: 700;")
        lv = QLabel(f"الإصدار {__version__}")
        lv.setObjectName("VersionPill")
        t_row.addWidget(lt)
        t_row.addWidget(lv)
        t_row.addStretch(1)

        ls = QLabel(f"{APP_NAME} • يعمل أوفلاين 100% بدون إنترنت")
        ls.setStyleSheet("background: transparent; color: #C5DDD1; font-size: 8.8pt;")
        h_txt.addLayout(t_row)
        h_txt.addWidget(ls)
        hl.addLayout(h_txt, 1)
        root.addWidget(hdr)

        # About overview card
        info_card = QFrame()
        info_card.setObjectName("Card")
        il = QVBoxLayout(info_card)
        il.setContentsMargins(14, 12, 14, 12)
        il.setSpacing(6)
        l_about_t = QLabel("ما هو سِرَاج للتعرف الضوئي العربي؟")
        l_about_t.setObjectName("SectionTitle")
        l_about_b = QLabel(
            "محرك عربي عصبي مفتوح المصدر يعمل محلياً بالكامل (8 نماذج ONNX مدمجة) لتحويل الكتب "
            "والوثائق الممسوحة وملفات PDF الرقمية والصور إلى مستندات Word بنسق 1-إلى-1، وPDF قابل "
            "للبحث، وجداول Excel، وHTML، وEPUB، وMarkdown مع الحفاظ على التشكيل الكامل والمعادلات "
            "العلمية وتخطيط الأعمدة والجداول."
        )
        l_about_b.setWordWrap(True)
        l_about_b.setStyleSheet("background: transparent; color: #2D3F37; font-size: 8.9pt;")
        il.addWidget(l_about_t)
        il.addWidget(l_about_b)
        root.addWidget(info_card)

        # Developer card with clickable Portfolio, GitHub & Hugging Face links
        dev_card = QFrame()
        dev_card.setObjectName("HwCard")
        dl = QVBoxLayout(dev_card)
        dl.setContentsMargins(14, 12, 14, 12)
        dl.setSpacing(8)

        l_dev_t = QLabel(f"المطوّر: {DEVELOPER_NAME_AR} ({DEVELOPER_NAME_EN})")
        l_dev_t.setStyleSheet("background: transparent; color: #062F28; font-size: 10pt; font-weight: 700;")
        l_dev_sub = QLabel("منظومة سِرَاج العلمية (SIRAG Scientific Ecosystem) • رخصة Apache-2.0")
        l_dev_sub.setStyleSheet("background: transparent; color: #3B5E4E; font-size: 8.5pt;")
        dl.addWidget(l_dev_t)
        dl.addWidget(l_dev_sub)

        links_grid = QGridLayout()
        links_grid.setSpacing(7)
        link_specs = [
            ("معرض الأعمال (Portfolio)", PORTFOLIO_URL, "globe"),
            ("حساب GitHub للمطوّر", GITHUB_PROFILE_URL, "open_ext"),
            ("مستودع المشروع على GitHub", GITHUB_REPO_URL, "open_ext"),
            ("النموذج على Hugging Face", HUGGINGFACE_URL, "open_ext"),
            ("صفحة المشروع الرسمية", PROJECT_PAGE_URL, "globe"),
        ]
        for idx, (label, url, icon_name) in enumerate(link_specs):
            btn = QPushButton(f"  {label}")
            btn.setObjectName("GhostBtn" if idx >= 2 else "TonalBtn")
            btn.setIcon(_svg_icon(icon_name, "#0B4D2C", 14))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(url)
            btn.clicked.connect(lambda _c=False, u=url: QDesktopServices.openUrl(QUrl(u)))
            if idx == 4:
                links_grid.addWidget(btn, 2, 0, 1, 2)
            else:
                links_grid.addWidget(btn, idx // 2, idx % 2)
        dl.addLayout(links_grid)
        root.addWidget(dev_card)

        root.addStretch(1)

        footer = QHBoxLayout()
        lbl_copy = QLabel("© 2026 أحمد إبراهيم — Apache-2.0")
        lbl_copy.setObjectName("HintLabel")
        btn_close = QPushButton("إغلاق")
        btn_close.setObjectName("PrimaryBtn")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.accept)
        footer.addWidget(lbl_copy)
        footer.addStretch(1)
        footer.addWidget(btn_close)
        root.addLayout(footer)


# ---------------------------------------------------------------- Worker Thread


class _QtLogHandler(logging.Handler):
    def __init__(self, emit_fn):
        super().__init__()
        self._emit_fn = emit_fn

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            lvl = "error" if record.levelno >= logging.ERROR else "warn" if record.levelno >= logging.WARNING else "info"
            self._emit_fn(lvl, self.format(record))


def _estimate_total_pages(inputs: list[Path], pages_filter: list[int] | None) -> int:
    import pypdfium2 as pdfium

    total = 0
    for p in inputs:
        if p.suffix.lower() == ".pdf":
            try:
                doc = pdfium.PdfDocument(str(p))
                try:
                    n = len(doc)
                finally:
                    doc.close()
                if pages_filter is not None:
                    total += sum(1 for pg in pages_filter if 1 <= pg <= n)
                else:
                    total += n
            except Exception:
                total += 1
        else:
            total += 1
    return max(1, total)


def _output_dir_for_input(input_path: Path, custom_root: Path | None, *, multiple: bool) -> Path:
    if custom_root is None:
        return input_path.parent / f"{input_path.stem}_sirag_ocr"
    if multiple:
        return custom_root / f"{input_path.stem}_sirag_ocr"
    return custom_root


def _read_preview_text(text_path: Path | None) -> str:
    if text_path is None or not text_path.is_file():
        return ""
    try:
        raw = text_path.read_text(encoding="utf-8", errors="replace")
        if len(raw) > 250_000:
            return raw[:250_000] + "\n\n... [تم اقتصار المعاينة لطول الكتاب — افتح book.txt للنص الكامل]"
        return raw
    except Exception:
        return ""


def _collect_book_artifacts(result: Any, out_dir: Path) -> dict[str, Path]:
    artifacts: dict[str, Path] = {}
    candidates: list[tuple[str, Path | None]] = [
        ("docx", getattr(result, "docx", None)),
        ("searchable_pdf", getattr(result, "searchable_pdf", None)),
        ("xlsx", getattr(result, "xlsx", None)),
        ("html", getattr(result, "html", None)),
        ("epub", getattr(result, "epub", None)),
        ("markdown", getattr(result, "markdown", None)),
        ("text", getattr(result, "text", None)),
        ("jsonl", getattr(result, "jsonl", None)),
        ("layout_json", out_dir / "book.layout.json"),
    ]
    for key, path in candidates:
        if path is not None and Path(path).is_file():
            artifacts[key] = Path(path)
    return artifacts


class OcrWorker(QThread):
    global_progress = Signal(int, int, str)
    file_started = Signal(int, str)
    file_progress = Signal(int, int, int, str)
    file_finished = Signal(int, dict)
    file_error = Signal(int, str)
    log_event = Signal(int, str, str)  # file_idx (-1 = global), level, message
    batch_finished = Signal(dict)
    batch_cancelled = Signal()

    def __init__(self, config: RunConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._cancel_requested = False
        self._active_file_idx = -1

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _emit_log(self, file_idx: int, level: str, text: str) -> None:
        self.log_event.emit(file_idx, level, text)

    def run(self) -> None:
        handler = _QtLogHandler(lambda lvl, msg: self._emit_log(self._active_file_idx, lvl, msg))
        handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger = logging.getLogger("sirag_ocr")
        prev_level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

        prev_tta = os.environ.get("SIRAG_OCR_TTA")
        os.environ["SIRAG_OCR_TTA"] = "1" if self.config.tta else "0"

        try:
            if self.config.mode == "lines":
                self._run_lines()
            elif self.config.mode == "image":
                self._run_quick_image()
            else:
                self._run_book()
        except _UserCancelled:
            self._emit_log(-1, "warn", "تم إيقاف العملية بناءً على طلب المستخدم.")
            self.batch_cancelled.emit()
        except Exception as exc:
            self._emit_log(self._active_file_idx, "error", f"خطأ غير متوقع: {exc}")
            self._emit_log(self._active_file_idx, "error", traceback.format_exc())
            if self._active_file_idx >= 0:
                self.file_error.emit(self._active_file_idx, str(exc))
            self.batch_finished.emit({"ok": 0, "failed": len(self.config.inputs), "error": str(exc)})
        finally:
            if prev_tta is None:
                os.environ.pop("SIRAG_OCR_TTA", None)
            else:
                os.environ["SIRAG_OCR_TTA"] = prev_tta
            root_logger.removeHandler(handler)
            root_logger.setLevel(prev_level)

    def _load_local_line_reader(self):
        from .ocr import SiragOCR

        root = bundled_model_dir()
        if root is not None:
            lines_path: Path | None = None
            for cand in (root / "book" / "lines.onnx", root / "lines.onnx"):
                if cand.is_file():
                    lines_path = cand
                    break
            for cand in (root / "models" / f"{self.config.version}.onnx", root / f"{self.config.version}.onnx"):
                if cand.is_file():
                    return SiragOCR(cand, lines=lines_path)
        return SiragOCR.from_hub(self.config.version)

    def _run_lines(self) -> None:
        from .book.image_preprocess import open_image_safe

        self.global_progress.emit(0, 0, "جاري تحميل نموذج قراءة السطور العصبي المحلي...")
        self._emit_log(
            -1,
            "info",
            f"تحميل نموذج السطور ({self.config.version}) | التشكيل: {self.config.diacritics_mode} | TTA: {'مفعّل' if self.config.tta else 'عادي'}",
        )
        ocr = self._load_local_line_reader()
        total = len(self.config.inputs)
        ok_count = 0
        fail_count = 0

        for idx, img_path in enumerate(self.config.inputs):
            if self._cancel_requested:
                raise _UserCancelled()
            self._active_file_idx = idx
            self.file_started.emit(idx, "جاري القراءة...")
            self.global_progress.emit(idx, total, f"قراءة الصورة {idx + 1} من {total}: {img_path.name}")
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                err = "وضع (سطور منفردة) يدعم الصور فقط — استخدم وضع (كتاب / PDF) لملفات PDF."
                self._emit_log(idx, "error", err)
                self.file_error.emit(idx, err)
                fail_count += 1
                continue
            try:
                img, _ = open_image_safe(img_path)
                rec = ocr.recognize([img], crop=self.config.crop, split=self.config.split, tta=self.config.tta)[0]
                clean_txt = "\n".join(
                    clean_arabic_text(ln, diacritics_mode=self.config.diacritics_mode) for ln in rec.text.splitlines()
                )
                out_dir = _output_dir_for_input(img_path, self.config.output_dir, multiple=total > 1)
                out_dir.mkdir(parents=True, exist_ok=True)
                txt_out = out_dir / f"{img_path.stem}.txt"
                txt_out.write_text(clean_txt, encoding="utf-8")
                conf_pct = rec.confidence * 100.0
                self._emit_log(idx, "ok", f"اكتملت قراءة {img_path.name} — متوسط الثقة: {conf_pct:.1f}%")
                self.file_finished.emit(
                    idx,
                    {
                        "mode": "lines",
                        "text": clean_txt,
                        "status_text": f"مكتمل • {conf_pct:.1f}%",
                        "artifacts": {"text": txt_out},
                        "out_dir": out_dir,
                    },
                )
                ok_count += 1
            except Exception as exc:
                self._emit_log(idx, "error", f"فشل قراءة {img_path.name}: {exc}")
                self.file_error.emit(idx, str(exc))
                fail_count += 1
            self.global_progress.emit(idx + 1, total, f"اكتمل {idx + 1} من {total}")

        self.batch_finished.emit({"ok": ok_count, "failed": fail_count, "mode": "lines"})

    def _run_quick_image(self) -> None:
        from .book.analyze import analyze_page
        from .book.convert import load_models_from_paths, resolve_model_paths
        from .book.image_preprocess import open_image_safe, preprocess_standalone_image
        from .book.source import MAX_SIDE, colour_or_gray

        self.global_progress.emit(0, 0, "جاري تجهيز محرك سِرَاج لاستخراج النص السريع من الصور أوفلاين...")
        self._emit_log(
            -1,
            "info",
            f"تحميل النماذج المدمجة ({self.config.version}) | وضع صورة إلى نص سريع | TTA: {'مفعّل' if self.config.tta else 'عادي'}",
        )
        model_paths = resolve_model_paths(
            version=self.config.version,
            model_dir=bundled_model_dir(),
            english=self.config.english,
        )
        models = load_models_from_paths(model_paths)
        total = len(self.config.inputs)
        ok_count = 0
        fail_count = 0

        for idx, img_path in enumerate(self.config.inputs):
            if self._cancel_requested:
                raise _UserCancelled()
            self._active_file_idx = idx
            self.file_started.emit(idx, "جاري التحليل...")
            self.global_progress.emit(idx, total, f"تحليل الصورة {idx + 1} من {total}: {img_path.name}")
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                err = "وضع (صورة لنص سريع) يعمل على الصور فقط — اختر وضع (كتاب / PDF) لملفات PDF."
                self._emit_log(idx, "error", err)
                self.file_error.emit(idx, err)
                fail_count += 1
                continue
            try:
                opened, open_meta = open_image_safe(img_path)
                prepped, prep_meta = preprocess_standalone_image(opened, max_side=MAX_SIDE)
                ready = colour_or_gray(prepped)
                self._emit_log(
                    idx,
                    "info",
                    f"تجهيز {img_path.name}: exif={open_meta.get('exif_transposed')} | "
                    f"dark={prep_meta.get('dark_mode_inverted')} | skew={prep_meta.get('deskew_deg')}° | "
                    f"scale={prep_meta.get('upscale_factor')}",
                )
                analyzed = analyze_page(
                    models,
                    f"img_{idx + 1:04d}",
                    ready,
                    None,
                    diacritics_mode=self.config.diacritics_mode,
                )
                page_txt = analyzed.page.text.strip()
                line_confs = [ln.confidence for ln in analyzed.page.lines if ln.confidence is not None]
                avg_c = (sum(line_confs) / len(line_confs) * 100.0) if line_confs else 0.0

                out_dir = _output_dir_for_input(img_path, self.config.output_dir, multiple=total > 1)
                out_dir.mkdir(parents=True, exist_ok=True)
                txt_out = out_dir / f"{img_path.stem}.txt"
                txt_out.write_text(page_txt, encoding="utf-8")

                self._emit_log(
                    idx,
                    "ok",
                    f"تم استخراج {len(page_txt)} محرفاً من {img_path.name} ({len(analyzed.page.lines)} سطر) — الثقة: {avg_c:.1f}%",
                )
                self.file_finished.emit(
                    idx,
                    {
                        "mode": "image",
                        "text": page_txt,
                        "status_text": f"مكتمل • {avg_c:.1f}%",
                        "artifacts": {"text": txt_out},
                        "out_dir": out_dir,
                    },
                )
                ok_count += 1
            except Exception as exc:
                self._emit_log(idx, "error", f"فشل تحليل {img_path.name}: {exc}")
                self.file_error.emit(idx, str(exc))
                fail_count += 1
            self.global_progress.emit(idx + 1, total, f"اكتمل {idx + 1} من {total}")

        self.batch_finished.emit({"ok": ok_count, "failed": fail_count, "mode": "image"})

    def _run_book(self) -> None:
        from .book.convert import ConversionCancelled, convert, load_models_from_paths, resolve_model_paths

        pages_filter: list[int] | None = None
        if self.config.pages_spec.strip():
            pages_filter = parse_page_range(self.config.pages_spec.strip())

        self.global_progress.emit(0, 0, "جاري تجهيز محرك سِرَاج والنماذج العصبية المدمجة...")
        model_paths = resolve_model_paths(
            version=self.config.version,
            model_dir=bundled_model_dir(),
            english=self.config.english,
        )
        self._emit_log(
            -1,
            "info",
            f"النماذج جاهزة ({self.config.version}) | المسارات المتوازية: {self.config.workers} | "
            f"التشكيل: {self.config.diacritics_mode} | Excel: {'مفعّل' if self.config.xlsx else 'لا'} | "
            f"TTA: {'مفعّل' if self.config.tta else 'عادي'}",
        )

        if self._cancel_requested:
            raise _UserCancelled()

        # ---- Merged mode: combine all inputs into one unified book ----
        if self.config.multi_file_mode == "merged" and len(self.config.inputs) > 1:
            self._run_book_merged(model_paths, pages_filter)
            return

        # ---- Separate mode (default): each file gets its own output folder & independent live status ----
        total_files = len(self.config.inputs)
        per_file_pages = [_estimate_total_pages([p], pages_filter) for p in self.config.inputs]
        grand_total_pages = max(1, sum(per_file_pages))
        grand_done = 0
        ok_count = 0
        fail_count = 0
        shared_models = None

        for idx, file_path in enumerate(self.config.inputs):
            if self._cancel_requested:
                raise _UserCancelled()
            self._active_file_idx = idx
            file_pages = per_file_pages[idx]
            out_dir = _output_dir_for_input(file_path, self.config.output_dir, multiple=total_files > 1)

            self.file_started.emit(idx, f"جاري المسح 0/{file_pages}")
            self.global_progress.emit(
                grand_done,
                grand_total_pages,
                f"ملف {idx + 1}/{total_files}: {file_path.name} (0/{file_pages} ورقة)...",
            )
            self._emit_log(
                idx,
                "info",
                f"بدء تحويل «{file_path.name}» ({file_pages} ورقة) -> {out_dir}",
            )

            # Single-page inputs don't need multiprocessing overhead — reuse loaded ONNX sessions directly!
            use_workers = 1 if file_pages <= 1 else max(1, self.config.workers)
            models_arg = None
            if use_workers == 1:
                if shared_models is None:
                    self._emit_log(idx, "info", "تحميل جلسات ONNX المدمجة في الذاكرة...")
                    shared_models = load_models_from_paths(model_paths)
                models_arg = shared_models

            file_done = 0

            def on_page(k: int, page: Any, _idx=idx, _fp=file_pages, _name=file_path.name) -> None:
                nonlocal file_done
                if self._cancel_requested:
                    raise _UserCancelled()
                file_done = k + 1
                line_count = len(getattr(page, "lines", []) or [])
                src_tag = "رقمي هجين" if any(getattr(ln, "source", "") == "digital" for ln in (page.lines or [])) else "OCR عصبي"
                self._emit_log(_idx, "info", f"الورقة {file_done}/{_fp} ({page.name}): {line_count} سطر [{src_tag}]")
                self.file_progress.emit(_idx, file_done, _fp, f"جاري المسح {file_done}/{_fp}")
                self.global_progress.emit(
                    grand_done + file_done,
                    grand_total_pages,
                    f"ملف {_idx + 1}/{total_files}: {_name} ({file_done}/{_fp})",
                )

            checkpoint_dir = Path(out_dir) / ".sirag-ocr-checkpoint"
            try:
                result = convert(
                    [file_path],
                    out_dir,
                    pages=pages_filter if file_path.suffix.lower() == ".pdf" else None,
                    title=(self.config.title if total_files == 1 else None) or file_path.stem,
                    models=models_arg,
                    model_paths=model_paths,
                    workers=use_workers,
                    page_breaks=self.config.page_breaks,
                    preserve_layout=self.config.preserve_layout,
                    compress_images=self.config.compress_images,
                    force_searchable_pdf=self.config.force_searchable_pdf,
                    hybrid_digital=self.config.hybrid_digital,
                    diacritics_mode=self.config.diacritics_mode,
                    profile=self.config.profile,
                    progress=on_page,
                    checkpoint_dir=checkpoint_dir,
                    cancel=lambda: self._cancel_requested,
                    xlsx=self.config.xlsx,
                )
                if (checkpoint_dir / "checkpoint.json").is_file():
                    shutil.rmtree(checkpoint_dir, ignore_errors=True)

                artifacts = _collect_book_artifacts(result, Path(out_dir))
                preview_text = _read_preview_text(result.text)
                n_pages = len(result.pages)
                self._emit_log(
                    idx,
                    "ok",
                    f"✔ اكتمل تحويل «{file_path.name}» ({n_pages} ورقة) — تم إنتاج {len(artifacts)} ملفات في {out_dir}",
                )
                self.file_finished.emit(
                    idx,
                    {
                        "mode": "book",
                        "text": preview_text,
                        "pages": n_pages,
                        "status_text": f"مكتمل • {n_pages} ورقة",
                        "artifacts": artifacts,
                        "out_dir": Path(out_dir),
                        "is_merged_result": False,
                        "merged_count": 1,
                    },
                )
                ok_count += 1
            except ConversionCancelled:
                raise _UserCancelled() from None
            except _UserCancelled:
                raise
            except Exception as exc:
                self._emit_log(idx, "error", f"✖ فشل تحويل «{file_path.name}»: {exc}")
                self.file_error.emit(idx, str(exc))
                fail_count += 1
            finally:
                grand_done += file_pages

        self.global_progress.emit(grand_total_pages, grand_total_pages, "اكتملت المعالجة.")
        self.batch_finished.emit({"ok": ok_count, "failed": fail_count, "mode": "book"})

    def _run_book_merged(self, model_paths: Any, pages_filter: list[int] | None) -> None:
        from .book.convert import ConversionCancelled, convert

        total_pages = _estimate_total_pages(self.config.inputs, pages_filter)
        out_dir = self.config.output_dir or _output_dir_for_input(self.config.inputs[0], None, multiple=False)
        for i in range(len(self.config.inputs)):
            self.file_started.emit(i, "جاري الدمج...")
        self._active_file_idx = -1
        self._emit_log(
            -1,
            "info",
            f"بدء دمج {len(self.config.inputs)} ملف ({total_pages} ورقة) في كتاب واحد -> {out_dir}",
        )
        self.global_progress.emit(0, total_pages, f"جاري معالجة الكتاب المدمج (0/{total_pages})...")

        def on_page(k: int, page: Any) -> None:
            if self._cancel_requested:
                raise _UserCancelled()
            done = k + 1
            self._emit_log(-1, "info", f"تمت معالجة الورقة {done}/{total_pages}: {page.name}")
            self.global_progress.emit(done, total_pages, f"تمت معالجة الورقة {done} من {total_pages}...")

        checkpoint_dir = Path(out_dir) / ".sirag-ocr-checkpoint"
        try:
            result = convert(
                self.config.inputs,
                out_dir,
                pages=pages_filter,
                title=self.config.title or None,
                model_paths=model_paths,
                workers=max(1, self.config.workers),
                page_breaks=self.config.page_breaks,
                preserve_layout=self.config.preserve_layout,
                compress_images=self.config.compress_images,
                force_searchable_pdf=self.config.force_searchable_pdf,
                hybrid_digital=self.config.hybrid_digital,
                diacritics_mode=self.config.diacritics_mode,
                profile=self.config.profile,
                progress=on_page,
                checkpoint_dir=checkpoint_dir,
                cancel=lambda: self._cancel_requested,
                xlsx=self.config.xlsx,
            )
        except ConversionCancelled:
            raise _UserCancelled() from None
        if (checkpoint_dir / "checkpoint.json").is_file():
            shutil.rmtree(checkpoint_dir, ignore_errors=True)

        artifacts = _collect_book_artifacts(result, Path(out_dir))
        preview_text = _read_preview_text(result.text)
        n_pages = len(result.pages)
        self._emit_log(
            -1,
            "ok",
            f"✔ اكتمل الكتاب المدمج ({n_pages} ورقة) — تم إنتاج {len(artifacts)} ملفات في {out_dir}",
        )
        for i in range(len(self.config.inputs)):
            self.file_finished.emit(
                i,
                {
                    "mode": "book",
                    "text": preview_text,
                    "pages": n_pages,
                    "status_text": f"مدمج • {n_pages} ورقة",
                    "artifacts": artifacts,
                    "out_dir": Path(out_dir),
                    "is_merged_result": True,
                    "merged_count": len(self.config.inputs),
                },
            )
        self.global_progress.emit(total_pages, total_pages, "اكتمل التحويل المدمج بنجاح!")
        self.batch_finished.emit({"ok": len(self.config.inputs), "failed": 0, "mode": "book", "merged": True})


# ---------------------------------------------------------------- Modern SIRAG Fluent QSS

STYLESHEET = """
QMainWindow, QDialog {
    background-color: #F4F1E8;
    color: #1A2721;
    font-family: "Segoe UI", "Cairo", "Tahoma", sans-serif;
    font-size: 9.5pt;
}
QWidget {
    font-family: "Segoe UI", "Cairo", "Tahoma", sans-serif;
}
QLabel {
    background: transparent;
    color: #1A2721;
}
QWidget#TransparentWrap, QScrollArea#TransparentWrap {
    background: transparent;
    border: none;
}

/* Header Bar */
QFrame#HeaderBar {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #052620, stop:0.65 #062F28, stop:1 #0B4D2C);
    border-bottom: 2px solid #C08A14;
    border-radius: 14px;
}
QLabel#HeaderTitle {
    color: #F8F5E9;
    font-size: 13.5pt;
    font-weight: 700;
}
QLabel#VersionPill {
    background-color: rgba(231, 185, 75, 0.18);
    color: #E7B94B;
    border: 1px solid #C08A14;
    border-radius: 9px;
    padding: 2px 8px;
    font-size: 8.5pt;
    font-weight: 700;
}
QLabel#HeaderSub {
    color: #B7D3C6;
    font-size: 8.5pt;
}
QPushButton#HeaderChip {
    background-color: rgba(255, 255, 255, 0.09);
    color: #F8F5E9;
    border: 1px solid rgba(231, 185, 75, 0.48);
    border-radius: 9px;
    padding: 5px 12px;
    min-height: 22px;
    font-size: 8.8pt;
    font-weight: 600;
}
QPushButton#HeaderChip:hover {
    background-color: rgba(231, 185, 75, 0.22);
    border-color: #E7B94B;
}

/* Elevated Surface Cards */
QFrame#Card {
    background-color: #FFFFFF;
    border: 1px solid #E2DDD0;
    border-radius: 14px;
}
QFrame#PropRow {
    background-color: #FFFFFF;
    border: 1px solid #E6E1D5;
    border-radius: 11px;
}
QFrame#HwCard {
    background-color: #EDF5F0;
    border: 1px solid #B9D8C8;
    border-radius: 12px;
}
QFrame#ContextBanner {
    background-color: #FAF8F2;
    border: 1px solid #E2DDD0;
    border-radius: 10px;
}
QLabel#SectionTitle {
    color: #062F28;
    font-size: 10pt;
    font-weight: 700;
}
QLabel#FieldLabel {
    color: #3B4E45;
    font-size: 8.9pt;
    font-weight: 600;
}
QLabel#HintLabel {
    color: #6B7E75;
    font-size: 8.2pt;
}

/* Always-accessible Drop Strip */
QFrame#DropStrip {
    background-color: #FAF8F2;
    border: 1.5px dashed #C08A14;
    border-radius: 10px;
}
QFrame#DropStrip:hover {
    background-color: #F2F8F4;
    border-color: #0B4D2C;
}

/* Clean Vertical-Only File Queue */
QListWidget#CleanFileList {
    background: transparent;
    border: none;
    outline: 0;
}
QListWidget#CleanFileList::item {
    background: transparent;
    border: none;
    padding: 0px;
    margin: 0px;
}
QListWidget#CleanFileList::item:selected {
    background: transparent;
}
QFrame#FileItemCard {
    background-color: #FFFFFF;
    border: 1px solid #E4DFD3;
    border-radius: 10px;
}
QFrame#FileItemCard:hover {
    border-color: #C08A14;
    background-color: #FCFBF7;
}
QFrame#FileItemCard[selected="true"] {
    background-color: #E9F6EF;
    border: 1.5px solid #0B4D2C;
}
QPushButton#RowRemoveBtn {
    background: transparent;
    color: #8C9B94;
    border: none;
    border-radius: 6px;
    font-size: 12pt;
    font-weight: 700;
    padding: 0;
}
QPushButton#RowRemoveBtn:hover {
    background-color: #FEE2E2;
    color: #B91C1C;
}
QPushButton#RowRemoveBtn:disabled {
    color: #D2D8D5;
}

/* Splitter Handle */
QSplitter::handle {
    background: transparent;
    width: 8px;
}

/* Modern Segmented Pill Controls */
QFrame#SegContainer {
    background-color: #EFECE3;
    border: 1px solid #DDD7C7;
    border-radius: 10px;
}
QPushButton#SegBtn {
    background: transparent;
    color: #41554C;
    border: none;
    border-radius: 7px;
    padding: 6px 8px;
    font-size: 8.6pt;
    font-weight: 600;
}
QPushButton#SegBtn:hover {
    color: #062F28;
    background-color: rgba(11, 77, 44, 0.08);
}
QPushButton#SegBtn:checked {
    background-color: #0B4D2C;
    color: #F8F5E9;
    font-weight: 700;
}

/* Clean Inputs */
QLineEdit {
    background-color: #FAF9F5;
    border: 1px solid #D5CFC0;
    border-radius: 9px;
    padding: 5px 10px;
    color: #1A2721;
    font-size: 8.8pt;
    min-height: 18px;
}
QLineEdit:focus {
    background-color: #FFFFFF;
    border: 1.5px solid #0B4D2C;
}

/* Stepper */
QFrame#StepperBox {
    background-color: #EFECE3;
    border: 1px solid #DDD7C7;
    border-radius: 9px;
}
QPushButton#StepBtn {
    background-color: #FFFFFF;
    color: #062F28;
    border: 1px solid #D5CFC0;
    border-radius: 6px;
    font-weight: 700;
    font-size: 11pt;
    padding: 0;
}
QPushButton#StepBtn:hover {
    background-color: #0B4D2C;
    color: #FFFFFF;
    border-color: #0B4D2C;
}
QPushButton#StepBtn:disabled {
    background-color: #F3F0E8;
    color: #A0ACA6;
    border-color: #E2DDD0;
}

/* Modern Buttons */
QPushButton#PrimaryBtn {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0B4D2C, stop:1 #0F663B);
    color: #F8F5E9;
    border: 1.5px solid #C08A14;
    border-radius: 11px;
    padding: 10px 16px;
    font-size: 10.2pt;
    font-weight: 700;
}
QPushButton#PrimaryBtn:hover {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #062F28, stop:1 #0B4D2C);
    border-color: #E7B94B;
}
QPushButton#PrimaryBtn:disabled {
    background: #A7BAB1;
    border-color: #C7D1CC;
    color: #F5F7F6;
}
QPushButton#TonalBtn {
    background-color: #EDF5F0;
    color: #0B4D2C;
    border: 1px solid #C2DCD0;
    border-radius: 9px;
    padding: 5px 10px;
    font-size: 8.5pt;
    font-weight: 600;
}
QPushButton#TonalBtn:hover {
    background-color: #DCECE4;
    border-color: #0B4D2C;
}
QPushButton#TonalBtn:disabled {
    background-color: #F3F5F4;
    color: #96A69E;
    border-color: #DCE2DF;
}
QPushButton#GhostBtn {
    background-color: #FFFFFF;
    color: #364940;
    border: 1px solid #D8D2C3;
    border-radius: 9px;
    padding: 5px 10px;
    font-size: 8.5pt;
    font-weight: 600;
}
QPushButton#GhostBtn:hover {
    background-color: #F4F1E8;
    border-color: #C08A14;
    color: #062F28;
}
QPushButton#GhostBtn:disabled {
    color: #A6B0AB;
    background-color: #F7F5EF;
}
QPushButton#DangerBtn {
    background-color: #FEF2F2;
    color: #B91C1C;
    border: 1px solid #FCA5A5;
    border-radius: 11px;
    padding: 10px 14px;
    font-weight: 700;
    font-size: 9.5pt;
}
QPushButton#DangerBtn:hover {
    background-color: #FEE2E2;
}
QPushButton#ArtifactCardBtn {
    background-color: #F6FBF8;
    color: #062F28;
    border: 1px solid #C5DDD1;
    border-radius: 10px;
    text-align: right;
}
QPushButton#ArtifactCardBtn:hover {
    background-color: #E5F4EC;
    border-color: #C08A14;
}

/* Slim Progress Bar */
QProgressBar {
    background-color: #E8E3D6;
    border: none;
    border-radius: 5px;
    height: 9px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0B4D2C, stop:1 #E7B94B);
    border-radius: 5px;
}

/* Text Preview & Dark Log Console */
QPlainTextEdit#PreviewEdit {
    background-color: #FCFBF8;
    border: 1px solid #E5E0D3;
    border-radius: 10px;
    padding: 10px 12px;
    color: #16221C;
    selection-background-color: #CBE7D8;
}
QTextEdit#LogConsole {
    background-color: #0D1E19;
    border: 1px solid #1C3F33;
    border-radius: 10px;
    padding: 8px 10px;
    color: #D8EAE0;
    selection-background-color: #1D5E44;
}

/* Modern Slim Floating Scrollbars */
QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 4px 1px 4px 1px;
}
QScrollBar::handle:vertical {
    background: #CFC8B8;
    border-radius: 3px;
    min-height: 28px;
}
QScrollBar::handle:vertical:hover {
    background: #0B4D2C;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background: none;
    height: 0px;
    border: none;
}
QScrollBar:horizontal {
    background: transparent;
    height: 7px;
    margin: 1px 4px 1px 4px;
}
QScrollBar::handle:horizontal {
    background: #CFC8B8;
    border-radius: 3px;
    min-width: 28px;
}
QScrollBar::handle:horizontal:hover {
    background: #0B4D2C;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {
    background: none;
    width: 0px;
    border: none;
}
"""


def _find_asset(filename: str) -> Path | None:
    candidates: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "sirag_ocr_assets" / filename)
    root = Path(__file__).resolve().parents[2]
    candidates.append(root / "assets" / "branding" / filename)
    candidates.append(root / "packaging" / filename)
    for c in candidates:
        if c.is_file():
            return c
    return None


# ---------------------------------------------------------------- Main Window


class SiragOCRMainWindow(QMainWindow):
    def __init__(self, initial_files: list[str] | None = None) -> None:
        super().__init__()
        self.setWindowTitle(f"{APP_NAME_AR}  |  {APP_NAME} v{__version__}")
        self.resize(1080, 700)
        self.setMinimumSize(900, 620)
        self.setAcceptDrops(True)

        self._hw: HardwareProfile = detect_hardware()
        self._opts, saved_diacritics = load_saved_options(self._hw)
        self._items: list[FileJobState] = []
        self._row_widgets: list[FileRowWidget] = []
        self._global_logs: list[tuple[str, str, str]] = []
        self._selected_idx: int = -1
        self._log_filter: str = "file"  # "file" | "all"
        self._preview_font_pt: int = 13

        self._custom_out_dir: Path | None = None
        self._worker: OcrWorker | None = None
        self._start_time: float = 0.0

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        self._load_app_icon()
        self._build_ui()
        self.seg_diacritics.set_value(saved_diacritics, emit=False)
        self.seg_multi_mode.set_value(self._opts.multi_file_mode, emit=False)
        self._update_props_summary()
        self._refresh_offline_badge()
        self._render_selected_file()

        if initial_files:
            self._add_paths([Path(p) for p in initial_files])

    def _load_app_icon(self) -> None:
        for fname in ("sirag_ocr.ico", "sirag-ocr-emblem-512.png", "sirag_ocr_logo.png", "sirag-ocr-emblem.svg"):
            p = _find_asset(fname)
            if p is not None:
                self.setWindowIcon(QIcon(str(p)))
                break

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(14, 12, 14, 14)
        outer.setSpacing(10)

        # ---- 1. Branded Header Bar (with Official SIRAG Emblem) ----
        header = QFrame()
        header.setObjectName("HeaderBar")
        header.setFixedHeight(68)
        _apply_shadow(header, blur=16, y_off=2, alpha=35)
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(14, 8, 14, 8)
        h_lay.setSpacing(12)

        logo_path = (
            _find_asset("sirag-ocr-emblem-512.png")
            or _find_asset("sirag_ocr_logo.png")
            or _find_asset("sirag-ocr-emblem.svg")
        )
        if logo_path is not None:
            lbl_logo = QLabel()
            pix = QPixmap(str(logo_path)).scaled(
                44, 44, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_logo.setPixmap(pix)
            h_lay.addWidget(lbl_logo)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        t_row = QHBoxLayout()
        t_row.setSpacing(8)
        lbl_title = QLabel(f"{APP_NAME_AR}")
        lbl_title.setObjectName("HeaderTitle")
        lbl_ver = QLabel(f"v{__version__}")
        lbl_ver.setObjectName("VersionPill")
        t_row.addWidget(lbl_title)
        t_row.addWidget(lbl_ver)
        t_row.addStretch(1)

        lbl_sub = QLabel("SIRAG Arabic OCR • محرك عربي عصبي أوفلاين • تخطيط 1-إلى-1 وحفظ التشكيل")
        lbl_sub.setObjectName("HeaderSub")
        title_col.addLayout(t_row)
        title_col.addWidget(lbl_sub)
        h_lay.addLayout(title_col, 1)

        self.btn_settings_top = QPushButton("الإعدادات")
        self.btn_settings_top.setObjectName("HeaderChip")
        self.btn_settings_top.setIcon(_svg_icon("settings", "#E7B94B", 15))
        self.btn_settings_top.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_settings_top.clicked.connect(self._open_settings)
        h_lay.addWidget(self.btn_settings_top)

        self.btn_offline_badge = QPushButton("أوفلاين 8/8")
        self.btn_offline_badge.setObjectName("HeaderChip")
        self.btn_offline_badge.setIcon(_svg_icon("check_shield", "#8EF0B5", 15))
        self.btn_offline_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_offline_badge.clicked.connect(self._show_models_dialog)
        h_lay.addWidget(self.btn_offline_badge)

        self.btn_about_top = QPushButton("عن البرنامج")
        self.btn_about_top.setObjectName("HeaderChip")
        self.btn_about_top.setIcon(_svg_icon("info", "#E7B94B", 15))
        self.btn_about_top.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_about_top.clicked.connect(self._open_about)
        h_lay.addWidget(self.btn_about_top)
        outer.addWidget(header)

        # ---- 2. Resizable 2-Column Master-Detail Workspace ----
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        outer.addWidget(splitter, 1)

        # === RIGHT COLUMN: File Queue & Essential Controls ===
        ctrl_wrap = QWidget()
        ctrl_wrap.setMinimumWidth(370)
        ctrl_col = QVBoxLayout(ctrl_wrap)
        ctrl_col.setContentsMargins(0, 0, 0, 0)
        ctrl_col.setSpacing(10)

        # Card A: File Queue Card (Always-visible drop strip + spacious vertical list, ZERO horizontal scroll)
        files_card = QFrame()
        files_card.setObjectName("Card")
        _apply_shadow(files_card, blur=14, y_off=2, alpha=16)
        fc = QVBoxLayout(files_card)
        fc.setContentsMargins(12, 10, 12, 10)
        fc.setSpacing(8)

        fh = QHBoxLayout()
        lbl_f = QLabel("قائمة الملفات")
        lbl_f.setObjectName("SectionTitle")
        self.lbl_file_count = QLabel("لم تُضف ملفات بعد")
        self.lbl_file_count.setObjectName("HintLabel")
        fh.addWidget(lbl_f)
        fh.addStretch(1)
        fh.addWidget(self.lbl_file_count)
        fc.addLayout(fh)

        self.drop_strip = DropStrip()
        self.drop_strip.clicked_add.connect(self._browse_files)
        fc.addWidget(self.drop_strip)

        f_btns = QHBoxLayout()
        f_btns.setSpacing(5)
        self.btn_add_files = QPushButton("إضافة ملفات")
        self.btn_add_files.setObjectName("TonalBtn")
        self.btn_add_files.setIcon(_svg_icon("file_plus", "#0B4D2C", 14))
        self.btn_add_files.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_files.clicked.connect(self._browse_files)

        self.btn_paste = QPushButton("لصق صورة")
        self.btn_paste.setObjectName("GhostBtn")
        self.btn_paste.setToolTip("لصق لقطة شاشة أو صورة مباشرة من الحافظة (Ctrl+V)")
        self.btn_paste.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_paste.clicked.connect(self._paste_clipboard_image)

        self.btn_snip = QPushButton("اقتطاع شاشة")
        self.btn_snip.setObjectName("GhostBtn")
        self.btn_snip.setToolTip("اقتطاع منطقة نص عربي أو معادلة رياضية من الشاشة ونسخها فوراً (Ctrl+Shift+S)")
        self.btn_snip.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_snip.clicked.connect(self._start_screen_snip)

        self.btn_dir = QPushButton("مجلد")
        self.btn_dir.setObjectName("GhostBtn")
        self.btn_dir.setIcon(_svg_icon("folder", "#364940", 14))
        self.btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_dir.clicked.connect(self._browse_folder)

        self.btn_clr = QPushButton("مسح الكل")
        self.btn_clr.setObjectName("GhostBtn")
        self.btn_clr.setIcon(_svg_icon("trash", "#64748B", 13))
        self.btn_clr.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clr.clicked.connect(self._clear_files)

        f_btns.addWidget(self.btn_add_files, 1)
        f_btns.addWidget(self.btn_snip)
        f_btns.addWidget(self.btn_paste)
        f_btns.addWidget(self.btn_dir)
        f_btns.addWidget(self.btn_clr)
        fc.addLayout(f_btns)

        self.queue_stack = QStackedWidget()
        # Empty queue placeholder
        empty_q = QLabel("أضف ملف PDF أو أكثر (أو صوراً) ثم اضغط على أي ملف في القائمة لعرض نتائجه ومعاينته هنا.")
        empty_q.setAlignment(Qt.AlignmentFlag.AlignCenter)
        empty_q.setWordWrap(True)
        empty_q.setStyleSheet(
            "background-color: #FAF9F5; color: #73867D; border: 1px solid #EAE5D8;"
            "border-radius: 10px; padding: 14px; font-size: 8.4pt;"
        )
        self.queue_stack.addWidget(empty_q)

        # Clean vertical-only file list
        self.file_list = QListWidget()
        self.file_list.setObjectName("CleanFileList")
        self.file_list.setSelectionMode(QListWidget.SelectionMode.SingleSelection)
        self.file_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.file_list.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.file_list.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.file_list.setSpacing(4)
        self.file_list.currentRowChanged.connect(self._on_file_selected)
        self.queue_stack.addWidget(self.file_list)
        fc.addWidget(self.queue_stack, 1)

        # Multi-file behavior toggle
        mf_row = QHBoxLayout()
        mf_row.setSpacing(6)
        l_mf = QLabel("عند تعدد الملفات:")
        l_mf.setObjectName("FieldLabel")
        self.seg_multi_mode = SegmentedControl([("مخرجات لكل ملف", "separate"), ("دمج ككتاب واحد", "merged")])
        self.seg_multi_mode.changed.connect(self._on_multi_mode_changed)
        mf_row.addWidget(l_mf)
        mf_row.addWidget(self.seg_multi_mode, 1)
        fc.addLayout(mf_row)

        ctrl_col.addWidget(files_card, 1)

        self._paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self._paste_shortcut.activated.connect(self._paste_clipboard_image)
        self._snip_shortcut = QShortcut(QKeySequence("Ctrl+Shift+S"), self)
        self._snip_shortcut.activated.connect(self._start_screen_snip)

        # Card B: Essential Quick Options
        opt_card = QFrame()
        opt_card.setObjectName("Card")
        _apply_shadow(opt_card, blur=14, y_off=2, alpha=16)
        oc = QVBoxLayout(opt_card)
        oc.setContentsMargins(12, 10, 12, 10)
        oc.setSpacing(8)

        r1 = QHBoxLayout()
        l_diac = QLabel("التشكيل:")
        l_diac.setObjectName("FieldLabel")
        l_diac.setFixedWidth(58)
        self.seg_diacritics = SegmentedControl([("حفظ التشكيل", "preserve"), ("بدون تشكيل", "strip")])
        self.seg_diacritics.changed.connect(lambda _v: save_options(self._opts, self.seg_diacritics.value()))
        r1.addWidget(l_diac)
        r1.addWidget(self.seg_diacritics, 1)
        oc.addLayout(r1)

        r2 = QHBoxLayout()
        l_pg = QLabel("الأوراق:")
        l_pg.setObjectName("FieldLabel")
        l_pg.setFixedWidth(58)
        self.seg_pages = SegmentedControl([("كل الأوراق", "all"), ("نطاق محدد", "range")])
        self.seg_pages.changed.connect(self._on_pages_mode_changed)
        r2.addWidget(l_pg)
        r2.addWidget(self.seg_pages, 1)
        oc.addLayout(r2)

        self.range_box = QWidget()
        self.range_box.setObjectName("TransparentWrap")
        rb_lay = QVBoxLayout(self.range_box)
        rb_lay.setContentsMargins(0, 1, 0, 1)
        rb_lay.setSpacing(4)
        rb_inputs = QHBoxLayout()
        rb_inputs.setSpacing(6)
        self.edit_from = QLineEdit()
        self.edit_from.setFixedHeight(30)
        self.edit_from.setPlaceholderText("من ورقة (مثلاً 1)")
        self.edit_to = QLineEdit()
        self.edit_to.setFixedHeight(30)
        self.edit_to.setPlaceholderText("إلى ورقة (مثلاً 20)")
        rb_inputs.addWidget(self.edit_from, 1)
        lbl_dash = QLabel("—")
        lbl_dash.setObjectName("HintLabel")
        rb_inputs.addWidget(lbl_dash)
        rb_inputs.addWidget(self.edit_to, 1)
        rb_hint = QLabel("العدّ حسب ترتيب أوراق الملف بدءاً من الورقة 1 (شاملةً الغلاف)")
        rb_hint.setObjectName("HintLabel")
        rb_hint.setWordWrap(True)
        rb_lay.addLayout(rb_inputs)
        rb_lay.addWidget(rb_hint)
        self.range_box.setVisible(False)
        oc.addWidget(self.range_box)

        r3 = QHBoxLayout()
        r3.setSpacing(6)
        l_save = QLabel("الحفظ:")
        l_save.setObjectName("FieldLabel")
        l_save.setFixedWidth(58)
        self.lbl_save_path = ElidedLabel("بجانب كل ملف تلقائياً", Qt.TextElideMode.ElideMiddle)
        self.lbl_save_path.setObjectName("HintLabel")
        self.btn_change_out = QPushButton("تغيير")
        self.btn_change_out.setObjectName("GhostBtn")
        self.btn_change_out.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_change_out.clicked.connect(self._browse_output_dir)
        r3.addWidget(l_save)
        r3.addWidget(self.lbl_save_path, 1)
        r3.addWidget(self.btn_change_out)
        oc.addLayout(r3)

        summary_row = QHBoxLayout()
        summary_row.setSpacing(6)
        self.lbl_props_summary = QLabel()
        self.lbl_props_summary.setStyleSheet(
            "background-color: #F2F7F4; color: #0B4D2C; border: 1px solid #D5E6DD;"
            "border-radius: 8px; padding: 6px 9px; font-size: 8.1pt; font-weight: 600;"
        )
        self.lbl_props_summary.setWordWrap(True)
        summary_row.addWidget(self.lbl_props_summary, 1)
        oc.addLayout(summary_row)

        ctrl_col.addWidget(opt_card)

        # Action Row (Hero CTA + Stop)
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.btn_start = QPushButton("بدء التحويل والمسح الآن")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.setIcon(_svg_icon("play", "#E7B94B", 16))
        self.btn_start.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start.setMinimumHeight(44)
        _apply_shadow(self.btn_start, blur=16, y_off=3, alpha=45)
        self.btn_start.clicked.connect(self._start_job)

        self.btn_stop = QPushButton("إيقاف")
        self.btn_stop.setObjectName("DangerBtn")
        self.btn_stop.setIcon(_svg_icon("stop", "#B91C1C", 14))
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.setMinimumHeight(44)
        self.btn_stop.setVisible(False)
        self.btn_stop.clicked.connect(self._stop_job)

        act_row.addWidget(self.btn_start, 1)
        act_row.addWidget(self.btn_stop)
        ctrl_col.addLayout(act_row)

        splitter.addWidget(ctrl_wrap)

        # === LEFT COLUMN: Per-File Results, Preview & Live Logs ===
        res_card = QFrame()
        res_card.setObjectName("Card")
        res_card.setMinimumWidth(460)
        _apply_shadow(res_card, blur=14, y_off=2, alpha=16)
        rl = QVBoxLayout(res_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(9)

        # Top Global Status + Progress Strip
        st_row = QHBoxLayout()
        self.lbl_status = QLabel("جاهز للعمل — أضف ملف PDF أو صوراً واضغط «بدء التحويل والمسح الآن».")
        self.lbl_status.setStyleSheet("color: #062F28; font-weight: 600; font-size: 9pt;")
        self.lbl_status.setWordWrap(True)
        self.lbl_elapsed = QLabel("00:00")
        self.lbl_elapsed.setObjectName("HintLabel")
        st_row.addWidget(self.lbl_status, 1)
        st_row.addWidget(self.lbl_elapsed)
        rl.addLayout(st_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        rl.addWidget(self.progress)

        # Selected File Context Banner (Clearly shows WHICH file's outputs/preview are shown)
        self.context_banner = QFrame()
        self.context_banner.setObjectName("ContextBanner")
        cb_lay = QHBoxLayout(self.context_banner)
        cb_lay.setContentsMargins(11, 7, 11, 7)
        cb_lay.setSpacing(8)
        cb_txt = QVBoxLayout()
        cb_txt.setSpacing(1)
        cb_lbl = QLabel("الملف المعروض حالياً:")
        cb_lbl.setStyleSheet("background: transparent; color: #6B7E75; font-size: 7.8pt;")
        self.lbl_selected_name = ElidedLabel("لم يتم تحديد ملف بعد", Qt.TextElideMode.ElideMiddle)
        self.lbl_selected_name.setStyleSheet(
            "background: transparent; color: #062F28; font-weight: 700; font-size: 9.1pt;"
        )
        cb_txt.addWidget(cb_lbl)
        cb_txt.addWidget(self.lbl_selected_name)
        cb_lay.addLayout(cb_txt, 1)

        self.lbl_selected_badge = QLabel("بانتظار ملفات")
        self.lbl_selected_badge.setStyleSheet(
            "background-color: #EFECE3; color: #4B5E55; border-radius: 9px;"
            "padding: 3px 10px; font-size: 8pt; font-weight: 700;"
        )
        cb_lay.addWidget(self.lbl_selected_badge)
        rl.addWidget(self.context_banner)

        # Modern Pill Tab Switcher
        self.tab_switcher = SegmentedControl(
            [("الملفات الناتجة", "files"), ("المعاينة النصية", "preview"), ("سجل العمليات", "log")]
        )
        self.tab_switcher.changed.connect(self._on_tab_switched)
        rl.addWidget(self.tab_switcher)

        self.view_stack = QStackedWidget()
        rl.addWidget(self.view_stack, 1)

        # ---- View 0: Output Files for Selected File ----
        v_files = QWidget()
        v_files.setObjectName("TransparentWrap")
        vf_lay = QVBoxLayout(v_files)
        vf_lay.setContentsMargins(0, 4, 0, 0)
        vf_lay.setSpacing(8)

        self.lbl_out_summary = ElidedLabel(
            "بعد تحويل أي ملف ستظهر هنا جميع ملفاته الناتجة للفتح المباشر (Word 1:1، PDF، Excel، HTML، EPUB، TXT).",
            Qt.TextElideMode.ElideMiddle,
        )
        self.lbl_out_summary.setStyleSheet(
            "background-color: #FAF9F5; color: #52665D; border: 1px solid #EAE5D8;"
            "border-radius: 8px; padding: 6px 10px; font-size: 8.2pt;"
        )
        vf_lay.addWidget(self.lbl_out_summary)

        art_scroll = QScrollArea()
        art_scroll.setObjectName("TransparentWrap")
        art_scroll.setWidgetResizable(True)
        art_scroll.setFrameShape(QFrame.Shape.NoFrame)
        art_body = QWidget()
        art_body.setObjectName("TransparentWrap")
        art_v = QVBoxLayout(art_body)
        art_v.setContentsMargins(0, 2, 2, 2)
        art_v.setSpacing(8)

        self.artifacts_grid = QGridLayout()
        self.artifacts_grid.setSpacing(8)
        art_v.addLayout(self.artifacts_grid)

        self.lbl_artifacts_empty = QLabel(
            "اختر ملفاً مكتملاً من القائمة على اليمين لعرض ملفاته الناتجة هنا وفتحها بنقرة واحدة."
        )
        self.lbl_artifacts_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_artifacts_empty.setWordWrap(True)
        self.lbl_artifacts_empty.setStyleSheet(
            "background-color: #FAF9F5; color: #6B7E75; border: 1px dashed #D8D2C3;"
            "border-radius: 10px; padding: 24px 16px; font-size: 8.6pt;"
        )
        art_v.addWidget(self.lbl_artifacts_empty)
        art_v.addStretch(1)
        art_scroll.setWidget(art_body)
        vf_lay.addWidget(art_scroll, 1)

        self.btn_open_folder = QPushButton("فتح مجلد مخرجات هذا الملف في المستكشف")
        self.btn_open_folder.setObjectName("TonalBtn")
        self.btn_open_folder.setIcon(_svg_icon("open_ext", "#0B4D2C", 15))
        self.btn_open_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._open_selected_out_folder)
        vf_lay.addWidget(self.btn_open_folder)
        self.view_stack.addWidget(v_files)

        # ---- View 1: Text Preview for Selected File (with Search & Font Size) ----
        v_prev = QWidget()
        v_prev.setObjectName("TransparentWrap")
        vp_lay = QVBoxLayout(v_prev)
        vp_lay.setContentsMargins(0, 4, 0, 0)
        vp_lay.setSpacing(7)

        prev_bar = QHBoxLayout()
        prev_bar.setSpacing(6)
        self.edit_preview_search = QLineEdit()
        self.edit_preview_search.setPlaceholderText("ابحث داخل نص هذا الملف...")
        self.edit_preview_search.textChanged.connect(self._highlight_preview_search)
        self.lbl_search_hits = QLabel("")
        self.lbl_search_hits.setObjectName("HintLabel")
        btn_font_down = QPushButton("أ-")
        btn_font_down.setObjectName("GhostBtn")
        btn_font_down.setFixedWidth(34)
        btn_font_down.setToolTip("تصغير خط المعاينة")
        btn_font_down.clicked.connect(lambda: self._adjust_preview_font(-1))
        btn_font_up = QPushButton("أ+")
        btn_font_up.setObjectName("GhostBtn")
        btn_font_up.setFixedWidth(34)
        btn_font_up.setToolTip("تكبير خط المعاينة")
        btn_font_up.clicked.connect(lambda: self._adjust_preview_font(1))
        prev_bar.addWidget(self.edit_preview_search, 1)
        prev_bar.addWidget(self.lbl_search_hits)
        prev_bar.addWidget(btn_font_down)
        prev_bar.addWidget(btn_font_up)
        vp_lay.addLayout(prev_bar)

        self.txt_preview = QPlainTextEdit()
        self.txt_preview.setObjectName("PreviewEdit")
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setPlaceholderText("سيظهر النص العربي المستخرج للملف المحدد هنا فور اكتمال معالجته...")
        self._apply_preview_font()
        vp_lay.addWidget(self.txt_preview, 1)

        p_btns = QHBoxLayout()
        p_btns.setSpacing(6)
        self.btn_copy_preview = QPushButton("نسخ نص هذا الملف")
        self.btn_copy_preview.setObjectName("TonalBtn")
        self.btn_copy_preview.setIcon(_svg_icon("copy", "#0B4D2C", 14))
        self.btn_copy_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_copy_preview.clicked.connect(self._copy_preview)

        self.btn_save_preview = QPushButton("حفظ كملف (.txt)")
        self.btn_save_preview.setObjectName("GhostBtn")
        self.btn_save_preview.setIcon(_svg_icon("save", "#364940", 14))
        self.btn_save_preview.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_save_preview.clicked.connect(self._save_preview_txt)

        p_btns.addWidget(self.btn_copy_preview)
        p_btns.addWidget(self.btn_save_preview)
        p_btns.addStretch(1)
        vp_lay.addLayout(p_btns)
        self.view_stack.addWidget(v_prev)

        # ---- View 2: Live Operation Log ----
        v_log = QWidget()
        v_log.setObjectName("TransparentWrap")
        vl_lay = QVBoxLayout(v_log)
        vl_lay.setContentsMargins(0, 4, 0, 0)
        vl_lay.setSpacing(7)

        log_bar = QHBoxLayout()
        log_bar.setSpacing(6)
        self.seg_log_filter = SegmentedControl([("سجل الملف المحدد", "file"), ("كل العمليات", "all")])
        self.seg_log_filter.changed.connect(self._on_log_filter_changed)
        btn_copy_log = QPushButton("نسخ السجل")
        btn_copy_log.setObjectName("GhostBtn")
        btn_copy_log.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy_log.clicked.connect(self._copy_log)
        log_bar.addWidget(self.seg_log_filter)
        log_bar.addStretch(1)
        log_bar.addWidget(btn_copy_log)
        vl_lay.addLayout(log_bar)

        self.txt_log = QTextEdit()
        self.txt_log.setObjectName("LogConsole")
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Consolas", 9))
        vl_lay.addWidget(self.txt_log, 1)
        self.view_stack.addWidget(v_log)

        # Start on Output Files tab so outputs are front and center
        self.tab_switcher.set_value("files", emit=True)
        splitter.addWidget(res_card)
        splitter.setSizes([410, 640])

    # ---------------- UI State & Dialogs ----------------

    def _on_tab_switched(self, key: str) -> None:
        idx = {"files": 0, "preview": 1, "log": 2}.get(key, 0)
        self.view_stack.setCurrentIndex(idx)

    def _on_pages_mode_changed(self, mode: str) -> None:
        self.range_box.setVisible(mode == "range")

    def _on_multi_mode_changed(self, mode: str) -> None:
        self._opts.multi_file_mode = mode
        save_options(self._opts, self.seg_diacritics.value())
        self._refresh_save_path_label()

    def _on_log_filter_changed(self, mode: str) -> None:
        self._log_filter = mode
        self._render_logs_view()

    def _open_settings(self) -> None:
        dlg = SettingsDialog(self._opts, self, hw=self._hw)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            dlg.apply_to(self._opts)
            save_options(self._opts, self.seg_diacritics.value())
            self._update_props_summary()
            self._refresh_offline_badge()

    def _open_about(self) -> None:
        dlg = AboutDialog(self)
        dlg.exec()

    def _update_props_summary(self) -> None:
        eff_w = self._opts.effective_workers(self._hw)
        parts = [f"نموذج {self._opts.version}"]
        if self._opts.mode == "lines":
            parts.append("سطور منفردة")
        elif self._opts.mode == "image":
            parts.append("صورة لنص (سريع)")
        else:
            if self._opts.profile:
                prof_ar = {
                    "academic": "أكاديمي (معادلات+مراجع)",
                    "strict": "صارم 1:1",
                    "visual": "بصري",
                    "reflow": "تدفق",
                }.get(self._opts.profile, self._opts.profile)
                parts.append(f"تخطيط {prof_ar}")
            elif self._opts.preserve_layout:
                parts.append("نسق 1-إلى-1")
            if self._opts.hybrid_digital and self._opts.profile != "visual":
                parts.append("هجين ذكي")
            if self._opts.xlsx:
                parts.append("Excel")
        if self._opts.tta:
            parts.append("TTA دقة قصوى")
        perf_ar = {"auto": f"تلقائي ({eff_w})", "eco": f"هادئ ({eff_w})", "max": f"أقصى سرعة ({eff_w})"}.get(
            self._opts.perf_mode, f"{eff_w} مسارات"
        )
        parts.append(perf_ar)
        self.lbl_props_summary.setText("الإعدادات النشطة: " + " • ".join(parts))

    def _refresh_offline_badge(self) -> None:
        inv = bundled_inventory()
        onnx_keys = [k for k in inv if k.endswith(".onnx")]
        total_onnx = len(onnx_keys)
        present = sum(1 for k in onnx_keys if inv[k])
        eff_w = self._opts.effective_workers(self._hw)
        if present >= 6:
            self.btn_offline_badge.setText(f"أوفلاين ({present}/{total_onnx}) • {eff_w} مسارات")
        else:
            self.btn_offline_badge.setText(f"وضع الشبكة • {eff_w} مسارات")

    def _show_models_dialog(self) -> None:
        root = bundled_model_dir()
        inv = bundled_inventory(root)
        lines = [
            f"العتاد المكتشف: {self._hw.summary_ar()}",
            f"المسارات المتوازية المفعّلة: {self._opts.effective_workers(self._hw)} (الحد الآمن: {self._hw.max_safe_workers})",
            "",
            f"مسار النماذج: {root or 'Hugging Face Hub (أونلاين)'}",
            "",
        ]
        for rel, ok in inv.items():
            lines.append(f"{'✔' if ok else '✖'}  {rel}")
        QMessageBox.information(self, "النماذج العصبية والعتاد — سِرَاج للتعرف الضوئي العربي", "\n".join(lines))

    # ---------------- Drag & Drop + File Queue Management ----------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self._add_paths(paths)

    def _add_paths(self, paths: list[Path]) -> None:
        existing = {it.path for it in self._items}
        added = 0
        for p in paths:
            candidates = sorted(p.iterdir()) if p.is_dir() else [p]
            for child in candidates:
                if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES and child not in existing:
                    ftype, meta = _describe_input_file(child)
                    state = FileJobState(path=child, file_type=ftype, meta_text=meta)
                    self._items.append(state)
                    existing.add(child)
                    self._append_queue_row(state)
                    added += 1

        self._sync_queue_ui()
        if added and self._selected_idx < 0 and self._items:
            self.file_list.setCurrentRow(0)
        self._refresh_save_path_label()

    def _append_queue_row(self, state: FileJobState) -> None:
        item = QListWidgetItem(self.file_list)
        item.setSizeHint(QSize(0, 62))
        row_widget = FileRowWidget(state)
        row_widget.remove_clicked.connect(self._remove_file_by_path)
        self.file_list.addItem(item)
        self.file_list.setItemWidget(item, row_widget)
        self._row_widgets.append(row_widget)

    def _remove_file_by_path(self, path: Path) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        idx = next((i for i, st in enumerate(self._items) if st.path == path), -1)
        if idx < 0:
            return
        self._items.pop(idx)
        self._row_widgets.pop(idx)
        self.file_list.takeItem(idx)
        if not self._items:
            self._selected_idx = -1
        else:
            new_row = min(idx, len(self._items) - 1)
            self.file_list.setCurrentRow(new_row)
            self._selected_idx = new_row
        self._sync_queue_ui()
        self._refresh_save_path_label()
        self._render_selected_file()

    def _sync_queue_ui(self) -> None:
        n = len(self._items)
        self.queue_stack.setCurrentIndex(1 if n > 0 else 0)
        if n == 0:
            self.lbl_file_count.setText("لم تُضف ملفات بعد")
            self.btn_start.setText("بدء التحويل والمسح الآن")
        elif n == 1:
            self.lbl_file_count.setText("ملف واحد محدد")
            self.btn_start.setText("بدء التحويل والمسح الآن")
        elif n == 2:
            self.lbl_file_count.setText("ملفان محددان")
            self.btn_start.setText("بدء التحويل والمسح الآن (ملفان)")
        elif 3 <= n <= 10:
            self.lbl_file_count.setText(f"{n} ملفات محددة")
            self.btn_start.setText(f"بدء التحويل والمسح الآن ({n} ملفات)")
        else:
            self.lbl_file_count.setText(f"{n} ملفاً محدداً")
            self.btn_start.setText(f"بدء التحويل والمسح الآن ({n} ملفاً)")

    def _refresh_save_path_label(self) -> None:
        if self._custom_out_dir is not None:
            self.lbl_save_path.setText(str(self._custom_out_dir))
            self.lbl_save_path.setToolTip(str(self._custom_out_dir))
        elif len(self._items) == 1:
            p = self._items[0].path
            txt = f"بجانب الملف: {p.stem}_sirag_ocr"
            self.lbl_save_path.setText(txt)
            self.lbl_save_path.setToolTip(str(p.parent / f"{p.stem}_sirag_ocr"))
        elif len(self._items) > 1 and self._opts.multi_file_mode == "separate":
            self.lbl_save_path.setText("مجلد مستقل بجانب كل ملف تلقائياً")
            self.lbl_save_path.setToolTip("سيتم إنشاء مجلد <اسم_الملف>_sirag_ocr بجانب كل ملف.")
        elif len(self._items) > 1:
            p = self._items[0].path
            self.lbl_save_path.setText(f"مدمج في: {p.stem}_sirag_ocr")
            self.lbl_save_path.setToolTip(str(p.parent / f"{p.stem}_sirag_ocr"))
        else:
            self.lbl_save_path.setText("بجانب كل ملف تلقائياً")
            self.lbl_save_path.setToolTip("")

    def _on_file_selected(self, row: int) -> None:
        self._selected_idx = row
        for i, w in enumerate(self._row_widgets):
            w.set_selected(i == row)
        self._render_selected_file()

    def _browse_files(self) -> None:
        filt = "PDF & Images (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp *.heic *.heif *.avif);;All Files (*.*)"
        selected, _ = QFileDialog.getOpenFileNames(self, "اختر ملفات PDF أو صور", "", filt)
        if selected:
            self._add_paths([Path(s) for s in selected])

    def _paste_clipboard_image(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        clip = QApplication.clipboard()
        img = clip.image()
        if img.isNull():
            QMessageBox.information(
                self, "لا توجد صورة في الحافظة", "انسخ صورة أو لقطة شاشة أولاً ثم اضغط لصق (Ctrl+V)."
            )
            return
        tmp_dir = Path(tempfile.gettempdir()) / "sirag_ocr_clipboard"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_img = tmp_dir / f"clipboard_{int(time.time() * 1000)}.png"
        if not img.save(str(out_img), "PNG"):
            QMessageBox.warning(self, "تعذّر حفظ الصورة", "فشل حفظ الصورة الملصقة من الحافظة.")
            return
        self._add_paths([out_img])
        self.file_list.setCurrentRow(len(self._items) - 1)
        if all(st.path.suffix.lower() != ".pdf" for st in self._items):
            self._opts.mode = "image"
            self._update_props_summary()
        self.lbl_status.setText(f"تم لصق صورة من الحافظة: {out_img.name} (وضع صورة لنص سريع)")

    def _start_screen_snip(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        screen = QApplication.primaryScreen()
        if screen is None:
            return
        was_maximized = self.isMaximized()
        self.hide()
        QApplication.processEvents()
        time.sleep(0.18)
        full_pix = screen.grabWindow(0)
        overlay = ScreenSnipOverlay(full_pix)
        accepted = overlay.exec() == QDialog.DialogCode.Accepted
        cropped = overlay.cropped_pixmap()
        if was_maximized:
            self.showMaximized()
        else:
            self.showNormal()
        self.raise_()
        self.activateWindow()
        if not accepted or cropped is None or cropped.isNull():
            return
        tmp_dir = Path(tempfile.gettempdir()) / "sirag_ocr_clipboard"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        out_img = tmp_dir / f"snip_{int(time.time() * 1000)}.png"
        if not cropped.save(str(out_img), "PNG"):
            return
        snip_text = recognize_snip_file(out_img, version=self._opts.version)
        self._add_paths([out_img])
        idx = len(self._items) - 1
        if idx >= 0 and snip_text:
            self._items[idx].preview_text = snip_text
            self._items[idx].status = "done"
            self._items[idx].status_text = "تم النسخ للحافظة"
            if idx < len(self._row_widgets):
                self._row_widgets[idx].refresh(self._items[idx])
            QApplication.clipboard().setText(snip_text)
        self.file_list.setCurrentRow(max(0, idx))
        if snip_text:
            self.lbl_status.setText(f"تم اقتطاع النص/المعادلة ونسخها للحافظة فوراً ({len(snip_text)} حرفاً)")
        else:
            self._opts.mode = "image"
            self._update_props_summary()
            self.lbl_status.setText(f"تم اقتطاع الشاشة: {out_img.name} — اضغط ابدأ للتحويل")

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "اختر مجلداً يحتوي على صور أو ملفات PDF")
        if folder:
            self._add_paths([Path(folder)])

    def _clear_files(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        self._items.clear()
        self._row_widgets.clear()
        self._global_logs.clear()
        self.file_list.clear()
        self._selected_idx = -1
        self._sync_queue_ui()
        self._refresh_save_path_label()
        self._render_selected_file()

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "اختر مجلد حفظ النتائج")
        if folder:
            self._custom_out_dir = Path(folder)
            self._refresh_save_path_label()

    # ---------------- Master-Detail Rendering (Per-File Results, Preview & Logs) ----------------

    def _current_state(self) -> FileJobState | None:
        if 0 <= self._selected_idx < len(self._items):
            return self._items[self._selected_idx]
        return None

    def _render_selected_file(self) -> None:
        st = self._current_state()
        if st is None:
            self.lbl_selected_name.setText("لم يتم تحديد ملف بعد")
            self.lbl_selected_name.setToolTip("")
            self.lbl_selected_badge.setText("بانتظار ملفات")
            self.lbl_selected_badge.setStyleSheet(
                "background-color: #EFECE3; color: #4B5E55; border-radius: 9px;"
                "padding: 3px 10px; font-size: 8pt; font-weight: 700;"
            )
            self.tab_switcher.set_label("files", "الملفات الناتجة")
            self._clear_artifact_buttons()
            self.lbl_out_summary.setText(
                "أضف ملفات على اليمين واضغط «بدء التحويل والمسح الآن» لتظهر مخرجات كل ملف هنا."
            )
            self.lbl_artifacts_empty.setText(
                "اختر ملفاً مكتملاً من القائمة على اليمين لعرض ملفاته الناتجة هنا وفتحها بنقرة واحدة."
            )
            self.lbl_artifacts_empty.setVisible(True)
            self.btn_open_folder.setEnabled(False)
            self.txt_preview.setPlainText("")
            self.lbl_search_hits.setText("")
            self._render_logs_view()
            return

        # Context Banner
        display_name = (
            f"{st.path.name}  (نتيجة مدمجة لـ {st.merged_count} ملفات)"
            if st.is_merged_result
            else st.path.name
        )
        self.lbl_selected_name.setText(display_name)
        self.lbl_selected_name.setToolTip(str(st.path))
        self.lbl_selected_badge.setText(st.status_text)
        badge_css = FileRowWidget._STATUS_STYLES.get(st.status, FileRowWidget._STATUS_STYLES["pending"])
        self.lbl_selected_badge.setStyleSheet(
            badge_css + " border-radius: 9px; padding: 3px 10px; font-size: 8pt; font-weight: 700;"
        )

        # Output Files Tab
        n_art = len(st.artifacts)
        self.tab_switcher.set_label("files", f"الملفات الناتجة ({n_art})" if n_art else "الملفات الناتجة")
        self._populate_artifact_buttons(st)

        # Text Preview Tab
        if st.preview_text:
            self.txt_preview.setPlainText(st.preview_text)
        elif st.status == "running":
            self.txt_preview.setPlainText(
                f"جاري معالجة «{st.path.name}»...\nسيظهر النص المستخرج هنا فور انتهاء المعالجة.\n"
                "يمكنك في الوقت نفسه الضغط على أي ملف مكتمل آخر في القائمة لعرض نتائجه فوراً."
            )
        elif st.status == "error":
            self.txt_preview.setPlainText(f"تعذّر استخراج النص من «{st.path.name}»:\n\n{st.error_message}")
        else:
            self.txt_preview.setPlainText("")
        self._highlight_preview_search()

        # Logs Tab
        self._render_logs_view()

    def _clear_artifact_buttons(self) -> None:
        while self.artifacts_grid.count():
            item = self.artifacts_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _populate_artifact_buttons(self, st: FileJobState) -> None:
        self._clear_artifact_buttons()
        if st.out_dir is not None and st.out_dir.exists():
            self.lbl_out_summary.setText(f"مجلد مخرجات هذا الملف: {st.out_dir}")
            self.lbl_out_summary.setToolTip(str(st.out_dir))
            self.btn_open_folder.setEnabled(True)
        else:
            self.lbl_out_summary.setText(f"لم تُنشأ مخرجات بعد لملف «{st.path.name}».")
            self.lbl_out_summary.setToolTip("")
            self.btn_open_folder.setEnabled(False)

        specs: list[tuple[str, str, str]] = [
            ("docx", "مستند Word (.docx) — نسق 1:1", "DOCX"),
            ("searchable_pdf", "ملف PDF قابل للبحث", "PDF"),
            ("xlsx", "جداول Excel (.xlsx)", "XLSX"),
            ("html", "صفحة HTML بتخطيط مكاني", "HTML"),
            ("epub", "كتاب إلكتروني EPUB", "EPUB"),
            ("markdown", "ملف Markdown (.md)", "MD"),
            ("text", "نص عربي صافي (.txt)", "TXT"),
            ("jsonl", "بيانات JSONL المهيكلة", "JSONL"),
            ("layout_json", "تقرير التخطيط المكاني", "JSON"),
        ]
        idx = 0
        for key, label, ext in specs:
            path = st.artifacts.get(key)
            if path is None or not path.is_file():
                continue
            btn = ArtifactCardButton(label, ext, path)
            btn.clicked.connect(lambda _checked=False, p=path: self._open_path(p))
            self.artifacts_grid.addWidget(btn, idx // 2, idx % 2)
            idx += 1

        if idx == 0:
            if st.status == "running":
                self.lbl_artifacts_empty.setText(
                    f"جاري تجهيز الملفات الناتجة لملف «{st.path.name}»...\nستظهر هنا فور انتهاء التحويل."
                )
            elif st.status == "error":
                self.lbl_artifacts_empty.setText(f"فشل التحويل: {st.error_message}")
            else:
                self.lbl_artifacts_empty.setText(
                    f"الملف «{st.path.name}» جاهز للتحويل — اضغط «بدء التحويل والمسح الآن» لإنتاج الملفات."
                )
            self.lbl_artifacts_empty.setVisible(True)
        else:
            self.lbl_artifacts_empty.setVisible(False)

    def _render_logs_view(self) -> None:
        st = self._current_state()
        if self._log_filter == "file" and st is not None:
            rows = st.logs
        else:
            rows = self._global_logs

        if not rows:
            self.txt_log.setHtml(
                '<div style="color:#7BA393; font-family:Segoe UI, Tahoma, sans-serif; padding:6px;">'
                "لا توجد سجلات بعد — ستظهر خطوات التحميل والمسح والنتائج هنا لحظياً أثناء العمل."
                "</div>"
            )
            return

        color_map = {"ok": "#86EFAC", "warn": "#FDE68A", "error": "#FCA5A5", "info": "#D8EAE0"}
        html_lines = []
        for ts, lvl, msg in rows[-600:]:
            col = color_map.get(lvl, "#D8EAE0")
            safe_msg = html.escape(msg)
            html_lines.append(
                f'<div style="color:{col}; margin-bottom:2px;">'
                f'<span style="color:#7BA393;">[{ts}]</span> {safe_msg}</div>'
            )
        self.txt_log.setHtml("".join(html_lines))
        sb = self.txt_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    def _apply_preview_font(self) -> None:
        f = QFont("Traditional Arabic", self._preview_font_pt + 2)
        if not f.exactMatch():
            f = QFont("Segoe UI", self._preview_font_pt)
        self.txt_preview.setFont(f)

    def _adjust_preview_font(self, delta: int) -> None:
        self._preview_font_pt = max(9, min(22, self._preview_font_pt + delta))
        self._apply_preview_font()

    def _highlight_preview_search(self) -> None:
        query = self.edit_preview_search.text().strip()
        if not query:
            self.txt_preview.setExtraSelections([])
            self.lbl_search_hits.setText("")
            return
        selections: list[QTextEdit.ExtraSelection] = []
        fmt = QTextCharFormat()
        fmt.setBackground(QColor("#FDE68A"))
        fmt.setForeground(QColor("#062F28"))
        doc = self.txt_preview.document()
        cursor = QTextCursor(doc)
        hits = 0
        while True:
            cursor = doc.find(query, cursor, QTextDocument.FindFlag(0))
            if cursor.isNull():
                break
            sel = QTextEdit.ExtraSelection()
            sel.cursor = cursor
            sel.format = fmt
            selections.append(sel)
            hits += 1
            if hits >= 500:
                break
        self.txt_preview.setExtraSelections(selections)
        self.lbl_search_hits.setText(f"{hits} نتيجة" if hits else "لا نتائج")
        if selections:
            self.txt_preview.setTextCursor(selections[0].cursor)

    # ---------------- Build Page Spec & Run Job ----------------

    def _build_pages_spec(self) -> str:
        if self.seg_pages.value() != "range":
            return ""
        f_txt = self.edit_from.text().strip()
        t_txt = self.edit_to.text().strip()
        if not f_txt and not t_txt:
            return ""
        if any(ch in f_txt for ch in ("-", ",")):
            return f_txt
        if f_txt and t_txt:
            return f"{f_txt}-{t_txt}"
        return f_txt or t_txt

    def _start_job(self) -> None:
        if not self._items:
            QMessageBox.information(
                self, "أضف ملفاً أولاً", "الرجاء إضافة ملف PDF أو صورة واحدة على الأقل قبل بدء المسح."
            )
            return

        pages_spec = self._build_pages_spec()
        if self._opts.mode == "book" and pages_spec:
            try:
                parse_page_range(pages_spec)
            except Exception as exc:
                QMessageBox.warning(self, "نطاق الأوراق غير صحيح", f"صيغة نطاق الأوراق غير صالحة:\n{exc}")
                return

        # Reset per-file states before running
        self._global_logs.clear()
        for i, st in enumerate(self._items):
            st.status = "pending"
            st.status_text = "في الانتظار"
            st.artifacts = {}
            st.preview_text = ""
            st.out_dir = None
            st.logs = []
            st.error_message = ""
            st.is_merged_result = False
            st.merged_count = 1
            self._row_widgets[i].update_state(st)
        if self._selected_idx < 0 and self._items:
            self.file_list.setCurrentRow(0)
        self._render_selected_file()

        eff_workers = self._opts.effective_workers(self._hw)
        cfg = RunConfig(
            inputs=[st.path for st in self._items],
            mode=self._opts.mode,
            multi_file_mode=self._opts.multi_file_mode,
            output_dir=self._custom_out_dir,
            title=self._opts.title or None,
            pages_spec=pages_spec,
            version=self._opts.version,
            workers=eff_workers,
            page_breaks=self._opts.page_breaks,
            preserve_layout=self._opts.preserve_layout,
            compress_images=self._opts.compress_images,
            force_searchable_pdf=self._opts.force_searchable_pdf,
            hybrid_digital=self._opts.hybrid_digital,
            diacritics_mode=self.seg_diacritics.value(),
            english=self._opts.english,
            xlsx=self._opts.xlsx,
            tta=self._opts.tta,
            crop=self._opts.crop,
            split=self._opts.split,
            profile=self._opts.profile,
        )

        self._set_running(True)
        self._start_time = time.monotonic()
        self._elapsed_timer.start()
        self._on_log_event(-1, "info", f"العتاد المكتشف: {self._hw.summary_ar()}")

        self._worker = OcrWorker(cfg, self)
        self._worker.global_progress.connect(self._on_global_progress)
        self._worker.file_started.connect(self._on_file_started)
        self._worker.file_progress.connect(self._on_file_progress)
        self._worker.file_finished.connect(self._on_file_finished)
        self._worker.file_error.connect(self._on_file_error)
        self._worker.log_event.connect(self._on_log_event)
        self._worker.batch_finished.connect(self._on_batch_finished)
        self._worker.batch_cancelled.connect(self._on_batch_cancelled)
        self._worker.start()

    def _stop_job(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_cancel()
            self.lbl_status.setText("جاري إيقاف العملية بأمان...")
            self.btn_stop.setEnabled(False)

    def _set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setVisible(running)
        self.btn_stop.setEnabled(running)
        self.btn_settings_top.setEnabled(not running)
        self.btn_add_files.setEnabled(not running)
        self.btn_paste.setEnabled(not running)
        self.btn_dir.setEnabled(not running)
        self.btn_clr.setEnabled(not running)
        self.seg_diacritics.setEnabled(not running)
        self.seg_pages.setEnabled(not running)
        self.seg_multi_mode.setEnabled(not running)
        for rw in self._row_widgets:
            rw.set_removable(not running)
        if not running:
            self._elapsed_timer.stop()

    def _update_elapsed(self) -> None:
        sec = int(max(0.0, time.monotonic() - self._start_time))
        self.lbl_elapsed.setText(f"{sec // 60:02d}:{sec % 60:02d}")

    def _on_global_progress(self, current: int, total: int, message: str) -> None:
        self.lbl_status.setText(message)
        if total <= 0:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, total)
            self.progress.setValue(min(current, total))

    def _on_file_started(self, file_idx: int, status_text: str) -> None:
        if not (0 <= file_idx < len(self._items)):
            return
        st = self._items[file_idx]
        st.status = "running"
        st.status_text = status_text
        self._row_widgets[file_idx].update_state(st)
        if file_idx == self._selected_idx:
            self._render_selected_file()

    def _on_file_progress(self, file_idx: int, current: int, total: int, status_text: str) -> None:
        if not (0 <= file_idx < len(self._items)):
            return
        st = self._items[file_idx]
        st.progress_current = current
        st.progress_total = total
        st.status_text = status_text
        self._row_widgets[file_idx].update_state(st)
        if file_idx == self._selected_idx:
            self.lbl_selected_badge.setText(status_text)

    def _on_file_finished(self, file_idx: int, payload: dict[str, Any]) -> None:
        if not (0 <= file_idx < len(self._items)):
            return
        st = self._items[file_idx]
        st.status = "done"
        st.status_text = payload.get("status_text", "مكتمل")
        st.preview_text = payload.get("text", "")
        st.artifacts = payload.get("artifacts", {})
        st.out_dir = payload.get("out_dir")
        st.is_merged_result = bool(payload.get("is_merged_result", False))
        st.merged_count = int(payload.get("merged_count", 1))
        self._row_widgets[file_idx].update_state(st)
        if file_idx == self._selected_idx:
            self._render_selected_file()
            if payload.get("mode") in ("lines", "image"):
                self.tab_switcher.set_value("preview", emit=True)
            else:
                self.tab_switcher.set_value("files", emit=True)

    def _on_file_error(self, file_idx: int, error_msg: str) -> None:
        if not (0 <= file_idx < len(self._items)):
            return
        st = self._items[file_idx]
        st.status = "error"
        st.status_text = "خطأ"
        st.error_message = error_msg
        self._row_widgets[file_idx].update_state(st)
        if file_idx == self._selected_idx:
            self._render_selected_file()

    def _on_log_event(self, file_idx: int, level: str, message: str) -> None:
        ts = time.strftime("%H:%M:%S")
        entry = (ts, level, message)
        self._global_logs.append(entry)
        if 0 <= file_idx < len(self._items):
            self._items[file_idx].logs.append(entry)
            if self._log_filter == "all" or file_idx == self._selected_idx:
                self._render_logs_view()
        elif self._log_filter == "all" or not self._items:
            self._render_logs_view()

    def _on_batch_finished(self, summary: dict[str, Any]) -> None:
        self._elapsed_timer.stop()
        self._update_elapsed()
        self._set_running(False)
        ok = int(summary.get("ok", 0))
        failed = int(summary.get("failed", 0))
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if ok > 0 else 0)

        if failed == 0 and ok > 0:
            self.lbl_status.setText(
                f"اكتمل تحويل {ok} ملف بنجاح! اضغط على أي ملف في القائمة لعرض نتائجه ومعاينته."
            )
        elif ok > 0 and failed > 0:
            self.lbl_status.setText(f"اكتمل {ok} ملف بنجاح، وتعذّر {failed} ملف — راجع سجل العمليات.")
        else:
            err = summary.get("error", "تعذّرت المعالجة — راجع سجل العمليات للتفاصيل.")
            self.lbl_status.setText(f"فشل التحويل: {err}")
            self.tab_switcher.set_value("log", emit=True)
            QMessageBox.critical(self, "فشل التحويل", f"حدث خطأ أثناء المعالجة:\n\n{err}")

        self._render_selected_file()

    def _on_batch_cancelled(self) -> None:
        self._elapsed_timer.stop()
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        for i, st in enumerate(self._items):
            if st.status in ("pending", "running"):
                st.status = "cancelled"
                st.status_text = "أُوقف"
                self._row_widgets[i].update_state(st)
        self.lbl_status.setText("تم إيقاف العملية.")
        self._render_selected_file()

    # ---------------- Actions: Open, Copy, Save ----------------

    def _open_selected_out_folder(self) -> None:
        st = self._current_state()
        if st is not None and st.out_dir is not None and st.out_dir.exists():
            self._open_path(st.out_dir)

    def _open_path(self, path: Path) -> None:
        try:
            if sys.platform == "win32":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                import subprocess

                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            QMessageBox.warning(self, "تعذر فتح الملف", f"تعذر فتح المسار:\n{path}\n\n{exc}")

    def _copy_preview(self) -> None:
        text = self.txt_preview.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.lbl_status.setText("تم نسخ نص الملف المحدد إلى الحافظة.")

    def _copy_log(self) -> None:
        text = self.txt_log.toPlainText()
        if text:
            QApplication.clipboard().setText(text)
            self.lbl_status.setText("تم نسخ سجل العمليات إلى الحافظة.")

    def _save_preview_txt(self) -> None:
        text = self.txt_preview.toPlainText()
        if not text:
            return
        st = self._current_state()
        default_name = f"{st.path.stem}_ocr.txt" if st is not None else "sirag_ocr_text.txt"
        save_path, _ = QFileDialog.getSaveFileName(self, "حفظ النص المستخرج", default_name, "Text Files (*.txt)")
        if save_path:
            Path(save_path).write_text(text, encoding="utf-8")
            self.lbl_status.setText(f"تم حفظ النص في: {save_path}")


def _close_pyi_splash() -> None:
    try:
        import pyi_splash  # type: ignore[import-not-found]

        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass


def run_gui(initial_files: list[str] | None = None) -> int:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
    app.setStyleSheet(STYLESHEET)

    window = SiragOCRMainWindow(initial_files=initial_files)
    _close_pyi_splash()
    window.show()
    return int(app.exec())
