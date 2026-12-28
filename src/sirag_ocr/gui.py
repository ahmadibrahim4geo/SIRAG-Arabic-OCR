"""SIRAG Arabic OCR — Modern Compact Arabic RTL Desktop Application (PySide6).

Harmonized with the official SIRAG Brand Kit (#062F28 Deep Emerald, #0B4D2C Forest Green,
#C08A14/#E7B94B Gold, #F8F5E9 Warm Parchment) with:
- Best-quality defaults always active out of the box (v2.onnx + Hybrid Digital+OCR + 1-to-1 Layout)
- Compact, balanced window (940x630) with zero sprawling empty boxes and zero primitive dropdowns
- Custom SVG vector icons, modern Segmented Pill controls, and custom-painted Toggle Switches
- Dedicated "خصائص" (Properties) dialog keeping the main workspace clean and effortless
"""

from __future__ import annotations

import contextlib
import logging
import os
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QByteArray, QRectF, QSize, Qt, QThread, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QIcon,
    QPainter,
    QPen,
    QPixmap,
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
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import APP_NAME, APP_NAME_AR, __version__
from .book.arabic_post import clean_arabic_text
from .book.source import IMAGE_SUFFIXES, parse_page_range
from .bundled import available_reader_versions, bundled_inventory, bundled_model_dir

SUPPORTED_SUFFIXES = {".pdf", *IMAGE_SUFFIXES}


class _UserCancelled(Exception):
    """Raised cleanly when the user requests cancellation."""


@dataclass
class EngineOptions:
    """Advanced engine properties (always initialized to the best-quality defaults)."""

    mode: str = "book"  # "book" | "lines"
    version: str = "v2"
    hybrid_digital: bool = True
    preserve_layout: bool = True
    compress_images: bool = True
    force_searchable_pdf: bool = True
    page_breaks: bool = True
    english: bool = True
    crop: bool = True
    split: bool = True
    workers: int = min(4, max(1, (os.cpu_count() or 2) // 2))
    title: str = ""


@dataclass
class RunConfig:
    inputs: list[Path]
    mode: str  # "book" | "lines"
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
    crop: bool
    split: bool


# ---------------------------------------------------------------- Crisp Inline Vector SVG Icons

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
    "sliders": (
        '<svg viewBox="0 0 24 24" fill="none" stroke="{c}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/>'
        '<line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/>'
        '<line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/>'
        '<line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/>'
        '<line x1="17" y1="16" x2="23" y2="16"/></svg>'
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


def _apply_shadow(widget: QWidget, blur: int = 18, y_off: int = 3, alpha: int = 24) -> None:
    eff = QGraphicsDropShadowEffect(widget)
    eff.setBlurRadius(blur)
    eff.setOffset(0, y_off)
    eff.setColor(QColor(6, 47, 40, alpha))
    widget.setGraphicsEffect(eff)


# ---------------------------------------------------------------- Modern Custom Controls


class ToggleSwitch(QAbstractButton):
    """Smooth modern pill toggle switch replacing primitive Qt checkboxes."""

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
    """Modern pill segmented toggle control replacing primitive QComboBox dropdowns."""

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


class NumberStepper(QFrame):
    """Clean modern numeric stepper (- [ 4 ] +) replacing ugly Qt SpinBox brackets."""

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


class DropZoneWidget(QFrame):
    """Compact, clickable drag-and-drop card that cleanly toggles between empty drop prompt & file list."""

    clicked_add = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("DropZone")
        self.setFixedHeight(110)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(0)

        self.stack = QStackedWidget()
        lay.addWidget(self.stack)

        # Page 0: sleek compact empty prompt
        empty = QWidget()
        empty.setObjectName("TransparentWrap")
        empty.setCursor(Qt.CursorShape.PointingHandCursor)
        e_lay = QVBoxLayout(empty)
        e_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        e_lay.setContentsMargins(4, 2, 4, 2)
        e_lay.setSpacing(4)

        icon_lbl = QLabel()
        icon_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon_lbl.setStyleSheet("background: transparent;")
        icon_lbl.setPixmap(_svg_icon("upload", "#0B4D2C", 24).pixmap(24, 24))

        t1 = QLabel("اسحب ملف PDF أو صوراً هنا")
        t1.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t1.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.8pt;")

        t2 = QLabel("أو اضغط لاختيار ملفات (PDF • PNG / JPG / TIFF)")
        t2.setAlignment(Qt.AlignmentFlag.AlignCenter)
        t2.setStyleSheet("background: transparent; color: #64748B; font-size: 8.2pt;")

        e_lay.addWidget(icon_lbl)
        e_lay.addWidget(t1)
        e_lay.addWidget(t2)
        self.stack.addWidget(empty)

        # Page 1: compact file list
        self.file_list = QListWidget()
        self.file_list.setObjectName("CleanFileList")
        self.file_list.setSelectionMode(QListWidget.SelectionMode.ExtendedSelection)
        self.stack.addWidget(self.file_list)

    def mousePressEvent(self, event) -> None:
        if self.stack.currentIndex() == 0:
            self.clicked_add.emit()
        super().mousePressEvent(event)

    def sync_empty_state(self) -> None:
        self.stack.setCurrentIndex(1 if self.file_list.count() > 0 else 0)


# ---------------------------------------------------------------- Properties Dialog ("خصائص")


class PropertiesDialog(QDialog):
    """Clean modern Properties dialog showing everything SIRAG v2 preserves by default."""

    def __init__(self, opts: EngineOptions, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("خصائص محرك SIRAG Arabic OCR")
        self.setModal(True)
        self.resize(540, 620)
        self._opts = opts

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Branded dialog header strip
        hdr_box = QFrame()
        hdr_box.setObjectName("HeaderBar")
        hl = QVBoxLayout(hdr_box)
        hl.setContentsMargins(14, 10, 14, 10)
        hl.setSpacing(3)
        hdr = QLabel("خصائص المحرك وجودة الإخراج")
        hdr.setStyleSheet("background: transparent; color: #F8F5E9; font-size: 12pt; font-weight: 700;")
        sub = QLabel("الوضع الافتراضي مهيّأ تلقائياً بأعلى دقة ممكنة (SIRAG v2.onnx + التخطيط المكاني 1-إلى-1).")
        sub.setWordWrap(True)
        sub.setStyleSheet("background: transparent; color: #C5DDD1; font-size: 8.6pt;")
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
        b_lay.setSpacing(7)

        def add_toggle_row(title: str, desc: str, initial: bool) -> ToggleSwitch:
            row_card = QFrame()
            row_card.setObjectName("PropRow")
            rl = QHBoxLayout(row_card)
            rl.setContentsMargins(12, 9, 12, 9)
            rl.setSpacing(10)
            txt_col = QVBoxLayout()
            txt_col.setSpacing(1)
            lt = QLabel(title)
            lt.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.5pt;")
            ld = QLabel(desc)
            ld.setWordWrap(True)
            ld.setStyleSheet("background: transparent; color: #64748B; font-size: 8.5pt;")
            txt_col.addWidget(lt)
            txt_col.addWidget(ld)
            sw = ToggleSwitch(initial)
            rl.addLayout(txt_col, 1)
            rl.addWidget(sw)
            b_lay.addWidget(row_card)
            return sw

        self.sw_layout = add_toggle_row(
            "حفظ نسق الصفحات 1-إلى-1 (الأعمدة، الجداول المدمجة، القوائم)",
            "تثبيت الأعمدة، دمج خلايا جداول Word، فصل البنود والترقيم، "
            "والحفاظ على رقم الصفحة الأصلي دون تزويد على الغلاف.",
            opts.preserve_layout,
        )
        self.sw_hybrid = add_toggle_row(
            "المحرك الهجين الذكي (رقمي نظيف + OCR عصبي)",
            "يستخرج النص الرقمي السليم مباشرة بدقة 100% ويتحول تلقائياً للمسح العصبي v2 "
            "في الصفحات الممسوحة أو المعطوبة.",
            opts.hybrid_digital,
        )
        self.sw_compress = add_toggle_row(
            "ضغط الصور الذكي لتقليص حجم Word و EPUB (~85%)",
            "يحافظ على وضوح الصور والخرائط مع تقليل حجم الملفات النهائية بشكل كبير.",
            opts.compress_images,
        )
        self.sw_pdf = add_toggle_row(
            "إنتاج PDF قابل للبحث دائماً (Searchable PDF)",
            "يحافظ على الشكل البصري الأصلي 100% مع طبقة نص عربي نظيفة للبحث والنسخ.",
            opts.force_searchable_pdf,
        )
        self.sw_english = add_toggle_row(
            "تفعيل القارئ المساعد للنصوص الإنجليزية واللاتينية",
            "يعزز دقة المراجع والمصطلحات الإنجليزية داخل الكتب والتقارير العربية.",
            opts.english,
        )
        self.sw_breaks = add_toggle_row(
            "الحفاظ على فواصل الصفحات الدقيقة (Page Breaks)",
            "إبقاء كل ورقة في صفحتها المستقلة بالترتيب نفسه في Word وHTML وEPUB.",
            opts.page_breaks,
        )

        # Mode & Performance card
        perf_card = QFrame()
        perf_card.setObjectName("PropRow")
        pl = QGridLayout(perf_card)
        pl.setContentsMargins(12, 10, 12, 10)
        pl.setHorizontalSpacing(10)
        pl.setVerticalSpacing(8)

        l_mode = QLabel("نوع المعالجة:")
        l_mode.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.5pt;")
        self.seg_mode = SegmentedControl([("كتاب / مستند كامل", "book"), ("صور سطور منفردة", "lines")])
        self.seg_mode.set_value(opts.mode, emit=False)
        pl.addWidget(l_mode, 0, 0)
        pl.addWidget(self.seg_mode, 0, 1)

        l_cpu = QLabel("أنوية المعالج:")
        l_cpu.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.5pt;")
        cpu_max = min(8, max(1, os.cpu_count() or 2))
        self.stepper_workers = NumberStepper(opts.workers, minimum=1, maximum=cpu_max)
        pl.addWidget(l_cpu, 1, 0)
        pl.addWidget(self.stepper_workers, 1, 1, alignment=Qt.AlignmentFlag.AlignRight)

        l_title = QLabel("عنوان مخصص:")
        l_title.setStyleSheet("background: transparent; color: #062F28; font-weight: 700; font-size: 9.5pt;")
        self.edit_title = QLineEdit(opts.title)
        self.edit_title.setPlaceholderText("اختياري — الافتراضي اسم الملف الأصلي")
        pl.addWidget(l_title, 2, 0)
        pl.addWidget(self.edit_title, 2, 1)

        b_lay.addWidget(perf_card)
        b_lay.addStretch(1)
        scroll.setWidget(body)
        root.addWidget(scroll, 1)

        # Footer buttons
        btns = QHBoxLayout()
        btn_reset = QPushButton("استعادة الوضع الأفضل")
        btn_reset.setObjectName("GhostBtn")
        btn_reset.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset.clicked.connect(self._reset_best)

        btn_cancel = QPushButton("إلغاء")
        btn_cancel.setObjectName("GhostBtn")
        btn_cancel.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_cancel.clicked.connect(self.reject)

        btn_ok = QPushButton("حفظ الخصائص")
        btn_ok.setObjectName("PrimaryBtn")
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ok.clicked.connect(self.accept)

        btns.addWidget(btn_reset)
        btns.addStretch(1)
        btns.addWidget(btn_cancel)
        btns.addWidget(btn_ok)
        root.addLayout(btns)

    def _reset_best(self) -> None:
        self.sw_layout.setChecked(True)
        self.sw_hybrid.setChecked(True)
        self.sw_compress.setChecked(True)
        self.sw_pdf.setChecked(True)
        self.sw_english.setChecked(True)
        self.sw_breaks.setChecked(True)
        self.seg_mode.set_value("book", emit=False)
        self.stepper_workers.set_value(min(4, max(1, (os.cpu_count() or 2) // 2)))
        self.edit_title.clear()

    def apply_to(self, opts: EngineOptions) -> None:
        opts.preserve_layout = self.sw_layout.isChecked()
        opts.hybrid_digital = self.sw_hybrid.isChecked()
        opts.compress_images = self.sw_compress.isChecked()
        opts.force_searchable_pdf = self.sw_pdf.isChecked()
        opts.english = self.sw_english.isChecked()
        opts.page_breaks = self.sw_breaks.isChecked()
        opts.mode = self.seg_mode.value()
        opts.workers = self.stepper_workers.value()
        opts.title = self.edit_title.text().strip()


# ---------------------------------------------------------------- Worker Thread


class _QtLogHandler(logging.Handler):
    def __init__(self, emit_fn):
        super().__init__()
        self._emit_fn = emit_fn

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._emit_fn(self.format(record))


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


def _default_output_dir(first_input: Path) -> Path:
    return first_input.parent / f"{first_input.stem}_sirag_ocr"


class OcrWorker(QThread):
    progress_changed = Signal(int, int, str)
    log_message = Signal(str)
    finished_ok = Signal(dict)
    finished_error = Signal(str)
    finished_cancelled = Signal()

    def __init__(self, config: RunConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._cancel_requested = False

    def request_cancel(self) -> None:
        self._cancel_requested = True

    def _log(self, text: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.log_message.emit(f"[{ts}] {text}")

    def run(self) -> None:
        handler = _QtLogHandler(self._log)
        handler.setFormatter(logging.Formatter("%(message)s"))
        root_logger = logging.getLogger("sirag_ocr")
        prev_level = root_logger.level
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)

        try:
            if self.config.mode == "lines":
                self._run_lines()
            else:
                self._run_book()
        except _UserCancelled:
            self._log("تم إيقاف العملية بناءً على طلب المستخدم.")
            self.finished_cancelled.emit()
        except Exception as exc:
            self._log(f"خطأ: {exc}")
            self._log(traceback.format_exc())
            self.finished_error.emit(str(exc))
        finally:
            root_logger.removeHandler(handler)
            root_logger.setLevel(prev_level)

    def _run_lines(self) -> None:
        from .ocr import SiragOCR

        self.progress_changed.emit(0, 0, "جاري تحميل نموذج القراءة العصبي v2...")
        self._log(f"تحميل نموذج السطور ({self.config.version}) | التشكيل: {self.config.diacritics_mode}")
        ocr = SiragOCR.from_hub(self.config.version)
        total = len(self.config.inputs)
        extracted_blocks: list[str] = []
        confidences: list[float] = []

        for idx, img_path in enumerate(self.config.inputs):
            if self._cancel_requested:
                raise _UserCancelled()
            self.progress_changed.emit(idx, total, f"قراءة الصورة {idx + 1} من {total}: {img_path.name}")
            rec = ocr.recognize([img_path], crop=self.config.crop, split=self.config.split)[0]
            clean_txt = "\n".join(
                clean_arabic_text(ln, diacritics_mode=self.config.diacritics_mode) for ln in rec.text.splitlines()
            )
            confidences.append(rec.confidence)
            if total == 1:
                extracted_blocks.append(clean_txt)
            else:
                extracted_blocks.append(f"=== {img_path.name} ({rec.confidence * 100:.1f}%) ===\n{clean_txt}")
            self._log(f"تمت قراءة {img_path.name} — الثقة: {rec.confidence * 100:.1f}%")
            self.progress_changed.emit(idx + 1, total, f"اكتمل {idx + 1} من {total}")

        full_text = "\n\n".join(extracted_blocks)
        avg_conf = (sum(confidences) / len(confidences) * 100.0) if confidences else 0.0
        self.finished_ok.emit(
            {
                "mode": "lines",
                "text": full_text,
                "confidence": avg_conf,
                "count": total,
                "artifacts": {},
                "out_dir": None,
            }
        )

    def _run_book(self) -> None:
        from .book.convert import convert, resolve_model_paths

        pages_filter: list[int] | None = None
        if self.config.pages_spec.strip():
            pages_filter = parse_page_range(self.config.pages_spec.strip())

        total_pages = _estimate_total_pages(self.config.inputs, pages_filter)
        out_dir = self.config.output_dir or _default_output_dir(self.config.inputs[0])

        self.progress_changed.emit(0, 0, "جاري تجهيز محرك سِرَاج v2 والنماذج السبعة المدمجة...")
        self._log(
            f"بدء تحويل {len(self.config.inputs)} ملف ({total_pages} ورقة) -> {out_dir} "
            f"[نموذج: {self.config.version} | تشكيل: {self.config.diacritics_mode} | أنوية: {self.config.workers}]"
        )

        model_paths = resolve_model_paths(
            version=self.config.version,
            model_dir=bundled_model_dir(),
            english=self.config.english,
        )

        if self._cancel_requested:
            raise _UserCancelled()

        self.progress_changed.emit(0, total_pages, f"جاري معالجة الأوراق (0 من {total_pages})...")

        def on_page(k: int, page: Any) -> None:
            if self._cancel_requested:
                raise _UserCancelled()
            done = k + 1
            self._log(f"تمت معالجة الورقة {done}/{total_pages}: {page.name}")
            self.progress_changed.emit(done, total_pages, f"تمت معالجة الورقة {done} من {total_pages}...")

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
            progress=on_page,
        )

        preview_text = ""
        if result.text and result.text.is_file():
            try:
                raw = result.text.read_text(encoding="utf-8", errors="replace")
                preview_text = (
                    raw[:250_000] + "\n\n... [تم اقتصار المعاينة لطول الكتاب — افتح book.txt للنص الكامل]"
                    if len(raw) > 250_000
                    else raw
                )
            except Exception:
                preview_text = ""

        artifacts: dict[str, Path] = {}
        for key, path in (
            ("docx", result.docx),
            ("epub", result.epub),
            ("searchable_pdf", result.searchable_pdf),
            ("markdown", result.markdown),
            ("html", result.html),
            ("text", result.text),
            ("jsonl", result.jsonl),
        ):
            if path is not None and Path(path).is_file():
                artifacts[key] = Path(path)

        self._log(f"اكتمل التحويل بنجاح! عدد الأوراق: {len(result.pages)} — المخرجات في: {out_dir}")
        self.progress_changed.emit(total_pages, total_pages, "اكتمل التحويل بنجاح!")
        self.finished_ok.emit(
            {
                "mode": "book",
                "text": preview_text,
                "pages": len(result.pages),
                "artifacts": artifacts,
                "out_dir": Path(out_dir),
            }
        )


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
QLabel#SectionTitle {
    color: #062F28;
    font-size: 10pt;
    font-weight: 700;
}
QLabel#FieldLabel {
    color: #3B4E45;
    font-size: 9pt;
    font-weight: 600;
}
QLabel#HintLabel {
    color: #6B7E75;
    font-size: 8.2pt;
}

/* Compact Drop Zone */
QFrame#DropZone {
    background-color: #FAF8F2;
    border: 1.5px dashed #C08A14;
    border-radius: 12px;
}
QFrame#DropZone:hover {
    background-color: #F4F8F5;
    border-color: #0B4D2C;
}
QListWidget#CleanFileList {
    background: transparent;
    border: none;
    outline: 0;
}
QListWidget#CleanFileList::item {
    background-color: #FFFFFF;
    border: 1px solid #E4DFD3;
    border-radius: 8px;
    padding: 6px 10px;
    margin: 2px 0;
    color: #062F28;
    font-weight: 600;
    font-size: 8.8pt;
}
QListWidget#CleanFileList::item:selected {
    background-color: #E5F4EC;
    border-color: #0B4D2C;
    color: #062F28;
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
    padding: 6px 10px;
    font-size: 8.8pt;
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
    padding: 6px 10px;
    color: #1A2721;
    font-size: 9pt;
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
    padding: 10px 18px;
    font-size: 10.5pt;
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
    padding: 6px 12px;
    font-size: 8.8pt;
    font-weight: 600;
}
QPushButton#TonalBtn:hover {
    background-color: #DCECE4;
    border-color: #0B4D2C;
}
QPushButton#GhostBtn {
    background-color: #FFFFFF;
    color: #364940;
    border: 1px solid #D8D2C3;
    border-radius: 9px;
    padding: 6px 12px;
    font-size: 8.8pt;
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
    padding: 10px 12px;
    font-weight: 700;
    font-size: 9pt;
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
    height: 10px;
    text-align: center;
    color: transparent;
}
QProgressBar::chunk {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #0B4D2C, stop:1 #E7B94B);
    border-radius: 5px;
}

/* Text Preview & Log */
QPlainTextEdit {
    background-color: #FCFBF8;
    border: 1px solid #E5E0D3;
    border-radius: 10px;
    padding: 10px 12px;
    color: #16221C;
    selection-background-color: #CBE7D8;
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
        self.resize(940, 650)
        self.setMinimumSize(860, 620)
        self.setAcceptDrops(True)

        self._files: list[Path] = []
        self._custom_out_dir: Path | None = None
        self._opts = EngineOptions(version=available_reader_versions()[0])
        self._worker: OcrWorker | None = None
        self._start_time: float = 0.0
        self._last_out_dir: Path | None = None
        self._last_artifacts: dict[str, Path] = {}

        self._elapsed_timer = QTimer(self)
        self._elapsed_timer.setInterval(500)
        self._elapsed_timer.timeout.connect(self._update_elapsed)

        self._load_app_icon()
        self._build_ui()
        self._refresh_offline_badge()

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
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(12)

        # ---- 1. Sleek Compact Brand Header ----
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

        self.btn_props_top = QPushButton("خصائص")
        self.btn_props_top.setObjectName("HeaderChip")
        self.btn_props_top.setIcon(_svg_icon("sliders", "#E7B94B", 15))
        self.btn_props_top.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_props_top.clicked.connect(self._open_properties)
        h_lay.addWidget(self.btn_props_top)

        self.btn_offline_badge = QPushButton("أوفلاين 7/7")
        self.btn_offline_badge.setObjectName("HeaderChip")
        self.btn_offline_badge.setIcon(_svg_icon("check_shield", "#8EF0B5", 15))
        self.btn_offline_badge.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_offline_badge.clicked.connect(self._show_models_dialog)
        h_lay.addWidget(self.btn_offline_badge)
        outer.addWidget(header)

        # ---- 2. Balanced 2-Column Workspace (Right: Compact Control Rail 380px | Left: Results & Preview) ----
        body = QHBoxLayout()
        body.setSpacing(12)
        outer.addLayout(body, 1)

        # === RIGHT COLUMN (Compact Control Rail — ~385px) ===
        ctrl_col = QVBoxLayout()
        ctrl_col.setSpacing(10)
        ctrl_wrap = QWidget()
        ctrl_wrap.setLayout(ctrl_col)
        ctrl_wrap.setFixedWidth(385)
        body.addWidget(ctrl_wrap)

        # Card A: Compact File Drop Card
        files_card = QFrame()
        files_card.setObjectName("Card")
        _apply_shadow(files_card, blur=14, y_off=2, alpha=16)
        fc = QVBoxLayout(files_card)
        fc.setContentsMargins(12, 11, 12, 11)
        fc.setSpacing(8)

        fh = QHBoxLayout()
        lbl_f = QLabel("الملفات")
        lbl_f.setObjectName("SectionTitle")
        self.lbl_file_count = QLabel("لم تُضف ملفات بعد")
        self.lbl_file_count.setObjectName("HintLabel")
        fh.addWidget(lbl_f)
        fh.addStretch(1)
        fh.addWidget(self.lbl_file_count)
        fc.addLayout(fh)

        self.drop_zone = DropZoneWidget()
        self.drop_zone.clicked_add.connect(self._browse_files)
        self.file_list = self.drop_zone.file_list
        fc.addWidget(self.drop_zone)

        f_btns = QHBoxLayout()
        f_btns.setSpacing(6)
        btn_add = QPushButton("إضافة ملفات")
        btn_add.setObjectName("TonalBtn")
        btn_add.setIcon(_svg_icon("file_plus", "#0B4D2C", 15))
        btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_add.clicked.connect(self._browse_files)

        btn_dir = QPushButton("مجلد صور")
        btn_dir.setObjectName("GhostBtn")
        btn_dir.setIcon(_svg_icon("folder", "#364940", 15))
        btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dir.clicked.connect(self._browse_folder)

        btn_clr = QPushButton("مسح")
        btn_clr.setObjectName("GhostBtn")
        btn_clr.setIcon(_svg_icon("trash", "#64748B", 14))
        btn_clr.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clr.clicked.connect(self._clear_files)

        f_btns.addWidget(btn_add, 1)
        f_btns.addWidget(btn_dir)
        f_btns.addWidget(btn_clr)
        fc.addLayout(f_btns)
        ctrl_col.addWidget(files_card)

        # Card B: Clean Essential Options (Zero Clutter, Best Defaults Always Active)
        opt_card = QFrame()
        opt_card.setObjectName("Card")
        _apply_shadow(opt_card, blur=14, y_off=2, alpha=16)
        oc = QVBoxLayout(opt_card)
        oc.setContentsMargins(12, 11, 12, 11)
        oc.setSpacing(9)

        # Row 1: Diacritics segmented pill
        r1 = QHBoxLayout()
        l_diac = QLabel("التشكيل:")
        l_diac.setObjectName("FieldLabel")
        l_diac.setFixedWidth(68)
        self.seg_diacritics = SegmentedControl([("حفظ التشكيل", "preserve"), ("بدون تشكيل", "strip")])
        r1.addWidget(l_diac)
        r1.addWidget(self.seg_diacritics, 1)
        oc.addLayout(r1)

        # Row 2: Sheet / Page Range segmented pill + contextual inline range
        r2 = QHBoxLayout()
        l_pg = QLabel("الأوراق:")
        l_pg.setObjectName("FieldLabel")
        l_pg.setFixedWidth(68)
        self.seg_pages = SegmentedControl([("كل الأوراق", "all"), ("نطاق محدد", "range")])
        self.seg_pages.changed.connect(self._on_pages_mode_changed)
        r2.addWidget(l_pg)
        r2.addWidget(self.seg_pages, 1)
        oc.addLayout(r2)

        self.range_box = QWidget()
        self.range_box.setObjectName("TransparentWrap")
        rb_lay = QVBoxLayout(self.range_box)
        rb_lay.setContentsMargins(0, 2, 0, 2)
        rb_lay.setSpacing(6)
        rb_inputs = QHBoxLayout()
        rb_inputs.setSpacing(6)
        self.edit_from = QLineEdit()
        self.edit_from.setFixedHeight(32)
        self.edit_from.setPlaceholderText("من ورقة (مثلاً 1)")
        self.edit_to = QLineEdit()
        self.edit_to.setFixedHeight(32)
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

        # Row 3: Save location (defaults cleanly next to source file)
        r3 = QHBoxLayout()
        r3.setSpacing(6)
        l_save = QLabel("الحفظ:")
        l_save.setObjectName("FieldLabel")
        l_save.setFixedWidth(68)
        self.lbl_save_path = QLabel("بجانب الملف الأصلي (تلقائي)")
        self.lbl_save_path.setObjectName("HintLabel")
        self.lbl_save_path.setWordWrap(False)
        self.btn_change_out = QPushButton("تغيير")
        self.btn_change_out.setObjectName("GhostBtn")
        self.btn_change_out.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_change_out.clicked.connect(self._browse_output_dir)
        r3.addWidget(l_save)
        r3.addWidget(self.lbl_save_path, 1)
        r3.addWidget(self.btn_change_out)
        oc.addLayout(r3)

        # Compact Engine Summary Strip
        self.lbl_props_summary = QLabel("الوضع الأفضل مُفعَّل: نموذج v2 • نسق 1-إلى-1 • هجين ذكي")
        self.lbl_props_summary.setStyleSheet(
            "background-color: #F2F7F4; color: #0B4D2C; border: 1px solid #D5E6DD;"
            "border-radius: 8px; padding: 6px 10px; font-size: 8.2pt; font-weight: 600;"
        )
        self.lbl_props_summary.setWordWrap(True)
        self.lbl_props_summary.setMinimumHeight(30)
        oc.addWidget(self.lbl_props_summary)

        ctrl_col.addWidget(opt_card)
        ctrl_col.addStretch(1)

        # Action Row (Hero CTA + Properties/Stop)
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

        # === LEFT COLUMN (Spacious Results, Preview & Progress) ===
        res_card = QFrame()
        res_card.setObjectName("Card")
        _apply_shadow(res_card, blur=14, y_off=2, alpha=16)
        rl = QVBoxLayout(res_card)
        rl.setContentsMargins(14, 12, 14, 12)
        rl.setSpacing(10)

        # Top status + slim progress strip
        st_row = QHBoxLayout()
        self.lbl_status = QLabel("جاهز للعمل — أضف ملف PDF أو صوراً واضغط «بدء التحويل والمسح الآن».")
        self.lbl_status.setStyleSheet("color: #062F28; font-weight: 600; font-size: 9.2pt;")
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

        # Modern Pill Tab Switcher (replaces boxy QTabWidget)
        self.tab_switcher = SegmentedControl(
            [("الملفات الناتجة", "files"), ("المعاينة النصية", "preview"), ("سجل العمليات", "log")]
        )
        self.tab_switcher.changed.connect(self._on_tab_switched)
        rl.addWidget(self.tab_switcher)

        self.view_stack = QStackedWidget()
        rl.addWidget(self.view_stack, 1)

        # View 0: Output Files
        v_files = QWidget()
        v_files.setObjectName("TransparentWrap")
        vf_lay = QVBoxLayout(v_files)
        vf_lay.setContentsMargins(0, 6, 0, 0)
        vf_lay.setSpacing(10)

        self.lbl_out_summary = QLabel(
            "بعد انتهاء التحويل ستظهر هنا جميع الملفات الجاهزة للفتح المباشر "
            "(Word 1-إلى-1، PDF قابل للبحث، HTML، EPUB، Markdown، نص صافي)."
        )
        self.lbl_out_summary.setObjectName("HintLabel")
        self.lbl_out_summary.setWordWrap(True)
        vf_lay.addWidget(self.lbl_out_summary)

        self.artifacts_grid = QGridLayout()
        self.artifacts_grid.setSpacing(8)
        vf_lay.addLayout(self.artifacts_grid)

        vf_lay.addStretch(1)
        self.btn_open_folder = QPushButton("فتح مجلد المخرجات في المستكشف")
        self.btn_open_folder.setObjectName("TonalBtn")
        self.btn_open_folder.setIcon(_svg_icon("open_ext", "#0B4D2C", 15))
        self.btn_open_folder.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_folder.setEnabled(False)
        self.btn_open_folder.clicked.connect(self._open_out_folder)
        vf_lay.addWidget(self.btn_open_folder)
        self.view_stack.addWidget(v_files)

        # View 1: Text Preview
        v_prev = QWidget()
        v_prev.setObjectName("TransparentWrap")
        vp_lay = QVBoxLayout(v_prev)
        vp_lay.setContentsMargins(0, 6, 0, 0)
        vp_lay.setSpacing(8)

        self.txt_preview = QPlainTextEdit()
        self.txt_preview.setReadOnly(True)
        self.txt_preview.setPlaceholderText("سيظهر النص العربي المستخرج هنا فور انتهاء المعالجة...")
        preview_font = QFont("Traditional Arabic", 14)
        if not preview_font.exactMatch():
            preview_font = QFont("Segoe UI", 11)
        self.txt_preview.setFont(preview_font)
        vp_lay.addWidget(self.txt_preview, 1)

        p_btns = QHBoxLayout()
        p_btns.setSpacing(6)
        btn_copy = QPushButton("نسخ النص بالكامل")
        btn_copy.setObjectName("TonalBtn")
        btn_copy.setIcon(_svg_icon("copy", "#0B4D2C", 14))
        btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy.clicked.connect(self._copy_preview)

        btn_save = QPushButton("حفظ كملف (.txt)")
        btn_save.setObjectName("GhostBtn")
        btn_save.setIcon(_svg_icon("save", "#364940", 14))
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._save_preview_txt)

        p_btns.addWidget(btn_copy)
        p_btns.addWidget(btn_save)
        p_btns.addStretch(1)
        vp_lay.addLayout(p_btns)
        self.view_stack.addWidget(v_prev)

        # View 2: Operation Log
        v_log = QWidget()
        v_log.setObjectName("TransparentWrap")
        vl_lay = QVBoxLayout(v_log)
        vl_lay.setContentsMargins(0, 6, 0, 0)
        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setFont(QFont("Consolas", 9))
        vl_lay.addWidget(self.txt_log, 1)
        self.view_stack.addWidget(v_log)

        # Start with Preview tab active
        self.tab_switcher.set_value("preview", emit=True)
        body.addWidget(res_card, 1)

    # ---------------- UI State & Dialogs ----------------

    def _on_tab_switched(self, key: str) -> None:
        idx = {"files": 0, "preview": 1, "log": 2}.get(key, 0)
        self.view_stack.setCurrentIndex(idx)

    def _on_pages_mode_changed(self, mode: str) -> None:
        self.range_box.setVisible(mode == "range")

    def _open_properties(self) -> None:
        dlg = PropertiesDialog(self._opts, self)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            dlg.apply_to(self._opts)
            self._update_props_summary()

    def _update_props_summary(self) -> None:
        parts = [f"نموذج {self._opts.version}"]
        if self._opts.mode == "lines":
            parts.append("وضع قراءة السطور")
        else:
            if self._opts.preserve_layout:
                parts.append("نسق 1-إلى-1")
            if self._opts.hybrid_digital:
                parts.append("هجين ذكي")
            else:
                parts.append("OCR عصبي إجباري")
            if self._opts.compress_images:
                parts.append("ضغط صور")
        self.lbl_props_summary.setText("الخصائص المفعّلة: " + " • ".join(parts))

    def _refresh_offline_badge(self) -> None:
        inv = bundled_inventory()
        present = sum(1 for k, ok in inv.items() if ok and k.endswith(".onnx"))
        if present >= 6:
            self.btn_offline_badge.setText(f"أوفلاين ({present}/7)")
        else:
            self.btn_offline_badge.setText("وضع الشبكة")

    def _show_models_dialog(self) -> None:
        root = bundled_model_dir()
        inv = bundled_inventory(root)
        lines = [f"مسار النماذج: {root or 'Hugging Face Hub (أونلاين)'}", ""]
        for rel, ok in inv.items():
            lines.append(f"{'✔' if ok else '✖'}  {rel}")
        QMessageBox.information(self, "النماذج العصبية المدمجة — SIRAG Arabic OCR", "\n".join(lines))

    # ---------------- Drag & Drop + File Management ----------------

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        paths = [Path(u.toLocalFile()) for u in event.mimeData().urls() if u.isLocalFile()]
        self._add_paths(paths)

    def _add_paths(self, paths: list[Path]) -> None:
        added = 0
        for p in paths:
            if p.is_dir():
                for child in sorted(p.iterdir()):
                    if child.is_file() and child.suffix.lower() in SUPPORTED_SUFFIXES and child not in self._files:
                        self._files.append(child)
                        self._append_list_item(child)
                        added += 1
            elif p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES and p not in self._files:
                self._files.append(p)
                self._append_list_item(p)
                added += 1
        self.drop_zone.sync_empty_state()
        self._update_file_count()
        if added and self._custom_out_dir is None:
            self.lbl_save_path.setText(f"بجانب الملف: {self._files[0].stem}_sirag_ocr")

    def _append_list_item(self, path: Path) -> None:
        tag = "PDF" if path.suffix.lower() == ".pdf" else "صورة"
        item = QListWidgetItem(f"[{tag}]  {path.name}")
        item.setToolTip(str(path))
        self.file_list.addItem(item)

    def _update_file_count(self) -> None:
        self.drop_zone.sync_empty_state()
        n = len(self._files)
        self.lbl_file_count.setText(f"{n} ملف محدد" if n else "لم تُضف ملفات بعد")

    def _browse_files(self) -> None:
        filt = "PDF & Images (*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;All Files (*.*)"
        selected, _ = QFileDialog.getOpenFileNames(self, "اختر ملفات PDF أو صور", "", filt)
        if selected:
            self._add_paths([Path(s) for s in selected])

    def _browse_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "اختر مجلداً يحتوي على صور أو ملفات PDF")
        if folder:
            self._add_paths([Path(folder)])

    def _clear_files(self) -> None:
        self._files.clear()
        self.file_list.clear()
        self.drop_zone.sync_empty_state()
        self._update_file_count()
        if self._custom_out_dir is None:
            self.lbl_save_path.setText("بجانب الملف الأصلي (تلقائي)")

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "اختر مجلد حفظ النتائج")
        if folder:
            self._custom_out_dir = Path(folder)
            self.lbl_save_path.setText(str(self._custom_out_dir))
            self.lbl_save_path.setToolTip(str(self._custom_out_dir))

    # ---------------- Build Page Spec & Run Job ----------------

    def _build_pages_spec(self) -> str:
        if self.seg_pages.value() != "range":
            return ""
        f_txt = self.edit_from.text().strip()
        t_txt = self.edit_to.text().strip()
        if not f_txt and not t_txt:
            return ""
        # Allow advanced user to type "1-5, 10" directly in either field
        if any(ch in f_txt for ch in ("-", ",")):
            return f_txt
        if f_txt and t_txt:
            return f"{f_txt}-{t_txt}"
        return f_txt or t_txt

    def _start_job(self) -> None:
        if not self._files:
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

        cfg = RunConfig(
            inputs=list(self._files),
            mode=self._opts.mode,
            output_dir=self._custom_out_dir,
            title=self._opts.title or None,
            pages_spec=pages_spec,
            version=self._opts.version,
            workers=self._opts.workers,
            page_breaks=self._opts.page_breaks,
            preserve_layout=self._opts.preserve_layout,
            compress_images=self._opts.compress_images,
            force_searchable_pdf=self._opts.force_searchable_pdf,
            hybrid_digital=self._opts.hybrid_digital,
            diacritics_mode=self.seg_diacritics.value(),
            english=self._opts.english,
            crop=self._opts.crop,
            split=self._opts.split,
        )

        self.txt_preview.clear()
        self.txt_log.clear()
        self._clear_artifact_buttons()
        self.btn_open_folder.setEnabled(False)
        self._set_running(True)
        self._start_time = time.monotonic()
        self._elapsed_timer.start()

        self._worker = OcrWorker(cfg, self)
        self._worker.progress_changed.connect(self._on_progress)
        self._worker.log_message.connect(self._append_log)
        self._worker.finished_ok.connect(self._on_finished_ok)
        self._worker.finished_error.connect(self._on_finished_error)
        self._worker.finished_cancelled.connect(self._on_finished_cancelled)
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
        self.btn_props_top.setEnabled(not running)
        self.seg_diacritics.setEnabled(not running)
        self.seg_pages.setEnabled(not running)
        if not running:
            self._elapsed_timer.stop()

    def _update_elapsed(self) -> None:
        sec = int(max(0.0, time.monotonic() - self._start_time))
        self.lbl_elapsed.setText(f"{sec // 60:02d}:{sec % 60:02d}")

    def _on_progress(self, current: int, total: int, message: str) -> None:
        self.lbl_status.setText(message)
        if total <= 0:
            self.progress.setRange(0, 0)
        else:
            self.progress.setRange(0, total)
            self.progress.setValue(current)

    def _append_log(self, line: str) -> None:
        self.txt_log.appendPlainText(line)

    def _on_finished_ok(self, payload: dict[str, Any]) -> None:
        self._elapsed_timer.stop()
        self._update_elapsed()
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.txt_preview.setPlainText(payload.get("text", ""))

        if payload["mode"] == "lines":
            conf = payload.get("confidence", 0.0)
            cnt = payload.get("count", 1)
            self.lbl_status.setText(f"تمت قراءة {cnt} صورة بنجاح — متوسط الثقة: {conf:.1f}%")
            self.tab_switcher.set_value("preview", emit=True)
        else:
            pages = payload.get("pages", 0)
            out_dir: Path | None = payload.get("out_dir")
            artifacts: dict[str, Path] = payload.get("artifacts", {})
            self._last_out_dir = out_dir
            self._last_artifacts = artifacts
            self.lbl_status.setText(f"اكتمل تحويل {pages} ورقة بنجاح! جميع الصيغ جاهزة.")
            self._populate_artifact_buttons(out_dir, artifacts)
            self.tab_switcher.set_value("files", emit=True)

    def _on_finished_error(self, err: str) -> None:
        self._elapsed_timer.stop()
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lbl_status.setText(f"حدث خطأ: {err}")
        self.tab_switcher.set_value("log", emit=True)
        QMessageBox.critical(self, "فشل التحويل", f"حدث خطأ أثناء المعالجة:\n\n{err}")

    def _on_finished_cancelled(self) -> None:
        self._elapsed_timer.stop()
        self._set_running(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.lbl_status.setText("تم إيقاف العملية.")

    def _clear_artifact_buttons(self) -> None:
        while self.artifacts_grid.count():
            item = self.artifacts_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _populate_artifact_buttons(self, out_dir: Path | None, artifacts: dict[str, Path]) -> None:
        self._clear_artifact_buttons()
        if out_dir is not None:
            self.lbl_out_summary.setText(f"تم الحفظ في:\n{out_dir}")
            self.btn_open_folder.setEnabled(True)

        labels = {
            "docx": "Word (.docx) — نسق 1-إلى-1",
            "searchable_pdf": "PDF قابل للبحث (Searchable)",
            "html": "صفحة HTML بتخطيط مكاني",
            "epub": "كتاب إلكتروني EPUB",
            "markdown": "ملف Markdown (.md)",
            "text": "نص عربي صافي (.txt)",
            "jsonl": "بيانات JSONL لـ سِرَاج",
        }
        idx = 0
        for key, label in labels.items():
            path = artifacts.get(key)
            if path is None:
                continue
            btn = QPushButton(f"  {label}")
            btn.setObjectName("ArtifactCardBtn")
            btn.setIcon(_svg_icon("doc", "#0B4D2C", 16))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setToolTip(str(path))
            btn.clicked.connect(lambda _checked=False, p=path: self._open_path(p))
            self.artifacts_grid.addWidget(btn, idx // 2, idx % 2)
            idx += 1

    def _open_out_folder(self) -> None:
        if self._last_out_dir is not None and self._last_out_dir.exists():
            self._open_path(self._last_out_dir)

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
            self.lbl_status.setText("تم نسخ النص إلى الحافظة.")

    def _save_preview_txt(self) -> None:
        text = self.txt_preview.toPlainText()
        if not text:
            return
        save_path, _ = QFileDialog.getSaveFileName(
            self, "حفظ النص المستخرج", "sirag_ocr_text.txt", "Text Files (*.txt)"
        )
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
