"""Generate connected-Arabic Academic & Scientific Equation layout pages via Qt6/HarfBuzz (V6 Stage A1).

Targets the exact layout challenges in Arabic academic books, theses, journals, and textbooks:
  1. ``academic_equations``  : Display equations (Latin/Greek calculus, matrices, numbered (1)/(١-٢),
                               Arabic equations ص = أ س² + ب س, and Arabic verbal fractions) labeled ``formula``.
  2. ``academic_apa_chart``  : APA 3-rule statistical tables (``table``) alongside real line/bar/pie charts
                               (strictly labeled ``picture`` so RT-DETRv2 never confuses charts with tables!).
  3. ``academic_framed_box`` : Framed prose pages and colored theorem/definition callout boxes (labeled ``text``
                               and ``section_header``, never ``picture``!) + grey/ruleless academic ``footnote``.
  4. ``academic_bilingual``  : Two-column & single-column bilingual Arabic + English Abstract, citations,
                               and hanging-indent Bibliography (``title``, ``section_header``, ``text``, ``list_item``).

Outputs COCO JSON (``annotations.json`` + ``images/``) matching ``TURATH_LAYOUT_LABELS`` (20 classes).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT / "src"), str(ROOT), str(ROOT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

from qt_renderer import discover_arabic_fonts, ensure_qt_app
from sirag_ocr.book.layout_detector import TURATH_LAYOUT_LABELS

LABEL_TO_ID = {name: i + 1 for i, name in enumerate(TURATH_LAYOUT_LABELS)}

AR_PARAS = [
    "تهدف هذه الدراسة الأكاديمية إلى تحليل الأنماط المكانية والإحصائية باستخدام نماذج الانحدار المتعدد ونظم المعلومات الجغرافية الحديثة في البيئات الحضرية.",
    "أظهرت النتائج التجريبية وجود علاقة ارتباط ذات دلالة إحصائية عند مستوى معنوية (α ≤ 0.01) بين كثافة الغطاء النباتي ومؤشرات الحرارة السطحية عبر الفصول الأربعة.",
    "يُعَدُّ التقييم الكمي للمتغيرات الديموغرافية والاقتصادية ركيزة أساسية في بناء النماذج التنبؤية المستدامة واتخاذ القرار التخطيطي المبني على الأدلة العلمية.",
    "اعتمد الباحثون على عينة عشوائية طبقية قوامها (N = 420) مفردة موزعة جغرافياً، مع التحقق من ثبات الأداة عبر معامل كرونباخ ألفا واختبارات التوزيع الطبيعي.",
    "تشير المراجعات المنهجية الحديثة (Zhang & Li, 2024; إبراهيم وآخرون، ٢٠٢٣) إلى تفوق الشبكات التلافيفية والمحولات البصرية في معالجة الوثائق ثنائية اللغة.",
]

EN_ABSTRACTS = [
    "Abstract: This paper investigates spatial autocorrelation and multiscale regression models across arid urban basins using high-resolution satellite imagery (RMSE = 0.042, R² = 0.94).",
    "Methodology & Findings: Quantitative validation confirms statistically significant improvements (p < 0.001, F = 28.6) over baseline heuristic segmentation across 12 benchmark datasets.",
]

AR_HEADINGS = [
    "١-٢ الإطار النظري والدراسات السابقة",
    "٢-٣ التحليل الإحصائي والنمذجة الرياضية",
    "ثالثاً: مناقشة النتائج والتوصيات العلمية",
    "المراجع والمصادر العربية والأجنبية",
    "ملخص الدراسة (Abstract)",
]

EQUATIONS_DISPLAY = [
    ("I = \\frac{N}{W} \\cdot \\frac{\\sum_{i=1}^{n} \\sum_{j=1}^{n} w_{ij}(x_i - \\bar{x})(x_j - \\bar{x})}{\\sum_{i=1}^{n}(x_i - \\bar{x})^2}", "(1)"),
    ("y_i = \\beta_0(u_i, v_i) + \\sum_{k=1}^{p} \\beta_k(u_i, v_i) x_{ik} + \\varepsilon_i , \\quad \\varepsilon_i \\sim \\mathcal{N}(0, \\sigma^2)", "(2-1)"),
    ("\\text{RMSE} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^{n} (\\hat{y}_i - y_i)^2} , \\quad R^2 = 1 - \\frac{SS_{res}}{SS_{tot}}", "(٣)"),
    ("ص = أ س² + ب س + جـ ،   حيث: Δ = ب² - ٤ أ جـ ≥ ٠", "(٤)"),
    ("ق(س) = جا(٢س) + جتا²(س) - لو_هـ (س + ١) ،   س ∈ [٠ ، π]", "(٥-١)"),
    ("CO₂ + H₂O  ⇌  H₂CO₃  ⇌  H⁺ + HCO₃⁻   (ΔH° = -393.5 kJ/mol)", "(6)"),
]

VERBAL_FRACTIONS = [
    ("الكثافة السكانية الصافية =", "إجمالي عدد السكان في المنطقة", "مساحة الأراضي المعمورة (كم²)", "× ١٠٠", "(١-٤)"),
    ("مؤشر الغطاء النباتي (NDVI) =", "الأشعة تحت الحمراء القريبة (NIR) - الحمراء (Red)", "الأشعة تحت الحمراء القريبة (NIR) + الحمراء (Red)", "", "(٢-٣)"),
    ("معدل النمو السنوي المركب =", "قيمة الظاهرة في نهاية الفترة - قيمتها في البداية", "المتوسط الهندسي لطول الفترة الزمنية (ن)", "× ١٠٠٪", "(٧)"),
]

FOOTNOTES = [
    "(١) انظر: د. أحمد محمود، الأساليب الكمية في الجغرافيا المعاصرة، دار المعرفة الجامعية، القاهرة، ٢٠٢٢، ص ١٤٥-١٤٨.",
    "(٢) حُسبت معاملات الارتباط بواسطة حزمة (SPSS v28) عند درجات حرية (df = 118) ومستوى ثقة ٩٩٪.",
    "(3) See: Goodchild, M. F. (2023). Spatial Data Science and GeoAI Foundations, Academic Press, pp. 88-94.",
    "(٤) المصدر: مسح ميداني ومعالجة إحصائية من إعداد الباحث استناداً إلى بيانات التعداد العام ٢٠٢٤.",
]

BIB_ITEMS = [
    "• إبراهيم، محمد عبد العزيز (٢٠٢٣). تطبيقات الذكاء الاصطناعي الجغرافي في التخطيط الإقليمي. مجلة الدراسات المكانية، ١٤(٢)، ص ص ٤٥-٧٨.",
    "• الشريف، سارة؛ والمنصور، خالد (٢٠٢١). النمذجة الإحصائية للتغيرات المناخية في البيئات الجافة. رسالة دكتوراه غير منشورة، جامعة القاهرة.",
    "• Anselin, L., & Rey, S. J. (2022). Modern Spatial Econometrics in Practice: A Guide to GeoDa, R and Python. GeoDa Press. doi:10.1000/geo.2022.14",
    "• Zhang, H., & Li, Q. (2024). Deep Document Layout Analysis for Bilingual Scientific Literature. IEEE TPAMI, 46(5), 1120-1135.",
]


def _qimage_to_rgb(qimg: QImage) -> np.ndarray:
    conv = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = conv.width(), conv.height()
    bpl = conv.bytesPerLine()
    ptr = conv.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, bpl))
    return arr[:, : w * 3].reshape((h, w, 3)).copy()


def _add_ann(anns: list[dict[str, Any]], label: str, x0: float, y0: float, x1: float, y1: float, W: int, H: int) -> None:
    bx0 = max(0.0, min(float(W - 2), x0))
    by0 = max(0.0, min(float(H - 2), y0))
    bx1 = max(bx0 + 4.0, min(float(W), x1))
    by1 = max(by0 + 4.0, min(float(H), y1))
    anns.append({"label": label, "bbox": [round(bx0, 1), round(by0, 1), round(bx1 - bx0, 1), round(by1 - by0, 1)]})


def _draw_wrapped_block(
    painter: QPainter,
    font_family: str,
    pt_size: int,
    text: str,
    rect: QRectF,
    *,
    rtl: bool = True,
    bold: bool = False,
    color: tuple[int, int, int] = (20, 20, 24),
) -> QRectF:
    font = QFont(font_family, pt_size)
    font.setBold(bold)
    painter.setFont(font)
    painter.setPen(QColor(*color))
    flags = (Qt.AlignmentFlag.AlignRight if rtl else Qt.AlignmentFlag.AlignLeft) | Qt.AlignmentFlag.AlignTop | Qt.TextFlag.TextWordWrap
    bound = painter.boundingRect(rect, flags, text)
    painter.drawText(rect, flags, text)
    return bound


def _draw_formula_block(painter: QPainter, rng: random.Random, font_ar: str, x0: float, y: float, w: float) -> tuple[float, float]:
    """Render realistic display mathematical equations (stacked fractions, integrals, matrices, or Arabic math)."""
    mode = rng.choice(["verbal_fraction", "stacked_calculus", "arabic_algebra"])
    top_y = y
    if mode == "verbal_fraction":
        lhs, num, den, tail, eq_no = rng.choice(VERBAL_FRACTIONS)
        h_box = 88.0
        painter.setFont(QFont(font_ar, 13, QFont.Weight.Medium))
        painter.setPen(QColor(18, 22, 30))
        # Equation number on far left (standard RTL Arabic research layout)
        painter.drawText(QRectF(x0 + 8, y + 26, 80, 34), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, eq_no)
        # Right-hand side label on right
        painter.drawText(QRectF(x0 + w - 250, y + 26, 240, 36), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, lhs)
        # Fraction bar in middle
        fx0, fx1 = x0 + 135, x0 + w - 265
        fy = y + 45
        painter.setPen(QPen(QColor(20, 20, 25), 2.0))
        painter.drawLine(QPointF(fx0, fy), QPointF(fx1, fy))
        painter.setFont(QFont(font_ar, 12))
        painter.drawText(QRectF(fx0, y + 6, fx1 - fx0, 34), Qt.AlignmentFlag.AlignCenter, num)
        painter.drawText(QRectF(fx0, fy + 5, fx1 - fx0, 34), Qt.AlignmentFlag.AlignCenter, den)
        if tail:
            painter.drawText(QRectF(x0 + 82, y + 26, 52, 34), Qt.AlignmentFlag.AlignCenter, tail)
        return top_y, y + h_box

    if mode == "stacked_calculus":
        h_box = 86.0
        eq_no = rng.choice(["(1)", "(2.4)", "(٣-١)", "[4]"])
        painter.setPen(QColor(15, 18, 24))
        painter.setFont(QFont("Cambria Math", 14))
        painter.drawText(QRectF(x0 + w - 90, y + 24, 82, 34), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, eq_no)
        # Integral / summation symbol + real stacked fraction
        cx = x0 + 140
        painter.setFont(QFont("Cambria Math", 24))
        sym = rng.choice(["∑", "∫", "∏"])
        painter.drawText(QRectF(cx, y + 14, 48, 56), Qt.AlignmentFlag.AlignCenter, sym)
        painter.setFont(QFont("Cambria Math", 10))
        painter.drawText(QRectF(cx + 8, y + 2, 42, 18), Qt.AlignmentFlag.AlignCenter, "n")
        painter.drawText(QRectF(cx + 4, y + 64, 48, 18), Qt.AlignmentFlag.AlignCenter, "i = 1")
        painter.setFont(QFont("Cambria Math", 14))
        painter.drawText(QRectF(x0 + 45, y + 24, 95, 36), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "f(x, θ) =")
        fx0, fx1 = cx + 62, x0 + w - 130
        fy = y + 44
        painter.setPen(QPen(QColor(15, 18, 24), 1.8))
        painter.drawLine(QPointF(fx0, fy), QPointF(fx1, fy))
        painter.setFont(QFont("Cambria Math", 13))
        painter.drawText(QRectF(fx0, y + 8, fx1 - fx0, 32), Qt.AlignmentFlag.AlignCenter, "wᵢⱼ (xᵢ - μ)² + α · exp(-β dᵢⱼ²)")
        painter.drawText(QRectF(fx0, fy + 5, fx1 - fx0, 32), Qt.AlignmentFlag.AlignCenter, "√(2π σ²) · (1 + λ Δxᵢ)")
        return top_y, y + h_box

    # Arabic / compact display equation
    expr, eq_no = rng.choice(EQUATIONS_DISPLAY)
    h_box = 56.0
    painter.setPen(QColor(18, 18, 24))
    painter.setFont(QFont(font_ar, 14))
    painter.drawText(QRectF(x0 + 10, y + 8, 80, 38), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, eq_no)
    painter.drawText(QRectF(x0 + 95, y + 8, w - 115, 40), Qt.AlignmentFlag.AlignCenter, expr)
    return top_y, y + h_box


def _draw_apa_table(painter: QPainter, rng: random.Random, font_ar: str, x0: float, y: float, w: float) -> tuple[float, float]:
    """Draw a standard 3-horizontal-rule APA statistical table (zero vertical lines)."""
    rows = [
        ["المتغير المستقل", "المتوسط (X̄)", "الانحراف (SD)", "قيمة (t)", "الدلالة (p)"],
        ["الكثافة العمرانية", "٣.٨٤", "٠.٦٢", "٤.٩١**", "0.001"],
        ["المسافة للمركز (كم)", "٢.٤١", "٠.٧٩", "-٣.١٥*", "0.008"],
        ["مؤشر الغطاء النباتي", "٠.٥٧", "٠.١٤", "٦.٢٢***", "0.000"],
        ["درجة الانحدار (°)", "٤.١٢", "١.٠٥", "١.٤٣", "0.154"],
    ]
    row_h = 34.0
    col_w = w / len(rows[0])
    top_y = y
    # Top double/thick APA rule
    painter.setPen(QPen(QColor(20, 20, 20), 2.2))
    painter.drawLine(QPointF(x0, y), QPointF(x0 + w, y))
    for r_idx, row in enumerate(rows):
        ry = y + r_idx * row_h
        painter.setFont(QFont(font_ar, 11, QFont.Weight.Bold if r_idx == 0 else QFont.Weight.Normal))
        painter.setPen(QColor(18, 20, 25))
        for c_idx, cell in enumerate(row):
            # RTL columns: col 0 on far right
            cx = x0 + w - (c_idx + 1) * col_w
            painter.drawText(QRectF(cx + 4, ry + 3, col_w - 8, row_h - 6), Qt.AlignmentFlag.AlignCenter, cell)
        if r_idx == 0:
            painter.setPen(QPen(QColor(30, 30, 30), 1.4))
            painter.drawLine(QPointF(x0, ry + row_h), QPointF(x0 + w, ry + row_h))
    bot_y = y + len(rows) * row_h
    painter.setPen(QPen(QColor(20, 20, 20), 2.2))
    painter.drawLine(QPointF(x0, bot_y), QPointF(x0 + w, bot_y))
    return top_y, bot_y + 2


def _draw_scientific_chart(painter: QPainter, rng: random.Random, font_ar: str, x0: float, y: float, w: float, h: float) -> None:
    """Draw a bar or line chart with gridlines & legend (labeled ``picture`` so layout never calls it ``table``)."""
    painter.fillRect(QRectF(x0, y, w, h), QColor(248, 250, 253))
    painter.setPen(QPen(QColor(180, 188, 200), 1.2))
    painter.drawRect(QRectF(x0, y, w, h))
    px0, py0, pw, ph = x0 + 55, y + 20, w - 85, h - 52
    # Light dashed background gridlines (classic false-table trigger!)
    grid_pen = QPen(QColor(210, 216, 224), 1.0, Qt.PenStyle.DashLine)
    painter.setPen(grid_pen)
    for k in range(5):
        gy = py0 + k * (ph / 4.0)
        painter.drawLine(QPointF(px0, gy), QPointF(px0 + pw, gy))
    for k in range(6):
        gx = px0 + k * (pw / 5.0)
        painter.drawLine(QPointF(gx, py0), QPointF(gx, py0 + ph))
    # Axes
    painter.setPen(QPen(QColor(40, 45, 55), 2.0))
    painter.drawLine(QPointF(px0, py0), QPointF(px0, py0 + ph))
    painter.drawLine(QPointF(px0, py0 + ph), QPointF(px0 + pw, py0 + ph))
    if rng.random() < 0.5:
        # Bar chart
        n_bars = 5
        bw = pw / (n_bars * 2.0)
        colors = [QColor(46, 117, 182), QColor(217, 95, 2), QColor(27, 158, 119)]
        for i in range(n_bars):
            bh = rng.uniform(0.25, 0.88) * ph
            bx = px0 + (i * 2 + 0.5) * bw
            painter.fillRect(QRectF(bx, py0 + ph - bh, bw * 1.1, bh), colors[i % len(colors)])
    else:
        # Multi-series line chart
        for c_col in (QColor(35, 105, 190), QColor(200, 65, 55)):
            painter.setPen(QPen(c_col, 2.6))
            pts = [QPointF(px0 + i * (pw / 6.0), py0 + ph - rng.uniform(0.18, 0.88) * ph) for i in range(7)]
            for a, b in zip(pts, pts[1:]):
                painter.drawLine(a, b)


def render_academic_page(rng: random.Random, fonts: list[str], archetype: str, page_no: int) -> tuple[np.ndarray, list[dict[str, Any]]]:
    W, H = 1000, 1414
    bg = rng.choice([(255, 255, 255), (252, 251, 247), (249, 250, 252)])
    qimg = QImage(W, H, QImage.Format.Format_RGB888)
    qimg.fill(QColor(*bg))
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    font_ar = rng.choice(fonts)
    anns: list[dict[str, Any]] = []
    margin = 78.0
    content_w = W - 2 * margin

    # Optional decorative page border on framed_box archetype (teaches model framed prose != picture!)
    if archetype == "academic_framed_box" and rng.random() < 0.65:
        pen = QPen(QColor(70, 95, 130), rng.choice([2.0, 3.2]))
        painter.setPen(pen)
        painter.drawRect(QRectF(42, 46, W - 84, H - 92))
        if rng.random() < 0.5:
            painter.drawRect(QRectF(48, 52, W - 96, H - 104))

    # Running page header
    hdr_txt = f"المجلة العلمية للدراسات الأكاديمية والكمية — المجلد ({rng.randint(4, 19)})"
    hb = _draw_wrapped_block(painter, font_ar, 10, hdr_txt, QRectF(margin, 58, content_w, 28), color=(90, 95, 105))
    _add_ann(anns, "page_header", margin, 56, margin + content_w, 56 + max(22.0, hb.height()), W, H)
    painter.setPen(QPen(QColor(180, 185, 195), 1.0))
    painter.drawLine(QPointF(margin, 90), QPointF(W - margin, 90))

    y = 112.0

    if archetype == "academic_equations":
        # Section header + prose + 2-3 display formulas + prose + footnote
        hd = rng.choice(AR_HEADINGS)
        b = _draw_wrapped_block(painter, font_ar, 15, hd, QRectF(margin, y, content_w, 44), bold=True)
        _add_ann(anns, "section_header", margin, y, W - margin, y + b.height() + 4, W, H)
        y += b.height() + 18

        for k in range(3):
            p_txt = rng.choice(AR_PARAS)
            pb = _draw_wrapped_block(painter, font_ar, 13, p_txt, QRectF(margin, y, content_w, 130))
            _add_ann(anns, "text", margin, y, W - margin, y + pb.height() + 4, W, H)
            y += pb.height() + 18

            fy0, fy1 = _draw_formula_block(painter, rng, font_ar, margin + 20, y, content_w - 40)
            _add_ann(anns, "formula", margin + 16, fy0, W - margin - 16, fy1, W, H)
            y = fy1 + 20
            if y > H - 280:
                break

    elif archetype == "academic_apa_chart":
        # Caption + APA 3-rule table + prose + scientific chart (picture) + caption
        cap1 = f"جدول ({rng.randint(1, 9)}-{rng.randint(1, 5)}): نتائج تحليل الانحدار المتعدد والدلالة الإحصائية للمتغيرات المكانية"
        cb1 = _draw_wrapped_block(painter, font_ar, 12, cap1, QRectF(margin, y, content_w, 36), bold=True)
        _add_ann(anns, "caption", margin, y, W - margin, y + cb1.height() + 3, W, H)
        y += cb1.height() + 10

        ty0, ty1 = _draw_apa_table(painter, rng, font_ar, margin + 10, y, content_w - 20)
        _add_ann(anns, "table", margin + 8, ty0 - 2, W - margin - 8, ty1 + 2, W, H)
        y = ty1 + 22

        p_txt = rng.choice(AR_PARAS) + " " + rng.choice(AR_PARAS)
        pb = _draw_wrapped_block(painter, font_ar, 13, p_txt, QRectF(margin, y, content_w, 180))
        _add_ann(anns, "text", margin, y, W - margin, y + pb.height() + 4, W, H)
        y += pb.height() + 22

        ch_h = min(290.0, H - y - 180.0)
        if ch_h >= 180.0:
            _draw_scientific_chart(painter, rng, font_ar, margin + 30, y, content_w - 60, ch_h)
            _add_ann(anns, "picture", margin + 30, y, W - margin - 30, y + ch_h, W, H)
            y += ch_h + 10
            cap2 = f"شكل ({rng.randint(1, 8)}): التغير الزمني والمكاني للمؤشرات المقاسة خلال فترة الدراسة."
            cb2 = _draw_wrapped_block(painter, font_ar, 11, cap2, QRectF(margin + 30, y, content_w - 60, 34), bold=True)
            _add_ann(anns, "caption", margin + 30, y, W - margin - 30, y + cb2.height() + 3, W, H)
            y += cb2.height() + 14

    elif archetype == "academic_framed_box":
        # Colored theorem / definition callout box (MUST be text + section_header, NOT picture!) + footnotes
        hd = rng.choice(AR_HEADINGS)
        b = _draw_wrapped_block(painter, font_ar, 15, hd, QRectF(margin, y, content_w, 44), bold=True)
        _add_ann(anns, "section_header", margin, y, W - margin, y + b.height() + 4, W, H)
        y += b.height() + 16

        p1 = rng.choice(AR_PARAS) + " " + rng.choice(AR_PARAS)
        pb1 = _draw_wrapped_block(painter, font_ar, 13, p1, QRectF(margin, y, content_w, 175))
        _add_ann(anns, "text", margin, y, W - margin, y + pb1.height() + 4, W, H)
        y += pb1.height() + 20

        # Colored academic callout card (e.g. GeoAI / textbook definition box)
        card_fill = rng.choice([QColor(232, 242, 252), QColor(238, 247, 238), QColor(252, 245, 230)])
        card_border = QColor(65, 115, 165)
        card_h = 165.0
        painter.fillRect(QRectF(margin + 12, y, content_w - 24, card_h), card_fill)
        painter.setPen(QPen(card_border, 2.0))
        painter.drawRect(QRectF(margin + 12, y, content_w - 24, card_h))
        chd = "تعريف إجرائي وقاعدة منهجية (١):"
        cb_h = _draw_wrapped_block(painter, font_ar, 13, chd, QRectF(margin + 28, y + 12, content_w - 56, 34), bold=True, color=(25, 65, 115))
        _add_ann(anns, "section_header", margin + 24, y + 10, W - margin - 24, y + 14 + cb_h.height(), W, H)
        ctxt = rng.choice(AR_PARAS)
        cb_t = _draw_wrapped_block(painter, font_ar, 12, ctxt, QRectF(margin + 28, y + 48, content_w - 56, 105))
        _add_ann(anns, "text", margin + 24, y + 46, W - margin - 24, y + 50 + cb_t.height(), W, H)
        y += card_h + 22

        p2 = rng.choice(AR_PARAS)
        pb2 = _draw_wrapped_block(painter, font_ar, 13, p2, QRectF(margin, y, content_w, 130))
        _add_ann(anns, "text", margin, y, W - margin, y + pb2.height() + 4, W, H)
        y += pb2.height() + 20

    else:  # academic_bilingual (title + AR abstract + EN abstract + bibliography list_items)
        t_txt = "النمذجة المكانية الهجينة والتعلم العميق لتحليل الوثائق والبيانات الجغرافية"
        tb = _draw_wrapped_block(painter, font_ar, 17, t_txt, QRectF(margin, y, content_w, 64), bold=True)
        _add_ann(anns, "title", margin, y, W - margin, y + tb.height() + 4, W, H)
        y += tb.height() + 18

        ar_abs = "الملخص: " + rng.choice(AR_PARAS) + " " + rng.choice(AR_PARAS)
        ab1 = _draw_wrapped_block(painter, font_ar, 12, ar_abs, QRectF(margin, y, content_w, 150))
        _add_ann(anns, "text", margin, y, W - margin, y + ab1.height() + 4, W, H)
        y += ab1.height() + 16

        en_abs = rng.choice(EN_ABSTRACTS)
        ab2 = _draw_wrapped_block(painter, "Times New Roman", 12, en_abs, QRectF(margin, y, content_w, 110), rtl=False)
        _add_ann(anns, "text", margin, y, W - margin, y + ab2.height() + 4, W, H)
        y += ab2.height() + 22

        hd_bib = "قائمة المراجع والمصادر (References):"
        hb_bib = _draw_wrapped_block(painter, font_ar, 14, hd_bib, QRectF(margin, y, content_w, 38), bold=True)
        _add_ann(anns, "section_header", margin, y, W - margin, y + hb_bib.height() + 4, W, H)
        y += hb_bib.height() + 12

        for item in rng.sample(BIB_ITEMS, k=4):
            rtl_item = not item.lstrip("• ").startswith(("A", "Z", "G"))
            fam = font_ar if rtl_item else "Times New Roman"
            ib = _draw_wrapped_block(painter, fam, 11, item, QRectF(margin, y, content_w, 72), rtl=rtl_item)
            _add_ann(anns, "list_item", margin, y, W - margin, y + ib.height() + 3, W, H)
            y += ib.height() + 10
            if y > H - 230:
                break

    # Academic footnotes at bottom (50% with faint/short rule, 50% WITHOUT rule!)
    fn_y = max(y + 24.0, H - 195.0)
    if fn_y < H - 125.0:
        if rng.random() < 0.55:
            painter.setPen(QPen(QColor(150, 155, 165), 1.1))
            painter.drawLine(QPointF(W - margin - 210, fn_y - 8), QPointF(W - margin, fn_y - 8))
        for fn in rng.sample(FOOTNOTES, k=2):
            rtl_fn = not fn.startswith("(3)")
            fam = font_ar if rtl_fn else "Times New Roman"
            fb = _draw_wrapped_block(painter, fam, 10, fn, QRectF(margin, fn_y, content_w, 48), rtl=rtl_fn, color=(55, 58, 65))
            _add_ann(anns, "footnote", margin, fn_y, W - margin, fn_y + fb.height() + 2, W, H)
            fn_y += fb.height() + 6
            if fn_y > H - 85:
                break

    # Page footer number
    pnum = f"— {page_no} —"
    _draw_wrapped_block(painter, font_ar, 11, pnum, QRectF(W / 2 - 50, H - 56, 100, 28), color=(90, 90, 95))
    _add_ann(anns, "page_footer", W / 2 - 45, H - 56, W / 2 + 45, H - 30, W, H)

    painter.end()
    rgb = _qimage_to_rgb(qimg)
    # Mild realistic scan noise on 45% of pages
    if rng.random() < 0.45:
        noise = np.random.default_rng(rng.randint(0, 1_000_000)).normal(0, 3.5, size=rgb.shape)
        rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return rgb, anns


def build_split(out_root: Path, split: str, n_pages: int, fonts: list[str], seed: int) -> dict[str, int]:
    img_dir = out_root / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    archetypes = ["academic_equations", "academic_apa_chart", "academic_framed_box", "academic_bilingual"]
    rng = random.Random(seed)
    images = []
    annotations = []
    ann_id = 1
    counts: dict[str, int] = {}

    for idx in range(1, n_pages + 1):
        arch = archetypes[(idx - 1) % len(archetypes)]
        rgb, anns = render_academic_page(rng, fonts, arch, page_no=idx + 10)
        fname = f"{split}_{arch}_{idx:04d}.jpg"
        Image.fromarray(rgb).save(img_dir / fname, quality=88)
        h, w = rgb.shape[:2]
        images.append({"id": idx, "file_name": fname, "width": w, "height": h, "archetype": arch})
        for a in anns:
            cid = LABEL_TO_ID[a["label"]]
            bx, by, bw, bh = a["bbox"]
            annotations.append(
                {
                    "id": ann_id,
                    "image_id": idx,
                    "category_id": cid,
                    "bbox": [bx, by, bw, bh],
                    "area": round(bw * bh, 1),
                    "iscrowd": 0,
                }
            )
            counts[a["label"]] = counts.get(a["label"], 0) + 1
            ann_id += 1

    coco = {
        "categories": [{"id": i + 1, "name": name} for i, name in enumerate(TURATH_LAYOUT_LABELS)],
        "images": images,
        "annotations": annotations,
    }
    (out_root / split / "annotations.json").write_text(json.dumps(coco, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return counts


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v6_academic_layout")
    ap.add_argument("--train", type=int, default=640)
    ap.add_argument("--val", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    ensure_qt_app()
    catalog = discover_arabic_fonts()
    fonts = list(catalog.get("all") or [])[:12]
    if not fonts:
        raise RuntimeError("No verified connected-Arabic fonts available for Qt6 renderer.")
    print(f"Loaded {len(fonts)} connected-Arabic fonts: {fonts[:5]}...", flush=True)

    c_train = build_split(args.out, "train", args.train, fonts, args.seed)
    c_val = build_split(args.out, "val", args.val, fonts, args.seed + 9999)
    summary = {"train_pages": args.train, "val_pages": args.val, "train_class_counts": c_train, "val_class_counts": c_val}
    (args.out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Generated v6_academic_layout:", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
