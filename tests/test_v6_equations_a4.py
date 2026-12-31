"""Comprehensive tests for V6 Stage A4 Academic & Scientific Equations Engine + Confidence Repair."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import numpy as np

from sirag_ocr.book.confidence_repair import is_decorative_surah_banner_crop, repair_academic_line
from sirag_ocr.book.convert import build_outputs
from sirag_ocr.book.digital_equations import DigitalSpan, reconstruct_spans_to_latex
from sirag_ocr.book.equations import (
    classify_equation_script,
    decompose_visual_equation_crop,
    latex_to_mathml,
    latex_to_omml,
    split_equation_number,
    unicode_expr_to_latex,
    wrap_inline_academic_equations,
)
from sirag_ocr.book.page import Asset, Line, Page
from sirag_ocr.book.roles import Role


def test_all_seven_equation_types_to_valid_word_omml_and_mathml():
    cases = [
        # 1. Display numbered calculus / GeoAI Moran's I
        (r"I = \frac{N}{W} \sum_{i=1}^{n} w_{ij}(x_i - \bar{x}) \tag{1-2}", "latin", "<m:f>", "<m:nary>"),
        # 2. Radicals, nth roots, superscripts & subscripts
        (r"\text{RMSE} = \sqrt[2]{\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2}", "latin", "<m:rad>", "<m:acc>"),
        # 3. Arabic-script algebra & verbal fraction (RTL Math!)
        (r"\text{الكثافة الصافية} = \frac{\text{عدد السكان}}{\text{المساحة}} \times ١٠٠", "arabic", "<m:rtl/>", "<m:f>"),
        # 4. Matrices & piecewise cases
        (r"A = \begin{bmatrix} \alpha & \beta \\ \gamma & \delta \end{bmatrix}", "latin", "<m:m>", "<m:d>"),
        # 5. Statistical notation with combining marks & Unicode powers
        (unicode_expr_to_latex("χ² = 14.8, R² = 0.94, X\u0304 ± SD"), "latin", "<m:sSup>", "<m:acc>"),
        # 6. Benign water reaction equilibrium
        (unicode_expr_to_latex("2H₂ + O₂ ⇌ 2H₂O"), "chemical", "<m:sSub>", "⇌"),
    ]
    for tex, expected_script, must1, must2 in cases:
        body, _ = split_equation_number(tex)
        assert classify_equation_script(body) == expected_script
        omml = latex_to_omml(tex, display=True)
        # Must parse as strictly well-formed XML!
        ET.fromstring(omml)
        assert must1 in omml and must2 in omml

        mml = latex_to_mathml(tex, display=True)
        ET.fromstring(mml)
        assert "<math " in mml


def test_visual_2d_fraction_decomposer_arabic_and_latin():
    # Draw a synthetic 2D fraction image: LHS on right (RTL), horizontal bar in middle, eq number on left
    img = np.full((110, 520), 255, dtype=np.uint8)
    # Numerator ink above bar (x=140..360, y=18..38)
    img[22:36, 170:330] = 20
    # Horizontal fraction bar (x=135..365, y=54..56)
    img[54:56, 135:365] = 10
    # Denominator ink below bar (x=140..360, y=70..86)
    img[72:86, 180:320] = 20
    # Right side Arabic label (x=385..500)
    img[45:64, 395:495] = 20
    # Left side equation number (x=15..75)
    img[46:62, 20:70] = 20

    def fake_reader(crop: np.ndarray) -> str:
        h, w = crop.shape[:2]
        cols = np.where(crop < 128)[1]
        if w < 150 and h > 80:
            # Left crop (eq number, width ~131) vs Right crop (Arabic LHS label, width ~151 or ink on right)
            if crop.shape[1] < 140:
                return "(٢-١)"
            return "الكثافة ="
        if w < 160 and h > 80:
            return "الكثافة ="
        # Numerator ink span is 160 px wide (170..330); denominator ink span is 140 px wide (180..320)
        span = int(cols.max() - cols.min()) if len(cols) else 0
        return "عدد السكان" if span >= 150 else "المساحة الكلية"

    tex, eq_num = decompose_visual_equation_crop(img, fake_reader)
    assert "\\frac{\\text{عدد السكان}}{\\text{المساحة الكلية}}" in tex
    assert eq_num == "(٢-١)"


def test_digital_pdf_equation_span_reconstruction():
    # Word Cambria Math / LaTeX PDF: x_i^2 = (a + b) / c with horizontal vector bar
    spans = [
        DigitalSpan((40, 44, 54, 62), "𝑥"),
        DigitalSpan((55, 36, 63, 47), "2"),   # superscript
        DigitalSpan((66, 44, 80, 62), "="),
        DigitalSpan((95, 22, 145, 38), "a + b"),  # numerator
        DigitalSpan((110, 62, 130, 78), "c"),     # denominator
        DigitalSpan((210, 44, 240, 62), "(3)"),
    ]
    tex, num = reconstruct_spans_to_latex(spans, horiz_bars=[(90.0, 155.0, 49.0)])
    assert "\\frac{a + b}{c}" in tex
    assert "x^{2}" in tex
    assert num == "(3)"


def test_inline_equation_wrapping_and_full_docx_export(tmp_path: Path):
    prose = "أظهر النموذج معامل تحديد R² = 0.94 عند مستوى دلالة α ≤ 0.01 في التجربة."
    wrapped = wrap_inline_academic_equations(prose)
    assert "$R^{2} = 0.94$" in wrapped
    assert "$α ≤ 0.01$" in wrapped

    # Full academic export with both display formula asset and inline statistical math
    asset_dir = tmp_path / "src_stage"
    (asset_dir / "assets").mkdir(parents=True)
    cv2.imwrite(str(asset_dir / "assets" / "p0001_00_formula.png"), np.full((60, 240), 255, dtype=np.uint8))

    pg = Page(
        "p0001",
        800,
        1100,
        [
            Line((80, 90, 720, 130), "٢- النمذجة الرياضية", "٢- النمذجة الرياضية", Role.HEADING, start=True),
            Line((80, 150, 720, 190), prose, prose, Role.BODY, start=True),
        ],
        [0, 1],
        [],
        [
            Asset(
                label="formula",
                box=(120, 240, 680, 320),
                file="p0001_00_formula.png",
                score=0.96,
                raw_text=r"y_i = \beta_0 + \sum_{k=1}^{p} \beta_k x_{ik} \tag{1}",
            )
        ],
    )
    out_dir = tmp_path / "eq_book"
    build_outputs([pg], out_dir, "اختبار المعادلات الأكاديمية", profile="academic", _stage_dir=None)

    md = (out_dir / "book.md").read_text(encoding="utf-8")
    assert "$$\ny_i = \\beta_0 + \\sum_{k=1}^{p} \\beta_k x_{ik} \\tag{1}\n$$" in md
    assert "$R^{2} = 0.94$" in md

    eq_json = json.loads((out_dir / "book.equations.json").read_text(encoding="utf-8"))
    assert eq_json["count"] == 1
    assert eq_json["equations"][0]["equation_number"] == "(1)"

    with zipfile.ZipFile(out_dir / "book.docx") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
    ET.fromstring(doc_xml)
    assert "<m:oMathPara>" in doc_xml
    assert "<m:nary>" in doc_xml
    assert "<m:sSup>" in doc_xml  # from inline R^2 = 0.94!


def test_confidence_gated_typo_repair_and_surah_banner_guard():
    # Low-confidence optical bleed repaired ("الحيرويَّةُ" -> "الحيويَّةُ")
    assert "الحيويةُ" in repair_academic_line("خامسًا: الأقاليمُ الحيرويَّةُ", confidence=0.78)
    # High confidence (> 0.94) untouched
    assert repair_academic_line("خامسًا: الأقاليمُ الحيرويَّةُ", confidence=0.99) == "خامسًا: الأقاليمُ الحيرويَّةُ"
    # Quranic lines NEVER touched regardless of confidence
    q_line = "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ ﴿١﴾"
    assert repair_academic_line(q_line, confidence=0.40) == q_line

    # Decorative surah cartouche detection
    banner = np.full((60, 360), 250, dtype=np.uint8)
    banner[:8, :] = 30
    banner[-8:, :] = 30
    banner[:, :36] = 30
    banner[:, -36:] = 30
    assert is_decorative_surah_banner_crop(banner, "ُوَة الَاِحَما") is True
