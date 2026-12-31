"""Regression tests for P05 A41/A42: measured spatial DOCX fit and bidi/table direction."""

from __future__ import annotations

import html
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from sirag_ocr.book.convert import build_outputs, resolve_layout_profile
from sirag_ocr.book.page import Line, Page
from sirag_ocr.book.spatial_layout import (
    FlowBlock,
    FullBand,
    GlossaryBand,
    LayoutOverflowError,
    PageLayout,
    _cell_rtl,
    _glossary_plan,
    _table_direction_rtl,
    spatial_docx_bytes,
)

SENT = (
    "تهدف هذه الدراسة إلى تطوير محرك عربي مفتوح المصدر للغة العربية الفصحى بدقة عالية "
    "في حفظ التشكيل الكامل والجداول والخرائط الأكاديمية مع الحفاظ على ترتيب الصفحات. "
)


def _para(text: str, idx: int = 0) -> FlowBlock:
    return FlowBlock(
        kind="paragraph",
        y0=10.0 + idx * 50,
        y1=60.0 + idx * 50,
        box=(80.0, 10.0 + idx * 50, 1476.0, 60.0 + idx * 50),
        text=text,
        raw_lines=2,
    )


def _table(rows: list[list[str]]) -> FlowBlock:
    return FlowBlock(
        kind="table",
        y0=10.0,
        y1=80.0,
        box=(80.0, 10.0, 1476.0, 80.0),
        rows=rows,
        spans=[[(1, 1)] * len(r) for r in rows],
        raw_lines=len(rows),
    )


def _layout(blocks: list[FlowBlock], idx: int = 1, printed: str | None = None) -> PageLayout:
    return PageLayout(
        page_index=idx,
        printed_page=printed,
        width=1556.0,
        height=2200.0,
        bands=[FullBand(blocks=blocks)],
    )


def _doc_xml(docx: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        return z.read("word/document.xml").decode("utf-8")


def test_measured_fit_reports_fits_shrink_and_overflow():
    fits_report: list[dict] = []
    spatial_docx_bytes([_layout([_para(SENT * 2)])], "اختبار", ".", fit_report=fits_report)
    assert fits_report[0]["status"] == "fits"
    assert fits_report[0]["scale"] == 1.0
    assert fits_report[0]["est_height_pt"] <= fits_report[0]["available_height_pt"]

    shrink_report: list[dict] = []
    spatial_docx_bytes([_layout([_para(SENT * 20, 0)])], "اختبار", ".", fit_report=shrink_report)
    assert shrink_report[0]["status"] == "shrunk"
    assert 0.72 <= shrink_report[0]["scale"] < 1.0
    assert shrink_report[0]["est_height_pt"] <= shrink_report[0]["available_height_pt"]
    assert shrink_report[0]["attempts"] > 1

    overflow_layout = _layout([_para(SENT * 80, 0)])
    overflow_report: list[dict] = []
    spatial_docx_bytes([overflow_layout], "اختبار", ".", fit_report=overflow_report)
    assert overflow_report[0]["status"] == "overflow"
    assert overflow_report[0]["overflow_pt"] > 0.0
    with pytest.raises(LayoutOverflowError):
        spatial_docx_bytes([overflow_layout], "اختبار", ".", strict_fit=True)


def test_measured_fit_uses_printable_height_not_fixed_635_budget():
    # ~728 pt estimated content must NOT be force-shrunk by the legacy 635pt constant
    report: list[dict] = []
    spatial_docx_bytes([_layout([_para(SENT * 18, 0)], printed=None)], "اختبار", ".", fit_report=report)
    assert report[0]["available_height_pt"] > 750.0
    assert report[0]["est_height_pt"] > 635.0
    assert report[0]["status"] == "fits"
    assert report[0]["scale"] == 1.0


def test_table_direction_inferred_from_content_and_logical_text_kept():
    latin_rows = [["Band", "Wavelength"], ["1", "0.43–0.45"], ["8", "EPSG:32636"]]
    arabic_rows = [["العنصر", "القيمة"], ["النطاق", "0.43–0.45"]]
    assert _table_direction_rtl(latin_rows) is False
    assert _table_direction_rtl(arabic_rows) is True
    assert _cell_rtl("EPSG:32636", True) is False
    assert _cell_rtl("العنصر", False) is True

    xml = _doc_xml(
        spatial_docx_bytes(
            [
                _layout([_para("القيمة 0.43–0.45 و EPSG:32636 و ١٢٣")], idx=1),
                _layout([_table(latin_rows)], idx=2),
                _layout([_table(arabic_rows)], idx=3),
            ],
            "جداول",
            ".",
        )
    )
    # Logical Unicode text (runs concatenate back to the original logical order, digits/Latin un-reversed)
    joined = "".join(
        html.unescape(t) for t in re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml)
    )
    assert "القيمة 0.43–0.45 و EPSG:32636 و ١٢٣" in joined
    tables = xml.split("<w:tbl>")[1:]
    assert len(tables) == 2
    assert "<w:bidiVisual/>" not in tables[0].split("</w:tbl>")[0]
    assert "<w:bidiVisual/>" in tables[1].split("</w:tbl>")[0]
    # Arabic paragraph carries bidi + rtl runs; Latin token gets an LTR run without w:rtl
    doc = xml.split("</w:document>")[0]
    assert "<w:bidi/>" in doc
    assert "<w:rtl/>" in doc
    assert "EPSG:32636" in doc


def test_layout_profiles_resolve_compatibly_and_write_fit_report(tmp_path):
    legacy = resolve_layout_profile(
        None, page_breaks=True, preserve_layout=True, compress_images=True, hybrid_digital=False
    )
    assert legacy == (True, True, True, False, False)
    assert resolve_layout_profile(
        "strict", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=False
    ) == (True, True, False, True, True)
    assert resolve_layout_profile(
        "reflow", page_breaks=True, preserve_layout=True, compress_images=True, hybrid_digital=True
    ) == (True, False, True, True, False)
    assert resolve_layout_profile(
        "visual", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=True
    ) == (True, True, False, False, False)
    with pytest.raises(ValueError):
        resolve_layout_profile(
            "bogus", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=False
        )

    page = Page(
        name="p0001",
        width=1556,
        height=2200,
        lines=[
            Line(
                box=(100, 100, 1400, 150),
                text="نص تجريبي للصفحة الأولى 0.43–0.45 و EPSG:32636",
                visual="نص تجريبي للصفحة الأولى 0.43–0.45 و EPSG:32636",
            )
        ],
        order=[0],
        pairs=[],
        assets=[],
    )
    out = tmp_path / "book_out"
    res = build_outputs([page], out, "اختبار", preserve_layout=True, profile="visual")
    layout_path = out / "book.layout.json"
    assert layout_path.is_file()
    payload = json.loads(layout_path.read_text(encoding="utf-8"))
    assert payload["profile"] == "visual"
    assert payload["overflow_pages"] == []
    assert payload["pages"] and payload["pages"][0]["page_index"] == 1
    manifest = json.loads(Path(res.manifest).read_text(encoding="utf-8"))
    assert "book.layout.json" in manifest["artifact_digests"]


def test_source_page_geometry_controls_docx_page_size_and_mixed_sections():
    from sirag_ocr.book.page import Source

    landscape = PageLayout(
        page_index=1,
        printed_page=None,
        width=1556.0,
        height=1100.0,
        bands=[FullBand(blocks=[_para(SENT * 2)])],
        page_width_pt=841.89,
        page_height_pt=595.28,
        rotation=0,
        crop_box=(0.0, 0.0, 841.89, 595.28),
    )
    report: list[dict] = []
    xml = _doc_xml(spatial_docx_bytes([landscape], "أفقي", ".", fit_report=report))
    assert 'w:pgSz w:w="16838" w:h="11906" w:orient="landscape"' in xml
    assert report[0]["page_width_pt"] == 841.89
    assert report[0]["page_height_pt"] == 595.28
    assert report[0]["available_height_pt"] > 500.0

    # Mixed portrait + landscape pages emit per-page section properties, not one fixed A4 size.
    portrait = PageLayout(
        page_index=2,
        printed_page="٢",
        width=1556.0,
        height=2200.0,
        bands=[FullBand(blocks=[_para(SENT)])],
        page_width_pt=595.28,
        page_height_pt=841.89,
        rotation=0,
    )
    mixed_xml = _doc_xml(spatial_docx_bytes([landscape, portrait], "مختلط", "."))
    assert mixed_xml.count("<w:sectPr>") == 2
    assert 'w:pgSz w:w="16838" w:h="11906" w:orient="landscape"' in mixed_xml
    assert 'w:pgSz w:w="11906" w:h="16838"' in mixed_xml
    assert '<w:br w:type="page"/>' not in mixed_xml


def test_glossary_plan_measures_rows_and_fits_available_height():
    band = GlossaryBand(
        right_rows=[("مصطلح عربي", "English term")] * 12,
        left_rows=[("مصطلح آخر", "Another term")] * 12,
    )
    plan = _glossary_plan(band, 760.0)
    assert plan["two_sided"] is True
    assert len(plan["rows"]) == 12
    assert plan["height_pt"] <= 760.0
    assert plan["overflow_pt"] == 0.0
    xml = _doc_xml(spatial_docx_bytes([PageLayout(1, None, 1556.0, 2200.0, [band])], "معجم", "."))
    assert "<w:bidiVisual/>" in xml
    assert 'w:trHeight' in xml
