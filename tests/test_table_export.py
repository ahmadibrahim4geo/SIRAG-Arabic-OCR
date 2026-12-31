"""A34 export tests: canonical grid -> Word/HTML/Excel, review flags, blank forms."""

from __future__ import annotations

import html
import io
import json
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from PIL import Image

from sirag_ocr.book.analyze import _mark_unreadable_cells
from sirag_ocr.book.convert import build_outputs, load_pages
from sirag_ocr.book.export import blocks, docx_bytes
from sirag_ocr.book.page import Asset, Page
from sirag_ocr.book.spatial_layout import analyze_book_layouts, render_spatial_html, spatial_docx_bytes
from sirag_ocr.book.table_export import bidi_runs, docx_table_xml, html_table, xlsx_bytes
from sirag_ocr.book.table_grid import GridCell, TableGrid

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def _cell(row, col, rowspan=1, colspan=1, box=(0, 0, 10, 10), **kw):
    return GridCell(row=row, col=col, rowspan=rowspan, colspan=colspan, box=box, **kw)


def _sample_grid(direction: str = "rtl") -> TableGrid:
    cells = [
        _cell(
            0, 0, colspan=2, box=(0, 0, 150, 20), text="عنوان الجدول", is_header=True,
            shading=(1.0, 0.5, 0.0), borders={"top": "single", "bottom": "single", "left": "single", "right": "single"},
        ),
        _cell(
            0, 2, rowspan=2, box=(150, 0, 200, 40), text="العمود", is_header=True,
            shading=(0.9, 0.9, 0.9), borders={"top": "single", "bottom": "single", "left": "single", "right": "single"},
        ),
        _cell(
            1, 0, box=(0, 20, 100, 40), text="0.43–0.45", direction="rtl",
            borders={"top": "single", "bottom": "single", "left": "single", "right": "single"},
        ),
        _cell(
            1, 1, box=(100, 20, 150, 40), text="EPSG:32636", direction="ltr",
            shading=(0.5, 0.5, 0.5), borders={"top": "single", "bottom": "single", "left": "single", "right": "single"},
        ),
        _cell(
            2, 0, colspan=3, box=(0, 40, 200, 60), text="",
            borders={"top": "single", "bottom": "none", "left": "none", "right": "single"},
        ),
    ]
    return TableGrid(
        rows=3,
        cols=3,
        cells=cells,
        bbox=(0, 0, 200, 60),
        direction=direction,
        col_widths=[90.0, 60.0, 50.0],
        row_heights=[20.0, 20.0, 20.0],
        header_rows=1,
        source="pdf_vector",
        kind="data",
    )


def _run_text(xml: str) -> str:
    return "".join(html.unescape(t) for t in re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml))


def test_canonical_docx_gridspans_vmerge_widths_shading_and_bidi():
    grid = _sample_grid("rtl")

    def para(text: str, rtl: bool, bold: bool) -> str:
        bidi = "<w:bidi/>" if rtl else '<w:bidi w:val="0"/>'
        b = "<w:b/>" if bold else ""
        run = (
            f'<w:r><w:rPr>{b}{"<w:rtl/>" if rtl else ""}</w:rPr>'
            f'<w:t xml:space="preserve">{html.escape(text)}</w:t></w:r>'
        )
        return f"<w:p><w:pPr>{bidi}</w:pPr>{run}</w:p>"

    xml = docx_table_xml(grid, 9000, para)
    root = ET.fromstring(f'<root xmlns:w="{W_NS}">{xml}</root>')
    ns = {"w": W_NS}
    tbl = root.find("w:tbl", ns)
    assert tbl is not None
    assert tbl.find("w:tblPr/w:bidiVisual", ns) is not None
    grid_cols = [int(c.get(f"{{{W_NS}}}w")) for c in tbl.findall("w:tblGrid/w:gridCol", ns)]
    assert len(grid_cols) == 3
    assert sum(grid_cols) == 9000
    assert len(set(grid_cols)) == 3  # computed variable widths, not equal
    # bidiVisual lays columns right-to-left: gridCol order matches row cell order (col2, col1, col0).
    assert grid_cols == [2250, 2700, 4050]
    rows = tbl.findall("w:tr", ns)
    assert len(rows) == 3
    row0_tcs = rows[0].findall("w:tc", ns)
    assert [int(tc.find("w:tcPr/w:tcW", ns).get(f"{{{W_NS}}}w")) for tc in row0_tcs] == [2250, 6750]
    spans = [int(g.get(f"{{{W_NS}}}val")) for g in tbl.findall(".//w:gridSpan", ns)]
    assert spans.count(2) == 1 and spans.count(3) == 1
    vmerges = tbl.findall(".//w:vMerge", ns)
    assert any(v.get(f"{{{W_NS}}}val") == "restart" for v in vmerges)
    assert any(v.get(f"{{{W_NS}}}val") is None for v in vmerges)  # continuation of rowspan
    shades = [s.get(f"{{{W_NS}}}fill") for s in tbl.findall(".//w:shd", ns)]
    assert "FF8000" in shades
    assert "E6E6E6" in shades  # 0.9 rounds to 230 = E6
    assert "808080" in shades  # 0.5
    # Per-cell borders preserve "none" as w:val="nil" on the merged empty cell.
    nil_edges = [
        b.tag.split("}")[1]
        for borders_el in tbl.findall(".//w:tcBorders", ns)
        for b in borders_el
        if b.get(f"{{{W_NS}}}val") == "nil"
    ]
    assert {"bottom", "left"} <= set(nil_edges)
    # RTL ordering: row 0 cells appear right-to-left: "العمود" (col2) then "عنوان الجدول" (cols0-1).
    row0_text = "".join(rows[0].itertext())
    assert row0_text.find("العمود") < row0_text.find("عنوان الجدول")
    # Empty merged bottom cell must not invent text or duplicate covered slots.
    row2_text = "".join(rows[2].itertext())
    assert row2_text == ""
    assert _run_text(xml).count("EPSG:32636") == 1
    assert _run_text(xml).count("العمود") == 1
    # Cell direction is explicit: EPSG cell ltr, Arabic cell rtl.
    tcs = tbl.findall(".//w:tc", ns)
    epsg_tc = next(tc for tc in tcs if "EPSG:32636" in "".join(tc.itertext()))
    assert any(
        b.get(f"{{{W_NS}}}val") == "0" for b in epsg_tc.findall(".//w:bidi", ns)
    )
    ar_tc = next(tc for tc in tcs if "عنوان الجدول" in "".join(tc.itertext()))
    assert ar_tc.find(".//w:bidi", ns) is not None
    assert ar_tc.find(".//w:b", ns) is not None  # header bold

    # LTR table: no bidiVisual, cells emitted left-to-right.
    ltr = docx_table_xml(
        TableGrid(
            rows=1,
            cols=2,
            cells=[
                _cell(0, 0, box=(0, 0, 5, 5), text="Left"),
                _cell(0, 1, box=(5, 0, 10, 5), text="Right"),
            ],
            bbox=(0, 0, 10, 5),
            direction="ltr",
            col_widths=[2.0, 3.0],
        ),
        1000,
        para,
    )
    assert "<w:bidiVisual/>" not in ltr
    assert ltr.find("Left") < ltr.find("Right")


def test_bidi_number_range_protection_in_docx_runs():
    # The real export/_runs path must keep logical text and emit numeric ranges as LTR runs.
    rows = [["العنصر", "القيمة"], ["النطاق", "0.43–0.45"], ["الوحدة", "EPSG:32636"]]
    grid = TableGrid.from_legacy_rows(rows, [], (0, 0, 100, 50), source="table_lines")
    assert grid is not None
    xml = docx_table_xml(
        grid,
        9000,
        lambda text, rtl, bold: (
            f'<w:p>{"<w:bidi/>" if rtl else ""}'
            + "".join(
                f'<w:r>{"" if is_ltr else "<w:rPr><w:rtl/></w:rPr>"}'
                f'<w:t xml:space="preserve">{html.escape(seg)}</w:t></w:r>'
                for seg, is_ltr in bidi_runs(text)
            )
            + "</w:p>"
        ),
    )
    number_ts = re.findall(r"<w:t[^>]*>(.*?)</w:t>", xml)
    assert any("0.43–0.45" in t for t in number_ts)
    assert "".join(html.unescape(t) for t in number_ts).count("0.43–0.45") == 1
    # EPSG token is a single LTR run without <w:rtl/>.
    runs = re.findall(r"<w:r>(.*?)</w:r>", xml)
    epsg_run = next(r for r in runs if "EPSG:32636" in r)
    assert "<w:rtl/>" not in epsg_run.split("<w:t")[0]
    range_run = next(r for r in runs if "0.43" in r)
    assert "<w:rtl/>" not in range_run.split("<w:t")[0]


def test_html_table_exports_canonical_attributes_and_roundtrips_to_docx(tmp_path):
    grid = _sample_grid("rtl")
    markup = html_table(grid, caption="جدول تجريبي", css_class="data-tbl")
    assert 'dir="rtl"' in markup
    assert '<caption>جدول تجريبي</caption>' in markup
    assert "<colgroup>" in markup
    assert 'rowspan="2"' in markup and 'colspan="2"' in markup and 'colspan="3"' in markup
    assert "background-color:#FF8000" in markup
    assert "border-bottom:none" in markup
    # Empty shared cell stays empty (no invented text).
    soup = re.findall(r"<td[^>]*>(.*?)</td>", markup)
    assert soup.count("") == 1
    assert soup.count("EPSG:32636") == 1

    parsed = blocks([markup], page_breaks=False)
    assert len(parsed) == 1 and parsed[0].kind == "table"
    assert parsed[0].table_grid is not None
    assert parsed[0].caption == "جدول تجريبي"
    docx = docx_bytes(parsed, {}, "", tmp_path)
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert '<w:gridSpan w:val="2"/>' in xml
    assert '<w:gridSpan w:val="3"/>' in xml
    assert '<w:vMerge w:val="restart"/>' in xml
    assert "<w:vMerge/>" in xml
    assert "<w:bidiVisual/>" in xml
    assert "FF8000" in xml
    assert "EPSG:32636" in xml
    assert xml.count("EPSG:32636") == 1
    # EPSG cell paragraph is explicitly LTR (w:bidi w:val="0" and no w:rtl on its run)
    # while header paragraphs are explicitly RTL (<w:bidi/>).
    epsg_tc = next(
        m for m in re.findall(r"<w:tc>.*?</w:tc>", xml) if "EPSG:32636" in m
    )
    assert '<w:bidi w:val="0"/>' in epsg_tc
    epsg_run = next(m for m in re.findall(r"<w:r>(.*?)</w:r>", epsg_tc) if "EPSG:32636" in m)
    assert "<w:rtl/>" not in epsg_run.split("<w:t")[0]
    header_tc = next(m for m in re.findall(r"<w:tc>.*?</w:tc>", xml) if "عنوان الجدول" in m)
    assert "<w:bidi/>" in header_tc and '<w:bidi w:val="0"/>' not in header_tc


def test_xlsx_workbook_has_merged_cells_direction_styles_and_no_duplicates():
    grid = _sample_grid("rtl")
    data = xlsx_bytes([("الجدول الأول", grid)])
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        assert {"[Content_Types].xml", "xl/workbook.xml", "xl/styles.xml", "xl/worksheets/sheet1.xml"} <= names
        wb = z.read("xl/workbook.xml").decode("utf-8")
        assert "<sheet name=\"الجدول الأول\"" in wb
        for part in ("[Content_Types].xml", "_rels/.rels", "xl/workbook.xml", "xl/_rels/workbook.xml.rels", "xl/styles.xml", "xl/worksheets/sheet1.xml"):
            ET.fromstring(z.read(part))  # every part is well-formed XML
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        styles = z.read("xl/styles.xml").decode("utf-8")
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    view = sheet.find("m:sheetViews/m:sheetView", ns)
    assert view is not None and view.get("rightToLeft") == "1"
    merges = [m.get("ref") for m in sheet.findall("m:mergeCells/m:mergeCell", ns)]
    # RTL sheets mirror visual columns into Excel A.. so column A displays on the right.
    assert set(merges) == {"B1:C1", "A1:A2", "A3:C3"}
    cells = {c.get("r"): "".join(t.text or "" for t in c.findall(".//m:t", ns)) for c in sheet.findall(".//m:c", ns)}
    assert cells["B1"] == "عنوان الجدول"
    assert cells["A1"] == "العمود"
    assert cells["A3"] == ""  # empty merged form-like cell preserved, no invented text
    assert list(cells.values()).count("EPSG:32636") == 1
    assert sheet.find("m:cols", ns) is not None
    assert len(sheet.findall("m:cols/m:col", ns)) == 3
    assert "FF8000" in styles
    assert "<b/>" in styles  # bold header font registered


def test_spatial_layout_keeps_blank_form_table_and_canonical_grid(tmp_path):
    grid = TableGrid.from_legacy_rows([["", ""], ["", ""]], [], (100, 100, 500, 300), source="pdf_vector")
    assert grid is not None and grid.kind == "form"
    asset = Asset(
        label="table",
        box=(100, 100, 500, 300),
        file="p0001_00_table.png",
        score=1.0,
        cells=grid.to_legacy_rows()[0],
        spans=[],
        table_source="pdf_vector",
        table_grid=grid.to_dict(),
    )
    page = Page(
        name="p0001",
        width=1556,
        height=2200,
        lines=[],
        order=[],
        pairs=[],
        assets=[asset],
    )
    layouts = analyze_book_layouts([page])
    table_blocks = [
        b
        for band in layouts[0].bands
        if hasattr(band, "blocks")
        for b in band.blocks
        if b.kind == "table"
    ]
    assert len(table_blocks) == 1
    assert table_blocks[0].table_grid is not None and table_blocks[0].rows == [["", ""], ["", ""]]
    markup = render_spatial_html("كتاب", layouts)
    assert 'dir="rtl"' in markup and "<colgroup>" in markup
    assert "<table" in markup and "data-grid=" in markup
    assert "<img" not in markup  # blank form is a table, not a figure crop
    docx = spatial_docx_bytes(layouts, "كتاب", tmp_path)
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert "<w:tbl>" in xml and "<w:bidiVisual/>" in xml
    assert xml.count("<w:tr>") == 2
    assert '<w:tcW w:w=' in xml


def test_convert_manifest_records_table_review_and_optional_xlsx(tmp_path):
    grid = TableGrid(
        rows=2,
        cols=2,
        cells=[
            _cell(0, 0, box=(100, 100, 250, 150), text="العنصر", is_header=True, shading=(0.85, 0.85, 0.85)),
            _cell(0, 1, box=(250, 100, 400, 150), text="القيمة", is_header=True, shading=(0.85, 0.85, 0.85)),
            _cell(1, 0, box=(100, 150, 250, 200), text="النطاق"),
            _cell(1, 1, box=(250, 150, 400, 200), text="", flags=("unreadable",)),
        ],
        bbox=(100, 100, 400, 200),
        direction="rtl",
        col_widths=[150.0, 150.0],
        row_heights=[50.0, 50.0],
        header_rows=1,
        source="pdf_vector",
        kind="data",
    )
    asset = Asset(
        label="table",
        box=(100, 100, 400, 200),
        file="p0001_00_table.png",
        score=1.0,
        cells=grid.to_legacy_rows()[0],
        spans=[],
        table_source="pdf_vector",
        table_grid=grid.to_dict(),
    )
    page = Page(name="p0001", width=1556, height=2200, lines=[], order=[], pairs=[], assets=[asset])
    out = tmp_path / "book"
    result = build_outputs(
        [page],
        out,
        "كتاب",
        preserve_layout=True,
        profile="visual",
        xlsx=True,
    )
    assert result.xlsx == out / "book.xlsx" and result.xlsx.is_file()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "book.xlsx" in manifest["artifact_digests"]
    assert manifest["table_review"] == [
        {
            "page": "p0001",
            "asset": "p0001_00_table.png",
            "table_source": "pdf_vector",
            "row": 1,
            "col": 1,
            "rowspan": 1,
            "colspan": 1,
            "text": "",
            "flags": ["unreadable"],
            "action": "review_required_no_autofill",
        }
    ]
    docx = (out / "book.docx").read_bytes()
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    assert '<w:gridSpan' not in xml  # 2x2 has no merged spans, cells real
    assert xml.count("النطاق") == 1
    # HTML marks review cell with data-flags and keeps it empty.
    page_html = (out / "book.html").read_text(encoding="utf-8")
    assert 'data-flags="unreadable"' in page_html and "needs-review" in page_html
    # Loading cached pages preserves the canonical grid (no second OCR).
    pages = load_pages(out)
    assert [p.name for p in pages] == ["p0001"]
    assert pages[0].assets[0].table_grid is not None

    # Re-export into the same directory without --xlsx retires the stale converter-owned workbook.
    result2 = build_outputs(
        pages,
        out,
        "كتاب",
        preserve_layout=True,
        profile="visual",
        xlsx=False,
    )
    assert result2.xlsx is None
    assert not (out / "book.xlsx").exists()
    manifest2 = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert "book.xlsx" not in manifest2["artifact_digests"]
    assert manifest2["table_review"] == manifest["table_review"]


def test_mark_unreadable_cells_flags_only_ink_empty_cells():
    # 2x2 grid in pixel space: top-left blank white, top-right empty with ink blob,
    # bottom-left replacement glyph text, bottom-right ordinary text.
    grid = TableGrid(
        rows=2,
        cols=2,
        cells=[
            _cell(0, 0, box=(0, 0, 100, 50), text=""),
            _cell(0, 1, box=(100, 0, 200, 50), text=""),
            _cell(1, 0, box=(0, 50, 100, 100), text="\ufffd"),
            _cell(1, 1, box=(100, 50, 200, 100), text="0.43"),
        ],
        bbox=(0, 0, 200, 100),
        source="pdf_vector",
    )
    arr = np.full((100, 200), 255, dtype=np.uint8)
    arr[15:35, 120:180] = 0  # visible ink in top-right empty cell
    image = Image.fromarray(arr, mode="L")
    marked = _mark_unreadable_cells(grid, image)
    c00 = marked.cell_at(0, 0)
    c01 = marked.cell_at(0, 1)
    c10 = marked.cell_at(1, 0)
    c11 = marked.cell_at(1, 1)
    assert c00.flags == ()
    assert c01.flags == ("unreadable",) and c01.text == ""  # preserved empty, never filled
    assert "unreadable_glyph" in c10.flags and c10.text == "\ufffd"
    assert c11.flags == () and c11.text == "0.43"
