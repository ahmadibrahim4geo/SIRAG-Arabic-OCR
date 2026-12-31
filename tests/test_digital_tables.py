"""Geometry-first PDF vector table extraction tests (P04 A29/A30)."""

from __future__ import annotations

from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
import pytest

from sirag_ocr.book.digital_tables import (
    _cell_text,
    _Char,
    _line_reconstruct,
    _page_geometry,
    _table_text_corruption,
    extract_digital_tables,
    extract_digital_tables_from_page,
    page_chars,
)
from sirag_ocr.book.table_grid import GridCell, TableGrid

ROOT = Path(__file__).resolve().parents[1]
DOC_TABLES = ROOT / "runs" / "v4" / "p06" / "bundle" / "source_pdf" / "doc_tables.pdf"
PRAYER_TABLE = ROOT / "File Tisting" / "prayer_table.pdf"


def _make_pdf(path: Path, ops: list[str], *, width: float = 300.0, height: float = 220.0, rotate: int = 0):
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(width, height))
    font = pdf.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding,
        )
    )
    page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    page.Contents = pdf.make_stream("\n".join(ops).encode("latin-1"))
    if rotate:
        page.obj["/Rotate"] = rotate
    pdf.save(path)
    pdf.close()
    return path


def _txt(x: float, y: float, text: str, size: float = 12.0) -> str:
    # Coordinates are given in top-left view space for test readability.
    return f"BT /F1 {size} Tf 1 0 0 1 {x} {220 - y} Tm ({text}) Tj ET"


def _hline(y_view: float, x0: float, x1: float, *, width: float = 1.0) -> str:
    return f"0 0 0 RG {width} w {x0} {220 - y_view} m {x1} {220 - y_view} l S"


def _vline(x: float, y0_view: float, y1_view: float, *, width: float = 1.0) -> str:
    return f"0 0 0 RG {width} w {x} {220 - y0_view} m {x} {220 - y1_view} l S"


def _shade(x0: float, y0_view: float, x1: float, y1_view: float, gray: float) -> str:
    return f"{gray} g {x0} {220 - y1_view} {x1 - x0} {y1_view - y0_view} re f"


def _built_grid_pdf(path: Path) -> Path:
    """4 rows x 3 cols: title spans 3 cols, col0 rows2-3 merged, one empty cell."""
    xs = [20.0, 130.0, 215.0, 300.0]
    ys = [40.0, 75.0, 110.0, 145.0, 180.0]
    ops: list[str] = []
    # shading on first two rows (header)
    ops.append(_shade(xs[0], ys[0], xs[-1], ys[1], 0.3))
    ops.append(_shade(xs[0], ys[1], xs[-1], ys[2], 0.75))
    # horizontal rules: top/outer/bottom complete; interior missing for merged cells
    ops.append(_hline(ys[0], xs[0], xs[-1]))
    for y in ys[1:-1]:
        for c in range(3):
            # skip segment between merged rows 2 and 3 in col 0 (y = ys[3])
            if y == ys[3] and c == 0:
                continue
            ops.append(_hline(y, xs[c], xs[c + 1]))
    ops.append(_hline(ys[-1], xs[0], xs[-1]))
    # vertical rules: outer full; interior missing through title row (row 0)
    ops.append(_vline(xs[0], ys[0], ys[-1]))
    ops.append(_vline(xs[-1], ys[0], ys[-1]))
    for x in xs[1:-1]:
        ops.append(_vline(x, ys[1], ys[-1]))
    # text (top-left view coordinates)
    ops.append(_txt(xs[0] + 20, ys[0] + 22, "Quarterly Report"))
    ops.append(_txt(xs[0] + 12, ys[1] + 22, "Item"))
    ops.append(_txt(xs[1] + 12, ys[1] + 22, "Count"))
    ops.append(_txt(xs[2] + 12, ys[1] + 22, "Total"))
    ops.append(_txt(xs[1] + 10, ys[2] + 21, "42"))
    ops.append(_txt(xs[2] + 10, ys[2] + 21, "1,234.50"))
    ops.append(_txt(xs[0] + 12, ys[2] + 35, "Merged"))
    ops.append(_txt(xs[1] + 10, ys[3] + 21, "-7"))
    # row 3 stress: cell (row3,col2) intentionally empty
    return _make_pdf(path, ops, width=320.0)


def test_doc_tables_exact_grid_and_text():
    ex = extract_digital_tables(DOC_TABLES)
    assert ex.diagnostics["tables"] == 1
    assert ex.diagnostics["layout_frames"] == 0
    assert ex.diagnostics["text_health"]["usable"] is True
    (table,) = ex.tables
    assert (table.rows, table.cols) == (3, 2)
    assert table.direction == "rtl"
    assert table.kind == "data"
    assert table.header_rows == 1
    assert table.bbox == pytest.approx((34.0, 84.15, 561.3, 148.65), abs=0.2)
    rows, spans = table.to_legacy_rows()
    assert rows == [["العنصر", "القيمة"], ["النطاق", "0.43–0.45"], ["الوحدة", "EPSG:32636"]]
    assert spans == []
    # per-cell direction: Latin cell LTR, Arabic cells RTL, digits-only inherits table direction
    assert table.cell_at(2, 0).direction == "ltr"
    assert table.cell_at(1, 0).direction == "rtl"
    assert table.cell_at(1, 0).text == "0.43–0.45"
    assert table.cell_at(0, 0).direction == "rtl"
    assert all(c.borders[k] == "single" for c in table.cells for k in ("top", "bottom", "left", "right"))
    # header row shaded, body rows unshaded
    assert all(c.shading is not None for c in table.cells if c.row == 0)
    assert all(c.shading is None for c in table.cells if c.row > 0)


def test_synthetic_merged_shaded_grid(tmp_path):
    pdf = _built_grid_pdf(tmp_path / "grid.pdf")
    ex = extract_digital_tables(pdf)
    assert ex.diagnostics["tables"] == 1
    (table,) = ex.tables
    assert (table.rows, table.cols) == (4, 3)
    assert table.direction == "ltr"
    assert table.header_rows == 2
    assert table.kind == "data"
    assert table.bbox == pytest.approx((20.0, 40.0, 300.0, 180.0))
    assert table.col_widths == pytest.approx([110.0, 85.0, 85.0])
    assert table.row_heights == pytest.approx([35.0, 35.0, 35.0, 35.0])
    # title cell spans all 3 columns; col0 merged across rows 2..3
    title = table.cell_at(0, 0)
    assert (title.rowspan, title.colspan) == (1, 3)
    assert title.text == "Quarterly Report"
    assert title.is_header
    merged = table.cell_at(2, 0)
    assert (merged.rowspan, merged.colspan) == (2, 1)
    assert merged.text == "Merged"
    assert not merged.is_header
    assert table.cell_at(1, 0).text == "Item"
    assert table.cell_at(1, 1).text == "Count"
    assert table.cell_at(1, 2).text == "Total"
    # empty cell is a real cell, not dropped
    assert table.cell_at(3, 2).text == ""
    assert table.cell_at(3, 2).empty
    assert table.cell_at(3, 1).text == "-7"
    assert table.cell_at(2, 2).text == "1,234.50"
    # header shading captured; body cell unshaded
    assert table.cell_at(0, 0).shading == pytest.approx((0.3, 0.3, 0.3), abs=0.01)
    assert table.cell_at(1, 0).shading == pytest.approx((0.75, 0.75, 0.75), abs=0.01)
    assert table.cell_at(2, 0).shading is None
    # borders around merged cells remain present, interior removed edge not drawn
    assert merged.borders["left"] == "single"
    assert merged.borders["right"] == "single"


def test_blank_ruled_grid_is_kept_as_form(tmp_path):
    xs = [20.0, 100.0, 180.0, 260.0]
    ys = [30.0, 70.0, 110.0, 150.0]
    ops = [_hline(y, xs[0], xs[-1]) for y in ys] + [_vline(x, ys[0], ys[-1]) for x in xs]
    pdf = _make_pdf(tmp_path / "blank.pdf", ops, width=280, height=180)
    ex = extract_digital_tables(pdf)
    assert ex.diagnostics["tables"] == 1
    (table,) = ex.tables
    assert (table.rows, table.cols) == (3, 3)
    assert len(table.cells) == 9
    assert all(c.empty and c.text == "" for c in table.cells)
    assert table.kind == "form"
    assert table.direction == "rtl"


def test_vector_rules_drawn_as_thin_filled_rects_and_shading(tmp_path):
    # Word often paints borders as thin filled rectangles instead of strokes.
    xs = [20.0, 120.0, 220.0]
    ys = [30.0, 80.0, 130.0]
    ops: list[str] = []
    ops.append(_shade(xs[0], ys[0], xs[-1], ys[1], 0.5))
    for y in ys:
        ops.append(f"0 g {xs[0]} {220 - y} {xs[-1] - xs[0]} 0.8 re f")
    for x in xs:
        ops.append(f"0 g {x} {220 - ys[-1]} 0.8 {ys[-1] - ys[0]} re f")
    ops.append(_txt(35, 65, "Header"))
    ops.append(_txt(135, 65, "Value"))
    ops.append(_txt(35, 115, "Body"))
    ops.append(_txt(135, 115, "9"))
    pdf = _make_pdf(tmp_path / "rect_rules.pdf", ops)
    ex = extract_digital_tables(pdf)
    assert ex.diagnostics["tables"] == 1
    (table,) = ex.tables
    assert (table.rows, table.cols) == (2, 2)
    assert table.header_rows == 1
    assert table.direction == "ltr"
    assert table.cell_at(0, 0).text == "Header"
    assert table.cell_at(0, 1).text == "Value"
    assert table.cell_at(1, 0).text == "Body"
    assert table.cell_at(1, 1).text == "9"
    # legacy Asset row lists are always right-to-left slots
    rows, _ = table.to_legacy_rows()
    assert rows == [["Value", "Header"], ["9", "Body"]]
    assert table.cell_at(0, 0).shading is not None


def test_no_rules_page_returns_no_tables(tmp_path):
    pdf = _make_pdf(tmp_path / "prose.pdf", [_txt(20, 40, "Just a line of prose.")])
    ex = extract_digital_tables(pdf)
    assert ex.tables == []
    assert ex.layout_frames == []
    assert ex.diagnostics["tables"] == 0
    assert ex.diagnostics["raw_h_rules"] == 0


def test_decorative_single_box_is_layout_frame_not_table(tmp_path):
    ops = [_hline(20, 10, 290), _hline(200, 10, 290), _vline(10, 20, 200), _vline(290, 20, 200)]
    ops.append(_txt(40, 60, "Page frame"))
    pdf = _make_pdf(tmp_path / "frame.pdf", ops)
    ex = extract_digital_tables(pdf)
    assert ex.tables == []
    assert len(ex.layout_frames) == 1
    assert ex.layout_frames[0].kind == "layout"
    assert (ex.layout_frames[0].rows, ex.layout_frames[0].cols) == (1, 1)


def test_rotated_page_is_skipped_with_reason(tmp_path):
    pdf = _make_pdf(tmp_path / "rot.pdf", [_txt(20, 40, "x")], rotate=90)
    ex = extract_digital_tables(pdf)
    assert ex.tables == []
    assert ex.diagnostics["skipped"] == "unsupported_page_rotation_90"


def test_from_page_api_matches_path_and_derives_geometry():
    with pikepdf.open(DOC_TABLES) as pdf:
        page = pdf.pages[0]
        width, height, rotate, blend = _page_geometry(page)
        doc = pdfium.PdfDocument(str(DOC_TABLES))
        try:
            p = doc[0]
            _, ph = p.get_size()
            chars = page_chars(p, float(ph))
        finally:
            doc.close()
        ex = extract_digital_tables_from_page(page, chars)
    assert width == pytest.approx(595.3, abs=0.3)
    assert height == pytest.approx(842.0, abs=0.3)
    assert rotate == 0
    assert blend == pytest.approx((0.0, 0.0, width, height))
    assert len(ex.tables) == 1
    assert (ex.tables[0].rows, ex.tables[0].cols) == (3, 2)
    assert ex.tables[0].to_legacy_rows()[0] == [["العنصر", "القيمة"], ["النطاق", "0.43–0.45"], ["الوحدة", "EPSG:32636"]]


def test_crop_box_offset_geometry(tmp_path):
    # CropBox starting at (20, 30) on a 400x300 MediaBox; place a 2x2 table inside crop.
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(400, 300))
    page.obj["/CropBox"] = pikepdf.Array([20, 30, 320, 250])
    font = pdf.make_indirect(
        pikepdf.Dictionary(
            Type=pikepdf.Name.Font,
            Subtype=pikepdf.Name.Type1,
            BaseFont=pikepdf.Name.Helvetica,
            Encoding=pikepdf.Name.WinAnsiEncoding,
        )
    )
    page.Resources = pikepdf.Dictionary(Font=pikepdf.Dictionary(F1=font))
    # In crop-local view coords: view width=300 height=220, table at x 40..220 view
    # PDF x = 20 + view_x; PDF y = 30 + (220 - view_y)
    def px(view_x):
        return 20 + view_x

    def py(view_y):
        return 30 + (220 - view_y)

    ops = []
    for vy in (40, 100, 160):
        ops.append(f"0 0 0 RG 1 w {px(40)} {py(vy)} m {px(220)} {py(vy)} l S")
    for vx in (40, 130, 220):
        ops.append(f"0 0 0 RG 1 w {px(vx)} {py(40)} m {px(vx)} {py(160)} l S")
    for vx, vy, text in ((50, 78, "Name"), (140, 78, "Val"), (50, 138, "Row"), (140, 138, "12")):
        ops.append(f"BT /F1 12 Tf 1 0 0 1 {px(vx)} {py(vy)} Tm ({text}) Tj ET")
    page.Contents = pdf.make_stream("\n".join(ops).encode("latin-1"))
    path = tmp_path / "crop.pdf"
    pdf.save(path)
    pdf.close()
    ex = extract_digital_tables(path)
    assert ex.width_pt == pytest.approx(300.0, abs=0.5)
    assert ex.height_pt == pytest.approx(220.0, abs=0.5)
    assert len(ex.tables) == 1
    table = ex.tables[0]
    assert (table.rows, table.cols) == (2, 2)
    assert table.bbox == pytest.approx((40.0, 40.0, 220.0, 160.0), abs=1.0)
    assert table.direction == "ltr"
    assert table.cell_at(0, 0).text == "Name"
    assert table.cell_at(0, 1).text == "Val"
    assert table.cell_at(1, 0).text == "Row"
    assert table.cell_at(1, 1).text == "12"
    assert table.to_legacy_rows()[0] == [["Val", "Name"], ["12", "Row"]]


def test_prayer_table_main_and_footer_tables():
    ex = extract_digital_tables(PRAYER_TABLE)
    assert len(ex.tables) == 3
    assert len(ex.layout_frames) == 2  # decorative page borders excluded from tables
    main = next(t for t in ex.tables if t.rows == 14)
    assert (main.rows, main.cols) == (14, 15)
    assert main.kind == "form"
    assert main.direction == "rtl"
    assert main.header_rows == 2
    assert main.bbox == pytest.approx((84.96, 70.07, 756.82, 402.82), abs=0.5)
    # merged title row spanning all 15 columns
    title = main.cell_at(0, 0)
    assert (title.rowspan, title.colspan) == (1, 15)
    assert title.text == "متابعة الصلوات والسنن خلال الاسبوع"
    assert title.is_header
    # weekday headers: each spans 2 columns, rightmost is prayer/sunnah label
    assert main.cell_at(1, 14).text == "الصلاة /السُنّة"
    assert main.cell_at(1, 12).text == "السـبت"
    assert main.cell_at(1, 12).colspan == 2
    assert main.cell_at(1, 0).text == "الجـمعة"
    assert main.cell_at(1, 0).colspan == 2
    # prayer rows and Sunday/Saturday merged? no, row 4 has 37 columns? verify label
    assert main.cell_at(2, 14).text == "الفجر (الفرض)"
    assert main.cell_at(3, 14).text == "سُنة الفجر (2 قبلية)"
    assert main.cell_at(4, 14).text == "الظهر / الجمعة (الفرض)"
    assert main.cell_at(5, 14).text == "سُنن الظهر والجمعة (4 قبلية + 2 بعدية)"
    assert len([c for c in main.cells if c.row == 5]) == 15  # partial half-column rules
    assert main.cell_at(12, 14).text.startswith("إجمالي درجات الفروض /")
    assert main.cell_at(13, 14).text == "إجمالي درجات الاسبوع"
    totals = main.cell_at(13, 0)
    assert (totals.rowspan, totals.colspan) == (1, 14)
    assert "درجة" in totals.text and "-" in totals.text
    # shading / borders
    assert main.cell_at(0, 0).shading is not None
    assert main.cell_at(1, 0).shading is not None
    assert main.cell_at(2, 14).shading is None
    assert main.cell_at(13, 14).shading is not None
    # footer tables
    grading = next(t for t in ex.tables if t.rows == 6)
    assert (grading.rows, grading.cols) == (6, 3)
    assert grading.header_rows == 1
    # visual col 0 is leftmost; RTL tables put the first logical column on the right
    assert "نظام الترتيب" in grading.cell_at(0, 0).text
    assert grading.cell_at(1, 2).text == "1"
    assert grading.cell_at(1, 1).text == "أعلى من 300"
    assert grading.cell_at(1, 0).text == "ممتاز"
    followup = next(t for t in ex.tables if t.rows == 5)
    assert (followup.rows, followup.cols) == (5, 2)
    assert followup.cell_at(0, 0).text == "طريقة المتابعة"
    assert followup.cell_at(1, 1).text == "صلاة جماعة أولى على وقتها في المسجد"
    assert followup.cell_at(1, 0).text == "10 درجات"


def test_line_reconstruction_spacing_and_bidi_units():
    # Logical RTL line "ب EPSG:32636 (x) س" laid out visually: rightmost first word, then an
    # LTR Latin/number token (glyphs positioned left-to-right), mirrored parens, leftmost word.
    def ch(ch, x0, x1, idx):
        return _Char(ch, x0, 0.0, x1, 10.0, idx)

    chars = [ch("ب", 170, 178, 0)]
    # Visual token left-to-right: E(100..107)...6(146..150) with partial overlaps (no gaps)
    token = "EPSG:32636"
    x = 100.0
    for k, c in enumerate(token):
        w = 4.0 if c == ":" else 6.5
        chars.append(ch(c, x, x + w, 10 + k))
        x += w - 0.5
    chars += [
        ch(")", 90, 94, 30),
        ch("x", 84, 90, 31),
        ch("(", 80, 84, 32),
        ch("س", 50, 58, 40),
    ]
    text = _line_reconstruct(chars, base_direction="rtl")
    assert text == "ب EPSG:32636 (x) س"


def test_attach_marks_and_split_lines():
    # A diacritic mark attaches to the nearest glyph and is emitted after its base letter.
    base = _Char("س", x0=100, y0=0, x1=110, y1=10, index=1)
    mark = _Char("ُ", x0=102, y0=0, x1=106, y1=4, index=2)
    assert _line_reconstruct([base, mark], base_direction="rtl") == "سُ"
    text, lines = _cell_text(
        [
            _Char("a", x0=0, y0=8, x1=6, y1=16, index=1),
            _Char("b", x0=6, y0=8, x1=12, y1=16, index=2),
        ],
        direction="ltr",
    )
    assert text == "ab"
    assert lines == ("ab",)


def _grid_with_text(text: str) -> TableGrid:
    cell = GridCell(row=0, col=0, rowspan=1, colspan=1, box=(0.0, 0.0, 100.0, 20.0), text=text)
    return TableGrid(rows=1, cols=1, cells=[cell], bbox=(0.0, 0.0, 100.0, 20.0))


def test_corrupt_private_use_table_text_is_rejected():
    grid = _grid_with_text("\uf241\uf2bb\uf2b0\uf276\uf2bd")
    reason = _table_text_corruption(grid)
    assert reason.startswith("corrupt_table_glyphs:")


def test_valid_arabic_table_text_is_accepted():
    grid = _grid_with_text("العنصر | القيمة")
    assert _table_text_corruption(grid) == ""
