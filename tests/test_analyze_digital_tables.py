"""Pipeline integration of geometry-first vector tables (P04 A29/A30)."""

from __future__ import annotations

from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from sirag_ocr.book.analyze import Models, analyze_page
from sirag_ocr.book.page import Asset, Page, Source
from sirag_ocr.book.table_grid import TableGrid

ROOT = Path(__file__).resolve().parents[1]
DOC_TABLES = ROOT / "runs" / "v4" / "p06" / "bundle" / "source_pdf" / "doc_tables.pdf"
PRAYER_TABLE = ROOT / "File Tisting" / "prayer_table.pdf"


class _Lines:
    def detect(self, _arr):
        return []


class _Layout:
    def detect(self, _img):
        return []


class _Couplets:
    def pairs(self, *_args):
        return []


class _Reader:
    def recognize(self, crops, **_kwargs):
        return []


def _render(path: Path, scale: float = 1.5) -> Image.Image:
    doc = pdfium.PdfDocument(str(path))
    try:
        page = doc[0]
        return page.render(scale=scale).to_pil().convert("RGB")
    finally:
        doc.close()


def _models() -> Models:
    return Models(_Reader(), _Lines(), _Layout(), _Couplets())


def _source(path: Path, scale: float = 1.5) -> Source:
    return Source(str(path), 0, scale, has_text=True, scan=False)


def test_digital_tables_enter_pipeline_without_hybrid_text():
    image = _render(DOC_TABLES)
    result = analyze_page(
        _models(), "p0001", image, _source(DOC_TABLES), hybrid_digital=False
    )
    page = result.page
    tables = [a for a in page.assets if a.label == "table"]
    assert len(tables) == 1
    asset = tables[0]
    assert asset.table_source == "pdf_vector"
    assert asset.table_grid is not None
    grid = TableGrid.from_dict(asset.table_grid)
    assert (grid.rows, grid.cols) == (3, 2)
    assert asset.cells == [
        ["العنصر", "القيمة"],
        ["النطاق", "0.43–0.45"],
        ["الوحدة", "EPSG:32636"],
    ]
    assert asset.spans == []
    assert asset.file in result.crops
    assert asset.box[0] >= 0 and asset.box[1] >= 0
    assert asset.box[2] <= image.width and asset.box[3] <= image.height
    # Canonical grid survives page JSON serialization round-trip (schema_version unchanged).
    restored = Page.from_dict(page.to_dict())
    restored_table = [a for a in restored.assets if a.label == "table"][0]
    assert restored_table.table_source == "pdf_vector"
    restored_grid = TableGrid.from_dict(restored_table.table_grid)
    assert restored_grid.cell_at(0, 0).text == "القيمة"  # visual leftmost
    assert restored_grid.cell_at(0, 1).text == "العنصر"  # visual rightmost (RTL first)


def _simple_table_pdf(path: Path) -> Path:
    def txt(x: float, y_top: float, text: str) -> str:
        return f"BT /F1 12 Tf 1 0 0 1 {x} {220 - y_top} Tm ({text}) Tj ET"

    def line(x0: float, y0_top: float, x1: float, y1_top: float) -> str:
        return f"0 0 0 RG 1 w {x0} {220 - y0_top} m {x1} {220 - y1_top} l S"

    ops = [
        txt(40, 25, "Simple vector table"),
        line(40, 60, 260, 60),
        line(40, 100, 260, 100),
        line(40, 140, 260, 140),
        line(40, 60, 40, 140),
        line(150, 60, 150, 140),
        line(260, 60, 260, 140),
        txt(55, 85, "Header1"),
        txt(175, 85, "Header2"),
        txt(55, 125, "11"),
        txt(175, 125, "22"),
    ]
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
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
    pdf.save(path)
    pdf.close()
    return path


def test_hybrid_digital_table_lines_are_not_duplicated(tmp_path):
    pdf = _simple_table_pdf(tmp_path / "simple_table.pdf")
    image = _render(pdf)
    result = analyze_page(_models(), "p0001", image, _source(pdf), hybrid_digital=True)
    page = result.page
    tables = [a for a in page.assets if a.label == "table"]
    assert len(tables) == 1
    assert tables[0].table_source == "pdf_vector"
    # Legacy rows are right-to-left: visually rightmost cell first.
    assert tables[0].cells == [["Header2", "Header1"], ["22", "11"]]
    # Digital text inside the vector table was consumed by the grid, not emitted twice.
    asset_box = tables[0].box
    for line in page.lines:
        cx = (line.box[0] + line.box[2]) / 2.0
        cy = (line.box[1] + line.box[3]) / 2.0
        assert not (asset_box[0] <= cx <= asset_box[2] and asset_box[1] <= cy <= asset_box[3]), line
    assert all("Header1" not in line.text and "22" not in line.text for line in page.lines)
    # The heading above the table stays in normal flow while table text lives only in the asset.
    assert any("Simple vector table" in line.text for line in page.lines)


def test_layout_table_region_duplicate_is_skipped_when_vector_table_exists(monkeypatch):
    import sirag_ocr.book.analyze as analyze

    image = _render(DOC_TABLES)
    # Simulate a layout detector that also reported a table region over the vector table.
    table_box = (55.0, 126.0, 841.0, 223.0)

    class _LayoutWithTable:
        def detect(self, _img):
            from sirag_ocr.book.layout_detector import Region

            return [Region("table", table_box, 0.99)]

    models = Models(_Reader(), _Lines(), _LayoutWithTable(), _Couplets())
    # Avoid invoking the table model through the fallback path.
    called = []

    class _FailTableModel:
        def cells(self, *_args):
            called.append(True)
            return []

    models.tables = _FailTableModel()
    result = analyze_page(models, "p0001", image, _source(DOC_TABLES), hybrid_digital=False)
    tables = [a for a in result.page.assets if a.label == "table"]
    assert len(tables) == 1
    assert tables[0].table_source == "pdf_vector"
    assert called == []


def test_layout_frames_are_not_emitted_as_data_tables():
    image = _render(PRAYER_TABLE, scale=1.0)
    result = analyze_page(_models(), "p0001", image, _source(PRAYER_TABLE, 1.0), hybrid_digital=False)
    tables = [a for a in result.page.assets if a.label == "table"]
    grids = [TableGrid.from_dict(a.table_grid) for a in tables if a.table_grid]
    assert len(grids) == 3
    assert all(g.kind != "layout" for g in grids)
    assert sorted((g.rows, g.cols, g.kind) for g in grids) == sorted(
        [(14, 15, "form"), (6, 3, "data"), (5, 2, "data")]
    )
    # Every asset box is clamped inside the page and every grid validates.
    for asset in tables:
        assert 0 <= asset.box[0] < asset.box[2] <= image.width
        assert 0 <= asset.box[1] < asset.box[3] <= image.height
        if asset.table_grid:
            TableGrid.from_dict(asset.table_grid).validate()


def test_asset_table_fields_have_legacy_defaults():
    asset = Asset("table", (0, 0, 10, 10), "a.png", 0.9, [["س"]], [])
    assert asset.table_source == ""
    assert asset.table_grid is None
