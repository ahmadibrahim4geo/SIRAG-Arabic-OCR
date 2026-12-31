"""A28 page schema v2: unified elements model, v1 migration, no silent drops, re-export."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
from PIL import Image

conv = importlib.import_module("sirag_ocr.book.convert")
from sirag_ocr.book.analyze import Detections, build_page
from sirag_ocr.book.convert import build_outputs, load_pages
from sirag_ocr.book.page import (
    ELEMENT_REQUIRED_KEYS,
    SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSIONS,
    Asset,
    Line,
    Page,
    Source,
)
from sirag_ocr.book.roles import Role
from sirag_ocr.book.table_grid import GridCell, TableGrid


def _sample_page() -> Page:
    grid = TableGrid(
        rows=2,
        cols=2,
        cells=[
            GridCell(row=0, col=0, rowspan=1, colspan=1, box=(10, 100, 210, 140), text="العمود", is_header=True),
            GridCell(row=0, col=1, rowspan=1, colspan=1, box=(210, 100, 410, 140), text="Value", is_header=True),
            GridCell(row=1, col=0, rowspan=1, colspan=1, box=(10, 140, 210, 180), text="0.43–0.45"),
            GridCell(row=1, col=1, rowspan=1, colspan=1, box=(210, 140, 410, 180), text=""),
        ],
        bbox=(10, 100, 410, 180),
        direction="rtl",
        col_widths=[200.0, 200.0],
        row_heights=[40.0, 40.0],
        header_rows=1,
        source="pdf_vector",
        kind="data",
    )
    lines = [
        Line(
            (20, 20, 420, 50),
            "عنوان الصفحة",
            "ةحفصلا ناونع",
            Role.HEADING,
            start=True,
            reader="sirag_ocr",
            raw_text="عنوان الصفحة",
            direction="rtl",
            source="ocr",
            confidence=0.91,
        ),
        Line(
            (20, 60, 420, 90),
            "Figure 1 caption",
            "Figure 1 caption",
            Role.CAPTION,
            raw_text="Figure 1 caption",
            direction="ltr",
            source="digital",
            confidence=1.0,
        ),
        Line(
            (420, 20, 620, 50),
            "English note",
            "English note",
            Role.BODY,
            raw_text="English note",
            direction="ltr",
            source="ocr",
            confidence=0.7,
        ),
    ]
    asset = Asset(
        label="table",
        box=(10, 100, 410, 180),
        file="p0001_00_table.png",
        score=0.95,
        cells=grid.to_legacy_rows()[0],
        spans=[],
        caption_lines=[1],
        table_source="pdf_vector",
        table_grid=grid.to_dict(),
        origin="pdf_vector_table",
        source="digital",
    )
    return Page(
        name="p0001",
        width=800,
        height=600,
        lines=lines,
        order=[0, 1, 2],
        pairs=[],
        assets=[asset],
    )


def _legacy_v1_record(rec: dict) -> dict:
    legacy = json.loads(json.dumps(rec, ensure_ascii=False))
    legacy["schema_version"] = 1
    legacy.pop("elements", None)
    for line in legacy["lines"]:
        for key in ("raw_text", "direction", "source", "confidence", "polygon"):
            line.pop(key, None)
    for asset in legacy["assets"]:
        for key in ("origin", "source", "raw_text"):
            asset.pop(key, None)
    return legacy


def test_schema_v2_serializes_every_line_and_asset_once_with_stable_ids():
    page = _sample_page()
    rec = page.to_dict()
    assert SCHEMA_VERSION == 2
    assert SUPPORTED_SCHEMA_VERSIONS == (1, 2)
    assert rec["schema_version"] == 2
    elements = rec["elements"]
    assert [e["id"] for e in elements] == ["p0001:L0000", "p0001:L0001", "p0001:L0002", "p0001:A0000"]
    assert len({e["id"] for e in elements}) == len(elements) == len(page.lines) + len(page.assets)
    assert [e["reading_order"] for e in elements] == list(range(len(elements)))
    assert all(set(e) == ELEMENT_REQUIRED_KEYS for e in elements)

    line0, line1, line2, asset0 = elements
    assert line0["type"] == "line" and line0["role"] == "heading"
    assert line0["bbox"] == [20, 20, 420, 50]
    assert line0["direction"] == "rtl" and line0["raw_text"] == "عنوان الصفحة"
    assert line0["source"] == "ocr" and line0["confidence"] == 0.91
    assert line0["image_origin"] is None and line0["caption_ids"] == []
    assert line1["role"] == "caption" and line1["source"] == "digital"
    assert asset0["type"] == "asset" and asset0["role"] == "table"
    assert asset0["file"] == "p0001_00_table.png"
    assert asset0["image_origin"] == "pdf_vector_table"
    assert asset0["source"] == "digital" and asset0["confidence"] == 0.95
    assert asset0["caption_ids"] == ["p0001:L0001"]
    assert asset0["table_grid"]["rows"] == 2 and asset0["table_grid"]["direction"] == "rtl"
    assert line2["direction"] == "ltr" and line2["source"] == "ocr" and line2["text"] == "English note"

    reloaded = Page.from_dict(rec)
    assert reloaded == page
    assert reloaded.to_dict() == rec
    # Stable IDs/inventory across a second serialization cycle.
    again = Page.from_dict(reloaded.to_dict()).to_dict()
    assert [e["id"] for e in again["elements"]] == [e["id"] for e in elements]
    assert again == rec


def test_v1_record_migrates_to_v2_deterministically():
    page = _sample_page()
    rec = page.to_dict()
    legacy = _legacy_v1_record(rec)
    migrated = Page.from_dict(legacy)
    out = migrated.to_dict()
    assert out["schema_version"] == 2
    assert [e["id"] for e in out["elements"]] == [e["id"] for e in rec["elements"]]
    # Defaults inferred in the element inventory during migration.
    elements = {e["id"]: e for e in out["elements"]}
    assert elements["p0001:L0000"]["source"] == "ocr"
    assert elements["p0001:L0000"]["direction"] == "rtl"
    assert elements["p0001:L0000"]["raw_text"] == "عنوان الصفحة"
    assert elements["p0001:L0001"]["direction"] == "ltr"
    assert elements["p0001:L0002"]["direction"] == "ltr"
    assert elements["p0001:A0000"]["source"] == "digital"  # table_source pdf_vector inference
    assert elements["p0001:A0000"]["image_origin"] == "pdf_vector_table"
    # A legacy asset with no table source defaults to OCR/page-render origin.
    legacy_no_source = _legacy_v1_record(rec)
    legacy_no_source["assets"][0]["table_source"] = ""
    legacy_no_source["assets"][0].pop("table_grid", None)
    migrated_no_source = Page.from_dict(legacy_no_source).to_dict()
    asset_el = next(e for e in migrated_no_source["elements"] if e["type"] == "asset")
    assert asset_el["source"] == "ocr" and asset_el["image_origin"] == "page_render_crop"
    # Legacy record still reloads even with a minimal schema-v1 shape.
    minimal = {
        "schema_version": 1,
        "name": "p0002",
        "width": 100,
        "height": 100,
        "lines": [{"box": [1, 2, 30, 20], "text": "نص", "visual": "صن", "role": "body"}],
        "order": [0],
        "pairs": [],
        "assets": [],
        "entries": [],
    }
    minimal_page = Page.from_dict(minimal)
    minimal_out = minimal_page.to_dict()
    assert minimal_out["schema_version"] == 2
    assert minimal_out["elements"][0]["direction"] == "rtl"
    assert minimal_out["elements"][0]["source"] == "ocr"
    assert Page.from_dict(minimal_out) == minimal_page


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda r: r.pop("elements"), "elements must be a list"),
        (lambda r: r["elements"].pop(), "does not match"),
        (lambda r: r["elements"][0].pop("raw_text"), "invalid keys"),
        (lambda r: r["elements"][0].update({"unexpected": 1}), "invalid keys"),
        (lambda r: r["elements"].__setitem__(1, dict(r["elements"][0])), "duplicate page element id"),
        (lambda r: r["elements"][0].update({"type": "word"}), "invalid type"),
    ],
)
def test_v2_rejects_missing_duplicate_or_edited_elements(mutate, match):
    rec = _sample_page().to_dict()
    mutate(rec)
    with pytest.raises(ValueError, match=match):
        Page.from_dict(rec)


def test_structure_and_metadata_validation_prevents_silent_drops():
    page = _sample_page()
    page.order = [0, 1]  # drops line 2 from reading order
    with pytest.raises(ValueError, match="page.order"):
        page.to_dict()
    page = _sample_page()
    page.assets[0].caption_lines = [99]
    with pytest.raises(ValueError, match="caption_lines"):
        page.to_dict()
    page = _sample_page()
    page.lines[0].confidence = 1.5
    with pytest.raises(ValueError, match="confidence"):
        page.to_dict()
    page = _sample_page()
    page.lines[0].source = "magic"
    with pytest.raises(ValueError, match="invalid source"):
        page.to_dict()
    # Tampered v2 element value (not just missing) is rejected on load.
    rec = _sample_page().to_dict()
    rec["elements"][0]["text"] = "changed"
    with pytest.raises(ValueError, match="does not match"):
        Page.from_dict(rec)
    # Legacy missing/unsupported schema versions keep actionable errors.
    rec = _sample_page().to_dict()
    rec.pop("schema_version")
    with pytest.raises(ValueError, match="regenerate into a fresh output directory"):
        Page.from_dict(rec)
    with pytest.raises(ValueError, match="unsupported page schema_version"):
        Page.from_dict({**_sample_page().to_dict(), "schema_version": 99})
    with pytest.raises(ValueError, match="unsupported page schema_version"):
        Page.from_dict({**_sample_page().to_dict(), "schema_version": True})


class _NoCouplets:
    def pairs(self, *args, **kwargs):
        return []


def test_build_page_carries_digital_ocr_source_and_confidence_into_elements():
    gray = Image.new("L", (800, 600), 255)
    boxes = [(100.0, 100.0, 700.0, 140.0), (100.0, 200.0, 700.0, 240.0)]
    texts = ["سطر رقمي", "OCR line 42"]
    det = Detections(
        boxes=boxes,
        texts=texts,
        visuals=texts,
        english={1},
        regions=[],
        sources=["digital", "ocr"],
        confidences=[1.0, 0.72],
    )
    page = build_page("p0001", gray, det, _NoCouplets()).page
    assert [line.source for line in page.lines] == ["digital", "ocr"]
    assert [line.confidence for line in page.lines] == [1.0, 0.72]
    assert [line.direction for line in page.lines] == ["rtl", "ltr"]
    rec = page.to_dict()
    by_index = {e["index"]: e for e in rec["elements"] if e["type"] == "line"}
    assert by_index[0]["source"] == "digital" and by_index[0]["confidence"] == 1.0
    assert by_index[0]["direction"] == "rtl"
    assert by_index[1]["source"] == "ocr" and by_index[1]["confidence"] == 0.72
    assert by_index[1]["direction"] == "ltr"
    assert Page.from_dict(rec) == page


def test_load_and_reexport_v2_without_second_ocr(tmp_path, monkeypatch):
    page = _sample_page()
    rec = page.to_dict()
    # A v1 manifest pointing at a v2 page record is valid (separate schema versions).
    src_out = tmp_path / "cached"
    (src_out / "pages").mkdir(parents=True)
    (src_out / "assets").mkdir()
    (src_out / "pages" / "p0001.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    (src_out / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": conv.MANIFEST_SCHEMA_VERSION,
                "pages": [{"id": "p0001", "source_name": None}],
                "artifact_digests": {},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(conv, "analyze_page", lambda *a, **k: (_ for _ in ()).throw(AssertionError("OCR called")))
    loaded = load_pages(src_out)
    assert len(loaded) == 1 and loaded[0] == page
    out = tmp_path / "reexport"
    result = build_outputs(loaded, out, "عنوان الاختبار", profile="reflow", xlsx=True)
    assert len(result.pages) == 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 1
    page_out = json.loads((out / "pages" / "p0001.json").read_text(encoding="utf-8"))
    assert page_out["schema_version"] == 2
    assert [e["id"] for e in page_out["elements"]] == [e["id"] for e in rec["elements"]]
    assert "عنوان الصفحة" in (out / "book.txt").read_text(encoding="utf-8")
    assert (out / "book.docx").stat().st_size > 0
    assert (out / "book.xlsx").stat().st_size > 0
    assert not Path(out / "searchable.pdf").exists()  # no PDF source requested
