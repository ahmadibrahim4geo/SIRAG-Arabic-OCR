"""P05 A39 tests: real PDF page dimensions, rotation, CropBox and unit conversions."""

from __future__ import annotations

import math

import pypdfium2 as pdfium
import pytest

from sirag_ocr.book.geometry import (
    EMU_PER_PT,
    TWIP_PER_PT,
    emu_to_pt,
    pt_to_emu,
    pt_to_twip,
    twip_to_pt,
)
from sirag_ocr.book.page import Page, Source
from sirag_ocr.book.source import iter_pages


def test_real_pdf_page_size_rotation_cropbox_are_captured(tmp_path):
    pdf_path = tmp_path / "rotated.pdf"
    doc = pdfium.PdfDocument.new()
    try:
        page = doc.new_page(600, 400)
        page.set_rotation(90)
        doc.save(str(pdf_path))
    finally:
        doc.close()

    item = next(iter_pages(pdf_path))
    src = item.source
    assert src is not None
    # Rendered/displayed size follows page rotation: 400 x 600 pt (not A4, not unrotated 600 x 400)
    assert src.width_pt == pytest.approx(400.0)
    assert src.height_pt == pytest.approx(600.0)
    assert src.rotation == 90
    assert src.crop_box == pytest.approx((0.0, 0.0, 600.0, 400.0))
    assert item.image.width in {int(400 * src.scale), int(400 * src.scale) + 1}
    assert item.image.height in {int(600 * src.scale), int(600 * src.scale) + 1}

    # Coordinate helpers: pixel <-> point <-> twip/EMU
    assert src.px_to_pt(400 * src.scale) == pytest.approx(400.0)
    assert src.pt_to_px(400.0) == pytest.approx(400 * src.scale)
    assert src.px_to_twip(72 * src.scale) == round(72 * TWIP_PER_PT)
    assert src.px_to_emu(72 * src.scale) == round(72 * EMU_PER_PT)
    assert src.px_box_to_pt((0, 0, src.scale * 400, src.scale * 600)) == pytest.approx((0, 0, 400, 600))
    assert pt_to_twip(1.5) == 30
    assert twip_to_pt(30) == pytest.approx(1.5)
    assert pt_to_emu(1.0) == 12700
    assert emu_to_pt(12700) == pytest.approx(1.0)

    # Geometry survives Page round-trip serialization.
    pg = Page("p0001", item.image.width, item.image.height, [], [], [], [], source=src)
    rec = pg.to_dict()
    assert rec["source"]["width_pt"] == pytest.approx(400.0)
    assert rec["source"]["height_pt"] == pytest.approx(600.0)
    assert rec["source"]["rotation"] == 90
    reloaded = Page.from_dict(rec)
    assert reloaded == pg
    assert reloaded.source is not None and reloaded.source.crop_box == src.crop_box


def test_source_geometry_validation_and_landscape():
    src = Source("x.pdf", 0, 2.0, width_pt=841.89, height_pt=595.28, crop_box=(0, 0, 841.89, 595.28))
    assert src.page_size_pt() == (841.89, 595.28)
    with pytest.raises(ValueError, match="rotation"):
        Source.from_dict(
            {"pdf": "x.pdf", "index": 0, "scale": 2.0, "has_text": False, "scan": False, "rotation": 45}
        )
    with pytest.raises(ValueError, match="crop_box"):
        Source.from_dict(
            {
                "pdf": "x.pdf",
                "index": 0,
                "scale": 2.0,
                "has_text": False,
                "scan": False,
                "crop_box": [10, 10, 5, 20],
            }
        )
    with pytest.raises(ValueError, match="width_pt"):
        Source.from_dict(
            {"pdf": "x.pdf", "index": 0, "scale": 2.0, "has_text": False, "scan": False, "width_pt": float("nan")}
        )
    # Manual Source keeps backward-compatible legacy dict shape.
    assert src.to_dict()["width_pt"] == pytest.approx(841.89)
    legacy = Source("x.pdf", 0, 2.0, True, False)
    assert "width_pt" not in legacy.to_dict()
    assert math.isclose(legacy.scale, 2.0)
