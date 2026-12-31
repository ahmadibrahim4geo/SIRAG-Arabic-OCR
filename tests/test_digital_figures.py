"""Tests for digital PDF figure preservation (P04 A35) and figure data side-car (A36)."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pikepdf
import pytest
from PIL import Image

from sirag_ocr.book.digital_figures import extract_digital_figures


def _jpeg_bytes(color: tuple[int, int, int] = (200, 40, 40), size=(80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _png_bytes(color=(20, 120, 220), size=(80, 60), mode="RGB") -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def _add_jpeg_image(pdf, name: str, raw: bytes, *, width=80, height=60, smask: bytes | None = None):
    stream = pikepdf.Stream(pdf, raw)
    stream.Type = pikepdf.Name.XObject
    stream.Subtype = pikepdf.Name.Image
    stream.Width = width
    stream.Height = height
    stream.ColorSpace = pikepdf.Name.DeviceRGB
    stream.BitsPerComponent = 8
    stream.Filter = pikepdf.Name.DCTDecode
    if smask is not None:
        mask = pikepdf.Stream(pdf, smask)
        mask.Type = pikepdf.Name.XObject
        mask.Subtype = pikepdf.Name.Image
        mask.Width = width
        mask.Height = height
        mask.ColorSpace = pikepdf.Name.DeviceGray
        mask.BitsPerComponent = 8
        stream.SMask = pdf.make_indirect(mask)
    return stream


def _make_pdf(path: Path, ops: str, *, resources: dict | None = None, width=300, height=220):
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(width, height))
    res = pikepdf.Dictionary()
    for key, value in (resources or {}).items():
        res[key] = value
    page.Resources = res if res else pikepdf.Dictionary()
    page.Contents = pdf.make_stream(ops.encode("latin-1"))
    pdf.save(path)
    pdf.close()


def test_raw_jpeg_xobject_preserved_original_bytes(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf_path = tmp_path / "raw_jpeg.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw)
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    page.Contents = pdf.make_stream(b"q 160 0 0 120 50 60 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.ext == "jpg"
    assert fig.data == raw  # byte-for-byte original JPEG stream
    assert fig.origin == "pdf_image_xobject:raw"
    assert fig.preservation == "original_bytes"
    assert fig.reason == "dct_jpeg_preserved_original_bytes"
    assert fig.width_px == 80 and fig.height_px == 60
    # Aspect matches placement (160:120 == 4:3 == 80:60)
    assert fig.box_px[2] - fig.box_px[0] > 10
    assert fig.details["preserved"] == "raw_stream_bytes"


def test_smask_decoded_to_lossless_png_rgba(tmp_path: Path):
    raw = _jpeg_bytes()
    mask = bytes([128]) * (80 * 60)
    pdf_path = tmp_path / "smask.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw, smask=mask)
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    page.Contents = pdf.make_stream(b"q 160 0 0 120 50 60 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.ext == "png"
    assert fig.preservation == "lossless_png"
    assert fig.origin == "pdf_image_xobject:png"
    im = Image.open(io.BytesIO(fig.data))
    assert im.mode == "RGBA"
    assert im.size == (80, 60)
    a = im.getchannel("A")
    assert a.getextrema() == (128, 128)


def test_constant_opacity_decoded_lossless_png_with_alpha(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf_path = tmp_path / "opacity.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw)
    gs = pikepdf.Dictionary(ca=0.5, CA=0.5, BM=pikepdf.Name.Normal)
    page.Resources = pikepdf.Dictionary(
        XObject=pikepdf.Dictionary(Im0=img),
        ExtGState=pikepdf.Dictionary(GS0=pdf.make_indirect(gs)),
    )
    page.Contents = pdf.make_stream(b"q /GS0 gs 160 0 0 120 50 60 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.preservation == "lossless_png"
    assert fig.ext == "png"
    assert fig.details.get("constant_alpha_applied") == pytest.approx(0.5, abs=0.01)
    im = Image.open(io.BytesIO(fig.data))
    assert im.mode == "RGBA"
    lo, hi = im.getchannel("A").getextrema()
    assert 120 <= lo <= 136 and 120 <= hi <= 136


def test_rotated_and_flipped_image_lossless_png(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf_path = tmp_path / "rotated.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw)
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    # Image 80x60 rotated 90 degrees and placed as 120x160 (aspect matches after rotation).
    page.Contents = pdf.make_stream(b"q 0 160 -120 0 150 30 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.ext == "png"
    assert fig.preservation == "lossless_png"
    im = Image.open(io.BytesIO(fig.data))
    assert im.size == (60, 80)
    assert fig.details["orientation"] == "ROTATE_90"


def test_clipped_image_lossless_crop_or_render_with_reason(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf_path = tmp_path / "clipped.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw)
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    # Clip to left half of the placed image (x from 50 to 130 of 50..210).
    page.Contents = pdf.make_stream(b"q 50 60 80 120 re W n 160 0 0 120 50 60 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.preservation in ("lossless_png", "rendered_region")
    assert fig.reason  # documented reason always present
    if fig.preservation == "lossless_png":
        im = Image.open(io.BytesIO(fig.data))
        assert im.size == (40, 60)
        assert "clip_cropped_px" in fig.details
        assert fig.box_pt[0] == pytest.approx(50.0, abs=0.5)
        assert fig.box_pt[2] == pytest.approx(130.0, abs=0.5)


def test_vector_infographic_grouped_as_one_asset(tmp_path: Path):
    pdf_path = tmp_path / "vector.pdf"
    # Several separate filled shapes + lines near each other forming one infographic.
    ops = """
    0.1 0.3 0.8 rg 40 60 80 90 re f
    0.8 0.2 0.1 rg 130 60 60 40 re f
    0.2 0.6 0.3 rg 140 110 40 40 re f
    0 0 0 RG 2 w 40 160 m 200 160 l S
    0 0 0 RG 2 w 40 60 m 40 160 l S
    """
    _make_pdf(pdf_path, ops)
    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.kind == "vector_graphic"
    assert fig.origin == "pdf_vector_figure:render"
    assert fig.preservation == "rendered_region"
    assert fig.ext == "png"
    assert "vector_graphic_rendered_complete_region" in fig.reason
    # Whole cluster preserved as one block, not fragmented per shape.
    assert fig.box_pt[0] <= 41 and fig.box_pt[2] >= 199


def test_inline_image_lossless_png(tmp_path: Path):
    w, h = 4, 4
    raw = bytes((i * 17) % 256 for i in range(w * h * 3))
    pdf_path = tmp_path / "inline.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    ops = b"q 80 0 0 80 40 40 cm BI /W 4 /H 4 /CS /RGB /BPC 8 ID " + raw + b" EI Q"
    page.Contents = pdf.make_stream(ops)
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.origin == "pdf_inline_image:png"
    assert fig.ext == "png"
    assert fig.preservation == "lossless_png"
    im = Image.open(io.BytesIO(fig.data))
    assert im.size == (4, 4)


def test_full_page_backdrop_image_skipped(tmp_path: Path):
    raw = _jpeg_bytes((240, 240, 240), size=(300, 220))
    pdf_path = tmp_path / "backdrop.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw, width=300, height=220)
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    page.Contents = pdf.make_stream(b"q 300 0 0 220 0 0 cm /Im0 Do Q")
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert result.figures == []
    assert result.diagnostics["skipped"].get("backdrop_image", 0) == 1


def test_table_region_rules_not_emitted_as_figures(tmp_path: Path):
    pdf_path = tmp_path / "table_rules.pdf"
    # Table-like grid rules spanning 40..260 x 40..180.
    ops = []
    for y in (40, 80, 120, 180):
        ops.append(f"0 0 0 RG 1 w 40 {y} m 260 {y} l S")
    for x in (40, 150, 260):
        ops.append(f"0 0 0 RG 1 w {x} 40 m {x} 180 l S")
    _make_pdf(pdf_path, "\n".join(ops))
    result = extract_digital_figures(pdf_path, 0, table_boxes=[(35.0, 35.0, 265.0, 185.0)])
    assert result.figures == []
    assert result.diagnostics["skipped"].get("vector_inside_table", 0) >= 1
    # Without table exclusion pure thin rules are still rejected (never figures).
    result2 = extract_digital_figures(pdf_path, 0, table_boxes=[])
    assert result2.figures == []
    assert result2.diagnostics["skipped"].get("rules_only_vector_cluster", 0) >= 1


def test_text_overlay_forces_complete_region_render(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf_path = tmp_path / "overlay.pdf"
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = _add_jpeg_image(pdf, "Im0", raw)
    font = pdf.make_indirect(
        pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
    )
    page.Resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img), Font=pikepdf.Dictionary(F1=font))
    page.Contents = pdf.make_stream(
        b"q 160 0 0 120 50 60 cm /Im0 Do Q BT /F1 12 Tf 80 110 Td (MAP LABEL 2024) Tj ET"
    )
    pdf.save(pdf_path)
    pdf.close()

    result = extract_digital_figures(pdf_path, 0)
    assert len(result.figures) == 1
    fig = result.figures[0]
    assert fig.preservation == "rendered_region"
    assert fig.origin == "pdf_figure_region:render"
    assert "overlay" in fig.reason or "complete_region" in fig.reason
