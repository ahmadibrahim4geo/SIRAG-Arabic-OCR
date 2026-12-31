"""A35/A36 integration: digital figures through analyze/staging/export + figure data side-car."""

from __future__ import annotations

import importlib
import io
import json
import zipfile
from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from sirag_ocr.book.analyze import AnalyzedPage, Models, _safe_asset_stem, analyze_page
from sirag_ocr.book.convert import convert
from sirag_ocr.book.figure_data import _CharPx, _Token, _line_analysis, build_figure_data
from sirag_ocr.book.page import Asset, Line, Page, Source
from sirag_ocr.book.roles import Role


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


def _models() -> Models:
    return Models(_Reader(), _Lines(), _Layout(), _Couplets())


def _jpeg_bytes(color=(200, 40, 40), size=(80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=90)
    return buf.getvalue()


def _figure_pdf(path: Path, *, text: str | None = None, raw: bytes | None = None) -> Path:
    data = raw if raw is not None else _jpeg_bytes()
    pdf = pikepdf.Pdf.new()
    page = pdf.add_blank_page(page_size=(300, 220))
    img = pikepdf.Stream(pdf, data)
    img.Type = pikepdf.Name.XObject
    img.Subtype = pikepdf.Name.Image
    img.Width = 80
    img.Height = 60
    img.ColorSpace = pikepdf.Name.DeviceRGB
    img.BitsPerComponent = 8
    img.Filter = pikepdf.Name.DCTDecode
    resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img))
    ops = [b"q 160 0 0 120 50 60 cm /Im0 Do Q"]
    if text:
        font = pdf.make_indirect(
            pikepdf.Dictionary(Type=pikepdf.Name.Font, Subtype=pikepdf.Name.Type1, BaseFont=pikepdf.Name.Helvetica)
        )
        resources = pikepdf.Dictionary(XObject=pikepdf.Dictionary(Im0=img), Font=pikepdf.Dictionary(F1=font))
        ops.append(f"BT /F1 12 Tf 80 100 Td ({text}) Tj ET".encode("latin-1"))
    page.Resources = resources
    page.Contents = pdf.make_stream(b"\n".join(ops))
    pdf.save(path)
    pdf.close()
    return path


def _render(path: Path, scale: float = 1.5) -> Image.Image:
    doc = pdfium.PdfDocument(str(path))
    try:
        return doc[0].render(scale=scale).to_pil().convert("RGB")
    finally:
        doc.close()


def _source(path: Path, scale: float = 1.5) -> Source:
    return Source(str(path), 0, scale, has_text=True, scan=False)


def test_analyze_page_preserves_raw_jpeg_bytes_and_exact_box(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf = _figure_pdf(tmp_path / "figure.pdf", raw=raw)
    image = _render(pdf, 1.5)
    result = analyze_page(_models(), "p0001", image, _source(pdf), hybrid_digital=False)
    pictures = [a for a in result.page.assets if a.label == "picture"]
    assert len(pictures) == 1
    asset = pictures[0]
    assert asset.source == "digital"
    assert asset.origin == "pdf_image_xobject:raw"
    assert asset.file.endswith(".jpg")
    assert asset.text is False
    assert asset.box == (75, 60, 315, 240)
    assert result.crops[asset.file] == raw  # original JPEG stream bytes, never re-encoded
    # Page schema v2 round-trips the digital picture origin/source.
    restored = Page.from_dict(result.page.to_dict())
    restored_asset = [a for a in restored.assets if a.label == "picture"][0]
    assert restored_asset.origin == "pdf_image_xobject:raw"
    assert restored_asset.source == "digital"


def test_analyze_page_text_inside_figure_becomes_figure_text(tmp_path: Path):
    raw = _jpeg_bytes()
    pdf = _figure_pdf(tmp_path / "figure_text.pdf", text="MAP 42", raw=raw)
    image = _render(pdf, 1.5)
    result = analyze_page(
        _models(), "p0001", image, _source(pdf), hybrid_digital=True
    )
    pictures = [a for a in result.page.assets if a.label == "picture"]
    assert len(pictures) == 1
    asset = pictures[0]
    # Text overlay forces a complete-region render with a documented reason, never a partial crop.
    assert asset.origin == "pdf_figure_region:render"
    assert asset.file.endswith(".png")
    assert asset.source == "digital"
    assert result.crops[asset.file][:8] == b"\x89PNG\r\n\x1a\n"
    figure_lines = [ln for ln in result.page.lines if "MAP" in ln.text or "42" in ln.text]
    assert figure_lines and all(ln.role == Role.FIGURE_TEXT for ln in figure_lines)
    # Text inside the figure is suppressed from running text (no duplicate content).
    body_text = " ".join(ln.text or "" for ln in result.page.lines if ln.role != Role.FIGURE_TEXT)
    assert "MAP" not in body_text and "42" not in body_text


def _mini_figure_page(name: str, image: Image.Image, source: Source | None) -> AnalyzedPage:
    stem = _safe_asset_stem(name)
    raw = _jpeg_bytes((30, 140, 200))
    asset_file = f"{stem}_00_picture.jpg"
    page = Page(
        name=name,
        width=image.width,
        height=image.height,
        lines=[Line((20, 20, 240, 48), "نص قبل الشكل", "نص قبل الشكل", Role.BODY, start=True)],
        order=[0],
        pairs=[],
        assets=[
            Asset(
                "picture",
                (int(image.width * 0.1), int(image.height * 0.1), int(image.width * 0.9), int(image.height * 0.9)),
                asset_file,
                1.0,
                text=False,
                origin="pdf_image_xobject:raw",
                source="digital",
            )
        ],
        source=source,
        source_name="figure.pdf",
    )
    return AnalyzedPage(page=page, crops={asset_file: raw})


def test_convert_preserves_jpeg_bytes_sidecar_and_formats(tmp_path: Path, monkeypatch):
    conv = importlib.import_module("sirag_ocr.book.convert")

    pdf = _figure_pdf(tmp_path / "book.pdf", text="MAP 42")
    raw = _jpeg_bytes((30, 140, 200))
    monkeypatch.setattr(conv, "analyze_page", lambda m, n, img, src=None, **kw: _mini_figure_page(n, img, src))

    out = tmp_path / "out"
    res = convert(pdf, out, models=object(), compress_images=False, figure_data=True)
    asset_path = out / "assets" / "p0001_00_picture.jpg"
    assert asset_path.is_file()
    assert asset_path.read_bytes() == raw  # raw JPEG stream bytes preserved through staging
    assert res.figure_data == out / "book.figures.json"
    payload = json.loads((out / "book.figures.json").read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["inferred"] is False
    fig = payload["pages"][0]["figures"][0]
    assert fig["asset_file"] == "p0001_00_picture.jpg"
    assert fig["status"] == "observed" and fig["inferred"] is False
    assert any(v["normalized"] == "42" for v in fig["values"])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["artifact_digests"]["book.figures.json"]
    assert manifest["artifact_digests"]["assets/p0001_00_picture.jpg"]
    # HTML references the preserved JPEG name (not a renamed PNG).
    html = (out / "book.html").read_text(encoding="utf-8")
    assert "assets/p0001_00_picture.jpg" in html
    # EPUB keeps the raw JPEG bytes and labels them image/jpeg.
    with zipfile.ZipFile(out / "book.epub") as z:
        assert z.read("OEBPS/assets/p0001_00_picture.jpg") == raw
        opf = z.read("OEBPS/content.opf").decode("utf-8")
        assert 'href="assets/p0001_00_picture.jpg" media-type="image/jpeg"' in opf
    # Reflow DOCX writes a real .jpg media part and a matching content type.
    with zipfile.ZipFile(out / "book.docx") as z:
        names = z.namelist()
        media = [n for n in names if n.startswith("word/media/")]
        assert len(media) == 1 and media[0].endswith(".jpg")
        assert z.read(media[0]) == raw
        ctypes = z.read("[Content_Types].xml").decode("utf-8")
        assert '<Default Extension="jpg" ContentType="image/jpeg"/>' in ctypes
        document = z.read("word/document.xml").decode("utf-8")
        assert "r:embed" in document
    # Second run without the flag must not emit the side-car or list it in the manifest.
    out_plain = tmp_path / "out_plain"
    res_plain = convert(pdf, out_plain, models=object(), compress_images=False)
    assert res_plain.figure_data is None
    assert not (out_plain / "book.figures.json").exists()
    manifest_plain = json.loads((out_plain / "manifest.json").read_text(encoding="utf-8"))
    assert "book.figures.json" not in manifest_plain["artifact_digests"]


def test_spatial_docx_preserves_jpeg_part_and_placement(tmp_path: Path, monkeypatch):
    conv = importlib.import_module("sirag_ocr.book.convert")

    pdf = _figure_pdf(tmp_path / "book_spatial.pdf", text="MAP 42")
    raw = _jpeg_bytes((30, 140, 200))
    monkeypatch.setattr(conv, "analyze_page", lambda m, n, img, src=None, **kw: _mini_figure_page(n, img, src))
    out = tmp_path / "out_spatial"
    convert(pdf, out, models=object(), profile="visual", compress_images=False)
    with zipfile.ZipFile(out / "book.docx") as z:
        media = [n for n in z.namelist() if n.startswith("word/media/")]
        assert media and all(n.endswith(".jpg") for n in media)
        assert any(z.read(n) == raw for n in media)
        ctypes = z.read("[Content_Types].xml").decode("utf-8")
        assert '<Default Extension="jpg" ContentType="image/jpeg"/>' in ctypes
        document = z.read("word/document.xml").decode("utf-8")
        assert "wp:anchor" in document or "wp:inline" in document
    # Figure box is preserved on the page record (unchanged placements).
    record = json.loads((out / "pages" / "p0001.json").read_text(encoding="utf-8"))
    asset = [a for a in record["assets"] if a["label"] == "picture"][0]
    assert asset["file"] == "p0001_00_picture.jpg"
    assert asset["origin"] == "pdf_image_xobject:raw"


def test_cli_exposes_figure_data_flag(monkeypatch):
    from sirag_ocr import cli

    captured: dict = {}

    def fake_book(args):
        captured["figure_data"] = args.figure_data
        return 0

    monkeypatch.setattr(cli, "_book", fake_book)
    assert cli.main(["book.pdf", "--figure-data"]) == 0
    assert captured == {"figure_data": True}
    assert cli.main(["book.pdf"]) == 0
    assert captured == {"figure_data": False}


def _tok(text: str, x0: float) -> _Token:
    chars = [_CharPx(ch, x0 + i * 6.0, 10.0, x0 + i * 6.0 + 5.0, 20.0) for i, ch in enumerate(text)]
    return _Token(text, chars, min(c.x0 for c in chars), 10.0, max(c.x1 for c in chars), 20.0)


def test_figure_data_values_keep_observed_range_digits_and_rtl_order():
    # RTL visual line: leftmost token is the Arabic-Indic number, rightmost the visual-order
    # Arabic label (simple-font PDF glyph order); logical output presents the readable word.
    tokens = [_tok("١٢", 20.0), _tok("ددعلا", 40.0)]
    values, labels, visual, logical = _line_analysis(tokens)
    assert visual == "١٢ ددعلا"
    assert logical == "العدد ١٢"
    assert values[0]["observed_text"] == "١٢"
    assert values[0]["normalized"] == "12"
    assert values[0]["status"] == "observed"
    assert labels[0]["text"] == "العدد ١٢"
    assert labels[0]["visual_text"] == "١٢ ددعلا"
    # Range "0.43–0.45" exposes both visible endpoints separately; no interpolation/invention.
    range_tokens = [_tok("0.43–0.45", 20.0)]
    values2, _labels2, _v2, _l2 = _line_analysis(range_tokens)
    assert [v["normalized"] for v in values2] == ["0.43", "0.45"]
    assert all(v["status"] == "observed" for v in values2)
    # Explicit unit next to a number is captured only when printed.
    unit_tokens = [_tok("42", 20.0), _tok("%", 50.0)]
    values3, _labels3, _v3, _l3 = _line_analysis(unit_tokens)
    assert values3[0]["normalized"] == "42"
    assert values3[0]["unit"] == "%"


def test_figure_data_unreadable_cases_never_invent(tmp_path: Path):
    # (a) scan page: no text layer is read at all.
    scan_page = Page(
        name="p0001",
        width=450,
        height=330,
        lines=[Line((10, 10, 200, 40), "x", "x", Role.BODY)],
        order=[0],
        pairs=[],
        assets=[Asset("picture", (75, 60, 315, 240), "p0001_00_picture.png", 1.0)],
        source=Source(str(tmp_path / "scan.pdf"), 0, 1.5, has_text=False, scan=True),
    )
    data_scan = build_figure_data([scan_page])
    fig_scan = data_scan["pages"][0]["figures"][0]
    assert fig_scan["status"] == "unreadable"
    assert fig_scan["reason"] == "scan_image_page_has_no_pdf_text_layer"
    assert fig_scan["values"] == [] and fig_scan["inferred"] is False
    # (b) pure image page: no source PDF.
    img_page = Page(
        name="p0001",
        width=100,
        height=100,
        lines=[],
        order=[],
        pairs=[],
        assets=[Asset("picture", (5, 5, 95, 95), "p0001_00_picture.png", 1.0)],
        source=None,
    )
    fig_img = build_figure_data([img_page])["pages"][0]["figures"][0]
    assert fig_img["status"] == "unreadable" and fig_img["reason"] == "image_page_has_no_pdf_text_layer"
    # (c) digital figure with a visible label but no explicit numeric values → unreadable, no guesses.
    pdf = _figure_pdf(tmp_path / "label_only.pdf", text="MAP ONLY")
    label_page = Page(
        name="p0001",
        width=450,
        height=330,
        lines=[Line((10, 10, 200, 40), "x", "x", Role.BODY)],
        order=[0],
        pairs=[],
        assets=[Asset("picture", (75, 60, 315, 240), "p0001_00_picture.png", 1.0)],
        source=Source(str(pdf), 0, 1.5, has_text=True, scan=False),
    )
    fig_label = build_figure_data([label_page])["pages"][0]["figures"][0]
    assert fig_label["status"] == "unreadable"
    assert fig_label["text_status"] == "observed"
    assert fig_label["value_status"] == "unreadable"
    assert fig_label["values"] == []
    assert fig_label["labels"] and "MAP" in fig_label["labels"][0]["text"]
    assert fig_label["reason"] == "visible_text_has_no_explicit_numeric_values"
    # (d) no visible text inside the figure box → unreadable.
    pdf_outside = _figure_pdf(tmp_path / "outside_text.pdf", text="ELSEWHERE 99")
    # Move the figure box away from the text by cropping the source PDF check via a page where text sits above.
    outside_page = Page(
        name="p0001",
        width=450,
        height=330,
        lines=[Line((10, 10, 200, 40), "x", "x", Role.BODY)],
        order=[0],
        pairs=[],
        assets=[Asset("picture", (0, 0, 40, 40), "p0001_00_picture.png", 1.0)],
        source=Source(str(pdf_outside), 0, 1.5, has_text=True, scan=False),
    )
    fig_outside = build_figure_data([outside_page])["pages"][0]["figures"][0]
    assert fig_outside["status"] == "unreadable"
    assert fig_outside["reason"] == "no_visible_text_inside_figure"
    assert fig_outside["values"] == [] and fig_outside["inferred"] is False


def test_figure_data_missing_pdf_degrades_honestly(tmp_path: Path):
    page = Page(
        name="p0001",
        width=450,
        height=330,
        lines=[Line((10, 10, 200, 40), "x", "x", Role.BODY)],
        order=[0],
        pairs=[],
        assets=[Asset("picture", (75, 60, 315, 240), "p0001_00_picture.png", 1.0)],
        source=Source(str(tmp_path / "missing.pdf"), 0, 1.5, has_text=True, scan=False),
    )
    fig = build_figure_data([page])["pages"][0]["figures"][0]
    assert fig["status"] == "unreadable"
    assert fig["reason"].startswith("source_pdf_unavailable_or_unreadable:")
    assert fig["values"] == [] and fig["inferred"] is False
