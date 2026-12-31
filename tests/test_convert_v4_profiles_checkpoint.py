"""P05 A44/A45 tests: explicit layout profiles, GUI/CLI wiring, cancel + checkpoint/resume."""

from __future__ import annotations

import hashlib
import importlib
import json
import zipfile
from pathlib import Path

import pypdfium2 as pdfium
import pytest
from PIL import Image

conv = importlib.import_module("sirag_ocr.book.convert")
from sirag_ocr.book.analyze import AnalyzedPage, _safe_asset_stem  # noqa: E402
from sirag_ocr.book.convert import (  # noqa: E402
    ConversionCancelled,
    _pending_task_units,
    build_outputs,
    convert,
    resolve_layout_profile,
)
from sirag_ocr.book.page import Asset, Line, Page  # noqa: E402
from sirag_ocr.book.roles import Role  # noqa: E402
from sirag_ocr.book.spatial_layout import LayoutOverflowError  # noqa: E402


def _make_pdf(path: Path, pages: int, width: int = 400, height: int = 600) -> str:
    doc = pdfium.PdfDocument.new()
    try:
        for _ in range(pages):
            doc.new_page(width, height)
        doc.save(str(path))
    finally:
        doc.close()
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_scan_pdf(path: Path, pages: int) -> str:
    imgs = [Image.new("RGB", (360, 520), (250 - i * 10, 250, 250)) for i in range(pages)]
    imgs[0].save(path, "PDF", save_all=True, append_images=imgs[1:])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fake_analyzer(counter: dict, text_prefix: str = "نص"):
    def fake_analyze(models, name, image, source=None, **kwargs):
        counter["n"] = counter.get("n", 0) + 1
        stem = _safe_asset_stem(name)
        crop_name = f"{stem}_00_picture.png"
        lines = [
            Line((20, 20, 300, 50), f"{text_prefix} {name} 0.43–0.45", f"{text_prefix} {name} 0.43–0.45", Role.BODY, start=True)
        ]
        assets = [Asset("picture", (20, 80, 120, 160), crop_name, 0.95)]
        page = Page(
            name=name,
            width=image.width,
            height=image.height,
            lines=lines,
            order=[0],
            pairs=[],
            assets=assets,
            source=source,
        )
        return AnalyzedPage(page=page, crops={crop_name: Image.new("RGB", (24, 24), (120, 60, 20))})

    return fake_analyze


def test_profile_resolution_matrix_and_build_outputs_validation():
    assert resolve_layout_profile(None, page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=False) == (
        False,
        False,
        False,
        False,
        False,
    )
    assert resolve_layout_profile("legacy", page_breaks=True, preserve_layout=False, compress_images=True, hybrid_digital=True) == (
        True,
        False,
        True,
        True,
        False,
    )
    # strict defaults: 1:1 spatial + hybrid text + no lossy compression + fail loudly on overflow.
    assert resolve_layout_profile("strict", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=False) == (
        True,
        True,
        False,
        True,
        True,
    )
    # Explicit compression request is kept, never silently forced off.
    assert resolve_layout_profile("strict", page_breaks=False, preserve_layout=False, compress_images=True, hybrid_digital=False) == (
        True,
        True,
        True,
        True,
        True,
    )
    assert resolve_layout_profile("visual", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=True) == (
        True,
        True,
        False,
        False,
        False,
    )
    assert resolve_layout_profile("reflow", page_breaks=True, preserve_layout=True, compress_images=False, hybrid_digital=True) == (
        True,
        False,
        False,
        True,
        False,
    )
    with pytest.raises(ValueError, match="unknown layout profile"):
        resolve_layout_profile("bogus", page_breaks=False, preserve_layout=False, compress_images=False, hybrid_digital=False)

    page = Page(
        name="p0001",
        width=1556,
        height=2200,
        lines=[Line((100, 100, 1400, 150), "نص اختبار", "نص اختبار", Role.BODY, start=True)],
        order=[0],
        pairs=[],
        assets=[],
    )
    with pytest.raises(ValueError, match="unknown layout profile"):
        build_outputs([page], "/tmp/unused-v4-profile", "x", profile="bogus")


def test_cli_exposes_profile_and_checkpoint_flags(monkeypatch):
    from sirag_ocr import cli

    captured: dict = {}

    def fake_book(args):
        captured["profile"] = args.profile
        captured["checkpoint"] = args.checkpoint_dir
        captured["workers"] = args.workers
        return 0

    monkeypatch.setattr(cli, "_book", fake_book)
    assert cli.main(["book.pdf", "--profile", "strict", "--checkpoint-dir", "ckpt_dir"]) == 0
    assert captured == {"profile": "strict", "checkpoint": Path("ckpt_dir"), "workers": 1}

    with pytest.raises(SystemExit) as exc:
        cli.main(["book.pdf", "--profile", "bogus"])
    assert exc.value.code == 2


def test_gui_properties_expose_profile_selector(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sirag_ocr.gui import EngineOptions, PropertiesDialog

    app = QApplication.instance() or QApplication([])  # noqa: F841
    opts = EngineOptions()
    dialog = PropertiesDialog(opts)
    dialog.seg_profile.set_value("strict")
    dialog.apply_to(opts)
    assert opts.profile == "strict"
    dialog.seg_profile.set_value("")
    dialog.apply_to(opts)
    assert opts.profile is None
    dialog.close()


def _ghost_page(name: str, image, source, *, huge: bool = False, counter=None, **kwargs) -> AnalyzedPage:
    if counter is not None:
        counter["n"] = counter.get("n", 0) + 1
    stem = _safe_asset_stem(name)
    crop_name = f"{stem}_00_picture.png"
    if huge:
        lines = [
            Line((60, 60 + i * 36, 1490, 60 + i * 36 + 32), "نص عربي طويل جدا " * 14, "نص عربي طويل جدا " * 14, Role.BODY)
            for i in range(360)
        ]
    else:
        lines = [Line((60, 60, 1400, 100), f"سطر {name}", f"سطر {name}", Role.BODY, start=True)]
    page = Page(
        name=name,
        width=image.width,
        height=image.height,
        lines=lines,
        order=list(range(len(lines))),
        pairs=[],
        assets=[Asset("picture", (60, 500, 300, 700), crop_name, 0.95)],
        source=source,
    )
    return AnalyzedPage(page=page, crops={crop_name: Image.new("RGB", (32, 32), (10, 80, 160))})


def test_convert_strict_profile_writes_layout_report_and_fails_loudly_on_overflow(tmp_path, monkeypatch):
    pdf = tmp_path / "tiny.pdf"
    _make_pdf(pdf, 1)
    counter: dict = {}
    monkeypatch.setattr(conv, "analyze_page", lambda m, n, img, src=None, **kw: _ghost_page(n, img, src, counter=counter))

    out = tmp_path / "strict_out"
    res = convert(pdf, out, models=object(), profile="strict", title="اختبار")
    layout = json.loads((out / "book.layout.json").read_text(encoding="utf-8"))
    assert layout["profile"] == "strict" and layout["strict_fit"] is True
    assert layout["overflow_pages"] == []
    assert layout["pages"][0]["status"] == "fits"
    manifest = json.loads(Path(res.manifest).read_text(encoding="utf-8"))
    assert "book.layout.json" in manifest["artifact_digests"]
    # No lossy compression by default in strict: PNG figure stays PNG inside DOCX.
    with zipfile.ZipFile(out / "book.docx") as zf:
        media = [n for n in zf.namelist() if n.startswith("word/media/")]
        assert media and all(n.endswith(".png") for n in media)

    # Overflowing page: strict raises explicitly and publishes nothing (no silent shrink/clip).
    monkeypatch.setattr(
        conv, "analyze_page", lambda m, n, img, src=None, **kw: _ghost_page(n, img, src, huge=True)
    )
    out_strict = tmp_path / "strict_overflow"
    with pytest.raises(LayoutOverflowError):
        convert(pdf, out_strict, models=object(), profile="strict")
    assert not (out_strict / "manifest.json").exists()
    assert not (out_strict / "book.docx").exists()

    # Same overflowing page under visual profile succeeds and records overflow transparently.
    out_visual = tmp_path / "visual_overflow"
    convert(pdf, out_visual, models=object(), profile="visual")
    layout_v = json.loads((out_visual / "book.layout.json").read_text(encoding="utf-8"))
    assert layout_v["profile"] == "visual" and layout_v["strict_fit"] is False
    assert layout_v["overflow_pages"] == [1]
    assert layout_v["pages"][0]["status"] == "overflow"
    assert layout_v["pages"][0]["overflow_pt"] > 0


def test_pending_task_units_filters_resumed_chunks():
    tasks = [("a.pdf", [1, 2, 3, 4], [0, 1, 2, 3]), ("img.png", None, [4])]
    units = _pending_task_units(tasks, {1: {}, 3: {}})
    assert units == [("a.pdf", [1, 3], [0, 2]), ("img.png", None, [4])]


def test_checkpoint_resume_after_progress_failure_preserves_source_and_outputs(tmp_path, monkeypatch):
    pdf = tmp_path / "book5.pdf"
    sha_before = _make_scan_pdf(pdf, 5)
    counter: dict = {}
    fake = _fake_analyzer(counter)
    monkeypatch.setattr(conv, "analyze_page", fake)
    ckpt = tmp_path / "ckpt"
    out = tmp_path / "out"

    seen: list[str] = []

    def failing_progress(k: int, page: Page) -> None:
        seen.append(page.name)
        if k == 1:
            raise RuntimeError("simulated cancel")

    with pytest.raises(RuntimeError, match="simulated cancel"):
        convert(pdf, out, models=object(), checkpoint_dir=ckpt, progress=failing_progress)
    assert seen == ["p0001", "p0002"]
    assert counter["n"] == 2
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == sha_before
    assert not (out / "manifest.json").exists()
    assert not (out / "book.docx").exists()
    idx = json.loads((ckpt / "checkpoint.json").read_text(encoding="utf-8"))
    assert idx["total"] == 5 and sorted(idx["completed"]) == ["0", "1"]
    assert (ckpt / "pages" / "p0001.json").is_file()
    assert (ckpt / "assets" / "p0001_00_picture.png").is_file()
    assert (ckpt / "pages" / "p0001.jpg").is_file()  # blank PDF page is a scan -> persisted scan

    # Resume: only the 3 missing pages are analyzed; page order & assets are intact.
    resumed_seen: list[str] = []
    res = convert(pdf, out, models=object(), checkpoint_dir=ckpt, progress=lambda k, p: resumed_seen.append(p.name))
    assert counter["n"] == 5
    assert resumed_seen == ["p0001", "p0002", "p0003", "p0004", "p0005"]
    assert [p.name for p in res.pages] == [f"p000{i}" for i in range(1, 6)]
    assert [p.lines[0].text for p in res.pages] == [f"نص p000{i} 0.43–0.45" for i in range(1, 6)]
    assert (out / "manifest.json").is_file()
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert [p["id"] for p in manifest["pages"]] == [f"p000{i}" for i in range(1, 6)]
    for i in range(1, 6):
        assert f"pages/p000{i}.json" in manifest["artifact_digests"]
        assert f"pages/p000{i}.jpg" in manifest["artifact_digests"]
        assert f"assets/p000{i}_00_picture.png" in manifest["artifact_digests"]
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == sha_before

    # Different options must not silently mix with an existing checkpoint.
    with pytest.raises(ValueError, match="different inputs or conversion options"):
        convert(pdf, tmp_path / "out_mismatch", models=object(), checkpoint_dir=ckpt, diacritics_mode="strip")

    # Tampered page records are rejected before reuse.
    page_file = ckpt / "pages" / "p0003.json"
    page_file.write_text(page_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(ValueError, match="modified"):
        convert(pdf, tmp_path / "out_tampered", models=object(), checkpoint_dir=ckpt)


def test_checkpoint_resume_after_cancel_callback(tmp_path, monkeypatch):
    pdf = tmp_path / "book6.pdf"
    _make_pdf(pdf, 6)
    counter: dict = {}
    monkeypatch.setattr(conv, "analyze_page", _fake_analyzer(counter))
    ckpt = tmp_path / "ckpt_cancel"
    out = tmp_path / "out_cancel"
    seen: list[str] = []

    def cancel_after_three() -> bool:
        return len(seen) >= 3

    with pytest.raises(ConversionCancelled):
        convert(
            pdf,
            out,
            models=object(),
            checkpoint_dir=ckpt,
            cancel=cancel_after_three,
            progress=lambda k, p: seen.append(p.name),
        )
    assert seen == ["p0001", "p0002", "p0003"]
    assert counter["n"] == 3
    assert not (out / "manifest.json").exists()

    res = convert(pdf, out, models=object(), checkpoint_dir=ckpt)
    assert counter["n"] == 6
    assert len(res.pages) == 6
    assert (out / "manifest.json").is_file()


def test_checkpoint_rejects_nonempty_unrelated_directory(tmp_path, monkeypatch):
    pdf = tmp_path / "tiny2.pdf"
    _make_pdf(pdf, 1)
    counter: dict = {}
    monkeypatch.setattr(conv, "analyze_page", _fake_analyzer(counter))
    ckpt = tmp_path / "dirty_ckpt"
    ckpt.mkdir()
    (ckpt / "notes.txt").write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="not empty and has no checkpoint.json"):
        convert(pdf, tmp_path / "out_dirty", models=object(), checkpoint_dir=ckpt)
