"""Tests for SIRAG Arabic OCR v2 GUI improvements, hardware auto-detection, and fixed quick-image OCR."""

from __future__ import annotations

from pathlib import Path

import pytest

from sirag_ocr.hardware import HardwareProfile, compute_worker_limits, detect_hardware


def test_hardware_worker_limits_auto_scales_with_cores_and_ram():
    rec_low, max_low = compute_worker_limits(cpu_cores=16, available_ram_gb=3.5)
    assert rec_low == 1
    assert max_low == 1

    rec_mid, max_mid = compute_worker_limits(cpu_cores=8, available_ram_gb=16.0)
    assert rec_mid == 4
    assert max_mid == 8

    rec_gpu, max_gpu = compute_worker_limits(cpu_cores=16, available_ram_gb=24.0, has_gpu=True)
    assert rec_gpu == 2
    assert max_gpu == 8


def test_detect_hardware_returns_valid_arabic_summary():
    hw = detect_hardware()
    assert hw.cpu_logical_cores >= 1
    assert hw.recommended_workers >= 1
    assert hw.max_safe_workers >= hw.recommended_workers
    summary = hw.summary_ar()
    assert "نواة" in summary
    assert "المحرك:" in summary


def test_settings_dialog_smart_toggle_locks_and_apply(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sirag_ocr.gui import EngineOptions, SettingsDialog

    _app = QApplication.instance() or QApplication([])
    hw = HardwareProfile(
        cpu_logical_cores=16,
        cpu_name="Test CPU",
        total_ram_gb=32.0,
        available_ram_gb=20.0,
        onnx_providers=("CPUExecutionProvider",),
        gpu_provider=None,
        recommended_workers=4,
        max_safe_workers=8,
    )
    opts = EngineOptions()
    dlg = SettingsDialog(opts, hw=hw)

    assert "إعدادات" in dlg.windowTitle()
    # By default preserve_layout=True locks page_breaks ON so it cannot be misleadingly toggled off
    assert dlg.sw_layout.isChecked() is True
    assert dlg.sw_breaks.isChecked() is True
    assert dlg.sw_breaks.isEnabled() is False

    # Turning preserve_layout OFF unlocks page_breaks
    dlg.sw_layout.setChecked(False)
    assert dlg.sw_breaks.isEnabled() is True

    # Selecting "strict" profile locks layout, hybrid, and page_breaks ON
    dlg.seg_profile.set_value("strict")
    assert dlg.sw_layout.isChecked() is True and not dlg.sw_layout.isEnabled()
    assert dlg.sw_hybrid.isChecked() is True and not dlg.sw_hybrid.isEnabled()
    assert dlg.sw_breaks.isChecked() is True and not dlg.sw_breaks.isEnabled()

    # Selecting "visual" profile locks hybrid OFF
    dlg.seg_profile.set_value("visual")
    assert dlg.sw_hybrid.isChecked() is False and not dlg.sw_hybrid.isEnabled()

    # Selecting "image" mode locks book-only toggles
    dlg.seg_mode.set_value("image")
    assert not dlg.sw_xlsx.isEnabled()
    assert not dlg.sw_pdf.isEnabled()

    # Back to book + custom profile, enable TTA, choose eco perf mode
    dlg.seg_mode.set_value("book")
    dlg.seg_profile.set_value("")
    dlg.sw_tta.setChecked(True)
    dlg.sw_xlsx.setChecked(True)
    dlg.seg_perf.set_value("eco")
    dlg.apply_to(opts)

    assert opts.tta is True
    assert opts.xlsx is True
    assert opts.perf_mode == "eco"
    assert opts.effective_workers(hw) == 2
    dlg.close()


def test_main_window_master_detail_per_file_selection(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PIL import Image
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from sirag_ocr.gui import SiragOCRMainWindow

    _app = QApplication.instance() or QApplication([])

    f1 = tmp_path / "very_long_arabic_document_name_for_elision_check_01.png"
    f2 = tmp_path / "second_sample_page_02.png"
    Image.new("RGB", (200, 120), "white").save(f1)
    Image.new("RGB", (300, 150), "white").save(f2)

    out1 = tmp_path / "out1"
    out2 = tmp_path / "out2"
    out1.mkdir()
    out2.mkdir()
    art1_txt = out1 / "book.txt"
    art1_docx = out1 / "book.docx"
    art1_txt.write_text("نص الملف الأول بالعربية", encoding="utf-8")
    art1_docx.write_bytes(b"PK\x03\x04dummy")
    art2_txt = out2 / "book.txt"
    art2_txt.write_text("نص الملف الثاني المختلف تماماً", encoding="utf-8")

    win = SiragOCRMainWindow()
    win._add_paths([f1, f2])

    # Horizontal scroll must be strictly disabled
    assert win.file_list.horizontalScrollBarPolicy() == Qt.ScrollBarPolicy.ScrollBarAlwaysOff
    assert len(win._items) == 2
    assert win.btn_settings_top.text() == "الإعدادات"

    # Simulate file 0 & file 1 finishing independently
    win._on_file_finished(
        0,
        {
            "mode": "book",
            "text": "نص الملف الأول بالعربية",
            "status_text": "مكتمل • 1 ورقة",
            "artifacts": {"text": art1_txt, "docx": art1_docx},
            "out_dir": out1,
        },
    )
    win._on_file_finished(
        1,
        {
            "mode": "book",
            "text": "نص الملف الثاني المختلف تماماً",
            "status_text": "مكتمل • 2 ورقة",
            "artifacts": {"text": art2_txt},
            "out_dir": out2,
        },
    )
    win._on_log_event(0, "ok", "سجل خاص بالملف الأول")
    win._on_log_event(1, "ok", "سجل خاص بالملف الثاني")

    # Select file 0 -> shows file 0 outputs, preview, and logs
    win.file_list.setCurrentRow(0)
    assert f1.name in win.lbl_selected_name.full_text()
    assert win.txt_preview.toPlainText() == "نص الملف الأول بالعربية"
    assert win.artifacts_grid.count() == 2
    assert "سجل خاص بالملف الأول" in win.txt_log.toPlainText()
    assert "سجل خاص بالملف الثاني" not in win.txt_log.toPlainText()

    # Select file 1 -> switches immediately to file 1 outputs, preview, and logs
    win.file_list.setCurrentRow(1)
    assert f2.name in win.lbl_selected_name.full_text()
    assert win.txt_preview.toPlainText() == "نص الملف الثاني المختلف تماماً"
    assert win.artifacts_grid.count() == 1
    assert "سجل خاص بالملف الثاني" in win.txt_log.toPlainText()
    assert "سجل خاص بالملف الأول" not in win.txt_log.toPlainText()

    # Search inside preview highlights hits
    win.edit_preview_search.setText("الثاني")
    assert "1 نتيجة" in win.lbl_search_hits.text()

    # Remove file 0 -> only file 1 remains
    win._remove_file_by_path(f1)
    assert len(win._items) == 1
    assert win._items[0].path == f2
    win.close()


def test_quick_image_mode_runs_real_offline_models(monkeypatch, tmp_path: Path):
    """Regression test: previously _run_quick_image crashed with ImportError/TypeError."""
    example_img = Path(__file__).resolve().parents[1] / "assets" / "example.png"
    if not example_img.is_file():
        pytest.skip("assets/example.png not found")

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from sirag_ocr.gui import OcrWorker, RunConfig

    _app = QApplication.instance() or QApplication([])
    cfg = RunConfig(
        inputs=[example_img],
        mode="image",
        multi_file_mode="separate",
        output_dir=tmp_path,
        title=None,
        pages_spec="",
        version="v2",
        workers=1,
        page_breaks=True,
        preserve_layout=True,
        compress_images=True,
        force_searchable_pdf=True,
        hybrid_digital=True,
        diacritics_mode="preserve",
        english=True,
        xlsx=False,
        tta=False,
        crop=True,
        split=True,
        profile=None,
    )
    worker = OcrWorker(cfg)
    finished_files: list[tuple[int, dict]] = []
    errors: list[tuple[int, str]] = []
    batch_results: list[dict] = []

    worker.file_finished.connect(lambda idx, payload: finished_files.append((idx, payload)))
    worker.file_error.connect(lambda idx, msg: errors.append((idx, msg)))
    worker.batch_finished.connect(lambda summary: batch_results.append(summary))

    # Run synchronously on test thread to verify zero crashes and real OCR output
    worker.run()

    assert errors == []
    assert len(finished_files) == 1
    idx, payload = finished_files[0]
    assert idx == 0
    assert payload["mode"] == "image"
    assert len(payload["text"].strip()) > 0
    txt_artifact = payload["artifacts"].get("text")
    assert txt_artifact is not None and txt_artifact.is_file()
    assert batch_results and batch_results[0]["ok"] == 1


def test_about_dialog_and_v3_metadata(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QPushButton

    from sirag_ocr import (
        DEVELOPER_NAME_AR,
        GITHUB_PROFILE_URL,
        HUGGINGFACE_URL,
        PORTFOLIO_URL,
        __version__,
    )
    from sirag_ocr.gui import AboutDialog

    assert __version__ == "3.0.0"
    _app = QApplication.instance() or QApplication([])
    dlg = AboutDialog()
    assert "عن البرنامج" in dlg.windowTitle()
    tooltips = [b.toolTip() for b in dlg.findChildren(QPushButton)]
    assert PORTFOLIO_URL in tooltips
    assert GITHUB_PROFILE_URL in tooltips
    assert HUGGINGFACE_URL in tooltips
    assert DEVELOPER_NAME_AR == "أحمد إبراهيم"
    dlg.close()
