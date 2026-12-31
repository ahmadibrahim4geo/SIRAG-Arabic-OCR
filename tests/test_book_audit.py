"""Tests for the P06 unified book/document audit tool (eval/book_audit.py)."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval.book_audit as ba  # noqa: E402


def _cmin(metrics: dict, key: str) -> float:
    val = metrics[key]
    assert val is not None, key
    return float(val)


def test_content_metrics_counts_marks_numbers_and_order() -> None:
    ref = "كَتَبَ الطالب 0.43 و EPSG:32636 ثم 1999 و 0.43"
    out = "كتب الطالب 0.34 و EPSG:32636 ثم 1999"
    m = ba.content_metrics(ref, out)
    assert m["empty_output"] is False
    assert m["exact"] is False
    assert _cmin(m, "cer_pct") > 0
    assert _cmin(m, "wer_pct") > 0
    assert m["ref_marks"] == 3
    assert m["missing_marks"] >= 1
    assert _cmin(m, "der_pct") > 0
    assert m["ref_numbers"] == 4
    assert m["missing_numbers"] == 2
    assert m["ordered_numbers_matched"] == 2  # 1999, 0.43 in order (0.34 mismatches)
    assert m["number_order_exact"] is False

    exact = ba.content_metrics(ref, ref)
    assert exact["exact"] is True
    assert exact["cer_pct"] == 0.0
    assert exact["wer_pct"] == 0.0
    assert exact["missing_marks"] == 0
    assert exact["digit_order_pct"] == 100.0


def test_table_metrics_positional_cells() -> None:
    ref_cells = [
        {"row": 0, "col": 0, "text": "العنصر"},
        {"row": 0, "col": 1, "text": "القيمة"},
        {"row": 1, "col": 0, "text": "النطاق"},
        {"row": 1, "col": 1, "text": "0.43–0.45"},
    ]
    out_tables = [[["العنصر", "القيمة"], ["النطاق", "0.34–0.45"], ["زائد", "x"]]]
    tm = ba.table_metrics(ref_cells, out_tables)
    assert tm["available"] is True
    assert tm["ref_cells"] == 4
    assert tm["out_cells"] == 6
    assert tm["matched_cells"] == 4
    assert tm["exact_cells"] == 3
    assert tm["extra_cells"] == 2
    assert tm["cell_exact_pct"] == 75.0
    assert tm["cell_cer_pct"] > 0

    missing = ba.table_metrics(ref_cells, [[["العنصر", "القيمة"]]])
    assert missing["matched_cells"] == 2
    assert missing["missing_cells"] == 2
    assert missing["cell_exact_pct"] == 50.0

    none = ba.table_metrics([], [])
    assert none["available"] is False


def test_layout_metrics_offsets_iou_clipping_and_overlap() -> None:
    ref = [
        {"text": "سطر أول", "box_norm": [0.1, 0.1, 0.5, 0.2], "class": "prose"},
        {"text": "سطر ثان", "box_norm": [0.1, 0.3, 0.5, 0.4], "class": "prose"},
    ]
    # second line shifted 20pt right/down and equal text; first line missing
    out = [
        {"text": "سطر ثان", "box_norm": [0.1 + 20 / 595.28, 0.3 + 20 / 841.89, 0.5 + 20 / 595.28, 0.4 + 20 / 841.89]},
        {"text": "قص", "box_norm": [0.9, 0.9, 1.1, 1.0]},
    ]
    lm = ba.layout_metrics(ref, out, 595.28, 841.89)
    assert lm["available"] is True
    assert lm["matched_lines"] == 1
    assert lm["unmatched_ref_lines"] == 1
    assert lm["unmatched_out_lines"] == 1
    assert lm["clipped_lines"] == 1
    assert lm["output_in_bounds_pct"] == 50.0
    assert lm["reference_covered_pct"] == 50.0
    assert lm["mean_iou"] > 0.5
    expected_offset = (2**0.5) * 20 * 25.4 / 72.0
    assert abs(lm["mean_center_offset_mm"] - expected_offset) < 0.05
    assert lm["new_overlap_pairs"] == 0

    overlap = ba.layout_metrics(
        [{"text": "أ", "box_norm": [0.1, 0.1, 0.5, 0.2]}],
        [
            {"text": "أ", "box_norm": [0.1, 0.1, 0.5, 0.2]},
            {"text": "أ", "box_norm": [0.11, 0.1, 0.49, 0.2]},
        ],
        595.28,
        841.89,
    )
    assert overlap["new_overlap_pairs"] == 1

    out_of_range = ba.layout_metrics([], [], 595.28, 841.89)
    assert out_of_range["available"] is False


def test_calibration_and_paired_bootstrap() -> None:
    unavailable = ba.calibration_report([])
    assert unavailable["available"] is False

    samples = [
        {"pred": "كتاب", "ref": "كتاب", "confidence": 0.95},
        {"pred": "كتاب", "ref": "كتاب", "confidence": 0.9},
        {"pred": "كتب", "ref": "كتاب", "confidence": 0.6},
        {"pred": "قلم", "ref": "كتاب", "confidence": 0.1},
    ]
    cal = ba.calibration_report(samples, bins=5)
    assert cal["available"] is True
    assert cal["n"] == 4
    assert cal["ece"] >= 0
    assert cal["brier"] > 0

    # Identical systems -> degenerate zero delta, never a superiority claim.
    same = [(5, 100)] * 40
    boot_same = ba.paired_bootstrap_cer(same, same, n_boot=200, seed=1)
    assert boot_same["available"] is True
    assert boot_same["pooled_delta_cer_pp"] == 0.0
    assert boot_same["claim_general_superiority"] is False
    assert boot_same["degenerate_all_zero"] is True

    # Clear improvement across >= 30 docs -> claim allowed by the rule.
    weak = [(10, 100)] * 40
    strong = [(2, 100)] * 40
    boot = ba.paired_bootstrap_cer(weak, strong, n_boot=300, seed=1)
    assert boot["pooled_delta_cer_pp"] == -8.0
    assert boot["ci_excludes_zero"] is True
    assert boot["claim_general_superiority"] is True

    # Small n -> descriptive only even with clear delta.
    small = ba.paired_bootstrap_cer(weak[:5], strong[:5], n_boot=200, seed=1)
    assert small["claim_general_superiority"] is False
    assert "descriptive" in small["note"]

    bad = ba.paired_bootstrap_cer([(1, 10)], [], n_boot=10)
    assert bad["available"] is False


def _write_minimal_docx(path: Path, paragraphs: list[str], table: list[list[str]] | None = None) -> None:
    def esc(t: str) -> str:
        return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    body = "".join(f"<w:p><w:r><w:t xml:space=\"preserve\">{esc(p)}</w:t></w:r></w:p>" for p in paragraphs)
    if table:
        rows = "".join(
            "<w:tr>" + "".join(f"<w:tc><w:p><w:r><w:t>{esc(c)}</w:t></w:r></w:p></w:tc>" for c in row) + "</w:tr>"
            for row in table
        )
        body += f"<w:tbl>{rows}</w:tbl>"
    doc = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        zf.writestr("word/document.xml", doc)


def test_audit_end_to_end_without_renderers(tmp_path: Path) -> None:
    docx = tmp_path / "out.docx"
    _write_minimal_docx(docx, ["العنوان الأول", "النص العربي 0.43 EPSG:32636"], [["العنصر", "القيمة"], ["النطاق", "0.43"]])

    raw_dir = tmp_path / "raw_pages"
    raw_dir.mkdir()
    (raw_dir / "p0001.json").write_text(
        json.dumps(
            {
                "name": "p0001",
                "width": 1190.0,
                "height": 1684.0,
                "lines": [
                    {"text": "العنوان الاول", "box": [119, 168, 595, 337]},
                    {"text": "النص العربي 0.43 EPSG:32636", "box": [119, 505, 595, 674]},
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    spec = {
        "documents": [
            {
                "id": "doc1",
                "title": "مستند اختبار",
                "reference": {
                    "pages": [
                        {
                            "page": 1,
                            "width_pt": 595.28,
                            "height_pt": 841.89,
                            "identity_token": "EPSG:32636",
                            "text": "العنوان الأول النص العربي 0.43 EPSG:32636 العنصر القيمة النطاق",
                            "lines": [
                                {"text": "العنوان الأول", "box_norm": [0.1, 0.1, 0.5, 0.2], "class": "heading"},
                                {"text": "النص العربي 0.43 EPSG:32636", "box_norm": [0.1, 0.3, 0.5, 0.4], "class": "prose"},
                            ],
                            "cells": [
                                {"row": 0, "col": 0, "text": "العنصر"},
                                {"row": 0, "col": 1, "text": "القيمة"},
                                {"row": 1, "col": 0, "text": "النطاق"},
                                {"row": 1, "col": 1, "text": "0.43"},
                            ],
                        },
                        {
                            "page": 2,
                            "width_pt": 595.28,
                            "height_pt": 841.89,
                            "identity_token": "PAGE2-ID",
                            "text": "صفحة ثانية P2-ID",
                            "lines": [{"text": "صفحة ثانية P2-ID", "box_norm": [0.1, 0.1, 0.5, 0.2], "class": "prose"}],
                        },
                    ]
                },
                "outputs": {"docx": str(docx), "raw_ocr_pages_dir": str(raw_dir)},
                "calibration_samples": [{"pred": "a", "ref": "a", "confidence": 0.9}],
            }
        ]
    }
    spec_path = tmp_path / "bundle.json"
    spec_path.write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "report"
    report = ba.audit(spec_path, out, engines=(), n_boot=100, seed=0)

    assert (out / "report.json").is_file()
    assert (out / "report.md").is_file()
    assert len(report["sidecars"]) == 2
    sidecar1 = json.loads((out / "sidecars" / "doc1" / "p0001.json").read_text(encoding="utf-8"))
    assert sidecar1["schema_version"] == 1
    assert sidecar1["systems"]["raw_ocr"]["available"] is True
    # heading line differs only in diacritics; prose line is identical
    assert sidecar1["systems"]["raw_ocr"]["metrics"]["exact"] is False
    assert sidecar1["systems"]["raw_ocr"]["identity"]["status"] == "ok"
    assert sidecar1["layout"]["raw_ocr"]["matched_lines"] == 2
    assert "class_metrics" in sidecar1
    assert "heading" in sidecar1["class_metrics"]["classes"]

    sidecar2 = json.loads((out / "sidecars" / "doc1" / "p0002.json").read_text(encoding="utf-8"))
    assert sidecar2["systems"]["raw_ocr"]["available"] is False

    assert report["aggregate"]["docx_text"]["documents"] == 1
    assert report["aggregate"]["raw_ocr"]["documents"] == 1
    assert report["tables"]["total_ref_cells"] == 4
    assert report["tables"]["total_exact_cells"] == 4
    assert report["tables"]["exact_pct"] == 100.0
    assert "docx_xml" in report["copy_search"]
    assert report["copy_search"]["docx_xml"]["queries"] == 5
    assert report["copy_search"]["docx_xml"]["hits"] == 3
    assert report["copy_search"]["docx_xml"]["hit_pct"] == 60.0
    assert report["calibration"]["n"] == 1
    assert report["environment"]["optional_dependencies"]["score_suite"]["available"] in (True, False)
    assert "raw_ocr_vs_docx_text" in report["paired_bootstrap"]
    pb = report["paired_bootstrap"]["raw_ocr_vs_docx_text"]
    assert pb["n_docs"] == 1
    assert pb["claim_general_superiority"] is False
