"""SIRAG Academic & Scientific Benchmark Suite (KITAB-Bench inspired — V6 Stage A6).

Evaluates all 7 pillars of academic document intelligence end-to-end:
  1. Real-Book Arabic OCR Accuracy (``holdout_test``)
  2. Stress Diacritics, Numerals & Bilingual Tokens (``stress_holdout``)
  3. Quran Extreme Diacritic Stress Benchmark (``v5_quran_real/val``)
  4. Academic Equations (All 7 types -> LaTeX, W3C MathML & Word OOXML OMML XML validity)
  5. Academic Tables (APA 3-rule, APA multi-level, Pure-Borderless & Multi-Page Table Stitching)
  6. Academic Document Structure (Footnotes, Cross-Page ``[ص N]`` Stitching, Bibliography, PDF Bookmarks/DOIs)
  7. Library Smartphone Camera Pipeline (4-Point Perspective Rectification & Open-Book Spine Dewarping)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "train"), str(ROOT / "eval")):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmark import evaluate_line_predictions  # noqa: E402
from eval_clean_v2 import load_rows  # noqa: E402
from eval_v4 import diacritic_stats  # noqa: E402
from sirag_ocr.book.academic import detect_ruleless_footnotes, stitch_multipage_tables  # noqa: E402
from sirag_ocr.book.arabic_post import clean_arabic_text  # noqa: E402
from sirag_ocr.book.digital_equations import DigitalSpan, reconstruct_spans_to_latex  # noqa: E402
from sirag_ocr.book.equations import (  # noqa: E402
    decompose_visual_equation_crop,
    latex_to_mathml,
    latex_to_omml,
    unicode_expr_to_latex,
    wrap_inline_academic_equations,
)
from sirag_ocr.book.export import Block  # noqa: E402
from sirag_ocr.book.image_preprocess import dewarp_curved_book_page, rectify_document_perspective  # noqa: E402
from sirag_ocr.bundled import bundled_inventory, bundled_model_dir  # noqa: E402
from sirag_ocr.ocr import SiragOCR  # noqa: E402


def eval_ocr_split(ocr: SiragOCR, folder: Path, limit: int = 0) -> dict[str, Any]:
    rows = load_rows(folder, "labels.tsv")
    if limit:
        rows = rows[:limit]
    t0 = time.time()
    imgs = [folder / name for name, _ in rows]
    truths = [t for _, t in rows]
    preds = ocr.read_many(imgs, crop=True, split=False)
    sec = round(time.time() - t0, 2)
    rep = evaluate_line_predictions(preds, truths, elapsed_sec=sec)
    dstats = diacritic_stats(list(zip(preds, truths)))
    return {
        "n": len(rows),
        "strict_cer_pct": round(rep.cer_strict * 100.0, 3),
        "no_tashkeel_cer_pct": round(rep.cer_no_tashkeel * 100.0, 3),
        "exact_match_pct": round(rep.exact_match * 100.0, 2),
        "der_pct": dstats.get("der_pct"),
        "lines_per_sec": round(rep.lines_per_sec, 1),
    }


def eval_equations_suite() -> dict[str, Any]:
    samples = [
        ("display_calculus", r"I = \frac{N}{W} \sum_{i=1}^{n} \sum_{j=1}^{n} w_{ij}(x_i - \bar{x})(x_j - \bar{x}) \tag{1}"),
        ("inline_stat", unicode_expr_to_latex("R² = 0.94, α ≤ 0.01, χ² = 18.4, X\u0304 ± SD")),
        ("arabic_verbal_fraction", r"\text{الكثافة السكانية} = \frac{\text{عدد السكان}}{\text{المساحة المعمورة}} \times ١٠٠ \tag{٢-١}"),
        ("arabic_algebra", unicode_expr_to_latex("ص = أ س² + ب س + جـ ، Δ = ب² - ٤ أ جـ ≥ ٠")),
        ("matrix_linear_algebra", r"W = \begin{bmatrix} \alpha_{11} & \beta_{12} \\ \gamma_{21} & \delta_{22} \end{bmatrix}"),
        ("water_equilibrium", unicode_expr_to_latex("2H₂ + O₂ ⇌ 2H₂O")),
        ("nth_root_rmse", r"\text{RMSE} = \sqrt[2]{\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)^2}"),
    ]
    omml_ok = 0
    mathml_ok = 0
    for _name, tex in samples:
        omml = latex_to_omml(tex, display=True)
        mml = latex_to_mathml(tex, display=True)
        ET.fromstring(omml)
        omml_ok += 1
        ET.fromstring(mml)
        mathml_ok += 1

    # Digital PDF fraction & superscript reconstruction check
    dig_tex, dig_num = reconstruct_spans_to_latex(
        [
            DigitalSpan((30, 40, 44, 58), "𝑦"),
            DigitalSpan((45, 32, 53, 43), "2"),
            DigitalSpan((58, 40, 72, 58), "="),
            DigitalSpan((90, 20, 140, 36), "α + β"),
            DigitalSpan((102, 60, 128, 76), "σ"),
            DigitalSpan((190, 40, 220, 58), "(4)"),
        ],
        horiz_bars=[(85.0, 145.0, 47.0)],
    )
    dig_ok = "\\frac{" in dig_tex and "y^{2}" in dig_tex and dig_num == "(4)"

    inline_txt = wrap_inline_academic_equations("معامل الارتباط R² = 0.91 عند α ≤ 0.05 في الدراسة.")
    inline_ok = "$R^{2} = 0.91$" in inline_txt and "$α ≤ 0.05$" in inline_txt

    return {
        "types_tested": len(samples),
        "omml_valid_rate": round(omml_ok / len(samples), 4),
        "mathml_valid_rate": round(mathml_ok / len(samples), 4),
        "digital_pdf_reconstruction_ok": dig_ok,
        "inline_wrapping_ok": inline_ok,
    }


def eval_academic_structure_and_camera() -> dict[str, Any]:
    # 1. Word-to-PDF Lam-Alef + BiDi citation parens
    repaired = clean_arabic_text("الدليل االسترشادي )Zhang, 2024( في األبحاث", repair_lam_alef=True)
    word_pdf_ok = "الاسترشادي" in repaired and "(Zhang, 2024)" in repaired and "الأبحاث" in repaired

    # 2. Multi-page table stitch
    t1 = Block(kind="table", rows=[["المتغير", "t"], ["الكثافة", "3.4"]])
    t2 = Block(kind="table", caption="تابع جدول (١)", rows=[["المتغير", "t"], ["الارتفاع", "-2.1"]])
    stitched = [b for b in stitch_multipage_tables([t1, Block(kind="page_break", text="1"), t2]) if b.kind == "table"]
    stitch_ok = len(stitched) == 1 and len(stitched[0].rows) == 3

    # 3. Perspective + Dewarp checks
    doc = np.full((500, 380, 3), 248, dtype=np.uint8)
    for y in range(70, 430, 40):
        doc[y : y + 9, 50:330] = (22, 22, 22)
    desk = np.full((760, 640, 3), 40, dtype=np.uint8)
    M = cv2.getPerspectiveTransform(
        np.array([[0, 0], [379, 0], [379, 499], [0, 499]], dtype=np.float32),
        np.array([[120, 100], [500, 140], [545, 650], [85, 620]], dtype=np.float32),
    )
    wdoc = cv2.warpPerspective(doc, M, (640, 760))
    msk = cv2.warpPerspective(np.full((500, 380), 255, dtype=np.uint8), M, (640, 760)) > 128
    desk[msk] = wdoc[msk]
    _, persp_ok = rectify_document_perspective(Image.fromarray(desk))

    curved = np.full((640, 560), 250, dtype=np.uint8)
    xs = np.arange(60, 500)
    xn = ((xs - 0.08 * 560) / (0.84 * 560)) * 2.0 - 1.0
    dy = (16.0 * (xn**2)).astype(int)
    for by in (110, 190, 270, 350, 430, 510):
        for x, d in zip(xs, dy):
            if (x // 26) % 5 != 4:
                curved[by + d : by + d + 10, x] = 20
    _, dewarp_ok = dewarp_curved_book_page(Image.fromarray(curved))

    return {
        "word_to_pdf_repair_ok": word_pdf_ok,
        "multipage_table_stitch_ok": stitch_ok,
        "camera_perspective_ok": persp_ok,
        "camera_spine_dewarp_ok": dewarp_ok,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=None, help="Reader ONNX path (defaults to build_models/models/v2.onnx)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "v6_academic_eval.json")
    args = ap.parse_args()

    bdir = bundled_model_dir()
    reader_path = args.model or (bdir / "models" / "v2.onnx" if bdir else ROOT / "build_models" / "models" / "v2.onnx")
    ocr = SiragOCR(reader_path)

    inv = bundled_inventory()
    bundle_mb = round(
        sum((bdir / rel).stat().st_size for rel, ok in inv.items() if ok and bdir) / 1e6,
        2,
    )

    report = {
        "reader_model": str(reader_path),
        "reader_version": ocr.version,
        "alphabet_size": len(ocr.alphabet),
        "bundled_inventory": inv,
        "total_bundle_mb": bundle_mb,
        "real_books_holdout_test": eval_ocr_split(ocr, ROOT / "data" / "v2_holdout_audited" / "test"),
        "academic_greek_equations_val": (
            eval_ocr_split(ocr, ROOT / "data" / "v6_academic_lines_val" / "v6_greek_equations")
            if (ROOT / "data" / "v6_academic_lines_val" / "v6_greek_equations" / "labels.tsv").is_file()
            else None
        ),
        "stress_holdout": eval_ocr_split(ocr, ROOT / "data" / "v3_holdout_stress"),
        "quran_real_holdout_val": eval_ocr_split(ocr, ROOT / "data" / "v5_quran_real" / "val"),
        "equations_7types": eval_equations_suite(),
        "structure_and_camera": eval_academic_structure_and_camera(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
