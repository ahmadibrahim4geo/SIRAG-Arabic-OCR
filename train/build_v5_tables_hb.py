"""Generate a Qt6/HarfBuzz connected-Arabic table-structure dataset focused on hard & borderless tables.

Replaces Pillow's unshaped isolated glyphs with true connected Arabic typography via
``train/qt_renderer.py`` and specifically targets every table failure mode diagnosed in File Tisting:
  1. borderless_rows_crosswalk : Vertical dividers ONLY, no horizontal row rules (AlMujallad p15/214)
  2. borderless_cols_index     : Faint horizontal rules ONLY, no vertical lines + section letters (Dictionary p7/25/50)
  3. pure_borderless           : Whitespace-aligned borderless tables (no gridlines at all)
  4. narrow_cells_index        : Narrow single-word/numeric columns + double header rule (Quran p622, Geo9 p26)
  5. wired_merged_bilingual    : Colspan/rowspan headers, shaded bands, mixed RTL/LTR, fillable cells (GeoAI, prayer_table)

Outputs the exact ``labels.jsonl`` + ``images/`` schema consumed by ``train/train_v4_table_structure.py``.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from train.qt_renderer import discover_arabic_fonts, draw_text_in_box  # noqa: E402

_AR_WORDS = [
    "القسم الرئيسي", "القسم الفرعي", "الباب", "الفصل", "مجموعات المهن", "مديرو التصنيع",
    "مديرو التعدين", "مديرو التشييد", "فنيو الزراعة", "مهندسو السفن", "مراقبو الحركة",
    "آلة المتجهات الداعمة", "آلية الانتباه", "أتمتة إدراكية", "إزالة التشويش", "خسارة تباينية",
    "مكية", "مدنية", "الفاتحة", "البقرة", "آل عمران", "النساء", "المائدة", "الأنعام",
    "ممتاز", "جيد جدًا", "جيد", "متوسط", "مقبول", "ضعيف", "الفجر", "الظهر", "العصر",
    "المغرب", "العشاء", "السبت", "الأحد", "الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة",
    "التروبوسفير", "الستراتوسفير", "الميزوسفير", "الثيرموسفير", "المصدر", "السنة", "التعريف",
    "التركيز الرئيسي", "الإحصائية", "النوع", "المدى", "التفسير", "عالمي", "محلي", "متغير",
    "التصنيف المهني", "نظم المعلومات الجغرافية", "التعلم العميق", "البيانات الضخمة",
]

_EN_WORDS = [
    "Support Vector Machine", "Attention Mechanism", "Data Enrichment", "Question Answering",
    "PointNet++", "DGCNN", "VoxNet", "PointPillars", "Moran's I", "Geary's C",
    "Getis-Ord G*", "Ripley's K", "Cross-Entropy Loss", "Minimax Loss", "Random Forest",
    "GeoAI", "LiDAR", "K-Means", "DBSCAN", "EPSG:32636", "0.43–0.45", "-2.5", "0 إلى ∞",
]

_AR_DIG = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _rand_num(rng: random.Random) -> str:
    n = rng.randint(1, 9999)
    return str(n).translate(_AR_DIG) if rng.random() < 0.6 else str(n)


def _augment_table_scan(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    # Paper tint / gray scan
    if rng.random() < 0.45:
        tint = rng.choice([(248, 245, 236), (242, 244, 246), (235, 235, 235)])
        arr = arr * (np.array(tint, dtype=np.float32) / 255.0)
    # Mild blur
    if rng.random() < 0.35:
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.3, 0.7))
    # Subtle noise
    if rng.random() < 0.50:
        sigma = rng.uniform(1.5, 6.0)
        arr = np.clip(arr + np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, sigma, arr.shape), 0, 255)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def _build_and_render_table(
    rng: random.Random,
    template: str,
    font_family: str,
) -> tuple[Image.Image, dict[str, Any]]:
    """Build canonical table grid spec + render connected HarfBuzz RGB image."""
    pad = rng.randint(18, 36)
    direction = "rtl"
    header_rows = 1
    borderless = False
    draw_h_rules = True
    draw_v_rules = True
    faint_h = False
    double_hdr = False
    shade_hdr = rng.random() < 0.55
    cells: list[dict[str, Any]] = []

    if template in ("borderless_rows_crosswalk", "new_borderless_rows_crosswalk"):
        # AlMujallad p15/p214: vertical dividers ONLY, no internal horizontal row rules!
        cols = rng.randint(5, 8)
        rows = rng.randint(8, 16)
        draw_h_rules = False
        draw_v_rules = True
        borderless = True
        col_ws = [rng.randint(55, 85) for _ in range(cols)]
        # Make middle/rightmost occupation description column wide
        wide_c = cols // 2 if cols >= 5 else cols - 1
        col_ws[wide_c] = rng.randint(220, 320)
        row_hs = [rng.randint(40, 52)] + [rng.randint(28, 38) for _ in range(rows - 1)]
    elif template in ("borderless_cols_index", "new_borderless_cols_index"):
        # Data AI Dictionary p7/p25/p50: faint horizontal rules ONLY, no vertical lines!
        cols = 3
        rows = rng.randint(9, 18)
        draw_h_rules = True
        draw_v_rules = False
        faint_h = True
        borderless = True
        header_rows = 0
        col_ws = [rng.randint(210, 290), rng.randint(60, 85), rng.randint(200, 270)]
        row_hs = [rng.randint(28, 38) for _ in range(rows)]
    elif template in ("pure_borderless", "new_pure_borderless"):
        # Zero gridlines at all — pure whitespace alignment
        cols = rng.randint(3, 5)
        rows = rng.randint(6, 12)
        draw_h_rules = False
        draw_v_rules = False
        borderless = True
        col_ws = [rng.randint(110, 190) for _ in range(cols)]
        row_hs = [rng.randint(34, 44) for _ in range(rows)]
    elif template in ("narrow_cells_index", "new_narrow_cells_index"):
        # Quran p622 & Geo9 p26: narrow single-word/numeric columns + double header line
        cols = rng.randint(4, 7)
        rows = rng.randint(7, 14)
        double_hdr = True
        col_ws = [rng.randint(65, 115) for _ in range(cols)]
        if rng.random() < 0.5:
            col_ws[-2] = rng.randint(190, 260)
        row_hs = [rng.randint(38, 48)] + [rng.randint(30, 40) for _ in range(rows - 1)]
    else:
        # wired_merged_bilingual: colspan/rowspan headers, mixed RTL/LTR, shaded bands
        cols = rng.randint(4, 6)
        rows = rng.randint(6, 11)
        col_ws = [rng.randint(105, 195) for _ in range(cols)]
        row_hs = [rng.randint(38, 50)] + [rng.randint(34, 48) for _ in range(rows - 1)]

    xs = [float(pad)]
    for w in col_ws:
        xs.append(xs[-1] + float(w))
    ys = [float(pad)]
    for h in row_hs:
        ys.append(ys[-1] + float(h))

    img_w = int(xs[-1] + pad)
    img_h = int(ys[-1] + pad)
    canvas = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Occupancy grid for spans
    occ = [[False] * cols for _ in range(rows)]

    # Optional merged title/header spans for wired_merged_bilingual or section divider in index
    if template in ("wired_merged_bilingual", "new_wired_merged_bilingual") and rows >= 5 and cols >= 4:
        if rng.random() < 0.65:
            # Top banner colspan across entire table
            header_rows = 2
            cells.append({
                "row": 0, "col": 0, "rowspan": 1, "colspan": cols,
                "box": [xs[0], ys[0], xs[cols], ys[1]],
                "text": rng.choice(_AR_WORDS) + " — " + rng.choice(_AR_WORDS),
                "is_header": True, "align": "center", "rtl": True,
            })
            for c in range(cols):
                occ[0][c] = True
        elif rng.random() < 0.5:
            # Partial header colspan
            cs = 2
            c0 = rng.randint(0, cols - cs)
            cells.append({
                "row": 0, "col": c0, "rowspan": 1, "colspan": cs,
                "box": [xs[c0], ys[0], xs[c0 + cs], ys[1]],
                "text": rng.choice(_AR_WORDS),
                "is_header": True, "align": "center", "rtl": True,
            })
            for c in range(c0, c0 + cs):
                occ[0][c] = True
    elif template in ("borderless_cols_index", "new_borderless_cols_index") and rows >= 8 and rng.random() < 0.55:
        # Insert an Arabic/English alphabet section divider row (like خ or C in Data AI Dictionary!)
        div_r = rng.randint(2, rows - 4)
        cells.append({
            "row": div_r, "col": 0, "rowspan": 1, "colspan": cols,
            "box": [xs[0], ys[div_r], xs[cols], ys[div_r + 1]],
            "text": rng.choice(["أ", "ب", "خ", "س", "ع", "م", "A", "C", "M"]),
            "is_header": True, "align": "right", "rtl": True,
        })
        for c in range(cols):
            occ[div_r][c] = True

    # Fill remaining cells
    for r in range(rows):
        for c in range(cols):
            if occ[r][c]:
                continue
            rs, cs = 1, 1
            if (
                template in ("wired_merged_bilingual", "new_wired_merged_bilingual")
                and r >= header_rows
                and r + 1 < rows
                and not occ[r + 1][c]
                and rng.random() < 0.08
            ):
                rs = 2
            for dr in range(rs):
                for dc in range(cs):
                    occ[r + dr][c + dc] = True

            is_hdr = r < header_rows
            if template in ("borderless_cols_index", "new_borderless_cols_index"):
                if c == 0:
                    txt, rtl, align = rng.choice(_EN_WORDS), False, "left"
                elif c == 1:
                    txt, rtl, align = str(rng.randint(10, 265)), False, "center"
                else:
                    txt, rtl, align = rng.choice(_AR_WORDS), True, "right"
            elif template in ("borderless_rows_crosswalk", "new_borderless_rows_crosswalk"):
                if is_hdr:
                    txt, rtl, align = rng.choice(["فصل", "باب", "قسم فرعي", "قسم رئيسي", "مجموعات المهن"]), True, "center"
                elif c == (cols // 2 if cols >= 5 else cols - 1):
                    txt, rtl, align = rng.choice(_AR_WORDS), True, "right"
                else:
                    txt = _rand_num(rng) if rng.random() < 0.45 else ""
                    rtl, align = True, "center"
            else:
                if is_hdr:
                    txt, rtl, align = rng.choice(_AR_WORDS), True, "center"
                else:
                    p = rng.random()
                    if p < 0.14:
                        txt, rtl, align = "", True, "center"
                    elif p < 0.45:
                        txt, rtl, align = _rand_num(rng), True, "center"
                    elif p < 0.65:
                        txt, rtl, align = rng.choice(_EN_WORDS), False, "left"
                    else:
                        txt, rtl, align = rng.choice(_AR_WORDS), True, "right"

            cells.append({
                "row": r, "col": c, "rowspan": rs, "colspan": cs,
                "box": [xs[c], ys[r], xs[c + cs], ys[r + rs]],
                "text": txt, "is_header": is_hdr, "align": align, "rtl": rtl,
            })

    # Paint shading & borders
    for cell in cells:
        x0, y0, x1, y1 = cell["box"]
        if cell["is_header"] and shade_hdr and not borderless:
            sh = rng.choice([(232, 238, 245), (242, 232, 220), (225, 240, 232), (235, 235, 235)])
            draw.rectangle([x0, y0, x1, y1], fill=sh)
        elif not cell["is_header"] and not borderless and cell["row"] % 2 == 1 and rng.random() < 0.15:
            draw.rectangle([x0, y0, x1, y1], fill=(248, 248, 248))

    line_col = (185, 185, 185) if faint_h else (35, 35, 35)
    lw = 1 if faint_h else rng.choice([1, 2])

    # Outer box for crosswalk & wired tables
    if draw_v_rules and not draw_h_rules:
        # AlMujallad style: outer rectangle + top header divider + vertical column lines ONLY
        draw.rectangle([xs[0], ys[0], xs[-1], ys[-1]], outline=(30, 30, 30), width=lw)
        draw.line([xs[0], ys[1], xs[-1], ys[1]], fill=(30, 30, 30), width=lw)
        for x in xs[1:-1]:
            draw.line([x, ys[0], x, ys[-1]], fill=(30, 30, 30), width=lw)
    elif draw_h_rules and not draw_v_rules:
        # Dictionary style: faint horizontal rules between rows ONLY
        for y in ys[1:]:
            draw.line([xs[0], y, xs[-1], y], fill=line_col, width=1)
    elif draw_h_rules and draw_v_rules:
        # Full wired grid respecting merged cell spans
        for cell in cells:
            x0, y0, x1, y1 = cell["box"]
            draw.rectangle([x0, y0, x1, y1], outline=(35, 35, 35), width=lw)
        if double_hdr and len(ys) > 2:
            draw.line([xs[0], ys[1] + 3, xs[-1], ys[1] + 3], fill=(35, 35, 35), width=1)

    # Render connected HarfBuzz text inside every non-empty cell
    for cell in cells:
        txt = cell["text"]
        if not txt:
            continue
        x0, y0, x1, y1 = cell["box"]
        pt = min(14.0, max(9.5, (y1 - y0) * 0.36))
        canvas = draw_text_in_box(
            canvas,
            txt,
            (x0 + 4, y0 + 2, x1 - 4, y1 - 2),
            font_family=font_family,
            point_size=pt,
            bold=bool(cell["is_header"]),
            fg_rgb=(20, 20, 20),
            rtl=bool(cell["rtl"]),
            align=str(cell["align"]),
            wrap=False,
        )

    canvas = _augment_table_scan(canvas, rng)

    gt_cells = [
        {
            "row": c["row"],
            "col": c["col"],
            "rowspan": c["rowspan"],
            "colspan": c["colspan"],
            "box": [round(v, 2) for v in c["box"]],
            "text": c["text"],
            "direction": "rtl" if c["rtl"] else "ltr",
        }
        for c in cells
    ]
    sample_table = {
        "rows": rows,
        "cols": cols,
        "direction": direction,
        "header_rows": header_rows,
        "borderless": borderless,
        "bbox": [round(xs[0], 2), round(ys[0], 2), round(xs[-1], 2), round(ys[-1], 2)],
        "cells": gt_cells,
    }
    return canvas, sample_table


def generate_split(
    out_root: Path,
    split: str,
    templates: list[tuple[str, float]],
    count: int,
    fonts: list[str],
    seed: int,
) -> dict:
    rng = random.Random(seed)
    split_dir = out_root / split
    img_dir = split_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    names = [t[0] for t in templates]
    weights = [t[1] for t in templates]
    tpl_counts = Counter()

    labels_path = split_dir / "labels.jsonl"
    with labels_path.open("w", encoding="utf-8") as fh:
        for i in range(count):
            tpl = rng.choices(names, weights=weights, k=1)[0]
            fam = rng.choice(fonts)
            im, tbl = _build_and_render_table(rng, tpl, fam)
            rel_img = f"images/{split}_{i + 1:05d}.png"
            im.save(split_dir / rel_img, format="PNG")
            rec = {
                "id": f"{split}_{i + 1:05d}",
                "split": split,
                "template": tpl,
                "font": fam,
                "image": rel_img,
                "width": im.width,
                "height": im.height,
                "table": tbl,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            tpl_counts[tpl] += 1
            if (i + 1) % 250 == 0:
                print(f"  [{split}] {i + 1}/{count} tables rendered...", flush=True)
    return {"count": count, "templates": dict(tpl_counts)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate Qt6/HarfBuzz connected-Arabic borderless+wired tables.")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "v5_tables_hb")
    parser.add_argument("--train-n", type=int, default=1600)
    parser.add_argument("--dev-n", type=int, default=250)
    parser.add_argument("--test-n", type=int, default=350)
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args(argv)

    fcat = discover_arabic_fonts()
    # Pick crisp editorial/scientific/classical fonts well suited to tables
    fonts = [
        f for f in (fcat["editorial"] + fcat["scientific"] + fcat["classical"])
        if any(k in f.lower() for k in ("amiri", "arial", "tahoma", "segoe", "calibri", "dubai", "majalla", "noto", "traditional", "simplified"))
    ] or fcat["all"]
    fonts = sorted(set(fonts))
    print(f"Using {len(fonts)} verified connected-Arabic table fonts: {fonts[:8]}", flush=True)

    train_tpls = [
        ("borderless_rows_crosswalk", 0.25),
        ("borderless_cols_index", 0.25),
        ("pure_borderless", 0.15),
        ("narrow_cells_index", 0.15),
        ("wired_merged_bilingual", 0.20),
    ]
    test_tpls = [
        ("new_borderless_rows_crosswalk", 0.25),
        ("new_borderless_cols_index", 0.25),
        ("new_pure_borderless", 0.15),
        ("new_narrow_cells_index", 0.15),
        ("new_wired_merged_bilingual", 0.20),
    ]

    args.out.mkdir(parents=True, exist_ok=True)
    summary = {
        "renderer": "PySide6/Qt6 HarfBuzz connected Arabic",
        "fonts": fonts,
        "splits": {
            "train": generate_split(args.out, "train", train_tpls, args.train_n, fonts, args.seed),
            "dev_seen": generate_split(args.out, "dev_seen", train_tpls, args.dev_n, fonts, args.seed + 101),
            "test_new": generate_split(args.out, "test_new", test_tpls, args.test_n, fonts, args.seed + 202),
        },
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved HarfBuzz table dataset manifest ->", args.out / "manifest.json", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
