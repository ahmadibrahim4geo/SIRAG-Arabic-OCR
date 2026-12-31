"""Fast Qt6/HarfBuzz Academic APA & Pure-Borderless Table Generator (V6 Stage A3).

Renders each complete table in a single QPainter pass (~10x faster) targeting:
  1. ``apa_three_rule``      : Classic 3-horizontal-rule APA research table (no vertical or internal row rules).
  2. ``apa_multilevel_span`` : Two-row merged-header APA statistical table (group colspans + sub-rules).
  3. ``pure_borderless``     : Zero-line whitespace-aligned multi-column academic & statistical tables.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

from qt_renderer import discover_arabic_fonts, ensure_qt_app

HEADERS_AR = [
    "المتغير المستقل", "المؤشر المكاني", "المتوسط (X̄)", "الانحراف (SD)", "قيمة (t)",
    "قيمة (F)", "مربع كاي (χ²)", "الدلالة (p)", "معامل (β)", "معامل التحديد (R²)",
    "حجم العينة (ن)", "النسبة المئوية", "الفئة العمرية", "المنطقة الجغرافية", "التقدير",
]

VARS_AR = [
    "الكثافة السكانية", "المسافة للمركز", "الغطاء النباتي", "درجة الانحدار", "الارتفاع الرقمي",
    "شبكة الطرق", "التوسع العمراني", "درجة الحرارة", "معدل الأمطار", "الناتج المحلي",
    "مؤشر الوصولية", "استخدامات الأرض", "الخدمات التعليمية", "المراكز الصحية", "جودة الهواء",
]

GROUP_HEADERS = [
    "المجموعة التجريبية", "المجموعة الضابطة", "القياس القبلي", "القياس البعدي",
    "النموذج المكاني (GWR)", "الانحدار الخطي (OLS)",
]

_AR_DIG = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")


def _stat_val(rng: random.Random, col_idx: int) -> tuple[str, bool]:
    use_ar_dig = rng.random() < 0.45
    if col_idx == 0:
        return rng.choice(VARS_AR), True
    kind = rng.choice(["num", "sig", "pm", "pval"])
    if kind == "sig":
        s = f"{rng.uniform(-4.8, 9.5):.2f}" + rng.choice(["*", "**", "***", ""])
    elif kind == "pm":
        s = f"{rng.uniform(1.2, 8.9):.2f} ± {rng.uniform(0.15, 1.8):.2f}"
    elif kind == "pval":
        s = f"{rng.choice([0.001, 0.004, 0.012, 0.038, 0.142, 0.275]):.3f}"
    else:
        s = f"{rng.uniform(0.10, 98.4):.2f}"
    if use_ar_dig and "±" not in s and "*" not in s:
        s = s.translate(_AR_DIG)
        return s, True
    return s, False


def _qimage_to_pil(qimg: QImage) -> Image.Image:
    conv = qimg.convertToFormat(QImage.Format.Format_RGB888)
    w, h = conv.width(), conv.height()
    bpl = conv.bytesPerLine()
    arr = np.frombuffer(conv.constBits(), dtype=np.uint8).reshape((h, bpl))
    rgb = arr[:, : w * 3].reshape((h, w, 3)).copy()
    return Image.fromarray(rgb, mode="RGB")


def _augment(img: Image.Image, rng: random.Random) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32)
    if rng.random() < 0.45:
        tint = rng.choice([(250, 248, 242), (244, 246, 249), (239, 239, 239)])
        arr *= np.array(tint, dtype=np.float32) / 255.0
    if rng.random() < 0.30:
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.3, 0.65))
    if rng.random() < 0.45:
        arr += np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(1.5, 5.0), arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")


def render_one_table(rng: random.Random, template: str, font_ar: str) -> tuple[Image.Image, dict[str, Any]]:
    pad = rng.randint(18, 34)
    base_tpl = template.removeprefix("new_")
    if base_tpl == "apa_multilevel_span":
        cols = rng.choice([5, 7])
        rows = rng.randint(6, 11)
        header_rows = 2
    else:
        cols = rng.randint(3, 6)
        rows = rng.randint(5, 13)
        header_rows = 1

    # RTL layout: rightmost column (col == cols - 1) is the wide Arabic variable label column!
    col_ws = [rng.randint(95, 145) for _ in range(cols)]
    col_ws[-1] = rng.randint(175, 250)
    row_hs = [rng.randint(36, 46) for _ in range(header_rows)] + [rng.randint(30, 40) for _ in range(rows - header_rows)]

    xs = [float(pad)]
    for w in col_ws:
        xs.append(xs[-1] + float(w))
    ys = [float(pad)]
    for h in row_hs:
        ys.append(ys[-1] + float(h))

    W, H = int(xs[-1] + pad), int(ys[-1] + pad)
    qimg = QImage(W, H, QImage.Format.Format_RGB888)
    qimg.fill(QColor(255, 255, 255))
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    occ = [[False] * cols for _ in range(rows)]
    cells: list[dict[str, Any]] = []

    if base_tpl == "apa_multilevel_span":
        # Rightmost col spans 2 header rows; remaining cols paired into colspan=2 group headers
        cells.append({
            "row": 0, "col": cols - 1, "rowspan": 2, "colspan": 1,
            "box": [xs[cols - 1], ys[0], xs[cols], ys[2]],
            "text": "المتغير المستقل", "is_header": True, "rtl": True, "align": "right",
        })
        occ[0][cols - 1] = occ[1][cols - 1] = True
        c = 0
        while c + 1 < cols - 1:
            cells.append({
                "row": 0, "col": c, "rowspan": 1, "colspan": 2,
                "box": [xs[c], ys[0], xs[c + 2], ys[1]],
                "text": rng.choice(GROUP_HEADERS), "is_header": True, "rtl": True, "align": "center",
            })
            occ[0][c] = occ[0][c + 1] = True
            c += 2

    hdr_choices = rng.sample(HEADERS_AR, k=min(len(HEADERS_AR), cols + 2))
    for r in range(rows):
        for c in range(cols):
            if occ[r][c]:
                continue
            occ[r][c] = True
            is_hdr = r < header_rows
            is_label_col = c == cols - 1
            if is_hdr:
                txt = "المتغير" if is_label_col else hdr_choices[c % len(hdr_choices)]
                rtl, align = True, ("right" if is_label_col else "center")
            else:
                txt, rtl = _stat_val(rng, 0 if is_label_col else (cols - 1 - c))
                align = "right" if is_label_col else "center"
            cells.append({
                "row": r, "col": c, "rowspan": 1, "colspan": 1,
                "box": [xs[c], ys[r], xs[c + 1], ys[r + 1]],
                "text": txt, "is_header": is_hdr, "rtl": rtl, "align": align,
            })

    # Optional subtle zebra tint on 30% of pure_borderless tables
    if base_tpl == "pure_borderless" and rng.random() < 0.30:
        for r in range(header_rows, rows, 2):
            painter.fillRect(QRectF(xs[0], ys[r], xs[-1] - xs[0], ys[r + 1] - ys[r]), QColor(246, 248, 251))

    # Draw APA rules (zero vertical lines!)
    if base_tpl in ("apa_three_rule", "apa_multilevel_span"):
        lw_outer = rng.choice([1.8, 2.3])
        painter.setPen(QPen(QColor(22, 22, 26), lw_outer))
        painter.drawLine(QPointF(xs[0], ys[0]), QPointF(xs[-1], ys[0]))
        painter.drawLine(QPointF(xs[0], ys[-1]), QPointF(xs[-1], ys[-1]))
        painter.setPen(QPen(QColor(30, 30, 35), 1.3))
        painter.drawLine(QPointF(xs[0], ys[header_rows]), QPointF(xs[-1], ys[header_rows]))
        if base_tpl == "apa_multilevel_span":
            for cell in cells:
                if cell["row"] == 0 and cell["colspan"] == 2:
                    bx0, _, bx1, by1 = cell["box"]
                    painter.drawLine(QPointF(bx0 + 6, by1), QPointF(bx1 - 6, by1))

    # Draw cell text
    for cell in cells:
        x0, y0, x1, y1 = cell["box"]
        pt = int(round(min(13.0, max(9.0, (y1 - y0) * 0.33))))
        font = QFont(font_ar if cell["rtl"] else "Times New Roman", pt)
        font.setBold(bool(cell["is_header"]))
        painter.setFont(font)
        painter.setPen(QColor(18, 20, 24))
        h_flag = (
            Qt.AlignmentFlag.AlignRight
            if cell["align"] == "right"
            else (Qt.AlignmentFlag.AlignLeft if cell["align"] == "left" else Qt.AlignmentFlag.AlignHCenter)
        )
        painter.drawText(QRectF(x0 + 5, y0 + 2, x1 - x0 - 10, y1 - y0 - 4), h_flag | Qt.AlignmentFlag.AlignVCenter, cell["text"])

    painter.end()
    im = _augment(_qimage_to_pil(qimg), rng)
    gt_cells = [
        {
            "row": c["row"], "col": c["col"], "rowspan": c["rowspan"], "colspan": c["colspan"],
            "box": [round(v, 2) for v in c["box"]], "text": c["text"],
            "direction": "rtl" if c["rtl"] else "ltr",
        }
        for c in cells
    ]
    tbl = {
        "rows": rows, "cols": cols, "direction": "rtl", "header_rows": header_rows,
        "borderless": True, "bbox": [round(xs[0], 2), round(ys[0], 2), round(xs[-1], 2), round(ys[-1], 2)],
        "cells": gt_cells,
    }
    return im, tbl


def gen_split(out_root: Path, split: str, tpls: list[tuple[str, float]], n: int, fonts: list[str], seed: int) -> dict:
    rng = random.Random(seed)
    sdir = out_root / split
    (sdir / "images").mkdir(parents=True, exist_ok=True)
    names = [t[0] for t in tpls]
    weights = [t[1] for t in tpls]
    cnt = Counter()
    with (sdir / "labels.jsonl").open("w", encoding="utf-8") as fh:
        for i in range(n):
            tpl = rng.choices(names, weights=weights, k=1)[0]
            fam = rng.choice(fonts)
            im, tbl = render_one_table(rng, tpl, fam)
            rel = f"images/{split}_{i + 1:05d}.png"
            im.save(sdir / rel, format="PNG")
            fh.write(json.dumps({
                "id": f"acad_{split}_{i + 1:05d}", "split": split, "template": tpl,
                "font": fam, "image": rel, "width": im.width, "height": im.height, "table": tbl,
            }, ensure_ascii=False) + "\n")
            cnt[tpl] += 1
    return {"count": n, "templates": dict(cnt)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v6_tables_academic")
    ap.add_argument("--train-n", type=int, default=1200)
    ap.add_argument("--dev-n", type=int, default=180)
    ap.add_argument("--test-n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    ensure_qt_app()
    fcat = discover_arabic_fonts()
    fonts = sorted(set(fcat.get("all") or []))[:12]
    train_tpls = [("apa_three_rule", 0.40), ("apa_multilevel_span", 0.20), ("pure_borderless", 0.40)]
    test_tpls = [("new_apa_three_rule", 0.40), ("new_apa_multilevel_span", 0.20), ("new_pure_borderless", 0.40)]

    summary = {
        "train": gen_split(args.out, "train", train_tpls, args.train_n, fonts, args.seed),
        "dev_seen": gen_split(args.out, "dev_seen", train_tpls, args.dev_n, fonts, args.seed + 111),
        "test_new": gen_split(args.out, "test_new", test_tpls, args.test_n, fonts, args.seed + 222),
    }
    (args.out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Generated v6_tables_academic:", json.dumps(summary, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
