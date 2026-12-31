"""Build the V4 A32 synthetic table corpus (raster tables + exact canonical GT).

The corpus is generated deterministically with Pillow + the Amiri TTF.  Arabic glyphs are drawn
as isolated letter forms by explicit per-glyph advances (the same typography convention as the
P04 vector benchmark): this is a *structural* table corpus, not a shaping benchmark.  Every
sample carries exact canonical cell coordinates, row/column spans, direction, shading and the
text-line boxes that were drawn, so structure training/evaluation and object-to-cell matching
never depend on OCR.

Splits are template-disjoint:
* ``train``      -- 5,200 tables from 18 training templates (A32 target >= 5,000);
* ``dev_seen``   -- 400 tables from the same templates (different seed, model selection only);
* ``test_new``   -- 500 tables from 14 templates never present in train/dev (A32 new-template test).

A32 still requires 300-500 real licensed human-labelled tables which are NOT available locally;
this corpus is synthetic-only and the manifest records that limitation explicitly.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[0]
P04 = ROOT / "runs" / "v4" / "p04"
if str(P04) not in sys.path:
    sys.path.insert(0, str(P04))

from bench_pdf import AmiriFont, layout_text  # noqa: E402

FONT_PATH = Path("C:/Windows/Fonts/Amiri-Regular.ttf")
_FONT = AmiriFont()

LIGHT_BGS = [(255, 255, 255), (252, 251, 247), (248, 248, 246), (245, 247, 250)]
HEADER_SHADES = [
    (0.84, 0.87, 0.90),
    (0.80, 0.84, 0.88),
    (0.88, 0.86, 0.80),
    (0.85, 0.90, 0.85),
    (0.90, 0.84, 0.86),
]
DARK_SHADES = [(0.12, 0.22, 0.36), (0.20, 0.28, 0.22), (0.30, 0.16, 0.18), (0.16, 0.16, 0.22)]
BAND_SHADES = [(0.93, 0.93, 0.93), (0.95, 0.94, 0.90), (0.90, 0.94, 0.97)]

AR_HEADERS = [
    "البيان", "القيمة", "الوحدة", "الملاحظة", "العنصر", "العدد", "المجموع", "المجال",
    "الحالة", "التاريخ", "الاسم", "التوقيع", "الوصف", "الكمية", "السعر", "الرمز",
    "النسبة", "المعدل", "المرجع", "الفترة", "الشهر", "السنة", "الجودة", "الدقة",
    "السرعة", "الطول", "الوزن", "الدرجة", "النتيجة", "المؤشر", "ملاحظات", "تقديري",
    "فعلي", "مطابق", "مرتفع", "منخفض", "ثابت", "كاف", "غير متوفر", "إجمالي", "صافي",
]
AR_WORDS = [
    "المبيعات", "المشتريات", "الرواتب", "التشغيل", "الحرارة", "المسافة", "الضغط",
    "الرطوبة", "الاحتياطي", "النمو", "التضخم", "التغطية", "الاستقرار", "الطاقة",
    "المياه", "الإنتاج", "الاستهلاك", "المخزون", "الطلبات", "الشحن", "المورد",
    "العميل", "المشروع", "المرحلة", "الخطة", "التنفيذ", "المتابعة", "المراجعة",
    "يناير", "فبراير", "مارس", "أبريل", "مايو", "يونيو", "يوليو", "أغسطس",
]
EN_HEADERS = [
    "Item", "Code", "Value", "Unit", "Total", "Count", "Price", "Range", "Status",
    "Date", "Name", "Note", "Min", "Max", "Mean", "Score", "Region", "Q1", "Q2", "Q3",
    "Q4", "Alpha", "Beta", "North", "South", "Reference", "Class", "Latency", "Loss",
    "Rate", "Voltage", "Current", "Power", "Field", "Jan", "Feb", "Mar", "Apr",
]
EN_WORDS = [
    "Pens", "Files", "Paper", "Ink", "Folder", "Widget", "Gadget", "Cable", "Sensor",
    "Module", "Engine", "Node", "Link", "Matrix", "Vector", "Raster", "Signal", "Noise",
    "Error", "Drift", "Offset", "Gain", "Ratio", "Index", "Level", "Phase", "Batch",
]
UNITS = ["m", "km", "kg", "g", "ms", "s", "dB", "Hz", "V", "A", "W", "m/s", "°C", "%", "kPa"]


def _fmt_ar_mix(rng: random.Random) -> str:
    return rng.choice([
        f"جودة Band {rng.randint(1, 9)}",
        f"دقة {rng.choice([95.5, 98.5, 99.2, 97.0])}%",
        f"EPSG:{rng.choice([32636, 3857, 4326, 32638])}",
        f"سرعة {rng.randint(5, 40)} m/s",
        f"درجة {rng.randint(-5, 45)} °C",
        f"{rng.randint(1400, 1450)} هـ",
    ])


def _value(rng: random.Random, kind: str = "any") -> str:
    if kind == "int":
        return str(rng.randint(0, 9999))
    if kind == "neg":
        return str(rng.choice([-1, 1]) * round(rng.uniform(0.5, 99.5), rng.choice([1, 2])))
    if kind == "pct":
        return f"{rng.uniform(0.1, 99.9):.1f}%"
    if kind == "range":
        a = round(rng.uniform(0.1, 9.9), 2)
        b = round(a + rng.uniform(0.01, 0.9), 2)
        return f"{a}–{b}"
    if kind == "date":
        return rng.choice([
            f"202{rng.randint(0, 5)}/{rng.randint(1, 12):02d}/{rng.randint(1, 28):02d}",
            f"{rng.randint(1, 28)} {rng.choice(['مارس', 'مايو', 'يونيو', 'سبتمبر'])} 202{rng.randint(0, 5)}",
        ])
    if kind == "ar_digits":
        digits = "٠١٢٣٤٥٦٧٨٩"
        return "".join(rng.choice(digits) for _ in range(rng.randint(2, 4)))
    if kind == "unit":
        return f"{rng.randint(1, 500)} {rng.choice(UNITS)}"
    if kind == "code":
        return f"{rng.choice('ABCDEFGH')}-{rng.randint(1, 99)}"
    if kind == "sci":
        return f"{rng.choice([1.2, 2.5, 4.8, 9.1])}e-{rng.randint(1, 6)}"
    choices = [
        lambda: str(rng.randint(0, 999)),
        lambda: f"{rng.uniform(0, 999):.2f}",
        lambda: str(rng.choice([-1, 1]) * round(rng.uniform(0.1, 50), 1)),
        lambda: f"{rng.uniform(0.1, 99.9):.1f}%",
    ]
    return rng.choice(choices)()


def _text_for(rng: random.Random, lang: str, *, allow_empty: bool = True) -> str:
    if allow_empty and rng.random() < 0.16:
        return ""
    if lang == "ar":
        r = rng.random()
        if r < 0.38:
            return rng.choice(AR_HEADERS + AR_WORDS)
        if r < 0.68:
            return _value(rng)
        if r < 0.80:
            return _fmt_ar_mix(rng)
        if r < 0.90:
            return f"{rng.choice(AR_WORDS)} {rng.choice(AR_HEADERS)}"
        return f"{rng.randint(1, 500)} {rng.choice(UNITS)}"
    if lang == "en":
        r = rng.random()
        if r < 0.40:
            return rng.choice(EN_HEADERS + EN_WORDS)
        if r < 0.72:
            return _value(rng)
        if r < 0.86:
            return f"{rng.choice(EN_WORDS)} {rng.choice(EN_HEADERS)}"
        return f"{rng.randint(1, 500)} {rng.choice(UNITS)}"
    if lang == "numeric":
        return _value(rng, rng.choice(["int", "neg", "pct", "range", "date", "ar_digits", "unit", "code", "sci"]))
    if lang == "ar_num":
        return rng.choice([_value(rng, "ar_digits"), _value(rng, "neg"), _value(rng, "pct"), _value(rng, "range")])
    return rng.choice(AR_HEADERS + EN_HEADERS)


def _make_cells(
    rng: random.Random,
    rows: int,
    cols: int,
    *,
    lang: str,
    header_rows: int = 0,
    empty_rate: float = 0.15,
    header_shade: bool = True,
    band_shade: bool = False,
    dark_header: bool = False,
    max_rs: int = 1,
    max_cs: int = 1,
    span_prob: float = 0.0,
    explicit: list[dict[str, Any]] | None = None,
    vertical_header: bool = False,
) -> list[dict[str, Any]]:
    if explicit is not None:
        base = [dict(c) for c in explicit]
        owner = _occupancy(rows, cols, base)
        for r in range(rows):
            for c in range(cols):
                if owner[r][c] == -1:
                    base.append({"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": ""})
        return sorted(base, key=lambda c: (c["row"], c["col"]))

    owner = [[-1] * cols for _ in range(rows)]
    cells: list[dict[str, Any]] = []
    for r in range(rows):
        for c in range(cols):
            if owner[r][c] != -1:
                continue
            rs = 1
            cs = 1
            if rng.random() < span_prob:
                cs = rng.randint(1, min(max_cs, cols - c))
                rs = rng.randint(1, min(max_rs, rows - r))
                if not _area_free(owner, r, c, rs, cs):
                    rs, cs = 1, 1
                elif rs * cs < 2:
                    rs, cs = 1, 1
            idx = len(cells)
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    owner[rr][cc] = idx
            is_header = r < header_rows
            cell: dict[str, Any] = {"row": r, "col": c, "rowspan": rs, "colspan": cs}
            if is_header:
                cell["is_header"] = True
                if rng.random() < 0.25 and not vertical_header:
                    cell["text"] = rng.choice(AR_HEADERS if lang != "en" else EN_HEADERS)
                elif rng.random() < 0.20 and vertical_header:
                    cell["text"] = rng.choice(AR_HEADERS if lang != "en" else EN_HEADERS)
                else:
                    cell["text"] = _text_for(rng, lang, allow_empty=False)
            else:
                if rng.random() < empty_rate:
                    cell["text"] = ""
                else:
                    cell["text"] = _text_for(rng, lang)
            if is_header and header_shade:
                cell["shading"] = list(rng.choice(DARK_SHADES if dark_header else HEADER_SHADES))
            elif band_shade and r % 2 == 1:
                cell["shading"] = list(rng.choice(BAND_SHADES))
            cells.append(cell)
    return cells


def _area_free(owner: list[list[int]], r: int, c: int, rs: int, cs: int) -> bool:
    for rr in range(r, r + rs):
        for cc in range(c, c + cs):
            if owner[rr][cc] != -1:
                return False
    return True


def _occupancy(rows: int, cols: int, cells: list[dict[str, Any]]) -> list[list[int]]:
    """Owner map for partially built templates (-1 = free slot, overlap raises)."""
    owner = [[-1] * cols for _ in range(rows)]
    for idx, cell in enumerate(cells):
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        if r0 < 0 or c0 < 0 or r0 + rs > rows or c0 + cs > cols:
            raise ValueError(f"cell out of bounds {cell}")
        for rr in range(r0, r0 + rs):
            for cc in range(c0, c0 + cs):
                if owner[rr][cc] != -1:
                    raise ValueError(f"overlapping cell {cell}")
                owner[rr][cc] = idx
    return owner


def _owner_grid(rows: int, cols: int, cells: list[dict[str, Any]]) -> list[list[int]]:
    owner = [[-1] * cols for _ in range(rows)]
    for idx, cell in enumerate(cells):
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        if r0 < 0 or c0 < 0 or r0 + rs > rows or c0 + cs > cols:
            raise ValueError(f"cell out of bounds {cell}")
        for rr in range(r0, r0 + rs):
            for cc in range(c0, c0 + cs):
                if owner[rr][cc] != -1:
                    raise ValueError(f"overlapping cell {cell}")
                owner[rr][cc] = idx
    for r in range(rows):
        for c in range(cols):
            if owner[r][c] == -1:
                raise ValueError(f"gap at {r},{c}")
    return owner


def _widths(rng: random.Random, cols: int, total: float, narrow: bool = False) -> list[float]:
    base = total / cols
    if narrow:
        return [round(base * rng.uniform(0.82, 1.18), 1) for _ in range(cols)]
    raw = [rng.uniform(0.55, 1.55) for _ in range(cols)]
    s = sum(raw)
    return [round(total * w / s, 1) for w in raw]


def _heights(rng: random.Random, rows: int, base: float = 34.0, tall_prob: float = 0.15) -> list[float]:
    return [round(base * (rng.uniform(1.9, 2.6) if rng.random() < tall_prob else rng.uniform(0.85, 1.15)), 1) for _ in range(rows)]


def _canonicalize_grid(
    rows: int,
    cols: int,
    widths: list[float],
    heights: list[float],
    cells: list[dict[str, Any]],
    header_rows: int,
) -> tuple[int, int, list[float], list[float], list[dict[str, Any]], int]:
    """Remove phantom grid lines that no cell edge touches (all cells span across them).

    Such a line is invisible by construction and would make the GT grid unrecoverable; the
    canonical table merges the adjacent slot interval and shrinks the spanning cells.
    """
    def used_lines(n_lines_end: int, axis: str) -> tuple[list[bool], list[int]]:
        used = [False] * (n_lines_end + 1)
        used[0] = used[n_lines_end] = True
        for c in cells:
            a = int(c["row" if axis == "row" else "col"])
            span = int(c.get("rowspan" if axis == "row" else "colspan", 1))
            used[a] = True
            used[a + span] = True
        lines = [i for i, u in enumerate(used) if u]
        return used, lines

    row_used, row_lines = used_lines(rows, "row")
    col_used, col_lines = used_lines(cols, "col")
    if len(row_lines) == rows + 1 and len(col_lines) == cols + 1:
        return rows, cols, widths, heights, cells, header_rows
    row_map = {old: new for new, old in enumerate(row_lines)}
    col_map = {old: new for new, old in enumerate(col_lines)}

    def compress(values: list[float], lines: list[int]) -> list[float]:
        out = []
        for a, b in zip(lines, lines[1:]):
            out.append(round(sum(float(values[i]) for i in range(a, b)), 1))
        return out

    new_widths = compress(widths, col_lines)
    new_heights = compress(heights, row_lines)
    new_cells: list[dict[str, Any]] = []
    for cell in cells:
        c2 = dict(cell)
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        r0n, c0n = row_map[r0], col_map[c0]
        c2["row"], c2["col"] = r0n, c0n
        c2["rowspan"] = row_map[r0 + rs] - r0n
        c2["colspan"] = col_map[c0 + cs] - c0n
        new_cells.append(c2)
    new_rows, new_cols = len(row_lines) - 1, len(col_lines) - 1
    new_header = min(
        header_rows,
        sum(1 for i in range(1, header_rows + 1) if row_used[i]) if header_rows > 0 else 0,
    )
    return new_rows, new_cols, new_widths, new_heights, new_cells, new_header


def _table(
    rng: random.Random,
    rows: int,
    cols: int,
    *,
    direction: str = "rtl",
    lang: str | None = None,
    total_w: float = 420.0,
    header_rows: int = 1,
    kind: str = "data",
    borderless: bool = False,
    name: str = "",
    **kw: Any,
) -> dict[str, Any]:
    if lang is None:
        lang = "ar" if direction == "rtl" else "en"
    font_size = kw.pop("font_size", rng.uniform(12.5, 16.0))
    widths = kw.pop("col_widths", None) or _widths(rng, cols, total_w, narrow=kw.pop("narrow", False))
    heights = kw.pop("row_heights", None) or _heights(rng, rows, kw.pop("row_h", 34.0))
    cells = kw.pop("cells", None)
    if cells is None:
        cells = _make_cells(rng, rows, cols, lang=lang, header_rows=header_rows, **kw)
    rows, cols, widths, heights, cells, header_rows = _canonicalize_grid(
        rows, cols, list(widths), list(heights), cells, header_rows
    )
    spec = {
        "rows": rows,
        "cols": cols,
        "col_widths": widths,
        "row_heights": heights,
        "cells": cells,
        "direction": direction,
        "header_rows": header_rows,
        "kind": kind,
        "borderless": borderless,
        "name": name,
        "font_size": font_size,
        "border_width": rng.choice([1, 1, 2]),
        "border_color": rng.choice([(20, 20, 20), (45, 45, 45), (30, 40, 55)]),
    }
    return spec


# --------------------------------------------------------------------------- training templates
def tpl_basic(rng: random.Random, direction: str) -> list[dict[str, Any]]:
    rows, cols = rng.randint(2, 6), rng.randint(2, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, span_prob=0.10, max_rs=2, max_cs=2)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_merged_title(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "rtl", "ltr"])
    cols = rng.randint(3, 5)
    rows = rng.randint(4, 6)
    cells = [
        {"row": 0, "col": 0, "rowspan": 1, "colspan": cols, "text": rng.choice(["تقرير المبيعات السنوي", "بيان المصروفات", "Annual Report", "جدول النتائج"]), "shading": list(rng.choice(DARK_SHADES if rng.random() < 0.2 else HEADER_SHADES)), "is_header": True}
    ]
    header_texts = rng.sample(AR_HEADERS if direction == "rtl" else EN_HEADERS, cols)
    for c in range(cols):
        cells.append({"row": 1, "col": c, "rowspan": 1, "colspan": 1, "text": header_texts[c], "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    rest = _make_cells(rng, rows - 2, cols, lang="ar" if direction == "rtl" else "en", header_rows=0, span_prob=0.12, max_rs=2, max_cs=2)
    for cell in rest:
        cell = dict(cell)
        cell["row"] += 2
        cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=2, cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_variable_widths(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(4, 7), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, empty_rate=0.10, span_prob=0.08, max_rs=2, max_cs=2)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_empty_cells(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, empty_rate=0.45)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_blank_form(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(2, 5), rng.randint(2, 4)
    cells = [{"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": ""} for r in range(rows) for c in range(cols)]
    spec = _table(rng, rows, cols, direction=direction, header_rows=0, kind="form", cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_numbers_units(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), rng.randint(3, 4)
    spec = _table(rng, rows, cols, direction=direction, lang="numeric", header_rows=1, empty_rate=0.08)
    for cell in spec["cells"]:
        if int(cell["row"]) >= 1 and rng.random() < 0.35:
            cell["text"] = f"{_value(rng, rng.choice(['neg', 'range', 'pct']))} {rng.choice(UNITS)}"
    return [{"tables": [spec], "context": "single_table"}]


def tpl_ltr_header_merge(rng: random.Random) -> list[dict[str, Any]]:
    cols = rng.randint(3, 5)
    rows = rng.randint(4, 6)
    cells: list[dict[str, Any]] = []
    # first header row: a rowspan cell + colspans covering the rest
    cells.append({"row": 0, "col": 0, "rowspan": 1 if rng.random() < 0.5 else 2, "colspan": 1, "text": rng.choice(EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    c = 1
    while c < cols:
        span = rng.randint(1, min(3, cols - c))
        cells.append({"row": 0, "col": c, "rowspan": 1, "colspan": span, "text": rng.choice(EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
        if span > 1:
            for k in range(span):
                if cells[-1]["rowspan"] == 1:
                    cells.append({"row": 1, "col": c + k, "rowspan": 1, "colspan": 1, "text": rng.choice(EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
        c += span
    # row 1 leftovers (except col 0 if rowspan=2)
    owner = _occupancy(rows, cols, cells)
    for cc in range(cols):
        if owner[1][cc] == -1:
            cells.append({"row": 1, "col": cc, "rowspan": 1, "colspan": 1, "text": rng.choice(EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    rest = _make_cells(rng, rows - 2, cols, lang="en", header_rows=0, empty_rate=0.12, span_prob=0.10, max_rs=2, max_cs=2)
    for cell in rest:
        cell = dict(cell)
        cell["row"] += 2
        cells.append(cell)
    spec = _table(rng, rows, cols, direction="ltr", header_rows=2, cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_labelled_form(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), 4
    cells = []
    labels = rng.sample(AR_HEADERS if direction == "rtl" else EN_HEADERS, rows * 2)
    for r in range(rows):
        for c in range(cols):
            if c in (0, 2):
                text = labels[r * 2 + (0 if c == 0 else 1)]
            else:
                text = "" if rng.random() < 0.75 else _text_for(rng, "ar" if direction == "rtl" else "en")
            cell = {"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": text}
            if r == 0 and rng.random() < 0.5:
                cell["shading"] = list(rng.choice(HEADER_SHADES))
                cell["is_header"] = True
            cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=0, kind="form", cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_sparse(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(4, 7), rng.randint(3, 4)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, empty_rate=0.62)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_shaded_bands(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 7), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, band_shade=True)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_wide_numeric(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 5), rng.randint(5, 7)
    spec = _table(rng, rows, cols, direction=direction, lang="numeric", header_rows=1, narrow=True, total_w=500.0)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_tall_portrait(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(8, 12), rng.randint(2, 4)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, row_h=28.0, font_size=rng.uniform(11.0, 13.5), empty_rate=0.10)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_single_row(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    cols = rng.randint(3, 6)
    spec = _table(rng, 1, cols, direction=direction, header_rows=0, kind="single_row", empty_rate=0.0)
    if rng.random() < 0.35:
        sh = list(rng.choice(DARK_SHADES))
        for cell in spec["cells"]:
            cell["shading"] = sh
            cell["is_header"] = True
    return [{"tables": [spec], "context": "single_table"}]


def tpl_two_table_page(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    t1 = _table(rng, rng.randint(2, 4), rng.randint(2, 4), direction=direction, header_rows=1, name="first")
    t2 = _table(rng, rng.randint(2, 4), rng.randint(2, 4), direction=rng.choice(["rtl", "ltr"]), header_rows=1, name="second")
    return [{"tables": [t1, t2], "context": "two_tables_page", "layout": "stacked"}]


def tpl_frame_and_table(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    spec = _table(rng, rng.randint(3, 6), rng.randint(2, 4), direction=direction, header_rows=1)
    return [{"tables": [spec], "context": "frame_and_table", "layout": "frame"}]


def tpl_borderless(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(2, 5), rng.randint(2, 4)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, borderless=True, band_shade=False)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_few_spans(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, span_prob=0.42, max_rs=3, max_cs=3, empty_rate=0.12)
    return [{"tables": [spec], "context": "single_table"}]


# --------------------------------------------------------------------------- held-out new templates
def tpl_new_multilevel(rng: random.Random, direction: str) -> list[dict[str, Any]]:
    cols = rng.randint(4, 6)
    rows = rng.randint(5, 7)
    header_rows = rng.choice([2, 3])
    cells: list[dict[str, Any]] = []
    # level 1: rowspan cells at the sides + colspans in the middle
    cells.append({"row": 0, "col": 0, "rowspan": header_rows, "colspan": 1, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    cells.append({"row": 0, "col": cols - 1, "rowspan": header_rows, "colspan": 1, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    mid = cols - 2
    c = 1
    while c < cols - 1:
        span = rng.randint(1, min(2, cols - 1 - c))
        cells.append({"row": 0, "col": c, "rowspan": 1, "colspan": span, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
        c += span
    owner = _occupancy(rows, cols, cells)
    for r in range(1, header_rows):
        c = 1
        while c < cols - 1:
            if owner[r][c] == -1:
                span = 1
                if r == header_rows - 1 and rng.random() < 0.35 and c + 1 < cols - 1 and owner[r][c + 1] == -1:
                    span = 2
                cells.append({"row": r, "col": c, "rowspan": 1, "colspan": span, "text": _text_for(rng, "ar" if direction == "rtl" else "en", allow_empty=False), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
                for k in range(span):
                    owner[r][c + k] = len(cells) - 1
            c += 1
    data = _make_cells(rng, rows - header_rows, cols, lang="ar" if direction == "rtl" else "en", header_rows=0, empty_rate=0.15, span_prob=0.25, max_rs=2, max_cs=2)
    for cell in data:
        cell = dict(cell)
        cell["row"] += header_rows
        cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=header_rows, cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_corner_form(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows = rng.randint(4, 6)
    cols = rng.randint(4, 5)
    cells = [
        {"row": 0, "col": 0, "rowspan": 2, "colspan": 2, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True},
        {"row": 0, "col": 2, "rowspan": 1, "colspan": cols - 2, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True},
    ]
    owner = _occupancy(rows, cols, cells)
    for c in range(2, cols):
        if owner[1][c] == -1:
            cells.append({"row": 1, "col": c, "rowspan": 1, "colspan": 1, "text": _text_for(rng, "ar" if direction == "rtl" else "en", allow_empty=False), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    rest = _make_cells(rng, rows - 2, cols, lang="ar" if direction == "rtl" else "en", header_rows=0, empty_rate=0.40, span_prob=0.2, max_rs=2, max_cs=2)
    for cell in rest:
        cell = dict(cell)
        cell["row"] += 2
        cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=2, kind="form", cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_mixed_direction(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, empty_rate=0.08, span_prob=0.15, max_rs=2, max_cs=2)
    for cell in spec["cells"]:
        if int(cell["row"]) < int(spec["header_rows"]):
            continue
        mode = rng.random()
        if mode < 0.25:
            cell["text"] = _fmt_ar_mix(rng)
        elif mode < 0.5:
            cell["text"] = rng.choice(EN_HEADERS + EN_WORDS)
        elif mode < 0.75:
            cell["text"] = _value(rng, rng.choice(["neg", "range", "pct", "unit", "date"]))
        else:
            cell["text"] = rng.choice(AR_WORDS)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_train_book_columns_wide(rng: random.Random) -> list[dict[str, Any]]:
    """Training template: wide table spanning both prose columns of a two-column page."""
    direction = rng.choice(["rtl", "rtl", "ltr"])
    cols = rng.randint(4, 6)
    rows = rng.randint(3, 6)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, total_w=470.0, empty_rate=0.10)
    return [{"tables": [spec], "context": "multi_column_book", "layout": "book_columns", "table_span": "both"}]


def tpl_new_multi_column_book(rng: random.Random) -> list[dict[str, Any]]:
    """Held-out template: narrow table inside ONE column of a two-column book page."""
    direction = rng.choice(["rtl", "rtl", "ltr"])
    cols = rng.randint(2, 3)
    rows = rng.randint(3, 6)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, total_w=235.0, narrow=True, empty_rate=0.12)
    return [{"tables": [spec], "context": "multi_column_book", "layout": "book_columns", "table_span": "one_column"}]


def tpl_new_vertical_headers(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    cols = rng.randint(3, 6)
    rows = rng.randint(4, 7)
    cells = []
    for c in range(cols):
        text = rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS)
        cells.append({"row": 0, "col": c, "rowspan": 1, "colspan": 1, "text": text, "shading": list(rng.choice(HEADER_SHADES)), "is_header": True, "vertical": True})
    rest = _make_cells(rng, rows - 1, cols, lang="ar" if direction == "rtl" else "en", header_rows=0, empty_rate=0.12, span_prob=0.10, max_rs=2, max_cs=2)
    for cell in rest:
        cell = dict(cell)
        cell["row"] += 1
        cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, cells=cells, row_h=38.0)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_numeric_hard(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(3, 6), rng.randint(3, 5)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, lang="numeric", empty_rate=0.05)
    for cell in spec["cells"]:
        if int(cell["row"]) >= int(spec["header_rows"]) and rng.random() < 0.6:
            cell["text"] = rng.choice([
                f"{round(-rng.uniform(0.01, 99.9), 2)}",
                f"{round(rng.uniform(0.01, 9.99), 2)}–{round(rng.uniform(10.0, 19.9), 2)}",
                f"{round(rng.uniform(0.1, 99.9), 1)} %",
                _value(rng, "ar_digits"),
                f"{_value(rng, 'code')} / {rng.choice(UNITS)}",
                f"{rng.randint(1, 9)}e-{rng.randint(2, 8)}",
            ])
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_dense_form_grid(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(5, 8), rng.randint(4, 6)
    cells = []
    label_pool = AR_HEADERS if direction == "rtl" else EN_HEADERS
    labels = [rng.choice(label_pool) for _ in range(rows * cols)]
    for r in range(rows):
        for c in range(cols):
            if r == 0:
                cell = {"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": labels[c], "shading": list(rng.choice(HEADER_SHADES)), "is_header": True}
            else:
                text = "" if rng.random() < 0.55 else (labels[r * cols + c] if rng.random() < 0.5 else _value(rng))
                cell = {"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": text}
            cells.append(cell)
    # one section span in the middle rows occasionally
    if rows >= 4 and rng.random() < 0.5:
        rr = rng.randint(2, rows - 2)
        cells = [c for c in cells if not (c["row"] == rr)]
        cells.append({"row": rr, "col": 0, "rowspan": 1, "colspan": cols, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(BAND_SHADES))})
        owner = _occupancy(rows, cols, cells)
        for c in range(cols):
            if owner[rr][c] == -1:
                pass
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, kind="form", cells=cells, row_h=30.0)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_arabic_indic(rng: random.Random) -> list[dict[str, Any]]:
    cols, rows = rng.randint(3, 5), rng.randint(3, 6)
    spec = _table(rng, rows, cols, direction="rtl", header_rows=1, lang="ar", empty_rate=0.08)
    for cell in spec["cells"]:
        if int(cell["row"]) >= 1:
            cell["text"] = rng.choice([
                _value(rng, "ar_digits"),
                f"{_value(rng, 'ar_digits')} {rng.choice(UNITS)}",
                f"{rng.choice(AR_WORDS)} {_value(rng, 'ar_digits')}",
                f"{_value(rng, 'ar_digits')}–{_value(rng, 'ar_digits')}",
            ])
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_borderless(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(2, 5), rng.randint(2, 4)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, borderless=True, empty_rate=0.12)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_bottom_span(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    cols, rows = rng.randint(4, 6), rng.randint(4, 6)
    cells = []
    hdr_texts = rng.sample(AR_HEADERS if direction == "rtl" else EN_HEADERS, cols)
    for c in range(cols):
        cells.append({"row": 0, "col": c, "rowspan": 1, "colspan": 1, "text": hdr_texts[c], "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    rest = _make_cells(rng, rows - 2, cols, lang="ar" if direction == "rtl" else "en", header_rows=0, empty_rate=0.10, span_prob=0.15, max_rs=2, max_cs=2)
    for cell in rest:
        cell = dict(cell)
        cell["row"] += 1
        cells.append(cell)
    # bottom row: 2-3 colspan cells
    c = 0
    bottom = rows - 1
    while c < cols:
        span = min(cols - c, rng.choice([1, 2, 3]))
        cells.append({"row": bottom, "col": c, "rowspan": 1, "colspan": span, "text": _text_for(rng, "ar" if direction == "rtl" else "en"), "shading": list(rng.choice(BAND_SHADES))})
        c += span
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, cells=cells)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_dark_single_row(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    cols = rng.randint(3, 6)
    spec = _table(rng, 1, cols, direction=direction, header_rows=0, kind="single_row", empty_rate=0.0)
    sh = list(rng.choice(DARK_SHADES))
    for cell in spec["cells"]:
        cell["shading"] = sh
        cell["is_header"] = True
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_partial(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(4, 7), rng.randint(3, 5)
    cells = []
    for r in range(rows):
        for c in range(cols):
            text = "" if rng.random() < 0.45 else _text_for(rng, "ar" if direction == "rtl" else "en")
            cell = {"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": text}
            if r == 0 and rng.random() < 0.6:
                cell["is_header"] = True
                cell["shading"] = list(rng.choice(HEADER_SHADES))
            cells.append(cell)
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, kind="partial", cells=cells, empty_rate=0.45)
    return [{"tables": [spec], "context": "single_table"}]


def tpl_new_matrix_spans(rng: random.Random) -> list[dict[str, Any]]:
    direction = rng.choice(["rtl", "ltr"])
    rows, cols = rng.randint(5, 8), rng.randint(4, 6)
    cells = []
    # left column vertical groups (rowspans)
    r = 0
    while r < rows - 1:
        span = min(rows - 1 - r, rng.randint(1, 2))
        cells.append({"row": r, "col": 0, "rowspan": span, "colspan": 1, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)) if r == 0 else None})
        if cells[-1].get("shading") is None:
            cells[-1].pop("shading")
        r += span
    owner = _occupancy(rows, cols, cells)
    # header row across remaining columns
    for c in range(1, cols):
        if owner[0][c] == -1:
            cells.append({"row": 0, "col": c, "rowspan": 1, "colspan": 1, "text": rng.choice(AR_HEADERS if direction == "rtl" else EN_HEADERS), "shading": list(rng.choice(HEADER_SHADES)), "is_header": True})
    owner = _occupancy(rows, cols, cells)
    for r in range(1, rows):
        for c in range(1, cols):
            if owner[r][c] == -1:
                cell = {"row": r, "col": c, "rowspan": 1, "colspan": 1, "text": "" if rng.random() < 0.12 else _text_for(rng, "ar" if direction == "rtl" else "en")}
                if r % 2 == 0:
                    cell["shading"] = list(rng.choice(BAND_SHADES))
                cells.append(cell)
                owner[r][c] = len(cells) - 1
    if owner[rows - 1][0] == -1:
        cells.append({"row": rows - 1, "col": 0, "rowspan": 1, "colspan": 1, "text": _text_for(rng, "ar" if direction == "rtl" else "en")})
    spec = _table(rng, rows, cols, direction=direction, header_rows=1, cells=cells, row_h=30.0)
    return [{"tables": [spec], "context": "single_table"}]


TRAIN_TEMPLATES: dict[str, Callable[[random.Random], list[dict[str, Any]]]] = {
    "rtl_basic": lambda r: tpl_basic(r, "rtl"),
    "ltr_basic": lambda r: tpl_basic(r, "ltr"),
    "merged_title": tpl_merged_title,
    "variable_widths": tpl_variable_widths,
    "empty_cells": tpl_empty_cells,
    "blank_form": tpl_blank_form,
    "numbers_units": tpl_numbers_units,
    "ltr_header_merge": tpl_ltr_header_merge,
    "labelled_form": tpl_labelled_form,
    "sparse_cells": tpl_sparse,
    "shaded_bands": tpl_shaded_bands,
    "wide_numeric": tpl_wide_numeric,
    "tall_portrait": tpl_tall_portrait,
    "single_row": tpl_single_row,
    "two_table_page": tpl_two_table_page,
    "frame_and_table": tpl_frame_and_table,
    "borderless": tpl_borderless,
    "few_spans": tpl_few_spans,
    "book_columns_wide": tpl_train_book_columns_wide,
}
TRAIN_WEIGHTS = {
    "rtl_basic": 8, "ltr_basic": 6, "merged_title": 6, "variable_widths": 7, "empty_cells": 6,
    "blank_form": 5, "numbers_units": 7, "ltr_header_merge": 5, "labelled_form": 5,
    "sparse_cells": 4, "shaded_bands": 5, "wide_numeric": 5, "tall_portrait": 5,
    "single_row": 4, "two_table_page": 5, "frame_and_table": 4, "borderless": 7, "few_spans": 6,
    "book_columns_wide": 5,
}

NEW_TEMPLATES: dict[str, Callable[[random.Random], list[dict[str, Any]]]] = {
    "new_multilevel_rtl": lambda r: tpl_new_multilevel(r, r.choice(["rtl", "rtl", "ltr"])),
    "new_corner_form": tpl_new_corner_form,
    "new_mixed_direction": tpl_new_mixed_direction,
    "new_multi_column_book": tpl_new_multi_column_book,
    "new_vertical_headers": tpl_new_vertical_headers,
    "new_numeric_hard": tpl_new_numeric_hard,
    "new_dense_form_grid": tpl_new_dense_form_grid,
    "new_arabic_indic": tpl_new_arabic_indic,
    "new_borderless": tpl_new_borderless,
    "new_bottom_span": tpl_new_bottom_span,
    "new_dark_single_row": tpl_new_dark_single_row,
    "new_partial": tpl_new_partial,
    "new_matrix_spans": tpl_new_matrix_spans,
    "new_multilevel_grid": lambda r: tpl_new_multilevel(r, r.choice(["ltr", "rtl"])),
}
NEW_WEIGHTS = {k: 1 for k in NEW_TEMPLATES}
NEW_WEIGHTS.update({"new_multilevel_rtl": 3, "new_multi_column_book": 2, "new_numeric_hard": 2, "new_borderless": 2, "new_mixed_direction": 2})


# --------------------------------------------------------------------------- rendering
def _rgb(color: tuple[float, float, float] | list[float] | tuple[int, int, int], default: tuple[int, int, int]) -> tuple[int, int, int]:
    if color is None:
        return default
    if max(color) <= 1.0:
        return tuple(int(max(0.0, min(1.0, v)) * 255) for v in color[:3])  # type: ignore[return-value]
    return tuple(int(max(0, min(255, v))) for v in color[:3])  # type: ignore[return-value]


def _luma(c: tuple[int, int, int]) -> float:
    return (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) / 255.0


_PIL_FONTS: dict[int, ImageFont.FreeTypeFont] = {}


def _pil_font(size: int) -> ImageFont.FreeTypeFont:
    if size not in _PIL_FONTS:
        _PIL_FONTS[size] = ImageFont.truetype(str(FONT_PATH), size=size)
    return _PIL_FONTS[size]


def _draw_text(draw: ImageDraw.ImageDraw, x_left: float, baseline_y: float, text: str, size: float, *, rtl: bool, fill: tuple[int, int, int]) -> float:
    visual, width = layout_text(_FONT, text, size, rtl=rtl)
    font = _pil_font(max(4, int(round(size))))
    for run_text, off, _gids in visual:
        if run_text.strip():
            draw.text((x_left + off, baseline_y), run_text, font=font, fill=fill, anchor="ls")
    return width


def _wrap_cell(text: str, size: float, avail_w: float) -> list[str]:
    if not text:
        return []
    lines: list[str] = []
    for raw in text.split("\n"):
        cur_words = raw.split(" ")
        cur = ""
        for w in cur_words:
            cand = w if not cur else cur + " " + w
            wid = layout_text(_FONT, cand, size, rtl=True)[1]
            if cur and wid > avail_w:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
    return lines


def _spec_height(spec: dict[str, Any]) -> float:
    return sum(float(h) for h in spec["row_heights"])


def _spec_width(spec: dict[str, Any]) -> float:
    return sum(float(w) for w in spec["col_widths"])


def render_page_sample(rng: random.Random, entry: dict[str, Any], degrade: str = "clean") -> tuple[Image.Image, list[dict[str, Any]]]:
    """Render one page entry -> (page image, list of table crops with crop origins)."""
    tables = entry["tables"]
    context = entry.get("context", "single_table")
    layout = entry.get("layout", "plain")
    scale = 1.0
    page_bg = rng.choice(LIGHT_BGS)

    # page size
    if context == "multi_column_book":
        page_w, page_h = 780, 1000
    elif context == "two_tables_page":
        page_w, page_h = 640, 900
    else:
        page_w, page_h = rng.randint(560, 760), rng.randint(640, 980)

    image = Image.new("RGB", (page_w, page_h), page_bg)
    draw = ImageDraw.Draw(image)
    positions: list[tuple[float, float]] = []

    # context decorations before tables
    if context == "multi_column_book":
        gutter = 30
        col_w = (page_w - 2 * 45 - gutter) // 2
        left_x = 45
        right_x = left_x + col_w + gutter
        for col_x in (left_x, right_x):
            y = 70
            # fake prose lines as light gray bars + a few real Arabic words
            while y < page_h - 80:
                lw = rng.randint(int(col_w * 0.55), col_w)
                draw.rectangle([col_x, y, col_x + lw, y + rng.randint(7, 11)], fill=(195, 195, 190))
                y += rng.randint(20, 28)
                if rng.random() < 0.18:
                    y += 14
        table = tables[0]
        tw = _spec_width(table)
        th = _spec_height(table)
        if entry.get("table_span") == "both":
            tx = (page_w - tw) / 2
        else:
            col_x = right_x if table.get("direction", "rtl") == "rtl" else left_x
            tx = col_x + max(0.0, (col_w - tw) / 2)
        ty = rng.randint(160, max(170, int(page_h - th - 180)))
        # white card behind the table so prose doesn't show through
        draw.rectangle([tx - 5, ty - 5, tx + tw + 5, ty + th + 5], fill=page_bg)
    elif context == "frame_and_table":
        table = tables[0]
        tw, th = _spec_width(table), _spec_height(table)
        tx = (page_w - tw) / 2 + rng.uniform(-15, 15)
        ty = rng.randint(230, max(240, int(page_h - th - 160)))
        fx0, fy0, fx1, fy1 = 50, 70, page_w - 50, ty - 28
        draw.rectangle([fx0, fy0, fx1, fy1], outline=(60, 60, 70), width=2)
        title = "تقرير تجريبي" if table.get("direction") == "rtl" else "Technical Report"
        _draw_text(draw, fx1 - 35 - layout_text(_FONT, title, 22, rtl=(table.get("direction") == "rtl"))[1], fy0 + 55, title, 22, rtl=(table.get("direction") == "rtl"), fill=(30, 30, 40))
        sub = "نص خارج الجدول" if table.get("direction") == "rtl" else "Text outside the table"
        _draw_text(draw, fx1 - 35 - layout_text(_FONT, sub, 14, rtl=(table.get("direction") == "rtl"))[1], fy0 + 92, sub, 14, rtl=(table.get("direction") == "rtl"), fill=(70, 70, 80))
    elif context == "two_tables_page":
        t1, t2 = tables[0], tables[1]
        h1, h2 = _spec_height(t1), _spec_height(t2)
        w1, w2 = _spec_width(t1), _spec_width(t2)
        y1 = rng.randint(70, 120)
        y2 = y1 + h1 + rng.randint(100, 180)
        if y2 + h2 + 60 > page_h:
            page_h = int(y2 + h2 + 90)
            image = Image.new("RGB", (page_w, page_h), page_bg)
            draw = ImageDraw.Draw(image)
        positions = [((page_w - w1) / 2 + rng.uniform(-20, 20), y1), ((page_w - w2) / 2 + rng.uniform(-20, 20), y2)]
    else:
        positions = []

    rendered_tables: list[dict[str, Any]] = []
    for ti, spec in enumerate(tables):
        tw = _spec_width(spec)
        th = _spec_height(spec)
        if positions:
            tx, ty = positions[ti]
        elif context in ("multi_column_book",):
            pass  # set above for tables[0]
        else:
            tx = max(25.0, (page_w - tw) / 2 + rng.uniform(-25, 25))
            ty = rng.randint(60, max(70, min(180, int(page_h - th - 80)) if page_h - th - 80 > 70 else 70))
        tx, ty = float(tx), float(ty)
        # keep on page
        if tx + tw > page_w - 12:
            tx = page_w - tw - 12
        if tx < 12:
            tx = 12
        if ty + th > page_h - 12:
            ty = max(12.0, page_h - th - 12)
        rendered_tables.append(_render_table(draw, spec, tx, ty, page_bg))

    # crop each table with margin
    margin = 14 if context != "multi_column_book" else 18
    crops: list[dict[str, Any]] = []
    for ti, rt in enumerate(rendered_tables):
        spec = rt["spec"]
        x0 = max(0.0, rt["bbox"][0] - margin)
        y0 = max(0.0, rt["bbox"][1] - margin)
        x1 = min(float(page_w), rt["bbox"][2] + margin)
        y1 = min(float(page_h), rt["bbox"][3] + margin)
        crop = image.crop((int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))))
        crop, degrade_name = _degrade(rng, crop, degrade)
        dx, dy = int(round(x0)), int(round(y0))
        gt = _table_gt(rt, spec, offset_x=dx, offset_y=dy, crop_w=crop.width, crop_h=crop.height, context=context)
        crops.append({
            "image": crop,
            "gt": gt,
            "page_bbox": [round(v, 2) for v in rt["bbox"]],
            "page_size": [page_w, page_h],
            "degrade": degrade_name,
            "group_index": ti,
            "group_size": len(rendered_tables),
        })
    return image, crops


def _render_table(draw: ImageDraw.ImageDraw, spec: dict[str, Any], x0: float, y0: float, page_bg: tuple[int, int, int]) -> dict[str, Any]:
    rows, cols = int(spec["rows"]), int(spec["cols"])
    cells = [dict(c) for c in spec["cells"]]
    direction = spec.get("direction", "rtl")
    owner = _occupancy(rows, cols, cells)
    widths = [float(w) for w in spec["col_widths"]]
    heights = [float(h) for h in spec["row_heights"]]
    xs = [x0]
    for w in widths:
        xs.append(xs[-1] + w)
    ys = [y0]
    for h in heights:
        ys.append(ys[-1] + h)
    bbox = (xs[0], ys[0], xs[-1], ys[-1])

    # shading rects
    for cell in cells:
        if cell.get("shading") is not None:
            r0, c0 = int(cell["row"]), int(cell["col"])
            rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
            fill = _rgb(cell["shading"], page_bg)
            draw.rectangle([xs[c0], ys[r0], xs[c0 + cs], ys[r0 + rs]], fill=fill)

    # borders (slot boundaries where owner differs)
    borderless = bool(spec.get("borderless"))
    bw = int(spec.get("border_width", 1))
    bc = spec.get("border_color", (25, 25, 25))
    if not borderless:
        for r in range(rows + 1):
            for c in range(cols):
                exists = r == 0 or r == rows or owner[r - 1][c] != owner[r][c]
                if exists:
                    draw.line([xs[c], ys[r], xs[c + 1], ys[r]], fill=bc, width=bw)
        for c in range(cols + 1):
            for r in range(rows):
                exists = c == 0 or c == cols or owner[r][c - 1] != owner[r][c]
                if exists:
                    draw.line([xs[c], ys[r], xs[c], ys[r + 1]], fill=bc, width=bw)
    else:
        # subtle header underline only
        hr = int(spec.get("header_rows", 0))
        if hr > 0:
            draw.line([xs[0], ys[hr], xs[cols], ys[hr]], fill=(120, 120, 120), width=1)

    base_size = float(spec.get("font_size", 14.0))
    text_objects: list[dict[str, Any]] = []
    out_cells: list[dict[str, Any]] = []
    for idx, cell in enumerate(cells):
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        bx0, by0, bx1, by1 = xs[c0], ys[r0], xs[c0 + cs], ys[r0 + rs]
        text = str(cell.get("text", ""))
        explicit = cell.get("direction")
        if explicit is None:
            has_ar = any("\u0600" <= ch <= "\u06ff" for ch in text)
            has_lat = any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in text)
            if has_ar:
                cell_dir = "rtl"
            elif has_lat:
                cell_dir = "ltr"
            else:
                cell_dir = direction
        else:
            cell_dir = explicit
        fill = _rgb(cell.get("shading"), page_bg) if cell.get("shading") is not None else page_bg
        dark_fill = _luma(fill) < 0.45
        text_color = (248, 248, 248) if dark_fill else (20, 20, 20)
        pad_x = 5.0 if not cell.get("vertical") else 3.0
        avail_w = max(8.0, (bx1 - bx0) - 2 * pad_x)
        avail_h = max(8.0, (by1 - by0) - 6.0)
        vertical = bool(cell.get("vertical"))
        if vertical:
            render_lines = [ch for ch in text if not ch.isspace()]
            text_for_gt = text
        else:
            render_lines = text.split("\n") if text else []
            text_for_gt = text
        size = base_size
        if render_lines:
            for _ in range(14):
                if vertical:
                    widest = max((layout_text(_FONT, ln, size, rtl=(cell_dir == "rtl"))[1] for ln in render_lines), default=0.0)
                    total_h = len(render_lines) * size * 1.12
                else:
                    wrapped = []
                    for raw in render_lines:
                        wrapped.extend(_wrap_cell(raw, size, avail_w))
                    widest = max((layout_text(_FONT, ln, size, rtl=(cell_dir == "rtl"))[1] for ln in wrapped), default=0.0)
                    total_h = len(wrapped) * size * 1.35
                if widest <= avail_w + 0.5 and total_h <= avail_h + 0.5:
                    break
                size -= 0.7
                if size < 5.5:
                    size = 5.5
                    break
            if vertical:
                lines = render_lines
                line_h = size * 1.12
                leading = 1.12
            else:
                lines = []
                for raw in render_lines:
                    lines.extend(_wrap_cell(raw, size, avail_w))
                line_h = size * 1.35
                leading = 1.35
            block_h = line_h * len(lines)
            top = (by0 + by1) / 2.0 - block_h / 2.0
            for li, line in enumerate(lines):
                baseline = top + li * line_h + size * 0.92
                lw = layout_text(_FONT, line, size, rtl=(cell_dir == "rtl"))[1]
                if cell_dir == "rtl":
                    line_left = bx1 - pad_x - lw
                elif cell_dir == "ltr":
                    line_left = bx0 + pad_x
                else:
                    line_left = (bx0 + bx1 - lw) / 2.0
                line_left = max(bx0 + 1.0, min(line_left, bx1 - lw - 1.0)) if bx1 - bx0 > lw + 2 else bx0 + 1.0
                _draw_text(draw, line_left, baseline, line, size, rtl=(cell_dir == "rtl"), fill=text_color)
                # approximate ink box for the rendered line
                tbox = [
                    max(bx0, line_left),
                    max(by0, baseline - size * 0.78),
                    min(bx1, line_left + lw),
                    min(by1, baseline + size * 0.22),
                ]
                if text_for_gt:
                    text_objects.append({
                        "cell_index": idx,
                        "row": r0,
                        "col": c0,
                        "rowspan": rs,
                        "colspan": cs,
                        "text": text_for_gt if len(lines) == 1 else line,
                        "line": line,
                        "box": [round(v, 2) for v in tbox],
                        "direction": cell_dir,
                        "font_size": round(size, 2),
                        "polarity": "light_on_dark" if dark_fill else "dark_on_light",
                    })
        out = {
            "row": r0,
            "col": c0,
            "rowspan": rs,
            "colspan": cs,
            "box": [round(bx0, 2), round(by0, 2), round(bx1, 2), round(by1, 2)],
            "text": text_for_gt,
            "direction": cell_dir,
            "is_header": bool(cell.get("is_header", False)),
            "fill": [int(v) for v in fill],
            "polarity": "light_on_dark" if dark_fill else "dark_on_light",
        }
        if cell.get("shading") is not None:
            out["shading"] = list(cell["shading"])
        out_cells.append(out)
    return {
        "spec": spec,
        "bbox": bbox,
        "owner": owner,
        "cells": out_cells,
        "text_objects": text_objects,
        "xs": xs,
        "ys": ys,
    }


def _table_gt(rt: dict[str, Any], spec: dict[str, Any], *, offset_x: int, offset_y: int, crop_w: int, crop_h: int, context: str) -> dict[str, Any]:
    cells = []
    for cell in rt["cells"]:
        bx0, by0, bx1, by1 = cell["box"]
        c2 = dict(cell)
        c2["box"] = [round(bx0 - offset_x, 2), round(by0 - offset_y, 2), round(bx1 - offset_x, 2), round(by1 - offset_y, 2)]
        cells.append(c2)
    objs = []
    for o in rt["text_objects"]:
        bx0, by0, bx1, by1 = o["box"]
        o2 = dict(o)
        o2["box"] = [round(bx0 - offset_x, 2), round(by0 - offset_y, 2), round(bx1 - offset_x, 2), round(by1 - offset_y, 2)]
        objs.append(o2)
    tb = rt["bbox"]
    return {
        "rows": int(spec["rows"]),
        "cols": int(spec["cols"]),
        "direction": spec.get("direction", "rtl"),
        "kind": spec.get("kind", "data"),
        "header_rows": int(spec.get("header_rows", 0)),
        "borderless": bool(spec.get("borderless", False)),
        "context": context,
        "table_box": [round(tb[0] - offset_x, 2), round(tb[1] - offset_y, 2), round(tb[2] - offset_x, 2), round(tb[3] - offset_y, 2)],
        "crop_size": [crop_w, crop_h],
        "col_widths": [round(float(w), 2) for w in spec["col_widths"]],
        "row_heights": [round(float(h), 2) for h in spec["row_heights"]],
        "cells": cells,
        "objects": objs,
    }


def _degrade(rng: random.Random, image: Image.Image, forced: str = "clean") -> tuple[Image.Image, str]:
    kind = forced
    if kind == "clean":
        if rng.random() < 0.38:
            kind = rng.choice(["clean", "clean", "gray_scan", "blur", "noise", "jpeg", "sepia"])
    if kind == "clean":
        return image, "clean"
    if kind == "gray_scan":
        g = image.convert("L")
        if rng.random() < 0.5:
            g = g.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 0.7)))
        arr = Image.eval(g, lambda v: max(0, min(255, int((v - 128) * rng.uniform(0.9, 1.15) + 128 + rng.uniform(-8, 8)))))
        # add light noise
        import numpy as np
        a = np.asarray(arr, dtype=np.int16)
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(1.0, 4.0), a.shape)
        a = np.clip(a + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(a, mode="L").convert("RGB"), "gray_scan"
    if kind == "blur":
        return image.filter(ImageFilter.GaussianBlur(rng.uniform(0.4, 0.95))), "blur"
    if kind == "noise":
        import numpy as np
        a = np.asarray(image, dtype=np.int16)
        noise = np.random.default_rng(rng.randint(0, 10**9)).normal(0, rng.uniform(2.0, 6.5), a.shape[:2])[..., None]
        a = np.clip(a + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(a, mode="RGB"), "noise"
    if kind == "jpeg":
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=rng.randint(45, 80))
        buf.seek(0)
        return Image.open(buf).convert("RGB"), "jpeg"
    if kind == "sepia":
        tint = rng.choice([(250, 243, 225), (238, 232, 214), (244, 238, 228)])
        base = image.convert("L").convert("RGB")
        out = Image.new("RGB", image.size, tint)
        # multiply: dark ink stays dark, paper becomes tinted
        r, g, b = base.split()
        tr, tg, tb = out.split()
        from PIL import ImageChops
        out = Image.merge("RGB", (ImageChops.multiply(r, tr), ImageChops.multiply(g, tg), ImageChops.multiply(b, tb)))
        return out, "sepia"
    return image, "clean"


# --------------------------------------------------------------------------- builder
def validate_sample(sample: dict[str, Any]) -> None:
    t = sample["table"]
    rows, cols = int(t["rows"]), int(t["cols"])
    owner = [[-1] * cols for _ in range(rows)]
    for idx, cell in enumerate(t["cells"]):
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        if r0 < 0 or c0 < 0 or rs < 1 or cs < 1 or r0 + rs > rows or c0 + cs > cols:
            raise ValueError(f"{sample['id']}: cell out of bounds {cell}")
        for rr in range(r0, r0 + rs):
            for cc in range(c0, c0 + cs):
                if owner[rr][cc] != -1:
                    raise ValueError(f"{sample['id']}: overlap at {rr},{cc}")
                owner[rr][cc] = idx
        x0, y0, x1, y1 = cell["box"]
        if not (x1 > x0 and y1 > y0):
            raise ValueError(f"{sample['id']}: bad cell box {cell['box']}")
        if x0 < -0.5 or y0 < -0.5 or x1 > sample["width"] + 0.5 or y1 > sample["height"] + 0.5:
            raise ValueError(f"{sample['id']}: cell box outside image {cell['box']}")
    for r in range(rows):
        for c in range(cols):
            if owner[r][c] == -1:
                raise ValueError(f"{sample['id']}: gap at {r},{c}")
    xs = sorted({round(float(c["box"][0]), 3) for c in t["cells"]} | {round(float(c["box"][2]), 3) for c in t["cells"]})
    ys = sorted({round(float(c["box"][1]), 3) for c in t["cells"]} | {round(float(c["box"][3]), 3) for c in t["cells"]})
    if len(xs) != cols + 1 or len(ys) != rows + 1:
        raise ValueError(f"{sample['id']}: phantom grid line; unique edges {len(xs)}x{len(ys)} for {rows}x{cols}")
    for obj in t["objects"]:
        if not (0 <= int(obj["cell_index"]) < len(t["cells"])):
            raise ValueError(f"{sample['id']}: bad object cell_index")
        if obj["text"] != t["cells"][int(obj["cell_index"])]["text"] and obj["text"] != obj["line"]:
            raise ValueError(f"{sample['id']}: object text mismatch")


def _allocate(count: int, weights: dict[str, int]) -> dict[str, int]:
    total_w = sum(weights.values())
    keys = list(weights)
    raw = {k: count * weights[k] / total_w for k in keys}
    alloc = {k: int(math.floor(raw[k])) for k in keys}
    rem = count - sum(alloc.values())
    for k in sorted(keys, key=lambda k: (raw[k] - alloc[k]), reverse=True)[:rem]:
        alloc[k] += 1
    return alloc


def _build_split(
    out_dir: Path,
    split: str,
    count_tables: int,
    templates: dict[str, Callable[[random.Random], list[dict[str, Any]]]],
    weights: dict[str, int],
    seed_base: int,
    forced_degrade: str = "clean",
) -> tuple[list[dict[str, Any]], Counter, Counter]:
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    alloc = _allocate(count_tables, weights)
    rows: list[dict[str, Any]] = []
    template_counts: Counter = Counter()
    cat_counts: Counter = Counter()
    sample_idx = 0
    for ti, (tpl, quota) in enumerate(alloc.items()):
        made = 0
        page_i = 0
        while made < quota:
            rng = random.Random(seed_base + ti * 100003 + page_i * 7919)
            entries = templates[tpl](rng)
            if isinstance(entries, dict):
                entries = [entries]
            for entry in entries:
                if made >= quota:
                    break
                _page, crops = render_page_sample(rng, entry, degrade=forced_degrade)
                for crop in crops:
                    if made >= quota:
                        break
                    sid = f"{split}_{sample_idx:06d}"
                    sample_idx += 1
                    made += 1
                    img_name = f"{sid}.png"
                    gt = crop["gt"]
                    sample = {
                        "id": sid,
                        "split": split,
                        "template": tpl,
                        "family": gt["context"],
                        "context": gt["context"],
                        "image": f"images/{img_name}",
                        "width": int(crop["image"].width),
                        "height": int(crop["image"].height),
                        "degrade": crop["degrade"],
                        "page_bbox": crop["page_bbox"],
                        "page_size": crop["page_size"],
                        "group_size": crop["group_size"],
                        "group_index": crop["group_index"],
                        "table": gt,
                    }
                    validate_sample(sample)
                    crop["image"].save(img_dir / img_name, format="PNG", optimize=False)
                    rows.append(sample)
                    template_counts[tpl] += 1
                    cats = _categories(sample)
                    for cat in cats:
                        cat_counts[cat] += 1
            page_i += 1
            if page_i > quota * 4 + 10:
                break
    labels_path = out_dir / "labels.jsonl"
    with labels_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    shapes = Counter((r["table"]["rows"], r["table"]["cols"]) for r in rows)
    return rows, template_counts, cat_counts


def _categories(sample: dict[str, Any]) -> list[str]:
    t = sample["table"]
    cats = ["all", t["kind"], sample["template"]]
    if t["borderless"]:
        cats.append("borderless")
    else:
        cats.append("ruled")
    if any(c["rowspan"] > 1 or c["colspan"] > 1 for c in t["cells"]):
        cats.append("merged_cells")
    if t["header_rows"] >= 2:
        cats.append("multi_level_header")
    if t["kind"] in ("form", "partial"):
        cats.append("form_or_partial")
    if sample["context"] == "multi_column_book":
        cats.append("multi_column_book")
    if any(c["direction"] != t["direction"] for c in t["cells"]):
        cats.append("mixed_cell_direction")
    if any(c["polarity"] == "light_on_dark" for c in t["cells"]):
        cats.append("light_on_dark")
    if any(o["direction"] == "ltr" for o in t["objects"]) and t["direction"] == "rtl":
        cats.append("rtl_table_with_ltr_cells")
    if sample["degrade"] != "clean":
        cats.append("degraded")
    return cats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "v4_tables")
    parser.add_argument("--train", type=int, default=5200)
    parser.add_argument("--dev", type=int, default=400)
    parser.add_argument("--test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--smoke", action="store_true", help="tiny counts for a quick smoke run")
    args = parser.parse_args()
    if args.smoke:
        args.train, args.dev, args.test = 36, 12, 16
    out = args.out
    if out.exists():
        import shutil
        # only delete our own generated split dirs; keep unknown files
        for sub in ("train", "dev_seen", "test_new"):
            p = out / sub
            if p.exists():
                shutil.rmtree(p)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = [
        ("train", args.train, TRAIN_TEMPLATES, TRAIN_WEIGHTS, args.seed),
        ("dev_seen", args.dev, TRAIN_TEMPLATES, TRAIN_WEIGHTS, args.seed + 101),
        ("test_new", args.test, NEW_TEMPLATES, NEW_WEIGHTS, args.seed + 202),
    ]
    summary: dict[str, Any] = {
        "schema_version": 1,
        "generator": "train/build_v4_tables.py",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": "synthetic_raster_tables",
        "font": str(FONT_PATH),
        "font_sha256": hashlib.sha256(FONT_PATH.read_bytes()).hexdigest(),
        "scripts_sha256": {},
        "seed": args.seed,
        "typography_note": "Arabic drawn as isolated letter forms (explicit per-glyph advances); structural corpus, not a shaping benchmark.",
        "limitations": [
            "Synthetic only: A32 still needs 300-500 real licensed human-labelled tables (not available locally).",
            "Arabic typography is unshaped isolated forms; OCR evaluation on this corpus only measures cell-reading plumbing, not real Arabic shaping accuracy.",
            "Structure model/GT assumes axis-aligned rectangular tables; rotated/skewed scans are not rendered.",
        ],
        "splits": {},
    }
    for script in ("train/build_v4_tables.py", "runs/v4/p04/bench_pdf.py"):
        p = ROOT / script
        if p.is_file():
            summary["scripts_sha256"][script] = hashlib.sha256(p.read_bytes()).hexdigest()
    total_tables = 0
    for split, count, templates, weights, seed in splits:
        sdir = out / split
        rows, tcounts, ccounts = _build_split(sdir, split, count, templates, weights, seed)
        total_tables += len(rows)
        labels = sdir / "labels.jsonl"
        summary["splits"][split] = {
            "tables": len(rows),
            "target": count,
            "templates": dict(sorted(tcounts.items())),
            "categories": dict(sorted(ccounts.items())),
            "labels_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
            "images_bytes": sum((sdir / r["image"]).stat().st_size for r in rows),
        }
        print(f"{split}: {len(rows)} tables, {len(tcounts)} templates, {summary['splits'][split]['images_bytes']/1e6:.1f} MB images")
    summary["total_tables"] = total_tables
    summary["phase_seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"total tables={total_tables} elapsed={summary['phase_seconds']}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
