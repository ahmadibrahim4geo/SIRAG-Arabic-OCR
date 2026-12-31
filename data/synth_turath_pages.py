"""Synthetic classical Arabic (turath) & modern book page generator with exact COCO layout annotations.

Generates realistic scanned-look Arabic book pages across 5 authentic page archetypes:
1. ``matn_sharh``           — Framed/separated classical Matn block above Sharh commentary + footnotes
2. ``matn_sharh_marginalia``— Bulaq/Halabi style: inner Matn+Sharh + outer Marginalia (hawashi) column
3. ``modern_prose``         — Modern Arabic book page: running header, chapter heading, body, footnotes
4. ``poetry_turath``        — Classical two-hemistich Arabic verse (bayt) + headings + footnotes
5. ``table_figure``         — Reference/textbook page with RTL table + caption + figure + footnotes

Outputs:
- ``images/page_XXXXXX.jpg`` (or ``.png``)
- ``annotations.json`` in COCO detection format using ``sirag_ocr.book.layout_detector.TURATH_LAYOUT_LABELS``
- Optional ``debug/page_XXXXXX.png`` visualizing all ground-truth bounding boxes by class!

Usage:
    python data/synth_turath_pages.py --fonts-dir data/fonts --out data/synth_turath/val --count 20 --debug
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, features

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth_lines import BUILTIN_SAMPLE_LINES, FontSpec, discover_fonts  # noqa: E402
from sirag_ocr.alphabet import normalize_label  # noqa: E402
from sirag_ocr.book.layout_detector import TURATH_LAYOUT_LABELS  # noqa: E402
from sirag_ocr.book.layout_schema import (  # noqa: E402
    LAYOUT_SCHEMA_VERSION,
    coco_categories,
    polygon_from_box,
    validate_layout_relations,
)

# Pillow wheels used in this environment are built without libraqm, so Pillow raises
# ``KeyError`` for ``direction="rtl"``.  For synthetic *layout* pages we only need
# readable structural text; fall back to the deterministic isolated-glyph visual
# layout shared with the A32 table corpus (explicit per-glyph advances, right-to-left
# word/letter order + basic UAX#9 run handling).  This is documented as a synthetic
# typography limitation, never presented as a real shaping benchmark.
_RAQM_AVAILABLE = bool(features.check("raqm"))
_BENCH_PDF_DIR = ROOT / "runs" / "v4" / "p04"
if str(_BENCH_PDF_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_PDF_DIR))
try:  # pragma: no cover - import guard for minimal deployments
    from bench_pdf import AmiriFont as _GlyphFont, layout_text as _glyph_layout_text
except Exception:  # pragma: no cover
    _GlyphFont = None
    _glyph_layout_text = None

_GLYPH_FONT_CACHE: dict[Path, object] = {}


class RasterFont:
    """Small Pillow-font-compatible wrapper for the libraqm-free glyph fallback."""

    def __init__(self, path: Path, size: int):
        if _GlyphFont is None or _glyph_layout_text is None:
            raise RuntimeError(
                "Pillow lacks libraqm and the isolated-glyph fallback (runs/v4/p04/bench_pdf.py) is unavailable"
            )
        self.path = Path(path)
        self.size = int(size)
        key = self.path
        if key not in _GLYPH_FONT_CACHE:
            _GLYPH_FONT_CACHE[key] = _GlyphFont(self.path)
        self.glyph_font = _GLYPH_FONT_CACHE[key]
        self.pil_font = ImageFont.truetype(str(self.path), size=self.size)
        self.ascent, self.descent = self.pil_font.getmetrics()

    def layout(self, text: str) -> tuple[list[tuple[str, float, list[int]]], float]:
        return _glyph_layout_text(self.glyph_font, text, float(self.size), rtl=True)


def _is_raster_font(font: object) -> bool:
    return isinstance(font, RasterFont)


def _make_font(path: Path, size: int):
    if _RAQM_AVAILABLE:
        return ImageFont.truetype(str(path), size=size)
    return RasterFont(path, size)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: object) -> float:
    if _is_raster_font(font):
        return float(font.layout(text)[1])
    bbox = draw.textbbox((0, 0), text, font=font, direction="rtl", language="ar")
    return float(bbox[2] - bbox[0])


def _text_height(font: object) -> int:
    if _is_raster_font(font):
        return int(max(1, font.ascent + font.descent))
    return int(getattr(font, "size", 20))

#: Documented synthetic reading-order groups (A23/A24): running header first, main column
#: (matn/sharh/text/headings/tables/figures/captions), side marginalia column, footnotes, footer.
_READING_GROUP = {
    "page_header": 0,
    "marginalia": 2,
    "footnote": 3,
    "page_footer": 4,
}
_MAIN_BODY_CLASSES = ("text", "sharh", "matn", "title", "section_header")
SYNTH_ARCHETYPES: tuple[str, ...] = (
    "matn_sharh",
    "matn_sharh_marginalia",
    "modern_prose",
    "poetry_turath",
    "table_figure",
    "academic_two_column",
    "map_landscape",
    "index_page",
    "form_page",
    "landscape_tables",
)
_ARCHETYPE_WEIGHTS = (0.16, 0.14, 0.12, 0.07, 0.11, 0.11, 0.07, 0.08, 0.08, 0.06)
_LANDSCAPE_ARCHETYPES = ("map_landscape", "landscape_tables")


def _synthetic_reading_order_key(
    label: str, box: tuple[float, float, float, float], order_col: int = 0
) -> tuple[int, int, float, float]:
    x0, y0, x1, y1 = box
    group = _READING_GROUP.get(label, 1)
    # Optional explicit column/sequence index (used by multi-column and RTL side-table
    # pages); then top-to-bottom inside the column; right-to-left tie break for RTL.
    return (group, int(order_col), round(float(y0), 2), -round((float(x0) + float(x1)) / 2.0, 2))


def _horizontal_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))


def _synthetic_relations(
    image_id: int,
    records: list[dict],
) -> list[dict]:
    """Build deterministic synthetic relations (reading order chain, caption and footnote links)."""
    by_id = {r["element_id"]: r for r in records}

    def box(r: dict) -> tuple[float, float, float, float]:
        x0, y0, w, h = r["bbox"]
        return (x0, y0, x0 + w, y0 + h)

    def label(r: dict) -> str:
        return r["_label"]

    relations: list[dict] = []
    ordered = sorted(records, key=lambda r: r["reading_order"])
    for prev, nxt in zip(ordered, ordered[1:]):
        relations.append(
            {
                "type": "reading_order",
                "source": prev["element_id"],
                "target": nxt["element_id"],
                "image_id": image_id,
            }
        )

    # Caption -> figure/table link: nearest picture/table with horizontal overlap and vertical proximity.
    used_sources: set[str] = set()
    for cap in sorted(records, key=lambda r: r["reading_order"]):
        if label(cap) != "caption":
            continue
        cb = box(cap)
        cap_h = max(1.0, cb[3] - cb[1])
        candidates: list[tuple[float, str, dict]] = []
        for src in records:
            if label(src) not in ("picture", "table"):
                continue
            sb = box(src)
            overlap = _horizontal_overlap(cb, sb)
            if overlap < 0.35 * max(1.0, cb[2] - cb[0]):
                continue
            vgap = max(0.0, sb[1] - cb[3], cb[1] - sb[3])
            if vgap > max(120.0, 4.0 * cap_h):
                continue
            candidates.append((vgap, src["element_id"], src))
        for _vgap, sid, _src in sorted(candidates):
            if sid in used_sources:
                continue
            used_sources.add(sid)
            relations.append(
                {
                    "type": "figure_caption",
                    "source": sid,
                    "target": cap["element_id"],
                    "image_id": image_id,
                }
            )
            break

    # Footnote -> body block link: nearest main-text block above the footnote (documented synthetic convention).
    for fn in sorted((r for r in records if label(r) == "footnote"), key=lambda r: box(r)[1]):
        fb = box(fn)
        above: list[tuple[float, int, str, dict]] = []
        for cand in records:
            if cand is fn or label(cand) == "footnote":
                continue
            cname = label(cand)
            if cname not in ("text", "title", "section_header", "matn", "sharh", "marginalia", "caption", "table"):
                continue
            if _horizontal_overlap(fb, box(cand)) <= 0.0:
                continue
            cb = box(cand)
            if cb[3] > fb[1] + 4.0:
                continue
            gap = fb[1] - cb[3]
            preference = 0 if cname in _MAIN_BODY_CLASSES else 1
            above.append((float(preference), gap, cand["element_id"], cand))
        if above:
            above.sort()
            _pref, _gap, tid, _cand = above[0]
            relations.append(
                {
                    "type": "footnote_reference",
                    "source": fn["element_id"],
                    "target": tid,
                    "image_id": image_id,
                }
            )
    return relations

CLASS_COLORS = {
    "matn": (180, 40, 40),
    "sharh": (40, 120, 40),
    "marginalia": (160, 40, 180),
    "footnote": (40, 90, 190),
    "text": (50, 140, 90),
    "section_header": (210, 110, 20),
    "page_header": (120, 120, 120),
    "page_footer": (90, 90, 90),
    "table": (20, 150, 170),
    "picture": (200, 50, 130),
    "caption": (140, 100, 30),
}

SAMPLE_MATN_PARAS = [
    ("قَالَ الْمُصَنِّفُ ؒ: وَأَقْسَامُ الْكَلَامِ ثَلَاثَةٌ: اسْمٌ وَفِعْلٌ وَحَرْفٌ جَاءَ لِمَعْنًى، فَالِاسْمُ يُعْرَفُ بِالْخَفْضِ وَالتَّنْوِينِ وَدُخُولِ الْأَلِفِ وَاللَّامِ."),
    (
        "بَابُ الطَّهَارَةِ: الْمِيَاهُ الَّتِي يَجُوزُ بِهَا التَّطْهِيرُ سَبْعُ مِيَاهٍ: "
        "مَاءُ السَّمَاءِ وَمَاءُ الْبَحْرِ وَمَاءُ النَّهْرِ وَمَاءُ الْبِئْرِ وَمَاءُ الْعَيْنِ "
        "وَمَاءُ الثَّلْجِ وَمَاءُ الْبَرَدِ."
    ),
    (
        "قَالَ رَسُولُ اللَّهِ ﷺ: «إِنَّمَا الْأَعْمَالُ بِالنِّيَّاتِ، وَإِنَّمَا لِكُلِّ امْرِئٍ مَا نَوَى، "
        "فَمَنْ كَانَتْ هِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ فَهِجْرَتُهُ إِلَى اللَّهِ وَرَسُولِهِ»."
    ),
]

SAMPLE_SHARH_PARAS = [
    (
        "قَوْلُهُ: (وَأَقْسَامُ الْكَلَامِ ثَلَاثَةٌ) أَيِ الْكَلِمَاتُ الَّتِي يَتَأَلَّفُ مِنْهَا الْكَلَامُ الْمُفِيدُ "
        "لَا تَخْرُجُ عَنْ هَذِهِ الْأَقْسَامِ الثَّلَاثَةِ بِالِاسْتِقْرَاءِ التَّامِّ عِنْدَ جُمْهُورِ النُّحَاةِ، "
        "وَقَدْ أَشَارَ ابْنُ مَالِكٍ فِي أَلْفِيَّتِهِ إِلَى ذَلِكَ بِقَوْلِهِ: كَلَامُنَا لَفْظٌ مُفِيدٌ كَاسْتَقِمْ."
    ),
    (
        "وَاعْلَمْ أَنَّ الْمُرَادَ بِالْمَاءِ الطَّهُورِ هُوَ الطَّاهِرُ فِي نَفْسِهِ الْمُطَهِّرُ لِغَيْرِهِ، "
        "وَهُوَ الْبَاقِي عَلَى أَصْلِ خِلْقَتِهِ، فَلَا يَضُرُّهُ تَغَيُّرُهُ بِطُولِ الْمُكْثِ "
        "أَوْ بِمَا لَا يَنْفَكُّ عَنْهُ غَالِباً كَالطُّحْلُبِ وَوَرَقِ الشَّجَرِ."
    ),
    (
        "وَهَذَا الْحَدِيثُ أَصْلٌ عَظِيمٌ مِنْ أُصُولِ الْإِسْلَامِ، قَالَ الْإِمَامُ الشَّافِعِيُّ ؒ: "
        "يَدْخُلُ هَذَا الْحَدِيثُ فِي سَبْعِينَ بَاباً مِنَ الْفِقْهِ، "
        "وَقَالَ الْإِمَامُ أَحْمَدُ: أُصُولُ الْإِسْلَامِ عَلَى ثَلَاثَةِ أَحَادِيثَ."
    ),
]

SAMPLE_MARGINALIA = [
    "قَوْلُهُ: (بِالِاسْتِقْرَاءِ التَّامِّ) أَيْ تَتَبُّعِ كَلَامِ الْعَرَبِ نَثْراً وَنَظْماً؛ انْظُرْ حَاشِيَةَ الصَّبَّانِ ج١ ص٤٢.",
    "تَنْبِيهٌ: خَالَفَ أَبُو جَعْفَرِ بْنُ صَابِرٍ فَجَعَلَ اسْمَ الْفِعْلِ قِسْماً رَابِعاً وَسَمَّاهُ خَالِفَةً، وَرَدَّهُ الْجُمْهُورُ.",
    "فَائِدَةٌ: قَوْلُهُ ﷺ «إِنَّمَا» أَدَاةُ حَصْرٍ تُثْبِتُ الْحُكْمَ لِلْمَذْكُورِ وَتَنْفِيهِ عَمَّا عَدَاهُ.",
]

SAMPLE_FOOTNOTES = [
    "(١) أخرجه البخاري في كتاب بدء الوحي (١/٣) رقم ١، ومسلم في كتاب الإمارة رقم ١٩٠٧.",
    "(٢) انظر شرح ابن عقيل على ألفية ابن مالك (١/١٥)، ط. دار التراث بالقاهرة.",
    "(٣) في نسخة (ب): «الْمُعْتَبَرُ عِنْدَ الْمُحَقِّقِينَ»، وهو موافق لما في المطبوعة البولاقية.",
]

SAMPLE_HEADERS = [
    "شرح ابن عقيل على ألفية ابن مالك",
    "المجموع شرح المهذب للإمام النووي",
    "فتح الباري بشرح صحيح البخاري",
    "تفسير القرآن العظيم لابن كثير",
    "مقدمة ابن خلدون — الجزء الأول",
]

SAMPLE_HEADINGS = [
    "الباب الأول: في أصول الفقه وقواعده",
    "فصل في بيان أقسام المياه وأحكامها",
    "المبحث الثاني: في دلالات الألفاظ عند الأصوليين",
    "كتاب البيوع والمعاملات المالية",
]

SAMPLE_COUPLETS = [
    ("قِفَا نَبْكِ مِنْ ذِكْرَى حَبِيبٍ وَمَنْزِلِ", "بِسِقْطِ اللِّوَى بَيْنَ الدَّخُولِ فَحَوْمَلِ"),
    ("عَلَى قَدْرِ أَهْلِ الْعَزْمِ تَأْتِي الْعَزَائِمُ", "وَتَأْتِي عَلَى قَدْرِ الْكِرَامِ الْمَكَارِمُ"),
    ("وَتَعْظُمُ فِي عَيْنِ الصَّغِيرِ صِغَارُهَا", "وَتَصْغُرُ فِي عَيْنِ الْعَظِيمِ الْعَظَائِمُ"),
    ("إِذَا غَامَرْتَ فِي شَرَفٍ مَرُومِ", "فَلَا تَقْنَعْ بِمَا دُونَ النُّجُومِ"),
]

ARABIC_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


@dataclass
class BoxAnn:
    label: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1
    order_col: int = 0  # explicit reading-order column/sequence within the main body


def _split_wide_word(draw: ImageDraw.ImageDraw, word: str, font: object, usable: float) -> list[str]:
    """Hard-split a single word that cannot fit ``usable`` pixels (narrow columns)."""
    if _text_width(draw, word, font) <= usable:
        return [word]
    chunks: list[str] = []
    cur = ""
    for ch in word:
        cand = cur + ch
        if cur and _text_width(draw, cand, font) > usable:
            chunks.append(cur)
            cur = ch
        else:
            cur = cand
    if cur:
        chunks.append(cur)
    return chunks


def _wrap_rtl(draw: ImageDraw.ImageDraw, text: str, font: object, max_width: int) -> list[str]:
    usable = max(40, max_width - 12)
    words: list[str] = []
    for raw in text.split():
        words.extend(_split_wide_word(draw, raw, font, float(usable)))
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        width = _text_width(draw, cand, font)
        if cur and width > usable:
            lines.append(cur)
            cur = w
        else:
            cur = cand
    if cur:
        lines.append(cur)
    return lines


def _draw_rtl_block(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: object,
    x0: int,
    x1: int,
    y_start: int,
    y_limit: int,
    leading: float = 1.45,
    fill: int = 18,
    align: str = "right",
) -> tuple[tuple[float, float, float, float] | None, int]:
    """Draw wrapped RTL lines inside [x0, x1] from y_start up to y_limit -> (tight bbox, next_y)."""
    if _is_raster_font(font) and x1 > x0:
        # Long headings/notes in narrow blocks: wrap (and if needed hard-split a word) so the
        # isolated-glyph fallback never draws outside [x0, x1].
        avail = int(x1 - x0)
        expanded: list[str] = []
        for line in lines:
            if font.layout(line)[1] > x1 - x0:
                expanded.extend(_wrap_rtl(draw, line, font, avail))
            else:
                expanded.append(line)
        lines = expanded
    y = y_start
    min_x, min_y, max_x, max_y = float("inf"), float("inf"), 0.0, 0.0
    drawn = 0
    for line in lines:
        if _is_raster_font(font):
            line_font = font
            visual, tw = line_font.layout(line)
            th = max(_text_height(line_font), 1)
            if y + th > y_limit:
                break
            x_left = (x0 + x1 - tw) / 2.0 if align == "center" else float(x1 - tw)
            baseline = int(round(y + line_font.ascent))
            for run_text, off, _gids in visual:
                if run_text:
                    draw.text((x_left + off, baseline), run_text, fill=fill, font=line_font.pil_font, anchor="ls")
            lx0, ly0, lx1, ly1 = x_left, float(y), x_left + tw, float(y + th)
            step = int(max(th, line_font.size) * leading)
            y += step
            drawn += 1
        else:
            bbox = draw.textbbox((0, 0), line, font=font, direction="rtl", language="ar")
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            if y + th > y_limit:
                break
            px = (x0 + x1 - tw) / 2 - bbox[0] if align == "center" else x1 - tw - bbox[0]
            py = y - bbox[1]
            draw.text((px, py), line, fill=fill, font=font, direction="rtl", language="ar")
            lx0, ly0, lx1, ly1 = px + bbox[0], py + bbox[1], px + bbox[2], py + bbox[3]
            y += int(max(th, font.size) * leading)
            drawn += 1
        min_x, min_y = min(min_x, lx0), min(min_y, ly0)
        max_x, max_y = max(max_x, lx1), max(max_y, ly1)
    if not drawn:
        return None, y_start
    return (min_x, min_y, max_x, max_y), y


def _draw_simple_grid(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    rows: list[list[str]],
    font: object,
    *,
    header_rows: int = 1,
    shade: tuple[int, int, int] = (225, 229, 233),
    rtl_columns: bool = True,
) -> None:
    """Draw a ruled RTL/LTR grid with centered cell text (visual annotation only)."""
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=1)
    if n_rows == 0 or n_cols == 0 or x1 - x0 < 10 or y1 - y0 < 10:
        return
    row_h = (y1 - y0) / n_rows
    col_w = (x1 - x0) / n_cols
    if header_rows > 0:
        draw.rectangle((x0, y0, x1, y0 + header_rows * row_h), fill=shade)
    for r in range(n_rows + 1):
        ry = y0 + r * row_h
        draw.line((x0, ry, x1, ry), fill=(45, 45, 45), width=2 if r in (0, n_rows) or r == header_rows else 1)
    for c in range(n_cols + 1):
        cx = x0 + c * col_w
        draw.line((cx, y0, cx, y1), fill=(45, 45, 45), width=1)
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if not text:
                continue
            visual_c = n_cols - 1 - c if rtl_columns else c
            cx0 = int(x0 + visual_c * col_w + 4)
            cx1 = int(x0 + (visual_c + 1) * col_w - 4)
            _draw_rtl_block(
                draw,
                [text],
                font,
                cx0,
                cx1,
                int(y0 + r * row_h + max(2, row_h * 0.16)),
                int(y0 + (r + 1) * row_h - 2),
                leading=1.1,
                align="center",
            )


def _degrade_page(img_rgb: np.ndarray, anns: list[BoxAnn], rng: random.Random) -> tuple[np.ndarray, list[BoxAnn]]:
    """Apply realistic scanned-book page effects (parchment tint, gutter shadow, skew, grain, JPEG)."""
    h, w = img_rgb.shape[:2]
    arr = img_rgb.astype(np.float32)

    # Parchment / aged paper tint (common in turath scans)
    if rng.random() < 0.7:
        tint = np.array([rng.uniform(232, 252), rng.uniform(222, 248), rng.uniform(195, 240)], dtype=np.float32) / 255.0
        arr = arr * tint[None, None, :]

    # Inner binding-gutter shadow on left or right edge
    if rng.random() < 0.65:
        side = rng.choice(("left", "right"))
        depth = rng.uniform(0.10, 0.28)
        span = int(w * rng.uniform(0.06, 0.16))
        ramp = np.linspace(1.0 - depth, 1.0, span, dtype=np.float32)
        mask = np.ones(w, dtype=np.float32)
        if side == "left":
            mask[:span] = ramp
        else:
            mask[-span:] = ramp[::-1]
        arr = arr * mask[None, :, None]

    # Mild page rotation (±1.5 deg) with exact affine bbox update
    out_anns = anns
    if rng.random() < 0.5:
        angle = rng.uniform(-1.5, 1.5)
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        bg = tuple(float(v) for v in np.percentile(arr.reshape(-1, 3), 90, axis=0))
        arr = cv2.warpAffine(arr, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=bg)
        updated: list[BoxAnn] = []
        for a in anns:
            x0, y0, x1, y1 = a.box
            pts = np.array([[x0, y0, 1], [x1, y0, 1], [x1, y1, 1], [x0, y1, 1]], dtype=np.float32)
            t = pts @ m.T
            nx0, ny0 = float(np.clip(t[:, 0].min(), 0, w)), float(np.clip(t[:, 1].min(), 0, h))
            nx1, ny1 = float(np.clip(t[:, 0].max(), 0, w)), float(np.clip(t[:, 1].max(), 0, h))
            if nx1 - nx0 > 4 and ny1 - ny0 > 4:
                updated.append(BoxAnn(a.label, (nx0, ny0, nx1, ny1)))
        out_anns = updated

    # Optical blur + paper noise
    if rng.random() < 0.4:
        arr = cv2.GaussianBlur(arr, (0, 0), sigmaX=rng.uniform(0.3, 0.8))
    sigma = rng.uniform(1.5, 7.0)
    arr = arr + np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, arr.shape).astype(np.float32)
    out = np.clip(arr, 0, 255).astype(np.uint8)

    if rng.random() < 0.45:
        ok, enc = cv2.imencode(
            ".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), rng.randint(50, 88)]
        )
        if ok:
            out = cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return out, out_anns


class TurathPageSynthesizer:
    """Synthesizes classical turath and modern Arabic pages with exact COCO layout annotations."""

    def __init__(self, fonts_dir: Path | None = None, corpus_path: Path | None = None):
        self.fonts: list[FontSpec] = discover_fonts(fonts_dir)
        if not self.fonts:
            raise RuntimeError(f"No Arabic-capable fonts found in {fonts_dir or 'system font paths'}.")
        self.corpus = (
            [normalize_label(x) for x in corpus_path.read_text(encoding="utf-8").splitlines() if len(x.strip()) > 20]
            if corpus_path and corpus_path.exists()
            else list(BUILTIN_SAMPLE_LINES)
        )

    def _font(self, rng: random.Random, size: int, sample_text: str = "بسم الله الرحمن الرحيم"):
        compat = [f for f in self.fonts if f.covers(sample_text)] or self.fonts
        if not _RAQM_AVAILABLE:
            # Isolated-glyph fallback: use Amiri (covers the generator vocabulary) to avoid
            # missing-glyph KeyErrors in fonts that only cover the basic Arabic block.
            amiri = [f for f in compat if f.path.name.lower().startswith("amiri")]
            if amiri:
                compat = amiri
        spec = rng.choice(compat)
        return _make_font(spec.path, size)

    def _paragraph(self, pool: list[str], rng: random.Random, n_sentences: int = 2) -> str:
        return " ".join(rng.choice(pool) for _ in range(n_sentences))

    def render_page(
        self,
        rng: random.Random,
        archetype: str | None = None,
        page_num: int = 1,
    ) -> tuple[np.ndarray, list[BoxAnn], str]:
        archetype = (
            archetype
            or rng.choices(list(SYNTH_ARCHETYPES), weights=list(_ARCHETYPE_WEIGHTS), k=1)[0]
        )
        if archetype in _LANDSCAPE_ARCHETYPES:
            w = rng.randint(1300, 1500)
            h = int(w * rng.uniform(0.68, 0.76))
        else:
            w = rng.randint(1000, 1300)
            h = int(w * rng.uniform(1.38, 1.52))

        canvas = Image.new("RGB", (w, h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        anns: list[BoxAnn] = []

        mx = int(w * rng.uniform(0.08, 0.12))
        my = int(h * rng.uniform(0.06, 0.08))
        base_size = rng.randint(24, 31)
        body_font = self._font(rng, base_size, SAMPLE_SHARH_PARAS[0])
        matn_font = self._font(rng, base_size + rng.randint(2, 5), SAMPLE_MATN_PARAS[0])
        head_font = self._font(rng, base_size + rng.randint(6, 12), SAMPLE_HEADINGS[0])
        note_font = self._font(rng, max(17, int(base_size * 0.78)), SAMPLE_FOOTNOTES[0])
        hdr_font = self._font(rng, max(16, int(base_size * 0.74)), SAMPLE_HEADERS[0])

        # Running header + page number
        y = my
        if rng.random() < 0.85:
            hdr_text = rng.choice(SAMPLE_HEADERS)
            box, y_next = _draw_rtl_block(draw, [hdr_text], hdr_font, mx, w - mx, y, y + 80, align="center", fill=45)
            if box:
                anns.append(BoxAnn("page_header", box))
                if rng.random() < 0.6:
                    draw.line((mx, y_next + 4, w - mx, y_next + 4), fill=(90, 90, 90), width=1)
                y = y_next + int(base_size * 0.9)

        # Page footer number
        footer_top = h - my - int(base_size * 1.4)
        pnum = str(page_num).translate(ARABIC_DIGITS) if rng.random() < 0.8 else str(page_num)
        fbox, _ = _draw_rtl_block(
            draw, [f"— {pnum} —"], hdr_font, mx, w - mx, footer_top, h - 10, align="center", fill=40
        )
        if fbox:
            anns.append(BoxAnn("page_footer", fbox))

        # Reserve bottom area for footnotes when included (landscape side-by-side tables keep full body)
        has_footnotes = rng.random() < 0.75 and archetype not in ("landscape_tables",)
        body_bottom = footer_top - int(h * rng.uniform(0.14, 0.22)) if has_footnotes else footer_top - 24

        # Optional classical double outer frame (very common in Bulaq / turath books)
        if archetype in ("matn_sharh", "matn_sharh_marginalia") and rng.random() < 0.55:
            draw.rectangle((mx - 12, y - 8, w - mx + 12, footer_top - 10), outline=(50, 50, 50), width=2)
            draw.rectangle((mx - 8, y - 4, w - mx + 8, footer_top - 14), outline=(70, 70, 70), width=1)

        if archetype == "matn_sharh":
            # Framed Matn block at top + divider + Sharh commentary underneath
            matn_text = self._paragraph(SAMPLE_MATN_PARAS, rng, rng.randint(1, 2))
            pad_box = 14
            m_lines = _wrap_rtl(draw, matn_text, matn_font, (w - 2 * mx) - 2 * pad_box)
            mbox, y_after = _draw_rtl_block(
                draw, m_lines, matn_font, mx + pad_box, w - mx - pad_box, y + pad_box, int(y + (body_bottom - y) * 0.42)
            )
            if mbox:
                bx0, by0, bx1, by1 = mx, mbox[1] - pad_box, w - mx, mbox[3] + pad_box
                if rng.random() < 0.7:
                    draw.rectangle((bx0, by0, bx1, by1), outline=(45, 45, 45), width=2)
                else:
                    draw.line((mx, by1 + 4, w - mx, by1 + 4), fill=(45, 45, 45), width=2)
                    draw.line((mx, by1 + 8, w - mx, by1 + 8), fill=(45, 45, 45), width=1)
                anns.append(BoxAnn("matn", (bx0, by0, bx1, by1)))
                y = int(by1) + int(base_size * 0.9)

            # Sharh paragraphs below
            sharh_y0 = y
            sharh_boxes: list[tuple[float, float, float, float]] = []
            for _ in range(rng.randint(2, 4)):
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, rng.randint(1, 2))
                lines = _wrap_rtl(draw, para, body_font, w - 2 * mx)
                sbox, y = _draw_rtl_block(draw, lines, body_font, mx, w - mx, y, body_bottom)
                if sbox:
                    sharh_boxes.append(sbox)
                    y += int(base_size * 0.4)
            if sharh_boxes:
                anns.append(
                    BoxAnn(
                        "sharh",
                        (
                            min(b[0] for b in sharh_boxes),
                            min(sharh_y0, min(b[1] for b in sharh_boxes)),
                            max(b[2] for b in sharh_boxes),
                            max(b[3] for b in sharh_boxes),
                        ),
                    )
                )

        elif archetype == "matn_sharh_marginalia":
            # Outer column (left or right) holds Marginalia (hawashi); inner wide column holds Matn + Sharh
            margin_on_left = rng.random() < 0.65
            margin_w = int((w - 2 * mx) * rng.uniform(0.24, 0.30))
            gutter = 18
            if margin_on_left:
                mg_x0, mg_x1 = mx, mx + margin_w
                main_x0, main_x1 = mg_x1 + gutter, w - mx
                div_x = mg_x1 + gutter // 2
            else:
                main_x0, main_x1 = mx, w - mx - margin_w - gutter
                mg_x0, mg_x1 = main_x1 + gutter, w - mx
                div_x = main_x1 + gutter // 2

            draw.line((div_x, y, div_x, body_bottom), fill=(55, 55, 55), width=2)

            # Marginalia column
            mg_y = y + 6
            mg_boxes = []
            for _ in range(rng.randint(4, 8)):
                mtxt = rng.choice(SAMPLE_MARGINALIA)
                mlines = _wrap_rtl(draw, mtxt, note_font, mg_x1 - mg_x0 - 8)
                b, mg_y = _draw_rtl_block(
                    draw, mlines, note_font, mg_x0 + 4, mg_x1 - 4, mg_y, body_bottom, leading=1.35
                )
                if b:
                    mg_boxes.append(b)
                    mg_y += int(note_font.size * 0.6)
                else:
                    break
            if mg_boxes:
                anns.append(
                    BoxAnn(
                        "marginalia",
                        (
                            min(b[0] for b in mg_boxes),
                            min(b[1] for b in mg_boxes),
                            max(b[2] for b in mg_boxes),
                            max(b[3] for b in mg_boxes),
                        ),
                    )
                )

            # Inner Matn (optional 80% of pages) + Sharh
            cur_y = y + 6
            if rng.random() < 0.85:
                mtxt = self._paragraph(SAMPLE_MATN_PARAS, rng, 1)
                mlines = _wrap_rtl(draw, mtxt, matn_font, main_x1 - main_x0 - 20)
                mbox, _ = _draw_rtl_block(
                    draw,
                    mlines,
                    matn_font,
                    main_x0 + 10,
                    main_x1 - 10,
                    cur_y + 8,
                    int(cur_y + (body_bottom - cur_y) * 0.4),
                )
                if mbox:
                    bx0, by0, bx1, by1 = main_x0 + 2, mbox[1] - 8, main_x1 - 2, mbox[3] + 8
                    draw.rectangle((bx0, by0, bx1, by1), outline=(50, 50, 50), width=1)
                    anns.append(BoxAnn("matn", (bx0, by0, bx1, by1)))
                    cur_y = int(by1) + int(base_size * 0.7)

            sh_boxes = []
            for _ in range(rng.randint(4, 7)):
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, rng.randint(1, 2))
                slines = _wrap_rtl(draw, para, body_font, main_x1 - main_x0 - 6)
                sbox, cur_y = _draw_rtl_block(draw, slines, body_font, main_x0 + 3, main_x1 - 3, cur_y, body_bottom)
                if sbox:
                    sh_boxes.append(sbox)
                    cur_y += int(base_size * 0.4)
                else:
                    break
            if sh_boxes:
                anns.append(
                    BoxAnn(
                        "sharh",
                        (
                            min(b[0] for b in sh_boxes),
                            min(b[1] for b in sh_boxes),
                            max(b[2] for b in sh_boxes),
                            max(b[3] for b in sh_boxes),
                        ),
                    )
                )

        elif archetype == "modern_prose":
            # Chapter/section heading + flowing Arabic body paragraphs
            hbox, y = _draw_rtl_block(
                draw,
                [rng.choice(SAMPLE_HEADINGS)],
                head_font,
                mx,
                w - mx,
                y,
                y + 120,
                align=rng.choice(("right", "center")),
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox))
                y += int(base_size * 0.6)
            for _ in range(rng.randint(3, 5)):
                para = self._paragraph(SAMPLE_SHARH_PARAS + list(self.corpus), rng, rng.randint(2, 3))
                lines = _wrap_rtl(draw, para, body_font, w - 2 * mx)
                tbox, y = _draw_rtl_block(draw, lines, body_font, mx, w - mx, y, body_bottom)
                if tbox:
                    anns.append(BoxAnn("text", tbox))
                    y += int(base_size * 0.5)

        elif archetype == "poetry_turath":
            hbox, y = _draw_rtl_block(
                draw, [rng.choice(SAMPLE_HEADINGS)], head_font, mx, w - mx, y, y + 100, align="center"
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox))
                y += int(base_size * 0.8)
            mid = w // 2
            gap = int(base_size * 1.4)
            verse_boxes = []
            for _ in range(rng.randint(4, 7)):
                r_half, l_half = rng.choice(SAMPLE_COUPLETS)
                rb, y1 = _draw_rtl_block(
                    draw, [r_half], body_font, mid + gap // 2, w - mx, y, body_bottom, align="center"
                )
                lb, y2 = _draw_rtl_block(draw, [l_half], body_font, mx, mid - gap // 2, y, body_bottom, align="center")
                if rb and lb:
                    verse_boxes.extend([rb, lb])
                    y = max(y1, y2) + int(base_size * 0.35)
            if verse_boxes:
                anns.append(
                    BoxAnn(
                        "text",
                        (
                            min(b[0] for b in verse_boxes),
                            min(b[1] for b in verse_boxes),
                            max(b[2] for b in verse_boxes),
                            max(b[3] for b in verse_boxes),
                        ),
                    )
                )

        elif archetype == "table_figure":
            # Intro text + ruled RTL table with caption + simple figure diagram with caption
            para = self._paragraph(SAMPLE_SHARH_PARAS, rng, 1)
            tbox, y = _draw_rtl_block(
                draw, _wrap_rtl(draw, para, body_font, w - 2 * mx), body_font, mx, w - mx, y, body_bottom
            )
            if tbox:
                anns.append(BoxAnn("text", tbox))
                y += int(base_size * 0.8)

            cbox, y = _draw_rtl_block(
                draw, ["جدول (١): مقارنة بين القراءات والمصادر"], note_font, mx, w - mx, y, body_bottom, align="center"
            )
            if cbox:
                anns.append(BoxAnn("caption", cbox))
                y += 10

            # Draw a 4x3 ruled RTL table
            n_rows, n_cols = 4, 3
            row_h = int(base_size * 2.0)
            col_w = (w - 2 * mx) // n_cols
            ty0, ty1 = y, min(body_bottom - 20, y + n_rows * row_h)
            if ty1 - ty0 >= 3 * row_h:
                table_data = [
                    ["المصدر", "المؤلف", "الطبعة"],
                    ["صحيح البخاري", "الإمام البخاري", "السلطانية ١٣١١ هـ"],
                    ["الألفية", "ابن مالك", "بولاق ١٢٩٣ هـ"],
                    ["المقدمة", "ابن خلدون", "دار الفكر ١٤٢٠ هـ"],
                ]
                _draw_simple_grid(draw, mx, ty0, mx + n_cols * col_w, ty0 + n_rows * row_h, table_data, note_font)
                anns.append(BoxAnn("table", (mx, ty0, mx + n_cols * col_w, ty0 + n_rows * row_h)))
                y = ty0 + n_rows * row_h + int(base_size * 0.9)

            # Simple schematic box diagram (picture) + caption if room remains
            if body_bottom - y > 240:
                px0, px1 = mx + int((w - 2 * mx) * 0.15), w - mx - int((w - 2 * mx) * 0.15)
                py0, py1 = y, min(body_bottom - 60, y + 180)
                draw.rectangle((px0, py0, px1, py1), fill=(242, 242, 242), outline=(60, 60, 60), width=2)
                draw.ellipse((px0 + 30, py0 + 25, px0 + 150, py1 - 25), outline=(40, 40, 40), width=2)
                draw.rectangle((px1 - 170, py0 + 35, px1 - 30, py1 - 35), outline=(40, 40, 40), width=2)
                draw.line((px0 + 150, (py0 + py1) // 2, px1 - 170, (py0 + py1) // 2), fill=(40, 40, 40), width=2)
                anns.append(BoxAnn("picture", (px0, py0, px1, py1)))
                cap_box, _ = _draw_rtl_block(
                    draw, ["شكل (١): مخطط توضيحي للأقسام"], note_font, mx, w - mx, py1 + 8, body_bottom, align="center"
                )
                if cap_box:
                    anns.append(BoxAnn("caption", cap_box))

        elif archetype == "academic_two_column":
            # Heading spanning both columns, then RTL right column followed by left column,
            # with a small chart + caption at the bottom of the left column.
            hbox, y = _draw_rtl_block(
                draw, [rng.choice(SAMPLE_HEADINGS)], head_font, mx, w - mx, y, y + 120, align="center"
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox, order_col=0))
                y += int(base_size * 0.6)
            mid = (mx + (w - mx)) // 2
            gutter = int(base_size * 1.4)
            right_x0, right_x1 = mid + gutter // 2, w - mx
            left_x0, left_x1 = mx, mid - gutter // 2
            draw.line((mid, y + 4, mid, body_bottom), fill=(120, 120, 120), width=1)
            cur_y = y + 4
            for _ in range(rng.randint(2, 3)):
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, rng.randint(1, 2))
                tbox, cur_y = _draw_rtl_block(
                    draw,
                    _wrap_rtl(draw, para, body_font, right_x1 - right_x0 - 6),
                    body_font,
                    right_x0 + 3,
                    right_x1 - 3,
                    cur_y,
                    body_bottom,
                )
                if tbox:
                    anns.append(BoxAnn("text", tbox, order_col=0))
                    cur_y += int(base_size * 0.45)
                else:
                    break
            cur_y = y + 4
            for _ in range(rng.randint(2, 3)):
                para = self._paragraph(SAMPLE_SHARH_PARAS + list(self.corpus), rng, rng.randint(1, 2))
                tbox, cur_y = _draw_rtl_block(
                    draw,
                    _wrap_rtl(draw, para, body_font, left_x1 - left_x0 - 6),
                    body_font,
                    left_x0 + 3,
                    left_x1 - 3,
                    cur_y,
                    body_bottom,
                )
                if tbox:
                    anns.append(BoxAnn("text", tbox, order_col=1))
                    cur_y += int(base_size * 0.45)
                else:
                    break
            if body_bottom - cur_y > 190:
                span = left_x1 - left_x0
                px0, px1 = left_x0 + int(span * 0.10), left_x1 - int(span * 0.10)
                py0, py1 = cur_y + 10, min(body_bottom - 55, cur_y + 10 + int(span * 0.55))
                draw.rectangle((px0, py0, px1, py1), fill=(243, 244, 240), outline=(70, 70, 70), width=2)
                plot_x0, plot_x1 = px0 + 22, px1 - 18
                plot_y0, plot_y1 = py0 + 20, py1 - 22
                draw.line((plot_x0, plot_y1, plot_x1, plot_y1), fill=(55, 55, 55), width=2)
                draw.line((plot_x0, plot_y0, plot_x0, plot_y1), fill=(55, 55, 55), width=2)
                pts = [
                    (plot_x0 + int((plot_x1 - plot_x0) * i / 4), plot_y1 - int((plot_y1 - plot_y0) * v))
                    for i, v in enumerate((0.08, 0.25, 0.20, 0.55, 0.86))
                ]
                draw.line(pts, fill=(35, 95, 160), width=3)
                for px, py in pts:
                    draw.ellipse((px - 5, py - 5, px + 5, py + 5), fill=(35, 95, 160))
                anns.append(BoxAnn("picture", (px0, py0, px1, py1), order_col=1))
                cap_box, _ = _draw_rtl_block(
                    draw,
                    ["شكل (٣): منحنى النمو في العينة"],
                    note_font,
                    left_x0,
                    left_x1,
                    py1 + 8,
                    body_bottom,
                    align="center",
                )
                if cap_box:
                    anns.append(BoxAnn("caption", cap_box, order_col=1))

        elif archetype == "map_landscape":
            # Landscape map page: title, one whole map picture with scale/compass/legend, caption + note.
            hbox, y = _draw_rtl_block(
                draw, ["خريطة الموقع والمقاييس"], head_font, mx, w - mx, y, y + 90, align="center"
            )
            if hbox:
                anns.append(BoxAnn("title", hbox, order_col=0))
                y += int(base_size * 0.5)
            px0, px1 = mx, w - mx
            py0 = y + 8
            avail_h = max(180, body_bottom - py0 - int(base_size * 2.2))
            py1 = min(body_bottom - 70, py0 + int(min(avail_h, (w - 2 * mx) * 0.48)))
            if py1 - py0 >= 150:
                draw.rectangle((px0, py0, px1, py1), fill=(228, 238, 244), outline=(50, 70, 85), width=3)
                for gx in range(1, 8):
                    gxp = px0 + int((px1 - px0) * gx / 8)
                    draw.line((gxp, py0, gxp, py1), fill=(205, 219, 228), width=1)
                for gy in range(1, 5):
                    gyp = py0 + int((py1 - py0) * gy / 5)
                    draw.line((px0, gyp, px1, gyp), fill=(205, 219, 228), width=1)
                mw, mh = px1 - px0, py1 - py0
                land_a = [
                    (px0 + int(mw * 0.10), py0 + int(mh * 0.30)),
                    (px0 + int(mw * 0.30), py0 + int(mh * 0.12)),
                    (px0 + int(mw * 0.55), py0 + int(mh * 0.22)),
                    (px0 + int(mw * 0.62), py0 + int(mh * 0.48)),
                    (px0 + int(mw * 0.42), py0 + int(mh * 0.66)),
                    (px0 + int(mw * 0.18), py0 + int(mh * 0.58)),
                ]
                land_b = [
                    (px0 + int(mw * 0.66), py0 + int(mh * 0.58)),
                    (px0 + int(mw * 0.84), py0 + int(mh * 0.46)),
                    (px0 + int(mw * 0.92), py0 + int(mh * 0.68)),
                    (px0 + int(mw * 0.78), py0 + int(mh * 0.82)),
                    (px0 + int(mw * 0.64), py0 + int(mh * 0.76)),
                ]
                draw.polygon(land_a, fill=(198, 218, 184), outline=(70, 100, 70))
                draw.polygon(land_b, fill=(205, 222, 188), outline=(70, 100, 70))
                draw.line(
                    (px0 + int(mw * 0.10), py0 + int(mh * 0.30), px0 + int(mw * 0.55), py0 + int(mh * 0.22)),
                    fill=(150, 80, 55),
                    width=3,
                )
                draw.line(
                    (px0 + int(mw * 0.66), py0 + int(mh * 0.58), px0 + int(mw * 0.92), py0 + int(mh * 0.68)),
                    fill=(150, 80, 55),
                    width=3,
                )
                draw.ellipse(
                    (px0 + int(mw * 0.36), py0 + int(mh * 0.34), px0 + int(mw * 0.44), py0 + int(mh * 0.44)),
                    outline=(180, 50, 40),
                    width=3,
                )
                # Compass rose
                cx, cy = px1 - 78, py0 + 78
                draw.ellipse((cx - 36, cy - 36, cx + 36, cy + 36), fill=(250, 250, 246), outline=(60, 60, 60), width=2)
                draw.line((cx, cy - 28, cx, cy + 24), fill=(170, 30, 30), width=3)
                draw.polygon([(cx, cy - 30), (cx - 7, cy - 14), (cx + 7, cy - 14)], fill=(170, 30, 30))
                # Scale bar + legend panel inside the map picture (single asset)
                lx0, ly0 = px0 + 18, py1 - 68
                lx1, ly1 = lx0 + min(270, int(mw * 0.36)), py1 - 16
                draw.rectangle((lx0, ly0, lx1, ly1), fill=(252, 252, 248), outline=(70, 70, 70), width=1)
                sb_x0, sb_x1 = lx0 + 14, lx1 - 14
                sb_y = ly1 - 24
                draw.line((sb_x0, sb_y, sb_x1, sb_y), fill=(35, 35, 35), width=3)
                for k in range(4):
                    tx = sb_x0 + int((sb_x1 - sb_x0) * k / 3)
                    draw.line((tx, sb_y - 5, tx, sb_y + 5), fill=(35, 35, 35), width=2)
                _draw_rtl_block(
                    draw,
                    ["مقياس الرسم: ٠ — ١٠ كم"],
                    note_font,
                    lx0 + 6,
                    lx1 - 6,
                    ly0 + 3,
                    sb_y - 3,
                    leading=1.0,
                    align="center",
                )
                anns.append(BoxAnn("picture", (px0, py0, px1, py1), order_col=0))
                cap_box, y = _draw_rtl_block(
                    draw,
                    ["شكل (٤): خريطة توضيحية مع مقياس رسم واتجاه الشمال"],
                    note_font,
                    mx,
                    w - mx,
                    py1 + 8,
                    body_bottom,
                    align="center",
                )
                if cap_box:
                    anns.append(BoxAnn("caption", cap_box, order_col=0))
                if body_bottom - y > 70:
                    para = self._paragraph(SAMPLE_SHARH_PARAS, rng, 1)
                    tbox, y = _draw_rtl_block(
                        draw,
                        _wrap_rtl(draw, para, body_font, w - 2 * mx),
                        body_font,
                        mx,
                        w - mx,
                        y + 10,
                        body_bottom,
                    )
                    if tbox:
                        anns.append(BoxAnn("text", tbox, order_col=1))

        elif archetype == "index_page":
            # Book index page: title + list of document_index entries with dotted leaders/pages.
            hbox, y = _draw_rtl_block(draw, ["فهرس المحتويات"], head_font, mx, w - mx, y, y + 100, align="center")
            if hbox:
                anns.append(BoxAnn("title", hbox))
                y += int(base_size * 0.8)
            entries = [
                ("المقدمة", "٣"),
                ("الباب الأول: أصول القراءة والتشكيل", "١٥"),
                ("الباب الثاني: الجداول والخرائط", "٤٢"),
                ("الفصل الثالث: الوثائق الأكاديمية", "٧٨"),
                ("الفصل الرابع: النماذج والاستمارات", "١١٠"),
                ("الملاحق والفهارس", "١٤٥"),
                ("المصادر والمراجع", "١٧٢"),
            ]
            for idx, (entry, pno) in enumerate(entries):
                if y + int(base_size * 2.0) > body_bottom:
                    break
                row_text = f"{entry}   ....   {pno}"
                tbox, y = _draw_rtl_block(
                    draw, [row_text], body_font, mx, w - mx, y, body_bottom, leading=1.35
                )
                if tbox:
                    anns.append(BoxAnn("document_index", tbox))
                    y += int(base_size * 0.35)
                else:
                    break
            if body_bottom - y > int(base_size * 2.5):
                tbox, y = _draw_rtl_block(
                    draw,
                    ["ملاحظة: أرقام الصفحات مطبوعة كما وردت في الأصل دون إعادة ترقيم."],
                    note_font,
                    mx,
                    w - mx,
                    y,
                    body_bottom,
                )
                if tbox:
                    anns.append(BoxAnn("text", tbox))

        elif archetype == "form_page":
            # Form page: heading, intro, one outer form frame with fields/checkboxes + note.
            hbox, y = _draw_rtl_block(
                draw, ["استمارة تسجيل البيانات"], head_font, mx, w - mx, y, y + 100, align="center"
            )
            if hbox:
                anns.append(BoxAnn("section_header", hbox))
                y += int(base_size * 0.5)
            intro = "يرجى تعبئة الحقول التالية بوضوح واستخدام الحبر الأزرق أو الأسود."
            tbox, y = _draw_rtl_block(
                draw, _wrap_rtl(draw, intro, body_font, w - 2 * mx), body_font, mx, w - mx, y, body_bottom
            )
            if tbox:
                anns.append(BoxAnn("text", tbox))
                y += int(base_size * 0.6)
            fx0, fx1 = mx, w - mx
            fy0 = y + 8
            fy1 = min(body_bottom - 40, fy0 + int(max(240, (body_bottom - y) * 0.68)))
            if fy1 - fy0 > 220:
                draw.rectangle((fx0, fy0, fx1, fy1), fill=(252, 252, 248), outline=(55, 55, 55), width=2)
                labels = ["الاسم الكامل", "رقم الهوية", "تاريخ الميلاد", "العنوان", "جهة الاتصال", "الملاحظات"]
                field_h = max(34, (fy1 - fy0 - 20) // len(labels))
                label_w = int((fx1 - fx0) * 0.30)
                for i, lbl in enumerate(labels):
                    ry = fy0 + 10 + i * field_h
                    if ry + field_h > fy1 - 6:
                        break
                    _draw_rtl_block(
                        draw,
                        [lbl],
                        note_font,
                        fx1 - label_w - 8,
                        fx1 - 10,
                        ry,
                        ry + field_h,
                        leading=1.05,
                        align="right",
                    )
                    draw.line(
                        (fx0 + 18, ry + field_h - 12, fx1 - label_w - 16, ry + field_h - 12),
                        fill=(110, 110, 110),
                        width=1,
                    )
                # Two checkbox glyphs inside the last field (decorative; outer form is one asset).
                last_ry = fy0 + 10 + (len(labels) - 1) * field_h
                if last_ry + field_h <= fy1 - 6:
                    cb_y = last_ry + max(8, field_h // 3)
                    for j in range(2):
                        cbx = fx0 + 28 + j * 62
                        draw.rectangle((cbx, cb_y, cbx + 20, cb_y + 20), outline=(40, 40, 40), width=2)
                        if j == 0:
                            draw.line((cbx + 4, cb_y + 10, cbx + 9, cb_y + 16, cbx + 17, cb_y + 4), fill=(30, 30, 30), width=2)
                anns.append(BoxAnn("form", (fx0, fy0, fx1, fy1), order_col=0))
                y = fy1 + int(base_size * 0.6)
            if body_bottom - y > 50:
                tbox, y = _draw_rtl_block(
                    draw,
                    _wrap_rtl(
                        draw,
                        "تحفظ النسخة الأصلية من الاستمارة لدى الجهة المختصة، ولا يُسمح بتعديل الحقول المطبوعة.",
                        note_font,
                        w - 2 * mx,
                    ),
                    note_font,
                    mx,
                    w - mx,
                    y,
                    body_bottom,
                )
                if tbox:
                    anns.append(BoxAnn("text", tbox, order_col=1))

        elif archetype == "landscape_tables":
            # R-001-style synthetic landscape page: frame, wide merged-header table on top,
            # then right table, centre text block, left table (RTL reading order).
            draw.rectangle((mx - 14, max(2, y - 8), w - mx + 14, footer_top - 8), outline=(50, 50, 50), width=2)
            draw.rectangle((mx - 9, max(2, y - 3), w - mx + 9, footer_top - 13), outline=(80, 80, 80), width=1)
            hbox, y = _draw_rtl_block(
                draw, ["الجدول الأسبوعي لتنظيم الأعمال"], head_font, mx, w - mx, y, y + 90, align="center"
            )
            if hbox:
                anns.append(BoxAnn("title", hbox, order_col=0))
                y += int(base_size * 0.35)
            top_y0 = y + 8
            top_h = int((body_bottom - top_y0) * 0.48)
            if top_h >= 160:
                top_rows = [
                    ["اليوم", "المهمة الرئيسية", "المسؤول", "الوقت", "الملاحظة", "الحالة"],
                    ["السبت", "مراجعة الخطة", "فريق التحرير", "٨:٠٠", "مكتمل", "تم"],
                    ["الأحد", "تدقيق الجداول", "سارة", "٩:٣٠", "قيد العمل", "جار"],
                    ["الاثنين", "اختبار التصدير", "أحمد", "١١:٠٠", "بانتظار المراجعة", "انتظار"],
                ]
                _draw_simple_grid(
                    draw, mx, top_y0, w - mx, top_y0 + top_h, top_rows, note_font, header_rows=1, rtl_columns=True
                )
                anns.append(BoxAnn("table", (mx, top_y0, w - mx, top_y0 + top_h), order_col=0))
                cap_box, y = _draw_rtl_block(
                    draw,
                    ["جدول (٢): توزيع المهام الأسبوعية حسب الأيام"],
                    note_font,
                    mx,
                    w - mx,
                    top_y0 + top_h + 6,
                    body_bottom,
                    align="center",
                )
                if cap_box:
                    anns.append(BoxAnn("caption", cap_box, order_col=0))
                    y += 6
            if body_bottom - y > 170:
                gap = int(base_size * 0.9)
                table_w = int((w - 2 * mx) * 0.30)
                right_x0, right_x1 = w - mx - table_w, w - mx
                left_x0, left_x1 = mx, mx + table_w
                center_x0, center_x1 = left_x1 + gap, right_x0 - gap
                by0 = y
                by1 = min(body_bottom, y + int((body_bottom - y) * 0.92))
                small_rows = [
                    ["البند", "القيمة"],
                    ["المهام", "١٢"],
                    ["المكتمل", "٧"],
                    ["المتبقي", "٥"],
                ]
                _draw_simple_grid(draw, right_x0, by0, right_x1, by1, small_rows, note_font, header_rows=1)
                anns.append(BoxAnn("table", (right_x0, by0, right_x1, by1), order_col=1))
                para = self._paragraph(SAMPLE_SHARH_PARAS, rng, 1)
                tb, _ = _draw_rtl_block(
                    draw,
                    _wrap_rtl(draw, para, note_font, center_x1 - center_x0),
                    note_font,
                    center_x0,
                    center_x1,
                    by0 + 4,
                    by1,
                    leading=1.25,
                )
                if tb:
                    anns.append(BoxAnn("text", tb, order_col=2))
                _draw_simple_grid(draw, left_x0, by0, left_x1, by1, small_rows, note_font, header_rows=1)
                anns.append(BoxAnn("table", (left_x0, by0, left_x1, by1), order_col=3))

        # Footnote separator rule + footnotes
        if has_footnotes:
            rule_y = body_bottom + 10
            rule_len = int((w - 2 * mx) * rng.uniform(0.22, 0.38))
            draw.line((w - mx - rule_len, rule_y, w - mx, rule_y), fill=(35, 35, 35), width=2)
            fn_y = rule_y + 12
            fn_boxes = []
            for note in rng.sample(SAMPLE_FOOTNOTES, k=rng.randint(1, len(SAMPLE_FOOTNOTES))):
                nlines = _wrap_rtl(draw, note, note_font, w - 2 * mx)
                nb, fn_y = _draw_rtl_block(draw, nlines, note_font, mx, w - mx, fn_y, footer_top - 8, leading=1.3)
                if nb:
                    fn_boxes.append(nb)
                    fn_y += 4
            if fn_boxes:
                anns.append(
                    BoxAnn(
                        "footnote",
                        (
                            min(b[0] for b in fn_boxes),
                            min(b[1] for b in fn_boxes),
                            max(b[2] for b in fn_boxes),
                            max(b[3] for b in fn_boxes),
                        ),
                    )
                )

        rgb, degraded_anns = _degrade_page(np.asarray(canvas, dtype=np.uint8), anns, rng)
        return rgb, degraded_anns, archetype


def draw_debug_boxes(rgb: np.ndarray, anns: list[BoxAnn]) -> Image.Image:
    vis = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(vis)
    for a in anns:
        color = CLASS_COLORS.get(a.label, (0, 128, 128))
        draw.rectangle(a.box, outline=color, width=3)
        draw.text((a.box[0] + 4, max(0, a.box[1] - 14)), a.label, fill=color)
    return vis


def build_page_annotations(
    image_id: int,
    anns: list[BoxAnn],
    ann_id_start: int,
    label_to_id: dict[str, int],
) -> tuple[list[dict], dict[str, str], list[dict], int]:
    """Convert rendered ``BoxAnn`` objects into COCO annotations + validated relation edges."""
    page_records: list[dict] = []
    page_elements: dict[str, str] = {}
    ann_id = ann_id_start
    for a in anns:
        x0, y0, x1, y1 = a.box
        bw, bh = x1 - x0, y1 - y0
        if bw <= 1 or bh <= 1 or a.label not in label_to_id:
            continue
        element_id = f"p{image_id}:a{ann_id:06d}"
        record = {
            "id": ann_id,
            "image_id": image_id,
            "element_id": element_id,
            "category_id": label_to_id[a.label],
            "bbox": [round(x0, 2), round(y0, 2), round(bw, 2), round(bh, 2)],
            "polygon": polygon_from_box((round(x0, 2), round(y0, 2), round(x0 + bw, 2), round(y0 + bh, 2))),
            "area": round(bw * bh, 2),
            "iscrowd": 0,
            "_label": a.label,
            "_order_col": int(a.order_col),
        }
        page_records.append(record)
        page_elements[element_id] = a.label
        ann_id += 1
    ordered = sorted(
        page_records,
        key=lambda r: _synthetic_reading_order_key(
            r["_label"],
            (r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2], r["bbox"][1] + r["bbox"][3]),
            order_col=r.get("_order_col", 0),
        ),
    )
    for rank, record in enumerate(ordered, start=1):
        record["reading_order"] = rank
    relations = _synthetic_relations(image_id, page_records)
    for record in page_records:
        record.pop("_label", None)
        record.pop("_order_col", None)
    return page_records, page_elements, relations, ann_id


def generate_coco_dataset(
    out_dir: Path,
    count: int,
    *,
    fonts_dir: Path | None = None,
    corpus_path: Path | None = None,
    seed: int = 0,
    save_debug: bool = False,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(exist_ok=True)
    dbg_dir = out_dir / "debug"
    if save_debug:
        dbg_dir.mkdir(exist_ok=True)

    synth = TurathPageSynthesizer(fonts_dir=fonts_dir, corpus_path=corpus_path)
    rng = random.Random(seed)
    label_to_id = {name: i + 1 for i, name in enumerate(TURATH_LAYOUT_LABELS)}
    coco = {
        "layout_schema_version": LAYOUT_SCHEMA_VERSION,
        "categories": coco_categories(),
        "images": [],
        "annotations": [],
        "relations": [],
        "reading_order_rule": "page_header -> main body ordered by explicit column/sequence index then top-to-bottom (RTL ties) -> marginalia -> footnote -> page_footer",
        "relation_conventions": {
            "figure_caption": "caption linked to nearest horizontally overlapping picture/table within 4 caption heights",
            "footnote_reference": "footnote linked to nearest preceding main-text block above it (synthetic convention, no printed marker)",
        },
    }
    all_elements: dict[str, str] = {}
    ann_id = 1
    for k in range(count):
        rgb, anns, archetype = synth.render_page(rng, page_num=k + 1)
        h, w = rgb.shape[:2]
        fname = f"page_{k:06d}.jpg"
        Image.fromarray(rgb).save(img_dir / fname, quality=90)
        if save_debug and k < 10:
            draw_debug_boxes(rgb, anns).save(dbg_dir / f"page_{k:06d}_{archetype}.png")
        coco["images"].append({"id": k + 1, "file_name": fname, "width": w, "height": h, "archetype": archetype})
        page_records, page_elements, page_relations, ann_id = build_page_annotations(
            k + 1, anns, ann_id, label_to_id
        )
        all_elements.update(page_elements)
        coco["relations"].extend(page_relations)
        coco["annotations"].extend(page_records)

    validate_layout_relations(coco["relations"], all_elements)
    ann_path = out_dir / "annotations.json"
    ann_path.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    return ann_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic classical Arabic turath pages + COCO annotations.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--fonts-dir", type=Path, default=Path("data/fonts"))
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--debug", action="store_true", help="save box overlay PNGs for the first 10 pages")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    ann = generate_coco_dataset(
        args.out, args.count, fonts_dir=args.fonts_dir, corpus_path=args.corpus, seed=args.seed, save_debug=args.debug
    )
    print(f"wrote {ann}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
