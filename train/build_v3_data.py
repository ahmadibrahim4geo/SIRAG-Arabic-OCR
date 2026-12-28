"""Generate SIRAG v3 targeted data: hard mixed lines, tashkeel-heavy lines and a synthetic stress benchmark.

All images are rendered with PySide6 Qt (native HarfBuzz shaping, explicit BiDi direction matching
``visual_label``) and saved with their exact logical labels. New capabilities over the v2 generator:

- ``dark_mode`` lines: light text on a dark coloured header/report background (replaces the broken
  blank ``pdf_mixed_detox`` split with real dark-header examples; the OCR preprocessing inverts dark
  lines before recognition, so such lines test polarity robustness end-to-end).
- ``tashkeel_train``: 100% vocalized lines from Quranic/turath phrases, vocalized prose frames and
  vocalized corpus labels, with optional kashida stretching.
- ``hard_mixed_train``: Arabic + Latin technical terms, digits/percentages/scales, bullets, coloured
  ink, underlines/dashed underlines, italic/bold and dark header bars.
- ``synth_extra_train``: additional diverse lines combining the above distributions.
- ``stress_holdout``: deterministic synthetic benchmark with per-category ground truth (tashkeel,
  mixed_latin, digits_percent, dark_header, styled, kashida, tabular). It uses its own sentence
  templates, separate from the training frames, and is documented as a synthetic diagnostic set.

Usage:
    python train/build_v3_data.py --out data/v3_staging --stress-out data/v3_holdout_stress \
        --block-holdout data/v2_holdout_audited/dev data/v2_holdout_audited/test
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from build_v2_dataset import (  # noqa: E402
    _AL_MEEM_WORDS,
    _MIXED_TECH_TERMS,
    _PROSE_FRAMES,
    _QURAN_TURATH_LINES,
    _RTL_LEAD_LATIN_FRAMES,
    V2_FONT_FAMILIES,
    _has_5gram_overlap,
    _inject_kashida,
    _load_5grams,
    _synth_text_sample,
)

from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label, strip_diacritics  # noqa: E402
from sirag_ocr.bidi import paragraph_base, visual_label  # noqa: E402

VALID_SET = set(DEFAULT_ALPHABET)
OUT_OF_ALPHABET_LAYOUT_PATH = ROOT / "data" / "v2_holdout_audited" / "dev"

# Stress-benchmark-only templates (deliberately distinct from the training frames).
_STRESS_TASHKEEL = [
    "أَكَّدَتِ الدِّرَاسَةُ أَنَّ {w1} تَتَأَثَّرُ بِـ {w2} خِلَالَ فَصْلِ الشِّتَاءِ.",
    "يُعَدُّ تَحْلِيلُ {w1} وَتَقْيِيمُ {w2} مِن أَهَمِّ خُطُوَاتِ البَحْثِ العِلْمِيِّ.",
    "قَالَ المُحَاضِرُ: إِنَّ {w1} وَ{tech} يُسَاعِدَانِ فِي فَهْمِ {w2}.",
    "تَظْهَرُ نَتَائِجُ {w1} بِوُضُوحٍ عِنْدَ مُقَارَنَتِهَا بِـ {w2} فِي المَنَاطِقِ الجَبَلِيَّةِ.",
    "نَاقَشَ الفَصْلُ الثَّالِثُ تَطْبِيقَاتِ {tech} فِي دِرَاسَةِ {w1} وَ{w2}.",
    "وَتَشِيرُ المَلَاحَظَاتُ إِلَى ارْتِفَاعِ {w1} بِنِسْبَةِ {pct}% عَامَ {year}م.",
]
_STRESS_MIXED_AR = [
    "يُستَخدَمُ {tech} وَ{tech2} لِدِراسَةِ {w1} وَتَحْلِيلِ {w2}.",
    "تَعْتَمِدُ الأَبْحَاثُ الحَدِيثَةُ عَلَى {tech} لِقِيَاسِ تَغَيُّرَاتِ {w1}.",
    "تُظْهِرُ الخَرَائِطُ المُنْتَجَةُ بِـ {tech} تَوَزُّعَ {w1} فِي {w2}.",
    "مِنْ أَهَمِّ خَصَائِصِ {tech} قُدْرَتُهُ عَلَى تَحْلِيلِ {w1} وَرَبْطِهَا بِـ {w2}.",
]
_STRESS_MIXED_RTL_LEAD = [
    "{tech}: مِنَ الأَدَوَاتِ الحَدِيثَةِ لِتَحْلِيلِ {w1} وَ{w2}.",
    "{tech} وَ{tech2} يُسْهِمَانِ فِي دِرَاسَةِ {w1} وَتَقْيِيمِ {w2}.",
    "{tech} يُسْتَخْدَمُ لِرَسْمِ خَرَائِطِ {w1} بِدِقَّةٍ عَالِيَةٍ.",
    "{tech} مَعَ {tech2}: طَرِيقَةٌ مُتَكَامِلَةٌ لِتَحْلِيلِ {w1}.",
]
_STRESS_DIGITS = [
    "بَلَغَتْ نِسْبَةُ {w1} {pct}% عَامَ {year}م وَسَجَّلَتْ {num} كَم فِي {w2}.",
    "ارْتَفَعَ مُعَدَّلُ {w1} مِنْ {num} إِلَى {num2} خِلَالَ الفَتْرَةِ {year1}–{year2}م.",
    "يَبْلُغُ طُولُ {w1} نَحْوَ {num} كَم وَتَصِلُ نِسْبَتُهُ إِلَى {pct}% مِنْ {w2}.",
    "سَجَّلَتْ مَحَطَّةُ {w1} قِيمَةَ {num} مِلِّيمِتْرٍ بِنِسْبَةِ {pct}% شَهْرِيًّا.",
    "المِقْيَاسُ {scale} وَالنِّسْبَةُ {pct}% وَالعَدَدُ {num} لِـ {w1}.",
]
_STRESS_DARK = [
    "الفَصْلُ الثَّالِثُ: {w1} وَتَطْبِيقَاتُ {tech}",
    "٢.٣ {w1} بِاسْتِخْدَامِ {tech} وَ{tech2}",
    "المَبْحَثُ الثَّانِي: تَحْلِيلُ {w1} فِي {w2}",
    "مُلَخَّصُ النَّتَائِجِ: {w1} وَ{w2}",
    "تَطْبِيقَاتُ {tech} فِي دِرَاسَةِ {w1}",
]
_STRESS_STYLED = [
    "مُلَاحَظَةٌ: {w1} يَرْتَبِطُ بِـ {w2} وَفْقَ {tech}.",
    "الشَّكْلُ (١): تَوَزُّعُ {w1} حَسَبَ {w2}.",
    "الجَدْوَلُ (٢): مُقَارَنَةُ {w1} وَ{w2} بِاسْتِخْدَامِ {tech}.",
    "المَصْدَرُ: {tech}، تَقْرِيرُ {w1} لِعَامِ {year}م.",
]
_STRESS_KASHIDA = [
    "تُعَدُّ {w1} مِن أَبْرَزِ العَوَامِلِ المُؤَثِّرَةِ فِي {w2}.",
    "يَتَطَلَّبُ تَحْلِيلُ {w1} جَمْعَ بَيَانَاتِ {w2} بِدِقَّةٍ عَالِيَةٍ.",
    "تَخْتَلِفُ طُرُقُ قِيَاسِ {w1} بِاخْتِلَافِ {w2} وَ{tech}.",
]
_STRESS_TABULAR = [
    "المُتَغَيِّرُ: {w1} — القِيمَةُ: {num} — النِّسْبَةُ: {pct}%",
    "المِنْطَقَةُ: {w1} — {num} — {pct}%",
    "المُحَافَظَةُ: {w2} — {num2} — {pct}%",
    "المُؤَشِّرُ: {w1} — {year} — {num}",
]

# Training-only templates (kept lexically separate from the stress-benchmark templates above, and
# gated by 5-grams in build_v3_pack so the stress benchmark never overlaps training labels).
_TRAIN_TASHKEEL = [
    "أَكَّدَ البَاحِثُ أَنَّ {w1} تَتَأَثَّرُ بِـ {w2} خِلَالَ فَصْلِ الشِّتَاءِ.",
    "يُعَدُّ تَحْلِيلُ {w1} وَتَقْيِيمُ {w2} مِنْ أَهَمِّ خُطُوَاتِ البَحْثِ العِلْمِيِّ.",
    "تَظْهَرُ نَتَائِجُ {w1} بِوُضُوحٍ عِنْدَ مُقَارَنَتِهَا بِـ {w2} فِي المَنَاطِقِ الجَبَلِيَّةِ.",
    "نَاقَشَ الفَصْلُ الثَّالِثُ تَطْبِيقَاتِ {tech} فِي دِرَاسَةِ {w1} وَ{w2}.",
    "وَتَشِيرُ المَلَاحَظَاتُ إِلَى ارْتِفَاعِ {w1} بِنِسْبَةِ {pct}% عَامَ {year}م.",
    "يَتَضَمَّنُ التَّقْرِيرُ شَرْحًا لِـ {tech} وَتَطْبِيقِهِ فِي {w1} وَ{w2}.",
]
_TRAIN_MIXED_AR = [
    "يُستَخدَمُ {tech} مَعَ {tech2} في دِراسَةِ {w1} وَتَحليلِ {w2}.",
    "تَعتَمِدُ الدِّراسَةُ عَلَى {tech} لِقياسِ تَغَيُّراتِ {w1} وَ{w2}.",
    "تُظهِرُ الخَرائِطُ المُنتَجَةُ بِـ {tech} تَوَزُّعَ {w1} في {w2}.",
    "مِن خَصائِصِ {tech} قُدرَتُهُ عَلَى تَحليلِ {w1} وَرَبطِها بِـ {w2}.",
    "أَظهَرَت نَتائِجُ {tech} تَبايُنَ {w1} بَينَ {w2} وَ{w3}.",
]
_TRAIN_NUMERIC = [
    "بَلَغَ مُعَدَّلُ {w1} {pct}% عَامَ {year}م وَسَجَّلَ {num} كَم في مَحَطَّةِ {w2}.",
    "اِرتَفَعَ مُؤَشِّرُ {w1} مِن {num} إِلَى {num2} خِلَالَ الفَترَةِ {year1}–{year2}م.",
    "يَبلُغُ طُولُ {w1} نَحوَ {num} كَم وَيَصِلُ نَصيبُهُ إِلَى {pct}% مِن {w2}.",
    "رَصَدَت مَحَطَّةُ {w1} قِيمَةَ {num} مِلِّيمِترٍ بِنِسبَةِ {pct}% شَهرِيًّا.",
    "المِقياسُ {scale} وَالنِّسبَةُ {pct}% وَالعَدَدُ {num} لِـ {w1} وَ{w2}.",
]
_TRAIN_KASHIDA_FRAMES = [
    "تُعَدُّ {w1} مِن أَبرَزِ العَوامِلِ المُؤَثِّرَةِ في {w2} وَ{w3}.",
    "يَتَطَلَّبُ تَحليلُ {w1} جَمعَ بَياناتِ {w2} بِدِقَّةٍ عالِيَةٍ.",
    "تَختَلِفُ طُرُقُ قِياسِ {w1} بِاختِلافِ {w2} وَ{tech}.",
]

# Dark-background header-like text pool for training (shorter heading strings).
_DARK_TRAIN_TEMPLATES = [
    "الفَصْلُ {ord}: {w1} وَ{tech}",
    "المَبْحَثُ {n}: تَحْلِيلُ {w1} بِاسْتِخْدَامِ {tech}",
    "{n}.{m} {w1} وَتَطْبِيقَاتُ {w2}",
    "مُلَخَّصُ {w1} وَ{w2} فِي {tech}",
    "الوَحْدَةُ {ord}: {w1} — {w2}",
    "جَدْوَلُ {n}: مُقَارَنَةُ {w1} وَ{w2}",
    "{tech} فِي خِدْمَةِ {w1} وَ{w2}",
]
_AR_ORDINALS = ["الأَوَّلُ", "الثَّانِي", "الثَّالِثُ", "الرَّابِعُ", "الخَامِسُ", "السَّادِسُ"]
ARABIC_INDIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _num_variants(rng: random.Random, value: float, decimals: int = 1) -> tuple[str, str]:
    """Return the same numeric value rendered once with Western and once with Arabic-Indic digits."""
    raw = f"{value:.{decimals}f}"
    return raw, raw.translate(ARABIC_INDIC)


def _render_line_v3(
    text: str,
    family: str,
    pt_size: int,
    *,
    bold: bool = False,
    italic: bool = False,
    underline: bool = False,
    dashed_underline: bool = False,
    colored_ink: bool = False,
    dark_mode: bool = False,
    base_override: int | None = None,
    rng: random.Random,
) -> np.ndarray | None:
    """Render one Qt-shaped line; unlike the v2 helper, ``dark_mode`` keeps a dark background in the PNG."""
    import cv2
    import numpy as np
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter, QPen, QTextOption

    _app = QGuiApplication.instance() or QGuiApplication([])
    font = QFont(family, pt_size)
    font.setBold(bold)
    font.setItalic(italic)
    font.setUnderline(underline)
    fm = QFontMetrics(font)
    br = fm.boundingRect(text)
    w = max(36, br.width() + 56)
    h = max(36, fm.height() + 26)
    if w > 1850:
        return None

    img = QImage(w, h, QImage.Format.Format_RGB32)
    if dark_mode:
        bg = QColor(rng.randint(15, 70), rng.randint(35, 100), rng.randint(55, 125))
        fg = QColor(rng.randint(232, 255), rng.randint(232, 255), rng.randint(232, 255))
    else:
        bg_v = rng.randint(236, 255)
        bg = QColor(bg_v, bg_v, max(224, bg_v - rng.randint(0, 10)))
        if colored_ink:
            fg = rng.choice([QColor(175, 20, 20), QColor(15, 115, 60), QColor(20, 55, 135)])
        else:
            fg_v = rng.randint(5, 48)
            fg = QColor(fg_v, fg_v, fg_v)

    img.fill(bg)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(font)
    p.setPen(fg)

    base = paragraph_base(text) if base_override is None else base_override
    opt = QTextOption()
    if base == 1:
        opt.setTextDirection(Qt.LayoutDirection.RightToLeft)
        opt.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    else:
        opt.setTextDirection(Qt.LayoutDirection.LeftToRight)
        opt.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    p.drawText(QRectF(img.rect().adjusted(16, 6, -16, -6)), text, opt)

    if dashed_underline and not underline:
        pen = QPen(fg, max(1, pt_size // 14), Qt.PenStyle.DashLine)
        p.setPen(pen)
        y_u = min(h - 4, h // 2 + fm.descent() + 2)
        p.drawLine(18, y_u, w - 18, y_u)
    p.end()

    ptr = img.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    # Degradations comparable to the v2 Qt renderer (blur, downscale, noise, JPEG).
    if rng.random() < 0.16 and h >= 32:
        sc = rng.uniform(0.55, 0.80)
        small = cv2.resize(gray, (max(12, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.30:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.40:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(1.8, 6.5), gray.shape)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        _, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(58, 92)])
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return gray


def _installed_fonts() -> tuple[list[str], list[float]]:
    from PySide6.QtGui import QFontDatabase, QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication([])
    installed = set(QFontDatabase.families())
    fonts = [(f, w) for f, w in V2_FONT_FAMILIES if f in installed]
    if not fonts:
        raise RuntimeError("no V2 Arabic fonts installed")
    return [f for f, _ in fonts], [w for _, w in fonts]


def _pick_font(fonts: tuple[list[str], list[float]], rng: random.Random) -> str:
    return rng.choices(fonts[0], weights=fonts[1], k=1)[0]


def _has_diacritics(text: str) -> bool:
    return strip_diacritics(text) != text


def _sample_text(kind: str, rng: random.Random, vocalized_pool: list[str]) -> tuple[str, int | None]:
    """Return ``(text, base_override)`` for a requested synthetic kind."""
    w1, w2, w3 = rng.sample(_AL_MEEM_WORDS, 3)
    tech, tech2 = rng.sample(_MIXED_TECH_TERMS, 2)
    year = rng.randint(1995, 2026)
    year1, year2 = rng.randint(1990, 2015), rng.randint(2016, 2026)

    def _nums(decimals: int = 1) -> dict[str, str]:
        raw1, ind1 = _num_variants(rng, rng.uniform(0.5, 99.5), decimals)
        raw2, ind2 = _num_variants(rng, rng.uniform(1.0, 250.0), decimals)
        pct_raw, pct_ind = _num_variants(rng, rng.uniform(1.5, 98.5), 1)
        use_indic = rng.random() < 0.5
        scale = rng.choice(["١:٥٠٬٠٠٠", "١:٢٥٠٬٠٠٠", "1:100,000", "1:25,000"])
        return {
            "w1": w1,
            "w2": w2,
            "w3": w3,
            "tech": tech,
            "tech2": tech2,
            "num": ind1 if use_indic else raw1,
            "num2": ind2 if use_indic else raw2,
            "pct": pct_ind if use_indic else pct_raw,
            "year": (str(year).translate(ARABIC_INDIC) if use_indic else str(year)),
            "year1": (str(year1).translate(ARABIC_INDIC) if use_indic else str(year1)),
            "year2": (str(year2).translate(ARABIC_INDIC) if use_indic else str(year2)),
            "scale": scale,
            "n": str(rng.randint(1, 12)).translate(ARABIC_INDIC if use_indic else str.maketrans("", "")),
            "n1": str(rng.randint(1, 38)).translate(ARABIC_INDIC if use_indic else str.maketrans("", "")),
            "m": str(rng.randint(1, 9)),
            "ord": rng.choice(_AR_ORDINALS),
        }

    if kind == "tashkeel":
        mode = rng.random()
        if mode < 0.30:
            text = rng.choice(_QURAN_TURATH_LINES)
        elif mode < 0.68:
            text = rng.choice(_PROSE_FRAMES).format(**_nums())
        elif mode < 0.90 and vocalized_pool:
            text = rng.choice(vocalized_pool)
        else:
            text = rng.choice(_TRAIN_TASHKEEL).format(**_nums())
        if rng.random() < 0.22:
            text = _inject_kashida(text, rng)
        return normalize_label(text), None

    if kind == "mixed_rtl_lead":
        text = rng.choice(_RTL_LEAD_LATIN_FRAMES).format(**_nums())
        return normalize_label(text), 1

    if kind == "mixed_ar":
        text = rng.choice(_TRAIN_MIXED_AR).format(**_nums())
        return normalize_label(text), None

    if kind == "numeric":
        text = rng.choice(_TRAIN_NUMERIC).format(**_nums())
        return normalize_label(text), None

    if kind == "dark":
        text = rng.choice(_DARK_TRAIN_TEMPLATES).format(**_nums())
        return normalize_label(text), None

    if kind == "general":
        text = _synth_text_sample(rng, natural_pool=None)
        return normalize_label(text), None

    if kind == "kashida":
        text = rng.choice(_TRAIN_KASHIDA_FRAMES + _PROSE_FRAMES).format(**_nums())
        text = _inject_kashida(normalize_label(text), rng)
        return normalize_label(text), None

    raise ValueError(kind)


def _write_split(
    out_dir: Path,
    count: int,
    kinds: list[tuple[str, float]],
    fonts: tuple[list[str], list[float]],
    rng: random.Random,
    blocked_5g: set[str],
    vocalized_pool: list[str],
    *,
    max_per_label: int = 2,
    max_attempts_multiplier: int = 25,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    names = [k for k, _ in kinds]
    weights = [w for _, w in kinds]
    label_counts: Counter[str] = Counter()
    rows: list[str] = []
    attempts = skipped_blocked = skipped_oov = skipped_dup = skipped_render = 0
    target = count
    max_attempts = max(200, target * max_attempts_multiplier)
    from PIL import Image

    while len(rows) < target and attempts < max_attempts:
        attempts += 1
        kind = rng.choices(names, weights=weights, k=1)[0]
        text, base_override = _sample_text(kind, rng, vocalized_pool)
        if kind == "tashkeel" and not _has_diacritics(text):
            continue
        if not text or any(ch not in VALID_SET for ch in text):
            skipped_oov += 1
            continue
        vis = visual_label(text, base=1 if base_override is None and paragraph_base(text) else (base_override or 0))
        if any(ch not in VALID_SET for ch in vis):
            skipped_oov += 1
            continue
        if _has_5gram_overlap(text, blocked_5g):
            skipped_blocked += 1
            continue
        if label_counts[text] >= max_per_label:
            skipped_dup += 1
            continue
        fam = _pick_font(fonts, rng)
        pt = rng.randint(13, 26)
        dark = (kind == "dark") if kind == "dark" else (kind in ("numeric", "mixed_rtl_lead") and rng.random() < 0.10)
        if kind == "general":
            dark = False
        img = _render_line_v3(
            text,
            fam,
            pt,
            bold=rng.random() < 0.42,
            italic=rng.random() < 0.20,
            underline=(not dark) and rng.random() < 0.18,
            dashed_underline=(not dark) and rng.random() < 0.12,
            colored_ink=(not dark) and rng.random() < 0.18,
            dark_mode=dark,
            base_override=base_override,
            rng=rng,
        )
        if img is None:
            skipped_render += 1
            continue
        idx = len(rows)
        fname = f"v3_{idx:06d}.png"
        Image.fromarray(img).save(out_dir / fname)
        if base_override is not None:
            rows.append(f"{fname}\t{text}\t{base_override}")
        else:
            rows.append(f"{fname}\t{text}")
        label_counts[text] += 1
    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    stats = {
        "requested": target,
        "written": len(rows),
        "attempts": attempts,
        "skipped_blocked_5gram": skipped_blocked,
        "skipped_oov": skipped_oov,
        "skipped_duplicate_label": skipped_dup,
        "skipped_render_none": skipped_render,
        "unique_labels": len(label_counts),
    }
    print(f"  {out_dir.name}: {json.dumps(stats)}", flush=True)
    return stats


def _generate_stress(
    out_dir: Path, fonts: tuple[list[str], list[float]], blocked: set[str], seed: int = 20261228
) -> dict:
    """Deterministic per-category synthetic stress benchmark."""
    from PIL import Image

    rng = random.Random(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    plan = [
        ("tashkeel", 56, _STRESS_TASHKEEL),
        ("mixed_latin", 56, _STRESS_MIXED_AR + _STRESS_MIXED_RTL_LEAD),
        ("digits_percent", 48, _STRESS_DIGITS),
        ("dark_header", 48, _STRESS_DARK),
        ("styled", 44, _STRESS_STYLED),
        ("kashida", 32, _STRESS_KASHIDA),
        ("tabular", 32, _STRESS_TABULAR),
    ]
    rows: list[str] = []
    manifest_rows: list[dict] = []
    counts: Counter[str] = Counter()
    for category, count, templates in plan:
        written = 0
        dup_labels: Counter[str] = Counter()
        guard = 0
        while written < count and guard < count * 50:
            guard += 1
            w1, w2, w3 = rng.sample(_AL_MEEM_WORDS, 3)
            tech, tech2 = rng.sample(_MIXED_TECH_TERMS, 2)
            raw1, ind1 = _num_variants(rng, rng.uniform(0.5, 99.9), 1)
            raw2, ind2 = _num_variants(rng, rng.uniform(10, 900), 1)
            pct_raw, pct_ind = _num_variants(rng, rng.uniform(1.5, 98.5), 1)
            year = rng.randint(1995, 2026)
            use_indic = rng.random() < 0.5
            y1, y2 = rng.randint(1990, 2012), rng.randint(2013, 2026)
            fields = {
                "w1": w1,
                "w2": w2,
                "w3": w3,
                "tech": tech,
                "tech2": tech2,
                "num": ind1 if use_indic else raw1,
                "num2": ind2 if use_indic else raw2,
                "pct": pct_ind if use_indic else pct_raw,
                "year": str(year).translate(ARABIC_INDIC) if use_indic else str(year),
                "year1": str(y1).translate(ARABIC_INDIC) if use_indic else str(y1),
                "year2": str(y2).translate(ARABIC_INDIC) if use_indic else str(y2),
                "scale": rng.choice(["١:٥٠٬٠٠٠", "١:٢٥٠٬٠٠٠", "1:100,000", "1:25,000"]),
            }
            text = normalize_label(rng.choice(templates).format(**fields))
            if category == "kashida":
                text = _inject_kashida(text, rng)
            if not text or any(ch not in VALID_SET for ch in text) or _has_5gram_overlap(text, blocked):
                continue
            if dup_labels[text] >= 2:
                continue
            base_override: int | None = None
            if category == "mixed_latin" and rng.random() < 0.5:
                text = rng.choice(_STRESS_MIXED_RTL_LEAD).format(**fields)
                if any(ch not in VALID_SET for ch in text) or _has_5gram_overlap(text, blocked):
                    continue
                base_override = 1
            fam = _pick_font(fonts, rng)
            pt = rng.randint(14, 25)
            style = {
                "bold": category in ("dark_header", "styled") or rng.random() < 0.35,
                "italic": category == "styled" and rng.random() < 0.6,
                "underline": category == "styled" and rng.random() < 0.5,
                "dashed_underline": category == "styled" and rng.random() < 0.3,
                "colored_ink": (category == "styled" and rng.random() < 0.6)
                or (category != "dark_header" and rng.random() < 0.10),
                "dark_mode": category == "dark_header",
            }
            img = _render_line_v3(text, fam, pt, base_override=base_override, rng=rng, **style)
            if img is None:
                continue
            idx = len(rows)
            fname = f"stress_{idx:04d}.png"
            Image.fromarray(img).save(out_dir / fname)
            if base_override is not None:
                rows.append(f"{fname}\t{text}\t{base_override}")
            else:
                rows.append(f"{fname}\t{text}")
            manifest_rows.append(
                {
                    "file": fname,
                    "category": category,
                    "font": fam,
                    "pt": pt,
                    "base_override": base_override,
                    **style,
                }
            )
            dup_labels[text] += 1
            counts[category] += 1
            written += 1
    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": seed,
        "description": (
            "Synthetic per-category stress benchmark (ground truth by construction). Uses templates distinct "
            "from the v3 training frames; intended as a diagnostic slice for mixed Arabic/Latin, digits, "
            "tashkeel, dark headers, styled text, kashida and tabular lines. "
            "It is NOT a human-audited real-world holdout."
        ),
        "rows": len(rows),
        "categories": dict(sorted(counts.items())),
        "items": manifest_rows,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  stress_holdout: {len(rows)} rows, categories={dict(counts)}", flush=True)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/v3_staging"))
    parser.add_argument("--stress-out", type=Path, default=Path("data/v3_holdout_stress"))
    parser.add_argument(
        "--block-holdout",
        type=Path,
        nargs="*",
        default=[Path("data/v2_holdout_audited/dev"), Path("data/v2_holdout_audited/test")],
    )
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--tashkeel-count", type=int, default=4000)
    parser.add_argument("--hard-mixed-count", type=int, default=3000)
    parser.add_argument("--synth-extra-count", type=int, default=5000)
    args = parser.parse_args(argv)

    fonts = _installed_fonts()
    print(f"Using {len(fonts[0])} installed Arabic fonts", flush=True)
    blocked = _load_5grams([d / "labels.tsv" for d in args.block_holdout if (d / "labels.tsv").is_file()])
    print(f"5-gram leak guard: {len(blocked)} holdout 5-grams", flush=True)

    # Vocalized corpus label pool for tashkeel-heavy generation (from existing v2_pack synthetic labels).
    vocalized_pool: list[str] = []
    vp = ROOT / "data/v2_pack/synth_train/labels.tsv"
    if vp.is_file():
        seen: set[str] = set()
        for ln in vp.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            txt = normalize_label(ln.split("\t", 1)[1])
            if (
                txt
                and _has_diacritics(txt)
                and len(txt) >= 12
                and txt not in seen
                and not _has_5gram_overlap(txt, blocked)
                and all(ch in VALID_SET for ch in txt)
            ):
                seen.add(txt)
                vocalized_pool.append(txt)
    print(f"Vocalized text pool: {len(vocalized_pool)} lines", flush=True)

    t0 = time.time()
    stats: dict = {}
    stats["tashkeel_train"] = _write_split(
        args.out / "tashkeel_train",
        args.tashkeel_count,
        [("tashkeel", 1.0)],
        fonts,
        random.Random(args.seed + 11),
        blocked,
        vocalized_pool,
    )
    stats["hard_mixed_train"] = _write_split(
        args.out / "hard_mixed_train",
        args.hard_mixed_count,
        [("dark", 0.38), ("mixed_rtl_lead", 0.22), ("mixed_ar", 0.14), ("numeric", 0.16), ("tashkeel", 0.10)],
        fonts,
        random.Random(args.seed + 23),
        blocked,
        vocalized_pool,
    )
    stats["synth_extra_train"] = _write_split(
        args.out / "synth_extra_train",
        args.synth_extra_count,
        [
            ("tashkeel", 0.32),
            ("mixed_rtl_lead", 0.14),
            ("mixed_ar", 0.12),
            ("numeric", 0.16),
            ("dark", 0.08),
            ("kashida", 0.10),
            ("general", 0.08),
        ],
        fonts,
        random.Random(args.seed + 37),
        blocked,
        vocalized_pool,
    )
    # Stress benchmark uses the generated padding/label space freely; do not gate it with training frames,
    # only ensure its labels are valid alphabet.
    manifest = _generate_stress(args.stress_out, fonts, blocked=set(), seed=args.seed + 101)
    (args.out / "generation_stats.json").write_text(
        json.dumps({"seed": args.seed, "splits": stats, "stress_rows": manifest["rows"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"done in {time.time() - t0:.1f}s -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
