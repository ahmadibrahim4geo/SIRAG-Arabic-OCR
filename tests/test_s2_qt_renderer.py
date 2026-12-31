"""Unit tests for Stage S2 Qt6/HarfBuzz renderer, alphabet expansion, and warm-start."""

from __future__ import annotations

import random

from sirag_ocr.alphabet import DEFAULT_ALPHABET, KETAB_V9_ALPHABET, WARM_START_FALLBACK
from train.qt_renderer import (
    RenderStyle,
    augment_real_world_line,
    discover_arabic_fonts,
    draw_text_in_box,
    font_supports_text,
    pick_font_for_text,
    render_line_image,
)
from PIL import Image


def test_expanded_alphabet_contains_scientific_math_symbols_and_keeps_v9_prefix():
    assert tuple(DEFAULT_ALPHABET[: len(KETAB_V9_ALPHABET)]) == KETAB_V9_ALPHABET
    assert len(DEFAULT_ALPHABET) == len(set(DEFAULT_ALPHABET))
    for sym in ("∞", "π", "²", "³", "≤", "≥", "≠", "≈", "∑", "√", "∈", "→", "↔"):
        assert sym in DEFAULT_ALPHABET
    for new_ch, v9_ch in WARM_START_FALLBACK.items():
        assert new_ch in DEFAULT_ALPHABET
        assert v9_ch in KETAB_V9_ALPHABET


def test_qt_renderer_discovers_native_arabic_fonts_and_rejects_dingbats():
    fonts = discover_arabic_fonts()
    assert len(fonts["all"]) >= 3
    for fam in fonts["all"]:
        assert "arabesque" not in fam.lower()
        assert font_supports_text(fam, "ابتثجحخدذرزسشصضطظعغفقكلمنهوي")


def test_qt_renderer_renders_uthmani_math_and_table_box():
    fonts = discover_arabic_fonts()
    rng = random.Random(123)

    for text, bucket in (
        ("بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ ﴿١﴾", "classical"),
        ("K(d) > πd² و المدى 0 إلى ∞ (A & B)", "scientific"),
        ("السـبت — مكيّة — ممتاز", "editorial"),
    ):
        fam = pick_font_for_text(text, bucket, rng, fonts)
        im = render_line_image(text, style=RenderStyle(font_family=fam, point_size=26.0))
        assert im.width >= 32 and im.height >= 20
        aug, _meta = augment_real_world_line(im, rng, mode="photo")
        assert aug.size == im.size

    canvas = Image.new("RGB", (400, 120), (255, 255, 255))
    drawn = draw_text_in_box(canvas, "الجدول (١-١): النتائج", (10, 10, 390, 110), font_family=fonts["all"][0])
    assert drawn.size == (400, 120)
    # Verify non-white ink was painted
    assert drawn.getextrema()[0][0] < 200
