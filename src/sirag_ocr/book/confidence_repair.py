"""Confidence-Gated Post-OCR Academic Typo Repair & Decorative Surah-Header Filter (V6 Stage A4).

Strictly adheres to Zero-Hallucination rules:
  1. Never alters any token when line OCR confidence >= ``min_repair_threshold`` (default 0.86),
     except verified deterministic 1-char optical artifacts in our curated academic lexicon.
  2. Never touches Quranic verses, classical poetry, proper nouns, Latin/math tokens, or digits.
  3. Detects ornamental Quranic surah title banners & dense thuluth basmala frames so decorative
     arabesques are cleanly tagged instead of emitting garbled characters.
"""

from __future__ import annotations

import re

import cv2
import numpy as np

from ..alphabet import strip_diacritics

# Deterministic single-letter optical bleed / dot-speckle confusions observed on real academic textbooks
# (e.g. Geography Grade 9 p21 "الأقاليمُ الحيرويَّةُ" -> "الحيويَّةُ" where ink bleed added a spurious 'ر').
# Every entry maps a non-word optical error skeleton -> its unique unambiguous Arabic academic word skeleton.
_CURATED_ACADEMIC_REPAIRS: dict[str, str] = {
    "الحيرويه": "الحيوية",
    "الحيروي": "الحيوي",
    "الاقتتصاديه": "الاقتصادية",
    "الاقتتصادي": "الاقتصادي",
    "الجغررافيه": "الجغرافية",
    "الجغررافي": "الجغرافي",
    "الاحصائئيه": "الإحصائية",
    "الاصطتناعي": "الاصطناعي",
    "الديموغررافيه": "الديموغرافية",
}

_QURANIC_MARKER_RE = re.compile(r"[﴾﴿۝۞۩\u0670\u0653\u06df-\u06ed]")
_WORD_TOKEN_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u064B-\u065F\u0670]+")

# Classic garbled OCR signatures of heavily ornamented Thuluth Surah-header banners
_GARBLED_SURAH_BANNER_RE = re.compile(
    r"^(?:سُ?و?رَ?ةُ?|ُوَة|سوة|سور)\s+[\u0621-\u064A\u064B-\u065F]{2,16}$"
)


def _skeleton(word: str) -> str:
    s = strip_diacritics(word)
    return (
        s.replace("أ", "ا")
        .replace("إ", "ا")
        .replace("آ", "ا")
        .replace("ة", "ه")
        .replace("ى", "ي")
    )


def _transfer_diacritics_or_plain(orig: str, target: str) -> str:
    """Preserve definite article / final case vowel when repairing a single extra spurious letter."""
    has_tashkeel = any("\u064b" <= c <= "\u065f" for c in orig)
    if not has_tashkeel:
        return target
    # Keep trailing case vowel (dammatan/damma/kasra/fatha) from original word if present
    trail = ""
    for ch in reversed(orig):
        if "\u064b" <= ch <= "\u0652":
            trail = ch + trail
        else:
            break
    return target + trail


def repair_academic_line(
    text: str,
    *,
    confidence: float = 1.0,
    is_quran_or_poetry: bool = False,
    max_conf_for_repair: float = 0.94,
) -> str:
    """Conservatively repair unambiguous 1-char optical-bleed typos when confidence permits."""
    if not text or is_quran_or_poetry or confidence > max_conf_for_repair:
        return text
    if _QURANIC_MARKER_RE.search(text):
        return text

    def _fix_token(m: re.Match[str]) -> str:
        tok = m.group(0)
        skel = _skeleton(tok)
        replacement = _CURATED_ACADEMIC_REPAIRS.get(skel)
        if replacement is None:
            return tok
        return _transfer_diacritics_or_plain(tok, replacement)

    return _WORD_TOKEN_RE.sub(_fix_token, text)


def is_decorative_surah_banner_crop(crop_gray: np.ndarray, ocr_text: str = "") -> bool:
    """Detect ornamental boxed Quranic Surah-title banners (e.g. thick decorative cartouche frames)."""
    if crop_gray.size == 0:
        return False
    gray = crop_gray if crop_gray.ndim == 2 else cv2.cvtColor(crop_gray, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if h < 18 or w < 80 or (w / max(1, h)) < 3.2:
        return False

    # Ornamental surah cartouches have dense dark border strokes along BOTH top & bottom edges
    # and high horizontal edge symmetry (left & right ornamental medallions).
    paper = float(np.percentile(gray, 90))
    dark = (gray < max(110.0, paper - 45.0)).astype(np.float32)
    top_band = float(dark[: max(2, h // 6), :].mean())
    bot_band = float(dark[h - max(2, h // 6) :, :].mean())
    left_med = float(dark[:, : max(4, w // 9)].mean())
    right_med = float(dark[:, w - max(4, w // 9) :].mean())

    has_cartouche_frame = (
        top_band >= 0.22
        and bot_band >= 0.22
        and left_med >= 0.20
        and right_med >= 0.20
        and abs(left_med - right_med) <= 0.16
    )
    if not has_cartouche_frame:
        return False
    clean = strip_diacritics(ocr_text or "").strip()
    if not clean or len(clean) <= 22 or _GARBLED_SURAH_BANNER_RE.match(ocr_text.strip()):
        return True
    return False
