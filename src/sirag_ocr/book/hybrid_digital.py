"""Hybrid Digital-PDF + Neural OCR intelligence for SIRAG Arabic OCR.

Inspects each PDF page's native embedded text layer before deciding whether to extract
100% lossless Unicode text (ideal for modern Word-exported PDFs) or route automatically
to SiragOCR's neural ONNX OCR engine (for scans and legacy PDFs with broken Arabic CMaps).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

from .arabic_post import clean_arabic_text, normalize_arabic_presentation_forms
from .geometry import Box

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_PUA_RE = re.compile(r"[\uE000-\uF8FF]")
_PRES_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")

# Classic broken Arabic legacy-CMap / visual-order reversal signatures
# NOTE: never include palindromes (e.g. 'هذه') or substrings of valid Arabic words (e.g. 'للغ' in 'للغة'/'للغاية').
_REVERSED_ARABIC_TOKENS = re.compile(
    r"(?:^|\s)(?:يف|ىلع|ىلإ|نم|نع|نأ|يتلا|يذلا|اذه|نوكي|ةيبرعلا|ةعماج|لصفلا|باتك)(?=\s|[،.؟!:]|$)"
)
_BROKEN_LIGATURE_TOKENS = re.compile(r"(?:حممد|ملصر|اال|األ|اإل|اآل|جمدى|اجل|احل)")


@dataclass(frozen=True)
class DigitalTextHealth:
    usable: bool
    reason: str
    char_count: int
    arabic_count: int
    replacement_chars: int
    reversed_hits: int


def assess_pdf_text_health(raw_text: str, *, is_scan: bool = False) -> DigitalTextHealth:
    """Assess whether a PDF page's embedded text layer is clean Unicode or corrupted/scanned."""
    if is_scan:
        return DigitalTextHealth(False, "scanned_image_page", 0, 0, 0, 0)
    stripped = (raw_text or "").strip()
    non_space = "".join(stripped.split())
    n_chars = len(non_space)
    if n_chars < 25:
        return DigitalTextHealth(False, "insufficient_text", n_chars, 0, 0, 0)

    repl = stripped.count("\ufffd")
    if repl > 0:
        return DigitalTextHealth(False, "contains_replacement_char_U+FFFD", n_chars, 0, repl, 0)

    pua = len(_PUA_RE.findall(stripped))
    if pua >= 2 or (pua / max(1, n_chars)) > 0.01:
        return DigitalTextHealth(False, "contains_private_use_glyphs", n_chars, 0, 0, 0)

    if _BROKEN_LIGATURE_TOKENS.search(stripped):
        return DigitalTextHealth(False, "broken_arabic_cmap_ligatures", n_chars, 0, 0, 0)

    normalized = normalize_arabic_presentation_forms(stripped)
    ar_count = len(_ARABIC_RE.findall(normalized))
    la_count = len(_LATIN_RE.findall(normalized))

    # Reject if raw text relies heavily on broken/unmapped presentation forms (>20% of Arabic)
    pres_count = len(_PRES_RE.findall(stripped))
    if ar_count >= 15 and (pres_count / max(1, ar_count)) > 0.35:
        # Presentation forms from legacy generators frequently come in reversed visual order
        rev_hits = len(_REVERSED_ARABIC_TOKENS.findall(normalized))
        if rev_hits >= 1:
            return DigitalTextHealth(False, "visual_order_presentation_forms", n_chars, ar_count, 0, rev_hits)

    rev_hits = len(_REVERSED_ARABIC_TOKENS.findall(normalized))
    if rev_hits >= 2:
        return DigitalTextHealth(False, "reversed_arabic_text_layer", n_chars, ar_count, 0, rev_hits)

    # Check readable letter ratio (guard against CID/symbol gibberish)
    readable = ar_count + la_count + sum(ch.isdigit() for ch in normalized)
    if readable < max(12, int(0.45 * n_chars)):
        return DigitalTextHealth(False, "low_readable_character_ratio", n_chars, ar_count, 0, rev_hits)

    return DigitalTextHealth(True, "clean_digital_unicode", n_chars, ar_count, 0, rev_hits)


def extract_digital_lines(
    pdf_path: str | Path,
    page_index: int,
    scale: float,
    img_width: int,
    img_height: int,
    *,
    is_scan: bool = False,
    diacritics_mode: str = "preserve",
) -> tuple[list[Box], list[str], DigitalTextHealth] | None:
    """Extract clean line boxes & text directly from a healthy digital PDF page (e.g. Word -> PDF).

    Returns ``(boxes, texts, health)`` in rendered image pixel coordinates, or ``None`` when the page
    is scanned or has a corrupted Arabic CMap (signaling fallback to neural ONNX OCR).
    """
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        page = doc[page_index]
        pw, ph = page.get_size()
        tp = page.get_textpage()
        try:
            full_text = tp.get_text_bounded()
            health = assess_pdf_text_health(full_text, is_scan=is_scan)
            if not health.usable:
                return None

            n_rects = tp.count_rects()
            if n_rects <= 0:
                return None

            sx = img_width / max(1.0, float(pw))
            sy = img_height / max(1.0, float(ph))

            raw_items: list[tuple[Box, str]] = []
            for r_idx in range(n_rects):
                left, bottom, right, top = tp.get_rect(r_idx)
                txt = tp.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
                txt = clean_arabic_text(txt, diacritics_mode=diacritics_mode)
                if not txt:
                    continue
                # PDF origin is bottom-left; image origin is top-left
                x0 = max(0.0, min(float(img_width), left * sx))
                x1 = max(0.0, min(float(img_width), right * sx))
                y0 = max(0.0, min(float(img_height), (ph - top) * sy))
                y1 = max(0.0, min(float(img_height), (ph - bottom) * sy))
                if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                    continue
                # If a PDFium rect spans multiple lines, split gently only if newlines exist
                if "\n" in txt:
                    sub_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                    if len(sub_lines) > 1:
                        step_h = (y1 - y0) / len(sub_lines)
                        for k, sl in enumerate(sub_lines):
                            raw_items.append(((x0, y0 + k * step_h, x1, y0 + (k + 1) * step_h), sl))
                        continue
                raw_items.append(((x0, y0, x1, y1), txt))
        finally:
            tp.close()
            page.close()
    finally:
        doc.close()

    if len(raw_items) < 1:
        return None

    # Merge tiny adjacent horizontal fragments on the same baseline (common in Word-exported PDFs with BiDi runs)
    heights = [b[3] - b[1] for b, _ in raw_items]
    hm = float(np.median(heights)) if heights else 24.0
    raw_items.sort(key=lambda item: ((item[0][1] + item[0][3]) / 2.0, -item[0][2]))

    merged_boxes: list[Box] = []
    merged_texts: list[str] = []
    for box, txt in raw_items:
        if merged_boxes:
            pb = merged_boxes[-1]
            same_row = abs((box[1] + box[3]) / 2.0 - (pb[1] + pb[3]) / 2.0) < 0.45 * hm
            # Only merge horizontally close fragments (< 1.6 * hm gap), never merge across 2 columns!
            horiz_gap = max(pb[0] - box[2], box[0] - pb[2])
            if same_row and horiz_gap < 1.6 * hm:
                new_box = (min(pb[0], box[0]), min(pb[1], box[1]), max(pb[2], box[2]), max(pb[3], box[3]))
                # Keep logical RTL order (right fragment first, then left fragment)
                if box[2] > pb[2]:
                    merged_texts[-1] = clean_arabic_text(f"{txt} {merged_texts[-1]}", diacritics_mode=diacritics_mode)
                else:
                    merged_texts[-1] = clean_arabic_text(f"{merged_texts[-1]} {txt}", diacritics_mode=diacritics_mode)
                merged_boxes[-1] = new_box
                continue
        merged_boxes.append(box)
        merged_texts.append(txt)

    return merged_boxes, merged_texts, health
