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


_DIACRITIC_RE = re.compile(r"[\u064B-\u065F\u0670\u06D6-\u06ED]")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3\u0640]")


@dataclass(frozen=True)
class DigitalTextHealth:
    usable: bool
    reason: str
    char_count: int
    arabic_count: int
    replacement_chars: int
    reversed_hits: int
    presentation_chars: int = 0
    floating_diacritics: int = 0
    duplicate_lines: int = 0


def _floating_diacritic_count(text: str) -> int:
    """Count Arabic diacritics not attached to a preceding Arabic letter/tatweel."""
    floating = 0
    for idx, ch in enumerate(text):
        if not _DIACRITIC_RE.match(ch):
            continue
        j = idx - 1
        while j >= 0 and _DIACRITIC_RE.match(text[j]):
            j -= 1
        if j < 0 or not _ARABIC_LETTER_RE.match(text[j]):
            floating += 1
    return floating


def _assess_text_health(
    raw_text: str,
    *,
    min_chars: int,
    reversed_limit: int,
    min_readable_floor: int,
    min_pua_reject: int,
    pua_ratio_limit: float,
    is_scan: bool = False,
) -> DigitalTextHealth:
    if is_scan:
        return DigitalTextHealth(False, "scanned_image_page", 0, 0, 0, 0)
    stripped = (raw_text or "").strip()
    non_space = "".join(stripped.split())
    n_chars = len(non_space)
    if n_chars < min_chars:
        return DigitalTextHealth(False, "insufficient_text", n_chars, 0, 0, 0)

    repl = stripped.count("\ufffd")
    if repl > 0:
        return DigitalTextHealth(False, "contains_replacement_char_U+FFFD", n_chars, 0, repl, 0)

    pua = len(_PUA_RE.findall(stripped))
    if pua >= min_pua_reject or (pua / max(1, n_chars)) > pua_ratio_limit:
        return DigitalTextHealth(False, "contains_private_use_glyphs", n_chars, 0, 0, 0)

    if _BROKEN_LIGATURE_TOKENS.search(stripped):
        return DigitalTextHealth(False, "broken_arabic_cmap_ligatures", n_chars, 0, 0, 0)

    normalized = normalize_arabic_presentation_forms(stripped)
    ar_count = len(_ARABIC_RE.findall(normalized))
    la_count = len(_LATIN_RE.findall(normalized))
    # Reject Arabic PDFs whose broken CMap maps Arabic glyphs onto IPA/modifier/Devanagari codepoints.
    corrupt_cmap_hits = len(re.findall(r"[\u0250-\u02ff\u0900-\u097f]", stripped))
    if ar_count >= 5 and (corrupt_cmap_hits >= 2 or corrupt_cmap_hits / max(1, ar_count) >= 0.02):
        return DigitalTextHealth(False, "corrupted_arabic_cmap_symbols", n_chars, ar_count, 0, 0)
    pres_count = len(_PRES_RE.findall(stripped))
    rev_hits = len(_REVERSED_ARABIC_TOKENS.findall(normalized))
    floating = _floating_diacritic_count(stripped)

    # Reject if raw text relies heavily on broken/unmapped presentation forms (>35% of Arabic)
    if ar_count >= 15 and (pres_count / max(1, ar_count)) > 0.35 and rev_hits >= 1:
        return DigitalTextHealth(
            False, "visual_order_presentation_forms", n_chars, ar_count, 0, rev_hits, pres_count, floating
        )

    if rev_hits >= reversed_limit:
        return DigitalTextHealth(False, "reversed_arabic_text_layer", n_chars, ar_count, 0, rev_hits, pres_count, floating)

    # Detached/floating marks are a classic badly-shaped Arabic text layer (e.g. Word->PDF CMaps).
    if floating >= 2 and floating / max(1, len(_DIACRITIC_RE.findall(stripped))) > 0.5:
        return DigitalTextHealth(False, "floating_diacritics", n_chars, ar_count, 0, rev_hits, pres_count, floating)

    # Check readable letter ratio (guard against CID/symbol gibberish)
    readable = ar_count + la_count + sum(ch.isdigit() for ch in normalized)
    if readable < max(min_readable_floor, int(0.45 * n_chars)):
        return DigitalTextHealth(False, "low_readable_character_ratio", n_chars, ar_count, 0, rev_hits, pres_count, floating)

    return DigitalTextHealth(True, "clean_digital_unicode", n_chars, ar_count, 0, rev_hits, pres_count, floating)


def assess_pdf_text_health(raw_text: str, *, is_scan: bool = False) -> DigitalTextHealth:
    """Assess whether a PDF page's embedded text layer is clean Unicode or corrupted/scanned."""
    return _assess_text_health(
        raw_text,
        min_chars=25,
        reversed_limit=2,
        min_readable_floor=12,
        min_pua_reject=2,
        pua_ratio_limit=0.01,
        is_scan=is_scan,
    )


def assess_pdf_block_health(raw_text: str, *, is_scan: bool = False) -> DigitalTextHealth:
    """Per-line/block health check used for mixed digital + broken-CMap pages (A37)."""
    return _assess_text_health(
        raw_text,
        min_chars=1,
        reversed_limit=2,
        min_readable_floor=1,
        min_pua_reject=1,
        pua_ratio_limit=0.0,
        is_scan=is_scan,
    )


@dataclass
class DigitalExtraction:
    boxes: list[Box]
    texts: list[str]
    health: DigitalTextHealth
    rejected_boxes: list[Box]
    rejected_reasons: dict[str, int]
    diagnostics: dict[str, int]
    used_block_level: bool = False


_PAGE_ARABIC_CORRUPT_REASONS = frozenset(
    {
        "broken_arabic_cmap_ligatures",
        "corrupted_arabic_cmap_symbols",
        "floating_diacritics",
        "visual_order_presentation_forms",
        "reversed_arabic_text_layer",
    }
)


def _is_rtl_text(text: str) -> bool:
    ar = len(_ARABIC_RE.findall(text))
    la = len(_LATIN_RE.findall(text))
    return ar > 0 and ar >= la


def _box_overlap_ratio(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    smaller = min(max(1.0, (a[2] - a[0]) * (a[3] - a[1])), max(1.0, (b[2] - b[0]) * (b[3] - b[1])))
    return inter / smaller


def _clean_line(text: str, diacritics_mode: str) -> str:
    return clean_arabic_text(" ".join(text.split()), diacritics_mode=diacritics_mode).strip()


def extract_digital_page(
    pdf_path: str | Path,
    page_index: int,
    scale: float,
    img_width: int,
    img_height: int,
    *,
    is_scan: bool = False,
    diacritics_mode: str = "preserve",
) -> DigitalExtraction | None:
    """Extract healthy digital blocks from a PDF page, block by block (A37/A38).

    A fully clean page returns all blocks. On a mixed page (e.g. broken Arabic text plus a clean
    English abstract or numeric table) only blocks passing :func:`assess_pdf_block_health` are
    accepted; the rest are reported in ``rejected_boxes`` so the caller can OCR exactly those blocks
    and merge one source per block without duplicating text. Scanned pages always return ``None``
    (a hidden OCR sandwich text layer is never mixed with fresh OCR).
    """
    if is_scan:
        return None
    doc = pdfium.PdfDocument(str(pdf_path))
    raw_items: list[tuple[Box, str]] = []
    diagnostics = {
        "total_rects": 0,
        "duplicate_fragments": 0,
        "rejected_blocks": 0,
        "accepted_blocks": 0,
    }
    try:
        page = doc[page_index]
        pw, ph = page.get_size()
        tp = page.get_textpage()
        try:
            full_text = tp.get_text_bounded()
            health = assess_pdf_text_health(full_text, is_scan=is_scan)
            n_rects = tp.count_rects()
            diagnostics["total_rects"] = int(max(0, n_rects))
            if n_rects <= 0:
                return None

            sx = img_width / max(1.0, float(pw))
            sy = img_height / max(1.0, float(ph))

            seen: list[tuple[Box, str]] = []
            for r_idx in range(n_rects):
                left, bottom, right, top = tp.get_rect(r_idx)
                txt_raw = tp.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
                if not txt_raw or not txt_raw.strip():
                    continue
                # PDF origin is bottom-left; image origin is top-left
                x0 = max(0.0, min(float(img_width), left * sx))
                x1 = max(0.0, min(float(img_width), right * sx))
                y0 = max(0.0, min(float(img_height), (ph - top) * sy))
                y1 = max(0.0, min(float(img_height), (ph - bottom) * sy))
                if x1 - x0 < 2.0 or y1 - y0 < 2.0:
                    continue
                sub_lines = [ln for ln in txt_raw.splitlines() if ln.strip()]
                if len(sub_lines) > 1:
                    step_h = (y1 - y0) / len(sub_lines)
                    pieces = [
                        ((x0, y0 + k * step_h, x1, y0 + (k + 1) * step_h), sl) for k, sl in enumerate(sub_lines)
                    ]
                else:
                    pieces = [((x0, y0, x1, y1), txt_raw)]
                for box, raw_piece in pieces:
                    txt = _clean_line(raw_piece, diacritics_mode)
                    if not txt:
                        continue
                    norm = "".join(txt.split())
                    duplicate = any(
                        same_norm == norm and _box_overlap_ratio(box, prev_box) >= 0.5
                        for prev_box, same_norm in seen
                    )
                    if duplicate:
                        diagnostics["duplicate_fragments"] += 1
                        continue
                    seen.append((box, norm))
                    raw_items.append((box, txt))
        finally:
            tp.close()
            page.close()
    finally:
        doc.close()

    if len(raw_items) < 1:
        return None

    # Guard against PDFs whose text layer is decomposed into per-glyph / sub-word rects
    # (common in XeLaTeX / InDesign / custom-CMap Arabic PDFs): routing them cleanly to
    # full-page neural OCR avoids garbled single-letter duplicates like "V M S e n" or "ل ص ل ا ة".
    if len(raw_items) >= 20:
        char_lens = [len("".join(t.split())) for _, t in raw_items]
        tiny_frac = sum(1 for n in char_lens if n <= 3) / len(char_lens)
        if float(np.median(char_lens)) <= 3.0 or tiny_frac >= 0.55:
            return None

    page_arabic_corrupt = health.reason in _PAGE_ARABIC_CORRUPT_REASONS
    rejected_boxes: list[Box] = []
    rejected_reasons: dict[str, int] = {}
    accepted: list[tuple[Box, str]] = []
    for box, txt in raw_items:
        block_health = assess_pdf_block_health(txt)
        if page_arabic_corrupt and _ARABIC_RE.search(txt):
            reason = "page_level_arabic_corruption"
        else:
            reason = "" if block_health.usable else block_health.reason
        if reason:
            rejected_boxes.append(box)
            rejected_reasons[reason] = rejected_reasons.get(reason, 0) + 1
            diagnostics["rejected_blocks"] += 1
            continue
        accepted.append((box, txt))

    if not accepted:
        return None

    # Merge tiny adjacent horizontal fragments on the same baseline (common in Word-exported PDFs with BiDi runs)
    heights = [b[3] - b[1] for b, _ in accepted]
    hm = float(np.median(heights)) if heights else 24.0
    accepted.sort(key=lambda item: ((item[0][1] + item[0][3]) / 2.0, -item[0][2]))

    merged_boxes: list[Box] = []
    merged_texts: list[str] = []
    for box, txt in accepted:
        if merged_boxes:
            pb = merged_boxes[-1]
            same_row = abs((box[1] + box[3]) / 2.0 - (pb[1] + pb[3]) / 2.0) < 0.45 * hm
            # Only merge horizontally close fragments (< 1.6 * hm gap), never merge across 2 columns!
            horiz_gap = max(pb[0] - box[2], box[0] - pb[2])
            if same_row and horiz_gap < 1.6 * hm:
                new_box = (min(pb[0], box[0]), min(pb[1], box[1]), max(pb[2], box[2]), max(pb[3], box[3]))
                prev_txt = merged_texts[-1]
                rtl = _is_rtl_text(prev_txt) or _is_rtl_text(txt)
                if rtl:
                    # Logical RTL order: the right fragment comes first in reading order.
                    if box[0] > pb[0]:
                        merged = f"{txt} {prev_txt}"
                    else:
                        merged = f"{prev_txt} {txt}"
                else:
                    # Logical LTR order: left fragment first.
                    if box[0] < pb[0]:
                        merged = f"{txt} {prev_txt}"
                    else:
                        merged = f"{prev_txt} {txt}"
                merged_texts[-1] = _clean_line(merged, diacritics_mode)
                merged_boxes[-1] = new_box
                continue
        merged_boxes.append(box)
        merged_texts.append(txt)

    diagnostics["accepted_blocks"] = len(merged_boxes)
    return DigitalExtraction(
        boxes=merged_boxes,
        texts=merged_texts,
        health=health,
        rejected_boxes=rejected_boxes,
        rejected_reasons=rejected_reasons,
        diagnostics=diagnostics,
        used_block_level=not health.usable,
    )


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
    """Backward-compatible tuple wrapper around :func:`extract_digital_page`."""
    extraction = extract_digital_page(
        pdf_path,
        page_index,
        scale,
        img_width,
        img_height,
        is_scan=is_scan,
        diacritics_mode=diacritics_mode,
    )
    if extraction is None or not extraction.boxes:
        return None
    return extraction.boxes, extraction.texts, extraction.health
