"""Digital PDF Equation Reconstruction for Word-to-PDF and LaTeX-to-PDF documents (V6 Stage A4).

Reconstructs mathematical expressions whose numerator/denominator or superscripts/subscripts
are stored as positioned PDF text runs separated by horizontal vector strokes (common in
Microsoft Word Cambria Math / OMML, MathType, and XeLaTeX PDFs).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pypdfium2 as pdfium

from .equations import (
    ARABIC_CHAR_RE,
    normalize_unicode_math_chars,
    split_equation_number,
    unicode_expr_to_latex,
)
from .geometry import Box

_UNICODE_MATH_BLOCK_RE = re.compile(r"[\U0001D400-\U0001D7FF\U0001EE00-\U0001EEFF∑∏∫√±≤≥≠≈∂∇∞α-ωΑ-Ω]")


@dataclass(frozen=True)
class DigitalSpan:
    box: Box  # image pixel coordinates (x0, y0, x1, y1)
    text: str

    @property
    def cx(self) -> float:
        return 0.5 * (self.box[0] + self.box[2])

    @property
    def cy(self) -> float:
        return 0.5 * (self.box[1] + self.box[3])

    @property
    def h(self) -> float:
        return max(1.0, self.box[3] - self.box[1])


def has_math_signature(text: str) -> bool:
    if not text:
        return False
    if _UNICODE_MATH_BLOCK_RE.search(text):
        return True
    ops = sum(1 for c in text if c in "=+×÷^_²³≤≥≠≈∑∫√")
    return ops >= 2


def reconstruct_spans_to_latex(
    spans: list[DigitalSpan],
    horiz_bars: list[tuple[float, float, float]] | None = None,
) -> tuple[str, str | None]:
    """Reconstruct positioned sub-spans (with optional horizontal fraction bars ``(x0, x1, y)``) into LaTeX."""
    if not spans:
        return "", None
    bars = list(horiz_bars or [])

    if bars:
        # Pick widest horizontal fraction bar inside the span cluster
        bars.sort(key=lambda b: -(b[1] - b[0]))
        bx0, bx1, by = bars[0]
        num_spans = [s for s in spans if s.box[3] <= by + 2.0 and s.cx >= bx0 - 6.0 and s.cx <= bx1 + 6.0]
        den_spans = [s for s in spans if s.box[1] >= by - 2.0 and s.cx >= bx0 - 6.0 and s.cx <= bx1 + 6.0]
        if num_spans and den_spans:
            used = {id(s) for s in num_spans} | {id(s) for s in den_spans}
            left_spans = [s for s in spans if id(s) not in used and s.cx < bx0]
            right_spans = [s for s in spans if id(s) not in used and s.cx > bx1]
            num_tex, _ = reconstruct_spans_to_latex(num_spans)
            den_tex, _ = reconstruct_spans_to_latex(den_spans)
            left_tex, l_num = reconstruct_spans_to_latex(left_spans)
            right_tex, r_num = reconstruct_spans_to_latex(right_spans)
            frac = f"\\frac{{{num_tex or '1'}}}{{{den_tex or '1'}}}"
            is_ar = any(ARABIC_CHAR_RE.search(t) for t in (num_tex, den_tex, left_tex, right_tex))
            if is_ar:
                eq_num = l_num
                if not eq_num and re.fullmatch(r"[\(\[][0-9٠-٩.\-–]+[\)\]]", left_tex.strip()):
                    eq_num, left_tex = left_tex.strip(), ""
                parts = [p for p in (right_tex.strip(), frac, left_tex.strip()) if p]
                return " ".join(parts), eq_num
            eq_num = r_num
            if not eq_num and re.fullmatch(r"[\(\[][0-9٠-٩.\-–]+[\)\]]", right_tex.strip()):
                eq_num, right_tex = right_tex.strip(), ""
            parts = [p for p in (left_tex.strip(), frac, right_tex.strip()) if p]
            return " ".join(parts), eq_num

    # Sort horizontally (RTL if predominantly Arabic, else LTR)
    all_txt = " ".join(s.text for s in spans)
    is_rtl = bool(ARABIC_CHAR_RE.search(all_txt)) and not re.search(r"[A-Za-z]{2,}", all_txt)
    ordered = sorted(spans, key=lambda s: -s.cx if is_rtl else s.cx)

    heights = sorted(s.h for s in ordered)
    base_h = heights[-1] if len(heights) <= 2 else heights[int(0.7 * (len(heights) - 1))]
    base_spans = [s for s in ordered if s.h >= 0.78 * base_h]
    base_cy = sum(s.cy for s in base_spans) / max(1, len(base_spans))

    pieces: list[str] = []
    for sp in ordered:
        clean = unicode_expr_to_latex(normalize_unicode_math_chars(sp.text).strip())
        if not clean:
            continue
        dy = sp.cy - base_cy
        is_small = sp.h < 0.80 * base_h
        if pieces and (is_small or abs(dy) > 0.24 * base_h):
            if dy < -0.18 * base_h:
                pieces[-1] = f"{pieces[-1]}^{{{clean}}}"
                continue
            if dy > 0.18 * base_h:
                pieces[-1] = f"{pieces[-1]}_{{{clean}}}"
                continue
        if ARABIC_CHAR_RE.search(clean) and not clean.startswith("\\text{"):
            clean = f"\\text{{{clean}}}"
        pieces.append(clean)

    joined = " ".join(pieces)
    return split_equation_number(joined)


def extract_digital_equation_in_box(
    pdf_path: str | Path,
    page_index: int,
    img_width: int,
    img_height: int,
    target_box: Box,
) -> tuple[str, str | None] | None:
    """Extract & reconstruct a digital equation inside ``target_box`` from a PDF text layer if healthy."""
    path = Path(pdf_path)
    if not path.is_file():
        return None
    spans: list[DigitalSpan] = []
    try:
        doc = pdfium.PdfDocument(str(path))
        try:
            page = doc[page_index]
            pw, ph = page.get_size()
            tp = page.get_textpage()
            try:
                sx = img_width / max(1.0, float(pw))
                sy = img_height / max(1.0, float(ph))
                tx0, ty0, tx1, ty1 = target_box
                n_rects = tp.count_rects()
                for idx in range(n_rects):
                    left, bottom, right, top = tp.get_rect(idx)
                    x0 = left * sx
                    x1 = right * sx
                    y0 = (ph - top) * sy
                    y1 = (ph - bottom) * sy
                    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                    if tx0 - 6 <= cx <= tx1 + 6 and ty0 - 6 <= cy <= ty1 + 6:
                        raw = tp.get_text_bounded(left=left, bottom=bottom, right=right, top=top)
                        if raw and raw.strip():
                            if "\ufffd" in raw or any(0xE000 <= ord(c) <= 0xF8FF for c in raw):
                                # Corrupted PUA math font -> fall back to visual formula recognizer!
                                return None
                            spans.append(DigitalSpan((x0, y0, x1, y1), raw.strip()))
            finally:
                tp.close()
                page.close()
        finally:
            doc.close()
    except Exception:
        return None

    if not spans:
        return None
    tex, num = reconstruct_spans_to_latex(spans)
    return (tex, num) if tex.strip() else None
