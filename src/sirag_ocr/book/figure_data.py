"""Optional independent figure/chart data side-car (P04 A36).

This module produces a separate ``book.figures.json`` file that never alters the document copy
(Markdown/HTML/Word/EPUB) or the figure position/size.  For every picture asset it records only
what is *explicitly visible* in the PDF's own text layer inside the figure box:

- visible text lines (labels, legend entries, axis numbers, map names);
- explicit numeric tokens (including ranges written as two visible numbers) exactly as shown,
  with their Arabic/Western digits normalized to a decimal string and an optional unit only
  when the unit is explicitly printed;
- ``status: "observed"`` when at least one explicit numeric value is visible, otherwise
  ``status: "unreadable"`` with a reason (no visible text layer, scan/image page, no numeric
  text inside the figure, rotated page, missing PDF ...).

Chart geometry is never measured and missing values/ratios are never guessed or inferred:
every output carries ``inferred: false``.  Scanned or raster-only figures (no text layer) are
reported as ``unreadable`` rather than populated with guessed OCR content.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pikepdf
import pypdfium2 as pdfium

from .digital_figures import view_chars
from .digital_tables import _page_geometry
from .page import Asset, Page

log = logging.getLogger(__name__)

FIGURE_DATA_SCHEMA_VERSION = 1
FIGURE_DATA_NOTE = (
    "Observed visible PDF text only. Values are explicit printed numeric tokens; missing values, "
    "bar heights and ratios are never inferred or measured. Side-car only; the document copy and "
    "figure placement/size are unchanged."
)

_DIGIT = "0-9\u0660-\u0669\u06F0-\u06F9"
_THOUSANDS = ",\u066C"
_DECIMAL = ".\u066B"
_NUMBER_RE = re.compile(
    rf"(?<![{_DIGIT}])(?P<sign>[+\-\u2212])?"
    rf"(?P<num>(?:[{_DIGIT}]{{1,3}}(?:[{_THOUSANDS}][{_DIGIT}]{{3}})+|[{_DIGIT}]+)"
    rf"(?:[{_DECIMAL}][{_DIGIT}]+)?)"
    rf"(?P<unit>%|٪|‰|°C|°F|℃|℉|°)?(?![{_DIGIT}])"
)
_DIGIT_TRANS = str.maketrans(
    {
        **{c: str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")},
        **{c: str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")},
        "\u066B": ".",
        "\u066C": ",",
        "،": ",",
        "−": "-",
    }
)
_UNIT_WORDS = {
    "%",
    "٪",
    "‰",
    "°",
    "°C",
    "°F",
    "℃",
    "℉",
    "km",
    "km2",
    "km²",
    "m",
    "cm",
    "mm",
    "kg",
    "g",
    "mg",
    "ml",
    "L",
    "s",
    "h",
    "ha",
    "كم",
    "كم2",
    "كم²",
    "م",
    "سم",
    "مم",
    "كغ",
    "كجم",
    "غم",
    "مل",
    "لتر",
    "ريال",
    "دولار",
    "درهم",
    "دينار",
    "مليون",
    "مليار",
    "ألف",
    "آلاف",
    "كيلومتر",
    "متر",
    "س",
    "ث",
    "د",
}
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06EE-\u06EF\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f\u200e\u200f\u202a-\u202e\u2066-\u2069]")


@dataclass
class _CharPx:
    ch: str
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(1.0, self.y1 - self.y0)

    @property
    def width(self) -> float:
        return max(1.0, self.x1 - self.x0)


@dataclass
class _Token:
    visual: str
    chars: list[_CharPx]
    x0: float
    y0: float
    x1: float
    y1: float


class _PdfTextCache:
    """Lazily open each source PDF once and cache visible page characters in view-point coords."""

    def __init__(self, snapshots: Mapping[str, tuple[Path, str]] | None = None) -> None:
        self._snapshots = snapshots or {}
        self._pikepdf: dict[str, Any] = {}
        self._pdfium: dict[str, Any] = {}
        self._chars: dict[tuple[str, int], tuple[float, float, int, Any]] = {}
        self._errors: dict[str, str] = {}

    def _open_path(self, pdf_path: str) -> Path:
        entry = self._snapshots.get(pdf_path)
        if entry is not None:
            return Path(entry[0])
        return Path(pdf_path)

    def _ensure(self, pdf_path: str) -> str | None:
        if pdf_path in self._errors:
            return self._errors[pdf_path]
        path = self._open_path(pdf_path)
        try:
            if not path.is_file():
                raise FileNotFoundError(str(path))
            self._pikepdf[pdf_path] = pikepdf.Pdf.open(path)
            self._pdfium[pdf_path] = pdfium.PdfDocument(str(path))
        except Exception as exc:  # noqa: BLE001 - side-car degrades to unreadable honestly
            self._errors[pdf_path] = f"source_pdf_unavailable_or_unreadable:{type(exc).__name__}"
            self._close_one(pdf_path)
            return self._errors[pdf_path]
        return None

    def _close_one(self, pdf_path: str) -> None:
        doc = self._pikepdf.pop(pdf_path, None)
        if doc is not None:
            try:
                doc.close()
            except Exception:
                pass
        udoc = self._pdfium.pop(pdf_path, None)
        if udoc is not None:
            try:
                udoc.close()
            except Exception:
                pass

    def close(self) -> None:
        for key in list(set(self._pikepdf) | set(self._pdfium)):
            self._close_one(key)

    def page_chars(
        self, pdf_path: str, page_index: int
    ) -> tuple[float, float, int, list[Any] | None, str | None]:
        key = (pdf_path, page_index)
        if key in self._chars:
            return self._chars[key]
        err = self._ensure(pdf_path)
        if err is not None:
            result = (0.0, 0.0, 0, None, err)
            self._chars[key] = result
            return result
        try:
            pdoc = self._pikepdf[pdf_path]
            if not (0 <= page_index < len(pdoc.pages)):
                raise IndexError(f"page_index {page_index} out of range")
            pike_page = pdoc.pages[page_index]
            width_pt, height_pt, rotate, crop = _page_geometry(pike_page)
            if rotate % 360 != 0:
                result = (width_pt, height_pt, rotate, None, f"unsupported_page_rotation_{rotate}")
                self._chars[key] = result
                return result
            udoc = self._pdfium[pdf_path]
            upage = udoc[page_index]
            chars = view_chars(upage, crop, height_pt)
            result = (width_pt, height_pt, rotate, chars, None)
        except Exception as exc:  # noqa: BLE001
            result = (0.0, 0.0, 0, None, f"source_pdf_page_unreadable:{type(exc).__name__}")
        self._chars[key] = result
        return result


def _chars_in_box(
    chars: Sequence[Any],
    *,
    width_pt: float,
    height_pt: float,
    page_width: int,
    page_height: int,
    box: Sequence[int],
) -> list[_CharPx]:
    if width_pt <= 0 or height_pt <= 0 or page_width <= 0 or page_height <= 0:
        return []
    sx = page_width / width_pt
    sy = page_height / height_pt
    x0, y0, x1, y1 = (float(v) for v in box)
    out: list[_CharPx] = []
    for ch in chars:
        text = _CONTROL_RE.sub("", ch.ch or "")
        if not text:
            continue
        cxp = (ch.x0 + ch.x1) * 0.5 * sx
        cyp = (ch.y0 + ch.y1) * 0.5 * sy
        if not (x0 <= cxp <= x1 and y0 <= cyp <= y1):
            continue
        # Whitespace characters still contribute to token separation if they have geometry.
        out.append(_CharPx(text, ch.x0 * sx, ch.y0 * sy, ch.x1 * sx, ch.y1 * sy))
    return out


def _group_lines(chars: Sequence[_CharPx]) -> list[list[_CharPx]]:
    visible = [c for c in chars if not c.ch.isspace()]
    if not visible:
        return []
    heights = sorted(c.height for c in visible)
    median_h = heights[len(heights) // 2] if heights else 10.0
    median_h = max(4.0, float(median_h))
    # Drop duplicate whitespace; only explicit space boxes are used as token separators.
    non_space = [c for c in chars if not c.ch.isspace()]
    ordered = sorted(non_space, key=lambda c: (c.cy, c.x0))
    lines: list[list[_CharPx]] = []
    line_centers: list[float] = []
    for ch in ordered:
        placed = False
        for idx, center in enumerate(line_centers):
            if abs(ch.cy - center) <= 0.55 * max(median_h, min(ch.height, median_h * 1.8)):
                lines[idx].append(ch)
                count = len(lines[idx])
                line_centers[idx] = center + (ch.cy - center) / count
                placed = True
                break
        if not placed:
            lines.append([ch])
            line_centers.append(ch.cy)
    if not lines:
        return []
    for ch in chars:
        if not ch.ch.isspace():
            continue
        if ch.width <= 0.15:
            continue
        best_idx = min(range(len(lines)), key=lambda i: abs(ch.cy - line_centers[i]))
        if abs(ch.cy - line_centers[best_idx]) <= 0.8 * median_h:
            lines[best_idx].append(ch)
    for line in lines:
        line.sort(key=lambda c: c.x0)
    lines.sort(key=lambda line: (min(c.cy for c in line), min(c.x0 for c in line)))
    return lines


def _line_spans(line: Sequence[_CharPx]) -> list[_Token]:
    if not line:
        return []
    visible = [c for c in line if not c.ch.isspace()]
    if not visible:
        return []
    heights = sorted(c.height for c in visible)
    median_h = max(4.0, heights[len(heights) // 2])
    gap_limit = max(1.5, 0.30 * median_h)
    spans: list[_Token] = []
    current: list[_CharPx] = []
    for ch in line:
        if ch.ch.isspace():
            if current:
                spans.append(_make_token(current))
                current = []
            continue
        if current and ch.x0 - current[-1].x1 > gap_limit:
            spans.append(_make_token(current))
            current = [ch]
        else:
            current.append(ch)
    if current:
        spans.append(_make_token(current))
    return [s for s in spans if s.visual]


def _make_token(chars: Sequence[_CharPx]) -> _Token:
    visual = "".join(c.ch for c in chars)
    return _Token(
        visual,
        list(chars),
        min(c.x0 for c in chars),
        min(c.y0 for c in chars),
        max(c.x1 for c in chars),
        max(c.y1 for c in chars),
    )


def _rtl_cluster_reverse(text: str) -> str:
    """Reverse an Arabic RTL visual token by base+combining-mark clusters."""
    clusters: list[str] = []
    for ch in text:
        if clusters and _is_combining(ch):
            clusters[-1] += ch
        else:
            clusters.append(ch)
    return "".join(reversed(clusters))


def _is_combining(ch: str) -> bool:
    import unicodedata

    return unicodedata.category(ch) in ("Mn", "Me", "Cf")


def _logical_line(tokens: Sequence[_Token]) -> str:
    if not tokens:
        return ""
    joined_visual = " ".join(t.visual for t in tokens)
    arabic = len(_ARABIC_LETTER_RE.findall(joined_visual))
    latin = len(_LATIN_LETTER_RE.findall(joined_visual))
    if arabic == 0 or arabic < latin:
        return joined_visual

    def token_logical(tok: _Token) -> str:
        # Only reverse tokens made purely of Arabic letters/marks; numeric tokens keep their LTR order.
        if _NUMBER_RE.search(tok.visual):
            return tok.visual
        if _ARABIC_LETTER_RE.search(tok.visual) and not _LATIN_LETTER_RE.search(tok.visual):
            return _rtl_cluster_reverse(tok.visual)
        return tok.visual

    return " ".join(token_logical(t) for t in reversed(tokens))


def _normalize_number(raw: str) -> str | None:
    text = raw.translate(_DIGIT_TRANS)
    text = text.replace("\u066C", ",").replace("\u066B", ".")
    sign = ""
    if text[:1] in ("+", "-"):
        sign, text = text[0], text[1:]
    if text.count(".") > 1:
        return None
    int_part, dot, frac = text.partition(".")
    if "," in int_part:
        groups = int_part.split(",")
        if not all(g.isdigit() for g in groups) or len(groups[0]) > 3 or any(len(g) != 3 for g in groups[1:]):
            return None
        int_part = "".join(groups)
    if not int_part.isdigit() or (dot and not frac.isdigit()):
        return None
    normalized = int_part + (f".{frac}" if dot else "")
    if not math.isfinite(float(normalized)):
        return None
    return sign + normalized


def _line_analysis(tokens: Sequence[_Token]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str, str]:
    """Return ``(values, labels, visual_text, logical_text)`` for one visual line."""
    visual_text = " ".join(t.visual for t in tokens).strip()
    logical_text = _logical_line(tokens).strip()
    values: list[dict[str, Any]] = []
    for i, tok in enumerate(tokens):
        matches = list(_NUMBER_RE.finditer(tok.visual))
        if not matches:
            continue
        for match in matches:
            raw_num = match.group("num")
            sign = match.group("sign") or ""
            normalized = _normalize_number(sign + raw_num)
            unit = match.group("unit") or None
            if unit is None and i + 1 < len(tokens) and tokens[i + 1].visual in _UNIT_WORDS:
                unit = tokens[i + 1].visual
            entry: dict[str, Any] = {
                "observed_text": match.group(0),
                "normalized": normalized,
                "unit": unit,
                "box_px": [round(tok.x0, 1), round(tok.y0, 1), round(tok.x1, 1), round(tok.y1, 1)],
                "line": logical_text if logical_text else visual_text,
                "status": "observed",
            }
            values.append(entry)
    labels: list[dict[str, Any]] = []
    if visual_text:
        labels.append(
            {
                "text": logical_text or visual_text,
                "visual_text": visual_text,
                "box_px": [
                    round(min(t.x0 for t in tokens), 1),
                    round(min(t.y0 for t in tokens), 1),
                    round(max(t.x1 for t in tokens), 1),
                    round(max(t.y1 for t in tokens), 1),
                ],
            }
        )
    return values, labels, visual_text, logical_text


def _figure_record(page: Page, asset: Asset, cache: _PdfTextCache) -> dict[str, Any]:
    base: dict[str, Any] = {
        "page": page.name,
        "asset_file": asset.file,
        "bbox_px": [int(v) for v in asset.box],
        "origin": asset.origin or ("pdf_vector_table" if asset.table_source == "pdf_vector" else "page_render_crop"),
        "status": "unreadable",
        "text_status": "unreadable",
        "value_status": "unreadable",
        "inferred": False,
        "method": "none",
        "values": [],
        "labels": [],
        "reason": "",
    }
    src = page.source
    if src is None:
        base["reason"] = "image_page_has_no_pdf_text_layer"
        return base
    if src.scan:
        base["reason"] = "scan_image_page_has_no_pdf_text_layer"
        return base
    if page.rotation not in (0, 360):
        base["reason"] = f"page_rotated_by_ocr_orientation_{page.rotation}_unsupported"
        return base
    width_pt, height_pt, rotate, chars, err = cache.page_chars(src.pdf, src.index)
    if err is not None:
        base["reason"] = err
        return base
    if rotate % 360 != 0:
        base["reason"] = f"unsupported_page_rotation_{rotate}"
        return base
    if chars is None:
        base["reason"] = "no_pdf_text_layer"
        return base
    selected = _chars_in_box(
        chars,
        width_pt=width_pt,
        height_pt=height_pt,
        page_width=page.width,
        page_height=page.height,
        box=asset.box,
    )
    if not selected:
        base["reason"] = "no_visible_text_inside_figure"
        return base
    lines = _group_lines(selected)
    all_values: list[dict[str, Any]] = []
    all_labels: list[dict[str, Any]] = []
    for line in lines:
        tokens = _line_spans(line)
        values, labels, _visual, _logical = _line_analysis(tokens)
        all_values.extend(values)
        all_labels.extend(labels)
    if not all_labels and not all_values:
        base["reason"] = "no_visible_text_inside_figure"
        return base
    base["text_status"] = "observed"
    base["labels"] = all_labels
    base["values"] = all_values
    base["method"] = "visible_pdf_text_layer_and_char_geometry"
    if all_values:
        base["status"] = "observed"
        base["value_status"] = "observed"
        base["reason"] = "explicit_visible_numeric_values_extracted"
    else:
        base["status"] = "unreadable"
        base["value_status"] = "unreadable"
        base["reason"] = "visible_text_has_no_explicit_numeric_values"
    return base


def build_figure_data(
    pages: Sequence[Page],
    *,
    pdf_snapshots: Mapping[str, tuple[Path, str]] | None = None,
) -> dict[str, Any]:
    """Build the independent ``book.figures.json`` payload without touching pages or assets."""
    cache = _PdfTextCache(pdf_snapshots)
    payload: dict[str, Any] = {
        "schema_version": FIGURE_DATA_SCHEMA_VERSION,
        "kind": "sirag_figure_data",
        "method": "visible_pdf_text_layer_only",
        "inferred": False,
        "note": FIGURE_DATA_NOTE,
        "pages": [],
    }
    try:
        for page in pages:
            pictures = [a for a in page.assets if a.label == "picture"]
            if not pictures:
                continue
            records = [_figure_record(page, asset, cache) for asset in pictures]
            payload["pages"].append(
                {
                    "page": page.name,
                    "source_name": page.source_name,
                    "width": page.width,
                    "height": page.height,
                    "figures": records,
                }
            )
    finally:
        cache.close()
    return payload
