"""Spatial-band 1-to-1 page layout engine for faithful DOCX and HTML reconstruction.

Decomposes every analyzed ``Page`` into exact geometric bands derived from OCR & layout
bounding boxes:
- Two-sided bilingual glossary pages -> side-by-side 4-column compact table (1 original page = 1 output page).
- Two-column & mixed pages -> ordered sequence of ``FullBand`` (spanning full width, e.g. wide maps/titles)
  and ``TwoColBand`` (right column physically locked on right, left column physically locked on left).
- Single-column pages -> single ``FullBand`` preserving headings, paragraphs, tables, poetry, footnotes, and images.

Every figure is sized proportionally to its exact original fraction of the page, and an adaptive
per-page vertical budget prevents text/images from spilling onto extra pages so academic citation
page numbers stay 1-to-1 with the original book.
"""

from __future__ import annotations

import io
import logging
import math
import re
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import quote, unquote
from xml.sax.saxutils import escape as xml_escape

from PIL import Image, ImageFont

from .arabic_post import clean_arabic_text
from .export import grid as table_grid
from .geometry import contains_center, line_height
from .layout_fidelity import (
    IMAGE_MIME_BY_EXT,
    _script_counts,
    _split_into_page_halves,
    _split_merged_bilingual,
    detect_image_format,
    is_vertical_edge_noise,
    looks_like_seealso_cue,
    looks_like_subheading_cue,
    optimize_image_bytes,
    sentence_looks_incomplete,
)
from .page import Asset, Line, Page
from .roles import OUT_OF_FLOW, Role
from .table_export import bidi_runs, docx_table_xml, html_table, table_from_block

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------- Data model


@dataclass
class FlowBlock:
    """One semantic unit inside a column or full-width band."""

    kind: str  # heading, paragraph, matn, couplet, marginalia, note, code, figure, table, ornament
    y0: float
    y1: float
    box: tuple[float, float, float, float]
    text: str = ""
    parts: list[str] = field(default_factory=list)
    rows: list[list[str]] = field(default_factory=list)
    spans: list[list[tuple[int, int]]] = field(default_factory=list)
    src: str = ""
    caption: str = ""
    anchor: str = ""
    raw_lines: int = 1
    table_grid: dict | None = None


@dataclass
class FullBand:
    blocks: list[FlowBlock]


@dataclass
class TwoColBand:
    right: list[FlowBlock]
    left: list[FlowBlock]


@dataclass
class GlossaryBand:
    right_rows: list[tuple[str, str]]
    left_rows: list[tuple[str, str]]  # empty when single-side glossary


Band = FullBand | TwoColBand | GlossaryBand


@dataclass
class PageLayout:
    page_index: int  # 1-based physical page number
    printed_page: str | None
    width: float
    height: float
    bands: list[Band]
    headings: list[tuple[str, str]] = field(default_factory=list)  # (anchor, text)
    page_width_pt: float | None = None  # real PDF page width in points (A39)
    page_height_pt: float | None = None  # real PDF page height in points
    rotation: int = 0
    crop_box: tuple[float, float, float, float] | None = None


# ---------------------------------------------------------------- Bilingual glossary (preserving 2 sides)


def _extract_pairs_from_half(half: Sequence[Line], hm: float) -> tuple[list[tuple[str, str]], int, int]:
    row_groups: list[tuple[float, list[Line]]] = []
    for ln in sorted(half, key=lambda x: (x.box[1] + x.box[3]) / 2):
        cy = (ln.box[1] + ln.box[3]) / 2
        if row_groups and abs(cy - row_groups[-1][0]) < 0.62 * hm:
            row_groups[-1][1].append(ln)
        else:
            row_groups.append((cy, [ln]))

    pairs: list[tuple[str, str]] = []
    total = 0
    matched = 0
    for _, grp in row_groups:
        total += 1
        grp_rtl = sorted(grp, key=lambda x: -x.box[2])
        if len(grp_rtl) == 2:
            t_right = grp_rtl[0].text.strip()
            t_left = grp_rtl[1].text.strip()
            ar_r, la_r = _script_counts(t_right)
            ar_l, la_l = _script_counts(t_left)
            if ar_r >= 2 and ar_r > la_r and la_l >= 2 and la_l > ar_l:
                pairs.append((t_right, t_left))
                matched += 1
                continue
            if la_r >= 2 and la_r > ar_r and ar_l >= 2 and ar_l > la_l:
                pairs.append((t_left, t_right))
                matched += 1
                continue
        elif len(grp_rtl) == 1:
            split = _split_merged_bilingual(grp_rtl[0].text)
            if split is not None:
                pairs.append(split)
                matched += 1
                continue
        else:
            ar_parts, la_parts = [], []
            for ln in grp_rtl:
                a, la = _script_counts(ln.text)
                if a > la and a > 0:
                    ar_parts.append(ln.text.strip())
                elif la > a and la > 0:
                    la_parts.append(ln.text.strip())
            if ar_parts and la_parts:
                pairs.append((" ".join(ar_parts), " ".join(reversed(la_parts))))
                matched += 1
                continue
        # Unmatched stray line inside a confirmed glossary half: keep its text so nothing is lost
        raw_text = " ".join(ln.text.strip() for ln in grp_rtl if ln.text.strip())
        if raw_text:
            a, la = _script_counts(raw_text)
            pairs.append((raw_text, "") if a >= la else ("", raw_text))
    return pairs, matched, total


def detect_glossary_band(page: Page) -> GlossaryBand | None:
    """Detect a 1-side or 2-side bilingual Arabic <-> English glossary page."""
    if any(a.label in ("picture", "table") for a in page.assets):
        return None
    hm = line_height([ln.box for ln in page.lines]) if page.lines else 24.0
    candidates = [
        ln
        for ln in page.lines
        if ln.role not in OUT_OF_FLOW
        and ln.role not in (Role.PAGE_NUMBER, Role.HEADER, Role.FOOTNOTE, Role.MARGINALIA)
        and not is_vertical_edge_noise(ln.box, ln.text, page.width, hm)
    ]
    if len(candidates) < 12:
        return None

    halves = _split_into_page_halves(candidates, page.width)
    if len(halves) == 2:
        r_pairs, r_m, r_t = _extract_pairs_from_half(halves[0], hm)
        l_pairs, l_m, l_t = _extract_pairs_from_half(halves[1], hm)
        total = r_t + l_t
        matched = r_m + l_m
        if matched >= 8 and total > 0 and (matched / total) >= 0.62:
            return GlossaryBand(right_rows=r_pairs, left_rows=l_pairs)
    else:
        r_pairs, r_m, r_t = _extract_pairs_from_half(halves[0], hm)
        if r_m >= 8 and r_t > 0 and (r_m / r_t) >= 0.62:
            return GlossaryBand(right_rows=r_pairs, left_rows=[])
    return None


# ---------------------------------------------------------------- Spatial gutter & band decomposition


def _find_gutter(
    page: Page,
    content_boxes: Sequence[tuple[float, float, float, float]],
    asset_boxes: Sequence[tuple[float, float, float, float]],
) -> float | None:
    w, h = float(page.width or 0), float(page.height or 0)
    if w <= 0 or h <= 0 or w > 1.15 * h or len(content_boxes) < 4:
        return None

    best_gx = 0.5 * w
    best_cross = len(content_boxes) + 1
    for step in range(25):
        gx = (0.44 + 0.12 * (step / 24.0)) * w
        cross = sum(1 for b in content_boxes if b[0] < gx - 0.006 * w and b[2] > gx + 0.006 * w)
        if cross < best_cross:
            best_cross = cross
            best_gx = gx

    right_lines = [b for b in content_boxes if b[0] >= best_gx - 0.015 * w]
    left_lines = [b for b in content_boxes if b[2] <= best_gx + 0.015 * w]
    right_assets = [b for b in asset_boxes if b[0] >= best_gx - 0.025 * w]
    left_assets = [b for b in asset_boxes if b[2] <= best_gx + 0.025 * w]

    has_right = len(right_lines) >= 2 or len(right_assets) >= 1
    has_left = len(left_lines) >= 2 or len(left_assets) >= 1
    total_units = len(right_lines) + len(left_lines) + len(right_assets) + len(left_assets)
    if not (has_right and has_left) or total_units < 3:
        return None

    r_all = right_lines + right_assets
    l_all = left_lines + left_assets
    r_y0, r_y1 = min(b[1] for b in r_all), max(b[3] for b in r_all)
    l_y0, l_y1 = min(b[1] for b in l_all), max(b[3] for b in l_all)
    overlap = min(r_y1, l_y1) - max(r_y0, l_y0)
    min_span = max(1.0, min(r_y1 - r_y0, l_y1 - l_y0))
    if overlap < 0.20 * min_span:
        return None

    if best_cross > max(4, int(0.26 * len(content_boxes))):
        return None
    return best_gx


def _is_latin_dominant(text: str) -> bool:
    ar, la = _script_counts(text)
    return la >= 4 and la > 3 * ar


def _is_latin_citation_tail(text: str) -> bool:
    """Short trailing fragment of an English reference (e.g. 'pp. 882 - 883.', '865.', '1541-A)')."""
    import re

    t = (text or "").strip()
    if not t or _script_counts(t)[0] > 0:
        return False
    return bool(re.match(r"^(?:pp?\.?\s*\d+|\d{1,5}\s*[.\-–—)\s]*$|\d+-[A-Za-z]\)$|vol\.?|no\.?)", t, re.IGNORECASE))


def _is_source_credit_line(text: str) -> bool:
    import re

    return bool(re.match(r"^\s*[\(\[]?\s*(?:المصدر|مصدر الصورة|مصدر المرئية|تصوير المؤلف|تصوير)\s*[:：]", text or ""))


def _starts_numbered_item(text: str) -> bool:
    """Detect numbered items, hierarchical numbers, bullets, lettered items, and Arabic ordinals."""
    import re

    from ..alphabet import strip_diacritics

    t = strip_diacritics((text or "").strip())
    if not t:
        return False
    return bool(
        re.match(
            r"^(?:"
            r"[•●▪▫■□◆◇❖➤➢✓✔\*]\s*\S"
            r"|[\-–—]\s+\S"
            r"|[\(\[]?[0-9٠-٩۰-۹]{1,3}(?:\.[0-9٠-٩۰-۹]{1,3})*\s*[\.\-\)\]:]"
            r"|[\(«]?[أبجدهوزحط](?:ـ)?[\s»\)\-:.]"
            r"|\([A-Za-z]\)\s|\b[A-Za-z]\)\s"
            r"|(?:أولا|ثانيا|ثالثا|رابعا|خامسا|سادسا|سابعا|ثامنا|تاسعا|عاشرا)\s*[:：\-]"
            r"|(?:المرحلة|الخطوة|المحور|البند)\s+(?:الأولى|الثانية|الثالثة|الرابعة|الخامسة|الأول|الثاني|الثالث)"
            r")",
            t,
        )
    )


def _starts_labeled_item(text: str) -> bool:
    """Detect structured sub-items opening with a concise label followed by a colon
    (e.g. 'تطوير المهارات المهنية: ...').
    """
    import re

    from ..alphabet import strip_diacritics

    t = strip_diacritics((text or "").strip())
    if not t or len(t) < 8:
        return False
    m = re.match(r"^([^:：.،؛؟!]{2,42})\s*[:：]\s+\S", t)
    if not m:
        return False
    head_words = m.group(1).strip().split()
    return 1 <= len(head_words) <= 6


def _ends_with_colon(text: str) -> bool:
    return bool((text or "").rstrip().endswith((":", "：")))


def _format_cite_label(page_index: int, printed_page: str | None) -> str | None:
    """Return the authentic printed page label (e.g. 'ص ١٣٥', 'ص 8', 'ص v'), or None on cover/unnumbered pages.

    Honors the original printed page number wherever it appears (any corner, top/bottom, digits or Roman numerals)
    without adding extra '(صفحة الملف: ...)' clutter or fabricating page numbers onto unnumbered covers.
    """
    import re

    if not printed_page:
        return None
    clean_p = printed_page.strip()
    if not clean_p:
        return None

    # Roman numeral front-matter pages (i, ii, iii, iv, v, ...)
    roman_m = re.fullmatch(r"[\s\-–—()\[\]]*(x{0,2}(?:ix|iv|v?i{1,3})|v|x)[\s\-–—()\[\]]*", clean_p, re.IGNORECASE)
    if roman_m:
        return f"ص {roman_m.group(1).lower()}"

    to_ascii = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
    tokens = re.findall(r"[0-9٠-٩۰-۹]+", clean_p)
    if tokens:
        parsed = [(tok, int(tok.translate(to_ascii))) for tok in tokens]
        exact = [tok for tok, val in parsed if val == page_index]
        if exact:
            return f"ص {exact[0]}"
        # Trust the clean printed number closest to page_index (covers front-matter offsets like -10, -8, etc.)
        near = sorted((abs(val - page_index), tok) for tok, val in parsed if val > 0)
        if near:
            return f"ص {near[0][1]}"
    return None


def _union_box(boxes: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    return (
        min(float(b[0]) for b in boxes),
        min(float(b[1]) for b in boxes),
        max(float(b[2]) for b in boxes),
        max(float(b[3]) for b in boxes),
    )


def _group_lane_items(
    line_ids: Sequence[int],
    asset_items: Sequence[tuple[Asset, list[int], tuple[float, float, float, float]]],
    lines: Sequence[Line],
    partner: dict[int, int],
    rescued_headings: set[int],
    hm: float,
    anchor_counter: list[int],
    page_headings: list[tuple[str, str]],
) -> list[FlowBlock]:
    """Convert lines and visual assets belonging to ONE spatial lane into ordered FlowBlocks."""
    # Build raw timeline of ('line', idx, y0) and ('asset', asset_tuple, y0) sorted strictly top-to-bottom.
    events: list[tuple[float, int, str, object]] = []
    for idx in line_ids:
        events.append((float(lines[idx].box[1]), 0, "line", idx))
    for _k, a_tup in enumerate(asset_items):
        events.append((float(a_tup[2][1]), 1, "asset", a_tup))
    events.sort(key=lambda e: (e[0], e[1]))

    blocks: list[FlowBlock] = []
    done: set[int] = set()
    deferred_assets: list[tuple[Asset, list[int], tuple[float, float, float, float]]] = []

    open_para_lines: list[int] = []
    open_para_kind: str = "paragraph"
    open_code_lines: list[int] = []

    def _make_asset_block(a: Asset, cap_ids: list[int], ubox: tuple[float, float, float, float]) -> FlowBlock:
        caption = clean_arabic_text(" ".join(lines[i].text.strip() for i in cap_ids if lines[i].text.strip()))
        if a.label == "table" and (a.table_grid or any(c.strip() for row in a.cells for c in row)):
            spans = [[(int(s[0]), int(s[1])) for s in row] for row in a.spans] if a.spans else []
            return FlowBlock(
                kind="table",
                y0=ubox[1],
                y1=ubox[3],
                box=(float(a.box[0]), float(a.box[1]), float(a.box[2]), float(a.box[3])),
                rows=[list(r) for r in a.cells],
                spans=spans,
                caption=caption,
                raw_lines=max(1, len(a.cells)),
                table_grid=a.table_grid,
            )
        if a.label == "ornament":
            return FlowBlock(
                kind="ornament",
                y0=ubox[1],
                y1=ubox[3],
                box=(float(a.box[0]), float(a.box[1]), float(a.box[2]), float(a.box[3])),
                src=f"assets/{a.file}",
            )
        return FlowBlock(
            kind="figure",
            y0=ubox[1],
            y1=ubox[3],
            box=(float(a.box[0]), float(a.box[1]), float(a.box[2]), float(a.box[3])),
            src=f"assets/{a.file}",
            caption=caption,
            raw_lines=max(1, len(cap_ids)),
        )

    def flush_deferred() -> None:
        if not deferred_assets:
            return
        pending = list(deferred_assets)
        deferred_assets.clear()
        for a, cap_ids, ubox in pending:
            blocks.append(_make_asset_block(a, cap_ids, ubox))

    def flush_code() -> None:
        if not open_code_lines:
            return
        ubox = _union_box([lines[i].box for i in open_code_lines])
        blocks.append(
            FlowBlock(
                kind="code",
                y0=ubox[1],
                y1=ubox[3],
                box=ubox,
                text="\n".join(lines[i].text for i in open_code_lines),
                raw_lines=len(open_code_lines),
            )
        )
        open_code_lines.clear()

    def flush_para() -> None:
        if not open_para_lines:
            flush_deferred()
            return
        ubox = _union_box([lines[i].box for i in open_para_lines])
        text = " ".join(lines[i].text.strip() for i in open_para_lines if lines[i].text.strip())
        text = clean_arabic_text(text)
        if text:
            blocks.append(
                FlowBlock(
                    kind=open_para_kind,
                    y0=ubox[1],
                    y1=ubox[3],
                    box=ubox,
                    text=text,
                    raw_lines=len(open_para_lines),
                )
            )
        open_para_lines.clear()
        flush_deferred()

    # Track right edge of body lines in this lane for clean paragraph-start detection
    lane_x1 = max((lines[i].box[2] for i in line_ids), default=0.0)
    lane_x0 = min((lines[i].box[0] for i in line_ids), default=0.0)
    lane_w = max(1.0, lane_x1 - lane_x0)

    ev_idx = 0
    while ev_idx < len(events):
        _, _, kind, payload = events[ev_idx]
        ev_idx += 1

        if kind == "asset":
            a, cap_ids, ubox = payload  # type: ignore[misc]
            if open_para_lines:
                cur_txt = " ".join(lines[i].text.strip() for i in open_para_lines)
                if sentence_looks_incomplete(cur_txt):
                    deferred_assets.append((a, cap_ids, ubox))
                    continue
            flush_code()
            flush_para()
            blocks.append(_make_asset_block(a, cap_ids, ubox))
            continue

        i = int(payload)  # type: ignore[arg-type]
        if i in done:
            continue
        ln = lines[i]
        # Attach orphan '(المصدر: ...)' credit line immediately following a figure into its caption
        if (
            not open_para_lines
            and blocks
            and blocks[-1].kind == "figure"
            and _is_source_credit_line(ln.text)
            and 0 <= ln.box[1] - blocks[-1].y1 < 2.2 * hm
        ):
            extra_cap = clean_arabic_text(ln.text.strip())
            blocks[-1].caption = f"{blocks[-1].caption} {extra_cap}".strip()
            blocks[-1].y1 = max(blocks[-1].y1, float(ln.box[3]))
            done.add(i)
            continue

        role = Role.HEADING if i in rescued_headings else (Role.BODY if looks_like_seealso_cue(ln.text) else ln.role)

        if role == Role.CODE:
            flush_para()
            open_code_lines.append(i)
            done.add(i)
            continue

        flush_code()

        if role == Role.POETRY and i in partner and partner[i] not in done:
            flush_para()
            b_idx = partner[i]
            done.add(i)
            done.add(b_idx)
            ubox = _union_box([ln.box, lines[b_idx].box])
            blocks.append(
                FlowBlock(
                    kind="couplet",
                    y0=ubox[1],
                    y1=ubox[3],
                    box=ubox,
                    parts=[ln.text.strip(), lines[b_idx].text.strip()],
                    raw_lines=1,
                )
            )
            continue

        if role == Role.HEADING:
            flush_para()
            h_ids = [i]
            done.add(i)
            # Merge immediate stacked heading continuation lines in this lane (except distinct subheading cues)
            while not looks_like_subheading_cue(lines[i].text) and ev_idx < len(events) and events[ev_idx][2] == "line":
                nxt_i = int(events[ev_idx][3])  # type: ignore[arg-type]
                if nxt_i in done:
                    ev_idx += 1
                    continue
                nxt_ln = lines[nxt_i]
                nxt_role = Role.HEADING if nxt_i in rescued_headings else nxt_ln.role
                prev_ln = lines[h_ids[-1]]
                gap_y = nxt_ln.box[1] - prev_ln.box[3]
                if (
                    nxt_role == Role.HEADING
                    and nxt_i not in rescued_headings
                    and not looks_like_subheading_cue(nxt_ln.text)
                    and -0.4 * hm <= gap_y < 0.85 * hm
                ):
                    h_ids.append(nxt_i)
                    done.add(nxt_i)
                    ev_idx += 1
                else:
                    break
            ubox = _union_box([lines[k].box for k in h_ids])
            h_text = clean_arabic_text(" ".join(lines[k].text.strip() for k in h_ids if lines[k].text.strip()))
            anchor = f"h{anchor_counter[0]}"
            anchor_counter[0] += 1
            page_headings.append((anchor, h_text))
            blocks.append(
                FlowBlock(
                    kind="heading",
                    y0=ubox[1],
                    y1=ubox[3],
                    box=ubox,
                    text=h_text,
                    anchor=anchor,
                    raw_lines=len(h_ids),
                )
            )
            continue

        prev_is_latin = bool(open_para_lines and _is_latin_dominant(lines[open_para_lines[-1]].text))
        cur_is_latin = _is_latin_dominant(ln.text)
        cur_is_latin_tail = _is_latin_citation_tail(ln.text)

        target_kind = (
            "matn"
            if role == Role.MATN
            else "marginalia"
            if role == Role.MARGINALIA
            else "paragraph"
            if (role == Role.FOOTNOTE and (cur_is_latin or (prev_is_latin and cur_is_latin_tail)))
            else "note"
            if role == Role.FOOTNOTE
            else "paragraph"
        )
        # Start a new paragraph cleanly, preserving numbered lists, bullets, labeled sub-items & short line endings
        new_para = False
        if open_para_lines:
            prev_ln = lines[open_para_lines[-1]]
            gap_y = ln.box[1] - prev_ln.box[3]
            prev_short_rtl = (prev_ln.box[0] - lane_x0) > 0.30 * lane_w
            prev_ended_early = (prev_ln.box[0] - lane_x0) > 0.20 * lane_w and not sentence_looks_incomplete(
                prev_ln.text
            )
            right_indent_jump = abs(ln.box[2] - prev_ln.box[2]) > 0.06 * lane_w and (
                prev_short_rtl or _starts_numbered_item(ln.text) or _starts_labeled_item(ln.text)
            )
            if prev_is_latin and (cur_is_latin or cur_is_latin_tail):
                # In LTR English references, IGNORE RTL ln.start (left-aligned lines look right-indented to RTL rules!)
                if _starts_numbered_item(ln.text) or gap_y > 0.95 * hm or open_para_kind != target_kind:
                    new_para = True
            elif (
                open_para_kind != target_kind
                or looks_like_seealso_cue(ln.text)
                or _starts_numbered_item(ln.text)
                or _starts_labeled_item(ln.text)
                or _ends_with_colon(prev_ln.text)
                or prev_short_rtl
                or prev_ended_early
                or right_indent_jump
                or role == Role.CAPTION
                or gap_y > 0.85 * hm
                or (
                    ln.start
                    and not sentence_looks_incomplete(prev_ln.text)
                    and not looks_like_seealso_cue(lines[open_para_lines[0]].text)
                )
            ):
                new_para = True
        if new_para:
            flush_para()
        open_para_kind = target_kind
        open_para_lines.append(i)
        done.add(i)

    flush_code()
    flush_para()
    return blocks


def _source_geometry_fields(page: Page) -> dict:
    src = page.source
    if src is None:
        return {}
    return {
        "page_width_pt": src.width_pt,
        "page_height_pt": src.height_pt,
        "rotation": src.rotation,
        "crop_box": src.crop_box,
    }


def analyze_page_layout(page: Page, page_index: int, anchor_counter: list[int]) -> PageLayout:
    """Decompose a single analyzed ``Page`` into exact spatial bands."""
    w = float(page.width or 1556)
    h = float(page.height or 2200)
    page_headings: list[tuple[str, str]] = []
    geom_fields = _source_geometry_fields(page)

    glossary = detect_glossary_band(page)
    if glossary is not None:
        return PageLayout(
            page_index=page_index,
            printed_page=page.printed_page,
            width=w,
            height=h,
            bands=[glossary],
            headings=page_headings,
            **geom_fields,
        )

    lines = page.lines
    hm = line_height([ln.box for ln in lines]) if lines else 24.0
    partner = {a: b for a, b in page.pairs} | {b: a for a, b in page.pairs}

    in_asset = {
        i
        for a in page.assets
        if a.label in ("table", "picture") and not a.text
        for i, x in enumerate(lines)
        if contains_center(a.box, x.box)
    }
    rescued_headings = {
        i for i, ln in enumerate(lines) if ln.role in (Role.CAPTION, Role.BODY) and looks_like_subheading_cue(ln.text)
    }
    edge_noise = {i for i, ln in enumerate(lines) if is_vertical_edge_noise(ln.box, ln.text, w, hm)}

    # Group each asset with its caption lines, cutting strictly above any 'راجع:' / 'مراجع مختارة:' cue
    # so a photo caption never swallows a cross-reference list printed beneath it.
    caption_claimed: set[int] = set()
    asset_units: list[tuple[Asset, list[int], tuple[float, float, float, float]]] = []
    for a in page.assets:
        ordered_caps = sorted(
            (i for i in a.caption_lines if i not in edge_noise),
            key=lambda idx: lines[idx].box[1],
        )
        cap_ids: list[int] = []
        for idx in ordered_caps:
            if idx in rescued_headings or looks_like_seealso_cue(lines[idx].text):
                break
            cap_ids.append(idx)
        caption_claimed.update(cap_ids)
        boxes = [a.box, *(lines[i].box for i in cap_ids)]
        asset_units.append((a, cap_ids, _union_box(boxes)))

    flow_line_ids = [
        i
        for i in page.order
        if i not in in_asset
        and i not in caption_claimed
        and i not in edge_noise
        and lines[i].role not in OUT_OF_FLOW
        and lines[i].role not in (Role.PAGE_NUMBER, Role.HEADER)
    ]

    content_boxes = [
        (float(lines[i].box[0]), float(lines[i].box[1]), float(lines[i].box[2]), float(lines[i].box[3]))
        for i in flow_line_ids
    ]
    asset_boxes = [u[2] for u in asset_units if u[0].label in ("picture", "table")]

    gutter_x = _find_gutter(page, content_boxes, asset_boxes)

    if gutter_x is None:
        blocks = _group_lane_items(
            flow_line_ids,
            asset_units,
            lines,
            partner,
            rescued_headings,
            hm,
            anchor_counter,
            page_headings,
        )
        return PageLayout(
            page_index=page_index,
            printed_page=page.printed_page,
            width=w,
            height=h,
            bands=[FullBand(blocks)] if blocks else [],
            headings=page_headings,
            **geom_fields,
        )

    # Classify lines and assets into FULL (crossing gutter), RIGHT (>= gutter), LEFT (< gutter)
    tol = 0.03 * w
    full_lines: list[int] = []
    right_lines: list[int] = []
    left_lines: list[int] = []

    for i in flow_line_ids:
        b = lines[i].box
        if b[0] < gutter_x - tol and b[2] > gutter_x + tol:
            full_lines.append(i)
        elif (b[0] + b[2]) / 2 >= gutter_x:
            right_lines.append(i)
        else:
            left_lines.append(i)

    full_assets: list[tuple[Asset, list[int], tuple[float, float, float, float]]] = []
    right_assets: list[tuple[Asset, list[int], tuple[float, float, float, float]]] = []
    left_assets: list[tuple[Asset, list[int], tuple[float, float, float, float]]] = []

    for a_tup in asset_units:
        b = a_tup[0].box
        if b[0] < gutter_x - tol and b[2] > gutter_x + tol:
            full_assets.append(a_tup)
        elif (b[0] + b[2]) / 2 >= gutter_x:
            right_assets.append(a_tup)
        else:
            left_assets.append(a_tup)

    # Partition vertically using FULL-width dividers (e.g. top full banner or bottom full map)
    full_blocks = _group_lane_items(
        full_lines,
        full_assets,
        lines,
        partner,
        rescued_headings,
        hm,
        anchor_counter,
        page_headings,
    )
    full_blocks.sort(key=lambda b: b.y0)

    # Split intervals around full_blocks: (-inf, fb0.y0), fb0, (fb0.y1, fb1.y0), fb1, ...
    bands: list[Band] = []
    y_cursor = -1e9

    def _emit_two_col_slice(y_lo: float, y_hi: float) -> None:
        r_l = [i for i in right_lines if y_lo <= (lines[i].box[1] + lines[i].box[3]) / 2 < y_hi]
        l_l = [i for i in left_lines if y_lo <= (lines[i].box[1] + lines[i].box[3]) / 2 < y_hi]
        r_a = [a for a in right_assets if y_lo <= (a[2][1] + a[2][3]) / 2 < y_hi]
        l_a = [a for a in left_assets if y_lo <= (a[2][1] + a[2][3]) / 2 < y_hi]
        if not (r_l or l_l or r_a or l_a):
            return
        r_blocks = _group_lane_items(r_l, r_a, lines, partner, rescued_headings, hm, anchor_counter, page_headings)
        l_blocks = _group_lane_items(l_l, l_a, lines, partner, rescued_headings, hm, anchor_counter, page_headings)
        if r_blocks or l_blocks:
            bands.append(TwoColBand(right=r_blocks, left=l_blocks))

    for fb in full_blocks:
        _emit_two_col_slice(y_cursor, fb.y0)
        if bands and isinstance(bands[-1], FullBand):
            bands[-1].blocks.append(fb)
        else:
            bands.append(FullBand([fb]))
        y_cursor = fb.y1

    _emit_two_col_slice(y_cursor, 1e9)

    return PageLayout(
        page_index=page_index,
        printed_page=page.printed_page,
        width=w,
        height=h,
        bands=bands,
        headings=page_headings,
        **geom_fields,
    )


def analyze_book_layouts(pages: Sequence[Page]) -> list[PageLayout]:
    anchor_counter = [0]
    layouts: list[PageLayout] = []
    for idx, p in enumerate(pages, start=1):
        pnum = p.page_number if p.page_number is not None else idx
        layouts.append(analyze_page_layout(p, pnum, anchor_counter))
    return layouts


# ---------------------------------------------------------------- HTML Renderer (Spatial-Band 1-to-1)


SPATIAL_CSS = (
    "body{direction:rtl;font-family:'Amiri','Traditional Arabic','Segoe UI',serif;"
    "background:#eef2f3;color:#111827;margin:0;padding:1.2em;line-height:1.65}"
    " .book-page{max-width:860px;min-height:1020px;margin:1.4em auto;padding:1.8em 2.1em 1.2em;"
    "background:#fff;border:1px solid #d1d5db;border-radius:6px;box-shadow:0 2px 10px rgba(0,0,0,.07);"
    "display:flex;flex-direction:column;justify-content:space-between;box-sizing:border-box}"
    " .page-content{flex:1}"
    " .band-full{margin:.4em 0}"
    " .band-twocol{display:grid;grid-template-columns:1fr 1fr;gap:1.8em;align-items:start;margin:.4em 0}"
    " .col-right,.col-left{min-width:0}"
    " .col-right{border-left:1px solid #eceff1;padding-left:1em}"
    " h3{margin:.55em 0 .25em;font-size:1.12em;color:#0f172a}"
    " p{margin:0 0 .45em;text-align:justify}"
    " blockquote.matn{margin:.5em 0;padding:.45em .8em;border-right:3px solid #555;background:#f8f6f0}"
    " figure{margin:.55em auto;text-align:center} figure img{max-width:100%;height:auto;border-radius:3px}"
    " figcaption{font-size:.86em;color:#374151;margin-top:.25em;text-align:center}"
    " .beyt{display:flex;justify-content:space-between;margin:.2em 1em} .beyt span{width:46%;text-align:center}"
    " aside.margin{font-size:.86em;border-right:2px dashed #888;padding-right:.6em;margin:.3em 0;color:#333}"
    " aside.fn{font-size:.84em;border-top:1px solid #999;padding-top:.2em;margin-top:.4em}"
    " pre{direction:ltr;text-align:left;background:#f4f4f4;padding:.4em;white-space:pre-wrap;font-size:.85em}"
    " table.data-tbl{border-collapse:collapse;width:100%;margin:.4em 0;font-size:.92em}"
    " table.data-tbl td{border:1px solid #9ca3af;padding:.25em .45em;text-align:center}"
    " table.data-tbl td.needs-review{outline:1px dashed #b45309;outline-offset:-3px}"
    " table.glossary-4col{border-collapse:collapse;width:100%;font-size:.82em;line-height:1.3}"
    " table.glossary-4col td{padding:2px 6px;border-bottom:1px solid #f1f5f9;vertical-align:top}"
    " table.glossary-4col td.ar{text-align:right;width:24%}"
    " table.glossary-4col td.en{direction:ltr;text-align:left;width:24%;font-family:'Times New Roman',serif}"
    " table.glossary-4col td.sep{width:4%;border-bottom:none;border-right:1px solid #cbd5e1}"
    " table.glossary-2col{border-collapse:collapse;width:100%;font-size:.9em}"
    " table.glossary-2col td{padding:3px 8px;border-bottom:1px solid #e5e7eb}"
    " table.glossary-2col td.en{direction:ltr;text-align:left;font-family:'Times New Roman',serif}"
    " .page-footer{margin-top:1em;padding-top:.45em;border-top:1px solid #e5e7eb;"
    "text-align:center;font-size:.85em;color:#64748b}"
    " @media print{body{background:#fff;padding:0}"
    " .book-page{box-shadow:none;border:none;margin:0;page-break-after:always;min-height:auto}}"
)


def _block_to_html(b: FlowBlock) -> str:
    if b.kind == "heading":
        return f'<h3 id="{escape(b.anchor)}">{escape(b.text)}</h3>'
    if b.kind == "matn":
        return f'<blockquote class="matn">{escape(b.text)}</blockquote>'
    if b.kind == "paragraph":
        if _is_latin_dominant(b.text):
            return (
                '<p dir="ltr" style="text-align:left;font-family:\'Times New Roman\',serif;'
                f'font-size:.92em">{escape(b.text)}</p>'
            )
        return f"<p>{escape(b.text)}</p>"
    if b.kind == "couplet":
        left = escape(b.parts[1]) if len(b.parts) > 1 else ""
        right = escape(b.parts[0]) if b.parts else ""
        return f'<div class="beyt"><span>{right}</span><span>{left}</span></div>'
    if b.kind == "marginalia":
        return f'<aside class="margin">{escape(b.text)}</aside>'
    if b.kind == "note":
        return f'<aside class="fn">{escape(b.text)}</aside>'
    if b.kind == "code":
        return f"<pre>{escape(b.text)}</pre>"
    if b.kind == "ornament":
        href = escape(quote(b.src, safe="/._-~"), quote=True)
        return f'<div class="orn"><img src="{href}" alt=""/></div>'
    if b.kind == "figure":
        href = escape(quote(b.src, safe="/._-~"), quote=True)
        cap = f"<figcaption>{escape(b.caption)}</figcaption>" if b.caption else ""
        return f'<figure><img src="{href}" alt="{escape(b.caption)}"/>{cap}</figure>'
    if b.kind == "table" and (b.rows or b.table_grid):
        model = table_from_block(b)
        if model is not None:
            return html_table(model, css_class="data-tbl", caption=b.caption)
        cap = f"<caption>{escape(b.caption)}</caption>" if b.caption else ""
        rows_html = []
        for r_idx, row in enumerate(b.rows):
            tds = []
            for c_idx, cell in enumerate(row):
                rs, cs = b.spans[r_idx][c_idx] if r_idx < len(b.spans) and c_idx < len(b.spans[r_idx]) else (1, 1)
                span_attr = (f' rowspan="{rs}"' if rs > 1 else "") + (f' colspan="{cs}"' if cs > 1 else "")
                tds.append(f"<td{span_attr}>{escape(cell)}</td>")
            rows_html.append("<tr>" + "".join(tds) + "</tr>")
        return f'<table class="data-tbl">{cap}{"".join(rows_html)}</table>'
    return ""


def _band_to_html(band: Band) -> str:
    if isinstance(band, GlossaryBand):
        if band.left_rows:
            n = max(len(band.right_rows), len(band.left_rows))
            trs = []
            for idx in range(n):
                r_ar, r_en = band.right_rows[idx] if idx < len(band.right_rows) else ("", "")
                l_ar, l_en = band.left_rows[idx] if idx < len(band.left_rows) else ("", "")
                trs.append(
                    f'<tr><td class="ar">{escape(r_ar)}</td><td class="en">{escape(r_en)}</td>'
                    f'<td class="sep"></td>'
                    f'<td class="ar">{escape(l_ar)}</td><td class="en">{escape(l_en)}</td></tr>'
                )
            return f'<table class="glossary-4col">{"".join(trs)}</table>'
        trs = [
            f'<tr><td class="ar">{escape(ar)}</td><td class="en">{escape(en)}</td></tr>' for ar, en in band.right_rows
        ]
        return f'<table class="glossary-2col">{"".join(trs)}</table>'

    if isinstance(band, FullBand):
        inner = "\n".join(_block_to_html(b) for b in band.blocks)
        return f'<div class="band-full">{inner}</div>'

    r_html = "\n".join(_block_to_html(b) for b in band.right)
    l_html = "\n".join(_block_to_html(b) for b in band.left)
    return f'<div class="band-twocol"><div class="col-right">{r_html}</div><div class="col-left">{l_html}</div></div>'


def render_spatial_html(title: str, layouts: Sequence[PageLayout]) -> str:
    pages_html: list[str] = []
    for pl in layouts:
        bands_html = "\n".join(_band_to_html(b) for b in pl.bands)
        footer_label = _format_cite_label(pl.page_index, pl.printed_page)
        footer_html = f'<div class="page-footer">— {escape(footer_label)} —</div>' if footer_label else ""
        pages_html.append(
            f'<section class="book-page" id="page-{pl.page_index}" data-page="{pl.page_index}">'
            f'<div class="page-content">{bands_html}</div>'
            f"{footer_html}"
            "</section>"
        )
    return (
        f'<html lang="ar" dir="rtl"><head><meta charset="utf-8"><title>{escape(title)}</title>'
        f"<style>{SPATIAL_CSS}</style></head><body>{''.join(pages_html)}</body></html>"
    )


# ---------------------------------------------------------------- Spatial-Band 1-to-1 DOCX Writer


W_NS = (
    'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
    'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
    'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
    'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"'
)
FONT_CS = "Traditional Arabic"
FONT_LATIN = "Times New Roman"

# A4 geometry: 11906 x 16838 dxa (8.27" x 11.69")
PAGE_W_DXA = 11906
PAGE_H_DXA = 16838
MAR_LR_DXA = 680  # 0.47" left/right
MAR_TB_DXA = 560  # 0.39" top/bottom
PRINT_W_DXA = PAGE_W_DXA - 2 * MAR_LR_DXA  # 10546 dxa = 7.32"
PRINT_H_DXA = PAGE_H_DXA - 2 * MAR_TB_DXA  # 15718 dxa = 10.91"
PRINT_W_PT = PRINT_W_DXA / 20.0  # 527.3 pt
PRINT_H_PT = PRINT_H_DXA / 20.0  # 785.9 pt
BUDGET_H_PT = 635.0  # Legacy fixed budget retained for compatibility; fit is now measured from font metrics
PRINT_W_EMU = int(PRINT_W_DXA * 635)  # 1 dxa = 635 EMU
PRINT_H_EMU = int(PRINT_H_DXA * 635)


def _page_geometry(pl: PageLayout) -> dict:
    """Derive Word page/content geometry from each source PDF page (A39), defaulting to A4."""
    width_pt = float(pl.page_width_pt) if pl.page_width_pt and pl.page_width_pt > 0 else PAGE_W_DXA / 20.0
    height_pt = float(pl.page_height_pt) if pl.page_height_pt and pl.page_height_pt > 0 else PAGE_H_DXA / 20.0
    page_w_dxa = max(1200, int(round(width_pt * 20)))
    page_h_dxa = max(1200, int(round(height_pt * 20)))
    mar_lr = min(MAR_LR_DXA, max(240, page_w_dxa // 12))
    mar_tb = min(MAR_TB_DXA, max(240, page_h_dxa // 16))
    print_w_dxa = max(1200, page_w_dxa - 2 * mar_lr)
    print_h_dxa = max(1200, page_h_dxa - 2 * mar_tb)
    return {
        "page_width_pt": width_pt,
        "page_height_pt": height_pt,
        "page_w_dxa": page_w_dxa,
        "page_h_dxa": page_h_dxa,
        "mar_lr_dxa": mar_lr,
        "mar_tb_dxa": mar_tb,
        "print_w_dxa": print_w_dxa,
        "print_h_dxa": print_h_dxa,
        "print_h_pt": print_h_dxa / 20.0,
        "print_w_emu": int(print_w_dxa * 635),
        "print_h_emu": int(print_h_dxa * 635),
    }


def _sect_pr_xml(geom: dict) -> str:
    orient = ' w:orient="landscape"' if geom["page_w_dxa"] > geom["page_h_dxa"] else ""
    return (
        f'<w:sectPr><w:pgSz w:w="{geom["page_w_dxa"]}" w:h="{geom["page_h_dxa"]}"{orient}/>'
        f'<w:pgMar w:top="{geom["mar_tb_dxa"]}" w:right="{geom["mar_lr_dxa"]}" '
        f'w:bottom="{geom["mar_tb_dxa"]}" w:left="{geom["mar_lr_dxa"]}" '
        'w:header="360" w:footer="360" w:gutter="0"/><w:bidi/></w:sectPr>'
    )

# Measured-layout fit parameters (A41): available height is derived from the real printable
# page height minus a small safety margin and an optional citation-footer reserve. Instead of a
# fixed 635 pt budget, each candidate scale is measured with real font advances/line metrics
# (Traditional Arabic / Times New Roman via FreeType) and the largest scale that fits is chosen.
LAYOUT_SAFETY_PT = 6.0
FOOTER_RESERVE_PT = 16.0
MIN_LAYOUT_SCALE = 0.72
LAYOUT_SCALE_STEP = 0.02
MIN_FONT_CS_PT = 8.0
MIN_FONT_LATIN_PT = 7.0

_ARABIC_DIACRITICS_RE = re.compile("[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED\u0640]")
_MEASURE_FONT_PATHS: dict[bool, tuple[str, ...]] = {
    True: (
        r"C:\Windows\Fonts\trado.ttf",
        r"C:\Windows\Fonts\tradbdo.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
    False: (
        r"C:\Windows\Fonts\times.ttf",
        r"C:\Windows\Fonts\timesbd.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ),
}


class LayoutOverflowError(RuntimeError):
    """Raised in ``strict_fit`` mode when a page cannot fit even at the minimum readable scale."""


@lru_cache(maxsize=4)
def _measure_font(cs: bool) -> ImageFont.FreeTypeFont | None:
    for candidate in _MEASURE_FONT_PATHS[cs]:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, 100)
            except Exception:
                continue
    return None


@lru_cache(maxsize=8)
def _natural_line_factor(cs: bool) -> float:
    font = _measure_font(cs)
    if font is not None:
        try:
            ascent, descent = font.getmetrics()
            if ascent + descent > 0:
                return max(1.05, min(1.75, (ascent + descent) / 100.0))
        except Exception:
            pass
    return 1.50 if cs else 1.15


@lru_cache(maxsize=8192)
def _advance_units(ch: str, cs: bool) -> float:
    font = _measure_font(cs)
    if font is not None:
        try:
            return float(font.getlength(ch))
        except Exception:
            pass
    if ch.isspace():
        return 25.0
    return 50.0 if cs else 40.0


def _is_arabic_char(ch: str) -> bool:
    o = ord(ch)
    return (
        0x0600 <= o <= 0x06FF
        or 0x0750 <= o <= 0x077F
        or 0x08A0 <= o <= 0x08FF
        or 0xFB50 <= o <= 0xFDFF
        or 0xFE70 <= o <= 0xFEFF
    )


def _text_width_pt(text: str, font_cs_pt: float, font_la_pt: float) -> float:
    plain = _ARABIC_DIACRITICS_RE.sub("", text or "")
    total = 0.0
    for ch in plain:
        if ch.isspace():
            total += _advance_units(" ", False) / 100.0 * font_la_pt
        elif _is_arabic_char(ch):
            total += _advance_units(ch, True) / 100.0 * font_cs_pt
        else:
            total += _advance_units(ch, False) / 100.0 * font_la_pt
    return total


def _wrapped_line_count(
    text: str,
    width_pt: float,
    font_cs_pt: float,
    font_la_pt: float,
    *,
    min_lines: int = 1,
) -> int:
    safe_width = max(24.0, width_pt)
    lines = 0
    for para in (text or "").split("\n"):
        words = para.split()
        if not words:
            lines += 1
            continue
        space_w = _text_width_pt(" ", font_cs_pt, font_la_pt)
        cur = 0.0
        n = 1
        for word in words:
            ww = _text_width_pt(word, font_cs_pt, font_la_pt)
            if ww > safe_width:
                if cur > 0.0:
                    n += 1
                    cur = 0.0
                extra = math.ceil(ww / safe_width) - 1
                n += extra
                cur = ww - extra * safe_width
                continue
            if cur == 0.0:
                cur = ww
            elif cur + space_w + ww <= safe_width:
                cur += space_w + ww
            else:
                n += 1
                cur = ww
        lines += n
    return max(min_lines, lines)


def _line_height_pt(text: str, font_cs_pt: float, font_la_pt: float, line_val: int) -> float:
    asc = _natural_line_factor(True) * font_cs_pt if any(_is_arabic_char(ch) for ch in (text or "")) else 0.0
    desc = _natural_line_factor(False) * font_la_pt
    return max(asc, desc) * max(100, line_val) / 240.0


def _paragraph_height_pt(
    text: str,
    width_pt: float,
    sz_cs: int,
    sz_la: int,
    line_val: int,
    before: int = 0,
    after: int = 0,
    *,
    min_lines: int = 1,
) -> float:
    font_cs_pt = sz_cs / 2.0
    font_la_pt = sz_la / 2.0
    n = _wrapped_line_count(text, width_pt, font_cs_pt, font_la_pt, min_lines=min_lines)
    return n * _line_height_pt(text, font_cs_pt, font_la_pt, line_val) + (before + after) / 20.0

GUTTER_DXA = 340
COL_W_DXA = (PRINT_W_DXA - GUTTER_DXA) // 2  # 5103 dxa each (~3.54")
COL_W_PT = COL_W_DXA / 20.0  # 255.15 pt
COL_W_EMU = int(COL_W_DXA * 635)


def _xml_clean(text: str) -> str:
    import re

    bad = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
    return xml_escape(bad.sub("", text), {'"': "&quot;"})


def _runs_sized(
    text: str,
    *,
    sz_cs: int,
    sz_latin: int,
    rtl: bool = True,
    bold: bool = False,
    italic: bool = False,
    color: str | None = None,
) -> str:
    import re

    latin_re = re.compile(r"[A-Za-z](?:[A-Za-z0-9 .,:;'\"()\-/&%+=?!]*[A-Za-z0-9)%.])?")

    def make_rpr(is_rtl: bool) -> str:
        parts = [
            f'<w:rFonts w:ascii="{FONT_LATIN}" w:hAnsi="{FONT_LATIN}" w:cs="{FONT_CS}" w:eastAsia="{FONT_CS}"/>',
            f'<w:sz w:val="{sz_latin}"/><w:szCs w:val="{sz_cs}"/>',
        ]
        if bold:
            parts.append("<w:b/><w:bCs/>")
        if italic:
            parts.append("<w:i/><w:iCs/>")
        if color:
            parts.append(f'<w:color w:val="{color}"/>')
        if is_rtl:
            parts.append("<w:rtl/>")
        return f"<w:rPr>{''.join(parts)}</w:rPr>"

    def run(t: str, is_rtl: bool) -> str:
        return f'<w:r>{make_rpr(is_rtl)}<w:t xml:space="preserve">{_xml_clean(t)}</w:t></w:r>'

    if not rtl:
        return run(text, False)
    out = []
    for segment, is_ltr in bidi_runs(text):
        out.append(run(segment, not is_ltr))
    return "".join(out)


def _p_xml(
    text: str,
    *,
    sz_cs: int,
    sz_latin: int,
    rtl: bool = True,
    bold: bool = False,
    italic: bool = False,
    color: str | None = None,
    jc: str = "both",
    before: int = 0,
    after: int = 40,
    line: int = 250,
    extra_ppr: str = "",
) -> str:
    bidi = "<w:bidi/>" if rtl else '<w:bidi w:val="0"/>'
    ppr = (
        f'<w:pPr>{bidi}<w:spacing w:before="{before}" w:after="{after}" w:line="{line}" w:lineRule="auto"/>'
        f'<w:jc w:val="{jc}"/>{extra_ppr}</w:pPr>'
    )
    return (
        f"<w:p>{ppr}"
        f"{_runs_sized(text, sz_cs=sz_cs, sz_latin=sz_latin, rtl=rtl, bold=bold, italic=italic, color=color)}"
        "</w:p>"
    )


def _figure_emu(
    b: FlowBlock,
    img_px: tuple[int, int],
    page_w: float,
    page_h: float,
    container_w_emu: int,
    scale: float,
    *,
    print_w_emu: int = PRINT_W_EMU,
    print_h_emu: int = PRINT_H_EMU,
) -> tuple[int, int]:
    """Size a figure proportionally to its exact original share of the page, scaled by per-page fit factor."""
    box_w = max(1.0, b.box[2] - b.box[0])
    box_h = max(1.0, b.box[3] - b.box[1])
    w_frac = min(1.0, box_w / max(1.0, page_w))
    h_frac = min(1.0, box_h / max(1.0, page_h))

    # Target width from original proportion (capped to container width)
    target_w = min(container_w_emu, int(w_frac * print_w_emu * 1.04))
    target_h_cap = int(h_frac * print_h_emu * 0.92)
    aspect = img_px[1] / max(1.0, img_px[0])

    cx = max(1, target_w)
    cy = max(1, int(cx * aspect))
    if cy > target_h_cap > 0:
        cy = target_h_cap
        cx = max(1, int(cy / max(1e-6, aspect)))

    cx = max(1, int(cx * scale))
    cy = max(1, int(cy * scale))
    if cx > container_w_emu:
        ratio = container_w_emu / cx
        cx = container_w_emu
        cy = max(1, int(cy * ratio))
    return cx, cy


def _drawing_para(rel: str, doc_id: int, cx: int, cy: int, alt: str) -> str:
    return (
        '<w:p><w:pPr><w:bidi/><w:spacing w:before="20" w:after="20"/><w:jc w:val="center"/></w:pPr>'
        "<w:r><w:drawing>"
        f'<wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{doc_id}" name="Pic {doc_id}" descr="{_xml_clean(alt)}"/>'
        '<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
        f'<pic:nvPicPr><pic:cNvPr id="{doc_id}" name="Pic {doc_id}"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rel}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        '<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr>'
        "</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>"
    )


def _lines_height_pt(text: str, n_lines: int, sz_cs: int, sz_la: int, line_val: int, after: int = 0) -> float:
    return n_lines * _line_height_pt(text, sz_cs / 2.0, sz_la / 2.0, line_val) + after / 20.0


def _estimate_table_height_pt(b: FlowBlock, total_dxa: int, sz_cs: int, sz_la: int) -> float:
    model = table_from_block(b)
    if model is not None:
        total = 0.0
        if len(model.col_widths) == model.cols and all(w > 0 for w in model.col_widths):
            raw_w = [float(w) for w in model.col_widths]
        else:
            raw_w = [1.0] * model.cols
        scale = max(1, int(total_dxa)) / max(1e-9, sum(raw_w))
        col_ws = [w * scale for w in raw_w]
        for r in range(model.rows):
            row_h = 0.0
            for cell in model.cells:
                if cell.row != r:
                    continue
                c1 = min(model.cols, cell.col + cell.colspan)
                cell_w = max(18.0, sum(col_ws[cell.col:c1]) / 20.0 - 5.0)
                lines = _wrapped_line_count(cell.text or "", cell_w, sz_cs / 2.0, sz_la / 2.0)
                row_h = max(row_h, _lines_height_pt(cell.text or "", lines, sz_cs, sz_la, 225, after=10))
            total += row_h + 2.8
        return total
    full = table_grid(b.rows, b.spans)
    if not full:
        return 0.0
    ncols = max((len(r) for r in full), default=1)
    col_w = max(360, total_dxa // ncols)
    total = 0.0
    for row in full:
        row_h = 0.0
        c = 0
        while c < len(row):
            slot = row[c]
            n = 1
            while c + n < len(row) and row[c + n].cell == slot.cell:
                n += 1
            if slot.top:
                cell_w = max(18.0, col_w * n / 20.0 - 5.0)
                lines = _wrapped_line_count(slot.text or "", cell_w, sz_cs / 2.0, sz_la / 2.0)
                row_h = max(row_h, _lines_height_pt(slot.text or "", lines, sz_cs, sz_la, 225, after=10))
            c += n
        total += row_h + 2.8  # tblCellMar top+bottom 28 twips each
    return total


def _estimate_blocks_height_pt(
    blocks: Sequence[FlowBlock],
    *,
    container_w_dxa: int,
    container_w_emu: int,
    page_w: float,
    page_h: float,
    sz_cs: int,
    sz_la: int,
    line_val: int,
    after_val: int,
    img_scale: float,
    img_sizes: dict[str, tuple[int, int]],
    print_w_emu: int = PRINT_W_EMU,
    print_h_emu: int = PRINT_H_EMU,
) -> float:
    width_pt = container_w_dxa / 20.0
    total = 0.0
    for b in blocks:
        if b.kind == "heading":
            total += _paragraph_height_pt(
                b.text, width_pt, min(38, sz_cs + 3), min(28, sz_la + 2), line_val, 60, 30
            )
        elif b.kind == "matn":
            total += _paragraph_height_pt(
                b.text, max(30.0, width_pt - 20.0), sz_cs + 1, sz_la, line_val, 40, after_val
            )
        elif b.kind == "paragraph":
            total += _paragraph_height_pt(b.text, width_pt, sz_cs, sz_la, line_val, 0, after_val)
        elif b.kind == "couplet":
            r_txt = b.parts[0] if b.parts else ""
            l_txt = b.parts[1] if len(b.parts) > 1 else ""
            hw = width_pt / 2.0
            total += max(
                _paragraph_height_pt(r_txt, hw, sz_cs, sz_la, line_val, 0, 10),
                _paragraph_height_pt(l_txt, hw, sz_cs, sz_la, line_val, 0, 10),
            )
        elif b.kind == "marginalia":
            total += _paragraph_height_pt(
                b.text,
                max(30.0, width_pt - 8.0),
                max(16, sz_cs - 3),
                max(14, sz_la - 2),
                line_val,
                0,
                after_val,
            )
        elif b.kind == "note":
            total += _paragraph_height_pt(
                b.text, width_pt, max(16, sz_cs - 4), max(14, sz_la - 2), line_val, 0, 20
            )
        elif b.kind == "code":
            for line_txt in b.text.split("\n"):
                total += _paragraph_height_pt(
                    line_txt, width_pt, max(16, sz_cs - 4), max(14, sz_la - 2), 220, 0, 0
                )
        elif b.kind == "table" and (b.rows or b.table_grid):
            if b.caption:
                total += _paragraph_height_pt(
                    b.caption, width_pt, max(16, sz_cs - 3), max(14, sz_la - 2), 220, 0, 20
                )
            total += _estimate_table_height_pt(b, container_w_dxa, max(16, sz_cs - 2), max(14, sz_la - 2))
        elif b.kind in ("figure", "ornament"):
            px = img_sizes.get(b.src, (600, 400))
            if b.kind == "ornament":
                cy = min(int(0.4 * 914400), int(px[1] * 4572))
            else:
                _, cy = _figure_emu(
                    b,
                    px,
                    page_w,
                    page_h,
                    container_w_emu,
                    img_scale,
                    print_w_emu=print_w_emu,
                    print_h_emu=print_h_emu,
                )
            total += cy / 12700.0 + 2.0  # drawing paragraph before/after 20 twips
            if b.caption:
                total += _paragraph_height_pt(
                    b.caption, width_pt, max(16, sz_cs - 4), max(14, sz_la - 3), 215, 10, 35
                )
    return total


def _estimate_page_height_pt(
    pl: PageLayout,
    sz_cs: int,
    sz_la: int,
    line_val: int,
    after_val: int,
    img_scale: float,
    img_sizes: dict[str, tuple[int, int]],
    *,
    available_pt: float = PRINT_H_PT,
    container_w_dxa: int = PRINT_W_DXA,
    container_w_emu: int = PRINT_W_EMU,
    print_h_emu: int = PRINT_H_EMU,
) -> float:
    total = 0.0
    col_w_dxa = max(1200, (container_w_dxa - GUTTER_DXA) // 2)
    col_w_emu = int(col_w_dxa * 635)
    for band in pl.bands:
        if isinstance(band, GlossaryBand):
            total += _glossary_plan(band, available_pt, total_dxa=container_w_dxa)["height_pt"]
        elif isinstance(band, FullBand):
            total += _estimate_blocks_height_pt(
                band.blocks,
                container_w_dxa=container_w_dxa,
                container_w_emu=container_w_emu,
                page_w=pl.width,
                page_h=pl.height,
                sz_cs=sz_cs,
                sz_la=sz_la,
                line_val=line_val,
                after_val=after_val,
                img_scale=img_scale,
                img_sizes=img_sizes,
                print_w_emu=container_w_emu,
                print_h_emu=print_h_emu,
            )
        else:
            rh = _estimate_blocks_height_pt(
                band.right,
                container_w_dxa=col_w_dxa,
                container_w_emu=col_w_emu,
                page_w=pl.width,
                page_h=pl.height,
                sz_cs=sz_cs,
                sz_la=sz_la,
                line_val=line_val,
                after_val=after_val,
                img_scale=img_scale,
                img_sizes=img_sizes,
                print_w_emu=col_w_emu,
                print_h_emu=print_h_emu,
            )
            lh = _estimate_blocks_height_pt(
                band.left,
                container_w_dxa=col_w_dxa,
                container_w_emu=col_w_emu,
                page_w=pl.width,
                page_h=pl.height,
                sz_cs=sz_cs,
                sz_la=sz_la,
                line_val=line_val,
                after_val=after_val,
                img_scale=img_scale,
                img_sizes=img_sizes,
                print_w_emu=col_w_emu,
                print_h_emu=print_h_emu,
            )
            total += max(rh, lh)
    return total


def _style_at_scale(
    scale: float, base_cs_pt: float, base_la_pt: float, base_line_mult: float
) -> tuple[int, int, int, int, float]:
    sz_cs = max(int(round(MIN_FONT_CS_PT * 2)), int(round(base_cs_pt * scale * 2)))
    sz_la = max(int(round(MIN_FONT_LATIN_PT * 2)), int(round(base_la_pt * scale * 2)))
    line_val = max(195, int(round(240 * base_line_mult * (0.92 if scale < 0.92 else 1.0))))
    after_val = 20 if scale < 0.92 else 35
    img_scale = min(1.0, max(0.42, scale))
    return sz_cs, sz_la, line_val, after_val, img_scale


def _fit_page_style(
    pl: PageLayout,
    *,
    base_cs_pt: float,
    base_la_pt: float,
    base_line_mult: float,
    available_pt: float,
    img_sizes: dict[str, tuple[int, int]],
    container_w_dxa: int = PRINT_W_DXA,
    container_w_emu: int = PRINT_W_EMU,
    print_h_emu: int = PRINT_H_EMU,
) -> dict:
    """Measure the page at descending scales and pick the largest that fits the printable height."""
    attempts = 0
    scales: list[float] = [1.0]
    s = 1.0
    while s - LAYOUT_SCALE_STEP >= MIN_LAYOUT_SCALE - 1e-9:
        s = round(s - LAYOUT_SCALE_STEP, 4)
        scales.append(s)

    last_h = 0.0
    for idx, scale in enumerate(scales):
        attempts = idx + 1
        sz_cs, sz_la, line_val, after_val, img_scale = _style_at_scale(
            scale, base_cs_pt, base_la_pt, base_line_mult
        )
        est = _estimate_page_height_pt(
            pl,
            sz_cs,
            sz_la,
            line_val,
            after_val,
            img_scale,
            img_sizes,
            available_pt=available_pt,
            container_w_dxa=container_w_dxa,
            container_w_emu=container_w_emu,
            print_h_emu=print_h_emu,
        )
        last_h = est
        if est <= available_pt:
            return {
                "status": "fits" if scale >= 1.0 else "shrunk",
                "scale": scale,
                "est_height_pt": round(est, 2),
                "available_height_pt": round(available_pt, 2),
                "overflow_pt": 0.0,
                "attempts": attempts,
                "sz_cs": sz_cs,
                "sz_la": sz_la,
                "line_val": line_val,
                "after_val": after_val,
                "img_scale": img_scale,
            }

    sz_cs, sz_la, line_val, after_val, img_scale = _style_at_scale(
        MIN_LAYOUT_SCALE, base_cs_pt, base_la_pt, base_line_mult
    )
    return {
        "status": "overflow",
        "scale": MIN_LAYOUT_SCALE,
        "est_height_pt": round(last_h, 2),
        "available_height_pt": round(available_pt, 2),
        "overflow_pt": round(max(0.0, last_h - available_pt), 2),
        "attempts": attempts,
        "sz_cs": sz_cs,
        "sz_la": sz_la,
        "line_val": line_val,
        "after_val": after_val,
        "img_scale": img_scale,
    }


def _table_direction_rtl(rows: Sequence[Sequence[str]]) -> bool:
    """Infer table visual direction from its content instead of forcing ``bidiVisual`` always.

    Arabic and bilingual Arabic-English tables are RTL (especially when the header row is Arabic);
    tables whose text is overwhelmingly Latin (e.g. Landsat band tables) stay LTR.
    """
    if rows:
        hdr = " ".join(str(c) for c in rows[0])
        h_ar, h_la = _script_counts(hdr)
        if h_ar >= 2 and h_ar >= h_la:
            return True
    joined = " ".join(str(c) for row in rows for c in row)
    ar, la = _script_counts(joined)
    if la >= 4 and (ar == 0 or la > 3 * ar):
        return False
    if ar == 0 and la > 0:
        return False
    return True


def _cell_rtl(text: str, table_rtl: bool) -> bool:
    """Per-cell direction: follow the table for neutral/numeric cells, override for Latin cells."""
    ar, la = _script_counts(text or "")
    if la >= 2 and ar == 0:
        return False
    if ar >= 2 and la == 0:
        return True
    return table_rtl


def _data_table_xml(b: FlowBlock, total_dxa: int, sz_cs: int, sz_latin: int) -> str:
    model = table_from_block(b)
    if model is not None:
        return docx_table_xml(
            model,
            total_dxa,
            lambda text, rtl, bold: _p_xml(
                text,
                sz_cs=sz_cs,
                sz_latin=sz_latin,
                rtl=rtl,
                bold=bold,
                jc="center",
                after=10,
                line=225,
            ),
        )
    full = table_grid(b.rows, b.spans)
    if not full:
        return ""
    ncols = max((len(r) for r in full), default=1)
    col_w = max(360, total_dxa // ncols)
    edges = ("top", "left", "bottom", "right", "insideH", "insideV")
    borders = "".join(f'<w:{e} w:val="single" w:sz="4" w:space="0" w:color="888888"/>' for e in edges)
    grid_cols = f'<w:gridCol w:w="{col_w}"/>' * ncols
    table_rtl = _table_direction_rtl(b.rows)
    bidi_visual = "<w:bidiVisual/>" if table_rtl else ""
    trs = []
    for r_idx, row in enumerate(full):
        tcs = []
        c = 0
        while c < len(row):
            slot = row[c]
            n = 1
            while c + n < len(row) and row[c + n].cell == slot.cell:
                n += 1
            merge = (f'<w:gridSpan w:val="{n}"/>' if n > 1 else "") + (
                "" if slot.rows == 1 else '<w:vMerge w:val="restart"/>' if slot.top else "<w:vMerge/>"
            )
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="F1F5F2"/>' if r_idx == 0 else ""
            cell_txt = slot.text if slot.top else ""
            p = _p_xml(
                cell_txt,
                sz_cs=sz_cs,
                sz_latin=sz_latin,
                rtl=_cell_rtl(cell_txt, table_rtl),
                bold=(r_idx == 0),
                jc="center",
                after=10,
                line=225,
            )
            tcs.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{col_w * n}" w:type="dxa"/>{merge}{shd}'
                f'<w:vAlign w:val="center"/></w:tcPr>{p}</w:tc>'
            )
            c += n
        trs.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(tcs) + "</w:tr>")
    return (
        f'<w:tbl><w:tblPr>{bidi_visual}<w:tblW w:w="{col_w * ncols}" w:type="dxa"/><w:jc w:val="center"/>'
        f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/>'
        '<w:tblCellMar><w:top w:w="28" w:type="dxa"/><w:bottom w:w="28" w:type="dxa"/>'
        '<w:left w:w="50" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar>'
        f"</w:tblPr><w:tblGrid>{grid_cols}</w:tblGrid>{''.join(trs)}</w:tbl>"
    )


def _glossary_plan(band: GlossaryBand, max_height_pt: float, *, total_dxa: int = PRINT_W_DXA) -> dict:
    """Measure glossary row wrapping with real font metrics and choose the largest fitting font."""
    avail = max(60.0, float(max_height_pt))
    if band.left_rows:
        n_rows = max(len(band.right_rows), len(band.left_rows))
        sep_w = 240
        pair_w = (total_dxa - sep_w) // 2
        ar_w = int(pair_w * 0.48)
        en_w = pair_w - ar_w
        widths = [ar_w, en_w, sep_w, ar_w, en_w]
        ar_pt = max(18.0, ar_w / 20.0 - 4.5)  # cell margins 45 twips each side
        en_pt = max(18.0, en_w / 20.0 - 4.5)
        chosen: dict | None = None
        for sz_cs in (19, 18, 17, 16, 15, 14, 13):
            sz_la = max(12, sz_cs - 4)
            rows_plan: list[tuple[int, int, int, int, float]] = []
            total = 0.0
            for idx in range(n_rows):
                r_ar, r_en = band.right_rows[idx] if idx < len(band.right_rows) else ("", "")
                l_ar, l_en = band.left_rows[idx] if idx < len(band.left_rows) else ("", "")
                n_ar_r = _wrapped_line_count(r_ar, ar_pt, sz_cs / 2.0, sz_la / 2.0)
                n_en_r = _wrapped_line_count(r_en, en_pt, sz_cs / 2.0, sz_la / 2.0)
                n_ar_l = _wrapped_line_count(l_ar, ar_pt, sz_cs / 2.0, sz_la / 2.0)
                n_en_l = _wrapped_line_count(l_en, en_pt, sz_cs / 2.0, sz_la / 2.0)
                h = (
                    max(
                        _lines_height_pt(r_ar, n_ar_r, sz_cs, sz_la, 210),
                        _lines_height_pt(r_en, n_en_r, sz_cs, sz_la, 210),
                        _lines_height_pt(l_ar, n_ar_l, sz_cs, sz_la, 210),
                        _lines_height_pt(l_en, n_en_l, sz_cs, sz_la, 210),
                    )
                    + 1.2
                )
                rows_plan.append((n_ar_r, n_en_r, n_ar_l, n_en_l, h))
                total += h
            chosen = {
                "two_sided": True,
                "n_rows": n_rows,
                "widths": widths,
                "sz_cs": sz_cs,
                "sz_la": sz_la,
                "rows": rows_plan,
                "height_pt": total,
            }
            if total <= avail:
                break
        assert chosen is not None
        chosen["overflow_pt"] = max(0.0, chosen["height_pt"] - avail)
        return chosen

    ar_w = total_dxa // 2
    en_w = total_dxa - ar_w
    rows = list(band.right_rows)
    ar_pt = max(18.0, ar_w / 20.0 - 8.0)
    en_pt = max(18.0, en_w / 20.0 - 8.0)
    chosen = None
    for sz_cs in (22, 21, 20, 19, 18, 17, 16, 15, 14):
        sz_la = max(12, sz_cs - 4)
        rows_plan_s: list[tuple[int, int, float]] = []
        total = 0.0
        for ar, en in rows:
            n_ar = _wrapped_line_count(ar, ar_pt, sz_cs / 2.0, sz_la / 2.0)
            n_en = _wrapped_line_count(en, en_pt, sz_cs / 2.0, sz_la / 2.0)
            h = (
                max(
                    _lines_height_pt(ar, n_ar, sz_cs, sz_la, 230),
                    _lines_height_pt(en, n_en, sz_cs, sz_la, 230),
                )
                + 2.5
            )
            rows_plan_s.append((n_ar, n_en, h))
            total += h
        chosen = {
            "two_sided": False,
            "n_rows": len(rows),
            "widths": [ar_w, en_w],
            "sz_cs": sz_cs,
            "sz_la": sz_la,
            "rows": rows_plan_s,
            "height_pt": total,
        }
        if total <= avail:
            break
    assert chosen is not None
    chosen["overflow_pt"] = max(0.0, chosen["height_pt"] - avail)
    return chosen


def _glossary_table_xml(band: GlossaryBand, max_height_pt: float = PRINT_H_PT, total_dxa: int = PRINT_W_DXA) -> str:
    """Emit a compact 1-page side-by-side 4-column (or 2-column) bilingual glossary table."""
    plan = _glossary_plan(band, max_height_pt, total_dxa=total_dxa)
    sz_cs = plan["sz_cs"]
    sz_la = plan["sz_la"]
    if plan["two_sided"]:
        widths = plan["widths"]
        grid_cols = "".join(f'<w:gridCol w:w="{w}"/>' for w in widths)
        cell_mar = (
            '<w:tblCellMar><w:top w:w="12" w:type="dxa"/><w:bottom w:w="12" w:type="dxa"/>'
            '<w:left w:w="45" w:type="dxa"/><w:right w:w="45" w:type="dxa"/></w:tblCellMar>'
        )
        subtle_b = '<w:bottom w:val="single" w:sz="2" w:space="0" w:color="E5E7EB"/>'
        sep_b = '<w:left w:val="single" w:sz="4" w:space="0" w:color="CBD5E1"/>'
        trs = []
        for idx in range(plan["n_rows"]):
            r_ar, r_en = band.right_rows[idx] if idx < len(band.right_rows) else ("", "")
            l_ar, l_en = band.left_rows[idx] if idx < len(band.left_rows) else ("", "")
            row_h_dxa = max(200, int(math.ceil(plan["rows"][idx][4] * 20)))
            c0 = _p_xml(r_ar, sz_cs=sz_cs, sz_latin=sz_la, rtl=True, jc="both", after=0, line=210)
            c1 = _p_xml(r_en, sz_cs=sz_cs, sz_latin=sz_la, rtl=False, jc="left", after=0, line=210)
            c2 = '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="180" w:lineRule="auto"/></w:pPr></w:p>'
            c3 = _p_xml(l_ar, sz_cs=sz_cs, sz_latin=sz_la, rtl=True, jc="both", after=0, line=210)
            c4 = _p_xml(l_en, sz_cs=sz_cs, sz_latin=sz_la, rtl=False, jc="left", after=0, line=210)
            trs.append(
                f'<w:tr><w:trPr><w:trHeight w:val="{row_h_dxa}" w:hRule="atLeast"/><w:cantSplit/></w:trPr>'
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[0]}" w:type="dxa"/>'
                f"<w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c0}</w:tc>"
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[1]}" w:type="dxa"/>'
                f"<w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c1}</w:tc>"
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[2]}" w:type="dxa"/>'
                f"<w:tcBorders>{sep_b}</w:tcBorders></w:tcPr>{c2}</w:tc>"
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[3]}" w:type="dxa"/>'
                f"<w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c3}</w:tc>"
                f'<w:tc><w:tcPr><w:tcW w:w="{widths[4]}" w:type="dxa"/>'
                f"<w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c4}</w:tc>"
                "</w:tr>"
            )
        return (
            f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{total_dxa}" w:type="dxa"/><w:jc w:val="center"/>'
            '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
            '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
            f'<w:tblLayout w:type="fixed"/>{cell_mar}</w:tblPr>'
            f"<w:tblGrid>{grid_cols}</w:tblGrid>{''.join(trs)}</w:tbl>"
        )

    # Single-side glossary (2 columns)
    ar_w, en_w = plan["widths"]
    subtle_b = '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="E5E7EB"/>'
    trs = []
    for idx, (ar, en) in enumerate(band.right_rows):
        row_h_dxa = max(200, int(math.ceil(plan["rows"][idx][2] * 20)))
        c0 = _p_xml(ar, sz_cs=sz_cs, sz_latin=sz_la, rtl=True, jc="both", after=0, line=230)
        c1 = _p_xml(en, sz_cs=sz_cs, sz_latin=sz_la, rtl=False, jc="left", after=0, line=230)
        trs.append(
            f'<w:tr><w:trPr><w:trHeight w:val="{row_h_dxa}" w:hRule="atLeast"/><w:cantSplit/></w:trPr>'
            f'<w:tc><w:tcPr><w:tcW w:w="{ar_w}" w:type="dxa"/><w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c0}</w:tc>'
            f'<w:tc><w:tcPr><w:tcW w:w="{en_w}" w:type="dxa"/><w:tcBorders>{subtle_b}</w:tcBorders></w:tcPr>{c1}</w:tc>'
            "</w:tr>"
        )
    return (
        f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{total_dxa}" w:type="dxa"/><w:jc w:val="center"/>'
        '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
        '<w:tblLayout w:type="fixed"/>'
        '<w:tblCellMar><w:top w:w="25" w:type="dxa"/><w:bottom w:w="25" w:type="dxa"/>'
        '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
        f'</w:tblPr><w:tblGrid><w:gridCol w:w="{ar_w}"/><w:gridCol w:w="{en_w}"/></w:tblGrid>{"".join(trs)}</w:tbl>'
    )


def spatial_docx_bytes(
    layouts: Sequence[PageLayout],
    title: str,
    asset_dir: str | Path,
    *,
    compress_images: bool = True,
    fit_report: list[dict] | None = None,
    strict_fit: bool = False,
) -> bytes:
    """Build a 1-to-1 page-faithful Word (.docx) using spatial bands and measured per-page fit.

    Each page is measured with real font metrics over the full printable height
    (``PRINT_H_PT`` minus a small safety margin and optional citation-footer reserve). The largest
    scale that fits is chosen and recorded in ``fit_report`` when provided. If a page cannot fit
    even at :data:`MIN_LAYOUT_SCALE`, ``strict_fit=True`` raises :class:`LayoutOverflowError`;
    otherwise the page is emitted at the minimum scale and flagged as ``overflow`` in the report.
    """
    media: dict[str, tuple[str, bytes, str]] = {}
    img_sizes: dict[str, tuple[int, int]] = {}
    doc_id = [1]

    def load_image(src: str) -> str | None:
        if src not in media:
            path = Path(asset_dir) / unquote(src)
            if not path.is_file():
                path = Path(asset_dir) / src
            if not path.is_file():
                return None
            raw = path.read_bytes()
            if compress_images:
                data, ext, size = optimize_image_bytes(raw)
            else:
                data = raw
                ext, _mime = detect_image_format(raw, src)
                with Image.open(io.BytesIO(raw)) as im:
                    size = im.size
            img_sizes[src] = size
            media[src] = (f"rIdImg{len(media) + 1}", data, ext)
        return media[src][0]

    # Pre-load image dimensions for accurate per-page vertical budgeting
    for pl in layouts:
        for band in pl.bands:
            blks = (
                band.blocks
                if isinstance(band, FullBand)
                else ([*band.right, *band.left] if isinstance(band, TwoColBand) else [])
            )
            for b in blks:
                if b.kind in ("figure", "ornament") and b.src:
                    load_image(b.src)

    def render_blocks_xml(
        blks: Sequence[FlowBlock],
        *,
        container_w_dxa: int,
        container_w_emu: int,
        page_w: float,
        page_h: float,
        sz_cs: int,
        sz_la: int,
        line_val: int,
        after_val: int,
        img_scale: float,
        print_w_emu: int = PRINT_W_EMU,
        print_h_emu: int = PRINT_H_EMU,
    ) -> str:
        out: list[str] = []
        for b in blks:
            if b.kind == "heading":
                h_cs = min(38, sz_cs + 3)
                h_la = min(28, sz_la + 2)
                out.append(
                    _p_xml(
                        b.text,
                        sz_cs=h_cs,
                        sz_latin=h_la,
                        bold=True,
                        jc="both",
                        before=60,
                        after=30,
                        line=line_val,
                        extra_ppr='<w:keepNext/><w:outlineLvl w:val="1"/>',
                    )
                )
            elif b.kind == "matn":
                out.append(
                    _p_xml(
                        b.text,
                        sz_cs=sz_cs + 1,
                        sz_latin=sz_la,
                        bold=True,
                        jc="both",
                        before=40,
                        after=after_val,
                        line=line_val,
                        extra_ppr='<w:shd w:val="clear" w:color="auto" w:fill="F8F6F0"/>'
                        '<w:pBdr><w:right w:val="single" w:sz="10" w:space="6" w:color="555555"/></w:pBdr>'
                        '<w:ind w:right="140" w:left="140"/>',
                    )
                )
            elif b.kind == "paragraph":
                if _is_latin_dominant(b.text):
                    out.append(
                        _p_xml(
                            b.text, sz_cs=sz_cs, sz_latin=sz_la, rtl=False, jc="left", after=after_val, line=line_val
                        )
                    )
                else:
                    out.append(_p_xml(b.text, sz_cs=sz_cs, sz_latin=sz_la, jc="both", after=after_val, line=line_val))
            elif b.kind == "couplet":
                r_txt = b.parts[0] if b.parts else ""
                l_txt = b.parts[1] if len(b.parts) > 1 else ""
                hw = container_w_dxa // 2
                p_r = _p_xml(r_txt, sz_cs=sz_cs, sz_latin=sz_la, jc="center", after=10, line=line_val)
                p_l = _p_xml(l_txt, sz_cs=sz_cs, sz_latin=sz_la, jc="center", after=10, line=line_val)
                out.append(
                    f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{container_w_dxa}" w:type="dxa"/>'
                    '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
                    '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
                    f'<w:tblLayout w:type="fixed"/></w:tblPr>'
                    f'<w:tblGrid><w:gridCol w:w="{hw}"/><w:gridCol w:w="{container_w_dxa - hw}"/></w:tblGrid>'
                    f'<w:tr><w:tc><w:tcPr><w:tcW w:w="{hw}" w:type="dxa"/></w:tcPr>{p_r}</w:tc>'
                    f'<w:tc><w:tcPr><w:tcW w:w="{container_w_dxa - hw}" w:type="dxa"/>'
                    f"</w:tcPr>{p_l}</w:tc></w:tr></w:tbl>"
                )
            elif b.kind == "marginalia":
                out.append(
                    _p_xml(
                        b.text,
                        sz_cs=max(16, sz_cs - 3),
                        sz_latin=max(14, sz_la - 2),
                        color="333333",
                        jc="both",
                        after=after_val,
                        line=line_val,
                        extra_ppr='<w:pBdr><w:right w:val="dashed" w:sz="6" w:space="6" w:color="888888"/></w:pBdr>',
                    )
                )
            elif b.kind == "note":
                out.append(
                    _p_xml(
                        b.text,
                        sz_cs=max(16, sz_cs - 4),
                        sz_latin=max(14, sz_la - 2),
                        jc="both",
                        after=20,
                        line=line_val,
                        extra_ppr='<w:pBdr><w:top w:val="single" w:sz="4" w:space="4" w:color="999999"/></w:pBdr>',
                    )
                )
            elif b.kind == "code":
                for line_txt in b.text.split("\n"):
                    out.append(
                        _p_xml(
                            line_txt,
                            sz_cs=max(16, sz_cs - 4),
                            sz_latin=max(14, sz_la - 2),
                            rtl=False,
                            jc="left",
                            after=0,
                            line=220,
                            extra_ppr='<w:shd w:val="clear" w:color="auto" w:fill="F4F4F4"/>',
                        )
                    )
            elif b.kind == "table" and (b.rows or b.table_grid):
                if b.caption:
                    out.append(
                        _p_xml(
                            b.caption,
                            sz_cs=max(16, sz_cs - 3),
                            sz_latin=max(14, sz_la - 2),
                            italic=True,
                            jc="center",
                            after=20,
                            line=220,
                        )
                    )
                out.append(_data_table_xml(b, container_w_dxa, max(16, sz_cs - 2), max(14, sz_la - 2)))
            elif b.kind in ("figure", "ornament"):
                rel = load_image(b.src)
                if rel is None:
                    continue
                px = img_sizes[b.src]
                if b.kind == "ornament":
                    cx, cy = min(container_w_emu, int(px[0] * 4572)), min(int(0.4 * 914400), int(px[1] * 4572))
                else:
                    cx, cy = _figure_emu(
                        b,
                        px,
                        page_w,
                        page_h,
                        container_w_emu,
                        img_scale,
                        print_w_emu=print_w_emu,
                        print_h_emu=print_h_emu,
                    )
                out.append(_drawing_para(rel, doc_id[0], cx, cy, b.caption))
                doc_id[0] += 1
                if b.caption:
                    out.append(
                        _p_xml(
                            b.caption,
                            sz_cs=max(16, sz_cs - 4),
                            sz_latin=max(14, sz_la - 3),
                            italic=True,
                            color="374151",
                            jc="center",
                            before=10,
                            after=35,
                            line=215,
                        )
                    )
        if not out or out[-1].endswith("</w:tbl>"):
            out.append('<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="auto"/></w:pPr></w:p>')
        return "".join(out)

    body_parts: list[str] = []
    no_borders = (
        '<w:tblBorders><w:top w:val="none"/><w:left w:val="none"/><w:bottom w:val="none"/>'
        '<w:right w:val="none"/><w:insideH w:val="none"/><w:insideV w:val="none"/></w:tblBorders>'
    )
    zero_mar = (
        '<w:tblCellMar><w:top w:w="0" w:type="dxa"/><w:bottom w:w="0" w:type="dxa"/>'
        '<w:left w:w="0" w:type="dxa"/><w:right w:w="0" w:type="dxa"/></w:tblCellMar>'
    )

    geoms = [_page_geometry(pl) for pl in layouts]
    mixed_geometry = len({(g["page_w_dxa"], g["page_h_dxa"]) for g in geoms}) > 1

    for p_idx, pl in enumerate(layouts):
        geom = geoms[p_idx]
        has_two_col = any(isinstance(band, TwoColBand) for band in pl.bands)
        base_cs_pt = 12.0 if has_two_col else 13.5
        base_la_pt = 9.0 if has_two_col else 10.5
        base_line_mult = 1.06 if has_two_col else 1.15
        col_w_dxa = max(1200, (geom["print_w_dxa"] - GUTTER_DXA) // 2)
        col_w_emu = int(col_w_dxa * 635)

        cite_txt = _format_cite_label(pl.page_index, pl.printed_page)
        available_h = geom["print_h_pt"] - LAYOUT_SAFETY_PT - (FOOTER_RESERVE_PT if cite_txt else 0.0)
        fit = _fit_page_style(
            pl,
            base_cs_pt=base_cs_pt,
            base_la_pt=base_la_pt,
            base_line_mult=base_line_mult,
            available_pt=available_h,
            img_sizes=img_sizes,
            container_w_dxa=geom["print_w_dxa"],
            container_w_emu=geom["print_w_emu"],
            print_h_emu=geom["print_h_emu"],
        )
        if fit_report is not None:
            fit_report.append(
                {
                    "page_index": pl.page_index,
                    "printed_page": pl.printed_page,
                    "page_width_pt": round(geom["page_width_pt"], 2),
                    "page_height_pt": round(geom["page_height_pt"], 2),
                    "rotation": getattr(pl, "rotation", 0),
                    **fit,
                }
            )
        if fit["status"] == "overflow":
            if strict_fit:
                raise LayoutOverflowError(
                    f"page {pl.page_index}: measured height {fit['est_height_pt']}pt exceeds "
                    f"available {fit['available_height_pt']}pt at min scale {MIN_LAYOUT_SCALE}"
                )
            logger.warning(
                "spatial layout page %s overflows by %.1fpt at min scale %.2f",
                pl.page_index,
                fit["overflow_pt"],
                MIN_LAYOUT_SCALE,
            )
        sz_cs = fit["sz_cs"]
        sz_la = fit["sz_la"]
        line_val = fit["line_val"]
        after_val = fit["after_val"]
        img_scale = fit["img_scale"]

        # Render each spatial band in exact top-to-bottom order
        for band in pl.bands:
            if isinstance(band, GlossaryBand):
                body_parts.append(_glossary_table_xml(band, available_h, total_dxa=geom["print_w_dxa"]))
            elif isinstance(band, FullBand):
                body_parts.append(
                    render_blocks_xml(
                        band.blocks,
                        container_w_dxa=geom["print_w_dxa"],
                        container_w_emu=geom["print_w_emu"],
                        page_w=pl.width,
                        page_h=pl.height,
                        sz_cs=sz_cs,
                        sz_la=sz_la,
                        line_val=line_val,
                        after_val=after_val,
                        img_scale=img_scale,
                        print_w_emu=geom["print_w_emu"],
                        print_h_emu=geom["print_h_emu"],
                    )
                )
            else:
                r_xml = render_blocks_xml(
                    band.right,
                    container_w_dxa=col_w_dxa,
                    container_w_emu=col_w_emu,
                    page_w=pl.width,
                    page_h=pl.height,
                    sz_cs=sz_cs,
                    sz_la=sz_la,
                    line_val=line_val,
                    after_val=after_val,
                    img_scale=img_scale,
                    print_w_emu=col_w_emu,
                    print_h_emu=geom["print_h_emu"],
                )
                l_xml = render_blocks_xml(
                    band.left,
                    container_w_dxa=col_w_dxa,
                    container_w_emu=col_w_emu,
                    page_w=pl.width,
                    page_h=pl.height,
                    sz_cs=sz_cs,
                    sz_la=sz_la,
                    line_val=line_val,
                    after_val=after_val,
                    img_scale=img_scale,
                    print_w_emu=col_w_emu,
                    print_h_emu=geom["print_h_emu"],
                )
                sep_cell = (
                    '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="auto"/></w:pPr></w:p>'
                )
                body_parts.append(
                    f'<w:tbl><w:tblPr><w:bidiVisual/><w:tblW w:w="{geom["print_w_dxa"]}" w:type="dxa"/><w:jc w:val="center"/>'
                    f'{no_borders}<w:tblLayout w:type="fixed"/>{zero_mar}</w:tblPr>'
                    f'<w:tblGrid><w:gridCol w:w="{col_w_dxa}"/><w:gridCol w:w="{GUTTER_DXA}"/>'
                    f'<w:gridCol w:w="{col_w_dxa}"/></w:tblGrid>'
                    "<w:tr>"
                    f'<w:tc><w:tcPr><w:tcW w:w="{col_w_dxa}" w:type="dxa"/>'
                    f'<w:vAlign w:val="top"/></w:tcPr>{r_xml}</w:tc>'
                    f'<w:tc><w:tcPr><w:tcW w:w="{GUTTER_DXA}" w:type="dxa"/></w:tcPr>{sep_cell}</w:tc>'
                    f'<w:tc><w:tcPr><w:tcW w:w="{col_w_dxa}" w:type="dxa"/>'
                    f'<w:vAlign w:val="top"/></w:tcPr>{l_xml}</w:tc>'
                    "</w:tr></w:tbl>"
                )

        # Authentic printed page number (only when present on the original page — never fabricate on cover pages!)
        use_section_break = mixed_geometry and p_idx + 1 < len(layouts)
        br_run = (
            '<w:r><w:br w:type="page"/></w:r>'
            if (p_idx + 1 < len(layouts) and not use_section_break)
            else ""
        )
        if cite_txt:
            body_parts.append(
                '<w:p><w:pPr><w:bidi/><w:spacing w:before="40" w:after="0" w:line="200" w:lineRule="auto"/>'
                '<w:jc w:val="center"/></w:pPr>'
                + _runs_sized(f"— {cite_txt} —", sz_cs=16, sz_latin=14, rtl=True, color="64748B")
                + br_run
                + "</w:p>"
            )
        elif br_run:
            body_parts.append(
                '<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="120" w:lineRule="auto"/></w:pPr>'
                + br_run
                + "</w:p>"
            )
        if use_section_break:
            body_parts.append(f"<w:p><w:pPr>{_sect_pr_xml(geom)}</w:pPr></w:p>")

    last_geom = geoms[-1] if geoms else _page_geometry(PageLayout(0, None, 0.0, 0.0, []))
    sect_pr = _sect_pr_xml(last_geom)
    document = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W_NS}><w:body>'
        + "".join(body_parts)
        + sect_pr
        + "</w:body></w:document>"
    )
    styles = (
        f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W_NS}>'
        "<w:docDefaults><w:rPrDefault><w:rPr>"
        f'<w:rFonts w:ascii="{FONT_LATIN}" w:hAnsi="{FONT_LATIN}" w:cs="{FONT_CS}" w:eastAsia="{FONT_CS}"/>'
        '<w:sz w:val="18"/><w:szCs w:val="24"/><w:lang w:val="en-US" w:bidi="ar-SA"/>'
        "</w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>"
        '<w:bidi/><w:spacing w:after="40" w:line="250" w:lineRule="auto"/><w:jc w:val="both"/>'
        "</w:pPr></w:pPrDefault></w:docDefaults>"
        '<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/><w:qFormat/></w:style>'
        "</w:styles>"
    )
    rels = "".join(
        f'<Relationship Id="{rel}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
        f'Target="media/image{k}.{ext}"/>'
        for k, (rel, _, ext) in enumerate(media.values(), 1)
    )
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    spatial_media_exts = {ext for _, _, ext in media.values()} | {"png", "jpg"}
    spatial_type_defaults = "".join(
        f'<Default Extension="{ext}" ContentType="{IMAGE_MIME_BY_EXT.get(ext, "image/png")}"/>'
        for ext in sorted(spatial_media_exts)
    )
    files = {
        "[Content_Types].xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            f"{spatial_type_defaults}"
            '<Override PartName="/word/document.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '<Override PartName="/word/styles.xml" '
            'ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
            '<Override PartName="/docProps/core.xml" '
            'ContentType="application/vnd.openxmlformats-package.core-properties+xml"/></Types>'
        ),
        "_rels/.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            'officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/metadata/'
            'core-properties" Target="docProps/core.xml"/></Relationships>'
        ),
        "docProps/core.xml": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            f"<dc:title>{_xml_clean(title)}</dc:title><dc:language>ar</dc:language>"
            "<dc:creator>SIRAG Arabic OCR</dc:creator>"
            f'<dcterms:modified xsi:type="dcterms:W3CDTF">{modified}</dcterms:modified></cp:coreProperties>'
        ),
        "word/_rels/document.xml.rels": (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
            f'styles" Target="styles.xml"/>{rels}</Relationships>'
        ),
        "word/document.xml": document,
        "word/styles.xml": styles,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
        for k, (_, data, ext) in enumerate(media.values(), 1):
            z.writestr(f"word/media/image{k}.{ext}", data, compress_type=zipfile.ZIP_STORED)
    return buffer.getvalue()


def write_spatial_docx(
    path: str | Path,
    pages: Sequence[Page],
    title: str,
    asset_dir: str | Path,
    *,
    compress_images: bool = True,
    fit_report: list[dict] | None = None,
    strict_fit: bool = False,
) -> list[PageLayout]:
    layouts = analyze_book_layouts(pages)
    Path(path).write_bytes(
        spatial_docx_bytes(
            layouts,
            title,
            asset_dir,
            compress_images=compress_images,
            fit_report=fit_report,
            strict_fit=strict_fit,
        )
    )
    return layouts
