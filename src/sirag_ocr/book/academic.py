"""Academic book, thesis, and scientific paper intelligence for SIRAG Arabic OCR (V6 Stage A2/A3).

Provides:
  - PDF native Outline/Bookmark and DOI/URI hyperlink extraction via ``pikepdf`` (Apache-compatible);
  - Academic section classification (Abstract / الملخص, Bibliography / المراجع, Appendices / الملاحق);
  - Ruleless bottom-of-page academic footnote cluster detection;
  - Multi-page split table stitching (``تابع جدول...`` / matching header columns across consecutive pages).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pikepdf

from ..alphabet import strip_diacritics
from .roles import Role

BIBLIOGRAPHY_HEADING_RE = re.compile(
    r"^\s*(?:قائمة\s+)?(?:ال)?(?:مراجع|مصادر|مراجع\s+ومصادر|مصادر\s+ومراجع|قائمة\s+المصادر"
    r"|references|bibliography|works\s+cited)\b",
    re.IGNORECASE,
)
ABSTRACT_HEADING_RE = re.compile(
    r"^\s*(?:ال)?(?:ملخص|مستخلص|ملخص\s+الدراسة|ملخص\s+البحث|abstract|executive\s+summary)\b",
    re.IGNORECASE,
)
APPENDIX_HEADING_RE = re.compile(
    r"^\s*(?:ال)?(?:ملاحق|ملحق|appendix|appendices)\b",
    re.IGNORECASE,
)

# Academic footnote prefix: (1), (١), [1], [١], ١-, 1., * at start of a small bottom line
FOOTNOTE_MARKER_RE = re.compile(
    r"^\s*(?:\([0-9٠-٩۰-۹]{1,3}\)|\[[0-9٠-٩۰-۹]{1,3}\]|[0-9٠-٩۰-۹]{1,2}\s*[-–.)]|[*†‡])\s+\S"
)

DOI_RE = re.compile(r"\b10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b")
CONTINUED_TABLE_CUE_RE = re.compile(r"(?:تابع|تتمة|بقية)\s*(?:ال)?جدول|continued", re.IGNORECASE)


@dataclass(frozen=True)
class PdfBookmark:
    title: str
    page_index: int  # 0-based
    level: int       # 1-based


@dataclass(frozen=True)
class PdfLink:
    page_index: int  # 0-based
    uri: str
    rect_pt: tuple[float, float, float, float] | None = None


def is_bibliography_heading(text: str) -> bool:
    clean = strip_diacritics(text or "").strip(" :：-–—•*#")
    return bool(BIBLIOGRAPHY_HEADING_RE.match(clean))


def is_abstract_heading(text: str) -> bool:
    clean = strip_diacritics(text or "").strip(" :：-–—•*#")
    return bool(ABSTRACT_HEADING_RE.match(clean))


def is_appendix_heading(text: str) -> bool:
    clean = strip_diacritics(text or "").strip(" :：-–—•*#")
    return bool(APPENDIX_HEADING_RE.match(clean))


def extract_pdf_academic_metadata(pdf_path: str | Path) -> dict[str, Any]:
    """Extract native PDF bookmarks/outlines and URI hyperlinks/DOIs safely via pikepdf."""
    bookmarks: list[PdfBookmark] = []
    links: list[PdfLink] = []
    dois: set[str] = set()
    path = Path(pdf_path)
    if not path.is_file():
        return {"bookmarks": [], "links": [], "dois": []}

    try:
        with pikepdf.open(path) as pdf:
            page_obj_to_idx: dict[Any, int] = {}
            for idx, pg in enumerate(pdf.pages):
                page_obj_to_idx[pg.objgen] = idx
                annots = pg.get("/Annots")
                if annots:
                    for ann in annots:
                        try:
                            action = ann.get("/A")
                            uri_obj = action.get("/URI") if action else None
                            if uri_obj is not None:
                                uri = str(uri_obj).strip()
                                if uri:
                                    rect = ann.get("/Rect")
                                    r_tup = (
                                        tuple(float(v) for v in rect)
                                        if rect is not None and len(rect) == 4
                                        else None
                                    )
                                    links.append(PdfLink(page_index=idx, uri=uri, rect_pt=r_tup))
                                    for dm in DOI_RE.findall(uri):
                                        dois.add(dm)
                        except Exception:
                            continue

            def _walk_outline(items: Sequence[Any], level: int = 1) -> None:
                for item in items:
                    try:
                        title = str(getattr(item, "title", "") or "").strip()
                        dest = getattr(item, "destination", None)
                        p_idx = 0
                        if isinstance(dest, list | pikepdf.Array) and len(dest) > 0:
                            target = dest[0]
                            if hasattr(target, "objgen") and target.objgen in page_obj_to_idx:
                                p_idx = page_obj_to_idx[target.objgen]
                        elif hasattr(item, "action") and item.action is not None:
                            d = item.action.get("/D")
                            if isinstance(d, list | pikepdf.Array) and len(d) > 0 and hasattr(d[0], "objgen"):
                                p_idx = page_obj_to_idx.get(d[0].objgen, 0)
                        if title:
                            bookmarks.append(PdfBookmark(title=title, page_index=p_idx, level=min(4, level)))
                        children = getattr(item, "children", None)
                        if children:
                            _walk_outline(children, level + 1)
                    except Exception:
                        continue

            try:
                with pdf.open_outline() as outline:
                    if outline.root:
                        _walk_outline(outline.root, 1)
            except Exception:
                pass
    except Exception:
        return {"bookmarks": [], "links": [], "dois": []}

    return {
        "bookmarks": [{"title": b.title, "page": b.page_index + 1, "level": b.level} for b in bookmarks],
        "links": [{"page": lnk.page_index + 1, "uri": lnk.uri, "rect_pt": lnk.rect_pt} for lnk in links],
        "dois": sorted(dois),
    }


def detect_ruleless_footnotes(
    roles: dict[int, Role],
    boxes: Sequence[Sequence[float]],
    texts: Sequence[str],
    page_height: float,
) -> dict[int, Role]:
    """Promote clear bottom-of-page smaller-font numbered footnote clusters when no separator rule was printed."""
    if not boxes or len(boxes) != len(texts) or page_height <= 0:
        return roles
    if any(r == Role.FOOTNOTE for r in roles.values()):
        return roles

    body_heights = sorted(
        b[3] - b[1]
        for i, b in enumerate(boxes)
        if roles.get(i) in (Role.BODY, Role.SHARH, Role.MATN) and (texts[i] or "").strip()
    )
    if len(body_heights) < 3:
        return roles
    med_body_h = body_heights[len(body_heights) // 2]

    # Inspect candidate lines in the bottom 28% of the page (excluding page footer numbers)
    bottom_cutoff = 0.72 * page_height
    cand_indices = [
        i
        for i, b in enumerate(boxes)
        if b[1] >= bottom_cutoff
        and roles.get(i) in (Role.BODY, Role.OTHER, Role.CAPTION)
        and (texts[i] or "").strip()
    ]
    if not cand_indices:
        return roles

    # Find the earliest line in the bottom zone that starts with a footnote marker AND is noticeably smaller
    cand_indices.sort(key=lambda i: boxes[i][1])
    first_fn_y: float | None = None
    marker_hits = 0
    for i in cand_indices:
        h = boxes[i][3] - boxes[i][1]
        has_marker = bool(FOOTNOTE_MARKER_RE.match(texts[i]))
        if has_marker and h <= 0.88 * med_body_h:
            marker_hits += 1
            if first_fn_y is None:
                first_fn_y = float(boxes[i][1])

    if first_fn_y is None or marker_hits == 0:
        return roles

    # Require vertical separation gap from the last body line above first_fn_y
    above_bottoms = [
        float(boxes[i][3])
        for i in range(len(boxes))
        if boxes[i][3] <= first_fn_y + 2.0 and roles.get(i) in (Role.BODY, Role.SHARH, Role.HEADING)
    ]
    if above_bottoms and (first_fn_y - max(above_bottoms)) < 0.35 * med_body_h:
        return roles

    out = dict(roles)
    for i in cand_indices:
        if boxes[i][1] >= first_fn_y - 1.0 and (boxes[i][3] - boxes[i][1]) <= 0.90 * med_body_h:
            out[i] = Role.FOOTNOTE
    return out


def stitch_multipage_tables(blocks: list[Any]) -> list[Any]:
    """Merge tables split across consecutive page boundaries in academic reflow mode.

    Two tables are stitched when separated only by ``page_break`` / running ``note`` blocks
    and they have the exact same column count (>= 2), with either a ``تابع جدول`` caption cue
    or identical non-empty header row cells (in which case the repeated header row is deduplicated).
    """
    if len(blocks) < 2:
        return blocks

    out: list[Any] = []
    i = 0
    n = len(blocks)
    while i < n:
        cur = blocks[i]
        if getattr(cur, "kind", "") != "table" or not getattr(cur, "rows", None):
            out.append(cur)
            i += 1
            continue

        cur_cols = max((len(r) for r in cur.rows), default=0)
        if cur_cols < 2:
            out.append(cur)
            i += 1
            continue

        # Look ahead across a single page_break (+ optional footnotes on the ending page)
        j = i + 1
        saw_page_break = False
        intervening: list[Any] = []
        while j < n and getattr(blocks[j], "kind", "") in ("page_break", "note", "marginalia"):
            if getattr(blocks[j], "kind", "") == "page_break":
                if saw_page_break:
                    break
                saw_page_break = True
            intervening.append(blocks[j])
            j += 1

        if (
            saw_page_break
            and j < n
            and getattr(blocks[j], "kind", "") == "table"
            and getattr(blocks[j], "rows", None)
        ):
            nxt = blocks[j]
            nxt_cols = max((len(r) for r in nxt.rows), default=0)
            same_header = (
                len(cur.rows) >= 2
                and len(nxt.rows) >= 2
                and [strip_diacritics(c).strip() for c in cur.rows[0]]
                == [strip_diacritics(c).strip() for c in nxt.rows[0]]
                and any(c.strip() for c in cur.rows[0])
            )
            has_cont_cue = bool(CONTINUED_TABLE_CUE_RE.search(getattr(nxt, "caption", "") or ""))
            if nxt_cols == cur_cols and (same_header or has_cont_cue):
                skip_first = 1 if same_header else 0
                merged_rows = list(cur.rows) + list(nxt.rows[skip_first:])
                merged_spans: list[Any] = []
                if getattr(cur, "spans", None) or getattr(nxt, "spans", None):
                    c_sp = list(cur.spans) if cur.spans else [[(1, 1)] * len(r) for r in cur.rows]
                    n_sp = (
                        list(nxt.spans[skip_first:])
                        if nxt.spans
                        else [[(1, 1)] * len(r) for r in nxt.rows[skip_first:]]
                    )
                    merged_spans = c_sp + n_sp
                cur.rows = merged_rows
                cur.spans = merged_spans
                cur.table_grid = None  # rebuild canonical grid from stitched rows+spans
                # Keep intervening footnotes/page_break after the stitched table so nothing is lost
                blocks[j] = cur
                out.extend(intervening)
                i = j
                continue

        out.append(cur)
        i += 1
    return out
