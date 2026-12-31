"""Digital-PDF vector table extraction (P04 A29/A30).

This module extracts ruled tables from a digital PDF's own geometry *before* any neural guessing:

1. Walk the page content stream with a small graphics-state interpreter to collect axis-aligned
   vector rules (stroked lines and thin filled rectangles) and cell shading rectangles.
2. Merge collinear rules and keep connected rule components that enclose a complete rectangular
   grid.
3. Build the canonical ``rows x cols`` slot grid from the rule coordinates, union adjacent slots
   whose shared edge is absent (merged cells) and reject non-rectangular merges.
4. Read the page text layer character boxes with PDFium and assign characters by cell geometry,
   reconstructing logical RTL/LTR text (including bidi runs, numbers/ranges, diacritics and
   mirrored parentheses) without calling OCR.
5. Emit a validated :class:`TableGrid` with boxes, spans, borders, shading, variable column widths
   and per-cell direction.  Empty cells are real cells.

Scope/limitations (documented honestly in the P04 report): rotated/skewed pages, dashed/dotted
rules, borderless tables, tables made of images or vector glyphs, and nested tables are not
guessed here; those pages must fall back to the scanned/image table path.  The parser never
invents cells or text from nothing; every reported cell is grounded in a drawn rule edge and
every text string comes from the visible PDF text layer.
"""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median

import pikepdf
import pypdfium2 as pdfium

from .table_grid import GridCell, TableGrid

log = logging.getLogger(__name__)

# Geometry thresholds are in PDF points.
RULE_MAX_THICKNESS = 4.0
RULE_MIN_LENGTH = 4.0
RULE_MAX_LUMINANCE = 0.8
SHADING_MAX_LUMINANCE = 0.985
SHADING_MIN_SIDE = 3.0
RULE_MERGE_COORD_TOL = 1.8
RULE_MERGE_GAP = 2.0
ENDPOINT_SNAP_TOL = 2.2
INTERSECTION_TOL = 2.2
EDGE_COVERAGE = 0.6
OUTER_COVERAGE = 0.85
MIN_CELL_SIDE = 2.5

_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u066E-\u06D3\u06D5\u06EE-\u06EF\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_ARABIC_DIGITS = set("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹")
_NUMERIC_CONNECTORS = set(".,:/%")
_MIRROR = {"(": ")", ")": "(", "[": "]", "]": "[", "{": "}", "}": "{", "«": "»", "»": "«", "<": ">", ">": "<"}
_DIRECTIONAL_CONTROLS = set("\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")


@dataclass(frozen=True)
class HRule:
    y: float
    x0: float
    x1: float


@dataclass(frozen=True)
class VRule:
    x: float
    y0: float
    y1: float


@dataclass(frozen=True)
class ShadingRect:
    box: tuple[float, float, float, float]
    rgb: tuple[float, float, float]


@dataclass(frozen=True)
class _Char:
    ch: str
    x0: float
    y0: float
    x1: float
    y1: float
    index: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0


@dataclass
class PageTableExtraction:
    page_index: int
    width_pt: float
    height_pt: float
    tables: list[TableGrid] = field(default_factory=list)
    layout_frames: list[TableGrid] = field(default_factory=list)
    diagnostics: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "page_index": self.page_index,
            "width_pt": round(self.width_pt, 3),
            "height_pt": round(self.height_pt, 3),
            "tables": [t.to_dict() for t in self.tables],
            "layout_frames": [t.to_dict() for t in self.layout_frames],
            "diagnostics": self.diagnostics,
        }


# ----------------------------------------------------------------------------- PDF content parsing


def _num(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except Exception:
        return 0.0


def _compose(m1: tuple[float, float, float, float, float, float], m2: tuple[float, float, float, float, float, float]):
    """Return matrix applying ``m1`` first, then ``m2`` (PDF column-vector helper convention)."""
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a2 * a1 + c2 * b1,
        b2 * a1 + d2 * b1,
        a2 * c1 + c2 * d1,
        b2 * c1 + d2 * d1,
        a2 * e1 + c2 * f1 + e2,
        b2 * e1 + d2 * f1 + f2,
    )


def _apply(m: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def _rgb_from_color(kind: str, vals: Sequence[float]) -> tuple[float, float, float]:
    if kind == "rgb" and len(vals) >= 3:
        return tuple(max(0.0, min(1.0, v)) for v in vals[:3])  # type: ignore[return-value]
    if kind == "cmyk" and len(vals) >= 4:
        c, m, y, k = vals[:4]
        return (
            max(0.0, min(1.0, 1.0 - min(1.0, c + k))),
            max(0.0, min(1.0, 1.0 - min(1.0, m + k))),
            max(0.0, min(1.0, 1.0 - min(1.0, y + k))),
        )
    v = max(0.0, min(1.0, vals[0] if vals else 0.0))
    return (v, v, v)


def _luminance(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _page_geometry(page: pikepdf.Page) -> tuple[float, float, int, tuple[float, float, float, float]]:
    media = page.obj.get("/MediaBox")
    if media is None:
        media = [0, 0, 612, 792]
    mvals = [float(v) for v in media]
    crop_obj = page.obj.get("/CropBox")
    cvals = [float(v) for v in crop_obj] if crop_obj is not None else mvals
    llx, lly, urx, ury = cvals
    if urx <= llx or ury <= lly:
        llx, lly, urx, ury = mvals
    rotate = int(page.obj.get("/Rotate", 0) or 0) % 360
    if rotate % 90 != 0:
        rotate = 0
    cw, ch = urx - llx, ury - lly
    width, height = (ch, cw) if rotate in (90, 270) else (cw, ch)
    return width, height, rotate, (llx, lly, urx, ury)


def _to_view(
    pt: tuple[float, float], crop: tuple[float, float, float, float], rotate: int
) -> tuple[float, float]:
    llx, lly, urx, ury = crop
    x, y = pt[0] - llx, pt[1] - lly
    cw, ch = urx - llx, ury - lly
    if rotate == 0:
        return x, ch - y
    if rotate == 90:
        return y, x
    if rotate == 180:
        return cw - x, y
    # rotate == 270
    return ch - y, cw - x


@dataclass
class _RawGeometry:
    h_rules: list[HRule]
    v_rules: list[VRule]
    shadings: list[ShadingRect]
    warnings: list[str]


def extract_page_geometry(
    page: pikepdf.Page,
    crop: tuple[float, float, float, float],
    rotate: int,
) -> _RawGeometry:
    """Parse content stream graphics state into axis-aligned rules and shading rectangles."""
    try:
        ops = pikepdf.parse_content_stream(page)
    except Exception as exc:  # malformed content stream: fail soft, record warning
        return _RawGeometry([], [], [], [f"content_stream_error: {exc}"])

    h_raw: list[tuple[float, float, float]] = []
    v_raw: list[tuple[float, float, float]] = []
    shadings: list[ShadingRect] = []
    warnings: list[str] = []

    stack: list[tuple] = []
    ctm = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    fill_kind, fill_vals = "g", (0.0,)
    stroke_kind, stroke_vals = "g", (0.0,)
    fill_space, stroke_space = "DeviceGray", "DeviceGray"
    line_width = 1.0
    rects: list[list[tuple[float, float]]] = []
    subpaths: list[list[tuple[float, float]]] = []

    def view_pt(x: float, y: float) -> tuple[float, float]:
        return _to_view(_apply(ctm, x, y), crop, rotate)

    def add_h(y: float, x0: float, x1: float) -> None:
        if x1 < x0:
            x0, x1 = x1, x0
        if x1 - x0 >= RULE_MIN_LENGTH and all(map(math.isfinite, (y, x0, x1))):
            h_raw.append((y, x0, x1))

    def add_v(x: float, y0: float, y1: float) -> None:
        if y1 < y0:
            y0, y1 = y1, y0
        if y1 - y0 >= RULE_MIN_LENGTH and all(map(math.isfinite, (x, y0, y1))):
            v_raw.append((x, y0, y1))

    def rect_view(points: Sequence[tuple[float, float]]) -> tuple[float, float, float, float] | None:
        pts = [view_pt(x, y) for x, y in points]
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return min(xs), min(ys), max(xs), max(ys)

    def polygon_area(points: Sequence[tuple[float, float]]) -> float:
        if len(points) < 3:
            return 0.0
        area = 0.0
        for (x0, y0), (x1, y1) in zip(points, list(points[1:]) + [points[0]]):
            area += x0 * y1 - x1 * y0
        return abs(area) / 2.0

    def emit_filled_rect(box: tuple[float, float, float, float], operator: str) -> None:
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w < 0.02 or h < 0.02:
            return
        rgb = _rgb_from_color(fill_kind, fill_vals)
        lum = _luminance(rgb)
        if h <= RULE_MAX_THICKNESS and w >= RULE_MIN_LENGTH:
            if lum <= RULE_MAX_LUMINANCE:
                add_h((y0 + y1) / 2.0, x0, x1)
        elif w <= RULE_MAX_THICKNESS and h >= RULE_MIN_LENGTH:
            if lum <= RULE_MAX_LUMINANCE:
                add_v((x0 + x1) / 2.0, y0, y1)
        elif w >= 4.0 and h >= 4.0:
            if lum < SHADING_MAX_LUMINANCE:
                shadings.append(ShadingRect(box, rgb))

    def emit_stroked_polyline(points: Sequence[tuple[float, float]]) -> None:
        rgb = _rgb_from_color(stroke_kind, stroke_vals)
        if _luminance(rgb) > RULE_MAX_LUMINANCE:
            return
        for p0, p1 in zip(points, points[1:]):
            dx, dy = p1[0] - p0[0], p1[1] - p0[1]
            if abs(dy) <= 0.5 and abs(dx) >= RULE_MIN_LENGTH:
                add_h((p0[1] + p1[1]) / 2.0, min(p0[0], p1[0]), max(p0[0], p1[0]))
            elif abs(dx) <= 0.5 and abs(dy) >= RULE_MIN_LENGTH:
                add_v((p0[0] + p1[0]) / 2.0, min(p0[1], p1[1]), max(p0[1], p1[1]))

    def rect_stroke_edges(box: tuple[float, float, float, float]) -> None:
        x0, y0, x1, y1 = box
        pts = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        emit_stroked_polyline(pts)

    def process_subpath_fill(points: Sequence[tuple[float, float]], is_rect: bool) -> None:
        if len(points) < 3:
            return
        box = rect_view(points)
        if box is None:
            return
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            return
        # Require an axis-aligned rectangle-like polygon, not an arbitrary diagonal shape.
        vpts = [view_pt(x, y) for x, y in points]
        area = polygon_area(vpts)
        if not is_rect and area < 0.9 * w * h:
            return
        emit_filled_rect(box, "fill")

    def flush(paint_fill: bool, paint_stroke: bool) -> None:
        nonlocal rects, subpaths
        if paint_fill:
            for pts in rects:
                process_subpath_fill(pts, True)
            for pts in subpaths:
                process_subpath_fill(pts, False)
        if paint_stroke:
            for pts in rects:
                box = rect_view(pts)
                if box is not None and not (box[2] - box[0] <= RULE_MAX_THICKNESS or box[3] - box[1] <= RULE_MAX_THICKNESS):
                    rect_stroke_edges(box)
                elif box is not None:
                    rect_stroke_edges(box)
            for pts in subpaths:
                if len(pts) >= 2:
                    emit_stroked_polyline([view_pt(x, y) for x, y in pts])
        rects = []
        subpaths = []

    for operands, operator in ops:
        op = str(operator)
        try:
            if op == "q":
                stack.append((ctm, fill_kind, fill_vals, stroke_kind, stroke_vals, fill_space, stroke_space, line_width))
            elif op == "Q":
                if stack:
                    ctm, fill_kind, fill_vals, stroke_kind, stroke_vals, fill_space, stroke_space, line_width = stack.pop()
            elif op == "cm" and len(operands) == 6:
                m = tuple(_num(v) for v in operands)
                ctm = _compose(m, ctm)  # type: ignore[arg-type]
            elif op == "g" and operands:
                fill_kind, fill_vals = "g", (_num(operands[0]),)
                fill_space = "DeviceGray"
            elif op == "G" and operands:
                stroke_kind, stroke_vals = "g", (_num(operands[0]),)
                stroke_space = "DeviceGray"
            elif op == "rg" and len(operands) == 3:
                fill_kind, fill_vals = "rgb", tuple(_num(v) for v in operands)
                fill_space = "DeviceRGB"
            elif op == "RG" and len(operands) == 3:
                stroke_kind, stroke_vals = "rgb", tuple(_num(v) for v in operands)
                stroke_space = "DeviceRGB"
            elif op == "k" and len(operands) == 4:
                fill_kind, fill_vals = "cmyk", tuple(_num(v) for v in operands)
                fill_space = "DeviceCMYK"
            elif op == "K" and len(operands) == 4:
                stroke_kind, stroke_vals = "cmyk", tuple(_num(v) for v in operands)
                stroke_space = "DeviceCMYK"
            elif op == "cs" and operands:
                fill_space = str(operands[0]).lstrip("/")
                fill_kind, fill_vals = "g", (0.0,)
            elif op == "CS" and operands:
                stroke_space = str(operands[0]).lstrip("/")
                stroke_kind, stroke_vals = "g", (0.0,)
            elif op in ("sc", "scn") and operands:
                comps = [v for v in operands if isinstance(v, (int, float, pikepdf.Object)) and not isinstance(v, pikepdf.Name)]
                vals = tuple(_num(v) for v in comps)
                if "RGB" in fill_space or len(vals) == 3:
                    fill_kind, fill_vals = "rgb", vals[:3]
                elif "CMYK" in fill_space or len(vals) == 4:
                    fill_kind, fill_vals = "cmyk", vals[:4]
                elif len(vals) == 1:
                    fill_kind, fill_vals = "g", vals
            elif op in ("SC", "SCN") and operands:
                comps = [v for v in operands if isinstance(v, (int, float, pikepdf.Object)) and not isinstance(v, pikepdf.Name)]
                vals = tuple(_num(v) for v in comps)
                if "RGB" in stroke_space or len(vals) == 3:
                    stroke_kind, stroke_vals = "rgb", vals[:3]
                elif "CMYK" in stroke_space or len(vals) == 4:
                    stroke_kind, stroke_vals = "cmyk", vals[:4]
                elif len(vals) == 1:
                    stroke_kind, stroke_vals = "g", vals
            elif op == "w" and operands:
                line_width = _num(operands[0])
            elif op == "re" and len(operands) == 4:
                x, y, w, h = (_num(v) for v in operands)
                rects.append([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
            elif op == "m" and len(operands) >= 2:
                subpaths.append([(_num(operands[0]), _num(operands[1]))])
            elif op == "l" and len(operands) >= 2:
                if not subpaths:
                    subpaths.append([])
                subpaths[-1].append((_num(operands[0]), _num(operands[1])))
            elif op in ("c", "v", "y") and len(operands) >= 2:
                # Retain the curve end point; straight rules use m/l, rounded ornaments are rejected
                # later by the polygon-area check.
                if not subpaths:
                    subpaths.append([])
                ex, ey = _num(operands[-2]), _num(operands[-1])
                subpaths[-1].append((ex, ey))
            elif op == "h":
                if subpaths and subpaths[-1] and subpaths[-1][0] != subpaths[-1][-1]:
                    subpaths[-1].append(subpaths[-1][0])
            elif op in ("f", "F", "f*"):
                flush(True, False)
            elif op in ("S", "s"):
                flush(False, True)
            elif op in ("B", "B*", "b", "b*"):
                flush(True, True)
            elif op == "n":
                rects = []
                subpaths = []
            elif op in ("W", "W*"):
                pass
            # Text operators, XObjects, inline images etc. are intentionally ignored here.
        except Exception as exc:  # keep extracting other objects; warn once per operator class
            msg = f"operator_{op}_error: {exc}"
            if msg not in warnings and len(warnings) < 20:
                warnings.append(msg)

    if rects or subpaths:
        warnings.append("path_left_unpainted_at_end_of_stream")
        rects = []
        subpaths = []

    return _RawGeometry(_as_h(h_raw), _as_v(v_raw), shadings, warnings)


def _as_h(raw: Iterable[tuple[float, float, float]]) -> list[HRule]:
    return [HRule(float(y), float(x0), float(x1)) for y, x0, x1 in raw]


def _as_v(raw: Iterable[tuple[float, float, float]]) -> list[VRule]:
    return [VRule(float(x), float(y0), float(y1)) for x, y0, y1 in raw]


def merge_collinear_rules(
    h_rules: Sequence[HRule],
    v_rules: Sequence[VRule],
    *,
    coord_tol: float = RULE_MERGE_COORD_TOL,
    gap_tol: float = RULE_MERGE_GAP,
) -> tuple[list[HRule], list[VRule]]:
    """Cluster near-identical coordinates and merge touching/overlapping intervals."""

    def merge(segs: Sequence[tuple[float, float, float]]) -> list[tuple[float, float, float]]:
        if not segs:
            return []
        ordered = sorted(segs, key=lambda s: (s[0], s[1], s[2]))
        clusters: list[list[tuple[float, float, float]]] = []
        for seg in ordered:
            if not clusters or abs(seg[0] - clusters[-1][0][0]) > coord_tol:
                clusters.append([seg])
            else:
                clusters[-1].append(seg)
        out: list[tuple[float, float, float]] = []
        for cl in clusters:
            pos = sum(s[0] for s in cl) / len(cl)
            intervals = sorted((s[1], s[2]) for s in cl)
            cur0, cur1 = intervals[0]
            for a, b in intervals[1:]:
                if a <= cur1 + gap_tol:
                    cur1 = max(cur1, b)
                else:
                    out.append((pos, cur0, cur1))
                    cur0, cur1 = a, b
            out.append((pos, cur0, cur1))
        return out

    hs = merge([(r.y, r.x0, r.x1) for r in h_rules])
    vs = merge([(r.x, r.y0, r.y1) for r in v_rules])
    return [HRule(*s) for s in hs], [VRule(*s) for s in vs]


# ----------------------------------------------------------------------------- Grid detection


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, a: int) -> int:
        while self.parent[a] != a:
            self.parent[a] = self.parent[self.parent[a]]
            a = self.parent[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _components(hs: Sequence[HRule], vs: Sequence[VRule], tol: float) -> list[tuple[list[HRule], list[VRule]]]:
    if not hs and not vs:
        return []
    nodes: list[tuple[str, object]] = [("h", h) for h in hs] + [("v", v) for v in vs]
    uf = _UnionFind(len(nodes))
    for i, h in enumerate(hs):
        for j, v in enumerate(vs):
            if h.x0 - tol <= v.x <= h.x1 + tol and v.y0 - tol <= h.y <= v.y1 + tol:
                uf.union(i, len(hs) + j)
    groups: dict[int, tuple[list[HRule], list[VRule]]] = {}
    for idx, (kind, seg) in enumerate(nodes):
        root = uf.find(idx)
        if root not in groups:
            groups[root] = ([], [])
        if kind == "h":
            groups[root][0].append(seg)  # type: ignore[arg-type]
        else:
            groups[root][1].append(seg)  # type: ignore[arg-type]
    return list(groups.values())


def _cluster_coords(values: Iterable[float], tol: float) -> list[float]:
    ordered = sorted(float(v) for v in values)
    out: list[list[float]] = []
    for value in ordered:
        if not out or value - out[-1][-1] > tol:
            out.append([value])
        else:
            out[-1].append(value)
    return [sum(group) / len(group) for group in out]


def _snap_to_coords(value: float, coords: Sequence[float], tol: float) -> float:
    if not coords:
        return value
    best = min(coords, key=lambda c: abs(c - value))
    return best if abs(best - value) <= tol else value


def _coverage_h(y: float, a: float, b: float, hs: Sequence[HRule], tol: float) -> float:
    if b <= a:
        return 0.0
    covered = 0.0
    intervals = []
    for h in hs:
        if abs(h.y - y) <= tol:
            lo, hi = max(a, h.x0), min(b, h.x1)
            if hi > lo:
                intervals.append((lo, hi))
    intervals.sort()
    cur = None
    for lo, hi in intervals:
        if cur is None:
            cur = [lo, hi]
        elif lo <= cur[1] + 1e-6:
            cur[1] = max(cur[1], hi)
        else:
            covered += cur[1] - cur[0]
            cur = [lo, hi]
    if cur is not None:
        covered += cur[1] - cur[0]
    return min(1.0, covered / (b - a))


def _coverage_v(x: float, a: float, b: float, vs: Sequence[VRule], tol: float) -> float:
    if b <= a:
        return 0.0
    covered = 0.0
    intervals = []
    for v in vs:
        if abs(v.x - x) <= tol:
            lo, hi = max(a, v.y0), min(b, v.y1)
            if hi > lo:
                intervals.append((lo, hi))
    intervals.sort()
    cur = None
    for lo, hi in intervals:
        if cur is None:
            cur = [lo, hi]
        elif lo <= cur[1] + 1e-6:
            cur[1] = max(cur[1], hi)
        else:
            covered += cur[1] - cur[0]
            cur = [lo, hi]
    if cur is not None:
        covered += cur[1] - cur[0]
    return min(1.0, covered / (b - a))


@dataclass
class _GridGeometry:
    xs: list[float]
    ys: list[float]
    h_present: list[list[bool]]  # [y_line][col_interval]
    v_present: list[list[bool]]  # [x_line][row_interval]

    @property
    def rows(self) -> int:
        return len(self.ys) - 1

    @property
    def cols(self) -> int:
        return len(self.xs) - 1


def _build_grid_geometry(hs: Sequence[HRule], vs: Sequence[VRule]) -> tuple[_GridGeometry | None, str]:
    if len(hs) < 2 or len(vs) < 2:
        return None, "too_few_rules"
    xs = _cluster_coords([v.x for v in vs], RULE_MERGE_COORD_TOL)
    ys = _cluster_coords([h.y for h in hs], RULE_MERGE_COORD_TOL)
    # Snap segment endpoints onto grid coordinates, or add them when they represent an interior
    # T-junction boundary not present elsewhere.
    extra_x: list[float] = []
    for h in hs:
        for x in (h.x0, h.x1):
            snapped = _snap_to_coords(x, xs, ENDPOINT_SNAP_TOL)
            if all(abs(snapped - c) > RULE_MERGE_COORD_TOL for c in xs) and all(
                abs(snapped - c) > RULE_MERGE_COORD_TOL for c in extra_x
            ):
                extra_x.append(snapped)
    extra_y: list[float] = []
    for v in vs:
        for y in (v.y0, v.y1):
            snapped = _snap_to_coords(y, ys, ENDPOINT_SNAP_TOL)
            if all(abs(snapped - c) > RULE_MERGE_COORD_TOL for c in ys) and all(
                abs(snapped - c) > RULE_MERGE_COORD_TOL for c in extra_y
            ):
                extra_y.append(snapped)
    if extra_x:
        xs = sorted(xs + extra_x)
    if extra_y:
        ys = sorted(ys + extra_y)
    # Drop near-duplicates introduced by endpoint additions.
    xs = _cluster_coords(xs, RULE_MERGE_COORD_TOL)
    ys = _cluster_coords(ys, RULE_MERGE_COORD_TOL)
    if len(xs) < 2 or len(ys) < 2:
        return None, "degenerate_grid"
    if any(b - a < MIN_CELL_SIDE for a, b in zip(xs, xs[1:])):
        return None, "column_too_narrow"
    if any(b - a < MIN_CELL_SIDE for a, b in zip(ys, ys[1:])):
        return None, "row_too_short"

    # Outer boundary must be drawn along essentially all four sides.
    x0, x1, y0, y1 = xs[0], xs[-1], ys[0], ys[-1]
    if (
        _coverage_h(y0, x0, x1, hs, INTERSECTION_TOL) < OUTER_COVERAGE
        or _coverage_h(y1, x0, x1, hs, INTERSECTION_TOL) < OUTER_COVERAGE
        or _coverage_v(x0, y0, y1, vs, INTERSECTION_TOL) < OUTER_COVERAGE
        or _coverage_v(x1, y0, y1, vs, INTERSECTION_TOL) < OUTER_COVERAGE
    ):
        return None, "incomplete_outer_border"

    n_rows, n_cols = len(ys) - 1, len(xs) - 1
    h_present = [
        [_coverage_h(ys[j], xs[i], xs[i + 1], hs, INTERSECTION_TOL) >= EDGE_COVERAGE for i in range(n_cols)]
        for j in range(n_rows + 1)
    ]
    v_present = [
        [_coverage_v(xs[i], ys[j], ys[j + 1], vs, INTERSECTION_TOL) >= EDGE_COVERAGE for j in range(n_rows)]
        for i in range(n_cols + 1)
    ]
    return _GridGeometry(xs, ys, h_present, v_present), "ok"


def _cells_from_geometry(geom: _GridGeometry) -> tuple[list[GridCell], str]:
    n_rows, n_cols = geom.rows, geom.cols
    uf = _UnionFind(n_rows * n_cols)
    for j in range(n_rows):
        for i in range(1, n_cols):
            if not geom.v_present[i][j]:
                uf.union(j * n_cols + (i - 1), j * n_cols + i)
    for j in range(1, n_rows):
        for i in range(n_cols):
            if not geom.h_present[j][i]:
                uf.union((j - 1) * n_cols + i, j * n_cols + i)

    groups: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for j in range(n_rows):
        for i in range(n_cols):
            groups[uf.find(j * n_cols + i)].append((j, i))

    cells: list[GridCell] = []
    for slots in groups.values():
        rs = [s[0] for s in slots]
        cs = [s[1] for s in slots]
        r0, r1, c0, c1 = min(rs), max(rs), min(cs), max(cs)
        if len(slots) != (r1 - r0 + 1) * (c1 - c0 + 1):
            return [], "non_rectangular_merge"
        box = (geom.xs[c0], geom.ys[r0], geom.xs[c1 + 1], geom.ys[r1 + 1])
        cells.append(
            GridCell(
                row=r0,
                col=c0,
                rowspan=r1 - r0 + 1,
                colspan=c1 - c0 + 1,
                box=box,
            )
        )
    return cells, "ok"


# ----------------------------------------------------------------------------- Text layer extraction


def page_chars(page: pdfium.PdfPage, height_pt: float) -> list[_Char]:
    """Read visible PDFium characters in top-left view coordinates."""
    tp = page.get_textpage()
    out: list[_Char] = []
    try:
        count = tp.count_chars()
    except Exception:
        return out
    for i in range(count):
        try:
            ch = tp.get_text_range(index=i, count=1)
        except Exception:
            continue
        if not ch or ch in ("\r", "\n", "\t", "\x00"):
            continue
        try:
            left, bottom, right, top = tp.get_charbox(i, loose=True)
        except Exception:
            continue
        if not all(map(math.isfinite, (left, bottom, right, top))):
            continue
        out.append(_Char(ch, float(left), float(height_pt - top), float(right), float(height_pt - bottom), i))
    return out


def _is_mark(ch: str) -> bool:
    if not ch:
        return False
    return unicodedata.combining(ch) != 0 or unicodedata.category(ch) == "Mn"


def _is_arabic_letter(ch: str) -> bool:
    return bool(_ARABIC_LETTER_RE.match(ch))


def _is_latin_letter(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("\u00c0" <= ch <= "\u024f" and ch.isalpha())


def _is_digit(ch: str) -> bool:
    return ("0" <= ch <= "9") or ch in _ARABIC_DIGITS


def _char_class(ch: str) -> str:
    if _is_arabic_letter(ch):
        return "R"
    if _is_latin_letter(ch):
        return "L"
    if _is_digit(ch):
        return "D"
    if ch in _NUMERIC_CONNECTORS:
        return "C"
    return "N"


@dataclass
class _Unit:
    ch: str
    x0: float
    x1: float
    y0: float
    y1: float
    index: int
    marks: list[_Char] = field(default_factory=list)

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0


@dataclass
class _Space:
    x0: float
    x1: float
    index: int

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2.0


def _attach_marks(units: list[_Unit], marks: list[_Char]) -> None:
    if not units:
        return
    for mark in marks:
        best = None
        best_score = None
        for u in units:
            overlap = min(mark.x1, u.x1) - max(mark.x0, u.x0)
            if overlap > 0:
                score = (-overlap, abs(mark.cy - (u.y0 + u.y1) / 2.0))
            else:
                center_dist = abs(mark.cx - u.cx)
                if center_dist > max(u.x1 - u.x0, 4.0) * 1.2:
                    continue
                score = (center_dist, 0.0)
            if best_score is None or score < best_score:
                best_score, best = score, u
        if best is not None:
            best.marks.append(mark)


def _line_reconstruct(chars: Sequence[_Char], *, base_direction: str) -> str:
    """Reconstruct logical text for one visual line from positioned glyph boxes.

    PDFium returns Word-exported Arabic in visual glyph order with unreliable space glyph
    boxes (zero-width spaces inside shaped words, or space boxes sitting on top of the boundary
    letter).  Word boundaries are therefore measured from the actual separation between glyph
    boxes; explicit space characters are only used when no metric gap is available.  Internal
    connected Arabic glyphs overlap or abut (gap <= 0), while a word boundary leaves ~0.1 em of
    blank paper (2-3 pt at 19 pt text in the observed documents).
    """
    units: list[_Unit] = []
    marks: list[_Char] = []
    raw_spaces: list[_Char] = []
    for c in chars:
        ch = c.ch
        if ch in _DIRECTIONAL_CONTROLS:
            continue
        if ch in (" ", "\u00a0", "\u200b", "\ufeff"):
            raw_spaces.append(c)
            continue
        if _is_mark(ch):
            marks.append(c)
            continue
        units.append(_Unit(ch, c.x0, c.x1, c.y0, c.y1, c.index))
    _attach_marks(units, marks)
    if not units:
        return ""

    reverse_x = base_direction == "rtl"
    units.sort(key=lambda u: (-u.cx if reverse_x else u.cx, u.index))

    heights = [u.y1 - u.y0 for u in units if u.y1 - u.y0 > 0.5]
    em = median(heights) if heights else 10.0
    gap_threshold = max(0.7, 0.055 * em)

    # Build visual items with a synthetic separator wherever adjacent glyph boxes leave a real
    # horizontal gap.  Do not trust PDFium's space boxes first; they overlap letters in shaped
    # Arabic runs (observed in Word-exported PDFs).
    items: list[_Unit | _Space] = []
    for idx, unit in enumerate(units):
        if idx:
            prev = units[idx - 1]
            if reverse_x:
                gap = prev.x0 - unit.x1
            else:
                gap = unit.x0 - prev.x1
            if gap > gap_threshold:
                items.append(_Space(unit.x0 - 0.5 * gap, unit.x0, -1))
        items.append(unit)

    # If no metric gap was found at all (some generators position all glyphs with zero advance
    # gaps), fall back to genuine explicit spaces that do not overlap units.  This keeps plain
    # Latin tables with unusual metrics readable without reintroducing Arabic intra-word spaces.
    if not any(isinstance(it, _Space) for it in items) and len(units) > 1:
        for sp in raw_spaces:
            w = sp.x1 - sp.x0
            if w <= 0.1:
                continue
            overlap = sum(
                max(0.0, min(sp.x1, u.x1) - max(sp.x0, u.x0)) for u in units
            )
            if overlap <= 0.25 * w:
                items.append(_Space(sp.x0, sp.x1, sp.index))
        items.sort(
            key=lambda item: (-item.cx if reverse_x else item.cx, 0 if isinstance(item, _Space) else 1, item.index)
        )

    def is_token_unit(item: _Unit | _Space) -> bool:
        return isinstance(item, _Unit) and _char_class(item.ch) in ("L", "D", "C")

    # Group contiguous LTR tokens (and the spaces between them) as one phrase when the line base
    # direction is RTL, and symmetrically group RTL phrases inside an LTR base.  Visual scanning
    # opposite to a phrase's direction reverses both its glyphs and its word order; reversing the
    # whole grouped phrase restores logical order.  A bare numeric token still works because the
    # connector characters join it into one unit sequence.
    out: list[str] = []
    i = 0
    while i < len(items):
        item = items[i]
        if isinstance(item, _Space):
            out.append(" ")
            i += 1
            continue
        cls = _char_class(item.ch)
        if base_direction == "rtl" and cls in ("L", "D", "C"):
            j = i
            has_strong = False
            while j < len(items):
                it = items[j]
                if is_token_unit(it):
                    if _char_class(it.ch) in ("L", "D"):  # type: ignore[union-attr]
                        has_strong = True
                    j += 1
                    continue
                # Include a single space only when another LTR token follows (a phrase), never a
                # trailing space before an RTL word.
                if (
                    isinstance(it, _Space)
                    and j + 1 < len(items)
                    and is_token_unit(items[j + 1])
                    and all(not isinstance(x, _Space) for x in items[j + 1 : j + 2])
                ):
                    j += 1
                    continue
                break
            # Trim any trailing space that slipped through.
            end = j
            while end > i and isinstance(items[end - 1], _Space):
                end -= 1
            segment = list(reversed(items[i:end])) if has_strong else items[i:end]
            for it in segment:
                if isinstance(it, _Space):
                    out.append(" ")
                else:
                    out.append(_unit_text(it, mirror=False))
            i = end
        elif base_direction == "ltr" and cls == "R":
            j = i
            while j < len(items):
                it = items[j]
                if isinstance(it, _Unit) and _char_class(it.ch) == "R":
                    j += 1
                    continue
                if (
                    isinstance(it, _Space)
                    and j + 1 < len(items)
                    and isinstance(items[j + 1], _Unit)
                    and _char_class(items[j + 1].ch) == "R"  # type: ignore[union-attr]
                ):
                    j += 1
                    continue
                break
            end = j
            while end > i and isinstance(items[end - 1], _Space):
                end -= 1
            for it in reversed(items[i:end]):
                if isinstance(it, _Space):
                    out.append(" ")
                else:
                    out.append(_unit_text(it, mirror=False))
            i = end
        else:
            if isinstance(item, _Unit):
                mirror = base_direction == "rtl" and item.ch in _MIRROR
                out.append(_unit_text(item, mirror=mirror))
            i += 1
    text = "".join(out)
    text = re.sub(r"[ ]{2,}", " ", text).strip()
    return text


def _unit_text(unit: _Unit, *, mirror: bool) -> str:
    ch = unit.ch
    if mirror and ch in _MIRROR:
        ch = _MIRROR[ch]
    marks = "".join(m.ch for m in sorted(unit.marks, key=lambda m: m.index))
    return ch + marks


def _split_lines(chars: Sequence[_Char]) -> list[list[_Char]]:
    if not chars:
        return []
    heights = [c.height for c in chars if not c.ch.isspace() and c.height > 0.5]
    med_h = median(heights) if heights else 10.0
    ordered = sorted(chars, key=lambda c: (c.cy, c.x0))
    lines: list[list[_Char]] = []
    centers: list[float] = []
    for c in ordered:
        placed = False
        for idx, line in enumerate(lines):
            if abs(c.cy - centers[idx]) <= 0.45 * med_h:
                line.append(c)
                centers[idx] = sum(x.cy for x in line) / len(line)
                placed = True
                break
        if not placed:
            lines.append([c])
            centers.append(c.cy)
    paired = sorted(zip(centers, lines), key=lambda pair: pair[0])
    return [line for _, line in paired]


def _cell_text(chars: Sequence[_Char], *, direction: str) -> tuple[str, tuple[str, ...]]:
    lines: list[str] = []
    for line in _split_lines(chars):
        text = _line_reconstruct(line, base_direction=direction)
        if text:
            lines.append(text)
    return "\n".join(lines), tuple(lines)


def _contains_center(box: Sequence[float], c: _Char) -> bool:
    return box[0] <= c.cx < box[2] and box[1] <= c.cy < box[3]


def _rect_intersection_area(a: Sequence[float], b: Sequence[float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h)


def _shading_for_cell(box: Sequence[float], shadings: Sequence[ShadingRect]) -> tuple[float, float, float] | None:
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area <= 0:
        return None
    best: ShadingRect | None = None
    best_cov = 0.0
    for sh in shadings:
        cov = _rect_intersection_area(box, sh.box) / area
        if cov > best_cov:
            best_cov, best = cov, sh
    if best is not None and best_cov >= 0.5:
        return tuple(round(v, 4) for v in best.rgb)  # type: ignore[return-value]
    return None


def _border_styles(
    cell: GridCell,
    geom: _GridGeometry,
    hs: Sequence[HRule],
    vs: Sequence[VRule],
    *,
    tol: float,
    coverage_threshold: float,
) -> dict[str, str]:
    r0, r1, c0, c1 = cell.row, cell.row + cell.rowspan, cell.col, cell.col + cell.colspan
    top = _coverage_h(geom.ys[r0], geom.xs[c0], geom.xs[c1], hs, tol)
    bottom = _coverage_h(geom.ys[r1], geom.xs[c0], geom.xs[c1], hs, tol)
    left = _coverage_v(geom.xs[c0], geom.ys[r0], geom.ys[r1], vs, tol)
    right = _coverage_v(geom.xs[c1], geom.ys[r0], geom.ys[r1], vs, tol)
    return {
        "top": "single" if top >= coverage_threshold else "none",
        "bottom": "single" if bottom >= coverage_threshold else "none",
        "left": "single" if left >= coverage_threshold else "none",
        "right": "single" if right >= coverage_threshold else "none",
    }


def _table_direction(char_counts: dict[str, int], default: str) -> str:
    ar = char_counts.get("R", 0)
    la = char_counts.get("L", 0)
    if ar > la:
        return "rtl"
    if la > ar:
        return "ltr"
    return default


def _extract_table_from_component(
    hs: Sequence[HRule],
    vs: Sequence[VRule],
    chars: Sequence[_Char],
    shadings: Sequence[ShadingRect],
    *,
    default_direction: str,
    source: str,
) -> tuple[TableGrid | None, str]:
    geom, reason = _build_grid_geometry(hs, vs)
    if geom is None:
        return None, reason
    cells, reason = _cells_from_geometry(geom)
    if not cells:
        return None, reason

    # Assign page characters to cells by geometric center.
    bbox = (geom.xs[0], geom.ys[0], geom.xs[-1], geom.ys[-1])
    table_chars = [c for c in chars if bbox[0] <= c.cx < bbox[2] and bbox[1] <= c.cy < bbox[3]]
    assigned: list[list[_Char]] = []
    class_counts: dict[str, int] = defaultdict(int)
    for cell in cells:
        inside = [c for c in table_chars if _contains_center(cell.box, c)]
        assigned.append(inside)
        for c in inside:
            comp = _char_class(c.ch)
            if comp in ("R", "L"):
                class_counts[comp] += 1
    # An empty ruled grid is still a real (form/blank) table: every slot is kept as an
    # explicit empty GridCell instead of dropping the table or inventing text.
    direction = _table_direction(dict(class_counts), default_direction)

    enriched: list[GridCell] = []
    for cell, inside in zip(cells, assigned):
        local_counts: dict[str, int] = defaultdict(int)
        for c in inside:
            cls = _char_class(c.ch)
            if cls in ("R", "L"):
                local_counts[cls] += 1
        if local_counts["R"] > 0:
            cell_dir = "rtl"
        elif local_counts["L"] > 0:
            cell_dir = "ltr"
        else:
            cell_dir = direction
        text, lines = _cell_text(inside, direction=cell_dir)
        shading = _shading_for_cell(cell.box, shadings)
        borders = _border_styles(
            cell, geom, hs, vs, tol=INTERSECTION_TOL, coverage_threshold=EDGE_COVERAGE
        )
        enriched.append(
            GridCell(
                row=cell.row,
                col=cell.col,
                rowspan=cell.rowspan,
                colspan=cell.colspan,
                box=cell.box,
                text=text,
                direction=cell_dir,
                lines=lines,
                shading=shading,
                borders=borders,
            )
        )

    # Header rows: leading rows whose cells are predominantly shaded dark enough relative to
    # unshaded body paper.  No font-weight guess is made when shading is absent.
    def is_shaded_row(r: int) -> bool:
        row_cells = [c for c in enriched if c.row == r]
        if not row_cells:
            return False
        shaded = [
            c for c in row_cells if c.shading is not None and _luminance(c.shading) <= 0.97
        ]
        return len(shaded) >= max(1, len(row_cells) // 2 + (len(row_cells) % 2))

    header_rows = 0
    while header_rows < geom.rows and is_shaded_row(header_rows):
        header_rows += 1
    if 0 < header_rows < geom.rows:
        # A shaded row spanning the whole table at the bottom is a totals band, not a header;
        # only leading consecutive shaded rows count, and only when the following body is unshaded.
        pass
    if header_rows:
        enriched = [
            GridCell(
                row=c.row,
                col=c.col,
                rowspan=c.rowspan,
                colspan=c.colspan,
                box=c.box,
                text=c.text,
                direction=c.direction,
                lines=c.lines,
                is_header=c.row < header_rows,
                shading=c.shading,
                borders=c.borders,
                flags=c.flags,
            )
            for c in enriched
        ]

    nonempty = sum(1 for c in enriched if c.text.strip())
    total = len(enriched)
    empty_ratio = 1.0 - (nonempty / total if total else 0.0)
    if geom.rows == 1 and geom.cols == 1:
        # Single bordered box: page frame / decorative panel, not a data grid. Kept as an
        # explicit layout artefact so callers can ignore it without losing provenance.
        kind = "layout"
    elif geom.rows == 1:
        kind = "single_row"
    elif empty_ratio >= 0.5:
        kind = "form"
    else:
        kind = "data"

    grid = TableGrid(
        rows=geom.rows,
        cols=geom.cols,
        cells=enriched,
        bbox=bbox,
        direction=direction,
        col_widths=[round(b - a, 3) for a, b in zip(geom.xs, geom.xs[1:])],
        row_heights=[round(b - a, 3) for a, b in zip(geom.ys, geom.ys[1:])],
        header_rows=header_rows,
        source=source,
        kind=kind,
    )
    try:
        grid.validate()
    except ValueError as exc:
        return None, f"validation_error: {exc}"
    return grid, "ok"


# ----------------------------------------------------------------------------- Public API


_TABLE_CORRUPT_REASONS = frozenset(
    {
        "contains_private_use_glyphs",
        "contains_replacement_char_U+FFFD",
        "broken_arabic_cmap_ligatures",
        "visual_order_presentation_forms",
        "reversed_arabic_text_layer",
        "floating_diacritics",
    }
)


def _unexpected_table_char(ch: str) -> bool:
    """True for characters outside the expected Arabic/Latin/numeric table character repertoire."""
    o = ord(ch)
    if ch.isspace():
        return False
    if 0x20 <= o <= 0x7E:
        return False
    if 0x0600 <= o <= 0x06FF or 0x0750 <= o <= 0x077F or 0x08A0 <= o <= 0x08FF:
        return False
    if 0xFB50 <= o <= 0xFDFF or 0xFE70 <= o <= 0xFEFF:
        return False
    if 0x00A0 <= o <= 0x024F or 0x0300 <= o <= 0x036F:
        return False
    if 0x0370 <= o <= 0x052F or 0x0590 <= o <= 0x05FF:
        return False
    if 0x2000 <= o <= 0x206F or 0x20A0 <= o <= 0x20CF or 0x2100 <= o <= 0x22FF:
        return False
    if 0x25A0 <= o <= 0x25FF:
        return False
    return True


def _table_text_corruption(grid: TableGrid) -> str:
    """Reject vector grids whose PDF text layer is visibly corrupted, falling back to OCR.

    Blank ruled grids (forms) have no text and remain valid.  A table is rejected when any cell
    contains characters outside the supported Arabic/Latin/Greek/Cyrillic/Hebrew repertoire or
    when the Arabic health check finds broken ligatures, visual-order text, or floating marks.
    """
    texts = [cell.text.strip() for cell in grid.cells if cell.text.strip()]
    if not texts:
        return ""
    joined = " ".join(texts)
    unexpected = sorted({ch for ch in joined if _unexpected_table_char(ch)})
    if unexpected:
        codes = ",".join(f"U+{ord(ch):04X}" for ch in unexpected[:8])
        return f"corrupt_table_glyphs:{codes}"
    from .hybrid_digital import assess_pdf_block_health

    health = assess_pdf_block_health(joined)
    if health.reason in _TABLE_CORRUPT_REASONS:
        return f"corrupt_table_text:{health.reason}"
    return ""


def _extract_from_raw_geometry(
    raw: _RawGeometry,
    chars: Sequence[_Char],
    *,
    default_direction: str,
) -> tuple[list[TableGrid], list[TableGrid], dict[str, object]]:
    hs, vs = merge_collinear_rules(raw.h_rules, raw.v_rules)
    diagnostics: dict[str, object] = {
        "raw_h_rules": len(raw.h_rules),
        "raw_v_rules": len(raw.v_rules),
        "merged_h_rules": len(hs),
        "merged_v_rules": len(vs),
        "shading_rects": len(raw.shadings),
        "text_chars": len(chars),
    }
    if raw.warnings:
        diagnostics["warnings"] = list(raw.warnings)
    comps = _components(hs, vs, INTERSECTION_TOL)
    diagnostics["components"] = len(comps)
    tables: list[TableGrid] = []
    layout_frames: list[TableGrid] = []
    rejected: list[dict[str, object]] = []
    for comp_hs, comp_vs in comps:
        grid, reason = _extract_table_from_component(
            comp_hs,
            comp_vs,
            chars,
            raw.shadings,
            default_direction=default_direction,
            source="pdf_vector",
        )
        if grid is None:
            rejected.append({"h_rules": len(comp_hs), "v_rules": len(comp_vs), "reason": reason})
        elif grid.kind == "layout":
            layout_frames.append(grid)
        else:
            corrupt = _table_text_corruption(grid)
            if corrupt:
                rejected.append(
                    {
                        "h_rules": len(comp_hs),
                        "v_rules": len(comp_vs),
                        "reason": corrupt,
                    }
                )
            else:
                tables.append(grid)
    tables.sort(key=lambda g: (g.bbox[1], g.bbox[0]))
    layout_frames.sort(key=lambda g: (g.bbox[1], g.bbox[0]))
    diagnostics["tables"] = len(tables)
    diagnostics["layout_frames"] = len(layout_frames)
    if rejected:
        diagnostics["rejected_components"] = rejected
    return tables, layout_frames, diagnostics


def extract_digital_tables_from_page(
    page: pikepdf.Page,
    chars: Sequence[_Char],
    *,
    default_direction: str = "rtl",
) -> PageTableExtraction:
    """Extract ruled digital tables from a pikepdf page and pre-read PDFium chars."""
    width_pt, height_pt, rotate, crop = _page_geometry(page)
    if rotate % 360 != 0:
        return PageTableExtraction(
            page_index=0,
            width_pt=width_pt,
            height_pt=height_pt,
            tables=[],
            diagnostics={"skipped": f"unsupported_page_rotation_{rotate}"},
        )
    raw = extract_page_geometry(page, crop, rotate)
    tables, layout_frames, diagnostics = _extract_from_raw_geometry(
        raw, chars, default_direction=default_direction
    )
    return PageTableExtraction(
        page_index=0,
        width_pt=width_pt,
        height_pt=height_pt,
        tables=tables,
        layout_frames=layout_frames,
        diagnostics=diagnostics,
    )


def extract_digital_tables(
    pdf_path: str | Path,
    page_index: int = 0,
    *,
    default_direction: str = "rtl",
) -> PageTableExtraction:
    """Extract ruled tables from one page of a digital PDF without OCR."""
    path = Path(pdf_path)
    with pikepdf.open(path) as pdf:
        if page_index < 0 or page_index >= len(pdf.pages):
            raise IndexError(f"page_index {page_index} out of range for {path.name} ({len(pdf.pages)} pages)")
        page = pdf.pages[page_index]
        width_pt, height_pt, rotate, crop = _page_geometry(page)
        if rotate % 360 != 0:
            return PageTableExtraction(
                page_index=page_index,
                width_pt=width_pt,
                height_pt=height_pt,
                tables=[],
                diagnostics={"skipped": f"unsupported_page_rotation_{rotate}"},
            )
        # Map geometry from raw PDF coordinates into view coordinates using the true crop box.
        raw_ops = extract_page_geometry(page, crop, rotate)
        pdfium_doc = pdfium.PdfDocument(str(path))
        try:
            pdfium_page = pdfium_doc[page_index]
            pw, ph = pdfium_page.get_size()
            chars = page_chars(pdfium_page, float(ph))
            textpage = pdfium_page.get_textpage()
            try:
                page_text = textpage.get_text_bounded()
            finally:
                textpage.close()
        finally:
            pdfium_doc.close()
        width_view, height_view = float(pw), float(ph)

    tables, layout_frames, diagnostics = _extract_from_raw_geometry(
        raw_ops, chars, default_direction=default_direction
    )
    diagnostics["text_health"] = _page_text_health(page_text)
    return PageTableExtraction(
        page_index=page_index,
        width_pt=width_view,
        height_pt=height_view,
        tables=tables,
        layout_frames=layout_frames,
        diagnostics=diagnostics,
    )


def _page_text_health(text: str) -> dict[str, object]:
    """Assess the PDF text layer used by the vector extractor (P04/P05 seam)."""
    from .hybrid_digital import assess_pdf_text_health

    health = assess_pdf_text_health(text)
    return {"usable": health.usable, "reason": health.reason, "char_count": health.char_count}


def _extract_geometry_in_view(
    page: pikepdf.Page, crop: tuple[float, float, float, float], rotate: int
) -> _RawGeometry:
    """Parse content stream once with the actual crop/rotate mapping into PDFium view coords."""
    return extract_page_geometry(page, crop, rotate)
