"""Digital-PDF figure/graphic extraction (P04 A35).

This module saves figures, shapes, maps and images on digital (non-scan) PDF pages as
independent assets *before* any neural layout guess, using the PDF's own drawing operators:

1. Walk page and Form XObject content streams with a small graphics-state interpreter that
   tracks the CTM, clipping path, fill/stroke alpha, blend mode, soft-mask state, colors and
   line width, and recurses into Form XObjects with their ``Matrix``/``BBox``/resources.
2. Collect image paint operations (image XObjects and inline images) with their full transform
   quad, clip intersection and opacity, plus visible non-white vector paint operations.
3. Exclude tables (handled by ``digital_tables.py``), full-page backdrops, page borders,
   layout frames and tiny noise; cluster remaining primitives with proximity union-find so a
   multi-shape infographic/map is emitted as one complete block, never fragmented.
4. Preserve the original bytes without re-encoding when possible (upright, unclipped, opaque,
   aspect-faithful standalone DCT/JPEG image XObject with no mask/overlay).  Otherwise emit a
   lossless PNG after decoding/applying orientation/clip/constant alpha, or render the complete
   figure region from the rendered page image at the page's working resolution when the region
   is composite, has vector frames/labels/overlays, or cannot be losslessly transformed.
   Every non-raw decision records its reason in ``DigitalFigure.reason``/``details``.

Scope/limitations (documented in the P04 report): rotated pages are skipped (same limitation as
the vector table path), annotations/optional-content visibility are not simulated, and vector
clusters with a very large number of tiny glyph-like paths are rejected as likely outlined text.
The parser never invents image content; it either copies/decodes PDF objects or crops the page
rendering that already contains every visible overlay.
"""

from __future__ import annotations

import io
import logging
import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import pikepdf
import pypdfium2 as pdfium
from PIL import Image

from .digital_tables import (
    _Char,
    _apply,
    _compose,
    _luminance,
    _page_geometry,
    _rgb_from_color,
    _to_view,
)

log = logging.getLogger(__name__)

# Thresholds are in PDF points / page fractions.
MIN_IMAGE_SIDE_PT = 6.0
MIN_IMAGE_AREA_PT2 = 36.0
MIN_VECTOR_SIDE_PT = 10.0
MIN_VECTOR_AREA_PT2 = 250.0
BACKDROP_AREA_FRACTION = 0.85
PAGE_BORDER_FRACTION = 0.92
IMAGE_CLUSTER_GAP_PT = 3.0
VECTOR_CLUSTER_GAP_PT = 12.0
IMAGE_VECTOR_GAP_PT = 6.0
RENDER_PAD_PT = 0.35
MAX_VECTOR_MARKS = 2000
MAX_IMAGE_MARKS = 500
ASPECT_TOLERANCE = 0.02
CLIP_COVER_TOL = 0.5
WHITE_LUMINANCE = 0.97
MIN_ALPHA = 0.02
OUTLINED_TEXT_MARK_RATIO = 0.8
OUTLINED_TEXT_SMALL_AREA = 30.0
OUTLINED_TEXT_MIN_MARKS = 120

_DEFAULT_SCALE_MAX_SIDE = 2200  # same cap as source.py (200 DPI, max 2200 px)
_DEFAULT_DPI = 200

_IDENTITY_DECODE = (
    (0.0, 1.0, 0.0, 1.0),
    (0.0, 1.0),
)

# Orientation lookup: (image-x direction, image-y-up direction) in output/view coords
# (x right, y down) -> PIL transpose operator name.
_ORIENTATION_OPS: dict[tuple[str, str], str | None] = {
    ("R", "U"): None,
    ("L", "U"): "FLIP_LEFT_RIGHT",
    ("R", "D"): "FLIP_TOP_BOTTOM",
    ("L", "D"): "ROTATE_180",
    ("U", "L"): "ROTATE_90",
    ("D", "R"): "ROTATE_270",
    ("D", "L"): "TRANSPOSE",
    ("U", "R"): "TRANSVERSE",
}
_TRANSPOSE_ENUM = {
    None: None,
    "FLIP_LEFT_RIGHT": Image.Transpose.FLIP_LEFT_RIGHT,
    "FLIP_TOP_BOTTOM": Image.Transpose.FLIP_TOP_BOTTOM,
    "ROTATE_180": Image.Transpose.ROTATE_180,
    "ROTATE_90": Image.Transpose.ROTATE_90,
    "ROTATE_270": Image.Transpose.ROTATE_270,
    "TRANSPOSE": Image.Transpose.TRANSPOSE,
    "TRANSVERSE": Image.Transpose.TRANSVERSE,
}
_SWAP_ORIENTATIONS = {"ROTATE_90", "ROTATE_270", "TRANSPOSE", "TRANSVERSE"}

Box = tuple[float, float, float, float]
Matrix = tuple[float, float, float, float, float, float]


@dataclass
class DigitalFigure:
    """One independent digital figure asset extracted from a PDF page."""

    kind: str  # raster_image | composite_figure | vector_graphic
    box_pt: Box  # visible page box in top-left view points
    box_px: tuple[int, int, int, int]  # same box in rendered page pixels (exact crop/placement box)
    data: bytes
    ext: str  # jpg | png
    width_px: int
    height_px: int
    origin: str  # pdf_image_xobject:raw | :png | pdf_inline_image:png | pdf_figure_region:render | pdf_vector_figure:render
    preservation: str  # original_bytes | lossless_png | rendered_region
    reason: str
    details: dict = field(default_factory=dict)


@dataclass
class PageFigureExtraction:
    page_index: int
    width_pt: float
    height_pt: float
    figures: list[DigitalFigure] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "page_index": self.page_index,
            "width_pt": round(self.width_pt, 3),
            "height_pt": round(self.height_pt, 3),
            "figures": [
                {
                    "kind": f.kind,
                    "box_pt": [round(v, 3) for v in f.box_pt],
                    "box_px": list(f.box_px),
                    "ext": f.ext,
                    "width_px": f.width_px,
                    "height_px": f.height_px,
                    "origin": f.origin,
                    "preservation": f.preservation,
                    "reason": f.reason,
                    "details": f.details,
                }
                for f in self.figures
            ],
            "diagnostics": self.diagnostics,
        }


# ----------------------------------------------------------------------------- small helpers


def _num(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except Exception:
        return 0.0


def _floats(operands: Sequence[object]) -> list[float]:
    out: list[float] = []
    for value in operands:
        if isinstance(value, (pikepdf.Name, pikepdf.String)):
            continue
        try:
            out.append(float(value))
        except Exception:
            continue
    return out


def _box_intersect(a: Box | None, b: Box | None) -> Box | None:
    if a is None:
        return b
    if b is None:
        return a
    box = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    return box


def _box_union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _box_gap(a: Box, b: Box) -> float:
    dx = max(0.0, a[0] - b[2], b[0] - a[2])
    dy = max(0.0, a[1] - b[3], b[1] - a[3])
    return math.hypot(dx, dy)


def _box_area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _box_iou(a: Box, b: Box) -> float:
    inter = _box_intersect(a, b)
    if inter is None:
        return 0.0
    ua = _box_area(a) + _box_area(b) - _box_area(inter)
    return _box_area(inter) / ua if ua > 0 else 0.0


def _covers(outer: Box, inner: Box, tol: float = CLIP_COVER_TOL) -> bool:
    return (
        outer[0] <= inner[0] + tol
        and outer[1] <= inner[1] + tol
        and outer[2] >= inner[2] - tol
        and outer[3] >= inner[3] - tol
    )


def _overlap_fraction(a: Box, b: Box) -> float:
    inter = _box_intersect(a, b)
    if inter is None:
        return 0.0
    smaller = min(_box_area(a), _box_area(b))
    return _box_area(inter) / smaller if smaller > 0 else 0.0


def _contains_center(outer: Box, inner: Box) -> bool:
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _clamp_box(box: Box, width: float, height: float) -> Box | None:
    x0 = max(0.0, min(width, box[0]))
    y0 = max(0.0, min(height, box[1]))
    x1 = max(0.0, min(width, box[2]))
    y1 = max(0.0, min(height, box[3]))
    if x1 - x0 <= 0.05 or y1 - y0 <= 0.05:
        return None
    return (x0, y0, x1, y1)


def _pt_to_px_box(box: Box, page_size: tuple[int, int], width_pt: float, height_pt: float) -> tuple[int, int, int, int]:
    w, h = page_size
    sx = w / width_pt if width_pt > 0 else 1.0
    sy = h / height_pt if height_pt > 0 else 1.0
    x0 = max(0, min(w - 1, int(round(box[0] * sx))))
    y0 = max(0, min(h - 1, int(round(box[1] * sy))))
    x1 = max(x0 + 1, min(w, int(round(box[2] * sx))))
    y1 = max(y0 + 1, min(h, int(round(box[3] * sy))))
    return x0, y0, x1, y1


def _pgf_format_ext(ext: str) -> str:
    return "jpg" if ext.lower() in ("jpg", "jpeg") else "png"


def view_chars(pdfium_page, crop: Box, height_pt: float) -> list[_Char]:
    """Read visible PDFium characters mapped to top-left view coords relative to ``crop``.

    PDFium ``get_charbox`` returns absolute PDF user-space coordinates (y up); ``digital_tables``
    assumed an origin-aligned CropBox.  Here the CropBox offsets are applied explicitly so
    cropped pages map into the same view space as the rendered page and ``_to_view`` boxes.
    """
    del height_pt
    tp = pdfium_page.get_textpage()
    out: list[_Char] = []
    try:
        count = tp.count_chars()
    except Exception:
        return out
    llx, _lly, _urx, ury = crop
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
        out.append(
            _Char(
                ch,
                float(left - llx),
                float(ury - top),
                float(right - llx),
                float(ury - bottom),
                i,
            )
        )
    return out


# ----------------------------------------------------------------------------- content walker


@dataclass
class _GState:
    ctm: Matrix = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
    clip: Box | None = None
    clip_exact: bool = True
    fill_alpha: float = 1.0
    stroke_alpha: float = 1.0
    fill_kind: str = "g"
    fill_vals: tuple[float, ...] = (0.0,)
    stroke_kind: str = "g"
    stroke_vals: tuple[float, ...] = (0.0,)
    fill_space: str = "DeviceGray"
    stroke_space: str = "DeviceGray"
    line_width: float = 1.0
    blend: str = "Normal"
    soft_mask_gstate: bool = False


@dataclass
class _ImageMark:
    kind: str  # image_xobject | inline_image
    obj: object
    quad: tuple[tuple[float, float], tuple[float, float], tuple[float, float], tuple[float, float]]
    vx: tuple[float, float]
    vy: tuple[float, float]
    bbox: Box
    visible_box: Box
    clip_box: Box | None
    clip_exact: bool
    clipped: bool
    alpha: float
    blend: str
    soft_mask_gstate: bool
    width: int
    height: int
    filters: tuple[str, ...]
    colorspace: str
    bpc: int
    image_mask: bool
    has_smask: bool
    has_mask: bool
    mask_is_color_key: bool
    has_decode: bool


@dataclass
class _VectorMark:
    box: Box
    subpaths: int
    filled: bool
    stroked: bool
    fill_area: float
    has_curve: bool
    has_diagonal: bool
    thin: bool
    alpha: float
    stroke_width: float
    bbox_area: float


def _identity_decode(operands: Sequence[object]) -> bool:
    vals = _floats(operands)
    if len(vals) == 2:
        return abs(vals[0]) < 1e-9 and abs(vals[1] - 1.0) < 1e-9
    if len(vals) == 6:
        return (
            all(abs(v) < 1e-9 for v in vals[0::2])
            and all(abs(v - 1.0) < 1e-9 for v in vals[1::2])
        )
    if len(vals) == 8:
        return all(
            abs(a) < 1e-9 and abs(b - 1.0) < 1e-9 for a, b in zip(vals[0::2], vals[1::2])
        )
    return False


def _normalize_filters(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, pikepdf.Array):
        return tuple(str(f).lstrip("/") for f in raw)
    return (str(raw).lstrip("/"),)


def _lookup_resources(resources: object, key: str) -> object | None:
    if resources is None:
        return None
    try:
        got = resources.get(key)
    except Exception:
        return None
    return got


def _resources_entry(resources: object, category: str, name: object) -> object | None:
    category_dict = _lookup_resources(resources, category)
    if category_dict is None:
        return None
    key = str(name)
    if not key.startswith("/"):
        key = "/" + key
    try:
        return category_dict.get(key)
    except Exception:
        pass
    try:
        return category_dict[key]
    except Exception:
        return None


def _page_resources(page: pikepdf.Page) -> object | None:
    node = page.obj
    for _ in range(32):
        try:
            res = node.get("/Resources")
        except Exception:
            res = None
        if res is not None:
            return res
        try:
            node = node.get("/Parent")
        except Exception:
            node = None
        if node is None:
            return None
    return None


def _view_point(ctm: Matrix, x: float, y: float, crop: Box, rotate: int) -> tuple[float, float]:
    return _to_view(_apply(ctm, x, y), crop, rotate)


def _directed_axis(vec: tuple[float, float], tol: float = 0.02) -> str | None:
    x, y = vec
    length = math.hypot(x, y)
    if length <= 1e-9:
        return None
    nx, ny = x / length, y / length
    if abs(ny) <= tol and nx > 0.5:
        return "R"
    if abs(ny) <= tol and nx < -0.5:
        return "L"
    if abs(nx) <= tol and ny > 0.5:
        return "D"
    if abs(nx) <= tol and ny < -0.5:
        return "U"
    return None


def _orientation_op(vx: tuple[float, float], vy: tuple[float, float]) -> tuple[str | None, bool]:
    """Return ``(PIL transpose name or None, axis_aligned?)`` for view vectors."""
    ex = _directed_axis(vx)
    ey = _directed_axis(vy)
    if ex is None or ey is None or ex == ey or {ex, ey} == {"R", "L"} or {ex, ey} == {"U", "D"}:
        return None, False
    return _ORIENTATION_OPS.get((ex, ey), None), True


def _stroke_scale(ctm: Matrix) -> float:
    a, b, c, d, _e, _f = ctm
    return max(math.hypot(a, b), math.hypot(c, d), 1e-6)


@dataclass
class _WalkResult:
    images: list[_ImageMark] = field(default_factory=list)
    vectors: list[_VectorMark] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    truncated_vectors: bool = False
    truncated_images: bool = False
    operators: int = 0


def _walk_content(
    container: object,
    state: _GState,
    resources: object | None,
    *,
    crop: Box,
    rotate: int,
    page_width: float,
    page_height: float,
    result: _WalkResult,
    depth: int,
) -> None:
    if depth > 8:
        if "form_recursion_depth_exceeded" not in result.warnings:
            result.warnings.append("form_recursion_depth_exceeded")
        return
    try:
        ops = pikepdf.parse_content_stream(container)
    except Exception as exc:
        msg = f"content_stream_error: {type(exc).__name__}"
        if msg not in result.warnings and len(result.warnings) < 20:
            result.warnings.append(msg)
        return

    stack: list[_GState] = []
    paths: list[tuple[bool, list[tuple[float, float]]]] = []  # (from_re, points in user space)
    pending_clip = False
    path_curve = False

    def view_pt(x: float, y: float) -> tuple[float, float]:
        return _view_point(state.ctm, x, y, crop, rotate)

    def collect_view_paths() -> tuple[list[list[tuple[float, float]]], Box | None]:
        view_paths: list[list[tuple[float, float]]] = []
        xs: list[float] = []
        ys: list[float] = []
        for _from_re, pts in paths:
            vp = [view_pt(x, y) for x, y in pts]
            view_paths.append(vp)
            xs.extend(p[0] for p in vp)
            ys.extend(p[1] for p in vp)
        if not xs:
            return view_paths, None
        return view_paths, (min(xs), min(ys), max(xs), max(ys))

    def apply_pending_clip() -> None:
        nonlocal pending_clip
        if not pending_clip:
            return
        pending_clip = False
        if not paths:
            return
        _vp, box = collect_view_paths()
        if box is None:
            return
        exact = False
        if len(paths) == 1 and paths[0][0]:
            # A single `re` is an axis-aligned rectangle in user space; its view image is an
            # exact rectangle when the transformed edges stay axis aligned.
            x0 = paths[0][1][0][0]
            y0 = paths[0][1][0][1]
            x1 = paths[0][1][1][0]
            y1 = paths[0][1][2][1]
            vx = view_pt(x1, y0)
            vy = view_pt(x0, y1)
            vo = view_pt(x0, y0)
            dx = (vx[0] - vo[0], vx[1] - vo[1])
            dy = (vy[0] - vo[0], vy[1] - vo[1])
            exact = (abs(dx[1]) <= 0.01 and abs(dy[0]) <= 0.01) or (
                abs(dx[0]) <= 0.01 and abs(dy[1]) <= 0.01
            )
        new_clip = box
        if state.clip is not None:
            inter = _box_intersect(state.clip, new_clip)
            new_clip = inter if inter is not None else (0.0, 0.0, 0.0, 0.0)
        state.clip = new_clip
        state.clip_exact = bool(state.clip_exact and exact)

    def polygon_area(points: Sequence[tuple[float, float]]) -> float:
        if len(points) < 3:
            return 0.0
        total = 0.0
        for (x0, y0), (x1, y1) in zip(points, list(points[1:]) + [points[0]]):
            total += x0 * y1 - x1 * y0
        return abs(total) / 2.0

    def flush(paint_fill: bool, paint_stroke: bool) -> None:
        nonlocal paths, path_curve
        apply_pending_clip()
        if (paint_fill or paint_stroke) and paths:
            view_paths, raw_box = collect_view_paths()
            if raw_box is not None:
                device_lw = max(0.0, state.line_width) * _stroke_scale(state.ctm)
                expand = device_lw / 2.0 if paint_stroke else 0.0
                box = (raw_box[0] - expand, raw_box[1] - expand, raw_box[2] + expand, raw_box[3] + expand)
                if state.clip is not None:
                    box = _box_intersect(box, state.clip) or (0.0, 0.0, 0.0, 0.0)
                box = _clamp_box(box, page_width, page_height)
                if box is not None:
                    fill_rgb = _rgb_from_color(state.fill_kind, state.fill_vals)
                    stroke_rgb = _rgb_from_color(state.stroke_kind, state.stroke_vals)
                    fill_visible = bool(
                        paint_fill
                        and state.fill_alpha > MIN_ALPHA
                        and _luminance(fill_rgb) <= WHITE_LUMINANCE
                    )
                    stroke_visible = bool(
                        paint_stroke
                        and state.stroke_alpha > MIN_ALPHA
                        and _luminance(stroke_rgb) <= WHITE_LUMINANCE
                    )
                    if fill_visible or stroke_visible:
                        has_diagonal = False
                        for vp in view_paths:
                            for (ax, ay), (bx, by) in zip(vp, vp[1:]):
                                if abs(bx - ax) > 0.75 and abs(by - ay) > 0.75:
                                    has_diagonal = True
                                    break
                            if has_diagonal:
                                break
                        fill_area = 0.0
                        if fill_visible:
                            # Approximate filled ink area (shoelace) clamped to the visible clip box.
                            for vp in view_paths:
                                fill_area += polygon_area(vp)
                        bbox_area = _box_area(box)
                        if fill_visible:
                            fill_area = min(fill_area, bbox_area)
                        alpha = max(
                            state.fill_alpha if fill_visible else 0.0,
                            state.stroke_alpha if stroke_visible else 0.0,
                        )
                        thin = (box[2] - box[0] <= 3.0) or (box[3] - box[1] <= 3.0)
                        if len(result.vectors) >= MAX_VECTOR_MARKS:
                            result.truncated_vectors = True
                        else:
                            result.vectors.append(
                                _VectorMark(
                                    box=box,
                                    subpaths=len(view_paths),
                                    filled=fill_visible,
                                    stroked=stroke_visible,
                                    fill_area=fill_area,
                                    has_curve=path_curve,
                                    has_diagonal=has_diagonal,
                                    thin=thin,
                                    alpha=alpha,
                                    stroke_width=device_lw if stroke_visible else 0.0,
                                    bbox_area=bbox_area,
                                )
                            )
        paths = []
        path_curve = False

    for operands, operator in ops:
        result.operators += 1
        op = str(operator)
        try:
            if op == "q":
                stack.append(replace(state))
            elif op == "Q":
                if stack:
                    restored = stack.pop()
                    state.ctm = restored.ctm
                    state.clip = restored.clip
                    state.clip_exact = restored.clip_exact
                    state.fill_alpha = restored.fill_alpha
                    state.stroke_alpha = restored.stroke_alpha
                    state.fill_kind = restored.fill_kind
                    state.fill_vals = restored.fill_vals
                    state.stroke_kind = restored.stroke_kind
                    state.stroke_vals = restored.stroke_vals
                    state.fill_space = restored.fill_space
                    state.stroke_space = restored.stroke_space
                    state.line_width = restored.line_width
                    state.blend = restored.blend
                    state.soft_mask_gstate = restored.soft_mask_gstate
            elif op == "cm" and len(operands) == 6:
                m = tuple(_num(v) for v in operands)
                state.ctm = _compose(m, state.ctm)  # type: ignore[arg-type]
            elif op == "w" and operands:
                state.line_width = _num(operands[0])
            elif op == "gs" and operands:
                gs = _resources_entry(resources, "/ExtGState", operands[0])
                if gs is not None:
                    if gs.get("/ca") is not None:
                        state.fill_alpha = max(0.0, min(1.0, _num(gs.get("/ca"))))
                    if gs.get("/CA") is not None:
                        state.stroke_alpha = max(0.0, min(1.0, _num(gs.get("/CA"))))
                    if gs.get("/LW") is not None:
                        state.line_width = _num(gs.get("/LW"))
                    bm = gs.get("/BM")
                    if bm is not None:
                        if isinstance(bm, pikepdf.Array):
                            state.blend = ",".join(str(v).lstrip("/") for v in bm)
                        else:
                            state.blend = str(bm).lstrip("/")
                    sm = gs.get("/SMask")
                    state.soft_mask_gstate = sm is not None and str(sm) != "/None"
            elif op == "g" and operands:
                state.fill_kind, state.fill_vals = "g", (_num(operands[0]),)
                state.fill_space = "DeviceGray"
            elif op == "G" and operands:
                state.stroke_kind, state.stroke_vals = "g", (_num(operands[0]),)
                state.stroke_space = "DeviceGray"
            elif op == "rg" and len(operands) == 3:
                state.fill_kind, state.fill_vals = "rgb", tuple(_num(v) for v in operands)
                state.fill_space = "DeviceRGB"
            elif op == "RG" and len(operands) == 3:
                state.stroke_kind, state.stroke_vals = "rgb", tuple(_num(v) for v in operands)
                state.stroke_space = "DeviceRGB"
            elif op == "k" and len(operands) == 4:
                state.fill_kind, state.fill_vals = "cmyk", tuple(_num(v) for v in operands)
                state.fill_space = "DeviceCMYK"
            elif op == "K" and len(operands) == 4:
                state.stroke_kind, state.stroke_vals = "cmyk", tuple(_num(v) for v in operands)
                state.stroke_space = "DeviceCMYK"
            elif op == "cs" and operands:
                state.fill_space = str(operands[0]).lstrip("/")
                state.fill_kind, state.fill_vals = "g", (0.0,)
            elif op == "CS" and operands:
                state.stroke_space = str(operands[0]).lstrip("/")
                state.stroke_kind, state.stroke_vals = "g", (0.0,)
            elif op in ("sc", "scn") and operands:
                vals = tuple(_floats(operands))
                if len(vals) == 3 or "RGB" in state.fill_space:
                    state.fill_kind, state.fill_vals = "rgb", vals[:3] if len(vals) >= 3 else (0.0, 0.0, 0.0)
                elif len(vals) == 4 or "CMYK" in state.fill_space:
                    state.fill_kind, state.fill_vals = "cmyk", vals[:4] if len(vals) >= 4 else (0.0, 0.0, 0.0, 0.0)
                elif len(vals) == 1:
                    state.fill_kind, state.fill_vals = "g", vals
            elif op in ("SC", "SCN") and operands:
                vals = tuple(_floats(operands))
                if len(vals) == 3 or "RGB" in state.stroke_space:
                    state.stroke_kind, state.stroke_vals = "rgb", vals[:3] if len(vals) >= 3 else (0.0, 0.0, 0.0)
                elif len(vals) == 4 or "CMYK" in state.stroke_space:
                    state.stroke_kind, state.stroke_vals = "cmyk", vals[:4] if len(vals) >= 4 else (0.0, 0.0, 0.0, 0.0)
                elif len(vals) == 1:
                    state.stroke_kind, state.stroke_vals = "g", vals
            elif op == "m" and len(operands) >= 2:
                paths.append((False, [(_num(operands[0]), _num(operands[1]))]))
            elif op == "l" and len(operands) >= 2:
                if not paths:
                    paths.append((False, []))
                paths[-1][1].append((_num(operands[0]), _num(operands[1])))
            elif op in ("c", "v", "y") and len(operands) >= 4:
                path_curve = True
                if not paths:
                    paths.append((False, []))
                nums = [_num(v) for v in operands]
                pts = paths[-1][1]
                if op == "c":
                    pts.extend([(nums[0], nums[1]), (nums[2], nums[3]), (nums[4], nums[5])])
                elif op == "v":
                    pts.extend([(nums[0], nums[1]), (nums[2], nums[3])])
                else:
                    pts.extend([(nums[0], nums[1]), (nums[2], nums[3])])
            elif op == "h":
                if paths and paths[-1][1] and paths[-1][1][0] != paths[-1][1][-1]:
                    paths[-1][1].append(paths[-1][1][0])
            elif op == "re" and len(operands) == 4:
                x, y, w, h = (_num(v) for v in operands)
                paths.append(
                    (
                        True,
                        [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
                    )
                )
            elif op in ("W", "W*"):
                pending_clip = True
            elif op in ("f", "F", "f*"):
                flush(True, False)
            elif op in ("S", "s"):
                flush(False, True)
            elif op in ("B", "B*", "b", "b*"):
                flush(True, True)
            elif op == "n":
                flush(False, False)
            elif op == "Do" and operands:
                xobj = _resources_entry(resources, "/XObject", operands[0])
                if xobj is None:
                    continue
                subtype = str(xobj.get("/Subtype", ""))
                if subtype == "/Image":
                    if len(result.images) >= MAX_IMAGE_MARKS:
                        result.truncated_images = True
                        continue
                    bl = view_pt(0.0, 0.0)
                    br = view_pt(1.0, 0.0)
                    tr = view_pt(1.0, 1.0)
                    tl = view_pt(0.0, 1.0)
                    xs = (bl[0], br[0], tr[0], tl[0])
                    ys = (bl[1], br[1], tr[1], tl[1])
                    bbox = (min(xs), min(ys), max(xs), max(ys))
                    clip_box: Box | None = state.clip
                    visible = _box_intersect(bbox, clip_box) if clip_box is not None else bbox
                    visible = _clamp_box(visible, page_width, page_height) if visible is not None else None
                    if visible is None:
                        continue
                    clipped = not _covers(visible, bbox)
                    if clip_box is not None and _covers(clip_box, bbox):
                        clipped = False
                    raw_filter = xobj.get("/Filter")
                    filters = _normalize_filters(raw_filter)
                    mask = xobj.get("/Mask")
                    mask_is_array = isinstance(mask, pikepdf.Array)
                    decode_raw = xobj.get("/Decode")
                    has_decode = decode_raw is not None and not _identity_decode(decode_raw)
                    image_mask_raw = xobj.get("/ImageMask")
                    image_mask = bool(image_mask_raw) and str(image_mask_raw).lower() not in ("/false", "false")
                    result.images.append(
                        _ImageMark(
                            kind="image_xobject",
                            obj=xobj,
                            quad=(bl, br, tr, tl),
                            vx=(br[0] - bl[0], br[1] - bl[1]),
                            vy=(tl[0] - bl[0], tl[1] - bl[1]),
                            bbox=bbox,
                            visible_box=visible,
                            clip_box=clip_box,
                            clip_exact=bool(state.clip_exact),
                            clipped=clipped,
                            alpha=state.fill_alpha,
                            blend=state.blend,
                            soft_mask_gstate=state.soft_mask_gstate,
                            width=int(_num(xobj.get("/Width", 0))),
                            height=int(_num(xobj.get("/Height", 0))),
                            filters=filters,
                            colorspace=str(xobj.get("/ColorSpace", "")),
                            bpc=int(_num(xobj.get("/BitsPerComponent", 0))),
                            image_mask=image_mask,
                            has_smask=xobj.get("/SMask") is not None,
                            has_mask=mask is not None,
                            mask_is_color_key=mask_is_array,
                            has_decode=has_decode,
                        )
                    )
                elif subtype == "/Form":
                    form_matrix_raw = xobj.get("/Matrix")
                    if form_matrix_raw is not None and len(form_matrix_raw) == 6:
                        form_m = tuple(_num(v) for v in form_matrix_raw)
                    else:
                        form_m = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
                    form_state = replace(state)
                    form_state.ctm = _compose(form_m, state.ctm)  # type: ignore[arg-type]
                    bbox_raw = xobj.get("/BBox")
                    if bbox_raw is not None and len(bbox_raw) == 4:
                        fx0, fy0, fx1, fy1 = (_num(v) for v in bbox_raw)
                        corners = [
                            _view_point(form_state.ctm, fx, fy, crop, rotate)
                            for fx, fy in ((fx0, fy0), (fx1, fy0), (fx1, fy1), (fx0, fy1))
                        ]
                        fxs = [p[0] for p in corners]
                        fys = [p[1] for p in corners]
                        fbox = (min(fxs), min(fys), max(fxs), max(fys))
                        axis_aligned = (
                            abs(corners[1][1] - corners[0][1]) <= 0.05
                            and abs(corners[3][0] - corners[0][0]) <= 0.05
                        ) or (
                            abs(corners[1][0] - corners[0][0]) <= 0.05
                            and abs(corners[3][1] - corners[0][1]) <= 0.05
                        )
                        if form_state.clip is not None:
                            inter = _box_intersect(form_state.clip, fbox)
                            form_state.clip = inter if inter is not None else (0.0, 0.0, 0.0, 0.0)
                        else:
                            form_state.clip = fbox
                        form_state.clip_exact = bool(form_state.clip_exact and axis_aligned)
                    form_resources = xobj.get("/Resources")
                    if form_resources is None:
                        form_resources = resources
                    _walk_content(
                        xobj,
                        form_state,
                        form_resources,
                        crop=crop,
                        rotate=rotate,
                        page_width=page_width,
                        page_height=page_height,
                        result=result,
                        depth=depth + 1,
                    )
            elif op == "INLINE IMAGE" and operands:
                ii = operands[0]
                if len(result.images) >= MAX_IMAGE_MARKS:
                    result.truncated_images = True
                    continue
                bl = view_pt(0.0, 0.0)
                br = view_pt(1.0, 0.0)
                tr = view_pt(1.0, 1.0)
                tl = view_pt(0.0, 1.0)
                xs = (bl[0], br[0], tr[0], tl[0])
                ys = (bl[1], br[1], tr[1], tl[1])
                bbox = (min(xs), min(ys), max(xs), max(ys))
                clip_box = state.clip
                visible = _box_intersect(bbox, clip_box) if clip_box is not None else bbox
                visible = _clamp_box(visible, page_width, page_height) if visible is not None else None
                if visible is None:
                    continue
                clipped = not _covers(visible, bbox)
                if clip_box is not None and _covers(clip_box, bbox):
                    clipped = False
                filters = _normalize_filters(getattr(ii, "filters", None))
                result.images.append(
                    _ImageMark(
                        kind="inline_image",
                        obj=ii,
                        quad=(bl, br, tr, tl),
                        vx=(br[0] - bl[0], br[1] - bl[1]),
                        vy=(tl[0] - bl[0], tl[1] - bl[1]),
                        bbox=bbox,
                        visible_box=visible,
                        clip_box=clip_box,
                        clip_exact=bool(state.clip_exact),
                        clipped=clipped,
                        alpha=state.fill_alpha,
                        blend=state.blend,
                        soft_mask_gstate=state.soft_mask_gstate,
                        width=int(getattr(ii, "width", 0) or 0),
                        height=int(getattr(ii, "height", 0) or 0),
                        filters=filters,
                        colorspace=str(getattr(ii, "colorspace", "")),
                        bpc=int(getattr(ii, "bits_per_component", 0) or 0),
                        image_mask=bool(getattr(ii, "image_mask", False)),
                        has_smask=False,
                        has_mask=False,
                        mask_is_color_key=False,
                        has_decode=False,
                    )
                )
        except Exception as exc:  # noqa: BLE001 - keep walking; record one warning per operator class
            msg = f"operator_{op}_error: {type(exc).__name__}"
            if msg not in result.warnings and len(result.warnings) < 20:
                result.warnings.append(msg)

    if paths:
        if "path_left_unpainted_at_end_of_stream" not in result.warnings:
            result.warnings.append("path_left_unpainted_at_end_of_stream")
    if stack:
        # Unbalanced q at end of stream: harmless, graphics state is local to this XObject/page.
        pass


# ----------------------------------------------------------------------------- clustering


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


def _cluster_primitives(
    images: Sequence[_ImageMark],
    vectors: Sequence[_VectorMark],
) -> list[tuple[list[int], list[int]]]:
    """Group image/vector primitives that belong to one visible figure."""
    n_img, n_vec = len(images), len(vectors)
    uf = _UnionFind(n_img + n_vec)

    # Images: merge overlapping / immediately adjacent tiles.
    ordered_imgs = sorted(range(n_img), key=lambda i: images[i].visible_box[0])
    for a_pos, i in enumerate(ordered_imgs):
        bi = images[i].visible_box
        for j in ordered_imgs[a_pos + 1 :]:
            bj = images[j].visible_box
            if bj[0] > bi[2] + IMAGE_CLUSTER_GAP_PT:
                break
            if _box_gap(bi, bj) <= IMAGE_CLUSTER_GAP_PT:
                uf.union(i, j)

    # Vectors: proximity clustering with an x-sorted sweep (avoids O(n^2) on large pages).
    ordered_vec = sorted(range(n_vec), key=lambda j: vectors[j].box[0])
    for a_pos, i in enumerate(ordered_vec):
        bi = vectors[i].box
        for j in ordered_vec[a_pos + 1 :]:
            bj = vectors[j].box
            if bj[0] > bi[2] + VECTOR_CLUSTER_GAP_PT:
                break
            if _box_gap(bi, bj) <= VECTOR_CLUSTER_GAP_PT:
                uf.union(n_img + i, n_img + j)

    # Vectors near/overlapping images (frames, backgrounds, overlay labels/shapes).
    for ii, img in enumerate(images):
        bi = img.visible_box
        for vj, vec in enumerate(vectors):
            bv = vec.box
            if bv[0] > bi[2] + IMAGE_VECTOR_GAP_PT:
                continue
            if bv[2] < bi[0] - IMAGE_VECTOR_GAP_PT:
                continue
            if bv[1] > bi[3] + IMAGE_VECTOR_GAP_PT or bv[3] < bi[1] - IMAGE_VECTOR_GAP_PT:
                continue
            if _box_gap(bi, bv) <= IMAGE_VECTOR_GAP_PT:
                uf.union(ii, n_img + vj)

    groups: dict[int, tuple[list[int], list[int]]] = {}
    for i in range(n_img):
        root = uf.find(i)
        groups.setdefault(root, ([], []))[0].append(i)
    for j in range(n_vec):
        root = uf.find(n_img + j)
        groups.setdefault(root, ([], []))[1].append(j)
    return list(groups.values())


# ----------------------------------------------------------------------------- image decode / render


def _decode_image_mark(img: _ImageMark) -> Image.Image | None:
    try:
        if img.kind == "inline_image":
            return img.obj.as_pil_image()  # type: ignore[attr-defined]
        return pikepdf.PdfImage(img.obj).as_pil_image()
    except Exception:
        return None


def _normalize_decoded_mode(pim: Image.Image) -> Image.Image:
    mode = pim.mode
    if mode in ("RGBA", "LA"):
        alpha = pim.getchannel("A")
        if alpha.getextrema() == (255, 255):
            if mode == "RGBA":
                return pim.convert("RGB")
            return pim.convert("L")
        return pim
    if mode == "P":
        if "transparency" in pim.info:
            return pim.convert("RGBA")
        return pim.convert("RGB")
    if mode in ("CMYK", "YCbCr", "LAB", "HSV"):
        return pim.convert("RGB")
    if mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        return pim.convert("RGB")
    return pim


def _apply_constant_alpha(pim: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.999:
        return pim
    if alpha <= MIN_ALPHA:
        alpha = MIN_ALPHA
    if pim.mode in ("RGBA", "LA"):
        band = "A" if pim.mode == "RGBA" else "A"
        a = pim.getchannel(band).point(lambda v: int(round(v * alpha)))
        out = pim.copy()
        out.putalpha(a)
        return out
    rgba = pim.convert("RGBA")
    a = Image.new("L", rgba.size, int(round(255 * alpha)))
    rgba.putalpha(a)
    return rgba


def _png_bytes(pim: Image.Image) -> bytes:
    buf = io.BytesIO()
    pim.save(buf, format="PNG")
    return buf.getvalue()


def _aspect_ok(box: Box, width: int, height: int) -> bool:
    bw, bh = box[2] - box[0], box[3] - box[1]
    if bw <= 0 or bh <= 0 or width <= 0 or height <= 0:
        return False
    ratio_box = bw / bh
    ratio_img = width / height
    return abs(ratio_box / ratio_img - 1.0) <= ASPECT_TOLERANCE


def _raw_jpeg_bytes(img: _ImageMark) -> bytes | None:
    try:
        if img.kind != "image_xobject":
            return None
        if img.filters != ("DCTDecode",):
            return None
        if img.bpc != 8:
            return None
        if img.colorspace not in ("/DeviceRGB", "/DeviceGray"):
            return None
        if img.image_mask or img.has_smask or img.has_mask or img.has_decode:
            return None
        if img.alpha < 0.999 or img.soft_mask_gstate or img.blend not in ("Normal", ""):
            return None
        if img.clipped:
            return None
        if not _aspect_ok(img.bbox, img.width, img.height):
            return None
        if _orientation_op(img.vx, img.vy) != (None, True):
            return None
        raw = bytes(img.obj.get_raw_stream_buffer())  # type: ignore[attr-defined]
        if len(raw) < 4 or raw[:3] != b"\xff\xd8\xff":
            return None
        return raw
    except Exception:
        return None


def _try_single_image_asset(
    img: _ImageMark,
    *,
    has_text_overlay: bool,
) -> tuple[bytes, str, int, int, str, str, str, dict] | None:
    """Return ``(data, ext, w, h, origin, preservation, reason, details)`` or None for render fallback."""
    details: dict = {
        "image_kind": img.kind,
        "filters": list(img.filters),
        "colorspace": img.colorspace,
        "bpc": img.bpc,
        "alpha": round(img.alpha, 4),
        "clipped": img.clipped,
        "has_smask": img.has_smask,
        "has_mask": img.has_mask,
        "soft_mask_gstate": img.soft_mask_gstate,
        "blend": img.blend,
        "text_overlay": has_text_overlay,
    }
    # 1. Original bytes path: standalone opaque upright DCT/JPEG with no overlays/clip/mask.
    raw = _raw_jpeg_bytes(img)
    if raw is not None and not has_text_overlay:
        details["preserved"] = "raw_stream_bytes"
        return raw, "jpg", img.width, img.height, "pdf_image_xobject:raw", "original_bytes", "dct_jpeg_preserved_original_bytes", details

    # 2. Lossless decode + geometric transforms (PNG).  SMask alpha and constant `ca` opacity
    # are represented losslessly as an alpha channel; masks/blends/overlays that cannot be
    # reproduced by a simple decode + transpose + exact rectangular crop go to region render.
    if has_text_overlay:
        details["fallback_reason"] = "visible_text_overlay_requires_complete_region_render"
        return None
    if img.image_mask or img.soft_mask_gstate or img.blend not in ("Normal", ""):
        details["fallback_reason"] = "mask_or_blend_requires_region_render"
        return None
    if img.has_mask:
        details["fallback_reason"] = "mask_requires_region_render"
        return None
    if img.has_decode:
        details["fallback_reason"] = "decode_array_requires_region_render"
        return None
    op, axis_aligned = _orientation_op(img.vx, img.vy)
    if not axis_aligned:
        details["fallback_reason"] = "rotated_or_skewed_transform_requires_region_render"
        return None
    pim = _decode_image_mark(img)
    if pim is None:
        details["fallback_reason"] = "image_decode_failed_requires_region_render"
        return None
    pim = _normalize_decoded_mode(pim)
    transpose = _TRANSPOSE_ENUM.get(op)
    if transpose is not None:
        try:
            pim = pim.transpose(transpose)
        except Exception:
            details["fallback_reason"] = "orientation_transform_failed_requires_region_render"
            return None
    # After orientation, the image should be upright in view space.
    if pim.width <= 0 or pim.height <= 0:
        return None
    if not _aspect_ok(img.bbox, pim.width, pim.height):
        details["fallback_reason"] = "non_uniform_placement_scale_requires_region_render"
        return None
    # Clip crop: only when the active clip is an exact axis-aligned rectangle.
    if img.clipped:
        if not img.clip_exact or img.clip_box is None:
            details["fallback_reason"] = "non_rectangular_clip_requires_region_render"
            return None
        visible = _box_intersect(img.bbox, img.clip_box)
        if visible is None:
            return None
        bw, bh = img.bbox[2] - img.bbox[0], img.bbox[3] - img.bbox[1]
        fx0 = max(0.0, (visible[0] - img.bbox[0]) / bw) if bw > 0 else 0.0
        fy0 = max(0.0, (visible[1] - img.bbox[1]) / bh) if bh > 0 else 0.0
        fx1 = min(1.0, (visible[2] - img.bbox[0]) / bw) if bw > 0 else 1.0
        fy1 = min(1.0, (visible[3] - img.bbox[1]) / bh) if bh > 0 else 1.0
        if fx1 - fx0 <= 1e-4 or fy1 - fy0 <= 1e-4:
            return None
        box_px = (
            int(math.floor(fx0 * pim.width + 1e-6)),
            int(math.floor(fy0 * pim.height + 1e-6)),
            int(math.ceil(fx1 * pim.width - 1e-6)),
            int(math.ceil(fy1 * pim.height - 1e-6)),
        )
        box_px = (
            max(0, min(pim.width - 1, box_px[0])),
            max(0, min(pim.height - 1, box_px[1])),
            max(1, min(pim.width, box_px[2])),
            max(1, min(pim.height, box_px[3])),
        )
        if box_px[2] > box_px[0] and box_px[3] > box_px[1]:
            pim = pim.crop(box_px)
            details["clip_cropped_px"] = list(box_px)
    if img.alpha < 0.999:
        pim = _apply_constant_alpha(pim, img.alpha)
        details["constant_alpha_applied"] = round(img.alpha, 4)
    details["orientation"] = op or "identity"
    data = _png_bytes(pim)
    origin = "pdf_inline_image:png" if img.kind == "inline_image" else "pdf_image_xobject:png"
    return data, "png", pim.width, pim.height, origin, "lossless_png", "decoded_lossless_png", details


def _render_region_png(
    page_image: Image.Image,
    box_pt: Box,
    width_pt: float,
    height_pt: float,
) -> tuple[bytes, int, int] | None:
    w, h = page_image.size
    x0, y0, x1, y1 = _pt_to_px_box(box_pt, (w, h), width_pt, height_pt)
    crop = page_image.crop((x0, y0, x1, y1))
    if crop.mode not in ("RGB", "L"):
        crop = crop.convert("RGB")
    return _png_bytes(crop), crop.width, crop.height


# ----------------------------------------------------------------------------- extraction API


def extract_digital_figures_from_page(
    page: pikepdf.Page,
    *,
    page_image: Image.Image,
    chars: Sequence[_Char] | None = None,
    table_boxes: Sequence[Box] = (),
    layout_frame_boxes: Sequence[Box] = (),
    page_index: int = 0,
) -> PageFigureExtraction:
    """Extract digital figures from an open pikepdf page using ``page_image`` for rendering."""
    width_pt, height_pt, rotate, crop = _page_geometry(page)
    diagnostics: dict[str, object] = {
        "skipped": {},
        "warnings": [],
    }

    def skip(reason: str) -> None:
        skipped = diagnostics["skipped"]
        assert isinstance(skipped, dict)
        skipped[reason] = int(skipped.get(reason, 0)) + 1

    if rotate % 360 != 0:
        diagnostics["skipped_page"] = f"unsupported_page_rotation_{rotate}"
        return PageFigureExtraction(page_index, width_pt, height_pt, [], diagnostics)
    if page_image.width <= 0 or page_image.height <= 0 or width_pt <= 0 or height_pt <= 0:
        diagnostics["skipped_page"] = "degenerate_page_size"
        return PageFigureExtraction(page_index, width_pt, height_pt, [], diagnostics)

    page_rect: Box = (0.0, 0.0, width_pt, height_pt)
    result = _WalkResult()
    state = _GState(clip=page_rect, clip_exact=True)
    resources = _page_resources(page)
    _walk_content(
        page,
        state,
        resources,
        crop=crop,
        rotate=rotate,
        page_width=width_pt,
        page_height=height_pt,
        result=result,
        depth=0,
    )
    diagnostics["operators"] = result.operators
    diagnostics["image_placements"] = len(result.images)
    diagnostics["vector_marks"] = len(result.vectors)
    diagnostics["warnings"] = list(result.warnings)
    if result.truncated_vectors:
        diagnostics["truncated_vectors"] = True
    if result.truncated_images:
        diagnostics["truncated_images"] = True

    page_area = width_pt * height_pt
    table_list = [b for b in table_boxes if _box_area(b) > 0]
    frame_list = [b for b in layout_frame_boxes if _box_area(b) > 0]

    # --- filter images that are noise, backdrops or part of tables
    images: list[_ImageMark] = []
    for img in result.images:
        w, h = img.visible_box[2] - img.visible_box[0], img.visible_box[3] - img.visible_box[1]
        if w < MIN_IMAGE_SIDE_PT or h < MIN_IMAGE_SIDE_PT or w * h < MIN_IMAGE_AREA_PT2:
            skip("tiny_image")
            continue
        if page_area > 0 and _box_area(img.visible_box) / page_area >= BACKDROP_AREA_FRACTION:
            skip("backdrop_image")
            continue
        if any(_overlap_fraction(img.visible_box, tb) >= 0.5 or _contains_center(tb, img.visible_box) for tb in table_list):
            skip("image_inside_table")
            continue
        images.append(img)

    # --- filter vector marks that are invisible/inside tables or pages dominated by glyph outlines
    vectors: list[_VectorMark] = []
    for vec in result.vectors:
        if any(_overlap_fraction(vec.box, tb) >= 0.5 or _contains_center(tb, vec.box) for tb in table_list):
            skip("vector_inside_table")
            continue
        vectors.append(vec)

    if vectors:
        small = sum(1 for v in vectors if v.bbox_area <= OUTLINED_TEXT_SMALL_AREA)
        dense_small = len(vectors) >= 800 and small / len(vectors) >= OUTLINED_TEXT_MARK_RATIO
        if dense_small:
            diagnostics["vector_extraction"] = "skipped_dense_small_paths_likely_outlined_text"
            vectors = []

    if not images and not vectors:
        diagnostics["figures"] = 0
        return PageFigureExtraction(page_index, width_pt, height_pt, [], diagnostics)

    char_list = list(chars) if chars is not None else []

    def text_overlay(box: Box) -> bool:
        for ch in char_list:
            if ch.ch.isspace():
                continue
            if box[0] <= ch.cx <= box[2] and box[1] <= ch.cy <= box[3]:
                return True
        return False

    figures: list[DigitalFigure] = []

    def emit_render(
        box_pt: Box,
        *,
        kind: str,
        origin: str,
        reason: str,
        details: dict,
        pad: float = 0.0,
    ) -> None:
        if pad > 0:
            box_pt = (box_pt[0] - pad, box_pt[1] - pad, box_pt[2] + pad, box_pt[3] + pad)
        clamped = _clamp_box(box_pt, width_pt, height_pt)
        if clamped is None:
            skip("degenerate_region")
            return
        if page_area > 0 and _box_area(clamped) / page_area >= BACKDROP_AREA_FRACTION:
            skip("backdrop_region")
            return
        rendered = _render_region_png(page_image, clamped, width_pt, height_pt)
        if rendered is None:
            skip("region_render_failed")
            return
        data, w_px, h_px = rendered
        box_px = _pt_to_px_box(clamped, page_image.size, width_pt, height_pt)
        figures.append(
            DigitalFigure(
                kind=kind,
                box_pt=clamped,
                box_px=box_px,
                data=data,
                ext="png",
                width_px=w_px,
                height_px=h_px,
                origin=origin,
                preservation="rendered_region",
                reason=reason,
                details=details,
            )
        )

    clusters = _cluster_primitives(images, vectors)
    for img_ids, vec_ids in clusters:
        cluster_images = [images[i] for i in img_ids]
        cluster_vectors = [vectors[j] for j in vec_ids]
        boxes: list[Box] = [im.visible_box for im in cluster_images] + [v.box for v in cluster_vectors]
        if not boxes:
            continue
        union = boxes[0]
        for b in boxes[1:]:
            union = _box_union(union, b)
        union_clamped = _clamp_box(union, width_pt, height_pt)
        if union_clamped is None:
            skip("degenerate_region")
            continue

        if not cluster_images:
            # Standalone vector cluster: accept complete infographic/shape groups only, never
            # fragment and never turn bare rules/layout frames/outlined text into figures.
            w = union_clamped[2] - union_clamped[0]
            h = union_clamped[3] - union_clamped[1]
            if w < MIN_VECTOR_SIDE_PT or h < MIN_VECTOR_SIDE_PT or w * h < MIN_VECTOR_AREA_PT2:
                skip("tiny_vector_cluster")
                continue
            if w >= PAGE_BORDER_FRACTION * width_pt and h >= PAGE_BORDER_FRACTION * height_pt:
                skip("page_border_vector")
                continue
            if all(v.thin for v in cluster_vectors):
                skip("rules_only_vector_cluster")
                continue
            if page_area > 0 and _box_area(union_clamped) / page_area >= BACKDROP_AREA_FRACTION:
                skip("backdrop_vector_region")
                continue
            # Thin decorative header/footer bands (including double rules) or tiny page-number icons.
            in_header_or_footer = union_clamped[3] <= 0.14 * height_pt or union_clamped[1] >= 0.89 * height_pt
            if in_header_or_footer and w <= 0.08 * width_pt and h <= 0.08 * height_pt:
                skip("page_chrome_icon")
                continue
            if (
                in_header_or_footer
                and all(not v.has_curve and not v.has_diagonal for v in cluster_vectors)
                and w >= 0.55 * width_pt
                and h <= 0.085 * height_pt
            ):
                skip("page_band_or_rule")
                continue
            if len(cluster_vectors) == 1:
                v = cluster_vectors[0]
                if not v.filled and not v.has_curve:
                    skip("single_stroke_outline")
                    continue
                if (
                    not v.has_curve
                    and not v.has_diagonal
                    and not v.stroked
                    and (w >= 0.8 * width_pt or h >= 0.8 * height_pt)
                    and min(w, h) <= 0.12 * min(width_pt, height_pt)
                ):
                    skip("page_band_or_rule")
                    continue
            if any(_box_iou(union_clamped, fb) >= 0.85 for fb in frame_list):
                skip("layout_frame_vector")
                continue
            small_count = sum(1 for v in cluster_vectors if v.bbox_area <= OUTLINED_TEXT_SMALL_AREA)
            if (
                len(cluster_vectors) >= OUTLINED_TEXT_MIN_MARKS
                and small_count / max(1, len(cluster_vectors)) >= OUTLINED_TEXT_MARK_RATIO
            ):
                skip("outlined_text_like_vector_cluster")
                continue
            emit_render(
                union_clamped,
                kind="vector_graphic",
                origin="pdf_vector_figure:render",
                reason="vector_graphic_rendered_complete_region",
                details={
                    "vector_marks": len(cluster_vectors),
                    "has_fill": any(v.filled for v in cluster_vectors),
                    "has_curve": any(v.has_curve for v in cluster_vectors),
                    "has_diagonal": any(v.has_diagonal for v in cluster_vectors),
                },
                pad=RENDER_PAD_PT,
            )
            continue

        if len(cluster_images) == 1 and not cluster_vectors:
            img = cluster_images[0]
            im_w = img.visible_box[2] - img.visible_box[0]
            im_h = img.visible_box[3] - img.visible_box[1]
            in_chrome_margin = img.visible_box[3] <= 0.11 * height_pt or img.visible_box[1] >= 0.89 * height_pt
            if in_chrome_margin and im_w <= 0.08 * width_pt and im_h <= 0.08 * height_pt:
                skip("page_chrome_icon")
                continue
            overlay = text_overlay(img.visible_box)
            single = _try_single_image_asset(img, has_text_overlay=overlay)
            if single is not None:
                data, ext, w_px, h_px, origin, preservation, reason, details = single
                box_px = _pt_to_px_box(img.visible_box, page_image.size, width_pt, height_pt)
                figures.append(
                    DigitalFigure(
                        kind="raster_image",
                        box_pt=img.visible_box,
                        box_px=box_px,
                        data=data,
                        ext=ext,
                        width_px=w_px,
                        height_px=h_px,
                        origin=origin,
                        preservation=preservation,
                        reason=reason,
                        details=details,
                    )
                )
                continue
            # Render fallback for this single image (clipped/rotated/overlay/mask/etc).
            reason = _image_fallback_reason(img, overlay)
            fallback_details = {
                "images": 1,
                "vector_marks": 0,
                "text_overlay": overlay,
                "image_kind": img.kind,
                "filters": list(img.filters),
                "has_smask": img.has_smask,
                "clipped": img.clipped,
                "fallback_reason": reason,
            }
            emit_render(
                img.visible_box,
                kind="raster_image",
                origin="pdf_figure_region:render",
                reason=reason,
                details=fallback_details,
            )
            continue

        # Composite: multiple images and/or images with merged vector frame/overlay/shapes.
        overlay = text_overlay(union_clamped)
        reason = "merged_multiple_images" if len(cluster_images) > 1 and not cluster_vectors else "merged_with_vector_frame_or_overlay"
        if overlay:
            reason = "composite_with_text_overlay"
        emit_render(
            union_clamped,
            kind="composite_figure",
            origin="pdf_figure_region:render",
            reason=reason,
            details={
                "images": len(cluster_images),
                "vector_marks": len(cluster_vectors),
                "text_overlay": overlay,
                "image_kinds": sorted({im.kind for im in cluster_images}),
            },
            pad=RENDER_PAD_PT if cluster_vectors else 0.0,
        )

    figures.sort(key=lambda f: (f.box_pt[1], f.box_pt[0]))
    diagnostics["figures"] = len(figures)
    diagnostics["figures_detail"] = [
        {
            "box_pt": [round(v, 3) for v in f.box_pt],
            "origin": f.origin,
            "preservation": f.preservation,
            "reason": f.reason,
            "ext": f.ext,
        }
        for f in figures
    ]
    return PageFigureExtraction(page_index, width_pt, height_pt, figures, diagnostics)


def _image_fallback_reason(img: _ImageMark, has_text_overlay: bool) -> str:
    if has_text_overlay:
        return "visible_text_overlay_requires_complete_region_render"
    if img.clipped:
        return "clipped_or_composited_image_requires_complete_region_render"
    if img.image_mask or img.soft_mask_gstate or img.has_mask:
        return "mask_requires_complete_region_render"
    if img.blend not in ("Normal", ""):
        return "blend_mode_requires_complete_region_render"
    if img.has_decode:
        return "decode_array_requires_complete_region_render"
    _op, axis_aligned = _orientation_op(img.vx, img.vy)
    if not axis_aligned:
        return "rotated_or_skewed_image_requires_complete_region_render"
    return "non_uniform_or_undecodable_image_requires_complete_region_render"


def _default_render_scale(width_pt: float, height_pt: float) -> float:
    return min(_DEFAULT_DPI / 72.0, _DEFAULT_SCALE_MAX_SIDE / max(width_pt, height_pt))


def extract_digital_figures(
    pdf_path: str | Path,
    page_index: int = 0,
    *,
    page_image: Image.Image | None = None,
    chars: Sequence[_Char] | None = None,
    table_boxes: Sequence[Box] | None = None,
    layout_frame_boxes: Sequence[Box] | None = None,
) -> PageFigureExtraction:
    """Extract digital figures from one page of a digital PDF (A35).

    ``page_image`` should be the already-rendered page image (RGB or L) to guarantee exact
    region crops; when omitted the page is rendered with PDFium at the source pipeline scale.
    ``table_boxes``/``layout_frame_boxes`` are point-space boxes from ``digital_tables``; when
    ``table_boxes`` is None the table extractor is invoked so standalone callers get the same
    table exclusion as the pipeline.
    """
    path = Path(pdf_path)
    with pikepdf.Pdf.open(path) as pdf:
        if not (0 <= page_index < len(pdf.pages)):
            raise IndexError(f"page_index {page_index} out of range for {path.name}")
        page = pdf.pages[page_index]
        width_pt, height_pt, rotate, crop = _page_geometry(page)
        if rotate % 360 != 0:
            return PageFigureExtraction(
                page_index,
                width_pt,
                height_pt,
                [],
                {"skipped": {}, "skipped_page": f"unsupported_page_rotation_{rotate}"},
            )
        if page_image is None:
            pdfium_doc = pdfium.PdfDocument(str(path))
            try:
                pdfium_page = pdfium_doc[page_index]
                scale = _default_render_scale(width_pt, height_pt)
                rendered = pdfium_page.render(scale=scale)
                try:
                    page_image = rendered.to_pil().convert("RGB")
                finally:
                    close = getattr(rendered, "close", None)
                    if close is not None:
                        close()
            finally:
                pdfium_doc.close()
        if chars is None:
            pdfium_doc = pdfium.PdfDocument(str(path))
            try:
                pdfium_page = pdfium_doc[page_index]
                chars = view_chars(pdfium_page, crop, height_pt)
            finally:
                pdfium_doc.close()
        if table_boxes is None or layout_frame_boxes is None:
            from .digital_tables import extract_digital_tables_from_page

            table_chars = list(chars) if chars is not None else []
            try:
                t_ext = extract_digital_tables_from_page(page, table_chars)
                if table_boxes is None:
                    table_boxes = [t.bbox for t in t_ext.tables]
                if layout_frame_boxes is None:
                    layout_frame_boxes = [t.bbox for t in t_ext.layout_frames]
            except Exception:
                table_boxes = table_boxes or ()
                layout_frame_boxes = layout_frame_boxes or ()
        return extract_digital_figures_from_page(
            page,
            page_image=page_image,
            chars=chars,
            table_boxes=table_boxes or (),
            layout_frame_boxes=layout_frame_boxes or (),
            page_index=page_index,
        )
