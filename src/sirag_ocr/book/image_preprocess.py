"""Standalone image loading and real-world preprocessing for SIRAG Arabic OCR (S1).

Handles phone photos, screenshots, dark-mode captures, skewed scans, shadowed pages,
and modern formats (HEIC/HEIF/AVIF via optional ``pillow-heif``) cleanly on CPU before
layout and line detection.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from ..ocr import flatten_alpha, to_luma_image

log = logging.getLogger(__name__)

_HEIF_REGISTERED = False


def _ensure_heif_registered() -> None:
    """Register pillow-heif plugin once if installed (optional dependency for HEIC/AVIF)."""
    global _HEIF_REGISTERED
    if _HEIF_REGISTERED:
        return
    _HEIF_REGISTERED = True
    try:
        import pillow_heif  # type: ignore[import-not-found]

        pillow_heif.register_heif_opener()
    except Exception:
        pass


def open_image_safe(path: str | Path) -> tuple[Image.Image, dict[str, Any]]:
    """Open a standalone image, apply EXIF orientation, and flatten alpha onto white."""
    p = Path(path)
    if p.suffix.lower() in (".heic", ".heif", ".avif"):
        _ensure_heif_registered()
    meta: dict[str, Any] = {"exif_transposed": False}
    with Image.open(p) as raw:
        raw_exif = raw.getexif()
        orientation = raw_exif.get(274, 1) if raw_exif else 1
        if orientation != 1:
            img = ImageOps.exif_transpose(raw)
            meta["exif_transposed"] = True
            meta["exif_orientation"] = int(orientation)
        else:
            img = raw
        if "A" in img.getbands() or img.mode == "P":
            img = flatten_alpha(img).copy()
        else:
            img = img.copy()
    return img, meta


def looks_like_single_line(image_or_path: str | Path | Image.Image) -> bool:
    """Heuristic distinguishing a cropped single text line from a full page / screenshot / photo."""
    if isinstance(image_or_path, Image.Image):
        w, h = image_or_path.size
    else:
        p = Path(image_or_path)
        if p.suffix.lower() in (".heic", ".heif", ".avif"):
            _ensure_heif_registered()
        try:
            with Image.open(p) as raw:
                raw_exif = raw.getexif()
                orientation = raw_exif.get(274, 1) if raw_exif else 1
                w, h = raw.size
                if orientation in (5, 6, 7, 8):
                    w, h = h, w
        except Exception:
            return True
    if h <= 0 or w <= 0:
        return True
    # Single-line OCR crops are short strips (typically 24..140 px tall, wide aspect ratio).
    if h <= 140 and (w / h) >= 3.0:
        return True
    if h <= 96 and w <= 420:
        return True
    return False


def _detect_dark_mode(gray: np.ndarray) -> bool:
    """True when an image has light text on a dark background (e.g. dark-mode screenshot)."""
    h, w = gray.shape[:2]
    if h < 16 or w < 16:
        return False
    bw = max(2, min(16, w // 12))
    bh = max(2, min(16, h // 12))
    border = np.concatenate(
        [
            gray[:bh, :].ravel(),
            gray[-bh:, :].ravel(),
            gray[:, :bw].ravel(),
            gray[:, -bw:].ravel(),
        ]
    )
    med_border = float(np.median(border))
    med_all = float(np.median(gray))
    p05, p95 = float(np.percentile(gray, 5)), float(np.percentile(gray, 95))
    return med_border < 105.0 and med_all < 115.0 and (p95 - med_all) >= 55.0 and (med_all - p05) <= 45.0


def _estimate_skew_angle(gray: np.ndarray, max_deg: float = 12.0) -> float:
    """Estimate small tilt angle (degrees, CCW positive) via horizontal projection variance."""
    h, w = gray.shape[:2]
    if min(h, w) < 120:
        return 0.0
    scale = min(1.0, 900.0 / max(h, w))
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    # Use adaptive threshold so uneven lighting doesn't bias skew estimation.
    bw = cv2.adaptiveThreshold(small, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12)
    ink_ratio = float((bw > 0).mean())
    if ink_ratio < 0.008 or ink_ratio > 0.45:
        return 0.0

    sh, sw = bw.shape
    cx, cy = sw / 2.0, sh / 2.0

    def _score(deg: float) -> float:
        if deg == 0.0:
            rot = bw
        else:
            mat = cv2.getRotationMatrix2D((cx, cy), deg, 1.0)
            rot = cv2.warpAffine(bw, mat, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1, dtype=np.float64)
        return float(np.var(proj))

    base = _score(0.0)
    if base <= 0.0:
        return 0.0
    best_deg = 0.0
    best_val = base
    for deg in np.arange(-max_deg, max_deg + 0.01, 1.0):
        val = _score(float(deg))
        if val > best_val:
            best_val = val
            best_deg = float(deg)
    if abs(best_deg) < 0.5:
        return 0.0
    # Fine refinement around best coarse angle.
    for deg in np.arange(best_deg - 0.8, best_deg + 0.81, 0.2):
        val = _score(float(deg))
        if val > best_val:
            best_val = val
            best_deg = float(deg)
    # Require clear improvement so upright pages are never perturbed.
    if best_val < base * 1.18 or abs(best_deg) < 0.6:
        return 0.0
    return round(best_deg, 2)


def _rotate_white_bg(img: Image.Image, angle_deg: float) -> Image.Image:
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    nw = int(round(h * sin + w * cos))
    nh = int(round(h * cos + w * sin))
    mat[0, 2] += nw / 2.0 - w / 2.0
    mat[1, 2] += nh / 2.0 - h / 2.0
    fill = (255, 255, 255) if arr.ndim == 3 else 255
    rotated = cv2.warpAffine(arr, mat, (nw, nh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return Image.fromarray(rotated, mode=img.mode)


def _normalize_uneven_lighting(img: Image.Image) -> tuple[Image.Image, bool]:
    """Flatten camera shadows / uneven illumination while preserving clean digital screenshots."""
    arr = np.asarray(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    h, w = gray.shape[:2]
    if min(h, w) < 160:
        return img, False
    # Measure 90th-percentile paper brightness across 4 quadrants.
    mh, mw = h // 2, w // 2
    quads = [gray[:mh, :mw], gray[:mh, mw:], gray[mh:, :mw], gray[mh:, mw:]]
    q90 = [float(np.percentile(q, 90)) for q in quads]
    spread = max(q90) - min(q90)
    # Only engage on genuinely uneven / shadowed photos (digital scans have spread < 15 and min >= 220).
    if spread < 28.0 and min(q90) >= 180.0:
        return img, False
    # Skip photographic / heavily colored posters where most pixels are saturated artwork.
    if arr.ndim == 3:
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        if float((hsv[:, :, 1] > 70).mean()) > 0.35:
            return img, False
    k = max(31, (min(h, w) // 16) | 1)
    if arr.ndim == 3:
        out_ch = []
        for c in range(3):
            ch = arr[:, :, c].astype(np.float32)
            bg = cv2.GaussianBlur(ch, (k, k), 0)
            norm = np.clip((ch / np.maximum(bg, 1.0)) * 245.0, 0, 255).astype(np.uint8)
            out_ch.append(norm)
        return Image.fromarray(np.stack(out_ch, axis=2), mode="RGB"), True
    ch = arr.astype(np.float32)
    bg = cv2.GaussianBlur(ch, (k, k), 0)
    norm = np.clip((ch / np.maximum(bg, 1.0)) * 245.0, 0, 255).astype(np.uint8)
    return Image.fromarray(norm, mode="L"), True


def _order_quad_points(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as (top-left, top-right, bottom-right, bottom-left)."""
    rect = np.zeros((4, 2), dtype=np.float32)
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1).ravel()
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def rectify_document_perspective(img: Image.Image) -> tuple[Image.Image, bool]:
    """Detect a bright document page photographed on a darker desk background and rectify 4-point perspective."""
    arr = np.asarray(img)
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    h, w = gray.shape[:2]
    if min(h, w) < 240:
        return img, False

    # If borders are already bright paper (clean scan / screenshot), skip perspective warp!
    bw, bh = max(4, w // 24), max(4, h // 24)
    border_med = float(
        np.median(
            np.concatenate([gray[:bh, :].ravel(), gray[-bh:, :].ravel(), gray[:, :bw].ravel(), gray[:, -bw:].ravel()])
        )
    )
    center_med = float(np.median(gray[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4]))
    if center_med - border_med < 28.0:
        return img, False

    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img, False

    largest = max(contours, key=cv2.contourArea)
    area_frac = cv2.contourArea(largest) / float(w * h)
    if not (0.28 <= area_frac <= 0.94):
        return img, False

    peri = cv2.arcLength(largest, True)
    approx = cv2.approxPolyDP(largest, 0.025 * peri, True)
    if len(approx) != 4 or not cv2.isContourConvex(approx):
        return img, False

    quad = _order_quad_points(approx.reshape(4, 2).astype(np.float32))
    w_top = float(np.linalg.norm(quad[1] - quad[0]))
    w_bot = float(np.linalg.norm(quad[2] - quad[3]))
    h_left = float(np.linalg.norm(quad[3] - quad[0]))
    h_right = float(np.linalg.norm(quad[2] - quad[1]))
    dst_w = int(round(max(w_top, w_bot)))
    dst_h = int(round(max(h_left, h_right)))
    if dst_w < 160 or dst_h < 160:
        return img, False

    dst = np.array([[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(quad, dst)
    warped = cv2.warpPerspective(arr, M, (dst_w, dst_h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(warped, mode=img.mode), True


def dewarp_curved_book_page(img: Image.Image, *, dewarp_onnx_path: str | Path | None = None) -> tuple[Image.Image, bool]:
    """Flatten curved text baselines from open-book spine photos (via optional UVDoc ONNX or 2D baseline mesh)."""
    arr = np.asarray(img)
    h, w = arr.shape[:2]
    if min(h, w) < 220:
        return img, False

    # Optional UVDoc ONNX grid unwarper hook when book/dewarp.onnx is installed
    if dewarp_onnx_path is not None and Path(dewarp_onnx_path).is_file():
        try:
            from .._onnx import session as ort_session

            sess = ort_session(dewarp_onnx_path)
            inp = sess.get_inputs()[0]
            rgb = arr if arr.ndim == 3 else np.repeat(arr[:, :, None], 3, axis=2)
            ih = int(inp.shape[2]) if isinstance(inp.shape[2], int) else 488
            iw = int(inp.shape[3]) if isinstance(inp.shape[3], int) else 488
            small = (cv2.resize(rgb, (iw, ih)).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            grid = sess.run(None, {inp.name: small})[0][0]  # [2, gh, gw] or [gh, gw, 2] in [-1, 1]
            if grid.shape[0] == 2:
                grid = grid.transpose(1, 2, 0)
            mx = cv2.resize(((grid[:, :, 0] + 1.0) * 0.5 * (w - 1)).astype(np.float32), (w, h))
            my = cv2.resize(((grid[:, :, 1] + 1.0) * 0.5 * (h - 1)).astype(np.float32), (w, h))
            fill = (255, 255, 255) if arr.ndim == 3 else 255
            unwarped = cv2.remap(arr, mx, my, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
            return Image.fromarray(unwarped, mode=img.mode), True
        except Exception:
            pass

    # Built-in 2D text-baseline polynomial mesh unwarper for curved open-book camera photos
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY) if arr.ndim == 3 else arr
    paper = float(np.percentile(gray, 88))
    ink = (gray < max(85.0, paper - 42.0)).astype(np.uint8) * 255

    # Connect words along curved lines horizontally (allowing slight vertical slope) without merging lines
    kw = max(29, w // 16)
    bridged = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kw, 7)))
    num_lbl, lbl_img, stats, _ = cv2.connectedComponentsWithStats(bridged, connectivity=8)

    n_slices = 11
    xs_norm = np.linspace(-1.0, 1.0, n_slices, dtype=np.float64)
    slice_edges = np.linspace(int(0.08 * w), int(0.92 * w), n_slices + 1, dtype=int)
    quad_coeffs: list[np.ndarray] = []

    for lbl in range(1, num_lbl):
        bx, by, bw, bh, area_px = (int(stats[lbl, k]) for k in range(5))
        # Select long horizontal text lines spanning >= 42% of page width
        if bw < int(0.42 * w) or bh < 6 or bh > max(64, h // 10) or area_px < bw * 2:
            continue
        pts_x: list[float] = []
        pts_y: list[float] = []
        for s_idx in range(n_slices):
            sx0, sx1 = slice_edges[s_idx], slice_edges[s_idx + 1]
            if sx1 <= bx or sx0 >= bx + bw:
                continue
            sub = lbl_img[by : by + bh, sx0:sx1] == lbl
            ys_local = np.where(sub)[0]
            if ys_local.size >= 8:
                pts_x.append(float(xs_norm[s_idx]))
                pts_y.append(float(by + np.median(ys_local)))
        if len(pts_x) >= 6:
            # Fit quadratic curve y(x) = a*x^2 + b*x + c; subtract c so we measure pure curvature + tilt
            poly = np.polyfit(np.array(pts_x), np.array(pts_y), deg=2)
            # Curvature amplitude across [-1, 1] is |a|
            if 4.0 <= abs(poly[0]) <= 0.12 * h:
                quad_coeffs.append(np.array([poly[0], poly[1]], dtype=np.float64))

    # Require >= 3 text lines agreeing on consistent spine curvature direction
    if len(quad_coeffs) < 3:
        return img, False
    a_vals = np.array([c[0] for c in quad_coeffs])
    med_a = float(np.median(a_vals))
    same_sign = float(np.mean(np.sign(a_vals) == np.sign(med_a)))
    if abs(med_a) < 4.5 or same_sign < 0.72:
        return img, False
    med_b = float(np.median([c[1] for c in quad_coeffs]))

    # Build smooth 2D inverse sampling grid: for output (x, y), sample at y_src = y + a*x_norm^2 + b*x_norm - mean_shift
    x_coords = np.arange(w, dtype=np.float32)
    y_coords = np.arange(h, dtype=np.float32)
    xn = ((x_coords - 0.08 * w) / max(1.0, 0.84 * w)) * 2.0 - 1.0
    xn = np.clip(xn, -1.15, 1.15)
    dy = (med_a * (xn**2) + med_b * xn - med_a / 3.0).astype(np.float32)
    map_x = np.broadcast_to(x_coords[None, :], (h, w)).copy()
    map_y = (y_coords[:, None] + dy[None, :]).astype(np.float32)
    fill = (255, 255, 255) if arr.ndim == 3 else 255
    unwarped = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=fill)
    return Image.fromarray(unwarped, mode=img.mode), True


def preprocess_standalone_image(
    image: Image.Image,
    *,
    deskew: bool = True,
    upscale: bool = True,
    handle_dark_mode: bool = True,
    normalize_lighting: bool = True,
    rectify_perspective: bool = True,
    dewarp: bool = True,
    dewarp_onnx_path: str | Path | None = None,
    max_side: int = 2200,
) -> tuple[Image.Image, dict[str, Any]]:
    """Normalize a standalone page/photo/screenshot for Arabic OCR & layout analysis."""
    if image.mode in ("I;16", "I;16B", "I;16L", "I;16N", "I", "F"):
        img = to_luma_image(image)
    else:
        img = flatten_alpha(image)
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
    meta: dict[str, Any] = {
        "orig_size": list(img.size),
        "dark_mode_inverted": False,
        "perspective_rectified": False,
        "dewarped": False,
        "upscale_factor": 1.0,
        "deskew_deg": 0.0,
        "lighting_normalized": False,
    }

    # 0. 4-point perspective rectification for angled camera photos of book/document pages on a desk.
    if rectify_perspective and not looks_like_single_line(img):
        img, did_persp = rectify_document_perspective(img)
        if did_persp:
            meta["perspective_rectified"] = True

    # 1. Dark-mode auto-inversion (light text on dark background).
    gray = np.asarray(img.convert("L"))
    if handle_dark_mode and _detect_dark_mode(gray):
        img = ImageOps.invert(img)
        gray = np.asarray(img.convert("L"))
        meta["dark_mode_inverted"] = True

    # 2. Gentle shadow / uneven-lighting normalization on camera photos.
    if normalize_lighting:
        img, did_norm = _normalize_uneven_lighting(img)
        if did_norm:
            gray = np.asarray(img.convert("L"))
            meta["lighting_normalized"] = True

    # 2b. Curved open-book spine dewarping (UVDoc ONNX if installed, else 2D polynomial baseline mesh).
    if dewarp and not looks_like_single_line(img):
        onnx_cand = dewarp_onnx_path
        if onnx_cand is None:
            from ..bundled import bundled_model_dir

            bdir = bundled_model_dir()
            if bdir is not None and (bdir / "book" / "dewarp.onnx").is_file():
                onnx_cand = bdir / "book" / "dewarp.onnx"
        img, did_dewarp = dewarp_curved_book_page(img, dewarp_onnx_path=onnx_cand)
        if did_dewarp:
            gray = np.asarray(img.convert("L"))
            meta["dewarped"] = True

    # 3. Fine deskew (±12°) for tilted scans and phone photos.
    if deskew:
        angle = _estimate_skew_angle(gray)
        if angle != 0.0:
            img = _rotate_white_bg(img, angle)
            meta["deskew_deg"] = angle

    # 4. Smart upscaling for small / low-DPI screenshots, or cap oversized camera images.
    w, h = img.size
    longest = max(w, h)
    if upscale and longest < 1200 and min(w, h) >= 64 and not looks_like_single_line(img):
        factor = min(2.5, 1600.0 / float(longest))
        nw, nh = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        meta["upscale_factor"] = round(factor, 3)
    elif longest > max_side:
        factor = float(max_side) / float(longest)
        nw, nh = max(1, int(round(w * factor))), max(1, int(round(h * factor)))
        img = img.resize((nw, nh), Image.Resampling.LANCZOS)
        meta["upscale_factor"] = round(factor, 3)

    meta["final_size"] = list(img.size)
    return img, meta
