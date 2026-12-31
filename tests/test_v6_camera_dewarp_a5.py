"""Tests for V6 Stage A5 4-Point Perspective Rectification & Curved Book-Page Dewarping."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

from sirag_ocr.book.image_preprocess import (
    dewarp_curved_book_page,
    preprocess_standalone_image,
    rectify_document_perspective,
)


def test_perspective_rectification_angled_book_photo():
    # Create a flat white document page (460x620) with horizontal black text lines
    doc = np.full((620, 460, 3), 248, dtype=np.uint8)
    for y in range(80, 540, 45):
        doc[y : y + 10, 60:400] = (25, 25, 25)

    # Warp it onto a dark wooden desk background (900x760) as a tilted trapezoid
    desk = np.full((900, 760, 3), 42, dtype=np.uint8)
    src_pts = np.array([[0, 0], [459, 0], [459, 619], [0, 619]], dtype=np.float32)
    dst_pts = np.array([[150, 120], [580, 165], [640, 770], [105, 735]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped_doc = cv2.warpPerspective(doc, M, (760, 900))
    mask = cv2.warpPerspective(np.full((620, 460), 255, dtype=np.uint8), M, (760, 900)) > 128
    desk[mask] = warped_doc[mask]

    rectified, did_persp = rectify_document_perspective(Image.fromarray(desk))
    assert did_persp is True
    # Rectified image should have bright paper borders (dark desk cropped out!)
    arr = np.asarray(rectified.convert("L"))
    assert float(np.median(arr[:15, :])) > 200.0
    assert 400 <= rectified.width <= 560 and 550 <= rectified.height <= 700


def test_curved_open_book_spine_dewarping():
    # Create 6 curved text lines simulating an open-book camera shot (parabola amplitude +18 px)
    h, w = 700, 600
    arr = np.full((h, w), 250, dtype=np.uint8)
    xs = np.arange(70, 530)
    xn = ((xs - 0.08 * w) / (0.84 * w)) * 2.0 - 1.0
    curve_dy = (18.0 * (xn**2)).astype(int)
    for base_y in (120, 200, 280, 360, 440, 520):
        for x, dy in zip(xs, curve_dy):
            # Dashed word segments along curved baseline
            if (x // 28) % 5 != 4:
                y0 = base_y + dy
                arr[y0 : y0 + 11, x] = 22

    unwarped, did_dewarp = dewarp_curved_book_page(Image.fromarray(arr))
    assert did_dewarp is True

    # Measure remaining curvature on unwarped lines: vertical spread of first line should shrink dramatically!
    u_arr = np.asarray(unwarped)
    band = u_arr[95:160, 90:510] < 128
    ys_left = np.where(band[:, :60])[0]
    ys_mid = np.where(band[:, 180:240])[0]
    assert ys_left.size > 0 and ys_mid.size > 0
    residual = abs(float(np.median(ys_left)) - float(np.median(ys_mid)))
    assert residual < 6.5, f"Expected flattened baseline (<6.5px), got {residual:.2f}px"


def test_clean_flat_scan_untouched_by_perspective_and_dewarp():
    flat = np.full((800, 600), 252, dtype=np.uint8)
    for y in range(100, 700, 50):
        flat[y : y + 12, 80:520] = 20
    out, meta = preprocess_standalone_image(Image.fromarray(flat))
    assert meta["perspective_rectified"] is False
    assert meta["dewarped"] is False
    assert out.size[0] >= 600
