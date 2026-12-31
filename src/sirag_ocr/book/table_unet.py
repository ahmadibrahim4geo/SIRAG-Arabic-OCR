"""Lightweight pure-ONNX TableBoundaryUNet inference and grid decoder.

Zero PyTorch and zero SciPy runtime dependencies (uses only numpy, cv2, and onnxruntime).
Predicts 384x384 horizontal/vertical cell-boundary heatmaps (channel 0 = horizontal,
channel 1 = vertical) and decodes merged/borderless/narrow grids into canonical ``Cell``
objects in page coordinates.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from .._onnx import session
from .table_rules import table_crop

INPUT_SIZE = 384
DEFAULT_DECODE = {
    "line_threshold": 0.55,
    "peak_distance": 8,
    "peak_prominence": 0.03,
    "edge_threshold": 0.35,
    "topk_frac": 0.06,
}


def _gaussian_1d(arr: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Reflect-padded 1D Gaussian smoothing matching scipy.ndimage.gaussian_filter1d."""
    x = np.asarray(arr, dtype=np.float64)
    if x.size == 0 or sigma <= 0:
        return x.astype(np.float32)
    radius = int(4.0 * sigma + 0.5)
    if radius < 1:
        return x.astype(np.float32)
    k_idx = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (k_idx / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, radius, mode="reflect")
    out = np.convolve(padded, kernel, mode="valid")
    return out.astype(np.float32)


def _find_peaks_1d(
    profile: np.ndarray,
    *,
    height: float,
    distance: int,
    prominence: float,
) -> list[int]:
    """Pure-NumPy 1D peak finder matching scipy.signal.find_peaks semantics."""
    x = np.asarray(profile, dtype=np.float64)
    n = x.size
    if n < 3:
        return []

    # 1. Local maxima (handling flat plateaus by taking midpoint)
    cand: list[int] = []
    i = 1
    while i < n - 1:
        if x[i - 1] < x[i]:
            j = i
            while j + 1 < n - 1 and x[j + 1] == x[i]:
                j += 1
            if x[j + 1] < x[i]:
                mid = (i + j) // 2
                if x[mid] >= height:
                    cand.append(mid)
            i = j + 1
        else:
            i += 1
    if not cand:
        return []

    # 2. Enforce minimum peak distance (greedy highest-first, matching scipy)
    if distance > 1 and len(cand) > 1:
        order = sorted(cand, key=lambda idx: (-x[idx], idx))
        keep = [True] * len(cand)
        pos_to_i = {idx: k for k, idx in enumerate(cand)}
        kept: list[int] = []
        for idx in order:
            k = pos_to_i[idx]
            if not keep[k]:
                continue
            kept.append(idx)
            for other in cand:
                ok = pos_to_i[other]
                if keep[ok] and abs(other - idx) < distance:
                    keep[ok] = False
        cand = sorted(kept)

    # 3. Enforce prominence
    if prominence > 0:
        out: list[int] = []
        for p in cand:
            val = x[p]
            # Walk left until a strictly higher point or edge
            lmin = val
            l = p - 1
            while l >= 0 and x[l] <= val:
                if x[l] < lmin:
                    lmin = x[l]
                l -= 1
            # Walk right until a strictly higher point or edge
            rmin = val
            r = p + 1
            while r < n and x[r] <= val:
                if x[r] < rmin:
                    rmin = x[r]
                r += 1
            prom = val - max(lmin, rmin)
            if prom >= prominence:
                out.append(p)
        return out

    return cand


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


def decode_heatmap_cells(
    prob_h: np.ndarray,
    prob_v: np.ndarray,
    width: float,
    height: float,
    x_offset: float = 0.0,
    y_offset: float = 0.0,
    *,
    line_threshold: float = DEFAULT_DECODE["line_threshold"],
    peak_distance: int = DEFAULT_DECODE["peak_distance"],
    peak_prominence: float = DEFAULT_DECODE["peak_prominence"],
    edge_threshold: float = DEFAULT_DECODE["edge_threshold"],
    topk_frac: float = DEFAULT_DECODE["topk_frac"],
) -> list[tuple[tuple[float, float, float, float], int, int, int, int]]:
    """Decode (size, size) horizontal/vertical boundary heatmaps into rectangular cell specs.

    Returns a list of ``((x0, y0, x1, y1), row, col, rowspan, colspan)`` in page coordinates,
    or an empty list when no valid rectangular grid is detected.
    """
    ph = np.asarray(prob_h, dtype=np.float32)
    pv = np.asarray(prob_v, dtype=np.float32)
    if ph.ndim != 2 or pv.ndim != 2 or ph.shape != pv.shape:
        return []
    size = ph.shape[0]
    k = max(8, int(round(size * topk_frac)))
    part_h = np.partition(ph, size - k, axis=1)[:, size - k :]
    prof_h = _gaussian_1d(part_h.mean(axis=1), 1.0)
    part_v = np.partition(pv, size - k, axis=0)[size - k :, :]
    prof_v = _gaussian_1d(part_v.mean(axis=0), 1.0)

    ylines = _find_peaks_1d(prof_h, height=line_threshold, distance=peak_distance, prominence=peak_prominence)
    xlines = _find_peaks_1d(prof_v, height=line_threshold, distance=peak_distance, prominence=peak_prominence)
    if len(ylines) < 2 or len(xlines) < 2:
        return []
    rows, cols = len(ylines) - 1, len(xlines) - 1
    if rows > 45 or cols > 30:
        return []

    def edge_h(r: int, c: int) -> float:
        y = ylines[r]
        x0, x1 = xlines[c], xlines[c + 1]
        span = x1 - x0
        if span < 2:
            return 0.0
        a = int(round(x0 + 0.18 * span))
        b = max(a + 1, int(round(x1 - 0.18 * span)))
        seg = ph[max(0, y - 2) : min(size, y + 3), max(0, a) : min(size, b)]
        return float(seg.max(axis=0).mean()) if seg.size else 0.0

    def edge_v(r: int, c: int) -> float:
        x = xlines[c]
        y0, y1 = ylines[r], ylines[r + 1]
        span = y1 - y0
        if span < 2:
            return 0.0
        a = int(round(y0 + 0.18 * span))
        b = max(a + 1, int(round(y1 - 0.18 * span)))
        seg = pv[max(0, a) : min(size, b), max(0, x - 2) : min(size, x + 3)]
        return float(seg.max(axis=1).mean()) if seg.size else 0.0

    uf = _UnionFind(rows * cols)
    for r in range(1, rows):
        for c in range(cols):
            if edge_h(r, c) < edge_threshold:
                uf.union((r - 1) * cols + c, r * cols + c)
    for c in range(1, cols):
        for r in range(rows):
            if edge_v(r, c) < edge_threshold:
                uf.union(r * cols + (c - 1), r * cols + c)

    comps: dict[int, list[tuple[int, int]]] = {}
    for r in range(rows):
        for c in range(cols):
            comps.setdefault(uf.find(r * cols + c), []).append((r, c))

    sx, sy = width / size, height / size
    xs_px = [x_offset + x * sx for x in xlines]
    ys_px = [y_offset + y * sy for y in ylines]

    specs: list[tuple[tuple[float, float, float, float], int, int, int, int]] = []
    for slots in comps.values():
        r0 = min(r for r, _ in slots)
        r1 = max(r for r, _ in slots) + 1
        c0 = min(c for _, c in slots)
        c1 = max(c for _, c in slots) + 1
        if len(slots) != (r1 - r0) * (c1 - c0):
            for r, c in slots:
                specs.append(((xs_px[c], ys_px[r], xs_px[c + 1], ys_px[r + 1]), r, c, 1, 1))
        else:
            specs.append(((xs_px[c0], ys_px[r0], xs_px[c1], ys_px[r1]), r0, c0, r1 - r0, c1 - c0))
    specs.sort(key=lambda item: (item[1], item[2]))
    return specs


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x.astype(np.float32), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x))


class TableBoundaryUNetONNX:
    """ONNX Runtime inference wrapper for TableBoundaryUNet (384x384 -> 2x384x384)."""

    def __init__(self, model_path: str | Path, threads: int | None = None, *, input_size: int = INPUT_SIZE) -> None:
        self.session = session(model_path, threads)
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = int(input_size)

    def predict_probs(self, crop: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if crop.ndim == 2:
            rgb = np.repeat(crop[:, :, None], 3, axis=2)
        elif crop.shape[2] == 4:
            rgb = crop[:, :, :3]
        else:
            rgb = crop
        resized = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        arr = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
        logits = self.session.run(None, {self.input_name: x})[0][0]
        probs = _sigmoid(logits)
        return probs[0], probs[1]

    def cell_specs(
        self, gray: np.ndarray, box: Sequence[float]
    ) -> list[tuple[tuple[float, float, float, float], int, int, int, int]]:
        crop, x0, y0 = table_crop(gray, box)
        if crop.size == 0:
            return []
        h, w = crop.shape[:2]
        ph, pv = self.predict_probs(crop)
        return decode_heatmap_cells(ph, pv, float(w), float(h), x_offset=float(x0), y_offset=float(y0))
