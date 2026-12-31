"""V4 A33 table-structure model: lightweight boundary-heatmap U-Net + grid decoder.

The model predicts two dense heatmaps at 384x384:
  channel 0: horizontal cell-boundary segments (grid lines where adjacent cells differ);
  channel 1: vertical cell-boundary segments.

Merged cells have no heatmap along their internal (span) edges, so the decoder recovers the
grid line positions from 1-D profiles and then unions adjacent slots whose shared separator is
absent.  This keeps the output a complete rectangular tiling (canonical TableGrid) and lets
merged cells, multi-level headers, forms and borderless tables share one structural model.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

INPUT_SIZE = 384
TARGET_LINE_WIDTH = 3


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, c_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TableBoundaryUNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 2, base: int = 16) -> None:
        super().__init__()
        b = base
        self.enc1 = _ConvBlock(in_ch, b)
        self.enc2 = _ConvBlock(b, b * 2)
        self.enc3 = _ConvBlock(b * 2, b * 4)
        self.enc4 = _ConvBlock(b * 4, b * 6)
        self.bot = _ConvBlock(b * 6, b * 8)
        self.pool = nn.MaxPool2d(2)
        self.up4 = nn.ConvTranspose2d(b * 8, b * 6, 2, stride=2)
        self.dec4 = _ConvBlock(b * 12, b * 6)
        self.up3 = nn.ConvTranspose2d(b * 6, b * 4, 2, stride=2)
        self.dec3 = _ConvBlock(b * 8, b * 4)
        self.up2 = nn.ConvTranspose2d(b * 4, b * 2, 2, stride=2)
        self.dec2 = _ConvBlock(b * 4, b * 2)
        self.up1 = nn.ConvTranspose2d(b * 2, b, 2, stride=2)
        self.dec1 = _ConvBlock(b * 2, b)
        self.head = nn.Conv2d(b, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bot(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def preprocess_pil(image: Image.Image, size: int = INPUT_SIZE) -> np.ndarray:
    """RGB RGB image -> float32 CHW normalized tensor array in [0,1] scaled to [-1,1]."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    resized = image.resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    return np.ascontiguousarray(arr.transpose(2, 0, 1))


def _grid_coords(table: dict[str, Any]) -> tuple[list[float], list[float], list[list[int]]]:
    cells = table["cells"]
    rows, cols = int(table["rows"]), int(table["cols"])
    xs = sorted({round(float(c["box"][0]), 3) for c in cells} | {round(float(c["box"][2]), 3) for c in cells})
    ys = sorted({round(float(c["box"][1]), 3) for c in cells} | {round(float(c["box"][3]), 3) for c in cells})
    if len(xs) != cols + 1 or len(ys) != rows + 1:
        raise ValueError(f"grid coords mismatch: got {len(xs)}x{len(ys)} for {rows}x{cols}")
    owner = [[-1] * cols for _ in range(rows)]
    for idx, cell in enumerate(cells):
        r0, c0 = int(cell["row"]), int(cell["col"])
        rs, cs = int(cell.get("rowspan", 1)), int(cell.get("colspan", 1))
        for rr in range(r0, r0 + rs):
            for cc in range(c0, c0 + cs):
                owner[rr][cc] = idx
    if any(owner[r][c] < 0 for r in range(rows) for c in range(cols)):
        raise ValueError("incomplete cell grid")
    return xs, ys, owner


def render_target(sample: dict[str, Any], size: int = INPUT_SIZE) -> np.ndarray:
    """Render (2,size,size) uint8 boundary heatmaps from exact GT cell boxes."""
    table = sample["table"]
    w, h = float(sample["width"]), float(sample["height"])
    xs, ys, owner = _grid_coords(table)
    sx, sy = size / w, size / h
    rows, cols = len(ys) - 1, len(xs) - 1
    h_img = Image.new("L", (size, size), 0)
    v_img = Image.new("L", (size, size), 0)
    dh = ImageDraw.Draw(h_img)
    dv = ImageDraw.Draw(v_img)
    lw = TARGET_LINE_WIDTH
    for r in range(rows + 1):
        y = ys[r] * sy
        for c in range(cols):
            if r == 0 or r == rows or owner[r - 1][c] != owner[r][c]:
                x0, x1 = xs[c] * sx, xs[c + 1] * sx
                dh.line([(x0, y), (x1, y)], fill=255, width=lw)
    for c in range(cols + 1):
        x = xs[c] * sx
        for r in range(rows):
            if c == 0 or c == cols or owner[r][c - 1] != owner[r][c]:
                y0, y1 = ys[r] * sy, ys[r + 1] * sy
                dv.line([(x, y0), (x, y1)], fill=255, width=lw)
    out = np.stack([np.asarray(h_img, dtype=np.uint8), np.asarray(v_img, dtype=np.uint8)], axis=0)
    return out


def _peak_lines(profile: np.ndarray, threshold: float, distance: int, prominence: float) -> list[int]:
    peaks, _ = find_peaks(profile, height=threshold, distance=distance, prominence=prominence)
    return [int(p) for p in peaks]


class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def decode_grid(
    prob_h: np.ndarray,
    prob_v: np.ndarray,
    width: float,
    height: float,
    *,
    line_threshold: float = 0.25,
    peak_distance: int = 6,
    peak_prominence: float = 0.06,
    edge_threshold: float = 0.45,
    topk_frac: float = 0.04,
    return_debug: bool = False,
) -> Any:
    """Decode U-Net probability maps (both size x size) to a canonical TableGrid or None."""
    from sirag_ocr.book.table_grid import GridCell, TableGrid

    ph = np.asarray(prob_h, dtype=np.float32)
    pv = np.asarray(prob_v, dtype=np.float32)
    size = ph.shape[0]
    k = max(8, int(round(size * topk_frac)))
    # horizontal lines: per-row top-k mean over x (kind to short segments)
    part_h = np.partition(ph, size - k, axis=1)[:, size - k :]
    prof_h = gaussian_filter1d(part_h.mean(axis=1), 1.0)
    part_v = np.partition(pv, size - k, axis=0)[size - k :, :]
    prof_v = gaussian_filter1d(part_v.mean(axis=0), 1.0)
    ylines = _peak_lines(prof_h, line_threshold, peak_distance, peak_prominence)
    xlines = _peak_lines(prof_v, line_threshold, peak_distance, peak_prominence)
    debug: dict[str, Any] = {
        "ylines": ylines,
        "xlines": xlines,
        "prof_h_max": float(prof_h.max()),
        "prof_v_max": float(prof_v.max()),
    }
    if len(ylines) < 2 or len(xlines) < 2:
        if return_debug:
            return None, debug
        return None
    rows, cols = len(ylines) - 1, len(xlines) - 1
    # guard against absurdly dense false grids
    if rows > 40 or cols > 30:
        if return_debug:
            return None, debug

    def edge_h(r: int, c: int) -> float:
        y = ylines[r]
        x0, x1 = xlines[c], xlines[c + 1]
        span = x1 - x0
        if span < 2:
            return 0.0
        a = int(round(x0 + 0.18 * span))
        b = int(round(x1 - 0.18 * span))
        b = max(b, a + 1)
        y0, y1 = max(0, y - 2), min(size, y + 3)
        seg = ph[y0:y1, max(0, a) : min(size, b)]
        if seg.size == 0:
            return 0.0
        return float(seg.max(axis=0).mean())

    def edge_v(r: int, c: int) -> float:
        x = xlines[c]
        y0, y1 = ylines[r], ylines[r + 1]
        span = y1 - y0
        if span < 2:
            return 0.0
        a = int(round(y0 + 0.18 * span))
        b = int(round(y1 - 0.18 * span))
        b = max(b, a + 1)
        x0, x1 = max(0, x - 2), min(size, x + 3)
        seg = pv[max(0, a) : min(size, b), x0:x1]
        if seg.size == 0:
            return 0.0
        return float(seg.max(axis=1).mean())

    uf = _UF(rows * cols)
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
    cells: list[GridCell] = []
    nonrect = 0
    for slots in comps.values():
        r0 = min(r for r, _ in slots)
        r1 = max(r for r, _ in slots) + 1
        c0 = min(c for _, c in slots)
        c1 = max(c for _, c in slots) + 1
        if len(slots) != (r1 - r0) * (c1 - c0):
            nonrect += 1
            # Conservative fallback: split an L-shaped/malformed component into single slots.
            for r, c in slots:
                cells.append((r, c, 1, 1))
        else:
            cells.append((r0, c0, r1 - r0, c1 - c0))
    debug["components"] = len(comps)
    debug["nonrect_components"] = nonrect
    debug["rows"] = rows
    debug["cols"] = cols
    if return_debug:
        # caller needs scaled coords; keep 384-space lines in debug
        debug["grid"] = None
    sx, sy = width / size, height / size
    xs_px = [x * sx for x in xlines]
    ys_px = [y * sy for y in ylines]
    grid_cells = []
    for r0, c0, rs, cs in cells:
        grid_cells.append(
            GridCell(
                row=r0,
                col=c0,
                rowspan=rs,
                colspan=cs,
                box=(xs_px[c0], ys_px[r0], xs_px[c0 + cs], ys_px[r0 + rs]),
            )
        )
    try:
        grid = TableGrid(
            rows=rows,
            cols=cols,
            cells=grid_cells,
            bbox=(xs_px[0], ys_px[0], xs_px[-1], ys_px[-1]),
            direction="rtl",
            col_widths=[xs_px[i + 1] - xs_px[i] for i in range(cols)],
            row_heights=[ys_px[i + 1] - ys_px[i] for i in range(rows)],
            source="v4_table_structure_heatmap",
            kind="data",
        )
        grid.validate()
    except Exception:
        if return_debug:
            return None, debug
        return None
    if return_debug:
        debug["grid"] = grid
        return grid, debug
    return grid


class TableStructurePredictor:
    """Inference wrapper: RGB PIL image + TableGrid."""

    def __init__(self, checkpoint: str | dict[str, Any], device: str | None = None) -> None:
        if isinstance(checkpoint, str):
            ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        else:
            ckpt = checkpoint
        cfg = ckpt.get("config", {})
        self.base = int(cfg.get("base", 16))
        self.input_size = int(cfg.get("input_size", INPUT_SIZE))
        self.decode_args = dict(cfg.get("decode", {}))
        self.model = TableBoundaryUNet(base=self.base)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def predict_probs(self, image: Image.Image) -> tuple[np.ndarray, np.ndarray]:
        arr = preprocess_pil(image, self.input_size)
        with torch.no_grad():
            x = torch.from_numpy(arr)[None].to(self.device)
            logits = self.model(x)
            probs = torch.sigmoid(logits)[0].float().cpu().numpy()
        return probs[0], probs[1]

    def predict_grid(self, image: Image.Image, *, return_debug: bool = False) -> Any:
        ph, pv = self.predict_probs(image)
        # Upsample prob maps to original aspect? Decoder works in 384 space then scales by width/size.
        out = decode_grid(ph, pv, float(image.width), float(image.height), **self.decode_args, return_debug=return_debug)
        return out


def dice_bce_loss(logits: torch.Tensor, target: torch.Tensor, pos_weight: float = 6.0) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=torch.tensor(pos_weight, device=logits.device))
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(2, 3))
    denom = p.sum(dim=(2, 3)) + target.sum(dim=(2, 3))
    dice = (2.0 * inter + 1.0) / (denom + 1.0)
    return bce + (1.0 - dice).mean()
