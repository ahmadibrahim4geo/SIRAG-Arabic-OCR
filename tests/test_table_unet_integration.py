"""Tests for pure-ONNX TableBoundaryUNet integration (zero PyTorch / SciPy runtime deps)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from sirag_ocr.book.analyze import _select_ocr_table
from sirag_ocr.book.table_unet import (
    INPUT_SIZE,
    TableBoundaryUNetONNX,
    _find_peaks_1d,
    _gaussian_1d,
    decode_heatmap_cells,
)
from sirag_ocr.book.tables import Table

ROOT = Path(__file__).resolve().parents[1]
UNET_ONNX = ROOT / "runs" / "v5_s3" / "table_unet" / "table_unet_s3.onnx"
SAMPLE_HB_IMG = ROOT / "data" / "v5_tables_hb" / "test_new" / "images" / "test_new_00001.png"


def test_gaussian_and_peaks_pure_numpy():
    arr = np.zeros(100, dtype=np.float32)
    arr[20] = 1.0
    arr[50] = 0.9
    arr[80] = 0.8
    sm = _gaussian_1d(arr, sigma=1.0)
    assert sm.shape == (100,)
    peaks = _find_peaks_1d(sm, height=0.2, distance=8, prominence=0.05)
    assert peaks == [20, 50, 80]

    # Distance suppression keeps taller peak
    arr2 = np.zeros(50, dtype=np.float32)
    arr2[20] = 0.7
    arr2[24] = 0.95
    sm2 = _gaussian_1d(arr2, sigma=0.8)
    peaks2 = _find_peaks_1d(sm2, height=0.2, distance=8, prominence=0.05)
    assert peaks2 == [24]


def test_decode_heatmap_cells_merged_header():
    ph = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    pv = np.zeros((INPUT_SIZE, INPUT_SIZE), dtype=np.float32)
    # 3 rows (y=40, 140, 240, 340), 2 cols (x=40, 192, 344)
    # Row 0 is a merged header spanning both columns (no vertical edge between y=40..140 at x=192)
    for y in (40, 140, 240, 340):
        ph[y - 1 : y + 2, 40:345] = 0.95
    for x in (40, 344):
        pv[40:341, x - 1 : x + 2] = 0.95
    pv[140:341, 191:194] = 0.95  # middle vertical divider only on rows 1..2

    specs = decode_heatmap_cells(ph, pv, width=600.0, height=400.0, x_offset=10.0, y_offset=20.0)
    assert len(specs) == 5  # 1 merged header + 2x2 body cells
    header = [s for s in specs if s[1] == 0]
    assert len(header) == 1
    assert header[0][3] == 1 and header[0][4] == 2  # rowspan=1, colspan=2
    # Check page offset mapping
    assert header[0][0][0] >= 10.0 and header[0][0][1] >= 20.0


def test_select_ocr_table_prefers_unet_on_collapse_and_bloat():
    sla_collapsed = Table(rows=[["a b"], ["c d"]], spans=[])
    unet_clean = Table(rows=[["a", "b"], ["c", "d"]], spans=[])
    chosen, src = _select_ocr_table(sla_collapsed, unet_clean)
    assert chosen is unet_clean and src == "table_unet"

    sla_bloated = Table(rows=[["a", "b"], ["", ""], ["", ""], ["", ""], ["", ""], ["c", "d"]], spans=[])
    chosen2, src2 = _select_ocr_table(sla_bloated, unet_clean)
    assert chosen2 is unet_clean and src2 == "table_unet"

    # When UNet collapses to 1 col, keep SLANet+
    chosen3, src3 = _select_ocr_table(unet_clean, sla_collapsed)
    assert chosen3 is unet_clean and src3 == "slanet_plus"


@pytest.mark.skipif(not UNET_ONNX.is_file() or not SAMPLE_HB_IMG.is_file(), reason="S3 table UNet artifact absent")
def test_unet_onnx_inference_real_table():
    unet = TableBoundaryUNetONNX(UNET_ONNX)
    with Image.open(SAMPLE_HB_IMG) as im:
        gray = np.asarray(im.convert("L"))
    h, w = gray.shape[:2]
    specs = unet.cell_specs(gray, (0, 0, w, h))
    assert len(specs) >= 4
    rows = max(s[1] + s[3] for s in specs)
    cols = max(s[2] + s[4] for s in specs)
    assert rows >= 2 and cols >= 2
