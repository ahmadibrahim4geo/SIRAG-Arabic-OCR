"""Unit tests for the V4 A33 table-boundary heatmap decoder (synthetic masks, no weights)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "train"))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from v4_table_structure_model import TableBoundaryUNet, decode_grid, dice_bce_loss, render_target  # noqa: E402


def _sample() -> dict:
    xs = [40.0, 180.0, 320.0, 460.0]
    ys = [40.0, 100.0, 160.0, 220.0]
    cells = []

    def add(r: int, c: int, rs: int, cs: int, text: str = "") -> None:
        cells.append(
            {
                "row": r,
                "col": c,
                "rowspan": rs,
                "colspan": cs,
                "box": [xs[c], ys[r], xs[c + cs], ys[r + rs]],
                "text": text,
            }
        )

    add(0, 0, 1, 2)
    add(0, 2, 1, 1)
    add(1, 0, 1, 1)
    add(1, 1, 2, 1)
    add(1, 2, 1, 1)
    add(2, 0, 1, 1)
    add(2, 2, 1, 1)
    return {
        "id": "unit",
        "width": 500,
        "height": 260,
        "table": {"rows": 3, "cols": 3, "cells": cells},
    }


def test_decode_oracle_mask_recovers_merged_cells_exactly() -> None:
    sample = _sample()
    target = render_target(sample, 384).astype(np.float32) / 255.0
    grid = decode_grid(target[0], target[1], sample["width"], sample["height"])
    assert grid is not None
    assert (grid.rows, grid.cols) == (3, 3)
    keys = {(c.row, c.col, c.rowspan, c.colspan) for c in grid.cells}
    assert keys == {
        (0, 0, 1, 2),
        (0, 2, 1, 1),
        (1, 0, 1, 1),
        (1, 1, 2, 1),
        (1, 2, 1, 1),
        (2, 0, 1, 1),
        (2, 2, 1, 1),
    }
    grid.validate()


def test_merged_cell_internal_edge_absent_in_target() -> None:
    sample = _sample()
    target = render_target(sample, 384)
    # vertical grid line at x=180 inside the top-row colspan=2 cell -> no target line
    sx, sy = 384 / 500.0, 384 / 260.0
    x = int(round(180 * sx))
    y_merged = int(round(70 * sy))
    assert int(target[1, y_merged, max(0, x - 1) : x + 2].max()) == 0
    # the same vertical line in row 1 separates two distinct cells -> target present
    y_split = int(round(130 * sy))
    assert int(target[1, y_split, max(0, x - 1) : x + 2].max()) == 255


def test_decode_rejects_blank_probability_maps() -> None:
    assert decode_grid(np.zeros((384, 384), np.float32), np.zeros((384, 384), np.float32), 500, 260) is None


def test_model_forward_and_loss_shapes() -> None:
    model = TableBoundaryUNet(base=8)
    x = torch.zeros(2, 3, 64, 64)
    logits = model(x)
    assert tuple(logits.shape) == (2, 2, 64, 64)
    target = torch.zeros(2, 2, 64, 64)
    target[:, :, 10, 10:40] = 1.0
    loss = dice_bce_loss(logits, target)
    assert torch.isfinite(loss).item()
