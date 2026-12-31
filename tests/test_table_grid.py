"""Canonical table grid invariants (P04 A29/A30)."""

from __future__ import annotations

import math

import pytest

from sirag_ocr.book.table_grid import GridCell, TableGrid, validate_grid


def _cell(row=0, col=0, rowspan=1, colspan=1, box=(0.0, 0.0, 10.0, 10.0), **kw):
    return GridCell(row=row, col=col, rowspan=rowspan, colspan=colspan, box=box, **kw)


def _full_2x2():
    return [
        _cell(0, 0, box=(0, 0, 5, 5), text="أ"),
        _cell(0, 1, box=(5, 0, 10, 5), text="ب"),
        _cell(1, 0, box=(0, 5, 5, 10), text=""),
        _cell(1, 1, box=(5, 5, 10, 10), text="ج"),
    ]


def test_valid_grid_preserves_empty_cell_and_sorts():
    grid = TableGrid(rows=2, cols=2, cells=list(reversed(_full_2x2())), bbox=(0, 0, 10, 10))
    ordered = grid.validate()
    assert [(c.row, c.col) for c in ordered] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert grid.cell_at(1, 0).text == ""
    assert grid.cell_at(1, 0).empty
    assert grid.occupancy() == [[0, 1], [2, 3]]


def test_merged_cell_tiling_and_legacy_rows():
    cells = [
        _cell(0, 0, colspan=2, box=(0, 0, 10, 5), text="Title"),
        _cell(1, 0, box=(0, 5, 5, 10), text="left"),
        _cell(1, 1, box=(5, 5, 10, 10), text="right"),
    ]
    grid = TableGrid(rows=2, cols=2, cells=cells, bbox=(0, 0, 10, 10), direction="rtl")
    grid.validate()
    rows, spans = grid.to_legacy_rows()
    # Grid col 0 is visually leftmost; legacy rows are emitted right-to-left.
    assert rows == [["Title"], ["right", "left"]]
    assert spans == [[(1, 2)], [(1, 1), (1, 1)]]
    assert grid.cell_at(1, 1).text == "right"


def test_legacy_rows_omit_spans_when_all_single():
    grid = TableGrid(rows=2, cols=2, cells=_full_2x2(), bbox=(0, 0, 10, 10))
    rows, spans = grid.to_legacy_rows()
    assert rows == [["ب", "أ"], ["ج", ""]]
    assert spans == []


@pytest.mark.parametrize(
    "cells,match",
    [
        # duplicate slot
        (
            [
                _cell(0, 0, box=(0, 0, 5, 5)),
                _cell(0, 0, box=(0, 0, 5, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, box=(5, 5, 10, 10)),
            ],
            "duplicate",
        ),
        # gap (missing cell)
        (
            [_cell(0, 0, box=(0, 0, 5, 5)), _cell(0, 1, box=(5, 0, 10, 5)), _cell(1, 0, box=(0, 5, 5, 10))],
            "uncovered",
        ),
        # overlapping merged spans
        (
            [
                _cell(0, 0, colspan=2, box=(0, 0, 10, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, box=(5, 5, 10, 10)),
            ],
            "overlap",
        ),
        # span out of bounds
        (
            [
                _cell(0, 0, box=(0, 0, 5, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, rowspan=2, box=(5, 5, 10, 10)),
            ],
            "exceeds grid",
        ),
        # negative coordinate
        ([_cell(-1, 0, box=(0, 0, 5, 5))], "negative"),
        # zero span
        ([_cell(0, 0, rowspan=0, box=(0, 0, 10, 10))], "non-positive"),
        # zero-area box
        (
            [
                _cell(0, 0, box=(0, 0, 0, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, box=(5, 5, 10, 10)),
            ],
            "positive-area",
        ),
        # box outside grid bbox
        (
            [
                _cell(0, 0, box=(-1, 0, 5, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, box=(5, 5, 10, 10)),
            ],
            "outside grid bbox",
        ),
        # area mismatch: boxes overlap geometrically even though slots are all covered
        (
            [
                _cell(0, 0, box=(0, 0, 6, 5)),
                _cell(0, 1, box=(5, 0, 10, 5)),
                _cell(1, 0, box=(0, 5, 5, 10)),
                _cell(1, 1, box=(5, 5, 10, 10)),
            ],
            "partition",
        ),
        # invalid direction
        ([_cell(direction="up")], "not a GridCell|invalid direction"),
    ],
)
def test_invalid_grids_are_rejected(cells, match):
    with pytest.raises(ValueError, match=match):
        validate_grid(2, 2, cells, (0, 0, 10, 10))


def test_wrong_col_widths_and_row_heights_rejected():
    cells = _full_2x2()
    g = TableGrid(rows=2, cols=2, cells=cells, bbox=(0, 0, 10, 10), col_widths=[5.0])
    with pytest.raises(ValueError, match="col_widths"):
        g.validate()
    g2 = TableGrid(rows=2, cols=2, cells=cells, bbox=(0, 0, 10, 10), row_heights=[5.0, 0.0])
    with pytest.raises(ValueError, match="row_heights"):
        g2.validate()


def test_header_rows_cannot_exceed_total_rows():
    with pytest.raises(ValueError, match="header_rows"):
        TableGrid(rows=1, cols=1, cells=[_cell(box=(0, 0, 10, 10))], bbox=(0, 0, 10, 10), header_rows=2)


def test_roundtrip_serialization_and_invalid_inputs():
    source = TableGrid(
        rows=2,
        cols=2,
        cells=[
            _cell(
                0,
                0,
                colspan=2,
                box=(0, 0, 10, 5),
                text="عنوان",
                direction="rtl",
                lines=("عنوان",),
                is_header=True,
                shading=(0.2, 0.2, 0.2),
                borders={"top": "single", "bottom": "single"},
            ),
            _cell(1, 0, box=(0, 5, 5, 10), text="", direction="rtl"),
            _cell(1, 1, box=(5, 5, 10, 10), text="EPSG:32636", direction="ltr"),
        ],
        bbox=(0, 0, 10, 10),
        direction="rtl",
        col_widths=[5.0, 5.0],
        row_heights=[5.0, 5.0],
        header_rows=1,
        source="pdf_vector",
        kind="data",
    )
    data = source.to_dict()
    assert data["cells"][0]["text"] == "عنوان"
    assert data["cells"][2]["direction"] == "ltr"
    restored = TableGrid.from_dict(data)
    assert restored.to_dict() == data
    assert restored.validate()[0].text == "عنوان"
    assert restored.header_rows == 1

    with pytest.raises(ValueError, match="JSON object"):
        TableGrid.from_dict([])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cells must be a list"):
        TableGrid.from_dict({**data, "cells": {}})
    with pytest.raises(ValueError, match="four numbers"):
        TableGrid.from_dict({**data, "bbox": [0, 0, 1]})
    with pytest.raises(ValueError, match="integer"):
        TableGrid.from_dict({**data, "rows": True})
    bad_cell = {**data["cells"][0], "shading": [0.1, 0.2]}
    with pytest.raises(ValueError, match="shading"):
        GridCell.from_dict(bad_cell)
    bad_cell = {**data["cells"][0], "lines": "x"}
    with pytest.raises(ValueError, match="lines"):
        GridCell.from_dict(bad_cell)
    bad_cell = {**data["cells"][0], "borders": {"top": 1}}
    with pytest.raises(ValueError, match="borders"):
        GridCell.from_dict(bad_cell)
    bad_cell = {**data["cells"][0], "flags": [1]}
    with pytest.raises(ValueError, match="flags"):
        GridCell.from_dict(bad_cell)


def test_validate_grid_convenience_helper():
    cells = _full_2x2()
    assert len(validate_grid(2, 2, cells, (0, 0, 10, 10))) == 4
    assert all(math.isfinite(c.box[0]) for c in cells)


def test_scaled_grid_and_invalid_scale():
    grid = TableGrid(
        rows=2,
        cols=2,
        cells=[
            _cell(0, 0, colspan=2, box=(0, 0, 10, 5), text="T", shading=(0.5, 0.5, 0.5)),
            _cell(1, 0, box=(0, 5, 4, 10), text="a"),
            _cell(1, 1, box=(4, 5, 10, 10), text="b"),
        ],
        bbox=(0, 0, 10, 10),
        col_widths=[4.0, 6.0],
        row_heights=[5.0, 5.0],
        source="pdf_vector",
    )
    scaled = grid.scaled(2.0, 3.0)
    assert scaled.bbox == (0.0, 0.0, 20.0, 30.0)
    assert scaled.col_widths == [8.0, 12.0]
    assert scaled.row_heights == [15.0, 15.0]
    assert scaled.cell_at(0, 0).box == (0.0, 0.0, 20.0, 15.0)
    assert scaled.cell_at(1, 1).box == (8.0, 15.0, 20.0, 30.0)
    assert scaled.cell_at(0, 0).shading == (0.5, 0.5, 0.5)
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="scale"):
            grid.scaled(bad, 1.0)


def test_legacy_rows_roundtrip_and_validation():
    # Legacy rows are right-to-left: first item is visually rightmost.
    legacy = [["العنصر", "القيمة"], ["المدى", "0.43–0.45"]]
    grid = TableGrid.from_legacy_rows(legacy, [], (0, 0, 100, 50), source="table_lines")
    assert grid is not None
    assert (grid.rows, grid.cols) == (2, 2)
    assert grid.direction == "rtl"
    assert grid.kind == "data"
    assert grid.cell_at(0, 1).text == "العنصر"
    assert grid.cell_at(0, 0).text == "القيمة"
    rows, spans = grid.to_legacy_rows()
    assert rows == legacy and spans == []

    merged = TableGrid(rows=3, cols=2, cells=[
        _cell(0, 0, colspan=2, box=(0, 0, 10, 4), text="title"),
        _cell(1, 0, rowspan=2, box=(0, 4, 5, 10), text="merged"),
        _cell(1, 1, box=(5, 4, 10, 7), text="a"),
        _cell(2, 1, box=(5, 7, 10, 10), text="b"),
    ], bbox=(0, 0, 10, 10))
    rows, spans = merged.to_legacy_rows()
    restored = TableGrid.from_legacy_rows(rows, spans, (0, 0, 10, 10))
    assert restored is not None
    assert restored.to_legacy_rows() == (rows, spans)
    assert [(c.row, c.col, c.rowspan, c.colspan, c.text) for c in restored.cells] == [
        (c.row, c.col, c.rowspan, c.colspan, c.text) for c in merged.validate()
    ]

    # Blank forms keep explicit empty cells and single-row tables are classified separately.
    blank = TableGrid.from_legacy_rows([["", ""], ["", ""]], [], (0, 0, 20, 10))
    assert blank is not None and blank.kind == "form"
    single = TableGrid.from_legacy_rows([["only"]], [], (0, 0, 20, 10))
    assert single is not None and single.kind == "single_row"

    # Ragged/overhanging legacy rows cannot form a canonical grid.
    assert TableGrid.from_legacy_rows([], [], (0, 0, 10, 10)) is None
    assert TableGrid.from_legacy_rows([[], []], [], (0, 0, 10, 10)) is None
    assert TableGrid.from_legacy_rows([["a"]], [[(2, 1)]], (0, 0, 10, 10)) is None
    assert TableGrid.from_legacy_rows([["a", "b"], ["c"]], [], (0, 0, 10, 10)) is None
