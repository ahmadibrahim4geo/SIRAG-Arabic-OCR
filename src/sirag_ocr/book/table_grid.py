"""Canonical table grid model with strict geometric invariants (P04 A30).

A canonical grid is an explicit ``rows x cols`` rectangle of slots.  Every slot is covered by
exactly one cell; merged cells are represented by ``rowspan``/``colspan``.  Empty cells are real
cells whose ``text`` is empty rather than absent slots.  This module deliberately has no OCR or
PDF dependencies: parsers (digital-PDF geometry, SLANet+, future structure models) produce cells
and ``validate_grid`` rejects overlaps, out-of-bounds spans, gaps and duplicate coverage.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

Box = tuple[float, float, float, float]
_ALLOWED_DIRECTIONS = ("rtl", "ltr")


@dataclass(frozen=True)
class GridCell:
    """One real cell inside a canonical table grid.

    ``row``/``col`` are zero-based visual grid coordinates: rows top-to-bottom, columns
    left-to-right.  Legators that need right-to-left logical row lists use ``to_legacy_rows``.
    ``box`` is in the parser's coordinate system (page points for the digital-PDF extractor).
    """

    row: int
    col: int
    rowspan: int
    colspan: int
    box: Box
    text: str = ""
    direction: str = "rtl"
    lines: tuple[str, ...] = ()
    is_header: bool = False
    shading: tuple[float, float, float] | None = None
    borders: Mapping[str, str] = field(default_factory=dict)
    flags: tuple[str, ...] = ()

    @property
    def row_end(self) -> int:
        return self.row + self.rowspan

    @property
    def col_end(self) -> int:
        return self.col + self.colspan

    @property
    def empty(self) -> bool:
        return not self.text.strip()

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "row": self.row,
            "col": self.col,
            "rowspan": self.rowspan,
            "colspan": self.colspan,
            "box": [round(float(v), 3) for v in self.box],
            "text": self.text,
            "direction": self.direction,
            "empty": self.empty,
        }
        if self.lines:
            data["lines"] = list(self.lines)
        if self.is_header:
            data["is_header"] = True
        if self.shading is not None:
            data["shading"] = [round(float(v), 4) for v in self.shading]
        if self.borders:
            data["borders"] = dict(self.borders)
        if self.flags:
            data["flags"] = list(self.flags)
        return data

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> GridCell:
        if not isinstance(d, Mapping):
            raise ValueError("cell must be a JSON object")
        raw_shading = d.get("shading")
        shading: tuple[float, float, float] | None = None
        if raw_shading is not None:
            if not isinstance(raw_shading, (list, tuple)) or len(raw_shading) != 3:
                raise ValueError("cell.shading must be three RGB numbers or absent")
            vals = tuple(float(v) for v in raw_shading)
            if any(not math.isfinite(v) or v < 0.0 or v > 1.0 for v in vals):
                raise ValueError("cell.shading components must be finite numbers in [0, 1]")
            shading = vals  # type: ignore[assignment]
        raw_lines = d.get("lines", [])
        if not isinstance(raw_lines, (list, tuple)) or any(not isinstance(x, str) for x in raw_lines):
            raise ValueError("cell.lines must be a list of strings")
        raw_borders = d.get("borders", {})
        if not isinstance(raw_borders, Mapping) or any(
            not isinstance(k, str) or not isinstance(v, str) for k, v in raw_borders.items()
        ):
            raise ValueError("cell.borders must map strings to strings")
        raw_flags = d.get("flags", [])
        if not isinstance(raw_flags, (list, tuple)) or any(not isinstance(x, str) for x in raw_flags):
            raise ValueError("cell.flags must be a list of strings")
        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("cell.box must contain four numbers")
        box_vals = tuple(float(v) for v in box)
        if any(not math.isfinite(v) for v in box_vals) or box_vals[2] <= box_vals[0] or box_vals[3] <= box_vals[1]:
            raise ValueError("cell.box must be a finite positive-area box")
        cell = cls(
            row=_strict_int(d.get("row"), "cell.row", minimum=0),
            col=_strict_int(d.get("col"), "cell.col", minimum=0),
            rowspan=_strict_int(d.get("rowspan", 1), "cell.rowspan", minimum=1),
            colspan=_strict_int(d.get("colspan", 1), "cell.colspan", minimum=1),
            box=box_vals,  # type: ignore[arg-type]
            text=_str(d.get("text", ""), "cell.text"),
            direction=_direction(d.get("direction", "rtl"), "cell.direction"),
            lines=tuple(raw_lines),
            is_header=bool(d.get("is_header", False)),
            shading=shading,
            borders=dict(raw_borders),
            flags=tuple(raw_flags),
        )
        return cell


def _strict_int(value: Any, name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value


def _direction(value: Any, name: str) -> str:
    if value not in _ALLOWED_DIRECTIONS:
        raise ValueError(f"{name} must be one of {_ALLOWED_DIRECTIONS}")
    return value


def _finite_box(box: Sequence[float], name: str) -> tuple[float, float, float, float]:
    if len(box) != 4:
        raise ValueError(f"{name} must contain four numbers")
    vals = tuple(float(v) for v in box)
    if any(not math.isfinite(v) for v in vals) or vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f"{name} must be a finite positive-area box")
    return vals  # type: ignore[return-value]


@dataclass
class TableGrid:
    """Validated canonical grid; construct with cells and call :meth:`validate`."""

    rows: int
    cols: int
    cells: list[GridCell]
    bbox: Box
    direction: str = "rtl"
    col_widths: list[float] = field(default_factory=list)
    row_heights: list[float] = field(default_factory=list)
    header_rows: int = 0
    source: str = "unknown"
    kind: str = "data"  # data | form | layout | single_row | unknown (structural heuristic, not semantic)

    def __post_init__(self) -> None:
        self.rows = _strict_int(self.rows, "grid.rows", minimum=1)
        self.cols = _strict_int(self.cols, "grid.cols", minimum=1)
        self.bbox = _finite_box(self.bbox, "grid.bbox")
        self.direction = _direction(self.direction, "grid.direction")
        self.header_rows = _strict_int(self.header_rows, "grid.header_rows", minimum=0)
        if self.header_rows > self.rows:
            raise ValueError("grid.header_rows cannot exceed grid.rows")
        if not isinstance(self.source, str):
            raise ValueError("grid.source must be a string")
        if self.kind not in ("data", "form", "layout", "single_row", "unknown"):
            raise ValueError(f"grid.kind must be one of data/form/layout/single_row/unknown, got {self.kind!r}")

    def validate(self) -> list[GridCell]:
        """Validate complete rectangular tiling; return cells sorted by (row, col).

        Raises ``ValueError`` with a specific reason on overlap, out-of-bounds span, duplicate
        row/column coverage, gap, invalid box or inconsistent explicit widths/heights.
        """
        occupancy: list[list[int | None]] = [[None for _ in range(self.cols)] for _ in range(self.rows)]
        seen_slots: dict[tuple[int, int], int] = {}
        ordered = sorted(self.cells, key=lambda c: (c.row, c.col))
        for k, cell in enumerate(ordered):
            if not isinstance(cell, GridCell):
                raise ValueError(f"grid cell {k} is not a GridCell")
            if cell.row < 0 or cell.col < 0:
                raise ValueError(f"cell {k} has negative row/col ({cell.row}, {cell.col})")
            if cell.rowspan < 1 or cell.colspan < 1:
                raise ValueError(f"cell {k} at ({cell.row}, {cell.col}) has non-positive span")
            if cell.row + cell.rowspan > self.rows or cell.col + cell.colspan > self.cols:
                raise ValueError(
                    f"cell at row {cell.row} col {cell.col} span {cell.rowspan}x{cell.colspan} "
                    f"exceeds grid {self.rows}x{self.cols}"
                )
            if cell.direction not in _ALLOWED_DIRECTIONS:
                raise ValueError(f"cell at ({cell.row}, {cell.col}) has invalid direction {cell.direction!r}")
            _finite_box(cell.box, f"cell at ({cell.row}, {cell.col}).box")
            bx0, by0, bx1, by1 = cell.box
            gx0, gy0, gx1, gy1 = self.bbox
            if bx0 < gx0 - 1e-6 or by0 < gy0 - 1e-6 or bx1 > gx1 + 1e-6 or by1 > gy1 + 1e-6:
                raise ValueError(f"cell at ({cell.row}, {cell.col}) box lies outside grid bbox")
            if cell.rowspan == 1 and cell.colspan == 1:
                if seen_slots.get((cell.row, cell.col)) is not None:
                    raise ValueError(f"duplicate cell at row {cell.row} col {cell.col}")
            for r in range(cell.row, cell.row + cell.rowspan):
                for c in range(cell.col, cell.col + cell.colspan):
                    if occupancy[r][c] is not None:
                        other = ordered[occupancy[r][c]]  # type: ignore[index]
                        raise ValueError(
                            f"overlap at slot ({r}, {c}) between cell ({cell.row},{cell.col}) "
                            f"and cell ({other.row},{other.col})"
                        )
                    occupancy[r][c] = k
            # Every slot of a cell must belong to it; a cell cannot overlap itself.
            for r in range(cell.row, cell.row + cell.rowspan):
                for c in range(cell.col, cell.col + cell.colspan):
                    if occupancy[r][c] != k:
                        raise ValueError(f"cell at ({cell.row}, {cell.col}) repeats its own slot ({r}, {c})")
            seen_slots[(cell.row, cell.col)] = k
        missing = [(r, c) for r in range(self.rows) for c in range(self.cols) if occupancy[r][c] is None]
        if missing:
            raise ValueError(
                f"grid has {len(missing)} uncovered slot(s); first gap at row {missing[0][0]} col {missing[0][1]}"
            )
        if self.col_widths:
            if len(self.col_widths) != self.cols or any(
                not math.isfinite(w) or w <= 0 for w in self.col_widths
            ):
                raise ValueError("grid.col_widths must have one positive finite width per column")
        if self.row_heights:
            if len(self.row_heights) != self.rows or any(
                not math.isfinite(h) or h <= 0 for h in self.row_heights
            ):
                raise ValueError("grid.row_heights must have one positive finite height per row")
        # Non-empty boxes must tile the bbox geometrically: area sum equals bbox area (within 1%).
        bbox_area = (gx1 - gx0) * (gy1 - gy0)
        cell_area = sum((c.box[2] - c.box[0]) * (c.box[3] - c.box[1]) for c in ordered)
        if abs(cell_area - bbox_area) > 0.02 * bbox_area + 1e-6:
            raise ValueError("cell boxes do not partition the grid bbox (overlap or gap)")
        self.cells = ordered
        return ordered

    def occupancy(self) -> list[list[int | None]]:
        """Matrix of cell index per slot (validates first)."""
        ordered = self.validate()
        out: list[list[int | None]] = [[None for _ in range(self.cols)] for _ in range(self.rows)]
        for k, cell in enumerate(ordered):
            for r in range(cell.row, cell.row_end):
                for c in range(cell.col, cell.col_end):
                    out[r][c] = k
        return out

    def cell_at(self, row: int, col: int) -> GridCell:
        """Return the cell covering a slot."""
        for cell in self.cells:
            if cell.row <= row < cell.row_end and cell.col <= col < cell.col_end:
                return cell
        raise IndexError(f"no cell at row {row} col {col}")

    def to_legacy_rows(self) -> tuple[list[list[str]], list[list[tuple[int, int]]]]:
        """Convert to the existing RTL cell-row format used by ``Asset.cells``/``spans``.

        Only cells whose top-left slot starts in a row are emitted for that row; covered
        continuation slots are represented by their rowspan/colspan tuples.  Rows are ordered
        right-to-left (descending visual column) to match the legacy Word exporter contract.
        """
        ordered = self.validate()
        by_start: dict[int, list[GridCell]] = {}
        for cell in ordered:
            by_start.setdefault(cell.row, []).append(cell)
        rows: list[list[str]] = []
        spans: list[list[tuple[int, int]]] = []
        for r in range(self.rows):
            starts = sorted(by_start.get(r, []), key=lambda c: -c.col)
            rows.append([c.text for c in starts])
            spans.append([(c.rowspan, c.colspan) for c in starts])
        if all(s == (1, 1) for row in spans for s in row):
            spans = []
        return rows, spans

    def scaled(self, sx: float, sy: float) -> TableGrid:
        """Return a copy with all coordinates multiplied by ``sx`` (x) and ``sy`` (y)."""
        if (
            isinstance(sx, bool)
            or isinstance(sy, bool)
            or not math.isfinite(sx)
            or not math.isfinite(sy)
            or sx <= 0
            or sy <= 0
        ):
            raise ValueError("scale factors must be positive finite numbers")
        self.validate()

        def box(values: Sequence[float]) -> Box:
            return (float(values[0]) * sx, float(values[1]) * sy, float(values[2]) * sx, float(values[3]) * sy)

        grid = TableGrid(
            rows=self.rows,
            cols=self.cols,
            cells=[replace(c, box=box(c.box)) for c in self.cells],
            bbox=box(self.bbox),
            direction=self.direction,
            col_widths=[float(w) * sx for w in self.col_widths],
            row_heights=[float(h) * sy for h in self.row_heights],
            header_rows=self.header_rows,
            source=self.source,
            kind=self.kind,
        )
        grid.validate()
        return grid

    @classmethod
    def from_legacy_rows(
        cls,
        rows: Sequence[Sequence[str]],
        spans: Sequence[Sequence[Sequence[int]]] | None,
        bbox: Sequence[float],
        *,
        source: str = "unknown",
        direction: str = "rtl",
        kind: str | None = None,
        header_rows: int = 0,
        cell_direction: str | None = None,
    ) -> TableGrid | None:
        """Build a canonical visual grid from legacy right-to-left ``Asset.cells`` rows.

        Legacy rows list each row's starting cells from right to left (the old ``bidiVisual``
        Word contract); continuation slots of rowspan cells are omitted.  Returns ``None`` if
        the legacy grid is ragged/overlapping or has no cells.  Cell boxes partition ``bbox``
        uniformly because legacy rows carry no geometry.
        """
        if not rows:
            return None
        box_vals = _finite_box(bbox, "legacy bbox")
        gx0, gy0, gx1, gy1 = box_vals
        clean_rows = [[str(c) for c in row] for row in rows]
        if not any(clean_rows):
            return None
        n_rows = len(clean_rows)
        placed: list[tuple[int, int, int, int, str]] = []
        occupied: set[tuple[int, int]] = set()
        total_cols = 0
        for r, row in enumerate(clean_rows):
            legacy_col = 0
            for k, text in enumerate(row):
                while (r, legacy_col) in occupied:
                    legacy_col += 1
                rs, cs = 1, 1
                if spans and r < len(spans) and k < len(spans[r]):
                    raw = spans[r][k]
                    if isinstance(raw, (list, tuple)) and len(raw) == 2:
                        rs, cs = int(raw[0]), int(raw[1])
                if rs < 1 or cs < 1 or r + rs > n_rows:
                    return None
                for dr in range(rs):
                    for dc in range(cs):
                        slot = (r + dr, legacy_col + dc)
                        if slot in occupied:
                            return None
                for dr in range(rs):
                    for dc in range(cs):
                        occupied.add((r + dr, legacy_col + dc))
                placed.append((r, legacy_col, rs, cs, text))
                legacy_col += cs
                total_cols = max(total_cols, legacy_col)
        if total_cols < 1 or len(occupied) != n_rows * total_cols:
            return None
        col_w = (gx1 - gx0) / total_cols
        row_h = (gy1 - gy0) / n_rows
        if col_w <= 0 or row_h <= 0:
            return None
        resolved_cell_direction = cell_direction or direction
        cells: list[GridCell] = []
        for r, legacy_col, rs, cs, text in placed:
            visual_col = total_cols - legacy_col - cs
            if visual_col < 0:
                return None
            cells.append(
                GridCell(
                    row=r,
                    col=visual_col,
                    rowspan=rs,
                    colspan=cs,
                    box=(
                        gx0 + visual_col * col_w,
                        gy0 + r * row_h,
                        gx0 + (visual_col + cs) * col_w,
                        gy0 + (r + rs) * row_h,
                    ),
                    text=text,
                    direction=resolved_cell_direction,
                )
            )
        resolved_kind = kind
        if resolved_kind is None:
            if n_rows == 1:
                resolved_kind = "single_row"
            elif not any(c.text.strip() for c in cells):
                resolved_kind = "form"
            else:
                resolved_kind = "data"
        grid = cls(
            rows=n_rows,
            cols=total_cols,
            cells=cells,
            bbox=box_vals,
            direction=direction,
            col_widths=[col_w] * total_cols,
            row_heights=[row_h] * n_rows,
            header_rows=min(max(0, header_rows), n_rows),
            source=source,
            kind=resolved_kind,
        )
        try:
            grid.validate()
        except ValueError:
            return None
        return grid

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "rows": self.rows,
            "cols": self.cols,
            "bbox": [round(float(v), 3) for v in self.bbox],
            "direction": self.direction,
            "header_rows": self.header_rows,
            "source": self.source,
            "kind": self.kind,
            "col_widths": [round(float(w), 3) for w in self.col_widths],
            "row_heights": [round(float(h), 3) for h in self.row_heights],
            "cells": [c.to_dict() for c in self.cells],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> TableGrid:
        if not isinstance(d, Mapping):
            raise ValueError("table grid must be a JSON object")
        raw_cells = d.get("cells")
        if not isinstance(raw_cells, list):
            raise ValueError("grid.cells must be a list")
        cells = [GridCell.from_dict(x) for x in raw_cells]
        raw_bbox = d.get("bbox")
        if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
            raise ValueError("grid.bbox must contain four numbers")
        grid = cls(
            rows=_strict_int(d.get("rows"), "grid.rows", minimum=1),
            cols=_strict_int(d.get("cols"), "grid.cols", minimum=1),
            cells=cells,
            bbox=tuple(float(v) for v in raw_bbox),  # type: ignore[arg-type]
            direction=_direction(d.get("direction", "rtl"), "grid.direction"),
            col_widths=[float(x) for x in d.get("col_widths", [])],
            row_heights=[float(x) for x in d.get("row_heights", [])],
            header_rows=_strict_int(d.get("header_rows", 0), "grid.header_rows", minimum=0),
            source=str(d.get("source", "unknown")),
            kind=str(d.get("kind", "data")),
        )
        grid.validate()
        return grid


def validate_grid(rows: int, cols: int, cells: Sequence[GridCell], bbox: Sequence[float]) -> list[GridCell]:
    """Convenience validator; raises ``ValueError`` on any invariant violation."""
    return TableGrid(rows=rows, cols=cols, cells=list(cells), bbox=tuple(float(v) for v in bbox)).validate()
