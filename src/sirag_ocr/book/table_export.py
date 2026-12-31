"""Pass the canonical table grid to Word, HTML and Excel outputs (P04 A34).

The canonical :mod:`sirag_ocr.book.table_grid` model stores cells in visual coordinates
(rows top-to-bottom, columns left-to-right) together with spans, borders, shading, header
flags, direction and provenance.  This module renders that single grid consistently to:

* WordprocessingML table XML (``w:gridSpan`` / ``w:vMerge`` / ``w:tblGrid`` widths,
  per-table ``w:bidiVisual`` and per-cell paragraph direction, shading/borders);
* standalone HTML tables (``dir``, ``colgroup``, spans, inline shading/borders and a
  compact ``data-grid`` JSON attribute so the reflow DOCX exporter keeps the same grid);
* optional XLSX workbooks (one sheet per table, merged cells, styles, sheet direction).

Number/range tokens (``0.43–0.45``, ``-2.5``, ``EPSG:32636``) are emitted as LTR runs inside
RTL paragraphs so their logical Unicode text is never reversed.  Shared empty cells are never
filled with invented text; cells flagged unreadable stay empty and are reported separately in
the conversion manifest by the caller.
"""

from __future__ import annotations

import json
import math
import re
import zipfile
from collections.abc import Callable, Sequence
from html import escape
from io import BytesIO
from typing import Any

from .table_grid import GridCell, TableGrid

# Latin phrases and numeric/range tokens that must stay LTR inside RTL runs.
_LATIN_TOKEN = r"[A-Za-z](?:[A-Za-z0-9 .,:;'\"()\-/&%+=?!]*[A-Za-z0-9)%.])?"
_NUMBER_TOKEN = r"-?\d+(?:[.,:/]\d+)*(?:[–—-]\d+(?:[.,:/]\d+)*)*%?"
_BIDI_TOKEN = re.compile(f"(?:{_LATIN_TOKEN})|(?:{_NUMBER_TOKEN})")

BORDER_EDGES = ("top", "left", "bottom", "right")
BORDER_COLOR = "888888"


def bidi_runs(text: str) -> list[tuple[str, bool]]:
    """Split logical ``text`` into ``(segment, is_ltr)`` runs for Word bidi protection."""
    if not text:
        return []
    out: list[tuple[str, bool]] = []
    pos = 0
    for match in _BIDI_TOKEN.finditer(text):
        if match.start() > pos:
            out.append((text[pos : match.start()], False))
        out.append((match.group(), True))
        pos = match.end()
    if pos < len(text):
        out.append((text[pos:], False))
    return out


def _rgb_hex(rgb: Sequence[float] | None) -> str | None:
    if rgb is None:
        return None
    vals = [max(0.0, min(1.0, float(v))) for v in rgb[:3]]
    if len(vals) != 3:
        return None
    return "".join(f"{int(round(v * 255)):02X}" for v in vals)


def _row_entries(grid: TableGrid, row: int) -> list[tuple[GridCell, bool]]:
    """Cells visible in a visual row: ``(cell, is_continuation)``.

    ``GridCell`` coordinates are visual left-to-right; callers order entries according to
    table direction (right-to-left for RTL in Word/HTML, left-to-right for LTR).
    """
    entries: list[tuple[GridCell, bool]] = []
    for cell in grid.cells:
        if cell.row == row:
            entries.append((cell, False))
        elif cell.row < row < cell.row + cell.rowspan:
            entries.append((cell, True))
    return entries


def _docx_col_widths(grid: TableGrid, total_dxa: int) -> list[int]:
    total = max(1, int(total_dxa))
    if len(grid.col_widths) == grid.cols and all(w > 0 for w in grid.col_widths):
        raw = [float(w) for w in grid.col_widths]
    else:
        raw = [1.0] * grid.cols
    scale = total / sum(raw)
    widths = [max(1, int(round(w * scale))) for w in raw]
    diff = total - sum(widths)
    if diff:
        widths[-1] = max(1, widths[-1] + diff)
    return widths


def docx_table_xml(
    grid: TableGrid,
    total_dxa: int,
    para_fn: Callable[[str, bool, bool], str],
    *,
    border_color: str = BORDER_COLOR,
    border_sz: int = 4,
    cell_margins: tuple[int, int, int, int] = (28, 28, 50, 50),
) -> str:
    """Render a canonical grid as a native Word table.

    ``para_fn(text, rtl, bold)`` builds one paragraph XML string.  RTL tables get
    ``<w:bidiVisual/>`` and rows list cells right-to-left; LTR tables omit it and list cells
    left-to-right, so the visual grid is preserved in both directions.
    """
    ordered = grid.validate()
    total = max(1, int(total_dxa))
    widths = _docx_col_widths(grid, total)
    table_rtl = grid.direction == "rtl"
    edges = ("top", "left", "bottom", "right", "insideH", "insideV")
    borders_xml = "".join(
        f'<w:{e} w:val="single" w:sz="{border_sz}" w:space="0" w:color="{border_color}"/>' for e in edges
    )
    # With <w:bidiVisual/> Word lays columns and cells out right-to-left, so both the grid
    # column widths and the row cells must be listed in visual right-to-left order.
    grid_widths = list(reversed(widths)) if table_rtl else widths
    grid_cols = "".join(f'<w:gridCol w:w="{w}"/>' for w in grid_widths)
    top_m, bottom_m, left_m, right_m = cell_margins
    trs: list[str] = []
    by_start: dict[int, list[GridCell]] = {}
    for cell in ordered:
        by_start.setdefault(cell.row, []).append(cell)

    for r in range(grid.rows):
        tcs: list[str] = []
        entries = _row_entries(grid, r)
        entries.sort(key=lambda item: -item[0].col if table_rtl else item[0].col)
        for cell, continuation in entries:
            c0 = min(max(0, cell.col), grid.cols - 1)
            c1 = min(grid.cols, c0 + cell.colspan)
            span = max(1, c1 - c0)
            width = sum(widths[c0:c1])
            merge = ""
            if span > 1:
                merge += f'<w:gridSpan w:val="{span}"/>'
            if cell.rowspan > 1:
                merge += '<w:vMerge w:val="restart"/>' if not continuation else "<w:vMerge/>"
            shading = _rgb_hex(cell.shading)
            shd = f'<w:shd w:val="clear" w:color="auto" w:fill="{shading}"/>' if shading else ""
            cell_borders = ""
            if cell.borders:
                parts = []
                for edge in BORDER_EDGES:
                    style = str(cell.borders.get(edge, "")).lower()
                    if style in ("none", "nil", "hidden"):
                        parts.append(f'<w:{edge} w:val="nil"/>')
                    elif style:
                        parts.append(
                            f'<w:{edge} w:val="single" w:sz="{border_sz}" w:space="0" w:color="{border_color}"/>'
                        )
                if parts:
                    cell_borders = f"<w:tcBorders>{''.join(parts)}</w:tcBorders>"
            text = "" if continuation else cell.text
            rtl = cell.direction == "rtl"
            bold = bool(cell.is_header or cell.row < grid.header_rows)
            para = para_fn(text, rtl, bold)
            tcs.append(
                f'<w:tc><w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{merge}{shd}{cell_borders}'
                f'<w:vAlign w:val="center"/></w:tcPr>{para}</w:tc>'
            )
        trs.append("<w:tr><w:trPr><w:cantSplit/></w:trPr>" + "".join(tcs) + "</w:tr>")

    bidi_visual = "<w:bidiVisual/>" if table_rtl else ""
    return (
        f'<w:tbl><w:tblPr>{bidi_visual}<w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
        f"<w:tblBorders>{borders_xml}</w:tblBorders><w:tblLayout w:type=\"fixed\"/>"
        f'<w:tblCellMar><w:top w:w="{top_m}" w:type="dxa"/><w:bottom w:w="{bottom_m}" w:type="dxa"/>'
        f'<w:left w:w="{left_m}" w:type="dxa"/><w:right w:w="{right_m}" w:type="dxa"/></w:tblCellMar>'
        f"</w:tblPr><w:tblGrid>{grid_cols}</w:tblGrid>{''.join(trs)}</w:tbl>"
    )


def _html_cell_style(cell: GridCell) -> str:
    parts: list[str] = []
    shading = _rgb_hex(cell.shading)
    if shading:
        parts.append(f"background-color:#{shading}")
    if cell.borders:
        for edge in BORDER_EDGES:
            style = str(cell.borders.get(edge, "")).lower()
            if style in ("none", "nil", "hidden"):
                parts.append(f"border-{edge}:none")
            elif style:
                parts.append(f"border-{edge}:1px solid #{BORDER_COLOR}")
    return ";".join(parts)


def html_table(
    grid: TableGrid,
    *,
    css_class: str = "",
    caption: str = "",
    include_data_grid: bool = True,
    table_id: str | None = None,
) -> str:
    """Render a canonical grid as a standalone RTL/LTR HTML table."""
    ordered = grid.validate()
    table_rtl = grid.direction == "rtl"
    widths = grid.col_widths if len(grid.col_widths) == grid.cols and all(w > 0 for w in grid.col_widths) else [1.0] * grid.cols
    total_w = sum(widths) or 1.0
    pct = [w * 100.0 / total_w for w in widths]
    col_order = list(reversed(pct)) if table_rtl else pct
    colgroup = "<colgroup>" + "".join(f'<col style="width:{p:.2f}%"/>' for p in col_order) + "</colgroup>"
    rows_html: list[str] = []
    for r in range(grid.rows):
        starts = [c for c in ordered if c.row == r]
        starts.sort(key=lambda c: -c.col if table_rtl else c.col)
        tds: list[str] = []
        for cell in starts:
            # Inherit the table direction (emitted on <table>) when the cell agrees with it;
            # only cells that may differ from the table direction carry an explicit dir.
            attrs = [] if cell.direction == ("rtl" if table_rtl else "ltr") else [f'dir="{cell.direction}"']
            if cell.rowspan > 1:
                attrs.append(f'rowspan="{cell.rowspan}"')
            if cell.colspan > 1:
                attrs.append(f'colspan="{cell.colspan}"')
            style = _html_cell_style(cell)
            if style:
                attrs.append(f'style="{escape(style, quote=True)}"')
            classes = []
            if cell.is_header or cell.row < grid.header_rows:
                classes.append("hdr")
            if any(f in ("unreadable", "unreadable_glyph", "needs_review") for f in cell.flags):
                classes.append("needs-review")
                attrs.append(f'data-flags="{escape(" ".join(cell.flags), quote=True)}"')
            if classes:
                attrs.append(f'class="{" ".join(classes)}"')
            attr_str = (" " + " ".join(attrs)) if attrs else ""
            tds.append(f"<td{attr_str}>{escape(cell.text)}</td>")
        rows_html.append("<tr>" + "".join(tds) + "</tr>")
    data_attr = ""
    if include_data_grid:
        payload = json.dumps(grid.to_dict(), ensure_ascii=False, separators=(",", ":"))
        data_attr = f" data-grid=\"{escape(payload, quote=True)}\""
    id_attr = f' id="{escape(table_id, quote=True)}"' if table_id else ""
    cls = f' class="{escape(css_class, quote=True)}"' if css_class else ""
    cap = f"<caption>{escape(caption)}</caption>" if caption else ""
    direction = "rtl" if table_rtl else "ltr"
    return (
        f'<table{id_attr}{cls} dir="{direction}"{data_attr}>{cap}{colgroup}'
        + "".join(rows_html)
        + "</table>"
    )


def table_from_block(obj: Any) -> TableGrid | None:
    """Return the canonical grid carried by a Block/FlowBlock/Asset, if valid and current.

    Legacy callers sometimes edit ``Asset.cells``/``Block.rows`` directly after the canonical
    ``table_grid`` was built.  When the stored legacy rows no longer match the grid, the grid
    is stale and is ignored so renderers/exports honour the edited legacy cells instead of
    silently dropping them.
    """
    raw = getattr(obj, "table_grid", None)
    if raw is None:
        return None
    try:
        grid = raw if isinstance(raw, TableGrid) else TableGrid.from_dict(raw)
    except (ValueError, TypeError):
        return None
    legacy = getattr(obj, "cells", None)
    if legacy is None:
        legacy = getattr(obj, "rows", None)
    if legacy:
        try:
            canonical_rows = grid.to_legacy_rows()[0]
        except (ValueError, TypeError):
            return None
        if [[str(c) for c in row] for row in legacy] != [[str(c) for c in row] for row in canonical_rows]:
            return None
    return grid


def grid_from_legacy(
    rows: Sequence[Sequence[str]],
    spans: Sequence[Sequence[Sequence[int]]] | None,
    *,
    direction: str = "rtl",
) -> TableGrid | None:
    if not rows:
        return None
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    if n_rows < 1 or n_cols < 1:
        return None
    return TableGrid.from_legacy_rows(
        rows,
        spans,
        (0.0, 0.0, float(n_cols), float(n_rows)),
        source="legacy",
        direction=direction,
    )


def table_review_entries(pages: Sequence[Any]) -> list[dict[str, object]]:
    """List unreadable/review-flagged cells across page assets for the manifest."""
    entries: list[dict[str, object]] = []
    review_flags = ("unreadable", "unreadable_glyph", "needs_review")
    for page in pages:
        for asset in getattr(page, "assets", ()):
            grid = table_from_block(asset)
            if grid is None:
                continue
            for cell in grid.cells:
                flags = [f for f in cell.flags if f in review_flags]
                if not flags:
                    continue
                entries.append(
                    {
                        "page": getattr(page, "name", ""),
                        "asset": getattr(asset, "file", ""),
                        "table_source": getattr(asset, "table_source", ""),
                        "row": cell.row,
                        "col": cell.col,
                        "rowspan": cell.rowspan,
                        "colspan": cell.colspan,
                        "text": cell.text,
                        "flags": flags,
                        "action": "review_required_no_autofill",
                    }
                )
    return entries


# ----------------------------------------------------------------------------- XLSX


def _xml_text(text: str) -> str:
    bad = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ufffe\uffff]")
    return escape(bad.sub("", text), {'"': "&quot;"})


def _col_letter(index: int) -> str:
    if index < 0:
        raise ValueError("column index must be >= 0")
    out = ""
    n = index + 1
    while n:
        n, rem = divmod(n - 1, 26)
        out = chr(65 + rem) + out
    return out


def _worksheet_xml(grid: TableGrid) -> bytes:
    ordered = grid.validate()
    table_rtl = grid.direction == "rtl"
    cols = grid.cols
    # Excel columns are always A.. left-to-right; with rightToLeft="1" column A displays on
    # the right.  Mirror RTL visual columns so visual layout matches the source table.
    def xcol(visual_col: int) -> int:
        return cols - 1 - visual_col if table_rtl else visual_col

    if len(grid.col_widths) == cols and all(w > 0 for w in grid.col_widths):
        col_widths = [max(8.0, round(float(w) / 6.0, 2)) for w in grid.col_widths]
    else:
        col_widths = [12.0] * cols
    # Excel <col min/max> uses physical column indexes 1..cols (A..); mirror for RTL.
    physical_widths = list(reversed(col_widths)) if table_rtl else col_widths
    col_xml = "".join(
        f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(physical_widths)
    )

    styles: list[dict[str, object]] = [{"default": True}]
    style_index: dict[tuple, int] = {}

    def style_id(cell: GridCell) -> int:
        bold = bool(cell.is_header or cell.row < grid.header_rows)
        fill = _rgb_hex(cell.shading)
        border = tuple(
            str(cell.borders.get(edge, "single")).lower() not in ("none", "nil", "hidden")
            if cell.borders
            else True
            for edge in BORDER_EDGES
        )
        key = (bold, fill, border, cell.direction)
        if key in style_index:
            return style_index[key]
        style_index[key] = len(styles)
        styles.append({"bold": bold, "fill": fill, "border": border, "direction": cell.direction})
        return style_index[key]

    rows_xml: list[str] = []
    merges: list[str] = []
    for r in range(grid.rows):
        cells = sorted((c for c in ordered if c.row == r), key=lambda c: xcol(c.col))
        row_height = None
        if len(grid.row_heights) == grid.rows and grid.row_heights[r] > 0:
            row_height = round(float(grid.row_heights[r]) * 0.75, 2)  # points -> px-ish
        r_attr = f' ht="{row_height}" customHeight="1"' if row_height else ""
        c_xml: list[str] = []
        for cell in cells:
            c0 = xcol(cell.col)
            c1 = xcol(cell.col + cell.colspan - 1)
            lo, hi = sorted((c0, c1))
            ref = f"{_col_letter(lo)}{r + 1}"
            sid = style_id(cell) if cell.colspan == 1 and cell.rowspan == 1 else style_id(cell)
            if cell.rowspan > 1 or cell.colspan > 1:
                merges.append(f'<mergeCell ref="{ref}:{_col_letter(hi)}{r + cell.rowspan}"/>')
            c_xml.append(
                f'<c r="{ref}" s="{sid}" t="inlineStr"><is><t xml:space="preserve">{_xml_text(cell.text)}</t></is></c>'
            )
        rows_xml.append(f'<row r="{r + 1}"{r_attr}>{"".join(c_xml)}</row>')

    # styles.xml
    fills = [None, "gray125"] + sorted({s["fill"] for s in styles if isinstance(s, dict) and s.get("fill")})
    fill_index = {None: 0, "gray125": 1}
    for idx, color in enumerate(fills[2:], start=2):
        fill_index[color] = idx
    borders: list[tuple[bool, bool, bool, bool]] = []
    for s in styles:
        if isinstance(s, dict) and not s.get("default"):
            b = s["border"]
            if b not in borders:
                borders.append(b)  # type: ignore[arg-type]
    border_index = {b: idx + 1 for idx, b in enumerate(borders)}
    fonts_xml = (
        "<fonts count=\"2\"><font><sz val=\"11\"/><name val=\"Calibri\"/></font>"
        '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
    )
    fills_xml = (
        f'<fills count="{len(fills)}"><fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        + "".join(
            f'<fill><patternFill patternType="solid"><fgColor rgb="FF{c}"/><bgColor indexed="64"/></patternFill></fill>'
            for c in fills[2:]
        )
        + "</fills>"
    )
    edges = ("left", "right", "top", "bottom")
    borders_xml = '<borders count="%d"><border><left/><right/><top/><bottom/><diagonal/></border>' % (len(borders) + 1)
    for b in borders:
        side_xml = "".join(
            f'<{edge} style="thin"><color rgb="FF{BORDER_COLOR}"/></{edge}>' if present else f"<{edge}/>"
            for edge, present in zip(edges, b)
        )
        borders_xml += f"<border>{side_xml}<diagonal/></border>"
    borders_xml += "</borders>"
    xfs = ['<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>']
    for s in styles[1:]:
        assert isinstance(s, dict)
        font_id = 1 if s["bold"] else 0
        fill_id = fill_index.get(s.get("fill"), 0)
        b_id = border_index.get(tuple(s["border"]), 0)  # type: ignore[arg-type]
        reading = 2 if s["direction"] == "rtl" else 1
        xfs.append(
            f'<xf numFmtId="0" fontId="{font_id}" fillId="{fill_id}" borderId="{b_id}" xfId="0" '
            f'applyFont="1" applyFill="1" applyBorder="1" applyAlignment="1">'
            f'<alignment horizontal="center" vertical="center" wrapText="1" readingOrder="{reading}"/></xf>'
        )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"{fonts_xml}{fills_xml}{borders_xml}"
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        f'<cellXfs count="{len(xfs)}">{"".join(xfs)}</cellXfs>'
        '<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>'
        "</styleSheet>"
    )
    rtl_attr = ' rightToLeft="1"' if table_rtl else ""
    merges_xml = (
        f'<mergeCells count="{len(merges)}">{"".join(merges)}</mergeCells>' if merges else ""
    )
    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f'<sheetViews><sheetView workbookViewId="0"{rtl_attr}/></sheetViews>'
        '<sheetFormatPr defaultRowHeight="18"/>'
        f"<cols>{col_xml}</cols>"
        f"<sheetData>{''.join(rows_xml)}</sheetData>{merges_xml}"
        '<pageMargins left="0.7" right="0.7" top="0.75" bottom="0.75" header="0.3" footer="0.3"/>'
        "</worksheet>"
    )
    return sheet_xml.encode("utf-8"), styles_xml.encode("utf-8")


def xlsx_bytes(sheets: Sequence[tuple[str, TableGrid]]) -> bytes:
    """Build a minimal multi-sheet XLSX workbook from canonical table grids."""
    if not sheets:
        sheets = [("Tables", TableGrid(
            rows=1, cols=1, cells=[GridCell(row=0, col=0, rowspan=1, colspan=1, box=(0, 0, 1, 1))],
            bbox=(0, 0, 1, 1), source="empty",
        ))]
    sheet_xmls: list[bytes] = []
    styles_xml = b""
    names: list[str] = []
    used_names: set[str] = set()
    for idx, (name, grid) in enumerate(sheets, start=1):
        raw = re.sub(r"[\[\]:*?/\\]", " ", name).strip() or f"Table {idx}"
        base = raw[:31]
        candidate = base
        n = 2
        while candidate in used_names:
            suffix = f" {n}"
            candidate = base[: max(1, 31 - len(suffix))] + suffix
            n += 1
        used_names.add(candidate)
        names.append(candidate)
        xml_bytes, styles_xml = _worksheet_xml(grid)
        sheet_xmls.append(xml_bytes)
    overrides = "".join(
        f'<Override PartName="/xl/worksheets/sheet{i}.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        for i in range(1, len(sheet_xmls) + 1)
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/styles.xml" '
        'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        f"{overrides}</Types>"
    )
    root_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
        'officeDocument" Target="xl/workbook.xml"/></Relationships>'
    )
    sheets_xml = "".join(
        f'<sheet name="{_xml_text(name)}" sheetId="{i}" r:id="rId{i}"/>' for i, name in enumerate(names, start=1)
    )
    workbook = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f"<sheets>{sheets_xml}</sheets></workbook>"
    )
    wb_rels = "".join(
        f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/'
        f'worksheet" Target="worksheets/sheet{i}.xml"/>'
        for i in range(1, len(sheet_xmls) + 1)
    )
    wb_rels += (
        f'<Relationship Id="rId{len(sheet_xmls) + 1}" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    )
    workbook_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f"{wb_rels}</Relationships>"
    )
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", root_rels)
        z.writestr("xl/workbook.xml", workbook)
        z.writestr("xl/_rels/workbook.xml.rels", workbook_rels)
        z.writestr("xl/styles.xml", styles_xml)
        for i, data in enumerate(sheet_xmls, start=1):
            z.writestr(f"xl/worksheets/sheet{i}.xml", data)
    return buffer.getvalue()


def xlsx_sheets_from_pages(pages: Sequence[Any]) -> list[tuple[str, TableGrid]]:
    """Collect every table asset (including empty forms) from pages for workbook export."""
    sheets: list[tuple[str, TableGrid]] = []
    counter = 0
    for page in pages:
        for asset in getattr(page, "assets", ()):
            if getattr(asset, "label", "") != "table":
                continue
            grid = table_from_block(asset)
            if grid is None:
                continue
            counter += 1
            pages_label = getattr(page, "name", f"p{counter}")
            sheets.append((f"{pages_label} T{counter}", grid))
    return sheets
