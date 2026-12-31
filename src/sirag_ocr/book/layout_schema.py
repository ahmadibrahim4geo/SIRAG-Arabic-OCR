"""Fixed layout taxonomy and relation schema for P03 (A23/A24).

The 20-class Heron/SiragOCR detector taxonomy in :mod:`sirag_ocr.book.layout_detector`
is kept stable (same names, same indexes, no re-ordering) and mapped onto the semantic
groups requested by the V4 plan.  Relations are stored separately from classes: reading
order edges, figure/table -> caption links and footnote -> reference links.  Nothing here
changes the detector weights or output tensor layout.

COCO category ids used by ``data/synth_turath_pages.py`` are 1-based (``index + 1``),
matching :func:`coco_categories`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .layout_detector import TURATH_LAYOUT_LABELS

LAYOUT_SCHEMA_VERSION = 1

#: Fixed class -> semantic group mapping.  Every detector label appears exactly once.
#: ``section_header`` is grouped with ``title`` (headings); the auxiliary Docling Heron
#: classes (form widgets, code, document index) are kept with their original indexes and
#: grouped as ``form``/``other`` rather than inventing new random classes.
LAYOUT_GROUP_FOR_CLASS: dict[str, str] = {
    "caption": "caption",
    "footnote": "footnote",
    "formula": "equation",
    "list_item": "list",
    "page_footer": "footer",
    "page_header": "header",
    "picture": "picture",
    "section_header": "title",
    "table": "table",
    "text": "text",
    "title": "title",
    "document_index": "other",
    "code": "other",
    "checkbox_selected": "form",
    "checkbox_unselected": "form",
    "form": "form",
    "key_value_region": "form",
    "matn": "matn",
    "sharh": "sharh",
    "marginalia": "marginalia",
}

#: Required semantic groups named by the V4 plan (A23).
REQUIRED_LAYOUT_GROUPS: tuple[str, ...] = (
    "title",
    "text",
    "list",
    "footnote",
    "header",
    "footer",
    "picture",
    "table",
    "equation",
    "caption",
    "matn",
    "sharh",
    "marginalia",
)
AUXILIARY_LAYOUT_GROUPS: tuple[str, ...] = ("form", "other")
ALL_LAYOUT_GROUPS: tuple[str, ...] = REQUIRED_LAYOUT_GROUPS + AUXILIARY_LAYOUT_GROUPS

#: Stable 0-based model output indexes (unchanged from ``TURATH_LAYOUT_LABELS``).
LAYOUT_CLASS_INDEX: dict[str, int] = {name: i for i, name in enumerate(TURATH_LAYOUT_LABELS)}

RELATION_TYPES: tuple[str, ...] = ("reading_order", "figure_caption", "footnote_reference")
RELATION_REQUIRED_KEYS = frozenset({"type", "source", "target"})
RELATION_ALLOWED_KEYS = RELATION_REQUIRED_KEYS | frozenset({"image_id", "confidence", "attrs"})
_CAPTION_SOURCE_CLASSES = frozenset({"picture", "table"})
_FOOTNOTE_TARGET_CLASSES = frozenset(
    {"text", "title", "section_header", "matn", "sharh", "marginalia", "caption", "table", "list_item"}
)


def _check_taxonomy() -> None:
    if tuple(LAYOUT_GROUP_FOR_CLASS) != TURATH_LAYOUT_LABELS:
        raise AssertionError("layout group mapping must cover TURATH_LAYOUT_LABELS in the same order")
    groups = set(LAYOUT_GROUP_FOR_CLASS.values())
    expected = set(ALL_LAYOUT_GROUPS)
    if groups != expected:
        raise AssertionError(f"layout groups mismatch: {sorted(groups ^ expected)}")


_check_taxonomy()


def coco_categories() -> list[dict[str, Any]]:
    """COCO category list with stable 1-based ids and the semantic group attached."""
    return [
        {"id": i + 1, "name": name, "group": LAYOUT_GROUP_FOR_CLASS[name], "model_index": i}
        for i, name in enumerate(TURATH_LAYOUT_LABELS)
    ]


def polygon_from_box(box: Sequence[float]) -> list[list[float]]:
    """Convert an axis-aligned ``(x0, y0, x1, y1)`` box to a 4-point CCW polygon."""
    if len(box) != 4:
        raise ValueError("bbox must have 4 coordinates (x0, y0, x1, y1)")
    x0, y0, x1, y1 = (float(v) for v in box)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("bbox must have positive width and height")
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def validate_polygon(polygon: Any, *, min_points: int = 3) -> list[list[float]]:
    if not isinstance(polygon, Sequence) or isinstance(polygon, (str, bytes)) or len(polygon) < min_points:
        raise ValueError(f"polygon must contain at least {min_points} [x, y] points")
    out: list[list[float]] = []
    for point in polygon:
        if (
            not isinstance(point, Sequence)
            or isinstance(point, (str, bytes))
            or len(point) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point)
        ):
            raise ValueError("polygon points must be [x, y] numeric pairs")
        out.append([float(point[0]), float(point[1])])
    return out


def validate_layout_relations(
    relations: Sequence[Mapping[str, Any]],
    elements: Mapping[str, str],
) -> None:
    """Validate relation records against ``elements`` (element id -> class label).

    Enforces relation types, endpoint classes per relation type, duplicate prevention,
    and acyclicity of reading-order edges per ``image_id`` (or overall when absent).
    """
    seen: set[tuple[str, str, str, Any]] = set()
    order_graph: dict[Any, dict[str, set[str]]] = {}
    for position, rel in enumerate(relations):
        if not isinstance(rel, Mapping):
            raise ValueError(f"relation[{position}] must be an object")
        keys = set(rel)
        missing = RELATION_REQUIRED_KEYS - keys
        extra = keys - RELATION_ALLOWED_KEYS
        if missing or extra:
            raise ValueError(f"relation[{position}] has invalid keys (missing={sorted(missing)}, extra={sorted(extra)})")
        kind = rel["type"]
        source = rel["source"]
        target = rel["target"]
        if kind not in RELATION_TYPES:
            raise ValueError(f"relation[{position}] has unknown type {kind!r}")
        if not isinstance(source, str) or source not in elements:
            raise ValueError(f"relation[{position}] source is not a known element id: {source!r}")
        if not isinstance(target, str) or target not in elements:
            raise ValueError(f"relation[{position}] target is not a known element id: {target!r}")
        if source == target:
            raise ValueError(f"relation[{position}] must link two distinct elements")
        image_id = rel.get("image_id")
        marker = (kind, source, target, image_id)
        if marker in seen:
            raise ValueError(f"duplicate relation {kind} {source} -> {target}")
        seen.add(marker)
        source_class = elements[source]
        target_class = elements[target]
        if source_class not in LAYOUT_GROUP_FOR_CLASS or target_class not in LAYOUT_GROUP_FOR_CLASS:
            raise ValueError(f"relation[{position}] references an unknown layout class")
        if kind == "figure_caption":
            if source_class not in _CAPTION_SOURCE_CLASSES or target_class != "caption":
                raise ValueError(
                    f"relation[{position}] figure_caption must link picture/table -> caption, "
                    f"got {source_class} -> {target_class}"
                )
        elif kind == "footnote_reference":
            if source_class != "footnote" or target_class not in _FOOTNOTE_TARGET_CLASSES:
                raise ValueError(
                    f"relation[{position}] footnote_reference must link footnote -> body block, "
                    f"got {source_class} -> {target_class}"
                )
        else:
            graph = order_graph.setdefault(image_id, {})
            graph.setdefault(source, set()).add(target)
            graph.setdefault(target, set())

    for image_id, graph in order_graph.items():
        state: dict[str, int] = {}

        def visit(node: str) -> None:
            mark = state.get(node, 0)
            if mark == 1:
                raise ValueError(f"reading_order contains a cycle for image {image_id!r}")
            if mark == 2:
                return
            state[node] = 1
            for nxt in graph.get(node, ()):
                visit(nxt)
            state[node] = 2

        for node in graph:
            visit(node)
