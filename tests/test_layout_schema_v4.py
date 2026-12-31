"""P03 A23/A25 tests: fixed layout taxonomy, relation schema, dedup and diacritic-only filter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from PIL import Image

from sirag_ocr.book.analyze import (
    Detections,
    Models,
    _auto_orient,
    _dedupe_box_indices,
    _drop_diacritic_only_detections,
    _hybrid_detection,
    _is_diacritic_only_text,
    analyze_page,
    detect,
)
from sirag_ocr.book.layout_detector import TURATH_LAYOUT_LABELS
from sirag_ocr.book.layout_schema import (
    ALL_LAYOUT_GROUPS,
    LAYOUT_CLASS_INDEX,
    LAYOUT_GROUP_FOR_CLASS,
    LAYOUT_SCHEMA_VERSION,
    RELATION_TYPES,
    REQUIRED_LAYOUT_GROUPS,
    coco_categories,
    polygon_from_box,
    validate_layout_relations,
    validate_polygon,
)
from sirag_ocr.ocr import Recognition


def test_layout_taxonomy_is_stable_and_covers_required_groups():
    assert LAYOUT_SCHEMA_VERSION == 1
    assert len(TURATH_LAYOUT_LABELS) == 20
    assert tuple(LAYOUT_GROUP_FOR_CLASS) == TURATH_LAYOUT_LABELS
    assert LAYOUT_CLASS_INDEX == {name: i for i, name in enumerate(TURATH_LAYOUT_LABELS)}
    assert set(REQUIRED_LAYOUT_GROUPS) <= set(LAYOUT_GROUP_FOR_CLASS.values())
    assert set(ALL_LAYOUT_GROUPS) == set(LAYOUT_GROUP_FOR_CLASS.values())
    # The requested plan groups map to fixed existing classes (no new random classes/order).
    assert LAYOUT_GROUP_FOR_CLASS["formula"] == "equation"
    assert LAYOUT_GROUP_FOR_CLASS["page_header"] == "header"
    assert LAYOUT_GROUP_FOR_CLASS["page_footer"] == "footer"
    assert LAYOUT_GROUP_FOR_CLASS["list_item"] == "list"
    assert LAYOUT_GROUP_FOR_CLASS["title"] == "title" and LAYOUT_GROUP_FOR_CLASS["section_header"] == "title"
    cats = coco_categories()
    assert [c["id"] for c in cats] == list(range(1, 21))
    assert [c["name"] for c in cats] == list(TURATH_LAYOUT_LABELS)
    assert [c["model_index"] for c in cats] == list(range(20))
    assert [c["group"] for c in cats] == [LAYOUT_GROUP_FOR_CLASS[n] for n in TURATH_LAYOUT_LABELS]


def test_layout_polygon_helpers():
    assert polygon_from_box((10, 20, 110, 60)) == [[10.0, 20.0], [110.0, 20.0], [110.0, 60.0], [10.0, 60.0]]
    assert validate_polygon([[0, 0], [10, 0], [10, 5]]) == [[0.0, 0.0], [10.0, 0.0], [10.0, 5.0]]
    with pytest.raises(ValueError, match="4 coordinates"):
        polygon_from_box((0, 0, 10))
    with pytest.raises(ValueError, match="positive width"):
        polygon_from_box((10, 0, 10, 5))
    with pytest.raises(ValueError, match="at least 3"):
        validate_polygon([[0, 0], [1, 1]])
    with pytest.raises(ValueError, match="numeric pairs"):
        validate_polygon([[0, 0], [1, True], [2, 2]])
    with pytest.raises(ValueError, match="numeric pairs"):
        validate_polygon([[0, 0], "xy", [2, 2]])


def test_layout_relations_validate_endpoints_and_cycles():
    elements = {
        "p1:t1": "text",
        "p1:h1": "title",
        "p1:p1": "picture",
        "p1:tbl1": "table",
        "p1:c1": "caption",
        "p1:f1": "footnote",
    }
    valid = [
        {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 1},
        {"type": "figure_caption", "source": "p1:p1", "target": "p1:c1", "image_id": 1},
        {"type": "figure_caption", "source": "p1:tbl1", "target": "p1:c1", "image_id": 1},
        {"type": "footnote_reference", "source": "p1:f1", "target": "p1:t1", "image_id": 1},
    ]
    validate_layout_relations(valid, elements)
    assert RELATION_TYPES == ("reading_order", "figure_caption", "footnote_reference")
    # Same reading order edge in two different images is not a duplicate.
    validate_layout_relations(
        [
            {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 1},
            {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 2},
        ],
        elements,
    )

    with pytest.raises(ValueError, match="unknown type"):
        validate_layout_relations([{"type": "random", "source": "p1:h1", "target": "p1:t1"}], elements)
    with pytest.raises(ValueError, match="not a known element id"):
        validate_layout_relations([{"type": "reading_order", "source": "missing", "target": "p1:t1"}], elements)
    with pytest.raises(ValueError, match="not a known element id"):
        validate_layout_relations([{"type": "reading_order", "source": "p1:h1", "target": "missing"}], elements)
    with pytest.raises(ValueError, match="distinct"):
        validate_layout_relations([{"type": "reading_order", "source": "p1:h1", "target": "p1:h1"}], elements)
    with pytest.raises(ValueError, match="duplicate relation"):
        validate_layout_relations(
            [
                {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 1},
                {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 1},
            ],
            elements,
        )
    with pytest.raises(ValueError, match="picture/table -> caption"):
        validate_layout_relations([{"type": "figure_caption", "source": "p1:t1", "target": "p1:c1"}], elements)
    with pytest.raises(ValueError, match="figure_caption must link"):
        validate_layout_relations([{"type": "figure_caption", "source": "p1:p1", "target": "p1:t1"}], elements)
    with pytest.raises(ValueError, match="footnote -> body block"):
        validate_layout_relations([{"type": "footnote_reference", "source": "p1:t1", "target": "p1:f1"}], elements)
    with pytest.raises(ValueError, match="footnote -> body block"):
        validate_layout_relations([{"type": "footnote_reference", "source": "p1:f1", "target": "p1:p1"}], elements)
    with pytest.raises(ValueError, match="cycle"):
        validate_layout_relations(
            [
                {"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "image_id": 1},
                {"type": "reading_order", "source": "p1:t1", "target": "p1:h1", "image_id": 1},
            ],
            elements,
        )
    with pytest.raises(ValueError, match="invalid keys"):
        validate_layout_relations(
            [{"type": "reading_order", "source": "p1:h1", "target": "p1:t1", "bogus": 1}], elements
        )


def test_dedupe_box_indices_geometry_and_digital_priority():
    b1 = (10.0, 10.0, 200.0, 40.0)
    b1_dup = (12.0, 11.0, 201.0, 40.0)
    b2 = (10.0, 80.0, 200.0, 110.0)
    # Same-source near duplicate removed, adjacent line kept.
    assert _dedupe_box_indices([b1, b1_dup, b2]) == [0, 2]
    # Mutual center containment (nested duplicate) removed.
    outer = (0.0, 0.0, 100.0, 100.0)
    inner = (30.0, 30.0, 70.0, 70.0)
    assert _dedupe_box_indices([outer, inner]) == [0]
    # Digital box wins over an overlapping OCR box even if listed later; result order stays original.
    assert _dedupe_box_indices([b1, b1_dup], ["ocr", "digital"]) == [1]
    # Digital/OCR boxes merely sharing no overlap are both kept.
    assert _dedupe_box_indices([b1, b2], ["digital", "ocr"]) == [0, 1]


def test_diacritic_only_detection_filter_keeps_alignment_and_marks():
    boxes = [(10.0, 10.0, 100.0, 40.0), (10.0, 50.0, 100.0, 80.0), (10.0, 90.0, 100.0, 120.0)]
    det = Detections(
        boxes=boxes,
        texts=["سَ", "َ", "\u0650\u064e"],
        visuals=["سَ", "َ", "\u0650\u064e"],
        english={0},
        regions=[],
        marks={1: "mark1", 2: "mark2"},
        sources=["digital", "ocr", "ocr"],
        confidences=[1.0, 0.6, 0.5],
    )
    assert _is_diacritic_only_text("َ") and _is_diacritic_only_text(" \u0650\u064e ")
    assert not _is_diacritic_only_text("")
    assert not _is_diacritic_only_text("   ")
    assert not _is_diacritic_only_text("سَ")
    assert not _is_diacritic_only_text("ـ")
    assert not _is_diacritic_only_text("-")
    assert not _is_diacritic_only_text("42")
    filtered = _drop_diacritic_only_detections(det)
    assert filtered.boxes == [boxes[0]]
    assert filtered.texts == ["سَ"]
    assert filtered.sources == ["digital"]
    assert filtered.confidences == [1.0]
    assert filtered.english == {0}
    assert filtered.marks == {}
    assert len(filtered.boxes) == len(filtered.texts) == len(filtered.visuals) == len(filtered.confidences)


class _Reader:
    def __init__(self, texts: list[str], confidence: float = 0.9):
        self.texts = texts
        self.confidence = confidence
        self.calls = 0

    def recognize(self, crops, **options):
        self.calls += 1
        return [Recognition(t, t, self.confidence) for t in self.texts[: len(crops)]]


class _Layout:
    def detect(self, image):
        return []


def test_detect_dedupes_boxes_and_drops_diacritic_only_line():
    b1 = (20.0, 20.0, 260.0, 60.0)
    b1_dup = (22.0, 21.0, 261.0, 60.0)
    b2 = (20.0, 100.0, 260.0, 140.0)
    reader = _Reader(["سَ", "\u064e"])
    models = SimpleNamespace(reader=reader, layout=_Layout(), english=None, lines=None)
    det = detect(models, Image.new("L", (320, 220), 255), boxes=[b1, b1_dup, b2])
    assert reader.calls == 1
    assert det.boxes == [b1]
    assert det.texts == ["سَ"]
    assert det.visuals == ["سَ"]
    assert det.sources == ["ocr"]
    assert det.confidences == [0.9]
    assert det.marks == {}


def test_hybrid_detection_prefers_digital_and_filters_diacritics():
    d_box = (20.0, 20.0, 260.0, 60.0)
    d_box_dup = (22.0, 21.0, 261.0, 60.0)
    r_box = (20.0, 100.0, 260.0, 140.0)
    extraction = SimpleNamespace(
        boxes=[d_box, d_box_dup],
        texts=["نص رقمي", "نص مكرر"],
        rejected_boxes=[d_box, r_box],
    )
    reader = _Reader(["\u064e"], confidence=0.8)
    models = SimpleNamespace(
        reader=reader,
        layout=_Layout(),
        english=None,
        lines=SimpleNamespace(detect=lambda pixels: [d_box, r_box]),
    )
    det = _hybrid_detection(models, Image.new("L", (320, 220), 255), extraction, "preserve")
    # Duplicate digital box dropped, overlapping detector/rejected OCR box skipped, diacritic-only OCR dropped.
    assert det.boxes == [d_box]
    assert det.texts == ["نص رقمي"]
    assert det.sources == ["digital"]
    assert det.confidences == [1.0]
    assert reader.calls == 1


def test_synthetic_reading_order_and_relation_labels():
    from data.synth_turath_pages import _synthetic_reading_order_key, _synthetic_relations

    records = [
        {"element_id": "p1:a1", "bbox": [10, 10, 580, 30], "reading_order": 1, "_label": "page_header"},
        {"element_id": "p1:a2", "bbox": [300, 60, 290, 80], "reading_order": 2, "_label": "matn"},
        {"element_id": "p1:a3", "bbox": [300, 160, 290, 140], "reading_order": 3, "_label": "sharh"},
        {"element_id": "p1:a4", "bbox": [300, 300, 290, 24], "reading_order": 4, "_label": "caption"},
        {"element_id": "p1:a5", "bbox": [300, 330, 290, 100], "reading_order": 5, "_label": "table"},
        {"element_id": "p1:a6", "bbox": [300, 460, 290, 120], "reading_order": 6, "_label": "picture"},
        {"element_id": "p1:a7", "bbox": [300, 590, 290, 24], "reading_order": 7, "_label": "caption"},
        {"element_id": "p1:a8", "bbox": [60, 60, 180, 240], "reading_order": 8, "_label": "marginalia"},
        {"element_id": "p1:a9", "bbox": [300, 650, 290, 60], "reading_order": 9, "_label": "footnote"},
        {"element_id": "p1:a10", "bbox": [10, 740, 580, 20], "reading_order": 10, "_label": "page_footer"},
    ]
    # Group ordering: header -> main column (top-to-bottom) -> marginalia -> footnote -> footer.
    keys = {r["element_id"]: _synthetic_reading_order_key(r["_label"], tuple(float(v) for v in (r["bbox"][0], r["bbox"][1], r["bbox"][0] + r["bbox"][2], r["bbox"][1] + r["bbox"][3]))) for r in records}
    assert keys["p1:a1"] < keys["p1:a2"] < keys["p1:a3"] < keys["p1:a4"] < keys["p1:a5"] < keys["p1:a6"] < keys["p1:a7"]
    assert keys["p1:a7"] < keys["p1:a8"] < keys["p1:a9"] < keys["p1:a10"]

    rels = _synthetic_relations(1, records)
    elements = {r["element_id"]: r["_label"] for r in records}
    validate_layout_relations(rels, elements)
    order = [r for r in rels if r["type"] == "reading_order"]
    assert [(r["source"], r["target"]) for r in order] == [
        ("p1:a1", "p1:a2"),
        ("p1:a2", "p1:a3"),
        ("p1:a3", "p1:a4"),
        ("p1:a4", "p1:a5"),
        ("p1:a5", "p1:a6"),
        ("p1:a6", "p1:a7"),
        ("p1:a7", "p1:a8"),
        ("p1:a8", "p1:a9"),
        ("p1:a9", "p1:a10"),
    ]
    captions = {(r["source"], r["target"]) for r in rels if r["type"] == "figure_caption"}
    assert captions == {("p1:a5", "p1:a4"), ("p1:a6", "p1:a7")}
    footnotes = [(r["source"], r["target"]) for r in rels if r["type"] == "footnote_reference"]
    assert footnotes == [("p1:a9", "p1:a3")]


def test_auto_orient_rotates_sideways_page_before_layout_and_ocr(monkeypatch):
    import numpy as np

    import sirag_ocr.book.analyze as az

    arr = np.full((600, 300), 255, dtype=np.uint8)
    arr[580:600, 0:20] = 0  # asymmetric marker distinguishes 90 vs 270 rotations
    gray = Image.fromarray(arr)
    rot90 = np.asarray(gray.transpose(Image.Transpose.ROTATE_90))
    rot270 = np.asarray(gray.transpose(Image.Transpose.ROTATE_270))
    horizontal = [(50.0, 120.0, 500.0, 160.0)]
    vertical = [(240.0, 50.0, 270.0, 550.0)]

    class _Lines:
        def detect(self, pixels):
            if pixels.shape == rot90.shape and np.array_equal(pixels, rot90):
                return list(horizontal)
            return list(vertical)

    seen_layout_sizes: list[tuple[int, int]] = []

    class _Layout:
        def detect(self, img):
            seen_layout_sizes.append(img.size)
            return []

    class _Reader:
        def recognize(self, crops, **options):
            return [Recognition("نص اختبار", "نص اختبار", 0.95) for _ in crops]

    class _Couplets:
        def pairs(self, *_args):
            return []

    models = SimpleNamespace(reader=_Reader(), lines=_Lines(), layout=_Layout(), english=None, couplets=_Couplets(), tables=None)
    out_img, out_boxes, angle = _auto_orient(models, gray)
    assert angle == 90
    assert out_img.size == (600, 300)
    assert out_boxes == horizontal

    monkeypatch.setattr(az, "_auto_orient", az._auto_orient)  # document real function is exercised
    result = analyze_page(Models(_Reader(), _Lines(), _Layout(), _Couplets()), "rot", gray)
    assert result.page.rotation == 90
    assert (result.page.width, result.page.height) == (600, 300)
    assert seen_layout_sizes == [(600, 300)]  # layout inference sees the already-oriented page
    assert [line.text for line in result.page.lines] == ["نص اختبار"]

    # 270 degrees is also recoverable when only the opposite rotation yields horizontal lines.
    class _Lines270(_Lines):
        def detect(self, pixels):
            if pixels.shape == rot270.shape and np.array_equal(pixels, rot270):
                return list(horizontal)
            return list(vertical)

    img270, boxes270, angle270 = _auto_orient(
        SimpleNamespace(reader=_Reader(), lines=_Lines270()), gray
    )
    assert angle270 == 270
    assert img270.size == (600, 300)
    assert boxes270 == horizontal
