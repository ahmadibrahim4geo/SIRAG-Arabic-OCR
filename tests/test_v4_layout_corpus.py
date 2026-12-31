"""P03/A24 tests: synthetic layout corpus generator (10 archetypes, document-level split)."""

from __future__ import annotations

import json
import random

import numpy as np
from PIL import Image, ImageDraw

from data.synth_turath_pages import (
    SYNTH_ARCHETYPES,
    BoxAnn,
    RasterFont,
    TurathPageSynthesizer,
    _draw_rtl_block,
    build_page_annotations,
)
from sirag_ocr.book.layout_detector import TURATH_LAYOUT_LABELS
from sirag_ocr.book.layout_schema import validate_layout_relations


def test_split_policy_is_document_level():
    from train.build_v4_layout_pages import _split_for_doc

    names = [_split_for_doc(i, 18) for i in range(18)]
    assert names.count("train") == 14
    assert names.count("val") == 2
    assert names.count("test") == 2
    assert names[0] == "train" and names[-1] == "test"
    # Generic sizes still produce a deterministic partition.
    small = [_split_for_doc(i, 3) for i in range(3)]
    assert small[0] == "train" and small[-1] != "train"


def test_ten_archetypes_render_inside_bounds_without_libraqm():
    synth = TurathPageSynthesizer(fonts_dir=None)
    assert len(SYNTH_ARCHETYPES) == 10
    seen_labels: set[str] = set()
    for idx, arch in enumerate(SYNTH_ARCHETYPES):
        rng = random.Random(2000 + idx)
        rgb, anns, rendered = synth.render_page(rng, archetype=arch, page_num=idx + 1)
        assert rendered == arch
        h, w = rgb.shape[:2]
        assert rgb.ndim == 3 and rgb.shape[2] == 3
        # ink present
        assert float(np.asarray(rgb).mean()) < 254.5
        assert anns, arch
        for a in anns:
            x0, y0, x1, y1 = a.box
            assert a.label in TURATH_LAYOUT_LABELS, (arch, a.label)
            assert 0 <= x0 < x1 <= w + 0.5, (arch, a.label, a.box, w)
            assert 0 <= y0 < y1 <= h + 0.5, (arch, a.label, a.box, h)
            seen_labels.add(a.label)
    # Landscape archetypes produce landscape canvases; the rest are portrait.
    for arch in ("map_landscape", "landscape_tables"):
        rng = random.Random(3000 + SYNTH_ARCHETYPES.index(arch))
        rgb, anns, _ = synth.render_page(rng, archetype=arch, page_num=1)
        assert rgb.shape[1] > rgb.shape[0], arch
        labels = [a.label for a in anns]
        if arch == "map_landscape":
            assert "picture" in labels and "caption" in labels
        if arch == "landscape_tables":
            assert labels.count("table") == 3
            assert "caption" in labels and "title" in labels
    for arch in ("matn_sharh", "academic_two_column", "index_page", "form_page", "table_figure"):
        labels = set()
        rng = random.Random(3100 + SYNTH_ARCHETYPES.index(arch))
        for _ in range(3):
            _, anns, _ = synth.render_page(rng, archetype=arch, page_num=1)
            labels.update(a.label for a in anns)
        if arch == "academic_two_column":
            assert {"section_header", "text", "picture", "caption"} <= labels
        if arch == "index_page":
            assert "document_index" in labels
        if arch == "form_page":
            assert "form" in labels and "section_header" in labels
        if arch == "table_figure":
            assert {"table", "picture", "caption"} <= labels
    # Every archetype contributes page_header/footer or specialized classes without crashing.
    assert {"page_header", "page_footer", "text", "table", "picture", "caption"} <= seen_labels


def test_long_heading_shrinks_inside_block():
    img = Image.new("RGB", (500, 200), "white")
    draw = ImageDraw.Draw(img)
    font = RasterFont("C:/Windows/Fonts/Amiri-Regular.ttf", 40)
    long_heading = "الباب الأول في أصول القراءة والتشكيل والجداول والخرائط والوثائق"
    box, _ = _draw_rtl_block(draw, [long_heading], font, 100, 400, 20, 180, align="center")
    assert box is not None
    x0, _y0, x1, _y1 = box
    assert x0 >= 100 - 1e-6
    assert x1 <= 400 + 1e-6


def test_build_page_annotations_reading_order_and_relations():
    label_to_id = {name: i + 1 for i, name in enumerate(TURATH_LAYOUT_LABELS)}
    anns = [
        BoxAnn("page_header", (100.0, 20.0, 500.0, 46.0), order_col=0),
        BoxAnn("text", (300.0, 80.0, 540.0, 220.0), order_col=1),  # right column
        BoxAnn("text", (60.0, 80.0, 280.0, 220.0), order_col=2),  # left column
        BoxAnn("table", (60.0, 260.0, 540.0, 420.0), order_col=3),
        BoxAnn("caption", (60.0, 430.0, 540.0, 456.0), order_col=4),
        BoxAnn("footnote", (60.0, 500.0, 540.0, 560.0), order_col=5),
        BoxAnn("page_footer", (100.0, 620.0, 500.0, 644.0), order_col=6),
    ]
    records, elements, relations, next_id = build_page_annotations(7, anns, 1, label_to_id)
    assert next_id == len(anns) + 1
    by_order = sorted(records, key=lambda r: r["reading_order"])
    assert [r["reading_order"] for r in by_order] == list(range(1, len(anns) + 1))
    # Explicit order_col drives order: header, right col, left col, table, caption, footnote, footer.
    assert [TURATH_LAYOUT_LABELS[r["category_id"] - 1] for r in by_order] == [
        "page_header",
        "text",
        "text",
        "table",
        "caption",
        "footnote",
        "page_footer",
    ]
    assert by_order[1]["bbox"][0] > by_order[2]["bbox"][0]  # right column before left column
    for r in records:
        assert "_label" not in r and "_order_col" not in r
        assert len(r["polygon"]) == 4
    validate_layout_relations(relations, elements)
    order_edges = [(r["source"], r["target"]) for r in relations if r["type"] == "reading_order"]
    ids = [r["element_id"] for r in by_order]
    assert order_edges == list(zip(ids, ids[1:]))
    assert {(r["source"], r["target"]) for r in relations if r["type"] == "figure_caption"} == {
        (by_order[3]["element_id"], by_order[4]["element_id"])
    }


def test_generate_small_corpus_shares_no_documents_across_splits(tmp_path):
    from train.build_v4_layout_pages import generate_corpus

    out = tmp_path / "layout_small"
    manifest = generate_corpus(
        out,
        archetypes=["index_page", "form_page", "landscape_tables"],
        docs_per_archetype=3,
        pages_per_doc=1,
        seed=7,
        workers=1,
    )
    assert manifest["total_pages"] == 9
    assert manifest["fallback_used"] is True
    docs: dict[str, set[str]] = {}
    for split in ("train", "val", "test"):
        coco = json.loads((out / split / "annotations.json").read_text(encoding="utf-8"))
        docs[split] = {img["doc_id"] for img in coco["images"]}
        assert manifest["splits"][split]["relations_valid"] is True
        if coco["images"]:
            for img in coco["images"]:
                assert (out / split / "images" / img["file_name"]).exists()
    assert not (docs["train"] & docs["val"])
    assert not (docs["train"] & docs["test"])
    assert not (docs["val"] & docs["test"])
    assert (out / "manifest.json").exists()
