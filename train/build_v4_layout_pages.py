"""Generate the V4 P03/A24 synthetic layout corpus (3,600 pages, 10 archetypes).

The generator reuses ``data/synth_turath_pages.py`` (fixed 20-class layout taxonomy,
polygons, reading order, figure-caption / footnote-reference relations) and adds:

* document-level splits: 18 synthetic documents x 20 pages per archetype, 14/2/2
  documents per archetype in train/val/test (2,800 / 400 / 400 pages total);
* ten archetypes, including the original five plus academic two-column, landscape map,
  index page, form page and an R-001-like landscape page with side tables;
* a deterministic isolated-glyph rendering fallback because the local Pillow build
  lacks libraqm (documented limitation: structural corpus, not a shaping benchmark).

This covers only the synthetic half of A24.  The 500-1,000 real human-labelled layout
pages from >=30 documents are NOT available locally; the P03 gate remains open.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.synth_turath_pages import (  # noqa: E402
    SYNTH_ARCHETYPES,
    TurathPageSynthesizer,
    build_page_annotations,
    _RAQM_AVAILABLE,
)
from sirag_ocr.book.layout_detector import TURATH_LAYOUT_LABELS  # noqa: E402
from sirag_ocr.book.layout_schema import (  # noqa: E402
    LAYOUT_SCHEMA_VERSION,
    coco_categories,
    validate_layout_relations,
)

FONT_PATH = Path("C:/Windows/Fonts/Amiri-Regular.ttf")
DEFAULT_SEED = 20261230
DOCS_PER_ARCHETYPE = 18
PAGES_PER_DOC = 20
TRAIN_DOCS_PER_ARCH = 14
VAL_DOCS_PER_ARCH = 2
TEST_DOCS_PER_ARCH = 2

_WORKER_SYNTH: TurathPageSynthesizer | None = None


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _worker_init() -> None:
    global _WORKER_SYNTH
    _WORKER_SYNTH = TurathPageSynthesizer(fonts_dir=None)


def _split_for_doc(doc_idx: int, docs_per_arch: int) -> str:
    if docs_per_arch != DOCS_PER_ARCHETYPE:
        # Generic split: 78/11/11 approximation by document, deterministic.
        n_train = max(1, round(docs_per_arch * TRAIN_DOCS_PER_ARCH / DOCS_PER_ARCHETYPE))
        n_val = max(1, round(docs_per_arch * VAL_DOCS_PER_ARCH / DOCS_PER_ARCHETYPE))
        if doc_idx < n_train:
            return "train"
        if doc_idx < n_train + n_val:
            return "val"
        return "test"
    if doc_idx < TRAIN_DOCS_PER_ARCH:
        return "train"
    if doc_idx < TRAIN_DOCS_PER_ARCH + VAL_DOCS_PER_ARCH:
        return "val"
    return "test"


def _render_document(task: dict[str, Any]) -> dict[str, Any]:
    """Render all pages of one synthetic document inside a worker process."""
    assert _WORKER_SYNTH is not None
    out_root = Path(task["out_root"])
    arch = task["archetype"]
    doc_idx = int(task["doc_idx"])
    pages_per_doc = int(task["pages_per_doc"])
    split = task["split"]
    seed = int(task["seed"])
    doc_id = f"{arch}_d{doc_idx:02d}"
    doc_seed = seed + SYNTH_ARCHETYPES.index(arch) * 100_000 + doc_idx * 1_000
    img_dir = out_root / split / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    label_to_id = {name: i + 1 for i, name in enumerate(TURATH_LAYOUT_LABELS)}

    pages: list[dict[str, Any]] = []
    for page_idx in range(pages_per_doc):
        rng = random.Random(doc_seed + page_idx)
        rgb, anns, rendered_arch = _WORKER_SYNTH.render_page(rng, archetype=arch, page_num=page_idx + 1)
        h, w = rgb.shape[:2]
        file_name = f"{doc_id}_p{page_idx:02d}.jpg"
        Image.fromarray(rgb).save(img_dir / file_name, quality=86)
        pages.append(
            {
                "archetype": rendered_arch,
                "doc_id": doc_id,
                "page_in_doc": page_idx,
                "file_name": file_name,
                "width": int(w),
                "height": int(h),
                "anns": anns,
            }
        )
    return {"split": split, "archetype": arch, "doc_id": doc_id, "pages": pages, "label_to_id": label_to_id}


def generate_corpus(
    out_root: Path,
    *,
    docs_per_archetype: int = DOCS_PER_ARCHETYPE,
    pages_per_doc: int = PAGES_PER_DOC,
    seed: int = DEFAULT_SEED,
    workers: int = 8,
    archetypes: list[str] | None = None,
) -> dict[str, Any]:
    out_root = Path(out_root)
    archetypes = list(archetypes or SYNTH_ARCHETYPES)
    missing = [a for a in archetypes if a not in SYNTH_ARCHETYPES]
    if missing:
        raise ValueError(f"unknown archetypes: {missing}")
    tasks: list[dict[str, Any]] = []
    for arch in archetypes:
        for doc_idx in range(docs_per_archetype):
            tasks.append(
                {
                    "out_root": str(out_root),
                    "archetype": arch,
                    "doc_idx": doc_idx,
                    "pages_per_doc": pages_per_doc,
                    "split": _split_for_doc(doc_idx, docs_per_archetype),
                    "seed": seed,
                }
            )
    for split in ("train", "val", "test"):
        (out_root / split / "images").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    results: list[dict[str, Any]] = []
    if workers <= 1:
        _worker_init()
        for i, task in enumerate(tasks, 1):
            results.append(_render_document(task))
            if i % 20 == 0 or i == len(tasks):
                print(f"[render] {i}/{len(tasks)} docs elapsed={time.time() - t0:.1f}s", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
            futures = [ex.submit(_render_document, task) for task in tasks]
            for i, fut in enumerate(as_completed(futures), 1):
                results.append(fut.result())
                if i % 20 == 0 or i == len(tasks):
                    print(f"[render] {i}/{len(tasks)} docs elapsed={time.time() - t0:.1f}s", flush=True)

    # Deterministic ordering independent of completion order.
    results.sort(key=lambda r: (r["split"], r["archetype"], r["doc_id"]))
    split_coco: dict[str, dict[str, Any]] = {}
    split_meta: dict[str, dict[str, Any]] = {}
    for split in ("train", "val", "test"):
        split_coco[split] = {
            "layout_schema_version": LAYOUT_SCHEMA_VERSION,
            "generator": "train/build_v4_layout_pages.py",
            "split": split,
            "split_unit": "document",
            "categories": coco_categories(),
            "images": [],
            "annotations": [],
            "relations": [],
            "reading_order_rule": (
                "page_header -> main body ordered by explicit column/sequence index then top-to-bottom "
                "(RTL ties) -> marginalia -> footnote -> page_footer"
            ),
            "relation_conventions": {
                "figure_caption": "caption linked to nearest horizontally overlapping picture/table within 4 caption heights",
                "footnote_reference": "footnote linked to nearest preceding main-text block above it (synthetic convention)",
            },
        }
        split_meta[split] = {
            "pages": 0,
            "documents": 0,
            "archetypes": {},
            "landscape_pages": 0,
            "portrait_pages": 0,
            "annotations": 0,
            "relations": {},
            "class_counts": {},
            "relation_count": 0,
            "relations_valid": False,
            "images_bytes": 0,
        }

    for split in ("train", "val", "test"):
        coco = split_coco[split]
        meta = split_meta[split]
        ann_id = 1
        all_elements: dict[str, str] = {}
        image_id = 1
        doc_ids: set[str] = set()
        for res in (r for r in results if r["split"] == split):
            doc_ids.add(res["doc_id"])
            label_to_id = res["label_to_id"]
            for page in res["pages"]:
                file_name = page["file_name"]
                coco["images"].append(
                    {
                        "id": image_id,
                        "file_name": file_name,
                        "width": page["width"],
                        "height": page["height"],
                        "archetype": page["archetype"],
                        "doc_id": page["doc_id"],
                        "page_in_doc": page["page_in_doc"],
                    }
                )
                records, elements, relations, next_ann_id = build_page_annotations(
                    image_id, page["anns"], ann_id, label_to_id
                )
                ann_id = next_ann_id
                all_elements.update(elements)
                coco["annotations"].extend(records)
                coco["relations"].extend(relations)
                meta["pages"] += 1
                meta["archetypes"][page["archetype"]] = meta["archetypes"].get(page["archetype"], 0) + 1
                if page["width"] > page["height"]:
                    meta["landscape_pages"] += 1
                else:
                    meta["portrait_pages"] += 1
                meta["annotations"] += len(records)
                for rec in records:
                    name = TURATH_LAYOUT_LABELS[int(rec["category_id"]) - 1]
                    meta["class_counts"][name] = meta["class_counts"].get(name, 0) + 1
                for rel in relations:
                    typ = rel["type"]
                    meta["relations"][typ] = meta["relations"].get(typ, 0) + 1
                meta["images_bytes"] += (out_root / split / "images" / file_name).stat().st_size
                image_id += 1
        validate_layout_relations(coco["relations"], all_elements)
        meta["relations_valid"] = True
        meta["documents"] = len(doc_ids)
        meta["relation_count"] = len(coco["relations"])
        ann_path = out_root / split / "annotations.json"
        ann_path.write_text(json.dumps(coco, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        coco["_annotation_sha256"] = sha256_file(ann_path)
        meta["annotation_sha256"] = coco["_annotation_sha256"]
        meta["annotation_bytes"] = ann_path.stat().st_size

    # Cross-split doc-id sanity check (document-level split guarantee).
    doc_sets = {}
    for split in ("train", "val", "test"):
        doc_sets[split] = {
            doc
            for doc in {img["doc_id"] for img in split_coco[split]["images"]}
        }
    overlap = (doc_sets["train"] & doc_sets["val"]) | (doc_sets["train"] & doc_sets["test"]) | (
        doc_sets["val"] & doc_sets["test"]
    )
    if overlap:
        raise RuntimeError(f"document-level split violated: {sorted(overlap)[:5]}")

    manifest = {
        "schema_version": 1,
        "generator": "train/build_v4_layout_pages.py",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "seed": seed,
        "total_pages": sum(split_meta[s]["pages"] for s in ("train", "val", "test")),
        "total_documents": sum(split_meta[s]["documents"] for s in ("train", "val", "test")),
        "pages_per_document": pages_per_doc,
        "docs_per_archetype": docs_per_archetype,
        "archetypes": archetypes,
        "document_level_split": True,
        "split_policy": (
            f"per archetype: first {TRAIN_DOCS_PER_ARCH} docs train, next {VAL_DOCS_PER_ARCH} val, "
            f"last {TEST_DOCS_PER_ARCH} test when docs_per_archetype={DOCS_PER_ARCHETYPE}; "
            "all pages of a synthetic document stay in exactly one split"
        ),
        "typography_note": (
            "Pillow lacks libraqm locally; Arabic is drawn as isolated letter forms with explicit "
            "per-glyph advances and benchmark UAX#9-like visual ordering. This is a structural layout "
            "corpus, not a shaping/typography benchmark."
            if not _RAQM_AVAILABLE
            else "libraqm available; Pillow RTL shaping used"
        ),
        "fallback_used": not _RAQM_AVAILABLE,
        "scripts_sha256": {
            "train/build_v4_layout_pages.py": sha256_file(Path(__file__)),
            "data/synth_turath_pages.py": sha256_file(ROOT / "data" / "synth_turath_pages.py"),
            "runs/v4/p04/bench_pdf.py": sha256_file(ROOT / "runs" / "v4" / "p04" / "bench_pdf.py"),
        },
        "font": str(FONT_PATH),
        "font_sha256": sha256_file(FONT_PATH) if FONT_PATH.exists() else None,
        "classes": list(TURATH_LAYOUT_LABELS),
        "splits": split_meta,
        "limitations": [
            "Synthetic only: A24 still requires 500-1,000 real human-labelled layout pages from >=30 documents.",
            "Arabic typography uses isolated unshaped glyphs (local Pillow has no libraqm); layout structure is exact but script shaping is not realistic.",
            "Split is document-level across 180 synthetic documents, but all pages come from the same procedural generator and 10 archetypes; no real-document domain shift is captured.",
            "Relations are synthetic conventions (footnote linked to nearest preceding body block, caption to nearest overlapping figure/table); not human-annotated.",
        ],
    }
    manifest["rendered_seconds"] = round(time.time() - t0, 1)
    manifest_path = out_root / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build V4 P03/A24 synthetic layout corpus (document-level splits).")
    parser.add_argument("--out", type=Path, default=Path("data/v4_layout"))
    parser.add_argument("--docs-per-archetype", type=int, default=DOCS_PER_ARCHETYPE)
    parser.add_argument("--pages-per-doc", type=int, default=PAGES_PER_DOC)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--archetypes", type=str, default="")
    args = parser.parse_args(argv)
    archetypes = [a.strip() for a in args.archetypes.split(",") if a.strip()] or None
    manifest = generate_corpus(
        args.out,
        docs_per_archetype=args.docs_per_archetype,
        pages_per_doc=args.pages_per_doc,
        seed=args.seed,
        workers=args.workers,
        archetypes=archetypes,
    )
    print(
        json.dumps(
            {
                "out": str(args.out),
                "total_pages": manifest["total_pages"],
                "total_documents": manifest["total_documents"],
                "splits": {
                    k: {
                        "pages": v["pages"],
                        "documents": v["documents"],
                        "annotations": v["annotations"],
                        "relation_count": v["relation_count"],
                        "landscape_pages": v["landscape_pages"],
                    }
                    for k, v in manifest["splits"].items()
                },
                "rendered_seconds": manifest.get("rendered_seconds"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
