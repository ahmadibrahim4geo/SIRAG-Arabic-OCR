"""Extract real line crops + text-layer labels from born-digital training PDFs.

The audited holdout (`data/v2_holdout_audited`) and the synthetic validation splits are kept
strictly out of training. The remaining real-domain supervision comes from PDFs in ``File Tisting``
that were NOT used for the audited holdout. For each sampled page the embedded PDF text layer is
grouped into visual lines using the same pipeline as ``train/build_holdout_audited.py``; each
candidate line crop is then verified by decoding it with one or two checkpoints: a text-layer label
is kept only when a checkpoint agrees with it within ``--max-edit-ratio`` normalized edits (and the
checkpoint confidence is at least ``--min-conf``). This filters broken text layers, wrong reading
order and glyph extraction artefacts while keeping real scanned-print line crops with trustworthy
labels.

Writes ``<out>/labels.tsv`` (``file<TAB>text``), PNG crops and ``<out>/extract_manifest.json``.
``--dry-run`` computes and prints statistics without writing crops. 5-gram leak gating against the
audited holdout, synthetic stress benchmark and circular draft is applied later in
``train/build_v3_pack.py``.

Usage:
    python train/extract_pdf_lines.py \
        --pdf-dir "File Tisting" --out data/v3_staging/pdf_real_train \
        --model v2_final=runs/v2_final/v2.onnx \
        --pages-per-pdf 60 --max-edit-ratio 0.03 --min-conf 0.78
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from build_holdout_audited import canonical_punctuation, edit_distance, extract_page_rows  # noqa: E402

from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label  # noqa: E402
from sirag_ocr.book.arabic_post import clean_arabic_text  # noqa: E402
from sirag_ocr.book.line_crop import line_crop  # noqa: E402
from sirag_ocr.book.source import iter_pages  # noqa: E402
from sirag_ocr.ocr import SiragOCR  # noqa: E402

VALID_SET = set(DEFAULT_ALPHABET)
AR_RE = re.compile(r"[\u0600-\u06FF]")
LAT_RE = re.compile(r"[A-Za-z]")
URL_RE = re.compile(r"https?://|www\.", re.IGNORECASE)


def _arabic_ratio(text: str) -> float:
    letters = [c for c in text if not c.isspace()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if AR_RE.match(c)) / len(letters)


def _valid_label(text: str) -> bool:
    if not text or len(text) < 12 or len(text) > 160:
        return False
    if URL_RE.search(text):
        return False
    if _arabic_ratio(text) < 0.45:
        return False
    if any(ch not in VALID_SET for ch in text):
        return False
    # Reject obvious text-layer duplication/extraction garbage.
    return not re.search(r"(.)\1\1\1", text)


def _select_pages(total: int, skip_first: int, pages_per_pdf: int, rng: random.Random, random_pages: bool) -> list[int]:
    available = list(range(skip_first + 1, total + 1))
    if not available:
        return []
    if random_pages:
        chosen = available if len(available) <= pages_per_pdf else sorted(rng.sample(available, pages_per_pdf))
    else:
        if len(available) <= pages_per_pdf:
            chosen = available
        else:
            step = len(available) / pages_per_pdf
            chosen = sorted({available[min(len(available) - 1, int((i + 0.5) * step))] for i in range(pages_per_pdf)})
    return chosen


def extract_candidates(
    pdf_path: Path,
    pages_per_pdf: int,
    skip_first: int,
    rng: random.Random,
    random_pages: bool,
) -> tuple[list[dict], Counter]:
    """Render sampled pages and return candidate line crops + text-layer labels."""
    stats: Counter[str] = Counter()
    candidates: list[dict] = []
    doc = pdfium.PdfDocument(str(pdf_path))
    try:
        total = len(doc)
        pages = _select_pages(total, skip_first, pages_per_pdf, rng, random_pages)
        stats["pdf_pages_total"] = total
        stats["pages_sampled"] = len(pages)
        if not pages:
            return candidates, stats
        for item, pno in zip(iter_pages(pdf_path, pages=pages), pages):
            gray = np.asarray(item.image.convert("L"))
            img_h, img_w = gray.shape
            try:
                rows = extract_page_rows(doc[pno - 1], img_w, img_h)
            except Exception:
                stats["page_text_errors"] += 1
                continue
            body = []
            for r in rows:
                text = normalize_label(canonical_punctuation(clean_arabic_text(r["text"])))
                x0, y0, x1, y1 = r["box"]
                if y0 < 0.06 * img_h or y1 > 0.97 * img_h:
                    continue
                if x0 < 6 or x1 > img_w - 6:
                    continue
                if not _valid_label(text):
                    stats["rows_rejected_label"] += 1
                    continue
                body.append({"box": r["box"], "text": text, "page": pno, "rtl": bool(r["rtl"])})
            if not body:
                continue
            boxes = [r["box"] for r in body]
            for r in body:
                crop = line_crop(gray, r["box"], neighbors=boxes)
                if crop is None or crop.ndim != 2 or crop.shape[0] < 10 or crop.shape[1] < 40:
                    stats["rows_rejected_crop"] += 1
                    continue
                if crop.shape[1] > 2048:
                    stats["rows_rejected_wide"] += 1
                    continue
                candidates.append({**r, "crop": crop, "pdf": pdf_path.name})
                stats["rows_candidate"] += 1
    finally:
        doc.close()
    return candidates, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf-dir", type=Path, default=Path("File Tisting"))
    parser.add_argument("--out", type=Path, default=Path("data/v3_staging/pdf_real_train"))
    parser.add_argument(
        "--model", action="append", required=True, help="name=path.onnx (repeatable; best agreement wins)"
    )
    parser.add_argument("--pages-per-pdf", type=int, default=60)
    parser.add_argument("--skip-first", type=int, default=14, help="skip cover/TOC pages")
    parser.add_argument("--max-edit-ratio", type=float, default=0.03)
    parser.add_argument("--min-conf", type=float, default=0.78)
    parser.add_argument("--keep-per-pdf", type=int, default=450)
    parser.add_argument("--max-total", type=int, default=1600)
    parser.add_argument(
        "--random-pages", action="store_true", help="random (seeded) page sample instead of even spread"
    )
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    models: list[tuple[str, Path]] = []
    for item in args.model:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"--model must be name=existing_path, got {item!r}")
        models.append((name, Path(path)))

    pdfs = sorted(args.pdf_dir.glob("*.pdf"))
    if not pdfs:
        parser.error(f"no PDFs in {args.pdf_dir}")
    rng = random.Random(args.seed)
    all_candidates: list[dict] = []
    per_pdf_extract: dict[str, dict] = {}
    for pdf in pdfs:
        cands, stats = extract_candidates(pdf, args.pages_per_pdf, args.skip_first, rng, args.random_pages)
        per_pdf_extract[pdf.name] = dict(stats)
        print(
            f"{pdf.name[:70]}: pages={stats['pages_sampled']}/{stats['pdf_pages_total']} candidates={len(cands)}",
            flush=True,
        )
        all_candidates.extend(cands)
    print(f"total candidates: {len(all_candidates)}", flush=True)
    if not all_candidates:
        parser.error("no candidate lines extracted from any PDF")

    # Decode all candidates with every checkpoint and keep the closest verification.
    crops = [c["crop"] for c in all_candidates]
    decoded: list[list[dict]] = []
    for name, path in models:
        t0 = time.perf_counter()
        ocr = SiragOCR(str(path))
        recs = ocr.recognize(crops, crop=False, split=False)
        decoded.append(
            [{"model": name, "text": normalize_label(r.text.strip()), "confidence": float(r.confidence)} for r in recs]
        )
        print(
            f"  decoded {len(recs)} candidates with {name} ({ocr.version}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    accepted_by_pdf: dict[str, list[tuple[dict, np.ndarray]]] = {}
    reject_reasons: Counter[str] = Counter()
    model_wins: Counter[str] = Counter()
    ratios: list[float] = []
    confs: list[float] = []
    for i, c in enumerate(all_candidates):
        best = None
        for d in decoded:
            rec = d[i]
            denom = max(1, len(c["text"]))
            ratio = edit_distance(rec["text"], c["text"]) / denom
            if best is None or ratio < best["ratio"]:
                best = {"model": rec["model"], "ratio": ratio, "confidence": rec["confidence"], "pred": rec["text"]}
        assert best is not None
        if best["ratio"] > args.max_edit_ratio:
            reject_reasons["edit_ratio"] += 1
            continue
        if best["confidence"] < args.min_conf:
            reject_reasons["low_confidence"] += 1
            continue
        c2 = {
            **{k: v for k, v in c.items() if k != "crop"},
            "ratio": round(best["ratio"], 4),
            "confidence": round(best["confidence"], 4),
            "verified_by": best["model"],
        }
        accepted_by_pdf.setdefault(c["pdf"], []).append((c2, c["crop"]))
        ratios.append(best["ratio"])
        confs.append(best["confidence"])
        model_wins[best["model"]] += 1

    # Deterministic per-PDF cap, evenly spaced across accepted rows.
    kept: list[tuple[dict, np.ndarray]] = []
    for _pdf_name, rows in accepted_by_pdf.items():
        rows = sorted(rows, key=lambda item: (item[0]["page"], item[0]["box"][1], item[0]["box"][0]))
        if len(rows) > args.keep_per_pdf:
            step = len(rows) / args.keep_per_pdf
            rows = [rows[min(len(rows) - 1, int((i + 0.5) * step))] for i in range(args.keep_per_pdf)]
        kept.extend(rows)
    if len(kept) > args.max_total:
        step = len(kept) / args.max_total
        kept = [kept[min(len(kept) - 1, int((i + 0.5) * step))] for i in range(args.max_total)]

    stats_summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pdf_dir": str(args.pdf_dir),
        "models": [{"name": n, "path": str(p)} for n, p in models],
        "policy": {
            "pages_per_pdf": args.pages_per_pdf,
            "skip_first": args.skip_first,
            "random_pages": args.random_pages,
            "max_edit_ratio": args.max_edit_ratio,
            "min_conf": args.min_conf,
            "keep_per_pdf": args.keep_per_pdf,
            "max_total": args.max_total,
            "label_source": "embedded PDF text layer, verified by OCR checkpoint agreement",
        },
        "per_pdf_extract": per_pdf_extract,
        "candidates_total": len(all_candidates),
        "reject_reasons": dict(reject_reasons),
        "verified_by_model": dict(model_wins),
        "accepted_before_caps": sum(len(v) for v in accepted_by_pdf.values()),
        "accepted_after_caps": len(kept),
        "mean_edit_ratio": round(float(np.mean(ratios)), 5) if ratios else None,
        "mean_confidence": round(float(np.mean(confs)), 4) if confs else None,
        "by_pdf": {k: len(v) for k, v in accepted_by_pdf.items()},
    }
    print(
        json.dumps(
            {k: v for k, v in stats_summary.items() if k not in ("per_pdf_extract",)}, ensure_ascii=False, indent=2
        ),
        flush=True,
    )
    if args.dry_run:
        return 0

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("pdf_*.png"):
        old.unlink()
    rows_tsv: list[str] = []
    for idx, (meta, crop) in enumerate(kept):
        fname = f"pdf_{idx:06d}.png"
        Image.fromarray(crop).save(out / fname)
        rows_tsv.append(f"{fname}\t{meta['text']}")
    (out / "labels.tsv").write_text("\n".join(rows_tsv) + "\n", encoding="utf-8")
    stats_summary["written"] = len(rows_tsv)
    (out / "extract_manifest.json").write_text(
        json.dumps(stats_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {len(rows_tsv)} real PDF lines -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
