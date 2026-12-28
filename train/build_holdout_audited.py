"""Prepare and finalize a visually audited line-level holdout from a clean digital PDF.

The source book is rendered to page images, its embedded Unicode text layer is extracted at
character level and grouped into visual lines with run-order repair, line crops are saved, and
contact sheets (crop + draft label) are rendered for line-by-line visual review. Corrections made
during that review are recorded in ``audit/audit_corrections.json`` and applied by ``finalize``.

The audit is performed by an AI agent reviewing every line crop against the printed page; it is
not independent human ground truth. This limitation is written into ``manifest.json``.

Usage:
    python train/build_holdout_audited.py prepare  --out data/v2_holdout_audited
    python train/build_holdout_audited.py finalize --out data/v2_holdout_audited
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw

try:
    from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
from sirag_ocr.book.arabic_post import clean_arabic_text  # noqa: E402
from sirag_ocr.book.line_crop import line_crop  # noqa: E402
from sirag_ocr.book.source import iter_pages  # noqa: E402
from sirag_ocr.ocr import SiragOCR  # noqa: E402

SOURCE_PDF = Path(r"D:\Studying\السنة -4\الدراسة الميدانية - بشري\دعلاء\باقي الكتب\الصناعات الحرفية في العراق.pdf")
SOURCE_TITLE = "الصناعات الحرفية في العراق (مجلة كلية بغداد للعلوم الاقتصادية الجامعة، العدد 28)"
DEV_PAGES = (4, 5, 6)
TEST_PAGES = (3, 8, 10, 14, 16, 18, 19, 22)
DEFAULT_V2_ONNX = ROOT / "runs" / "v2_final" / "v2.onnx"
SHEET_COLS_WIDTH = 1340
ROWS_PER_SHEET = 15

WS = re.compile(r"\s+")
AR_RE = re.compile(r"[\u0600-\u06FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
MARK_AFTER_LETTER_RE = re.compile(r"([\u0621-\u064A\u0671-\u06D3])\s+([\u064B-\u065F\u0670])")
PUNCT_BEFORE_SPACE_RE = re.compile(r"\s+([.,:;!?،؛)\]}])")
PUNCT_AFTER_SPACE_RE = re.compile(r"([(\[{])\s+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_punctuation(text: str) -> str:
    """Single spaces, no space before closing/standard punctuation, no space inside brackets."""
    text = WS.sub(" ", text).strip()
    text = MARK_AFTER_LETTER_RE.sub(r"\1\2", text)
    text = PUNCT_BEFORE_SPACE_RE.sub(r"\1", text)
    text = PUNCT_AFTER_SPACE_RE.sub(r"\1", text)
    return text


def extract_page_rows(page, img_w: int, img_h: int):
    """Extract visual text lines from one PDF page's embedded text layer (char-level)."""
    pw, ph = page.get_size()
    tp = page.get_textpage()
    try:
        n = tp.count_chars()
        text = tp.get_text_range()
        sx, sy = img_w / pw, img_h / ph
        items = []
        seg = 0
        for i in range(min(n, len(text))):
            ch = text[i]
            if ch in ("\r", "\n"):
                seg += 1
                continue
            left, bottom, right, top = tp.get_charbox(i)
            x0, x1 = left * sx, right * sx
            y0, y1 = (ph - top) * sy, (ph - bottom) * sy
            items.append(
                dict(
                    i=i,
                    seg=seg,
                    ch=ch,
                    x0=x0,
                    y0=y0,
                    x1=x1,
                    y1=y1,
                    w=x1 - x0,
                    h=y1 - y0,
                    cy=(y0 + y1) / 2,
                )
            )
    finally:
        tp.close()

    hs = [it["h"] for it in items if it["h"] >= 8 and not it["ch"].isspace()]
    hm = float(np.median(hs)) if hs else 30.0
    anchors = [it for it in items if it["h"] >= 0.35 * hm and not it["ch"].isspace()]
    anchors.sort(key=lambda it: (it["cy"], -it["x0"]))
    lines = []
    for it in anchors:
        cy = it["cy"]
        target = None
        for ln in lines[-5:]:
            ov = min(it["y1"], ln["y1"]) - max(it["y0"], ln["y0"])
            if abs(cy - ln["cy"]) <= 0.48 * hm or ov > 0.45 * min(it["h"], ln["h"]):
                target = ln
                break
        if target is None:
            lines.append(dict(cy=cy, y0=it["y0"], y1=it["y1"], h=it["h"], chars=[it]))
        else:
            target["chars"].append(it)
            target["cy"] = float(np.mean([c["cy"] for c in target["chars"] if c["h"] >= 0.35 * hm]))
            target["y0"] = min(target["y0"], it["y0"])
            target["y1"] = max(target["y1"], it["y1"])
            target["h"] = target["y1"] - target["y0"]

    assigned = {c["i"] for ln in lines for c in ln["chars"]}
    for it in items:
        if it["i"] in assigned:
            continue
        best_ln, best_d = None, 1e9
        for ln in lines:
            if it["y1"] < ln["y0"]:
                d = ln["y0"] - it["y1"]
            elif it["y0"] > ln["y1"]:
                d = it["y0"] - ln["y1"]
            else:
                d = 0.0
            d += 0.1 * abs(it["cy"] - ln["cy"])
            if d < best_d:
                best_d, best_ln = d, ln
        if best_ln is not None and best_d <= 0.75 * hm:
            best_ln["chars"].append(it)

    out = []
    for ln in sorted(lines, key=lambda x: x["cy"]):
        cs = ln["chars"]
        non_space = [c for c in cs if not c["ch"].isspace()]
        if not non_space:
            continue
        runs: dict[int, list[dict]] = {}
        for c in cs:
            runs.setdefault(c["seg"], []).append(c)
        run_list = []
        for seg_id, rcs in runs.items():
            rcs_sorted = sorted(rcs, key=lambda c: c["i"])
            rtext = "".join(c["ch"] for c in rcs_sorted)
            if not rtext.strip():
                continue
            rvis = [c for c in rcs if not c["ch"].isspace()] or rcs
            run_list.append(
                dict(
                    seg=seg_id,
                    text=rtext,
                    x0=min(c["x0"] for c in rvis),
                    x1=max(c["x1"] for c in rvis),
                )
            )
        ar_count = sum(1 for c in cs if AR_RE.match(c["ch"]))
        lat_count = sum(1 for c in cs if LATIN_RE.match(c["ch"]))
        rtl = ar_count >= lat_count and ar_count > 0
        if rtl:
            run_list.sort(key=lambda r: -r["x1"])
        else:
            run_list.sort(key=lambda r: r["x0"])
        raw_text = " ".join(r["text"].strip() for r in run_list if r["text"].strip())
        text_clean = canonical_punctuation(clean_arabic_text(raw_text))
        xs0 = [c["x0"] for c in non_space]
        xs1 = [c["x1"] for c in non_space]
        ys0 = [c["y0"] for c in non_space]
        ys1 = [c["y1"] for c in non_space]
        out.append(
            dict(
                box=(min(xs0), min(ys0), max(xs1), max(ys1)),
                text=text_clean,
                n_runs=len(run_list),
                runs=[r["text"] for r in run_list],
                rtl=rtl,
            )
        )
    return out


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def _qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    return app


def render_label_rgb(text: str, width: int, font_px: int = 19, rtl: bool = True) -> np.ndarray:
    from PySide6.QtCore import QRect, Qt
    from PySide6.QtGui import QColor, QFont, QImage, QPainter

    height = 40
    img = QImage(width, height, QImage.Format_RGB32)
    img.fill(Qt.white)
    p = QPainter(img)
    font = QFont("Tahoma", font_px)
    font.setPixelSize(font_px)
    p.setFont(font)
    p.setPen(QColor(0, 0, 0))
    align = (Qt.AlignRight if rtl else Qt.AlignLeft) | Qt.AlignVCenter
    p.drawText(QRect(4, 2, width - 8, height - 4), align, text)
    p.end()
    arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((height, width, 4))[:, :, :3].copy()
    return arr


def build_sheet(rows: list[dict], out_path: Path) -> None:
    from sirag_ocr.ocr import preprocess  # noqa: F401  (ensures cv2 stack availability)

    width = SHEET_COLS_WIDTH
    margin_left = 90
    blocks = []
    for r in rows:
        pil = Image.open(r["crop_path"]).convert("L")
        if pil.width > width - margin_left - 8:
            ratio = (width - margin_left - 8) / pil.width
            pil = pil.resize((width - margin_left - 8, max(1, round(pil.height * ratio))), Image.LANCZOS)
        crop_rgb = np.stack([np.asarray(pil)] * 3, axis=-1)
        label_rgb = render_label_rgb(r["draft_text"], width - 100, font_px=19, rtl=bool(r["rtl"]))
        blocks.append((r["id"], crop_rgb, label_rgb))
    height = sum(max(46, b[1].shape[0]) + 46 for b in blocks) + 16
    sheet = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    y = 8
    for rid, crop_rgb, label_rgb in blocks:
        draw.text((8, y + 4), rid, fill=(170, 0, 0))
        crop_im = Image.fromarray(crop_rgb)
        sheet.paste(crop_im, (margin_left, y))
        y2 = y + max(crop_im.height, 44) + 2
        sheet.paste(Image.fromarray(label_rgb), (0, y2))
        draw.line([(0, y2 + 40), (width, y2 + 40)], fill=(210, 210, 210))
        y = y2 + 46
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def cmd_prepare(args) -> int:
    src = Path(args.source_pdf)
    out = Path(args.out)
    if not src.is_file():
        raise SystemExit(f"source PDF missing: {src}")
    if out.exists():
        shutil.rmtree(out)
    for sub in ("dev", "test", "audit/sheets", "audit/excluded", "source"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    src_copy = out / "source" / src.name
    shutil.copy2(src, src_copy)
    src_sha = sha256_file(src)
    _qt_app()

    v2 = SiragOCR(str(args.v2_onnx)) if args.v2_onnx and Path(args.v2_onnx).is_file() else None
    doc = pdfium.PdfDocument(str(src))
    rows: list[dict] = []
    try:
        for pno in list(DEV_PAGES) + list(TEST_PAGES):
            split = "dev" if pno in DEV_PAGES else "test"
            item = next(iter_pages(src, pages=[pno]))
            gray = np.asarray(item.image.convert("L"))
            img_h, img_w = gray.shape
            extracted = extract_page_rows(doc[pno - 1], img_w, img_h)
            body = [r for r in extracted if r["box"][1] >= 160 and len(r["text"].strip()) >= 8]
            boxes = [r["box"] for r in body]
            crops = [line_crop(gray, r["box"], neighbors=boxes) for r in body]
            page_rows = []
            for i, (r, crop) in enumerate(zip(body, crops)):
                rid = f"p{pno:02d}_{i:02d}"
                crop_path = out / split / f"{rid}.png"
                Image.fromarray(crop).save(crop_path)
                page_rows.append(
                    dict(
                        id=rid,
                        split=split,
                        page=pno,
                        line_index_in_page=i,
                        box=[round(v, 2) for v in r["box"]],
                        draft_text=r["text"],
                        n_runs=r["n_runs"],
                        runs=r["runs"],
                        rtl=bool(r["rtl"]),
                        crop=str(crop_path),
                        width=int(crop.shape[1]) if crop.ndim == 2 else int(crop.shape[1]),
                        height=int(crop.shape[0]),
                    )
                )
            valid = [pr for pr in page_rows if pr["width"] >= 24 and pr["height"] >= 8]
            if v2 is not None and valid:
                recs = v2.recognize([np.asarray(Image.open(pr["crop"])) for pr in valid], crop=False, split=False)
                for pr, rec in zip(valid, recs):
                    pr["v2_pred"] = normalize_label(rec.text.strip())
                    pr["v2_conf"] = float(rec.confidence)
                    pr["edit_v2_vs_draft"] = edit_distance(pr["v2_pred"], normalize_label(pr["draft_text"]))
            for pr in page_rows:
                pr.setdefault("v2_pred", "")
                pr.setdefault("v2_conf", 0.0)
                pr.setdefault("edit_v2_vs_draft", -1)
            rows.extend(page_rows)
            print(
                f"page {pno:2d} ({split}): rows={len(page_rows)} chars={sum(len(r['draft_text']) for r in page_rows)}",
                flush=True,
            )
    finally:
        doc.close()

    # Backfill p04_00 etc. fields used by sheet builder
    draft_rows = []
    for r in rows:
        rr = dict(r)
        rr["draft_text"] = r["draft_text"]
        rr["crop_path"] = r["crop"]
        draft_rows.append(rr)
    (out / "audit" / "draft_rows.json").write_text(
        json.dumps(draft_rows, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    for split in ("dev", "test"):
        sub = [r for r in draft_rows if r["split"] == split]
        n_sheets = (len(sub) + ROWS_PER_SHEET - 1) // ROWS_PER_SHEET
        for s in range(n_sheets):
            chunk = sub[s * ROWS_PER_SHEET : (s + 1) * ROWS_PER_SHEET]
            sheet_path = out / "audit" / "sheets" / f"{split}_{s + 1:02d}.png"
            build_sheet(chunk, sheet_path)
            print(f"sheet {sheet_path.name}: {chunk[0]['id']}..{chunk[-1]['id']}")

    meta = {
        "schema_version": 1,
        "prepared_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_pdf": str(src),
        "source_pdf_snapshot": str(src_copy),
        "source_sha256": src_sha,
        "source_title": SOURCE_TITLE,
        "dev_pages": list(DEV_PAGES),
        "test_pages": list(TEST_PAGES),
        "rows": len(draft_rows),
        "dev_rows": sum(1 for r in draft_rows if r["split"] == "dev"),
        "test_rows": sum(1 for r in draft_rows if r["split"] == "test"),
        "v2_onnx": str(args.v2_onnx),
    }
    (out / "audit" / "prepare_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


def cmd_finalize(args) -> int:
    out = Path(args.out)
    audit_dir = out / "audit"
    draft_rows = json.loads((audit_dir / "draft_rows.json").read_text(encoding="utf-8"))
    corr_path = Path(args.corrections) if args.corrections else audit_dir / "audit_corrections.json"
    audit = json.loads(corr_path.read_text(encoding="utf-8"))
    corrections = audit.get("corrections", {})
    excluded = audit.get("excluded", {})
    unknown = (set(corrections) | set(excluded)) - {r["id"] for r in draft_rows}
    if unknown:
        raise SystemExit(f"corrections/exclusions refer to unknown ids: {sorted(unknown)}")
    overlap = set(corrections) & set(excluded)
    if overlap:
        raise SystemExit(f"ids both corrected and excluded: {sorted(overlap)}")

    valid_chars = set(DEFAULT_ALPHABET)
    final_rows = []
    excluded_rows = []
    for r in draft_rows:
        rid = r["id"]
        if rid in excluded:
            excluded_rows.append({"id": rid, "split": r["split"], "page": r["page"], "reason": excluded[rid]})
            src_img = out / r["split"] / f"{rid}.png"
            if src_img.exists():
                shutil.move(str(src_img), str(out / "audit" / "excluded" / src_img.name))
            continue
        final_text = normalize_label(corrections.get(rid, r["draft_text"]))
        if not final_text:
            raise SystemExit(f"empty final label for {rid}")
        missing = sorted(set(final_text) - valid_chars - {" "})
        # DEFAULT_ALPHABET contains ' ' too, but guard anyway
        if missing:
            raise SystemExit(f"label for {rid} has characters outside alphabet: {missing!r}")
        rr = dict(r)
        rr["final_text"] = final_text
        rr["corrected"] = rid in corrections and final_text != normalize_label(r["draft_text"])
        final_rows.append(rr)

    for split in ("dev", "test"):
        sub = [r for r in final_rows if r["split"] == split]
        tsv = "\n".join(f"{r['id']}.png\t{r['final_text']}" for r in sub) + "\n"
        (out / split / "labels.tsv").write_text(tsv, encoding="utf-8")

    (audit_dir / "final_rows.json").write_text(json.dumps(final_rows, ensure_ascii=False, indent=1), encoding="utf-8")
    (audit_dir / "audit_corrections.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    prepare_meta = {}
    if (audit_dir / "prepare_meta.json").is_file():
        prepare_meta = json.loads((audit_dir / "prepare_meta.json").read_text(encoding="utf-8"))

    def split_stats(split: str) -> dict:
        sub = [r for r in final_rows if r["split"] == split]
        labels = [r["final_text"] for r in sub]
        return {
            "rows": len(sub),
            "chars": sum(len(t) for t in labels),
            "pages": sorted({r["page"] for r in sub}),
            "corrected_rows": sum(1 for r in sub if r["corrected"]),
            "v2_cer_draft": round(
                sum(r["edit_v2_vs_draft"] for r in sub if r["edit_v2_vs_draft"] >= 0)
                / max(1, sum(len(r["draft_text"]) for r in sub)),
                5,
            ),
            "labels_sha256": hashlib.sha256((out / split / "labels.tsv").read_bytes()).hexdigest(),
        }

    manifest = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ready_for_training": False,
        "intended_use": "line-level OCR holdout / validation (dev + test) and 5-gram leak gate for data/v2_clean",
        "source": {
            "title": SOURCE_TITLE,
            "pdf_snapshot": prepare_meta.get("source_pdf_snapshot", ""),
            "pdf_sha256": prepare_meta.get("source_sha256", ""),
            "pdf_bytes": Path(prepare_meta["source_pdf_snapshot"]).stat().st_size
            if prepare_meta.get("source_pdf_snapshot") and Path(prepare_meta.get("source_pdf_snapshot", "")).is_file()
            else None,
            "pages_selected": {"dev": list(DEV_PAGES), "test": list(TEST_PAGES)},
            "page_numbering": "1-based page numbers in the source PDF",
            "line_selection": (
                "Body text lines with box top >= 160 px (running headers removed) and normalized text length >= 8 "
                "(page numbers/short fragments removed)"
            ),
        },
        "splits": {"dev": split_stats("dev"), "test": split_stats("test")},
        "excluded_rows": excluded_rows,
        "corrections": {
            "count": sum(1 for r in final_rows if r["corrected"]),
            "ids": [r["id"] for r in final_rows if r["corrected"]],
        },
        "audit": {
            "method": audit.get("method", ""),
            "audited_by": audit.get("audited_by", ""),
            "audit_date": audit.get("audit_date", ""),
            "independent_human_validation": False,
            "scope": (
                "All extracted line crops on both splits were visually reviewed against the printed crops "
                "before finalizing labels."
            ),
            "limits": (
                "Labels are an AI-agent visual transcription of a born-digital Arabic PDF page text layer "
                "with manual corrections; they are not independently human-verified ground truth. "
                "Character/diacritic/word content reflects the printed line, and spacing around "
                "separators/punctuation was kept close to the printed line (including visible spaces "
                "before/inside :- in some headings) while collapsing multiple whitespace to one."
            ),
        },
        "text_layer_pipeline": (
            "pypdfium2 page text layer: character boxes extracted in content order, visual line grouping by y, "
            "runs ordered right-to-left or left-to-right per line, Arabic normalization/punctuation canonicalization, "
            "then line-by-line visual audit and corrections."
        ),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--out", type=Path, default=Path("data/v2_holdout_audited"))
    p1.add_argument("--source-pdf", type=Path, default=SOURCE_PDF)
    p1.add_argument("--v2-onnx", type=Path, default=DEFAULT_V2_ONNX)
    p1.set_defaults(func=cmd_prepare)
    p2 = sub.add_parser("finalize")
    p2.add_argument("--out", type=Path, default=Path("data/v2_holdout_audited"))
    p2.add_argument("--corrections", type=Path, default=None)
    p2.set_defaults(func=cmd_finalize)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
