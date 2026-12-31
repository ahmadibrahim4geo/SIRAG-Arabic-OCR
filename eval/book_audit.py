"""Unified book/document audit tool (V4 P06 A46-A50).

Design goals:
- One CLI/report over a *bundle* JSON describing documents with reference pages and produced
  outputs: raw OCR per-page JSON directory, Word DOCX, searchable PDF, plus optional renders.
- Reuse existing evaluation primitives where importable without optional deps:
    * ``eval.benchmark.edit_distance`` (CER),
    * ``eval.pdf.compare.ordered_matches`` (digit order LCS),
    * ``eval.tables.metrics.recognition`` (table cell text recognition stats),
    * ``train.eval_v4.diacritic_stats`` (DER / mark accounting).
  ``eval/score_suite.py`` is probed but currently requires ``Levenshtein``/``sacrebleu`` which are
  absent from the offline training venv; the probe result is recorded in every report.
- Render DOCX to PDF with real Microsoft Word COM on Windows (``word_com_render.vbs``) and with
  LibreOffice as the CI reference; page images are rendered with PDFium for SSIM/pixel diff.
- Emit independent per-page JSON sidecars (never overwrite line-reader page JSON files) and a
  document-level ``report.json`` + ``report.md``.

This module deliberately measures what is available and marks unavailable signals (for example
calibration when no confidences exist) as unavailable instead of inventing numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import unicodedata
import zipfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable, Sequence
from xml.etree import ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import pypdfium2 as pdfium  # noqa: E402
from PIL import Image  # noqa: E402

from eval.benchmark import edit_distance  # noqa: E402
from eval.pdf.compare import ordered_matches  # noqa: E402
from eval.tables.metrics import recognition as table_recognition  # noqa: E402
from train.eval_v4 import diacritic_stats  # noqa: E402

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
NUM_RE = re.compile(
    r"(?<![A-Za-z0-9\u0660-\u0669\u06f0-\u06f9])"
    r"[0-9\u0660-\u0669\u06f0-\u06f9]+(?:[.,\u066b\u066c:/\-\u2013][0-9\u0660-\u0669\u06f0-\u06f9]+)*%?"
)
ARABIC_WORD_RE = re.compile(r"[\u0621-\u064A\u0660-\u0669]{4,}")
PT_TO_MM = 25.4 / 72.0


# ---------------------------------------------------------------------------
# Dependency probe
# ---------------------------------------------------------------------------
def _probe_optional() -> dict[str, Any]:
    out: dict[str, Any] = {}
    try:
        import eval.score_suite as _ss  # noqa: F401

        out["score_suite"] = {"available": True}
    except Exception as exc:  # pragma: no cover - env dependent
        out["score_suite"] = {"available": False, "reason": f"{type(exc).__name__}: {exc}"}
    for mod in ("Levenshtein", "sacrebleu", "fitz", "docx"):
        try:
            __import__(mod)
            out[mod] = True
        except Exception:
            out[mod] = False
    return out


# ---------------------------------------------------------------------------
# Text normalisation & content metrics
# ---------------------------------------------------------------------------
def normalize_text(text: str | None) -> str:
    """Strict NFC + whitespace collapse (same semantics as score_suite.normalize_strict_nfc)."""
    return " ".join(unicodedata.normalize("NFC", text or "").split())


def _levenshtein_seq(a: Sequence[Any], b: Sequence[Any]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, av in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, bv in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if av == bv else 1))
        prev = cur
    return prev[-1]


def _num_tokens(text: str) -> list[str]:
    return NUM_RE.findall(text)


def _bag_chars(text: str) -> str:
    """Order-insensitive character bag (NFKC, casefolded) for rendered-PDF text layers.

    Arabic text extracted from Word/LibreOffice PDFs is often in visual glyph order with
    presentation-form ligatures, so strict CER against logical reference text is dominated by
    bidi/extraction effects. Comparing sorted NFKC character bags measures glyph survival
    independently of ordering (still not a substitute for visual/layout comparison).
    """
    s = unicodedata.normalize("NFKC", text or "").casefold()
    s = "".join(ch for ch in s if not ch.isspace() and unicodedata.category(ch) != "Cf")
    return "".join(sorted(s))


def _bag_cer_pct(ref: str, out: str) -> float:
    rb, ob = _bag_chars(ref), _bag_chars(out)
    if not rb:
        return 0.0 if not ob else 100.0
    return round(100.0 * edit_distance(rb, ob) / len(rb), 3)


def content_metrics(ref_text: str, out_text: str) -> dict[str, Any]:
    ref = normalize_text(ref_text)
    out = normalize_text(out_text)
    chars = max(1, len(ref))
    edits = edit_distance(ref, out)
    ref_words = ref.split()
    out_words = out.split()
    word_edits = _levenshtein_seq(ref_words, out_words)
    ref_counts = Counter(ref_words)
    out_counts = Counter(out_words)
    ref_nums = _num_tokens(ref)
    out_nums = _num_tokens(out)
    ordered = ordered_matches(ref_nums, out_nums) if ref_nums else 0
    ds = diacritic_stats([(out, ref)])
    return {
        "ref_chars": len(ref),
        "ref_edits": edits,
        "cer_pct": round(100.0 * edits / chars, 3),
        "wer_pct": round(100.0 * word_edits / max(1, len(ref_words)), 3),
        "exact": ref == out,
        "empty_output": not out.strip(),
        "ref_words": len(ref_words),
        "out_words": len(out_words),
        "missing_words": sum((ref_counts - out_counts).values()),
        "extra_words": sum((out_counts - ref_counts).values()),
        "ref_numbers": len(ref_nums),
        "out_numbers": len(out_nums),
        "missing_numbers": sum((Counter(ref_nums) - Counter(out_nums)).values()),
        "extra_numbers": sum((Counter(out_nums) - Counter(ref_nums)).values()),
        "ordered_numbers_matched": ordered,
        "digit_order_pct": round(100.0 * ordered / max(1, len(ref_nums)), 2) if ref_nums else None,
        "number_order_exact": ref_nums == out_nums if ref_nums else None,
        "glyph_bag_cer_pct": _bag_cer_pct(ref, out),
        "glyph_bag_exact": _bag_chars(ref) == _bag_chars(out),
        "der_pct": ds["der_pct"],
        "ref_marks": ds["ref_marks"],
        "pred_marks": ds["pred_marks"],
        "missing_marks": ds["missing"],
        "wrong_marks": ds["wrong"],
        "extra_marks": ds["extra"],
        "mark_recall_pct": ds["mark_recall_pct"],
        "mark_precision_pct": ds["mark_precision_pct"],
        "line_exact": ref == out,
    }


def _pool_content(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = list(items)
    if not rows:
        return {"n_docs": 0}
    chars = sum(r["ref_chars"] for r in rows)
    edits = sum(r["ref_edits"] for r in rows)
    ref_words = sum(r["ref_words"] for r in rows)
    # WER pooled via per-doc word edits rebuild only if available; keep macro + micro proxies
    n = len(rows)
    out = {
        "n_docs": n,
        "micro_cer_pct": round(100.0 * edits / max(1, chars), 3),
        "macro_cer_pct": round(sum(r["cer_pct"] for r in rows) / n, 3),
        "micro_wer_pct": round(sum(r["wer_pct"] * max(1, r["ref_words"]) for r in rows) / max(1, ref_words), 3),
        "macro_wer_pct": round(sum(r["wer_pct"] for r in rows) / n, 3),
        "macro_glyph_bag_cer_pct": round(sum(r.get("glyph_bag_cer_pct", 0.0) for r in rows) / n, 3),
        "glyph_bag_exact_docs": sum(1 for r in rows if r.get("glyph_bag_exact")),
        "exact_docs": sum(1 for r in rows if r["exact"]),
        "empty_outputs": sum(1 for r in rows if r["empty_output"]),
        "missing_words": sum(r["missing_words"] for r in rows),
        "extra_words": sum(r["extra_words"] for r in rows),
        "digit_order_pct": (
            round(
                100.0
                * sum(r["ordered_numbers_matched"] for r in rows)
                / max(1, sum(r["ref_numbers"] for r in rows)),
                2,
            )
            if sum(r["ref_numbers"] for r in rows)
            else None
        ),
    }
    ref_marks = sum(r.get("ref_marks", 0) for r in rows)
    out["der_pct"] = (
        round(
            100.0
            * sum((r.get("missing_marks", 0) + r.get("wrong_marks", 0)) for r in rows)
            / max(1, ref_marks),
            3,
        )
        if ref_marks
        else None
    )
    out["ref_marks"] = ref_marks
    out["missing_marks"] = sum(r.get("missing_marks", 0) for r in rows)
    out["wrong_marks"] = sum(r.get("wrong_marks", 0) for r in rows)
    out["extra_marks"] = sum(r.get("extra_marks", 0) for r in rows)
    return out


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------
def _q(tag: str) -> str:
    return f"{{{W_NS}}}{tag}"


def _para_text(p: ET.Element) -> str:
    parts: list[str] = []
    for node in p.iter():
        if node.tag == _q("t") and node.text:
            parts.append(node.text)
        elif node.tag == _q("tab"):
            parts.append("\t")
        elif node.tag == _q("br"):
            parts.append("\n")
    return "".join(parts)


def extract_docx(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        xml = zf.read("word/document.xml")
    root = ET.fromstring(xml)
    body = root.find(_q("body"))
    paragraphs: list[str] = []
    tables: list[list[list[str]]] = []
    ordered_texts: list[str] = []

    def walk(container: ET.Element) -> None:
        for el in list(container):
            if el.tag == _q("p"):
                txt = _para_text(el)
                paragraphs.append(txt)
                if txt.strip():
                    ordered_texts.append(txt)
            elif el.tag == _q("tbl"):
                rows: list[list[str]] = []
                for tr in el.findall(_q("tr")):
                    row: list[str] = []
                    for tc in tr.findall(_q("tc")):
                        cell_txt = "\n".join(_para_text(p) for p in tc.findall(_q("p")))
                        row.append(cell_txt)
                    rows.append(row)
                    for c in row:
                        if c.strip():
                            ordered_texts.append(c)
                tables.append(rows)
            elif el.tag == _q("sdt"):
                content = el.find(_q("sdtContent"))
                if content is not None:
                    walk(content)

    if body is not None:
        walk(body)
    return {
        "paragraphs": paragraphs,
        "tables": tables,
        "text": "\n".join(ordered_texts),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def extract_pdf(path: str | Path, *, render_scale: float | None = None) -> dict[str, Any]:
    path = Path(path)
    doc = pdfium.PdfDocument(str(path))
    pages: list[dict[str, Any]] = []
    try:
        for i in range(len(doc)):
            page = doc[i]
            w, h = page.get_size()
            tp = page.get_textpage()
            text_range = tp.get_text_range() or ""
            try:
                text_bounded = tp.get_text_bounded() or ""
            except Exception:
                text_bounded = text_range
            item: dict[str, Any] = {
                "page": i + 1,
                "width_pt": round(float(w), 2),
                "height_pt": round(float(h), 2),
                "text": text_range,
                "text_bounded": text_bounded,
                "chars": len(text_range),
            }
            if render_scale is not None:
                img = page.render(scale=render_scale).to_pil().convert("RGB")
                item["image"] = np.asarray(img)
            tp.close()
            page.close()
            pages.append(item)
    finally:
        doc.close()
    return {
        "pages": pages,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def pdfium_search_hits(path: str | Path, queries: Sequence[str]) -> dict[str, int]:
    """Count PDFium text-search matches per query (tests reader search, not substring only)."""
    out: dict[str, int] = {q: 0 for q in queries}
    try:
        doc = pdfium.PdfDocument(str(path))
    except Exception:
        return out
    try:
        tps = []
        for i in range(len(doc)):
            page = doc[i]
            tps.append((page, page.get_textpage()))
        for q in queries:
            count = 0
            for _, tp in tps:
                try:
                    searcher = tp.search(q, 0)
                except Exception:
                    searcher = None
                while searcher is not None:
                    match = searcher.get_next()
                    if not match:
                        break
                    count += 1
            out[q] = count
        for page, tp in tps:
            tp.close()
            page.close()
    finally:
        doc.close()
    return out


def load_raw_pages(pages_dir: str | Path) -> list[dict[str, Any]]:
    directory = Path(pages_dir)
    files = sorted(directory.glob("*.json"))
    pages: list[dict[str, Any]] = []
    for i, f in enumerate(files, 1):
        data = json.loads(f.read_text(encoding="utf-8"))
        lines = data.get("lines") or []
        order = data.get("order")
        if isinstance(order, list) and len(order) == len(lines):
            ordered = [lines[j] for j in order if isinstance(j, int) and 0 <= j < len(lines)]
        else:
            ordered = list(lines)
        width = float(data.get("width") or 1.0)
        height = float(data.get("height") or 1.0)
        out_lines: list[dict[str, Any]] = []
        for ln in ordered:
            if not isinstance(ln, dict):
                continue
            box = ln.get("box") or [0, 0, 0, 0]
            out_lines.append(
                {
                    "text": str(ln.get("text") or ""),
                    "box": [float(box[0]), float(box[1]), float(box[2]), float(box[3])],
                    "box_norm": [
                        float(box[0]) / width,
                        float(box[1]) / height,
                        float(box[2]) / width,
                        float(box[3]) / height,
                    ],
                    "role": ln.get("role"),
                    "confidence": ln.get("confidence"),
                }
            )
        pages.append(
            {
                "page": i,
                "file": str(f),
                "name": data.get("name") or f.stem,
                "width": width,
                "height": height,
                "printed_page": data.get("printed_page"),
                "text": "\n".join(ln["text"] for ln in out_lines if ln["text"].strip()),
                "lines": out_lines,
                "sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
            }
        )
    return pages


# ---------------------------------------------------------------------------
# Rendering (Word COM + LibreOffice)
# ---------------------------------------------------------------------------
def find_soffice() -> str | None:
    env = os.environ.get("SOFFICE")
    if env and Path(env).is_file():
        return env
    for cand in (
        r"C:\Program Files\LibreOffice\program\soffice.exe",
        r"C:\Program Files (x86)\LibreOffice\program\soffice.exe",
        "/usr/bin/soffice",
        "/usr/bin/libreoffice",
        "/Applications/LibreOffice.app/Contents/MacOS/soffice",
    ):
        if Path(cand).is_file():
            return cand
    return None


def render_docx_word(docx_list: Sequence[Path], out_dir: Path, timeout: int = 180) -> dict[str, Any]:
    """Render DOCX files with real Microsoft Word COM via cscript (Windows)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"engine": "word_com", "available": sys.platform == "win32", "renders": {}}
    if sys.platform != "win32":
        result["reason"] = "Word COM automation requires Windows"
        return result
    vbs = Path(__file__).with_name("word_com_render.vbs")
    manifest = out_dir / "manifest.tsv"
    lines: list[str] = []
    expected: dict[str, Path] = {}
    for docx in docx_list:
        docx_abs = docx.resolve()
        pdf = (out_dir / (docx.stem + ".word.pdf")).resolve()
        lines.append(f"{docx_abs}\t{pdf}")
        expected[str(docx_abs)] = pdf
    # newline="" avoids Python's Windows newline translation turning CRLF into CRCRLF
    # (the trailing CR then made Word reject the export filename as invalid).
    with manifest.open("w", encoding="utf-8", newline="") as fh:
        fh.write("\r\n".join(lines) + "\r\n")
    try:
        proc = subprocess.run(
            ["cscript", "//Nologo", str(vbs), str(manifest)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
        return result
    for line in stdout.splitlines():
        parts = line.split("\t")
        if not parts:
            continue
        if parts[0] == "OK" and len(parts) >= 5:
            docx_key = parts[1]
            pdf_path = Path(parts[2])
            result["renders"][docx_key] = {
                "ok": pdf_path.is_file(),
                "pdf": str(pdf_path),
                "word_pages": int(float(parts[3])),
                "seconds": float(parts[4]),
            }
        elif parts[0] == "ERR":
            docx_key = parts[1] if len(parts) > 1 else ""
            result["renders"][docx_key] = {"ok": False, "error": parts[2] if len(parts) > 2 else line}
    result["raw_exit"] = proc.returncode
    result["stderr_tail"] = stderr[-400:]
    # ensure every requested docx has an entry
    for docx in docx_list:
        key = str(docx.resolve())
        if key not in result["renders"]:
            result["renders"][key] = {"ok": False, "error": "no result line from Word COM script"}
    return result


def render_docx_libreoffice(docx_list: Sequence[Path], out_dir: Path, timeout: int = 180) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    soffice = find_soffice()
    result: dict[str, Any] = {
        "engine": "libreoffice",
        "available": bool(soffice),
        "soffice": soffice,
        "renders": {},
    }
    if not soffice:
        result["reason"] = "soffice not found"
        return result
    for docx in docx_list:
        docx_abs = docx.resolve()
        expected_pdf = out_dir / (docx.stem + ".pdf")
        if expected_pdf.exists():
            try:
                expected_pdf.unlink()
            except OSError:
                pass
        try:
            proc = subprocess.run(
                [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(out_dir), str(docx_abs)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ok = proc.returncode == 0 and expected_pdf.is_file()
            result["renders"][str(docx_abs)] = {
                "ok": ok,
                "pdf": str(expected_pdf) if ok else None,
                "rc": proc.returncode,
                "stderr_tail": (proc.stderr or "")[-300:] if not ok else "",
            }
        except Exception as exc:
            result["renders"][str(docx_abs)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return result


# ---------------------------------------------------------------------------
# Table cells
# ---------------------------------------------------------------------------
def table_metrics(
    ref_cells: Sequence[dict[str, Any]], docx_tables: Sequence[Sequence[Sequence[str]]]
) -> dict[str, Any]:
    """Position-wise exact/CER over table cells; reuses eval.tables.metrics.recognition for text stats."""
    out_cells: list[dict[str, Any]] = []
    for t_idx, rows in enumerate(docx_tables):
        for r_idx, row in enumerate(rows):
            for c_idx, cell in enumerate(row):
                out_cells.append({"row": r_idx, "col": c_idx, "text": normalize_text(cell), "table": t_idx})
    ref_list = [
        {
            "row": int(c.get("row", 0)),
            "col": int(c.get("col", 0)),
            "text": normalize_text(str(c.get("text", ""))),
        }
        for c in ref_cells
    ]
    if not ref_list and not out_cells:
        return {"available": False, "reason": "document has no table cells"}
    out_map = {(c["row"], c["col"]): c for c in out_cells}
    ref_ids = {("ref", i): c for i, c in enumerate(ref_list)}
    lines: dict[Any, tuple[int, int, str, list[float]]] = {}
    matched: dict[Any, list[int]] = {}
    texts: list[str] = []
    missing = 0
    extra = 0
    used_out: set[tuple[int, int]] = set()
    for key, c in ref_ids.items():
        lines[key] = (c["row"], c["col"], c["text"], [0.0, 0.0, 1.0, 1.0])
        pos = (c["row"], c["col"])
        if pos in out_map:
            matched[key] = [len(texts)]
            texts.append(str(out_map[pos]["text"]))
            used_out.add(pos)
        else:
            missing += 1
    extra = sum(1 for k in out_map if k not in used_out)
    stats, failures = table_recognition(lines, matched, texts)
    stats_d = {k: int(v) for k, v in stats.items()}
    denom = max(1, len(ref_list))
    exact = sum(1 for i, c in enumerate(ref_list) if (c["row"], c["col"]) in out_map and out_map[(c["row"], c["col"])]["text"] == c["text"])
    return {
        "available": True,
        "ref_cells": len(ref_list),
        "out_cells": len(out_cells),
        "matched_cells": len(matched),
        "missing_cells": missing,
        "extra_cells": extra,
        "exact_cells": exact,
        "cell_exact_pct": round(100.0 * exact / denom, 2),
        "cell_cer_pct": round(100.0 * stats_d.get("edits", 0) / max(1, stats_d.get("characters", 0)), 3),
        "recognition": stats_d,
        "failures": failures[:20],
    }


# ---------------------------------------------------------------------------
# Layout metrics
# ---------------------------------------------------------------------------
def _box_area(b: Sequence[float]) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = _box_area(a) + _box_area(b) - inter
    return inter / union if union > 0 else 0.0


def _inter_over_min(a: Sequence[float], b: Sequence[float]) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    small = min(_box_area(a), _box_area(b))
    return inter / small if small > 0 else 0.0


def _center_mm(box: Sequence[float], width_pt: float, height_pt: float) -> tuple[float, float]:
    cx = 0.5 * (box[0] + box[2]) * width_pt * PT_TO_MM
    cy = 0.5 * (box[1] + box[3]) * height_pt * PT_TO_MM
    return cx, cy


def match_lines(
    ref_lines: Sequence[dict[str, Any]], out_lines: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Greedy one-to-one line matching by text similarity + box IoU (deterministic)."""
    cand: list[tuple[float, int, int, float, float]] = []
    for i, r in enumerate(ref_lines):
        rt = normalize_text(r.get("text"))
        rb = r.get("box_norm") or [0, 0, 0, 0]
        for j, o in enumerate(out_lines):
            ot = normalize_text(o.get("text"))
            ob = o.get("box_norm") or [0, 0, 0, 0]
            sim = SequenceMatcher(None, rt, ot, autojunk=False).ratio() if (rt or ot) else 1.0
            iou = _iou(rb, ob)
            if sim >= 0.55 or iou >= 0.5:
                cand.append((sim + 0.5 * iou, i, j, sim, iou))
    cand.sort(key=lambda x: (-x[0], x[1], x[2]))
    used_r: set[int] = set()
    used_o: set[int] = set()
    matches: list[dict[str, Any]] = []
    for score, i, j, sim, iou in cand:
        if i in used_r or j in used_o:
            continue
        used_r.add(i)
        used_o.add(j)
        matches.append({"ref": i, "out": j, "text_similarity": round(sim, 4), "iou": round(iou, 4)})
    return matches


def layout_metrics(
    ref_lines: Sequence[dict[str, Any]],
    out_lines: Sequence[dict[str, Any]],
    width_pt: float,
    height_pt: float,
) -> dict[str, Any]:
    if not ref_lines:
        return {"available": False, "reason": "no reference line boxes"}
    if not out_lines:
        return {"available": False, "reason": "no output line boxes"}
    matches = match_lines(ref_lines, out_lines)
    ious: list[float] = []
    offsets: list[float] = []
    for m in matches:
        rb = ref_lines[m["ref"]].get("box_norm") or [0, 0, 0, 0]
        ob = out_lines[m["out"]].get("box_norm") or [0, 0, 0, 0]
        ious.append(_iou(rb, ob))
        rcx, rcy = _center_mm(rb, width_pt, height_pt)
        ocx, ocy = _center_mm(ob, width_pt, height_pt)
        offsets.append(math.hypot(ocx - rcx, ocy - rcy))
    # coverage: fraction of reference boxes with >=0.5 of their area overlapped by any output box
    covered = 0
    for r in ref_lines:
        rb = r.get("box_norm") or [0, 0, 0, 0]
        area = _box_area(rb)
        if area <= 0:
            covered += 1
            continue
        best = 0.0
        for o in out_lines:
            ob = o.get("box_norm") or [0, 0, 0, 0]
            inter = max(0.0, min(rb[2], ob[2]) - max(rb[0], ob[0])) * max(0.0, min(rb[3], ob[3]) - max(rb[1], ob[1]))
            best = max(best, inter / area)
        if best >= 0.5:
            covered += 1
    in_bounds = 0
    clipped = 0
    for o in out_lines:
        ob = o.get("box_norm") or [0, 0, 0, 0]
        if ob[0] >= -0.01 and ob[1] >= -0.01 and ob[2] <= 1.01 and ob[3] <= 1.01:
            in_bounds += 1
        else:
            clipped += 1
    overlaps = 0
    boxes = [o.get("box_norm") or [0, 0, 0, 0] for o in out_lines]
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            if _box_area(boxes[i]) <= 1e-4 or _box_area(boxes[j]) <= 1e-4:
                continue
            if _inter_over_min(boxes[i], boxes[j]) > 0.35 and _iou(boxes[i], boxes[j]) > 0.1:
                overlaps += 1
    matched_ref = {m["ref"] for m in matches}
    matched_out = {m["out"] for m in matches}
    return {
        "available": True,
        "ref_lines": len(ref_lines),
        "out_lines": len(out_lines),
        "matched_lines": len(matches),
        "unmatched_ref_lines": len(ref_lines) - len(matched_ref),
        "unmatched_out_lines": len(out_lines) - len(matched_out),
        "mean_iou": round(float(np.mean(ious)), 4) if ious else None,
        "median_iou": round(float(np.median(ious)), 4) if ious else None,
        "mean_center_offset_mm": round(float(np.mean(offsets)), 3) if offsets else None,
        "max_center_offset_mm": round(float(np.max(offsets)), 3) if offsets else None,
        "reference_covered_pct": round(100.0 * covered / len(ref_lines), 2),
        "output_in_bounds_pct": round(100.0 * in_bounds / len(out_lines), 2),
        "clipped_lines": clipped,
        "new_overlap_pairs": overlaps,
    }


# ---------------------------------------------------------------------------
# Image metrics
# ---------------------------------------------------------------------------
def _to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img.astype(np.float32)
    arr = img.astype(np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def image_metrics(ref_img: np.ndarray, out_img: np.ndarray) -> dict[str, Any]:
    a = _to_gray(ref_img)
    b = _to_gray(out_img)
    if a.shape != b.shape:
        pil_b = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8)).resize(
            (a.shape[1], a.shape[0]), Image.Resampling.LANCZOS
        )
        b = np.asarray(pil_b, dtype=np.float32)
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    absdiff = np.abs(a64 - b64)
    mae = float(absdiff.mean())
    try:
        from scipy.ndimage import uniform_filter

        win = 7
        c1 = (0.01 * 255) ** 2
        c2 = (0.03 * 255) ** 2
        mu_a = uniform_filter(a64, win)
        mu_b = uniform_filter(b64, win)
        sig_a = uniform_filter(a64 * a64, win) - mu_a * mu_a
        sig_b = uniform_filter(b64 * b64, win) - mu_b * mu_b
        sig_ab = uniform_filter(a64 * b64, win) - mu_a * mu_b
        ssim_map = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2))
        ssim = float(np.mean(ssim_map))
    except Exception:
        ssim = None
    return {
        "width": int(a.shape[1]),
        "height": int(a.shape[0]),
        "ssim": round(ssim, 4) if ssim is not None else None,
        "mae_gray": round(mae, 3),
        "pixels_diff_gt32_pct": round(100.0 * float((absdiff > 32).mean()), 2),
    }


# ---------------------------------------------------------------------------
# Calibration & bootstrap
# ---------------------------------------------------------------------------
def calibration_report(samples: Sequence[dict[str, Any]], bins: int = 5) -> dict[str, Any]:
    if not samples:
        return {"available": False, "reason": "no confidence samples supplied (raw page JSON has no confidence field)"}
    rows = []
    for s in samples:
        pred = normalize_text(str(s.get("pred", "")))
        ref = normalize_text(str(s.get("ref", "")))
        conf = float(s.get("confidence", 0.0))
        rows.append((min(1.0, max(0.0, conf)), 1 if pred == ref else 0))
    edges = [i / bins for i in range(bins + 1)]
    table = []
    ece = 0.0
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        bucket = [r for r in rows if (lo <= r[0] < hi) or (i == bins - 1 and r[0] == hi)]
        if not bucket:
            table.append({"lo": lo, "hi": hi, "n": 0})
            continue
        acc = sum(r[1] for r in bucket) / len(bucket)
        conf = sum(r[0] for r in bucket) / len(bucket)
        ece += len(bucket) / len(rows) * abs(acc - conf)
        table.append(
            {"lo": round(lo, 2), "hi": round(hi, 2), "n": len(bucket), "mean_confidence": round(conf, 4), "accuracy": round(acc, 4)}
        )
    brier = sum((conf - acc) ** 2 for conf, acc in rows) / len(rows)
    return {"available": True, "n": len(rows), "bins": table, "ece": round(ece, 4), "brier": round(brier, 4)}


def paired_bootstrap_cer(
    per_doc_a: Sequence[tuple[int, int]],
    per_doc_b: Sequence[tuple[int, int]],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    """Paired document-cluster bootstrap for CER difference (B - A), in percentage points."""
    n = len(per_doc_a)
    if n == 0 or n != len(per_doc_b):
        return {"available": False, "reason": "no paired documents"}
    deltas = []
    for (ea, ca), (eb, cb) in zip(per_doc_a, per_doc_b):
        if ca <= 0 or cb <= 0:
            continue
        deltas.append(100.0 * (eb / cb - ea / ca))
    if not deltas:
        return {"available": False, "reason": "zero reference chars"}
    tot_ca = sum(c for _, c in per_doc_a)
    tot_cb = sum(c for _, c in per_doc_b)
    pooled_delta = round(100.0 * (sum(e for e, _ in per_doc_b) / max(1, tot_cb) - sum(e for e, _ in per_doc_a) / max(1, tot_ca)), 3)
    rng = np.random.default_rng(seed)
    boot: list[float] = []
    idx = np.arange(n)
    for _ in range(n_boot):
        pick = rng.choice(idx, size=n, replace=True)
        ca = sum(per_doc_a[i][1] for i in pick)
        cb = sum(per_doc_b[i][1] for i in pick)
        if ca <= 0 or cb <= 0:
            continue
        ea = sum(per_doc_a[i][0] for i in pick)
        eb = sum(per_doc_b[i][0] for i in pick)
        boot.append(100.0 * (eb / cb - ea / ca))
    if not boot:
        return {"available": False, "reason": "empty bootstrap"}
    lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
    excludes_zero = lo > 0 or hi < 0
    claim = bool(n >= 30 and excludes_zero and abs(pooled_delta) >= 0.5)
    return {
        "available": True,
        "n_docs": n,
        "n_boot": n_boot,
        "seed": seed,
        "pooled_delta_cer_pp": pooled_delta,
        "ci95_pp": [round(lo, 3), round(hi, 3)],
        "ci_excludes_zero": bool(excludes_zero),
        "macro_delta_cer_pp": round(float(np.mean(deltas)), 3),
        "degenerate_all_zero": all(abs(d) < 1e-12 for d in deltas),
        "claim_general_superiority": claim,
        "claim_rule": "requires n_docs>=30, CI95 excludes 0, |delta|>=0.5pp; small/tiny differences are descriptive only",
        "note": "paired by document cluster; n_docs<30 is descriptive only" if n < 30 else "descriptive CI",
    }


# ---------------------------------------------------------------------------
# Helpers for identity & per-page
# ---------------------------------------------------------------------------
def _ref_pages_list(doc: dict[str, Any]) -> list[dict[str, Any]]:
    ref = doc.get("reference") or {}
    pages = ref.get("pages") or []
    out: list[dict[str, Any]] = []
    for i, p in enumerate(pages, 1):
        lines = []
        for ln in p.get("lines") or []:
            lines.append(
                {
                    "text": str(ln.get("text") or ""),
                    "box_norm": [float(v) for v in (ln.get("box_norm") or [0, 0, 0, 0])],
                    "class": str(ln.get("class") or "prose"),
                }
            )
        out.append(
            {
                "page": int(p.get("page", i)),
                "width_pt": float(p.get("width_pt") or 595.28),
                "height_pt": float(p.get("height_pt") or 841.89),
                "printed_page": p.get("printed_page"),
                "identity_token": p.get("identity_token"),
                "text": str(p.get("text") or ""),
                "lines": lines,
                "cells": p.get("cells") or [],
                "class": p.get("class") or "prose",
            }
        )
    return out


def _identity_status(token: str | None, pages_text: Sequence[str | None], page_index: int) -> dict[str, Any]:
    if not token:
        return {"checked": False}
    idx = page_index - 1
    own = pages_text[idx] if 0 <= idx < len(pages_text) and pages_text[idx] is not None else ""
    found_own = token in normalize_text(own)
    found_other = [i + 1 for i, t in enumerate(pages_text) if i != idx and t is not None and token in normalize_text(t)]
    status = "ok" if found_own else ("misordered" if found_other else "missing")
    return {"checked": True, "token": token, "status": status, "found_other_pages": found_other}


def _page_text(pages: Sequence[dict[str, Any]], index: int) -> str | None:
    if 0 <= index < len(pages):
        return pages[index].get("text")
    return None


def _size_check(expected_pt: tuple[float, float], actual_pt: tuple[float, float], tol: float = 1.0) -> dict[str, Any]:
    ok = abs(expected_pt[0] - actual_pt[0]) <= tol and abs(expected_pt[1] - actual_pt[1]) <= tol
    return {
        "expected_pt": [round(expected_pt[0], 2), round(expected_pt[1], 2)],
        "actual_pt": [round(actual_pt[0], 2), round(actual_pt[1], 2)],
        "within_tol": bool(ok),
        "tol_pt": tol,
    }


def _resolve(base: Path, p: str | Path | None) -> Path | None:
    if p is None:
        return None
    path = Path(p)
    return path if path.is_absolute() else (base / path).resolve()


def _match_classes(ref_lines: Sequence[dict[str, Any]], out_lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    matches = match_lines(ref_lines, out_lines)
    by_class: dict[str, list[tuple[str, str]]] = defaultdict(list)
    exact = Counter()
    total = Counter()
    for i, rl in enumerate(ref_lines):
        cls = rl.get("class") or "prose"
        total[cls] += 1
        m = next((m for m in matches if m["ref"] == i), None)
        if m is None:
            by_class[cls].append(("", rl["text"]))
            continue
        ot = out_lines[m["out"]]["text"]
        by_class[cls].append((ot, rl["text"]))
        if normalize_text(ot) == normalize_text(rl["text"]):
            exact[cls] += 1
    classes: dict[str, Any] = {}
    total_chars = 0
    total_edits = 0
    for cls, pairs in sorted(by_class.items()):
        ref_chars = sum(len(normalize_text(r)) for _, r in pairs)
        edits = sum(edit_distance(normalize_text(r), normalize_text(o)) for o, r in pairs)
        total_chars += ref_chars
        total_edits += edits
        classes[cls] = {
            "n_lines": total[cls],
            "matched_lines": sum(1 for o, _ in pairs if o),
            "exact_lines": int(exact[cls]),
            "exact_pct": round(100.0 * exact[cls] / max(1, total[cls]), 2),
            "cer_pct": round(100.0 * edits / max(1, ref_chars), 3),
            "edits": edits,
            "ref_chars": ref_chars,
        }
    return {
        "available": bool(classes),
        "classes": classes,
        "macro_cer_pct": round(float(np.mean([v["cer_pct"] for v in classes.values()])), 3) if classes else None,
        "micro_cer_pct": round(100.0 * total_edits / max(1, total_chars), 3) if classes else None,
        "micro_exact_pct": round(
            100.0 * sum(v["exact_lines"] for v in classes.values()) / max(1, sum(v["n_lines"] for v in classes.values())),
            2,
        )
        if classes
        else None,
    }


# ---------------------------------------------------------------------------
# Main audit
# ---------------------------------------------------------------------------
def audit(
    spec_path: str | Path,
    out_dir: str | Path,
    *,
    engines: Sequence[str] = ("word", "libreoffice"),
    n_boot: int = 1000,
    seed: int = 0,
    render_scale: float = 1.0,
) -> dict[str, Any]:
    spec_path = Path(spec_path).resolve()
    base = spec_path.parent
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    docs = spec.get("documents") or []
    if not docs:
        raise ValueError("bundle spec has no documents")
    sidecar_root = out / "sidecars"
    sidecar_root.mkdir(exist_ok=True)
    renders_root = out / "renders"
    renders_root.mkdir(exist_ok=True)

    # 1) Render all DOCX outputs once per engine.
    docx_paths: list[Path] = []
    for doc in docs:
        outputs = doc.get("outputs") or {}
        docx = _resolve(base, outputs.get("docx"))
        if docx is not None:
            docx_paths.append(docx)
    engine_results: dict[str, Any] = {}
    word_pdfs: dict[str, Path] = {}
    lo_pdfs: dict[str, Path] = {}
    if "word" in engines and docx_paths:
        engine_results["word"] = render_docx_word(docx_paths, renders_root / "word")
        for key, val in engine_results["word"]["renders"].items():
            if val.get("ok") and val.get("pdf"):
                word_pdfs[key] = Path(val["pdf"])
    if "libreoffice" in engines and docx_paths:
        engine_results["libreoffice"] = render_docx_libreoffice(docx_paths, renders_root / "libreoffice")
        for key, val in engine_results["libreoffice"]["renders"].items():
            if val.get("ok") and val.get("pdf"):
                lo_pdfs[key] = Path(val["pdf"])

    optional = _probe_optional()
    doc_reports: list[dict[str, Any]] = []
    all_sidecars: list[str] = []
    # per-system doc CER pairs for bootstrap
    per_doc_cer: dict[str, list[tuple[int, int]]] = defaultdict(list)
    calibration_samples: list[dict[str, Any]] = []
    copy_search_rows: list[dict[str, Any]] = []
    table_reports: list[dict[str, Any]] = []
    class_totals: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for doc in docs:
        doc_id = str(doc.get("id") or f"doc{len(doc_reports) + 1}")
        outputs = doc.get("outputs") or {}
        ref_pages = _ref_pages_list(doc)
        n_ref = len(ref_pages)
        ref_doc_text = "\n".join(p["text"] for p in ref_pages)
        doc_report: dict[str, Any] = {
            "id": doc_id,
            "title": doc.get("title") or doc_id,
            "n_reference_pages": n_ref,
            "systems": {},
            "page_sizes": [],
        }
        sidecar_dir = sidecar_root / re.sub(r"[^A-Za-z0-9_.-]+", "_", doc_id)
        sidecar_dir.mkdir(parents=True, exist_ok=True)

        # source/reference render (for image comparison)
        source_pdf = _resolve(base, doc.get("source_pdf"))
        source_pages: list[dict[str, Any]] = []
        if source_pdf and source_pdf.is_file():
            try:
                source_pages = extract_pdf(source_pdf, render_scale=render_scale)["pages"]
            except Exception as exc:
                doc_report["source_pdf_error"] = f"{type(exc).__name__}: {exc}"
        else:
            doc_report["source_pdf_error"] = "source_pdf not provided or missing"

        # --- raw OCR pages ---
        raw_pages: list[dict[str, Any]] = []
        raw_dir = _resolve(base, outputs.get("raw_ocr_pages_dir"))
        if raw_dir is not None and raw_dir.is_dir():
            raw_pages = load_raw_pages(raw_dir)
        elif isinstance(outputs.get("raw_ocr_pages"), list):
            raw_pages = outputs["raw_ocr_pages"]
        per_page_raw: list[dict[str, Any]] = []

        # --- DOCX text ---
        docx_path = _resolve(base, outputs.get("docx"))
        docx_info: dict[str, Any] | None = None
        docx_text = ""
        if docx_path is not None and docx_path.is_file():
            try:
                docx_info = extract_docx(docx_path)
                docx_text = docx_info["text"]
                cm = content_metrics(ref_doc_text, docx_text)
                doc_report["systems"]["docx_text"] = {
                    "kind": "docx_xml_text",
                    "path": str(docx_path),
                    "sha256": docx_info["sha256"],
                    "metrics": cm,
                    "n_paragraphs": len(docx_info["paragraphs"]),
                    "n_tables": len(docx_info["tables"]),
                }
                per_doc_cer["docx_text"].append((cm["ref_edits"], cm["ref_chars"]))
            except Exception as exc:
                doc_report["systems"]["docx_text"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            doc_report["systems"]["docx_text"] = {"available": False, "reason": "docx not provided"}

        # --- table cells ---
        ref_cells = [c for p in ref_pages for c in p.get("cells", [])]
        if ref_cells or (docx_info and docx_info["tables"]):
            tm = table_metrics(ref_cells, docx_info["tables"] if docx_info else [])
            tm["document"] = doc_id
            table_reports.append(tm)
            doc_report["table_cells"] = tm

        # --- rendered PDFs from Word / LibreOffice ---
        rendered_info: dict[str, list[dict[str, Any]]] = {}
        rendered_paths: dict[str, Path] = {}
        if docx_path is not None:
            key = str(docx_path.resolve())
            for eng_name, pdf_map in (("word_pdf", word_pdfs), ("libreoffice_pdf", lo_pdfs)):
                pdf_path = pdf_map.get(key)
                if pdf_path is None:
                    continue
                try:
                    info = extract_pdf(pdf_path, render_scale=render_scale)
                    rendered_info[eng_name] = info["pages"]
                    rendered_paths[eng_name] = pdf_path
                    text = "\n".join(p["text"] for p in info["pages"])
                    cm = content_metrics(ref_doc_text, text)
                    doc_report["systems"][eng_name] = {
                        "kind": "rendered_pdf_text",
                        "path": str(pdf_path),
                        "sha256": info["sha256"],
                        "pages": len(info["pages"]),
                        "metrics": cm,
                    }
                    per_doc_cer[eng_name].append((cm["ref_edits"], cm["ref_chars"]))
                except Exception as exc:
                    doc_report["systems"][eng_name] = {"error": f"{type(exc).__name__}: {exc}"}

        # --- searchable PDF ---
        search_pdf = _resolve(base, outputs.get("searchable_pdf"))
        search_pages: list[dict[str, Any]] = []
        if search_pdf is not None and search_pdf.is_file():
            try:
                sinfo = extract_pdf(search_pdf, render_scale=render_scale)
                search_pages = sinfo["pages"]
                text = "\n".join(p["text"] for p in search_pages)
                cm = content_metrics(ref_doc_text, text)
                doc_report["systems"]["searchable_pdf"] = {
                    "kind": "searchable_pdf_text",
                    "path": str(search_pdf),
                    "sha256": sinfo["sha256"],
                    "pages": len(search_pages),
                    "metrics": cm,
                }
                per_doc_cer["searchable_pdf"].append((cm["ref_edits"], cm["ref_chars"]))
            except Exception as exc:
                doc_report["systems"]["searchable_pdf"] = {"error": f"{type(exc).__name__}: {exc}"}
        else:
            doc_report["systems"]["searchable_pdf"] = {"available": False, "reason": "searchable_pdf not provided"}

        # --- raw OCR document metrics ---
        if raw_pages:
            raw_text = "\n".join(p["text"] for p in raw_pages)
            cm = content_metrics(ref_doc_text, raw_text)
            doc_report["systems"]["raw_ocr"] = {
                "kind": "line_reader_page_json",
                "pages": len(raw_pages),
                "metrics": cm,
            }
            per_doc_cer["raw_ocr"].append((cm["ref_edits"], cm["ref_chars"]))

        # collect copy/search queries for this document
        doc_queries: list[str] = []
        for p in ref_pages:
            if p.get("identity_token"):
                doc_queries.append(str(p["identity_token"]))
            nums = _num_tokens(normalize_text(p["text"]))
            if nums:
                doc_queries.append(nums[0])
            ar = ARABIC_WORD_RE.findall(normalize_text(p["text"]))
            if ar:
                doc_queries.append(ar[0])
        doc_queries = list(dict.fromkeys(doc_queries))[:6]
        engine_texts: dict[str, str] = {}
        if raw_pages:
            engine_texts["raw_ocr"] = "\n".join(p["text"] for p in raw_pages)
        if docx_info is not None:
            engine_texts["docx_xml"] = docx_text
        if "word_pdf" in rendered_info:
            engine_texts["word_pdf.pdfium_range"] = "\n".join(p["text"] for p in rendered_info["word_pdf"])
            engine_texts["word_pdf.pdfium_bounded"] = "\n".join(p["text_bounded"] for p in rendered_info["word_pdf"])
        if "libreoffice_pdf" in rendered_info:
            engine_texts["libreoffice_pdf.pdfium_range"] = "\n".join(p["text"] for p in rendered_info["libreoffice_pdf"])
            engine_texts["libreoffice_pdf.pdfium_bounded"] = "\n".join(p["text_bounded"] for p in rendered_info["libreoffice_pdf"])
        if search_pages:
            engine_texts["searchable_pdf.pdfium_range"] = "\n".join(p["text"] for p in search_pages)
            engine_texts["searchable_pdf.pdfium_bounded"] = "\n".join(p["text_bounded"] for p in search_pages)
        # PDFium text search on rendered PDFs (real reader search API, not substring-only).
        pdfium_hits_by_engine: dict[str, dict[str, int]] = {}
        if "word_pdf" in rendered_paths:
            pdfium_hits_by_engine["word_pdf.pdfium_range"] = pdfium_search_hits(rendered_paths["word_pdf"], doc_queries)
        if "libreoffice_pdf" in rendered_paths:
            pdfium_hits_by_engine["libreoffice_pdf.pdfium_range"] = pdfium_search_hits(
                rendered_paths["libreoffice_pdf"], doc_queries
            )
        if search_pages and search_pdf is not None:
            pdfium_hits_by_engine["searchable_pdf.pdfium_range"] = pdfium_search_hits(search_pdf, doc_queries)
        for eng, text in engine_texts.items():
            norm = normalize_text(text)
            hits = sum(1 for q in doc_queries if normalize_text(q) in norm)
            row: dict[str, Any] = {
                "document": doc_id,
                "engine": eng,
                "queries": len(doc_queries),
                "hits": hits,
                "method": "strict_substring",
            }
            if eng in pdfium_hits_by_engine:
                ph = pdfium_hits_by_engine[eng]
                row["pdfium_hits"] = sum(1 for q in doc_queries if ph.get(q, 0) > 0)
                row["pdfium_occurrences"] = sum(ph.values())
                row["pdfium_method"] = "pdfium_textpage_search"
            copy_search_rows.append(row)

        # calibration samples (doc-level optional)
        for s in doc.get("calibration_samples") or []:
            calibration_samples.append(s)

        # --- per-page sidecars ---
        for i, rp in enumerate(ref_pages):
            page_index = i + 1
            token = rp.get("identity_token")
            sidecar: dict[str, Any] = {
                "schema_version": 1,
                "document": doc_id,
                "page": rp["page"],
                "reference": {
                    "width_pt": rp["width_pt"],
                    "height_pt": rp["height_pt"],
                    "printed_page": rp.get("printed_page"),
                    "identity_token": token,
                    "text_chars": len(rp["text"]),
                    "lines": len(rp["lines"]),
                    "class": rp.get("class"),
                },
                "systems": {},
                "layout": {},
                "images": {},
            }
            # raw OCR page
            if i < len(raw_pages):
                raw_p = raw_pages[i]
                cm = content_metrics(rp["text"], raw_p.get("text", ""))
                ident = _identity_status(token, [p.get("text") for p in raw_pages], page_index)
                lm = layout_metrics(rp["lines"], raw_p["lines"], rp["width_pt"], rp["height_pt"]) if rp["lines"] else {"available": False}
                sidecar["systems"]["raw_ocr"] = {
                    "available": True,
                    "metrics": cm,
                    "identity": ident,
                    "width_px": raw_p.get("width"),
                    "height_px": raw_p.get("height"),
                    "lines": len(raw_p.get("lines", [])),
                }
                sidecar["layout"]["raw_ocr"] = lm
                # page size equivalence raw px vs source pt at scale
                if raw_p.get("width") and rp["width_pt"]:
                    sx = float(raw_p["width"]) / rp["width_pt"]
                    sy = float(raw_p["height"]) / rp["height_pt"]
                    sidecar["layout"]["raw_ocr_px_per_pt"] = [round(sx, 4), round(sy, 4)]
                # per-class (line-level)
                if rp["lines"] and raw_p.get("lines"):
                    cls_report = _match_classes(rp["lines"], raw_p["lines"])
                    sidecar["class_metrics"] = cls_report
                    matches = match_lines(rp["lines"], raw_p["lines"])
                    for m in matches:
                        cls = rp["lines"][m["ref"]].get("class") or "prose"
                        class_totals[cls].append((raw_p["lines"][m["out"]]["text"], rp["lines"][m["ref"]]["text"]))
            else:
                sidecar["systems"]["raw_ocr"] = {"available": False, "reason": "no raw page JSON"}

            # rendered PDF pages (word/libreoffice) and searchable pdf
            for eng_name, eng_pages in list(rendered_info.items()) + [("searchable_pdf", search_pages)]:
                if not eng_pages:
                    continue
                if i >= len(eng_pages):
                    sidecar["systems"][eng_name] = {"available": False, "reason": "page missing from PDF"}
                    continue
                ep = eng_pages[i]
                cm = content_metrics(rp["text"], ep["text"])
                ident = _identity_status(token, [p["text"] for p in eng_pages], page_index)
                entry: dict[str, Any] = {
                    "available": True,
                    "metrics": cm,
                    "identity": ident,
                    "chars": ep["chars"],
                }
                if eng_name in rendered_paths or eng_name == "searchable_pdf":
                    entry["page_size"] = _size_check((rp["width_pt"], rp["height_pt"]), (ep["width_pt"], ep["height_pt"]))
                sidecar["systems"][eng_name] = entry
                if i < len(source_pages) and "image" in ep and "image" in source_pages[i]:
                    sidecar["images"][eng_name] = image_metrics(source_pages[i]["image"], ep["image"])
            # overall page size check source vs reference page size
            if i < len(source_pages):
                sidecar["reference_render_size"] = _size_check(
                    (rp["width_pt"], rp["height_pt"]), (source_pages[i]["width_pt"], source_pages[i]["height_pt"])
                )
            sidecar_path = sidecar_dir / f"p{page_index:04d}.json"
            sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            all_sidecars.append(str(sidecar_path.relative_to(out)))
            per_page_raw.append(sidecar)

        doc_report["pages"] = len(ref_pages)
        doc_report["sidecars_dir"] = str(sidecar_dir.relative_to(out))
        doc_reports.append(doc_report)

    # 2) Aggregate system metrics (micro/macro over documents)
    system_names = ["raw_ocr", "docx_text", "word_pdf", "libreoffice_pdf", "searchable_pdf"]
    aggregate: dict[str, Any] = {}
    for sys_name in system_names:
        per_doc_metrics = []
        for dr in doc_reports:
            s = dr["systems"].get(sys_name)
            if isinstance(s, dict) and "metrics" in s:
                per_doc_metrics.append(s["metrics"])
        if per_doc_metrics:
            aggregate[sys_name] = {
                "documents": len(per_doc_metrics),
                "pooled": _pool_content(per_doc_metrics),
                "per_document": [
                    {
                        "document": dr["id"],
                        "cer_pct": dr["systems"][sys_name]["metrics"]["cer_pct"],
                        "wer_pct": dr["systems"][sys_name]["metrics"]["wer_pct"],
                        "der_pct": dr["systems"][sys_name]["metrics"]["der_pct"],
                        "exact": dr["systems"][sys_name]["metrics"]["exact"],
                    }
                    for dr in doc_reports
                    if isinstance(dr["systems"].get(sys_name), dict) and "metrics" in dr["systems"][sys_name]
                ],
            }
        else:
            aggregate[sys_name] = {"available": False}

    # 3) Paired bootstrap across systems with document CER pairs
    bootstraps: dict[str, Any] = {}
    available_systems = [s for s in system_names if len(per_doc_cer.get(s, [])) >= 1]
    for i in range(len(available_systems)):
        for j in range(i + 1, len(available_systems)):
            a, b = available_systems[i], available_systems[j]
            if len(per_doc_cer[a]) != len(per_doc_cer[b]):
                bootstraps[f"{a}_vs_{b}"] = {"available": False, "reason": "different document coverage"}
                continue
            res = paired_bootstrap_cer(per_doc_cer[a], per_doc_cer[b], n_boot=n_boot, seed=seed)
            res["baseline_system"] = a
            res["compared_system"] = b
            bootstraps[f"{a}_vs_{b}"] = res

    # 4) Copy/search aggregate
    copy_search: dict[str, Any] = {}
    by_eng: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in copy_search_rows:
        by_eng[row["engine"]].append(row)
    for eng, rows in sorted(by_eng.items()):
        q = sum(r["queries"] for r in rows)
        h = sum(r["hits"] for r in rows)
        entry = {
            "documents": len(rows),
            "queries": q,
            "hits": h,
            "hit_pct": round(100.0 * h / max(1, q), 2),
            "method": "strict_substring",
            "per_document": rows,
        }
        if any("pdfium_hits" in r for r in rows):
            ph = sum(r.get("pdfium_hits", 0) for r in rows)
            entry["pdfium_hits"] = ph
            entry["pdfium_hit_pct"] = round(100.0 * ph / max(1, q), 2)
        copy_search[eng] = entry

    # 5) Per-class aggregate over raw OCR line matches
    per_class_agg: dict[str, Any] = {}
    total_chars = total_edits = 0
    total_lines = total_exact = 0
    for cls, pairs in sorted(class_totals.items()):
        rc = sum(len(normalize_text(r)) for _, r in pairs)
        ed = sum(edit_distance(normalize_text(r), normalize_text(o)) for o, r in pairs)
        ex = sum(1 for o, r in pairs if normalize_text(o) == normalize_text(r))
        total_chars += rc
        total_edits += ed
        total_lines += len(pairs)
        total_exact += ex
        per_class_agg[cls] = {
            "matched_lines": len(pairs),
            "exact_lines": ex,
            "exact_pct": round(100.0 * ex / max(1, len(pairs)), 2),
            "cer_pct": round(100.0 * ed / max(1, rc), 3),
            "ref_chars": rc,
        }
    if per_class_agg:
        per_class_agg["_summary"] = {
            "macro_cer_pct": round(float(np.mean([v["cer_pct"] for k, v in per_class_agg.items() if k != "_summary"])), 3),
            "micro_cer_pct": round(100.0 * total_edits / max(1, total_chars), 3),
            "micro_exact_pct": round(100.0 * total_exact / max(1, total_lines), 2),
        }

    # 6) Tables aggregate
    table_agg: dict[str, Any] | None = None
    if table_reports:
        table_agg = {
            "documents_with_tables": len(table_reports),
            "per_document": [{k: v for k, v in t.items() if k != "failures"} for t in table_reports],
            "total_ref_cells": sum(t.get("ref_cells", 0) for t in table_reports),
            "total_matched_cells": sum(t.get("matched_cells", 0) for t in table_reports),
            "total_exact_cells": sum(t.get("exact_cells", 0) for t in table_reports),
            "missing_cells": sum(t.get("missing_cells", 0) for t in table_reports),
            "extra_cells": sum(t.get("extra_cells", 0) for t in table_reports),
        }
        total_ref = max(1, table_agg["total_ref_cells"])
        table_agg["exact_pct"] = round(100.0 * table_agg["total_exact_cells"] / total_ref, 2)

    report: dict[str, Any] = {
        "schema_version": 1,
        "tool": "eval/book_audit.py",
        "spec": str(spec_path),
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "environment": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "optional_dependencies": optional,
        },
        "render_engines": engine_results,
        "documents": doc_reports,
        "aggregate": aggregate,
        "paired_bootstrap": bootstraps,
        "copy_search": copy_search,
        "per_class_raw_ocr": per_class_agg,
        "tables": table_agg,
        "calibration": calibration_report(calibration_samples),
        "sidecars": all_sidecars,
        "limitations": [
            "Synthetic/CI bundle unless the caller supplies licensed real documents and human-verified references.",
            "DOCX text is scored document-level (logical XML text); page-level scores use rendered PDF pages and raw page JSON.",
            "Word-rendered PDFs may expose Arabic presentation-form ligatures to PDF text extraction; DOCX XML keeps logical Unicode.",
            "eval/score_suite.py needs Levenshtein/sacrebleu which are absent from the offline training venv; availability is probed and recorded.",
            "Layout bbox/IoU/center-offset metrics need element boxes; rendered PDFs are scored by page image SSIM/MAE + page size + content, while raw OCR page boxes are scored geometrically.",
            "PDF text layers extracted from Word/LibreOffice Arabic DOCX renders often come out in visual glyph order (presentation-form ligatures, reversed Latin/number tokens), so strict CER vs logical reference is dominated by extraction/bidi effects; glyph_bag_cer_pct (order-insensitive NFKC character bag) is reported alongside strict CER and is not a visual-fidelity proof.",
            "Copy/search hits for rendered PDFs are reported both as strict substring and PDFium textpage search; search of logical Latin/Arabic tokens can fail when the text layer is visual-order.",
            "Paired bootstrap CIs require >=30 document clusters before any general-superiority wording; smaller bundles are descriptive only.",
        ],
    }

    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "report.md").write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = ["# تقرير فحص الكتاب/المستند الموحد (P06)", ""]
    env = report["environment"]
    lines += [
        f"- المنصة: `{env['platform']}`؛ Python `{env['python']}`",
        f"- `eval/score_suite.py`: `{env['optional_dependencies'].get('score_suite')}`",
        f"- حزمة المواصفة: `{report['spec']}` (SHA-256 `{report['spec_sha256'][:16]}…`)",
        "",
        "## 1) تجميع المحتوى حسب النظام (micro/macro)",
        "",
        "| النظام | مستندات | CER micro % | CER macro % | WER micro % | DER % | ترتيب الأرقام % | CER حقيبة المحارف % | مستندات مطابقة |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, agg in report["aggregate"].items():
        if not agg.get("pooled"):
            lines.append(f"| {name} | 0 | - | - | - | - | - | - | - |")
            continue
        p = agg["pooled"]
        der = f"{p['der_pct']:.2f}" if p.get("der_pct") is not None else "n/a"
        dg = f"{p['digit_order_pct']:.2f}" if p.get("digit_order_pct") is not None else "n/a"
        bg = f"{p.get('macro_glyph_bag_cer_pct', 0.0):.3f}"
        lines.append(
            f"| {name} | {p['n_docs']} | {p['micro_cer_pct']:.3f} | {p['macro_cer_pct']:.3f} | {p['micro_wer_pct']:.3f} | {der} | {dg} | {bg} | {p['exact_docs']} |"
        )
    lines += ["", "## 2) القياس لكل مستند", ""]
    lines += ["| المستند | صفحات | systems متاحة |", "|---|---:|---|"]
    for d in report["documents"]:
        avail = [k for k, v in d["systems"].items() if isinstance(v, dict) and "metrics" in v]
        lines.append(f"| {d['id']} | {d['n_reference_pages']} | {', '.join(avail) or 'none'} |")
    if report.get("per_class_raw_ocr"):
        lines += ["", "## 3) per-class (سطور OCR الخام)", "", "| الصنف | سطور مطابقة | دقة تامة % | CER % |", "|---|---:|---:|---:|"]
        for cls, v in report["per_class_raw_ocr"].items():
            if cls.startswith("_"):
                continue
            lines.append(f"| {cls} | {v['matched_lines']} | {v['exact_pct']:.2f} | {v['cer_pct']:.3f} |")
        s = report["per_class_raw_ocr"]["_summary"]
        lines.append(f"\n- Macro CER: {s['macro_cer_pct']:.3f}% / Micro CER: {s['micro_cer_pct']:.3f}% / Micro exact: {s['micro_exact_pct']:.2f}%")
    if report.get("tables"):
        t = report["tables"]
        lines += [
            "",
            "## 4) مطابقة خلايا الجداول",
            "",
            f"- خلايا مرجعية: {t['total_ref_cells']}؛ مطابقة: {t['total_matched_cells']}؛ تامة: {t['total_exact_cells']} ({t['exact_pct']:.2f}%)؛ مفقودة: {t['missing_cells']}؛ زائدة: {t['extra_cells']}",
        ]
    if report.get("copy_search"):
        lines += [
            "",
            "## 5) اختبار النسخ/البحث حسب القارئ",
            "",
            "| القارئ | استعلامات | إصابات (substring) | نسبة % | إصابات PDFium | نسبة PDFium % |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for eng, v in report["copy_search"].items():
            ph = v.get("pdfium_hits")
            php = f"{v['pdfium_hit_pct']:.2f}" if ph is not None else "-"
            lines.append(
                f"| {eng} | {v['queries']} | {v['hits']} | {v['hit_pct']:.2f} | {ph if ph is not None else '-'} | {php} |"
            )
    if report.get("paired_bootstrap"):
        lines += ["", "## 6) paired bootstrap (تجميع بالوثيقة)", "", "| المقارنة (B-A) | مستندات | فرق CER (pp) | CI95 (pp) | يستثني الصفر | ادعاء تفوق عام |", "|---|---:|---:|---|---|---|"]
        for key, v in report["paired_bootstrap"].items():
            if not v.get("available"):
                lines.append(f"| {key} | - | - | - | - | - |")
                continue
            lines.append(
                f"| {v['baseline_system']} → {v['compared_system']} | {v['n_docs']} | {v['pooled_delta_cer_pp']:.3f} | [{v['ci95_pp'][0]:.3f}, {v['ci95_pp'][1]:.3f}] | {v['ci_excludes_zero']} | {v['claim_general_superiority']} |"
            )
    cal = report.get("calibration") or {}
    lines += ["", "## 7) معايرة الثقة", "", f"- `{cal}`"]
    lines += ["", "## 8) محركات التصيير", ""]
    for eng, info in report.get("render_engines", {}).items():
        ok = sum(1 for v in info.get("renders", {}).values() if v.get("ok"))
        total = len(info.get("renders", {}))
        lines.append(f"- {eng}: {ok}/{total} نجحت (متاح={info.get('available')})")
    lines += ["", "## 9) القيود", ""]
    lines += [f"- {x}" for x in report.get("limitations", [])]
    lines += ["", f"- Sidecars: {len(report.get('sidecars', []))} ملف JSON لكل صفحة (منفصلة عن ملفات الصفحات الأصلية)."]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Unified book/document audit (P06 A46-A50)")
    ap.add_argument("--spec", type=Path, required=True, help="bundle spec JSON")
    ap.add_argument("--out", type=Path, required=True, help="report directory")
    ap.add_argument("--engines", default="word,libreoffice", help="comma list: word,libreoffice")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scale", type=float, default=1.0, help="PDFium page render scale for image metrics")
    args = ap.parse_args(argv)
    engines = [e.strip() for e in args.engines.split(",") if e.strip()]
    report = audit(args.spec, args.out, engines=engines, n_boot=args.bootstrap, seed=args.seed, render_scale=args.scale)
    agg = report["aggregate"]
    summary = {
        k: (v.get("pooled", {}).get("micro_cer_pct") if isinstance(v, dict) else None) for k, v in agg.items()
    }
    print(json.dumps({"out": str(args.out), "systems_micro_cer_pct": summary}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
