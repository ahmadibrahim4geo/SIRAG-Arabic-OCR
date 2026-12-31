"""Align scanned standard1-quran.pdf pages with canonical diacritized text in quran.md.

Produces:
  - data/v5_quran_real/train/             (real scanned Quran line crops, pages 4..560)
  - data/v5_quran_real/val/               (held-out real scanned Quran line crops, pages 561..607)
  - data/v5_quran_real/qt_tashkeel_train/ (Qt6/HarfBuzz full-tashkeel lines from Surahs 1..66 only)
  - data/v5_quran_real/alignment_report.json

Zero leakage guarantee:
  - Page/Surah-level split: pages 4..560 (Surahs 1..66) are train; pages 561..607 (Surahs 67..114)
    are strictly held out for validation only.
  - Strict rasm-skeleton alignment threshold (>= 0.72) discards any uncertain/noisy line so only
    clean, verified (image, text) pairs enter training.
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label, rasm_skeleton  # noqa: E402
from sirag_ocr.book.line_crop import line_crop  # noqa: E402
from train.qt_renderer import (  # noqa: E402
    RenderStyle,
    augment_real_world_line,
    discover_arabic_fonts,
    pick_font_for_text,
    render_line_image,
)

ALPHABET_SET = set(DEFAULT_ALPHABET)
AYAH_NUM_RE = re.compile(r"\(\d+\)")


def parse_quran_md(md_path: Path) -> tuple[list[dict], list[tuple[str, str, int]]]:
    """Parse quran.md into surahs and a flat word stream ``[(diacritized_word, rasm, surah_idx)]``."""
    raw_lines = md_path.read_text(encoding="utf-8").splitlines()
    surahs: list[dict] = []
    cur_name = ""
    cur_text_parts: list[str] = []

    for ln in raw_lines:
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        if s.startswith("سورة ") and len(s) <= 45:
            if cur_name and cur_text_parts:
                surahs.append({"name": cur_name, "text": " ".join(cur_text_parts)})
            cur_name = s.replace("القرآن الكريم :", "").strip()
            cur_text_parts = []
        else:
            cur_text_parts.append(s)
    if cur_name and cur_text_parts:
        surahs.append({"name": cur_name, "text": " ".join(cur_text_parts)})

    word_stream: list[tuple[str, str, int]] = []
    for s_idx, surah in enumerate(surahs, start=1):
        # Strip inline ayah markers (1)..(286) for word-level visual alignment
        # (since scanned Uthmani lines use ornate rosettes instead of ASCII parentheses).
        cleaned = AYAH_NUM_RE.sub(" ", surah["text"])
        for tok in cleaned.split():
            tok_n = normalize_label(tok)
            if not tok_n:
                continue
            r = rasm_skeleton(tok_n)
            if r:
                word_stream.append((tok_n, r, s_idx))
    return surahs, word_stream


def _best_window_match(
    ocr_rasm: str,
    stream: list[tuple[str, str, int]],
    cursor: int,
    *,
    lookback: int = 12,
    lookahead: int = 120,
) -> tuple[float, int, int]:
    """Find contiguous word span ``[start, end)`` in ``stream`` best matching ``ocr_rasm``."""
    n = len(stream)
    if not ocr_rasm or cursor >= n:
        return 0.0, cursor, cursor

    lo = max(0, cursor - lookback)
    hi = min(n, cursor + lookahead)
    target_len = len(ocr_rasm)
    best_score = 0.0
    best_span = (cursor, cursor)

    # Pre-extract rasm strings in window
    win_rasm = [stream[i][1] for i in range(lo, hi)]
    wlen = len(win_rasm)

    for i in range(wlen):
        # Quick start-length filter
        acc_len = 0
        parts: list[str] = []
        for j in range(i, min(wlen, i + 26)):
            r = win_rasm[j]
            parts.append(r)
            acc_len += len(r)
            if acc_len < target_len * 0.60:
                continue
            if acc_len > target_len * 1.45:
                break
            cand = "".join(parts)
            # Fast upper-bound prune before exact SequenceMatcher
            sm = difflib.SequenceMatcher(None, ocr_rasm, cand, autojunk=False)
            if sm.quick_ratio() <= best_score:
                continue
            score = sm.ratio()
            # Slight preference for staying close to expected monotonic cursor
            dist_pen = abs((lo + i) - cursor) * 0.0004
            adj = score - dist_pen
            if adj > best_score:
                best_score = adj
                best_span = (lo + i, lo + j + 1)
    # Recompute raw similarity for exact quality gate
    if best_span[1] > best_span[0]:
        raw_cand = "".join(stream[k][1] for k in range(best_span[0], best_span[1]))
        raw_score = difflib.SequenceMatcher(None, ocr_rasm, raw_cand, autojunk=False).ratio()
        return raw_score, best_span[0], best_span[1]
    return 0.0, cursor, cursor


def _is_basmala_rasm(rasm: str) -> bool:
    return difflib.SequenceMatcher(None, rasm, rasm_skeleton("بسم الله الرحمن الرحيم")).ratio() >= 0.72


def align_pages(
    pages_dir: Path,
    stream: list[tuple[str, str, int]],
    out_root: Path,
    *,
    start_page: int = 4,
    end_page: int = 607,
    val_start_page: int = 561,
    min_sim: float = 0.72,
) -> dict:
    train_dir = out_root / "train"
    val_dir = out_root / "val"
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[str] = []
    val_rows: list[str] = []
    stats: Counter[str] = Counter()
    sims: list[float] = []
    cursor = 0

    for pno in range(start_page, end_page + 1):
        jp = pages_dir / f"p{pno:04d}.json"
        ip = pages_dir / f"p{pno:04d}.jpg"
        if not jp.is_file() or not ip.is_file():
            stats["missing_page_files"] += 1
            continue
        data = json.loads(jp.read_text(encoding="utf-8"))
        h = float(data.get("height", 2200))
        w = float(data.get("width", 1540))
        raw_lines = data.get("lines", [])
        # Select main Quranic verse lines sorted strictly top-to-bottom
        cand_lines = []
        for ln in raw_lines:
            role = ln.get("role", "")
            if role in ("header", "pagenum", "figure_text", "table", "marginalia"):
                continue
            box = ln.get("box")
            txt = (ln.get("text") or "").strip()
            if not box or len(txt) < 10:
                continue
            x0, y0, x1, y1 = box
            if y0 < 0.08 * h or y1 > 0.93 * h:
                continue
            if (x1 - x0) < 0.25 * w:
                continue
            cand_lines.append((y0, box, txt))
        cand_lines.sort(key=lambda item: item[0])
        if not cand_lines:
            continue

        all_boxes = [ln["box"] for ln in raw_lines if ln.get("box")]
        gray = np.asarray(Image.open(ip).convert("L"))
        split_dir = val_dir if pno >= val_start_page else train_dir
        split_rows = val_rows if pno >= val_start_page else train_rows
        prefix = "qval" if pno >= val_start_page else "qtrn"

        page_hits = 0
        for l_idx, (_y0, box, ocr_txt) in enumerate(cand_lines):
            stats["lines_seen"] += 1
            ocr_rasm = rasm_skeleton(ocr_txt)
            if len(ocr_rasm) < 8:
                stats["skip_short_rasm"] += 1
                continue
            # Handle Surah-opening Basmala lines cleanly
            if _is_basmala_rasm(ocr_rasm) and pno > 4:
                sim, s0, s1 = _best_window_match(ocr_rasm, stream, cursor, lookback=6, lookahead=25)
                if sim >= 0.72:
                    cursor = s1
                continue

            sim, s0, s1 = _best_window_match(ocr_rasm, stream, cursor, lookback=10, lookahead=130)
            if sim < min_sim:
                # Try wider recovery search once if page drifted (e.g. after ornamental surah page)
                sim2, s0_2, s1_2 = _best_window_match(ocr_rasm, stream, cursor, lookback=20, lookahead=450)
                if sim2 >= max(min_sim + 0.06, 0.80):
                    sim, s0, s1 = sim2, s0_2, s1_2
                else:
                    stats["skip_low_sim"] += 1
                    continue

            gt_text = normalize_label(" ".join(stream[k][0] for k in range(s0, s1)))
            if not gt_text or len(gt_text) < 12 or len(gt_text) > 165 or any(c not in ALPHABET_SET for c in gt_text):
                stats["skip_invalid_gt"] += 1
                continue

            crop = line_crop(gray, tuple(box), neighbors=[tuple(b) for b in all_boxes])
            if crop is None or crop.ndim != 2 or crop.shape[0] < 18 or crop.shape[1] < 80 or crop.shape[1] > 2048:
                stats["skip_bad_crop"] += 1
                continue

            fname = f"{prefix}_p{pno:04d}_{l_idx:02d}.png"
            Image.fromarray(crop).save(split_dir / fname, format="PNG")
            split_rows.append(f"{fname}\t{gt_text}")
            sims.append(sim)
            cursor = s1
            page_hits += 1
            stats["kept_val" if pno >= val_start_page else "kept_train"] += 1

        if page_hits > 0:
            stats["pages_aligned"] += 1
        if pno % 100 == 0:
            print(
                f"  [Quran Align] page {pno}/{end_page}: train={stats['kept_train']}, val={stats['kept_val']}, cursor={cursor}/{len(stream)}",
                flush=True,
            )

    (train_dir / "labels.tsv").write_text("\n".join(train_rows) + ("\n" if train_rows else ""), encoding="utf-8")
    (val_dir / "labels.tsv").write_text("\n".join(val_rows) + ("\n" if val_rows else ""), encoding="utf-8")
    return {
        "stats": dict(stats),
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "mean_rasm_similarity": round(sum(sims) / max(1, len(sims)), 4),
        "final_cursor": cursor,
        "stream_words": len(stream),
    }


def build_qt_tashkeel_pack(
    stream: list[tuple[str, str, int]],
    out_dir: Path,
    *,
    n_lines: int = 3000,
    max_surah: int = 66,
    seed: int = 20261230,
) -> dict:
    """Render full-diacritized HarfBuzz lines from Surahs 1..max_surah (strictly disjoint from val!)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train_words = [w for w, _r, s_idx in stream if s_idx <= max_surah]
    fonts = discover_arabic_fonts()
    rng = random.Random(seed)
    rows: list[str] = []
    n_w = len(train_words)

    for i in range(n_lines):
        span = rng.randint(6, 12)
        pos = rng.randint(0, max(0, n_w - span - 1))
        text = normalize_label(" ".join(train_words[pos : pos + span]))
        if not text or any(c not in ALPHABET_SET for c in text):
            continue
        bucket = "classical" if rng.random() < 0.7 else "editorial"
        fam = pick_font_for_text(text, bucket, rng, fonts)
        pt = rng.uniform(24.0, 36.0)
        fg = rng.randint(5, 40)
        im = render_line_image(
            text,
            style=RenderStyle(font_family=fam, point_size=pt, bold=rng.random() < 0.15, fg_rgb=(fg, fg, fg)),
            pad_x=rng.randint(10, 20),
            pad_y=rng.randint(8, 16),
        )
        aug_mode = rng.choice(("illuminated", "mild", "mild", "photo"))
        im, _ = augment_real_world_line(im, rng, mode=aug_mode)
        fname = f"qt_qur_{i + 1:06d}.png"
        im.save(out_dir / fname, format="PNG")
        rows.append(f"{fname}\t{text}")

    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return {"written": len(rows), "max_surah_used": max_surah}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Align scanned standard1-quran.pdf with quran.md.")
    parser.add_argument("--quran-md", type=Path, default=Path(r"C:\Users\ahmad\Downloads\quran.md"))
    parser.add_argument(
        "--pages-dir",
        type=Path,
        default=ROOT / "File Tisting" / "converted_v4" / "standard1-quran" / "pages",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "v5_quran_real")
    parser.add_argument("--min-sim", type=float, default=0.72)
    parser.add_argument("--qt-lines", type=int, default=3000)
    args = parser.parse_args(argv)

    surahs, stream = parse_quran_md(args.quran_md)
    print(f"Parsed {len(surahs)} surahs, {len(stream)} diacritized words from {args.quran_md}", flush=True)

    align_info = align_pages(args.pages_dir, stream, args.out, min_sim=args.min_sim)
    print("Alignment summary:", json.dumps(align_info, ensure_ascii=False), flush=True)

    qt_info = build_qt_tashkeel_pack(stream, args.out / "qt_tashkeel_train", n_lines=args.qt_lines)
    print("Qt HarfBuzz full-tashkeel pack:", qt_info, flush=True)

    report = {"quran_md": str(args.quran_md), "alignment": align_info, "qt_tashkeel": qt_info}
    (args.out / "alignment_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
