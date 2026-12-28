"""Build a cleaned, leak-checked SIRAG v2 training pack (``data/v2_clean``) from ``data/v2_pack``.

The original pack is never modified. Cleaning rules (all counted in ``clean_manifest.json``):
- Excludes ``pdf_mixed_detox`` entirely (1200/1200 images are blank white yet carry text labels).
- Drops corrupted Latin spacing artifacts inherited from v1 pseudo-labels
  (e.g. ``Principles ofGeomorphology``, ``McDiarmid,F.A.``, ``1899The``).
- Caps duplicate labels: ``synth_train`` keeps at most 2 renderings per normalized label, or 1 when
  the same label already exists as a real replay image; ``polish_train`` drops labels already kept
  in ``synth_train``/``real_replay`` and caps the rest at 2. Validation splits keep unique labels
  that do not occur in any training split.
- Generates deterministic negative samples (blank paper, noise, ruled lines, specks, tables) with
  empty labels so the reader can learn to emit nothing on blank/non-text inputs.
- Optional ``--block-holdout DIR`` enforces a 5-gram leak gate against a held-out ``labels.tsv``.

Usage:
    python train/clean_v2_pack.py --src data/v2_pack --out data/v2_clean \
        --block-holdout data/v2_holdout_audited/dev data/v2_holdout_audited/test
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

try:
    from sirag_ocr.alphabet import DEFAULT_ALPHABET, base_text, normalize_label
except ImportError:  # running as a plain script from the repo root
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from sirag_ocr.alphabet import DEFAULT_ALPHABET, base_text, normalize_label

VALID_SET = set(DEFAULT_ALPHABET)
BAD_CHARS_RE = re.compile(r"[\ufffd\uE000-\uF8FF]")
LATIN_RE = re.compile(r"[A-Za-z]")
# v1 pseudo-label spacing corruption patterns (only applied to labels that contain Latin letters).
LATIN_SPACING_RE = re.compile(
    r"[A-Za-z],[A-Za-z]"
    r"|\b(?:of|and|the|in|to|for|with|on|by|from)(?=[A-Z][a-z])"
    r"|\d[A-Z][a-z]{2,}"
)

# Split policy: name -> (max copies per normalized label, whether to skip labels seen in real_replay)
TRAIN_SPLIT_RULES = {
    "synth_train": {"cap": 2, "cap_if_real": 1},
    "polish_train": {"cap": 2, "skip_if_in_other_train": True},
    "real_replay": {"cap": 1},
}
VAL_SPLITS = ("synth_val", "polish_val")
EXCLUDED_SPLITS = {
    "pdf_mixed_detox": "all 1200 PNGs are blank white (std=0) while labeled with text; unusable/harmful",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(folder: Path, tsv_name: str = "labels.tsv") -> list[tuple[str, str, str | None]]:
    rows: list[tuple[str, str, str | None]] = []
    for ln in (folder / tsv_name).read_text(encoding="utf-8").splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        base = parts[2] if len(parts) >= 3 and parts[2].strip() in ("0", "1") else None
        rows.append((parts[0], parts[1], base))
    return rows


def spacing_artifact(text: str) -> bool:
    if not LATIN_RE.search(text):
        return False
    return bool(LATIN_SPACING_RE.search(text))


def invalid_char(text: str) -> bool:
    if BAD_CHARS_RE.search(text):
        return True
    return any(ord(ch) < 32 for ch in text)


def five_grams(text: str) -> set[str]:
    ws = base_text(normalize_label(text)).split()
    return {" ".join(ws[i : i + 5]) for i in range(max(0, len(ws) - 4))}


def load_blocked_ngrams(holdout_dirs: list[Path]) -> tuple[set[str], list[str]]:
    blocked: set[str] = set()
    loaded_from: list[str] = []
    for d in holdout_dirs:
        tsv = d / "labels.tsv"
        if not tsv.is_file():
            print(f"[block-holdout] skip missing {tsv}", file=sys.stderr)
            continue
        rows = read_rows(d)
        loaded_from.append(str(d))
        for _, text, _ in rows:
            blocked |= five_grams(text)
    return blocked, loaded_from


def make_negative_image(kind: int, rng: np.random.default_rng) -> np.ndarray:
    w = int(rng.integers(140, 1150))
    h = int(rng.integers(28, 96))
    if kind == 0:  # flat blank / near-white
        bg = int(rng.integers(246, 256))
        img = np.full((h, w), bg, np.float32)
    elif kind == 1:  # paper grain + gradient
        base = float(rng.uniform(232, 252))
        img = np.full((h, w), base, np.float32)
        gx = np.linspace(rng.uniform(-6, 6), rng.uniform(-6, 6), w, dtype=np.float32)
        img += gx[None, :] + rng.normal(0, rng.uniform(1.5, 6.0), (h, w)).astype(np.float32)
    elif kind == 2:  # horizontal rules
        img = np.full((h, w), float(rng.uniform(236, 252)), np.float32)
        img += rng.normal(0, rng.uniform(0.5, 2.5), (h, w)).astype(np.float32)
        for _ in range(int(rng.integers(1, 4))):
            y = int(rng.integers(2, max(3, h - 2)))
            thick = int(rng.integers(1, 3))
            x0 = int(rng.integers(0, max(1, w // 5)))
            x1 = int(rng.integers(max(x0 + 5, 3 * w // 5), w + 1))
            shade = float(rng.uniform(40, 190))
            img[y : min(h, y + thick), x0:x1] = shade
    elif kind == 3:  # table / grid fragments
        img = np.full((h, w), float(rng.uniform(238, 252)), np.float32)
        shade = float(rng.uniform(70, 190))
        for _ in range(int(rng.integers(2, 5))):
            y = int(rng.integers(1, max(2, h - 1)))
            img[y : y + int(rng.integers(1, 3)), :] = shade
        for _ in range(int(rng.integers(1, 5))):
            x = int(rng.integers(1, max(2, w - 1)))
            img[:, x : x + int(rng.integers(1, 3))] = shade
    elif kind == 4:  # specks / dots below text size
        img = np.full((h, w), float(rng.uniform(242, 255)), np.float32)
        for _ in range(int(rng.integers(1, 5))):
            cx, cy = int(rng.integers(2, w - 2)), int(rng.integers(2, h - 2))
            r = int(rng.integers(1, 3))
            cv2.circle(img, (cx, cy), r, float(rng.uniform(20, 140)), -1)
    elif kind == 5:  # strong sensor noise (no ink)
        img = rng.normal(float(rng.uniform(140, 220)), float(rng.uniform(18, 55)), (h, w)).astype(np.float32)
    else:  # bordered blank cell / framed white area
        img = np.full((h, w), float(rng.uniform(240, 254)), np.float32)
        img += rng.normal(0, rng.uniform(0.4, 2.0), (h, w)).astype(np.float32)
        x0, y0 = int(rng.integers(0, max(1, w // 4))), int(rng.integers(0, max(1, h // 4)))
        x1, y1 = int(rng.integers(max(x0 + 5, 3 * w // 4), w)), int(rng.integers(max(y0 + 5, 3 * h // 4), h))
        cv2.rectangle(img, (x0, y0), (x1, y1), float(rng.uniform(40, 170)), int(rng.integers(1, 3)))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if kind in (1, 5) and rng.random() < 0.5:
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(50, 92))])
        img = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return img


def generate_negatives(out_dir: Path, count: int, seed: int) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    rows: list[str] = []
    for i in range(count):
        img = make_negative_image(i % 7, rng)
        name = f"neg_{i:05d}.png"
        cv2.imwrite(str(out_dir / name), img)
        rows.append(f"{name}\t")
    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return rows


def write_split(out_dir: Path, rows: list[tuple[str, str, str | None]]) -> None:
    lines = []
    for name, text, base in rows:
        lines.append(f"{name}\t{text}\t{base}" if base is not None else f"{name}\t{text}")
    (out_dir / "labels.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def filter_rows(
    rows: list[tuple[str, str, str | None]],
) -> tuple[list[tuple[str, str, str | None]], dict[str, int]]:
    kept: list[tuple[str, str, str | None]] = []
    dropped: collections.Counter[str] = collections.Counter()
    for name, raw, base in rows:
        if not raw.strip():
            dropped["empty_label"] += 1
            continue
        if invalid_char(raw):
            dropped["bad_chars"] += 1
            continue
        norm = normalize_label(raw)
        if not norm:
            dropped["empty_after_normalize"] += 1
            continue
        if spacing_artifact(norm):
            dropped["latin_spacing_artifact"] += 1
            continue
        if any(ch not in VALID_SET for ch in norm):
            dropped["oov_chars"] += 1
            continue
        kept.append((name, raw, base))
    return kept, dict(dropped)


def dedupe_rows(
    rows: list[tuple[str, str, str | None]],
    *,
    cap: int,
    cap_if_real: int | None = None,
    real_labels: set[str] | None = None,
    skip_labels: set[str] | None = None,
) -> tuple[list[tuple[str, str, str | None]], dict[str, int]]:
    kept: list[tuple[str, str, str | None]] = []
    counts: collections.Counter[str] = collections.Counter()
    stats = collections.Counter()
    real_labels = real_labels or set()
    skip_labels = skip_labels or set()
    for name, raw, base in rows:
        label = normalize_label(raw)
        if label in skip_labels:
            stats["duplicate_of_other_train_split"] += 1
            continue
        limit = cap_if_real if (cap_if_real is not None and label in real_labels) else cap
        if counts[label] >= limit:
            stats["over_label_cap"] += 1
            continue
        counts[label] += 1
        kept.append((name, raw, base))
    return kept, dict(stats)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/v2_pack"))
    parser.add_argument("--out", type=Path, default=Path("data/v2_clean"))
    parser.add_argument("--negatives", type=int, default=420, help="number of negative samples to generate")
    parser.add_argument("--neg-seed", type=int, default=20261227)
    parser.add_argument(
        "--block-holdout",
        type=Path,
        nargs="*",
        default=[],
        help="folders containing holdout labels.tsv; any train/val row with a 5-gram overlap is dropped",
    )
    parser.add_argument("--overwrite", action="store_true", help="replace an existing --out directory")
    args = parser.parse_args(argv)

    if not (args.src / "synth_train" / "labels.tsv").is_file():
        parser.error(f"source pack not found: {args.src}")
    if args.out.exists() and any(args.out.iterdir()):
        if not args.overwrite:
            parser.error(f"{args.out} already exists and is not empty; pass --overwrite or choose a new --out")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    blocked, blocked_from = load_blocked_ngrams(list(args.block_holdout))
    manifest: dict = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_pack": str(args.src),
        "rules": {
            "excluded_splits": EXCLUDED_SPLITS,
            "latin_spacing_regex": LATIN_SPACING_RE.pattern,
            "synth_train": "valid labels; cap 2 per normalized label (cap 1 if label exists in real_replay)",
            "polish_train": "valid labels; skip labels kept in synth_train/real_replay; cap 2 per label",
            "real_replay": "valid labels; cap 1 per normalized label",
            "val": "valid labels; unique per normalized label; drop labels present in any train split",
            "negatives": "synthetic blank/noise/rule/speck/table images with empty labels",
            "block_holdout": {"folders": blocked_from, "n_5grams": len(blocked)},
        },
        "excluded": {"pdf_mixed_detox": EXCLUDED_SPLITS["pdf_mixed_detox"]},
        "splits": {},
        "negatives": {},
    }

    # 1) Filter + dedupe real replay first so other splits can reference its kept labels.
    raw_by_split: dict[str, list[tuple[str, str, str | None]]] = {}
    for split in ("real_replay", "synth_train", "polish_train", *VAL_SPLITS):
        folder = args.src / split
        if not (folder / "labels.tsv").is_file():
            print(f"[warn] missing split {split}", file=sys.stderr)
            continue
        raw_by_split[split] = read_rows(folder)

    if blocked:
        manifest["rules"]["block_holdout"]["dropped_per_split"] = {}
        gated: dict[str, list[tuple[str, str, str | None]]] = {}
        for split, rows in raw_by_split.items():
            keep, drop_n = [], 0
            for row in rows:
                if five_grams(row[1]) & blocked:
                    drop_n += 1
                else:
                    keep.append(row)
            gated[split] = keep
            manifest["rules"]["block_holdout"]["dropped_per_split"][split] = drop_n
        raw_by_split = gated

    real_kept: list[tuple[str, str, str | None]] = []
    real_labels: set[str] = set()
    if "real_replay" in raw_by_split:
        filtered, fstats = filter_rows(raw_by_split["real_replay"])
        kept, dstats = dedupe_rows(filtered, cap=TRAIN_SPLIT_RULES["real_replay"]["cap"])
        real_kept = kept
        real_labels = {normalize_label(t) for _, t, _ in kept}
        manifest["splits"]["real_replay"] = {
            "raw": len(raw_by_split["real_replay"]),
            "kept": len(kept),
            "unique_labels": len(real_labels),
            "dropped": {**fstats, **dstats},
            "pseudo_labels": True,
            "label_source": "v1.onnx greedy decode (pseudo-labels); Latin spacing artifacts removed",
        }

    train_labels: set[str] = set(real_labels)
    kept_by_split: dict[str, list[tuple[str, str, str | None]]] = {"real_replay": real_kept}

    if "synth_train" in raw_by_split:
        filtered, fstats = filter_rows(raw_by_split["synth_train"])
        kept, dstats = dedupe_rows(filtered, cap=2, cap_if_real=1, real_labels=real_labels)
        kept_by_split["synth_train"] = kept
        train_labels |= {normalize_label(t) for _, t, _ in kept}
        manifest["splits"]["synth_train"] = {
            "raw": len(raw_by_split["synth_train"]),
            "kept": len(kept),
            "unique_labels": len({normalize_label(t) for _, t, _ in kept}),
            "dropped": {**fstats, **dstats},
        }

    if "polish_train" in raw_by_split:
        filtered, fstats = filter_rows(raw_by_split["polish_train"])
        kept, dstats = dedupe_rows(filtered, cap=2, skip_labels=train_labels)
        kept_by_split["polish_train"] = kept
        train_labels |= {normalize_label(t) for _, t, _ in kept}
        manifest["splits"]["polish_train"] = {
            "raw": len(raw_by_split["polish_train"]),
            "kept": len(kept),
            "unique_labels": len({normalize_label(t) for _, t, _ in kept}),
            "base_1_rows": sum(1 for _, _, b in kept if b == "1"),
            "dropped": {**fstats, **dstats},
        }

    for split in VAL_SPLITS:
        if split not in raw_by_split:
            continue
        filtered, fstats = filter_rows(raw_by_split[split])
        kept_unique, dstats = dedupe_rows(filtered, cap=1)
        kept = [(n, t, b) for n, t, b in kept_unique if normalize_label(t) not in train_labels]
        dropped_train_dup = len(kept_unique) - len(kept)
        kept_by_split[split] = kept
        manifest["splits"][split] = {
            "raw": len(raw_by_split[split]),
            "kept": len(kept),
            "dropped": {**fstats, **dstats, "label_in_train": dropped_train_dup},
        }

    # 2) Write splits (copy images only for kept rows).
    for split, rows in kept_by_split.items():
        if split == "real_replay":
            dst = args.out / split
            dst.mkdir(parents=True, exist_ok=True)
            for name, _, _ in rows:
                shutil.copy2(args.src / split / name, dst / name)
            write_split(dst, rows)
            continue
        dst = args.out / split
        dst.mkdir(parents=True, exist_ok=True)
        for name, _, _ in rows:
            shutil.copy2(args.src / split / name, dst / name)
        write_split(dst, rows)

    # 3) Negatives.
    neg_rows = generate_negatives(args.out / "negatives", args.negatives, args.neg_seed)
    manifest["negatives"] = {"count": len(neg_rows), "seed": args.neg_seed, "types": 7}

    # 4) Checksums + totals.
    for split in list(kept_by_split) + ["negatives"]:
        tsv = args.out / split / "labels.tsv"
        if tsv.is_file():
            manifest["splits"].setdefault(split, {})["labels_sha256"] = _sha256_file(tsv)
    manifest["train_pool_total"] = sum(
        len(kept_by_split.get(s, [])) for s in ("synth_train", "real_replay", "polish_train")
    ) + len(neg_rows)
    manifest["train_pool_without_negatives"] = sum(
        len(kept_by_split.get(s, [])) for s in ("synth_train", "real_replay", "polish_train")
    )
    (args.out / "clean_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(manifest["splits"], ensure_ascii=False, indent=2))
    print(f"train_pool_without_negatives={manifest['train_pool_without_negatives']} negatives={len(neg_rows)}")
    print(f"Wrote {args.out} (source pack untouched)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
