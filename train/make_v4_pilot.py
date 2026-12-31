"""Create a deterministic stratified pilot subset (default 4,800 lines) of ``data/v4_clean``.

Used only for the P02 learning-rate / EMA pilot per plan A16 (2,000-5,000 lines). Images are
hard-linked from the clean pack (sources untouched); the final longer run uses the full pack.

Usage:
    python train/make_v4_pilot.py --src data/v4_clean --out data/v4_pilot --lines 4800 --seed 42
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from build_v3_pack import link_or_copy  # noqa: E402
from clean_v2_pack import read_rows, write_split  # noqa: E402
from sirag_ocr.alphabet import normalize_label  # noqa: E402

TRAIN_SPLITS = [
    "synth_train",
    "polish_train",
    "real_replay",
    "negatives",
    "tashkeel_train",
    "hard_mixed_train",
    "synth_extra_train",
    "pdf_real_train",
    "v4_space_train",
    "v4_tashkeel_train",
    "v4_latin_train",
    "v4_numeric_train",
    "v4_kashida_train",
    "v4_glyph_train",
    "v4_general_train",
    "pdf_real_train_v4",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/v4_clean"))
    parser.add_argument("--out", type=Path, default=Path("data/v4_pilot"))
    parser.add_argument("--lines", type=int, default=4800)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    src = args.src if args.src.is_absolute() else ROOT / args.src
    out = args.out if args.out.is_absolute() else ROOT / args.out
    splits = {s: read_rows(src / s) for s in TRAIN_SPLITS}
    total = sum(len(v) for v in splits.values())
    target = min(args.lines, total)
    rng = random.Random(args.seed)
    counts: dict[str, int] = {}
    assigned = 0
    for s in TRAIN_SPLITS:
        n = int(round(target * len(splits[s]) / total))
        n = min(n, len(splits[s]))
        counts[s] = n
        assigned += n
    # distribute rounding remainder deterministically to largest splits.
    order = sorted(TRAIN_SPLITS, key=lambda s: (-len(splits[s]), s))
    i = 0
    while assigned < target:
        s = order[i % len(order)]
        if counts[s] < len(splits[s]):
            counts[s] += 1
            assigned += 1
        i += 1
    while assigned > target:
        s = order[i % len(order)]
        if counts[s] > 0:
            counts[s] -= 1
            assigned -= 1
        i += 1

    train_dir = out / "train"
    if train_dir.exists():
        shutil.rmtree(train_dir)
    train_dir.mkdir(parents=True, exist_ok=True)
    all_rows: list[tuple[str, str, str | None]] = []
    for s in TRAIN_SPLITS:
        rows = splits[s]
        n = counts[s]
        # deterministic uniform spread across TSV order (no random seed dependence of row choice)
        idx = [int((k + 0.5) * len(rows) / n) for k in range(n)] if n else []
        picked = [rows[i] for i in idx]
        for name, text, base in picked:
            dest_name = f"{s}__{name}"
            link_or_copy(src / s / name, train_dir / dest_name)
            all_rows.append((dest_name, text, base))
    # deterministic shuffle of the combined TSV so split order does not bias batching.
    rng.shuffle(all_rows)
    write_split(train_dir, all_rows)
    # dedupe source names across splits (names already prefixed per split; unique)
    labels = {normalize_label(t) for _, t, _ in all_rows}
    meta = {
        "schema_version": 1,
        "src": str(args.src).replace("\\", "/"),
        "out": str(args.out).replace("\\", "/"),
        "target_rows": args.lines,
        "rows": len(all_rows),
        "unique_labels": len(labels),
        "seed": args.seed,
        "per_split": counts,
        "note": "Stratified pilot subset of data/v4_clean (hard links, labels.tsv subset); for P02 A16/A17 pilot only.",
    }
    (out / "pilot_manifest.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {len(all_rows)} pilot rows -> {train_dir} ({len(labels)} unique labels)")
    for s in TRAIN_SPLITS:
        print(f"  {s:18s} {counts[s]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
