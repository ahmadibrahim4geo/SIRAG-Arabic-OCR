"""Tests for the A13 V4 local-pack contamination extension in eval/audit_contamination.py."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from eval.audit_contamination import audit_v4_local_pack


def _write_split(folder: Path, rows: list[tuple[str, str]], *, fill: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (text, color) in enumerate(rows):
        name = f"img_{i}.png"
        img = Image.new("RGB", (48, 24), (255, 255, 255))
        # deterministic distinct simple pattern differing by color
        for x in range(4, 40):
            img.putpixel((x, 12), (color, color, color))
        img.putpixel((10 + fill, 8), (0, 0, 0))
        img.save(folder / name)
        lines.append(f"{name}\t{text}")
    (folder / "labels.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_v4_local_pack_extension_detects_image_text_and_sequence_signals(tmp_path: Path) -> None:
    pack = tmp_path / "pack"
    holdout = tmp_path / "holdout"
    # Identical image in train_a and holdout (fill same => identical bytes).
    _write_split(
        pack / "train_a",
        [
            ("كِتَابُ الْعِلْمِ النَّافِعُ", 10),
            ("نص تدريبي آخر مختلف تماما هنا", 20),
        ],
        fill=3,
    )
    # A different split sharing a 3-word sequence with the holdout label.
    _write_split(
        pack / "train_b",
        [
            ("كتاب العلم النافع في المكتبة", 40),
        ],
        fill=5,
    )
    _write_split(
        holdout,
        [
            ("كتاب العلم النافع", 10),
        ],
        fill=3,
    )

    audit = audit_v4_local_pack(
        pack,
        holdout_root=tmp_path,
        holdouts={"holdout_x": str(holdout)},
        dhash_threshold=4,
        near_ratio=0.90,
    )

    per = audit["per_holdout"]["holdout_x"]
    assert per["train_a"]["exact_image_overlap"] >= 1
    assert per["train_a"]["dhash_pairs_le_threshold"] >= 1
    # Diacritics-stripped labels identical between train_a and holdout => exact stripped hit.
    assert per["train_a"]["stripped_exact_label_overlap"] >= 1
    assert audit["image_checks"]["images_in_pack"]["train_a"] == 2
    assert audit["image_checks"]["images_in_holdouts"]["holdout_x"] == 1
    assert audit["near_text"]["pairs_ratio_ge_min"] >= 1
    assert audit["short_shared_sequences"]["holdout_x"]["holdout_lines_with_shared_3gram"] >= 1
    assert audit["short_shared_sequences"]["holdout_x"]["sensitivity_only_not_leak_proof"] is True
    # Cross-source copies: train_a and train_b do not share exact stripped labels here.
    assert audit["cross_source_shared_stripped_labels_total"] == 0
