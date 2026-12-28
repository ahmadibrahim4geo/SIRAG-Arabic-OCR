"""Regression tests for the clean-v2 evaluation loader."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "train"))

import eval_clean_v2  # noqa: E402


def test_load_rows_ignores_base_override_column(tmp_path: Path) -> None:
    # Rows with a third TSV column encode a base-direction override (see train/reader.py::load_tsv_lines).
    # The label must be the second column only; otherwise a spurious trailing " 1" is scored as missing text.
    (tmp_path / "labels.tsv").write_text(
        "pol_000000.png\tنص عربي تجريبي\t1\nline_000001.png\tEnglish text only\n\nsingle_col.png\n",
        encoding="utf-8",
    )

    rows = eval_clean_v2.load_rows(tmp_path, "labels.tsv")

    assert rows == [
        ("pol_000000.png", "نص عربي تجريبي"),
        ("line_000001.png", "English text only"),
    ]
