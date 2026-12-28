"""Tests for the OCR error taxonomy helper (exact alignment + attribution)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "train") not in sys.path:
    sys.path.insert(0, str(ROOT / "train"))

import error_taxonomy  # noqa: E402


def test_char_category_covers_all_print_classes() -> None:
    assert error_taxonomy.char_category(" ") == "space"
    assert error_taxonomy.char_category("\u064e") == "tashkeel"  # fatha
    assert error_taxonomy.char_category("ن") == "arabic_letter"
    assert error_taxonomy.char_category("٤") == "digit"
    assert error_taxonomy.char_category("7") == "digit"
    assert error_taxonomy.char_category("A") == "latin"
    assert error_taxonomy.char_category("\u0640") == "tatweel"
    assert error_taxonomy.char_category(".") == "punct_symbol"


def test_analyze_predictions_separates_space_tashkeel_and_digits() -> None:
    truths = ["كَتَبَ الوَلَدُ ١٢٣ كتابا", "النتيجة 45.5% نهائية"]
    preds = ["كتبالولد 123 كتاب", "النتيجة 455% نهائية"]
    res = error_taxonomy.analyze_predictions(preds, truths)

    # Spaces removed from truth: word-joining produces 2 extra-space edits? No: truth spaces that vanish
    # are counted as missing_space; the space before dropped words can become extra_space on either side.
    assert res["spacing"]["missing_space"] + res["spacing"]["extra_space"] + res["spacing"]["space_swap"] > 0
    # Tashkeel dropped from truth (كَتَبَ -> كتب, الوَلَدُ -> الولد).
    assert res["categories"]["tashkeel"]["deletions"] >= 4
    # Arabic-Indic ١٢٣ -> Western 123 are digit substitutions (٣->3, ٢->2, ١->1).
    assert res["categories"]["digit"]["substitutions"] >= 3
    # Contributions sum to ~100% (rounding noise only).
    contrib = sum(res["categories"][c]["contribution_pct"] for c in error_taxonomy.CATEGORIES)
    assert abs(contrib - 100.0) <= 0.1

    # A missing space is a strict-CER error but vanishes completely under spacing-normalized CER.
    space_only = error_taxonomy.analyze_predictions(["كتبالولد"], ["كتب الولد"])
    assert space_only["strict_cer_pct"] > 0
    assert space_only["spacing_normalized_cer_pct"] == 0.0
    assert space_only["spacing"]["missing_space"] == 1

    # Exact lines must still contribute to the denominators of every CER variant: one perfect
    # line of 4 chars plus one line with a single insertion over 8 truth chars -> 1/8 = 12.5%.
    mixed = error_taxonomy.analyze_predictions(["كتاب", "كتابا"], ["كتاب", "كتاب"])
    assert mixed["strict_cer_pct"] == 12.5
    assert mixed["spacing_normalized_cer_pct"] == 12.5
    assert mixed["no_tashkeel_cer_pct"] == 12.5
    assert mixed["base_cer_pct"] == 12.5
    assert mixed["exact_match_pct"] == 50.0


def test_align_ops_exact_edit_count_matches_edit_distance() -> None:
    for truth, pred in [("abc", "axc"), ("", "xy"), ("abcd", ""), ("سَلام", "سلام"), ("a b", "ab")]:
        ops = error_taxonomy.align_ops(truth, pred)
        non_match = sum(1 for op, _, _ in ops if op != "match")
        assert non_match == error_taxonomy.edit_distance(pred, truth)
        if "".join(t for _, t, _ in ops if t) != truth:
            raise AssertionError("truth side of alignment must reconstruct truth")
        if "".join(p for _, _, p in ops if p) != pred:
            raise AssertionError("pred side of alignment must reconstruct pred")
