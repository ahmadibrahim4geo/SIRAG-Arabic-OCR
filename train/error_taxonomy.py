"""Per-category OCR error taxonomy on SIRAG line-recognition benchmarks.

Goes beyond a single Strict CER number by aligning each prediction to its reference with an exact
Levenshtein alignment and attributing every edit operation to a character category:

- ``space``        word-separator errors (missing / extra / swapped spaces)
- ``tashkeel``     Arabic diacritics and Quranic/combining marks
- ``arabic_letter`` base Arabic letters (hamza forms included)
- ``digit``        Western (0-9), Arabic-Indic (٠-٩) and Persian (۰-۹) digits
- ``latin``        Latin letters (A-Z, a-z)
- ``tatweel``      kashida / elongation mark (ـ)
- ``punct_symbol`` punctuation, brackets, percent, math and other symbols

It also reports a **spacing-normalized CER** (all whitespace removed from prediction and reference
before computing CER) so word-spacing mistakes are separated from glyph-recognition mistakes.

Usage:
    python train/error_taxonomy.py --out-json runs/v2_clean_short/error_taxonomy.json \
        --model v2_final=runs/v2_final/v2.onnx \
        --model deployed=runs/v2_clean_short/sirag_ocr_v2_clean_fp16w.onnx \
        --datasets holdout_test synth_val_clean polish_val_clean
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "eval", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from eval_clean_v2 import DATASETS, load_rows  # noqa: E402

from sirag_ocr.alphabet import (  # noqa: E402
    ARABIC_DIACRITICS_RE,
    base_text,
    normalize_label,
    strip_diacritics,
)
from sirag_ocr.ocr import SiragOCR  # noqa: E402

CATEGORIES = ("space", "tashkeel", "arabic_letter", "digit", "latin", "tatweel", "punct_symbol")
ARABIC_LETTER_RANGES = ((0x0621, 0x063A), (0x0641, 0x064A), (0x066E, 0x06D3), (0x0671, 0x06D3))
DIGIT_RANGES = ((0x0030, 0x0039), (0x0660, 0x0669), (0x06F0, 0x06F9))


def char_category(ch: str) -> str:
    """Map one non-empty character to a coarse error-taxonomy category."""
    if ch.isspace():
        return "space"
    if ch == "\u0640":
        return "tatweel"
    if ARABIC_DIACRITICS_RE.fullmatch(ch) or unicodedata.category(ch) in ("Mn", "Mc"):
        return "tashkeel"
    cp = ord(ch)
    if any(lo <= cp <= hi for lo, hi in DIGIT_RANGES):
        return "digit"
    if ("A" <= ch <= "Z") or ("a" <= ch <= "z"):
        return "latin"
    if any(lo <= cp <= hi for lo, hi in ARABIC_LETTER_RANGES):
        return "arabic_letter"
    return "punct_symbol"


def char_counts(text: str) -> Counter[str]:
    return Counter(char_category(ch) for ch in text)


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


def align_ops(truth: str, pred: str) -> list[tuple[str, str, str]]:
    """Exact Levenshtein alignment: list of ``(op, truth_char, pred_char)`` with op in match/sub/del/ins.

    Deterministic tie-breaking favours diagonal moves (match/substitution) over insert/delete,
    then deletion before insertion, so alignments are stable across runs for the same inputs.
    """
    n, m = len(truth), len(pred)
    if n == 0:
        return [("ins", "", ch) for ch in pred]
    if m == 0:
        return [("del", ch, "") for ch in truth]
    # dp[i][j] = edit distance between truth[:i] and pred[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        dp[i][0] = i
    for j in range(1, m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        ti = truth[i - 1]
        row, prev_row = dp[i], dp[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ti == pred[j - 1] else 1
            row[j] = min(prev_row[j - 1] + cost, prev_row[j] + 1, row[j - 1] + 1)
    ops: list[tuple[str, str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            cost = 0 if truth[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                op = "match" if cost == 0 else "sub"
                ops.append((op, truth[i - 1], pred[j - 1]))
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", truth[i - 1], ""))
            i -= 1
            continue
        ops.append(("ins", "", pred[j - 1]))
        j -= 1
    ops.reverse()
    return ops


def empty_category_stats() -> dict[str, dict[str, float]]:
    return {
        cat: {
            "truth_chars": 0,
            "errors": 0,
            "contribution_pct": 0.0,
            "error_rate_pct": 0.0,
            "deletions": 0,
            "insertions": 0,
            "substitutions": 0,
        }
        for cat in CATEGORIES
    }


def analyze_predictions(preds: list[str], truths: list[str]) -> dict:
    """Full error taxonomy for aligned ``preds`` / ``truths`` lists (raw strings are normalized)."""
    if len(preds) != len(truths):
        raise ValueError("preds and truths must have the same length")
    strict_err = spacing_norm_err = spacing_norm_tot = 0
    nodiac_err = nodiac_tot = base_err = base_tot = 0
    truth_chars = pred_chars = exact = 0
    truth_by_cat: Counter[str] = Counter()
    pred_by_cat: Counter[str] = Counter()
    cat_stats = empty_category_stats()
    missing_space = extra_space = space_swap = 0
    cross_cat_subs: Counter[tuple[str, str]] = Counter()
    top_confusions: Counter[tuple[str, str]] = Counter()

    for p_raw, t_raw in zip(preds, truths):
        p, t = normalize_label(p_raw), normalize_label(t_raw)
        truth_chars += len(t)
        pred_chars += len(p)
        truth_by_cat.update(char_counts(t))
        pred_by_cat.update(char_counts(p))
        p_ns, t_ns = "".join(p.split()), "".join(t.split())
        p_nd, t_nd = strip_diacritics(p), strip_diacritics(t)
        p_b, t_b = base_text(p), base_text(t)
        # Denominators cover every line (including exact matches); skipping exact lines here
        # would inflate all CER variants that use their own character totals.
        spacing_norm_tot += len(t_ns)
        nodiac_tot += len(t_nd)
        base_tot += len(t_b)
        if p == t:
            exact += 1
            continue
        # Reference metrics identical to eval/benchmark.py::evaluate_line_predictions.
        strict_err += edit_distance(p, t)
        spacing_norm_err += edit_distance(p_ns, t_ns)
        nodiac_err += edit_distance(p_nd, t_nd)
        base_err += edit_distance(p_b, t_b)

        for op, tc, pc in align_ops(t, p):
            if op == "match":
                continue
            t_cat = char_category(tc) if tc else None
            p_cat = char_category(pc) if pc else None
            if op == "del":
                cat_stats[t_cat]["deletions"] += 1
                cat_stats[t_cat]["errors"] += 1
                top_confusions[(tc, "∅")] += 1
            elif op == "ins":
                cat_stats[p_cat]["insertions"] += 1
                cat_stats[p_cat]["errors"] += 1
                top_confusions[("∅", pc)] += 1
            else:  # substitution
                cat_stats[t_cat]["substitutions"] += 1
                cat_stats[t_cat]["errors"] += 1
                top_confusions[(tc, pc)] += 1
                if t_cat != p_cat:
                    cross_cat_subs[(t_cat, p_cat)] += 1
            # Space-specific accounting (an edit is a space error when either side is a space).
            if t_cat == "space" or p_cat == "space":
                if p_cat == "space" and t_cat != "space":
                    extra_space += 1
                elif t_cat == "space" and p_cat != "space":
                    missing_space += 1
                else:
                    space_swap += 1

    total_errors = sum(v["errors"] for v in cat_stats.values())
    for cat in CATEGORIES:
        st = cat_stats[cat]
        st["truth_chars"] = int(truth_by_cat.get(cat, 0))
        st["contribution_pct"] = round(100.0 * st["errors"] / max(1, total_errors), 2)
        if cat == "space":
            st["error_rate_pct"] = round(
                100.0 * (missing_space + extra_space + space_swap) / max(1, st["truth_chars"]), 2
            )
        else:
            st["error_rate_pct"] = round(100.0 * st["errors"] / max(1, st["truth_chars"]), 2)

    return {
        "n_lines": len(truths),
        "truth_chars": truth_chars,
        "pred_chars": pred_chars,
        "edit_ops": total_errors,
        "strict_cer_pct": round(100.0 * strict_err / max(1, truth_chars), 3),
        "spacing_normalized_cer_pct": round(100.0 * spacing_norm_err / max(1, spacing_norm_tot), 3),
        "no_tashkeel_cer_pct": round(100.0 * nodiac_err / max(1, nodiac_tot), 3),
        "base_cer_pct": round(100.0 * base_err / max(1, base_tot), 3),
        "exact_match_pct": round(100.0 * exact / max(1, len(truths)), 2),
        "spacing": {
            "missing_space": missing_space,
            "extra_space": extra_space,
            "space_swap": space_swap,
            "total_space_edits": missing_space + extra_space + space_swap,
            "share_of_all_errors_pct": round(
                100.0 * (missing_space + extra_space + space_swap) / max(1, total_errors), 2
            ),
        },
        "categories": cat_stats,
        "cross_category_substitutions": [
            {"truth": a, "pred": b, "count": n} for (a, b), n in cross_cat_subs.most_common()
        ],
        "top_confusions": [[a, b, c] for (a, b), c in top_confusions.most_common(15)],
    }


def aggregate(per_dataset: dict[str, dict]) -> dict:
    """Micro-average taxonomy stats across datasets (sums counts, recomputes percentages)."""
    out = {
        "n_lines": 0,
        "truth_chars": 0,
        "edit_ops": 0,
        "spacing_norm_err": 0,
        "spacing_norm_chars": 0,
        "no_tashkeel_err": 0,
        "no_tashkeel_chars": 0,
        "base_err": 0,
        "base_chars": 0,
        "categories": empty_category_stats(),
        "missing_space": 0,
        "extra_space": 0,
        "space_swap": 0,
    }
    for res in per_dataset.values():
        out["n_lines"] += res["n_lines"]
        out["truth_chars"] += res["truth_chars"]
        out["edit_ops"] += res["edit_ops"]
        out["spacing_norm_err"] += round(res["spacing_normalized_cer_pct"] / 100.0 * res["truth_chars"])
        out["missing_space"] += res["spacing"]["missing_space"]
        out["extra_space"] += res["spacing"]["extra_space"]
        out["space_swap"] += res["spacing"]["space_swap"]
        for cat in CATEGORIES:
            src = res["categories"][cat]
            dst = out["categories"][cat]
            for key in ("truth_chars", "errors", "deletions", "insertions", "substitutions"):
                dst[key] += src[key]
    total = out["edit_ops"]
    for cat in CATEGORIES:
        st = out["categories"][cat]
        st["contribution_pct"] = round(100.0 * st["errors"] / max(1, total), 2)
        st["error_rate_pct"] = round(100.0 * st["errors"] / max(1, st["truth_chars"]), 2)
    return out


def print_summary(model_name: str, ds_name: str, res: dict) -> None:
    cats = res["categories"]
    pieces = ", ".join(f"{cat}={cats[cat]['errors']}" for cat in CATEGORIES if cats[cat]["errors"])
    print(
        f"  {ds_name:18s} strict={res['strict_cer_pct']:.3f}% "
        f"spacing_norm={res['spacing_normalized_cer_pct']:.3f}% "
        f"no_tash={res['no_tashkeel_cer_pct']:.3f}% base={res['base_cer_pct']:.3f}% "
        f"space_edits={res['spacing']['total_space_edits']} ({res['spacing']['share_of_all_errors_pct']:.1f}%) "
        f"| {pieces}",
        flush=True,
    )


def render_markdown(report: dict) -> str:
    lines = [
        "# OCR Error Taxonomy (per-category CER analysis)",
        "",
        "Generated by `train/error_taxonomy.py` from exact Levenshtein alignments on normalized labels.",
        "Every edit operation (substitution, deletion or insertion) is attributed to one character",
        "category; `spacing-normalized CER` removes all whitespace before scoring.",
        "",
        "## Summary",
        "",
        "| Model | Dataset | Lines | Strict CER % | Spacing-norm CER % | No-tashkeel % | Base % "
        "| Space edits | Share of errors % |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for model, mres in report["models"].items():
        for ds, res in mres["datasets"].items():
            lines.append(
                f"| `{model}` | `{ds}` | {res['n_lines']} | {res['strict_cer_pct']:.3f} | "
                f"{res['spacing_normalized_cer_pct']:.3f} | {res['no_tashkeel_cer_pct']:.3f} | "
                f"{res['base_cer_pct']:.3f} | {res['spacing']['total_space_edits']} | "
                f"{res['spacing']['share_of_all_errors_pct']:.1f} |"
            )
    lines += [
        "",
        "Space edit breakdown: `missing_space` = reference space deleted or replaced by non-space;",
        "`extra_space` = space inserted or non-space replaced by space; `space_swap` = space-to-space substitution.",
        "",
    ]
    for model, mres in report["models"].items():
        lines += [f"## Model `{model}`", ""]
        lines += [
            "| Dataset | Category | Truth chars | Errors | Contribution % | Error rate % | Del | Ins | Sub |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for ds, res in mres["datasets"].items():
            for cat in CATEGORIES:
                st = res["categories"][cat]
                if st["errors"] == 0 and st["truth_chars"] == 0:
                    continue
                lines.append(
                    f"| `{ds}` | {cat} | {st['truth_chars']} | {st['errors']} | "
                    f"{st['contribution_pct']:.2f} | {st['error_rate_pct']:.2f} | "
                    f"{st['deletions']} | {st['insertions']} | {st['substitutions']} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable)")
    parser.add_argument(
        "--datasets", nargs="+", default=["holdout_dev", "holdout_test", "synth_val_clean", "polish_val_clean"]
    )
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-markdown", type=Path)
    args = parser.parse_args(argv)

    models: list[tuple[str, Path]] = []
    for item in args.model:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"--model must be name=existing_path, got {item!r}")
        models.append((name, Path(path)))

    report: dict = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "method": (
            "exact Levenshtein alignment on normalize_label(pred/truth); edits attributed to truth "
            "character category (insertions to pred category)"
        ),
        "categories": list(CATEGORIES),
        "datasets": {},
        "models": {},
    }
    loaded: dict[str, tuple[list[Path], list[str]]] = {}
    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            parser.error(f"unknown dataset {ds_name}; choose from {list(DATASETS)}")
        folder_rel, labels_name = DATASETS[ds_name]
        rows = load_rows(ROOT / folder_rel, labels_name)
        loaded[ds_name] = ([ROOT / folder_rel / name for name, _ in rows], [text for _, text in rows])
        report["datasets"][ds_name] = {"folder": folder_rel, "labels": labels_name, "n_lines": len(rows)}

    for model_name, model_path in models:
        print(f"== {model_name}: {model_path}", flush=True)
        ocr = SiragOCR(str(model_path))
        model_res: dict = {"path": str(model_path), "version": ocr.version, "datasets": {}}
        for ds_name in args.datasets:
            img_paths, truths = loaded[ds_name]
            preds = ocr.read_many(img_paths, crop=True, split=False)
            res = analyze_predictions(preds, truths)
            model_res["datasets"][ds_name] = res
            print_summary(model_name, ds_name, res)
        report["models"][model_name] = model_res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}", flush=True)
    if args.out_markdown:
        args.out_markdown.parent.mkdir(parents=True, exist_ok=True)
        args.out_markdown.write_text(render_markdown(report), encoding="utf-8")
        print(f"wrote {args.out_markdown}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
