"""V4 evaluation with diacritics (DER), numerals and Latin-token accounting.

Extends ``train/eval_clean_v2.py`` with the A19/A47 measurements required by the V4 plan:
- strict CER/WER, no-tashkeel CER, base CER, exact match, empty-prediction guard;
- DER over reference visible diacritics: missing / wrong / extra / correct, with
  ``DER = (missing + wrong) / ref_marks`` and separate strict CER on lines carrying tashkeel;
- number-token and Latin-token recall/precision and exactness on lines that contain them;
- per-category breakdown for the synthetic stress set from its manifest;
- every model is evaluated with ``crop=True, split=False`` through ONNX Runtime CPU.

Usage:
    python train/eval_v4.py --out-json runs/v4/eval_v4.json \
        --model deployed=build_models/models/v2.onnx \
        --model v4_candidate=runs/v4/reader/sirag_ocr_v4_fp16w.onnx
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "eval", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from benchmark import evaluate_line_predictions  # noqa: E402
from error_taxonomy import align_ops  # noqa: E402
from eval_clean_v2 import DATASETS, load_rows  # noqa: E402

from sirag_ocr.alphabet import ARABIC_DIACRITICS_RE, normalize_label  # noqa: E402
from sirag_ocr.ocr import SiragOCR  # noqa: E402

NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9\u0660-\u0669\u06f0-\u06f9])"
    r"[-\u2013]?[0-9\u0660-\u0669\u06f0-\u06f9]+"
    r"(?:[.,\u066b\u066c:/\-\u2013][0-9\u0660-\u0669\u06f0-\u06f9]+)*"
    r"(?:[%\u066a])?"
)
LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.+\-]*")
TASHKEEL_RE = ARABIC_DIACRITICS_RE


def is_diacritic(ch: str) -> bool:
    return bool(ch) and bool(TASHKEEL_RE.fullmatch(ch))


def diacritic_stats(pairs: list[tuple[str, str]]) -> dict:
    """Aggregate diacritic alignment over normalized (pred, truth) pairs."""
    ref_marks = pred_marks = correct = missing = wrong = extra = 0
    lines_with_marks = 0
    lines_with_marks_exact = 0
    lines_with_marks_truth_chars = 0
    lines_with_marks_errors = 0
    for pred_raw, truth_raw in pairs:
        p, t = normalize_label(pred_raw), normalize_label(truth_raw)
        rm = sum(1 for c in t if is_diacritic(c))
        pm = sum(1 for c in p if is_diacritic(c))
        ref_marks += rm
        pred_marks += pm
        if rm > 0:
            lines_with_marks += 1
            if p == t:
                lines_with_marks_exact += 1
            lines_with_marks_truth_chars += len(t)
            lines_with_marks_errors += sum(1 for op, _, _ in align_ops(t, p) if op != "match")
        for op, a, b in align_ops(t, p):
            if op == "match":
                if is_diacritic(a):
                    correct += 1
            elif op == "sub":
                if is_diacritic(a):
                    wrong += 1
                elif is_diacritic(b):
                    extra += 1
            elif op == "del":
                if is_diacritic(a):
                    missing += 1
            elif op == "ins":
                if is_diacritic(b):
                    extra += 1
    denom = max(1, ref_marks)
    pred_denom = correct + wrong + extra
    return {
        "ref_marks": ref_marks,
        "pred_marks": pred_marks,
        "correct": correct,
        "missing": missing,
        "wrong": wrong,
        "extra": extra,
        "der_defined": ref_marks > 0,
        "der_pct": round(100.0 * (missing + wrong) / denom, 3) if ref_marks > 0 else None,
        "mark_recall_pct": round(100.0 * correct / denom, 2) if ref_marks > 0 else None,
        "mark_precision_pct": round(100.0 * correct / pred_denom, 2) if pred_denom > 0 else None,
        "lines_with_ref_tashkeel": lines_with_marks,
        "lines_with_ref_tashkeel_exact_pct": (
            round(100.0 * lines_with_marks_exact / lines_with_marks, 2) if lines_with_marks > 0 else None
        ),
        "strict_cer_on_tashkeel_lines_pct": (
            round(100.0 * lines_with_marks_errors / max(1, lines_with_marks_truth_chars), 3)
            if lines_with_marks > 0
            else None
        ),
    }


def token_stats(pairs: list[tuple[str, str]], regex: re.Pattern[str], name: str) -> dict:
    from difflib import SequenceMatcher

    truth_tokens = pred_tokens = matched = 0
    lines_with = lines_exact = 0
    for pred, truth in pairs:
        tt = regex.findall(normalize_label(truth))
        pt = regex.findall(normalize_label(pred))
        if not tt:
            continue
        lines_with += 1
        truth_tokens += len(tt)
        pred_tokens += len(pt)
        if tt == pt:
            lines_exact += 1
            matched += len(tt)
            continue
        sm = SequenceMatcher(a=tt, b=pt, autojunk=False)
        matched += sum(block.size for block in sm.get_matching_blocks())
    return {
        f"{name}_token_recall_pct": round(100.0 * matched / max(1, truth_tokens), 2),
        f"{name}_token_precision_pct": round(100.0 * matched / max(1, pred_tokens), 2),
        f"{name}_lines": lines_with,
        f"{name}_lines_exact_pct": round(100.0 * lines_exact / max(1, lines_with), 2),
        f"{name}_truth_tokens": truth_tokens,
        f"{name}_pred_tokens": pred_tokens,
    }


def evaluate_subset(preds: list[str], truths: list[str], elapsed: float = 0.0) -> dict:
    rep = evaluate_line_predictions(preds, truths, elapsed)
    pairs = list(zip(preds, truths))
    out = {
        "n_lines": rep.n_lines,
        "lines_per_sec": round(rep.lines_per_sec, 2),
        "strict_cer_pct": round(100 * rep.cer_strict, 3),
        "wer_pct": round(100 * rep.wer_strict, 3),
        "no_tashkeel_cer_pct": round(100 * rep.cer_no_tashkeel, 3),
        "base_cer_pct": round(100 * rep.cer_base, 3),
        "exact_match_pct": round(100 * rep.exact_match, 2),
        "empty_predictions": sum(1 for p in preds if not p.strip()),
        "top_confusions": rep.top_confusions[:10],
    }
    out.update(diacritic_stats(pairs))
    out.update(token_stats(pairs, NUM_TOKEN_RE, "number"))
    out.update(token_stats(pairs, LATIN_TOKEN_RE, "latin"))
    return out


def stress_categories() -> dict[str, str] | None:
    man_path = ROOT / "data/v3_holdout_stress/manifest.json"
    if not man_path.is_file():
        return None
    man = json.loads(man_path.read_text(encoding="utf-8"))
    return {item["file"]: item["category"] for item in man.get("items", [])}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable)")
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--skip-guard", action="store_true")
    args = parser.parse_args(argv)

    models: list[tuple[str, Path]] = []
    for item in args.model:
        if "=" not in item:
            parser.error(f"--model must be name=path, got {item!r}")
        name, path = item.split("=", 1)
        p = Path(path)
        if not p.is_file():
            parser.error(f"model not found: {p}")
        models.append((name, p))

    cats = stress_categories()
    results: dict = {"datasets": {}, "models": {}}
    rows_by_ds: dict[str, list[tuple[str, str]]] = {}
    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            parser.error(f"unknown dataset {ds_name}")
        folder_rel, labels_name = DATASETS[ds_name]
        folder = ROOT / folder_rel
        rows = load_rows(folder, labels_name)
        rows_by_ds[ds_name] = rows
        results["datasets"][ds_name] = {
            "folder": folder_rel,
            "labels": labels_name,
            "n_lines": len(rows),
            "chars": sum(len(t) for _, t in rows),
            "ref_diacritics": sum(sum(1 for c in t if is_diacritic(c)) for _, t in rows),
        }

    for model_name, model_path in models:
        print(f"== {model_name}: {model_path}", flush=True)
        ocr = SiragOCR(str(model_path))
        model_res: dict = {
            "path": str(model_path),
            "version": ocr.version,
            "size_bytes": model_path.stat().st_size,
            "datasets": {},
        }
        if not args.skip_guard:
            from eval_clean_v2 import guard_fixtures, run_guard_tests

            g = run_guard_tests(ocr, guard_fixtures())
            model_res["guard"] = {"all_empty": all(t == "" for m in g.values() for t in m.values())}
        for ds_name in args.datasets:
            folder_rel, labels_name = DATASETS[ds_name]
            folder = ROOT / folder_rel
            rows = rows_by_ds[ds_name]
            img_paths = [folder / name for name, _ in rows]
            truths = [text for _, text in rows]
            t0 = time.perf_counter()
            preds = ocr.read_many(img_paths, crop=True, split=False)
            elapsed = time.perf_counter() - t0
            ds = evaluate_subset(preds, truths, elapsed)
            if ds_name == "stress_holdout" and cats:
                by_cat: dict[str, dict] = {}
                cat_names = sorted({cats.get(name) for name, _ in rows if cats.get(name)})
                for cat in cat_names:
                    idx = [i for i, (name, _) in enumerate(rows) if cats.get(name) == cat]
                    cpred = [preds[i] for i in idx]
                    ctruth = [truths[i] for i in idx]
                    by_cat[cat] = evaluate_subset(cpred, ctruth, elapsed * len(idx) / max(1, len(rows)))
                ds["by_category"] = by_cat
            model_res["datasets"][ds_name] = ds
            der_txt = f"{ds['der_pct']:6.2f}%" if ds["der_pct"] is not None else "   n/a "
            print(
                f"  {ds_name:20s} strict={ds['strict_cer_pct']:6.2f}% exact={ds['exact_match_pct']:5.1f}% "
                f"DER={der_txt} marks(ref/pred)={ds['ref_marks']}/{ds['pred_marks']} "
                f"num={ds['number_token_recall_pct']:5.1f}% lat={ds['latin_token_recall_pct']:5.1f}% "
                f"empty={ds['empty_predictions']} ({ds['lines_per_sec']:.1f} l/s)",
                flush=True,
            )
        results["models"][model_name] = model_res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}", flush=True)

    if args.out_md is not None:
        lines = ["# V4 evaluation (Strict CER %, Exact %, DER %, Numeric/Latin token recall %)", ""]
        header = "| Model | Dataset | Strict CER | Exact | DER | Marks ref/pred | Num recall | Latin recall | Empty |"
        lines += [header, "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
        for mname, mres in results["models"].items():
            for dname, d in mres["datasets"].items():
                der_cell = f"{d['der_pct']:.3f}" if d["der_pct"] is not None else "n/a"
                lines.append(
                    f"| {mname} | {dname} | {d['strict_cer_pct']:.3f} | {d['exact_match_pct']:.2f} | "
                    f"{der_cell} | {d['ref_marks']}/{d['pred_marks']} | "
                    f"{d['number_token_recall_pct']:.2f} | {d['latin_token_recall_pct']:.2f} | {d['empty_predictions']} |"
                )
        for mname, mres in results["models"].items():
            stress = mres["datasets"].get("stress_holdout", {}).get("by_category")
            if stress:
                lines += ["", f"## stress_holdout by category — {mname}", "", "| Category | n | Strict CER | Exact | DER |", "|---|---:|---:|---:|---:|"]
                for cat, d in stress.items():
                    der_cell = f"{d['der_pct']:.3f}" if d["der_pct"] is not None else "n/a"
                    lines.append(
                        f"| {cat} | {d['n_lines']} | {d['strict_cer_pct']:.3f} | {d['exact_match_pct']:.2f} | {der_cell} |"
                    )
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"wrote {args.out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
