"""Evaluate a confidence-based recognition ensemble of two or more SiragOCR checkpoints.

For each line the models produce a prediction and a mean peak CTC confidence; the ensemble
strategy ``confidence_pick`` selects the prediction of the most confident model per line (ties go
to the first model listed). This needs no model retraining and is evaluated here as a P3
experiment; deployment would require loading both checkpoints (about 2x CPU time and 2x model
size) so it is only recommended if it clears the strict deployment gate.

Usage:
    python train/eval_ensemble.py --out-json runs/v3_clean_long/eval_ensemble_valonly.json \
        --model v2_final=runs/v2_final/v2.onnx \
        --model v3_fp16w=runs/v3_clean_long/sirag_ocr_v3_fp16w.onnx \
        --datasets holdout_dev synth_val_clean polish_val_clean stress_holdout
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train", ROOT / "eval"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from benchmark import evaluate_line_predictions  # noqa: E402
from eval_clean_v2 import DATASETS, load_rows  # noqa: E402

from sirag_ocr.ocr import SiragOCR  # noqa: E402


def metrics_json(preds: list[str], truths: list[str], elapsed: float) -> dict:
    rep = evaluate_line_predictions(preds, truths, elapsed)
    return {
        "n_lines": rep.n_lines,
        "strict_cer_pct": round(100 * rep.cer_strict, 3),
        "no_tashkeel_cer_pct": round(100 * rep.cer_no_tashkeel, 3),
        "base_cer_pct": round(100 * rep.cer_base, 3),
        "exact_match_pct": round(100 * rep.exact_match, 2),
        "empty_predictions": sum(1 for p in preds if not p.strip()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable, >=2)")
    parser.add_argument(
        "--datasets", nargs="+", default=["holdout_dev", "synth_val_clean", "polish_val_clean", "stress_holdout"]
    )
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)

    models: list[tuple[str, Path]] = []
    for item in args.model:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"--model must be name=existing_path, got {item!r}")
        models.append((name, Path(path)))
    if len(models) < 2:
        parser.error("need at least two --model entries for an ensemble")

    loaded: dict[str, tuple[list[Path], list[str]]] = {}
    for ds in args.datasets:
        if ds not in DATASETS:
            parser.error(f"unknown dataset {ds}")
        folder_rel, labels_name = DATASETS[ds]
        folder = ROOT / folder_rel
        rows = load_rows(folder, labels_name)
        loaded[ds] = ([folder / n for n, _ in rows], [t for _, t in rows])

    ocrs = [(name, SiragOCR(str(path))) for name, path in models]
    results: dict = {"models": [name for name, _ in models], "strategy": "confidence_pick", "datasets": {}}
    for ds, (paths, truths) in loaded.items():
        per_model: dict[str, list[tuple[str, float]]] = {}
        timings: dict[str, float] = {}
        for name, ocr in ocrs:
            t0 = time.perf_counter()
            recs = ocr.recognize(paths, crop=True, split=False)
            timings[name] = time.perf_counter() - t0
            per_model[name] = [(r.text, float(r.confidence)) for r in recs]
        ds_res: dict = {"n_lines": len(truths), "individual": {}}
        for name, _ in ocrs:
            preds = [t for t, _ in per_model[name]]
            ds_res["individual"][name] = {
                **metrics_json(preds, truths, timings[name]),
                "lines_per_sec": round(len(truths) / max(1e-9, timings[name]), 2),
            }
        ensemble_preds: list[str] = []
        picks = {name: 0 for name, _ in ocrs}
        for i in range(len(truths)):
            best_conf = -1.0
            best_pred = ""
            best_name = ocrs[0][0]
            for name, _ in ocrs:
                pred, conf = per_model[name][i]
                if conf > best_conf:
                    best_conf = conf
                    best_pred = pred
                    best_name = name
            picks[best_name] += 1
            ensemble_preds.append(best_pred)
        total_time = sum(timings.values())
        ds_res["ensemble"] = {
            **metrics_json(ensemble_preds, truths, total_time),
            "lines_per_sec": round(len(truths) / max(1e-9, total_time), 2),
            "picked_from": picks,
        }
        results["datasets"][ds] = ds_res
        ens = ds_res["ensemble"]
        print(
            f"  {ds:18s} ensemble strict={ens['strict_cer_pct']:.3f}% exact={ens['exact_match_pct']:.2f}% "
            f"picks={picks}",
            flush=True,
        )
        for name, _ in ocrs:
            ind = ds_res["individual"][name]
            print(f"    {name:12s} strict={ind['strict_cer_pct']:.3f}% exact={ind['exact_match_pct']:.2f}%")

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
