"""Evaluate SIRAG models on the cleaned v2 splits, audited holdout, and blank-input guard fixtures.

Reuses the canonical line normalization/CER code from ``eval/benchmark.py`` and the
``SiragOCR`` ONNX Runtime CPU inference path (``crop=True, split=False``).

Usage:
    python train/eval_clean_v2.py --out-json runs/v2_clean_short/eval_results.json \
        --model v1=checkpoints/v1.onnx \
        --model v2_final=runs/v2_final/v2.onnx \
        --model new_fp32=runs/v2_clean_short/sirag_ocr_v2_clean_fp32.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "eval") not in sys.path:
    sys.path.insert(0, str(ROOT / "eval"))

from benchmark import evaluate_line_predictions  # noqa: E402

from sirag_ocr.ocr import SiragOCR  # noqa: E402

DATASETS = {
    "holdout_dev": ("data/v2_holdout_audited/dev", "labels.tsv"),
    "holdout_test": ("data/v2_holdout_audited/test", "labels.tsv"),
    "synth_val_clean": ("data/v2_clean/synth_val", "labels.tsv"),
    "polish_val_clean": ("data/v2_clean/polish_val", "labels.tsv"),
    "stress_holdout": ("data/v3_holdout_stress", "labels.tsv"),
    "holdout_draft_circular": ("data/v2_pack/holdout_real", "labels_v1_draft.tsv"),
}


def load_rows(folder: Path, labels_name: str) -> list[tuple[str, str]]:
    rows = []
    for line in (folder / labels_name).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        # TSV columns: image name, logical text, optional base-direction override (0=LTR, 1=RTL).
        # The third column is consumed by train/reader.py::load_tsv_lines and must never leak into the label.
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        name, text = parts[0], parts[1]
        rows.append((name, text))
    return rows


def guard_fixtures() -> dict[str, Image.Image]:
    rng = np.random.default_rng(20261227)
    w, h = 520, 64

    def to_img(arr: np.ndarray) -> Image.Image:
        return Image.fromarray(np.clip(np.rint(arr), 0, 255).astype(np.uint8), mode="L")

    fixtures: dict[str, Image.Image] = {}
    fixtures["white"] = to_img(np.full((h, w), 255.0))
    fixtures["light_gray"] = to_img(np.full((h, w), 228.0))
    grain = 246.0 + rng.normal(0.0, 5.0, size=(h, w))
    fixtures["paper_grain"] = to_img(grain)
    ruled = np.full((h, w), 250.0)
    ruled[20, :] = 120
    ruled[42, :] = 120
    fixtures["ruled_lines"] = to_img(ruled)
    speck = np.full((h, w), 252.0)
    speck[30:33, 250:253] = 20
    fixtures["single_speck"] = to_img(speck)
    # A tiny dot-like mark (period-sized) must also be rejected as blank.
    dot = np.full((h, w), 252.0)
    dot[40:44, 260:264] = 10
    fixtures["tiny_dot"] = to_img(dot)
    return fixtures


def run_guard_tests(ocr: SiragOCR, fixtures: dict[str, Image.Image]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {"crop": {}, "no_crop": {}}
    names = list(fixtures)
    imgs = [fixtures[n] for n in names]
    for mode, crop in (("crop", True), ("no_crop", False)):
        preds = ocr.read_many(imgs, crop=crop, split=False)
        for name, pred in zip(names, preds):
            out[mode][name] = pred
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable)")
    parser.add_argument("--datasets", nargs="*", default=list(DATASETS))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--skip-guard", action="store_true")
    parser.add_argument("--tta", action="store_true", help="enable 3-view test-time augmentation")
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

    fixtures = guard_fixtures()
    results: dict = {"datasets": {}, "models": {}}
    for ds_name in args.datasets:
        if ds_name not in DATASETS:
            parser.error(f"unknown dataset {ds_name}")
        folder_rel, labels_name = DATASETS[ds_name]
        folder = ROOT / folder_rel
        rows = load_rows(folder, labels_name)
        ds = {
            "folder": folder_rel,
            "labels": labels_name,
            "n_lines": len(rows),
            "chars": sum(len(t) for _, t in rows),
            "pages": None,
        }
        # holdout pages from manifest when available
        if ds_name.startswith("holdout_") and ds_name != "holdout_draft_circular":
            man_path = folder.parent / "manifest.json"
            if man_path.is_file():
                man = json.loads(man_path.read_text(encoding="utf-8"))
                split = "dev" if ds_name.endswith("dev") else "test"
                ds["pages"] = man["splits"][split]["pages"]
        results["datasets"][ds_name] = ds

    for model_name, model_path in models:
        print(f"== {model_name}: {model_path}", flush=True)
        ocr = SiragOCR(str(model_path))
        model_res: dict = {
            "path": str(model_path),
            "version": ocr.version,
            "size_bytes": model_path.stat().st_size,
            "tta": bool(args.tta),
            "datasets": {},
        }
        if not args.skip_guard:
            g = run_guard_tests(ocr, fixtures)
            guard_ok = all(text == "" for mode in g.values() for text in mode.values())
            model_res["guard"] = {"all_empty": guard_ok, "predictions": g}
            print(f"  guard all_empty={guard_ok}", flush=True)
        for ds_name in args.datasets:
            folder_rel, labels_name = DATASETS[ds_name]
            folder = ROOT / folder_rel
            rows = load_rows(folder, labels_name)
            img_paths = [folder / name for name, _ in rows]
            truths = [text for _, text in rows]
            t0 = time.perf_counter()
            preds = ocr.read_many(img_paths, crop=True, split=False, tta=args.tta)
            elapsed = time.perf_counter() - t0
            rep = evaluate_line_predictions(preds, truths, elapsed)
            empty_preds = sum(1 for p in preds if not p.strip())
            model_res["datasets"][ds_name] = {
                "n_lines": rep.n_lines,
                "lines_per_sec": round(rep.lines_per_sec, 2),
                "strict_cer_pct": round(100 * rep.cer_strict, 3),
                "wer_pct": round(100 * rep.wer_strict, 3),
                "no_tashkeel_cer_pct": round(100 * rep.cer_no_tashkeel, 3),
                "base_cer_pct": round(100 * rep.cer_base, 3),
                "exact_match_pct": round(100 * rep.exact_match, 2),
                "empty_predictions": empty_preds,
                "top_confusions": rep.top_confusions[:10],
            }
            print(
                f"  {ds_name:26s} n={rep.n_lines:4d} strict={100 * rep.cer_strict:6.2f}% "
                f"no_tashkeel={100 * rep.cer_no_tashkeel:6.2f}% base={100 * rep.cer_base:6.2f}% "
                f"exact={100 * rep.exact_match:5.1f}% empty={empty_preds} ({rep.lines_per_sec:.1f} l/s)",
                flush=True,
            )
        results["models"][model_name] = model_res

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
