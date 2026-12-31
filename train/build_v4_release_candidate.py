"""Build the local V4 release-candidate package (P07 / A51) WITHOUT touching v2 published assets.

Outputs an isolated folder (default ``runs/v4/p07/release_candidate``) containing:
- ``models/v4-rc1.onnx`` (FP16-weights, primary), ``models/v4-rc1-int8.onnx``, ``models/v4-rc1-fp32.onnx``
- ``pytorch/v4-rc1.safetensors`` (FP32 weights)
- ``config.json`` / ``LICENSE`` / ``NOTICE.md`` / ``MODEL_CARD_DRAFT.md``
- ``evidence/`` copies of training logs/history/config, data provenance/lock, evaluation reports
- ``manifest.json`` with SHA-256/size for every packaged file, source hashes, selection rationale,
  baseline-untouched hashes and explicit ``published: false`` status.

Nothing is written to ``build_models/`` or ``hf_release/`` and nothing is uploaded/published.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

VERSION_ID = "v4-rc1"
APP_VERSION = "2.0.0"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _summary_from_eval(path: Path, model_key: str) -> dict:
    data = json.loads(path.read_text(encoding="utf-8"))
    model = data["models"][model_key]
    out: dict = {"source": str(path.relative_to(ROOT)), "datasets": {}}
    for ds, vals in model["datasets"].items():
        out["datasets"][ds] = {
            "n_lines": vals.get("n_lines"),
            "strict_cer_pct": vals.get("strict_cer_pct"),
            "exact_match_pct": vals.get("exact_match_pct"),
            "der_pct": vals.get("der_pct"),
            "number_token_recall_pct": vals.get("number_token_recall_pct"),
            "latin_token_recall_pct": vals.get("latin_token_recall_pct"),
            "empty_predictions": vals.get("empty_predictions"),
        }
    return out


def build(out_dir: Path) -> dict:
    out_dir = out_dir.resolve()
    forbidden = [(ROOT / "build_models").resolve(), (ROOT / "hf_release").resolve()]
    for base in forbidden:
        if base == out_dir or base in out_dir.parents:
            raise SystemExit(f"refusing to write release candidate inside published folder: {base}")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)

    cand = ROOT / "runs/v4/p02/candidate"
    sources = {
        "models/v4-rc1.onnx": cand / "v4_candidate_fp16w.onnx",
        "models/v4-rc1-int8.onnx": cand / "v4_candidate_int8.onnx",
        "models/v4-rc1-fp32.onnx": cand / "v4_candidate_fp32.onnx",
        "pytorch/v4-rc1.safetensors": cand / "v4_candidate_fp32.safetensors",
    }
    for rel, src in sources.items():
        if not src.is_file():
            raise SystemExit(f"missing candidate artifact: {src}")
        _copy(src, out_dir / rel)

    # Evidence: training reproducibility + data provenance + evaluation.
    evidence = {
        "evidence/training/command.txt": ROOT / "runs/v4/p02/full_lr6e5/command.txt",
        "evidence/training/v4_full_lr6e5_config.json": ROOT / "runs/v4/p02/full_lr6e5/v4_full_lr6e5_config.json",
        "evidence/training/v4_full_lr6e5_history.jsonl": ROOT / "runs/v4/p02/full_lr6e5/v4_full_lr6e5_history.jsonl",
        "evidence/training/train.log": ROOT / "runs/v4/p02/full_lr6e5/train.log",
        "evidence/training/run_meta.json": ROOT / "runs/v4/p02/full_lr6e5/run_meta.json",
        "evidence/training/hashes.json": ROOT / "runs/v4/p02/full_lr6e5/hashes.json",
        "evidence/soup/eval_selection.json": ROOT / "runs/v4/p02/soup_trials/eval_selection.json",
        "evidence/soup/eval_diag.json": ROOT / "runs/v4/p02/soup_trials/eval_diag.json",
        "evidence/eval/eval_candidate_dev.json": cand / "eval_candidate_dev.json",
        "evidence/eval/eval_candidate_dev.md": cand / "eval_candidate_dev.md",
        "evidence/eval/eval_test_frozen.json": cand / "eval_test_frozen.json",
        "evidence/eval/eval_test_frozen.md": cand / "eval_test_frozen.md",
        "evidence/eval/error_taxonomy_dev.json": cand / "error_taxonomy_dev.json",
        "evidence/eval/error_taxonomy_dev.md": cand / "error_taxonomy_dev.md",
        "evidence/eval/freeze_manifest.json": cand / "freeze_manifest.json",
        "evidence/data/DATA_PROVENANCE.jsonl": ROOT / "DATA_PROVENANCE.jsonl",
        "evidence/data/splits.lock.json": ROOT / "splits.lock.json",
        "evidence/data/p01_data_audit.json": ROOT / "runs/v4/p01/data_audit.json",
    }
    for rel, src in evidence.items():
        if not src.is_file():
            raise SystemExit(f"missing evidence file: {src}")
        _copy(src, out_dir / rel)

    _copy(ROOT / "hf_release/LICENSE", out_dir / "LICENSE")
    base_notice = (ROOT / "hf_release/NOTICE").read_text(encoding="utf-8")
    notice = (
        base_notice.rstrip()
        + "\n\n"
        + "=" * 78
        + "\nV4 RELEASE CANDIDATE (v4-rc1) — LOCAL, NOT PUBLISHED, AWAITING OWNER APPROVAL\n"
        + "=" * 78
        + "\nThis package is an isolated local release candidate built from the V4 training cycle.\n"
        + "It does NOT replace, overwrite, or publish the v2 weights in build_models/ or hf_release/.\n"
        + "The v2 models remain the deployed default and fallback.\n\n"
        + "V4 candidate recipe: linear weight soup 0.50 x (V4 full run selected epoch-1 EMA checkpoint)\n"
        + "+ 0.50 x (deployed v2 FP32 safetensors), followed by FP16-weights and dynamic INT8 export.\n"
        + "Training log, command, config, history and data provenance are included under evidence/.\n\n"
        + "V4 training data statement:\n"
        + "- 46,763 training rows (3,548 real PDF lines) assembled locally in data/v4_clean/.\n"
        + "- Synthetic rows: project-local synthetic generator (train/build_v4_data.py) and prior-cycle\n"
        + "  project-local synthetic/polish sources; not third-party redistributed corpora.\n"
        + "- Real PDF lines: 6 user-provided local PDFs from File Tisting/ + one single-book real holdout.\n"
        + "  Rights of the File Tisting PDFs are UNKNOWN; these rows are local-only and must NOT be\n"
        + "  redistributed or published with any public release without licence clearance.\n"
        + "- Evaluation sets (holdout_dev / holdout_test / stress / synth_val / polish_val) were never\n"
        + "  used for training; holdout_test was evaluated once after freezing the candidate.\n"
        + "- Prior caveats remain: single AI-audited book holdout (no independent human review),\n"
        + "  synthetic ground truth by construction, known documented 5-gram overlaps in val sets.\n"
    )
    (out_dir / "NOTICE.md").write_text(notice, encoding="utf-8")

    card = f"""# SIRAG Arabic OCR — V4 Release Candidate (`{VERSION_ID}`) Model Card (DRAFT)

**Status:** local release candidate, NOT published, awaiting owner approval. Application VERSION remains `{APP_VERSION}`; deployed weights remain `v2`.

## Artifacts
- `models/v4-rc1.onnx` — primary line reader, FP16 weights with FP32 compute (derived from FP32 soup).
- `models/v4-rc1-int8.onnx` — dynamic INT8 quantization of the same FP32 soup.
- `models/v4-rc1-fp32.onnx` / `pytorch/v4-rc1.safetensors` — FP32 soup source weights.
- Architecture/alphabet metadata are embedded in ONNX/safetensors metadata as in v2.

## Recipe
Linear weight soup `0.50 * full_lr6e5(selected epoch1 EMA) + 0.50 * v2 deployed FP32`, selected on `0.5*holdout_dev + 0.5*synth_val_clean` strict CER only (`0.7685%`, best among 4 fixed soup/full candidates). `polish_val_clean` and `stress_holdout` were diagnostics; `holdout_test` was evaluated once after freeze (no selection on test).

## Measured results (see evidence/eval/*.json for full tables, per-category and quantization deltas)
- fp16w: holdout_dev strict 0.815% / exact 68.49%; synth_val 0.722% / 91.08% / DER 1.192%; polish_val 0.202% / 95.1% / DER 0.99%; stress 5.16% / 52.5% / DER 4.60%; frozen holdout_test 0.828% / exact 65.62% (192 lines, reused development test, descriptive only).
- int8: holdout_dev 0.80% / 68.49%; synth_val 0.73% / 90.9%; polish_val 0.22% / 94.8%; stress 5.18% / 51.9%; frozen holdout_test 0.841% / 65.62%.
- Baseline v2 (same suites): holdout_dev 0.912% / 67.12%; synth_val 0.741% / 90.89% / DER 1.288%; polish_val 0.234% / 94.83% / DER 1.302%; stress 5.549% / 45.25% / DER 5.035%; deployed holdout_test 0.800% / 64.58% (strict slightly worse on the tiny reused test, exact +1.04pp).

## Limitations (honest)
- No human review; real holdout is a single AI-audited book; real training lines (3,548 from 6 PDFs) are well below the plan's ≥10,000-from-≥30-documents target; rights of local PDFs unknown (local-only, no redistribution).
- P02 quantitative release gate (≥15–20% relative CER on a new closed test, real tashkeel DER ≥15%) is NOT demonstrated: DER improved ~7.5% on synth and ~8.6% on synthetic stress (24% on polish), not on real human-diarized text; test reuse and small real sets block claims.
- P05/P06 gates cannot pass without R-001, golden pages, closed set and human review.
- Do not publish or overwrite v2; this draft must stay local until owner approval and licence clearance.
"""
    (out_dir / "MODEL_CARD_DRAFT.md").write_text(card, encoding="utf-8")

    readme_draft = f"""# SIRAG Arabic OCR — V4 Release Candidate (`{VERSION_ID}`) README (DRAFT — NOT PUBLISHED)

> **Local staging only.** App `VERSION` remains `{APP_VERSION}`. The deployed/default and fallback
> weights remain the v2 models; nothing here overwrites `build_models/` or `hf_release/`.

## What is in this folder
- `models/v4-rc1.onnx` — primary line reader (FP16 weights / FP32 compute), 24.26 MB.
- `models/v4-rc1-int8.onnx` — dynamic INT8, 14.42 MB.
- `models/v4-rc1-fp32.onnx` + `pytorch/v4-rc1.safetensors` — FP32 soup source / PyTorch weights.
- `MODEL_CARD_DRAFT.md`, `NOTICE.md`, `LICENSE`, `config.json`, `manifest.json`, `evidence/`.

## Recipe (one paragraph)
Weight soup `0.50 × full_lr6e5(epoch-1 EMA) + 0.50 × deployed v2 FP32`, chosen on selection suites only
(`0.5*holdout_dev strict CER + 0.5*synth_val_clean strict CER`; four fixed candidates, winner 0.7685%).
`polish_val`/`stress_holdout` were diagnostics; `holdout_test` was evaluated once after freeze (development
test, reused from V3 — descriptive only, no selection on test).

## Measured numbers (strict CER % / exact % / DER %)
| Suite | v2 deployed | v4-rc1 FP16w | v4-rc1 INT8 |
|---|---|---|---|
| holdout_dev (73) | 0.912 / 67.12 / n/a | 0.815 / 68.49 / n/a | 0.796 / 68.49 / n/a |
| synth_val_clean (538) | 0.741 / 90.89 / 1.288 | 0.722 / 91.08 / 1.192 | 0.729 / 90.89 / 1.173 |
| polish_val_clean (348) | 0.234 / 94.83 / 1.302 | 0.202 / 95.11 / 0.990 | 0.220 / 94.83 / 1.042 |
| stress_holdout (316) | 5.549 / 45.25 / 5.035 | 5.164 / 52.53 / 4.602 | 5.177 / 51.90 / 4.602 |
| holdout_test (192, once, reused) | 0.800 / 64.58 / 0.000 | 0.828 / 65.62 / 0.000 | 0.841 / 65.62 / 0.000 |

## Supported / limits
- Line reader for Arabic printed text with full/partial tashkeel, Arabic-Indic & Western numerals, mixed
  RTL/LTR Latin runs, bold/italic/styled lines; page layout engine supports Word tables, spatial pages,
  hybrid digital PDF extraction and strict/reflow/visual profiles (P05; see `docs/V4_P05_LAYOUT.md`).
- Not validated on real books/golden set/human review; real training lines 3,548 from 6 local PDFs with
  **unknown rights — local-only, no redistribution**; no quantitative P02/P05/P06 gate has passed.
- P02 target (≥15–20% relative CER reduction + ≥15% DER on new closed test) is **not met/demonstrated**.
- License: Apache-2.0 for code/weights as in v2; training data statement and caveats in `NOTICE.md`.
"""
    (out_dir / "README_DRAFT.md").write_text(readme_draft, encoding="utf-8")

    benchmarks_draft = f"""# V4 Release Candidate (`{VERSION_ID}`) — Local Development Benchmarks (DRAFT, NOT PUBLISHED)

**These numbers are NOT `eval/score_suite.py` benchmark results** (score_suite needs Levenshtein/sacrebleu
absent from the offline env and pinned datasets that were not re-run). They are local development-suite
line-reader measurements on frozen candidate files (`evidence/eval/eval_candidate_dev.json` and
`eval_test_frozen.json`), produced with `train/eval_v4.py`.

## Environment
Windows 11 build 26300, Python 3.12.14, ONNX Runtime 1.32.0 CPU, Intel i7-13700KF, 31.79 GB RAM.
Training: single sequential GPU run on RTX 3060 Ti 8 GB (peak VRAM 4039 MB, 91% util, 61°C).

## Line reader (strict CER % / exact % / DER %)
| Suite | n | v2 deployed | v4-rc1 FP16w | v4-rc1 INT8 |
|---|---:|---|---|---|
| holdout_dev | 73 | 0.912 / 67.12 / n/a | 0.815 / 68.49 / n/a | 0.796 / 68.49 / n/a |
| synth_val_clean | 538 | 0.741 / 90.89 / 1.288 | 0.722 / 91.08 / 1.192 | 0.729 / 90.89 / 1.173 |
| polish_val_clean | 348 | 0.234 / 94.83 / 1.302 | 0.202 / 95.11 / 0.990 | 0.220 / 94.83 / 1.042 |
| stress_holdout | 316 | 5.549 / 45.25 / 5.035 | 5.164 / 52.53 / 4.602 | 5.177 / 51.90 / 4.602 |
| holdout_test (reused development test, evaluated once post-freeze) | 192 | 0.800 / 64.58 / 0.000 | 0.828 / 65.62 / 0.000 | 0.841 / 65.62 / 0.000 |

Stress categories (v2 → v4 FP16w strict CER %):
dark_header 0.783→0.744; digits_percent 3.528→2.677; kashida 6.977→6.395; mixed_latin 12.878→12.743;
styled 3.396→2.976; tabular 2.816→1.877; tashkeel 4.376→4.238.

## CPU latency (staged models, 192 holdout_test lines, each model in a fresh Python process)
| Model | Cold load s | RSS MB | Peak working set MB | p50 ms/line | p95 ms/line | Batch lines/s | Per-page estimate (20 lines) s |
|---|---:|---:|---:|---:|---:|---:|---:|
| v4-rc1 FP16w | 0.092 | 134.2 | 207.3 | 26.3 | 31.9 | 22.21 | 0.48 |
| v4-rc1 INT8 | 0.074 | 105.0 | 173.3 | 21.8 | 26.4 | 24.99 | 0.40 |

Guard fixtures all empty = True; empty predictions = 0. Single-line strict CER equals 0.841% (FP16w) / 0.855% (INT8);
batch `read_many` gives 0.828% / 0.841% strict CER with identical exact-match (65.62% FP16w, 64.58% INT8), i.e. a
small batching-path difference, not bit-identical. Full JSON: `runs/v4/p07/verify_candidate_cpu.json`.
CLI end-to-end smoke (synthetic P06 page rasterized to PNG, `--page --model ... --profile strict`, offline):
exit 0 in 2.93 s, 9 output files / 15,937 bytes, heading token found. JSON: `runs/v4/p07/cli_e2e.json`.

## Honest limitations
- Single AI-audited book holdout (no human review); test reused from V3; tiny real sample.
- Synthetic GT by construction; rights of local PDF lines unknown (local-only, no redistribution).
- Weak-form results only: gates for P02 (≥15–20% relative + DER ≥15% on new closed test), P05/P06 not passed.
- Do not publish until owner approval and licence clearance.
"""
    (out_dir / "BENCHMARKS_DRAFT.md").write_text(benchmarks_draft, encoding="utf-8")

    config = {
        "default_version": VERSION_ID,
        "status": "local_release_candidate_not_published",
        "app_version_unchanged": APP_VERSION,
        "note": "Staged only; does not replace build_models/ or hf_release/ v2 models.",
        "versions": {
            VERSION_ID: {"file": "models/v4-rc1.onnx", "precision": "fp16-weights", "line_height": 64},
            f"{VERSION_ID}-int8": {"file": "models/v4-rc1-int8.onnx", "precision": "int8-dynamic", "line_height": 64},
            f"{VERSION_ID}-fp32": {"file": "models/v4-rc1-fp32.onnx", "precision": "fp32", "line_height": 64},
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Baseline-untouched verification hashes.
    baseline_files = [
        "hf_release/models/v2.onnx",
        "hf_release/models/v2-int8.onnx",
        "hf_release/pytorch/v2.safetensors",
        "build_models/models/v2.onnx",
        "build_models/models/v2-int8.onnx",
    ]
    baseline_hashes = {rel: sha256(ROOT / rel) for rel in baseline_files}
    if baseline_hashes["hf_release/pytorch/v2.safetensors"] != "6e269faaa28ee867a3a27e692ccaaadcfeda92551896c17340460063e730da75":
        raise SystemExit("deployed v2 safetensors hash mismatch — baseline may have been modified!")

    freeze = json.loads((cand / "freeze_manifest.json").read_text(encoding="utf-8"))
    metrics = {
        "candidate_fp16w_dev_diag": _summary_from_eval(cand / "eval_candidate_dev.json", "candidate_fp16w"),
        "candidate_int8_dev_diag": _summary_from_eval(cand / "eval_candidate_dev.json", "candidate_int8"),
        "candidate_fp32_dev_diag": _summary_from_eval(cand / "eval_candidate_dev.json", "candidate_fp32"),
        "candidate_fp16w_frozen_test": _summary_from_eval(cand / "eval_test_frozen.json", "candidate_fp16w"),
        "candidate_int8_frozen_test": _summary_from_eval(cand / "eval_test_frozen.json", "candidate_int8"),
    }
    files = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name != "manifest.json":
            files[p.relative_to(out_dir).as_posix()] = {"sha256": sha256(p), "size_bytes": p.stat().st_size}
    manifest = {
        "schema_version": 1,
        "version_id": VERSION_ID,
        "app_version_unchanged": APP_VERSION,
        "status": "local_release_candidate_not_published",
        "published": False,
        "owner_approval_required": True,
        "built_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "builder": "train/build_v4_release_candidate.py",
        "reproduce": [
            "python train/reader.py --base hf_release/pytorch/v2.safetensors --data data/v4_clean/synth_train ... data/v4_clean/pdf_real_train_v4 --val-data data/v4_clean/synth_val --extra-val data/v2_holdout_audited/dev --extra-val-weight 0.5 --epochs 7 --lr 6e-5 --warmup-steps 150 --d 384 --layers 6 --heads 6 --line-height 64 --max-pixels 24576 --grad-accum 4 --ema-decay 0.998 --amp --seed 42 (see evidence/training/command.txt)",
            "python train/model_soup.py --model runs/v4/p02/full_lr6e5/v4_full_lr6e5.safetensors:0.5 --model hf_release/pytorch/v2.safetensors:0.5 --out runs/v4/p02/soup_trials/soup_v4_0p5.onnx --name v4soup0p5",
            "python train/quantize.py --src runs/v4/p02/candidate/v4_candidate_fp32.onnx --out runs/v4/p02/candidate/v4_candidate_fp16w.onnx --mode fp16w --version v4-candidate-fp16w",
            "python train/quantize.py --src runs/v4/p02/candidate/v4_candidate_fp32.onnx --out runs/v4/p02/candidate/v4_candidate_int8.onnx --mode int8 --version v4-candidate-int8",
            "python train/build_v4_release_candidate.py --out runs/v4/p07/release_candidate",
            "Test frozen model: python train/eval_v4.py --model candidate_fp16w=... --datasets holdout_test --out-json ...",
        ],
        "source_hashes": freeze["hashes_sha256"],
        "selection": {
            "metric": freeze["selection_metric"],
            "selection_result_pct": freeze["selection_result_pct"],
            "candidates": freeze["selection_candidates"],
            "primary_format": freeze["primary_format"],
            "secondary_format": freeze["secondary_format"],
            "test_policy": freeze["test_evaluation"],
        },
        "metrics": metrics,
        "baseline_untouched": {
            "verified": True,
            "note": "This builder refuses to write inside build_models/ or hf_release/; v2 remains deployed default and fallback.",
            "sha256": baseline_hashes,
        },
        "files": files,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/v4/p07/release_candidate")
    args = ap.parse_args(argv)
    manifest = build(args.out)
    print(f"built {args.out} version={manifest['version_id']} files={len(manifest['files'])} published={manifest['published']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
