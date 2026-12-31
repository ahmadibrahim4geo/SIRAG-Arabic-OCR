"""P00 baseline builder for the SIRAG V4 development cycle.

Records the immutable starting point required by the V4 plan before any training:
- git commit / worktree state,
- Python / Torch / CUDA / ONNX Runtime / GPU / CPU / disk environment,
- SHA-256 + size manifest of the published and candidate weights (read-only),
- SHA-256 of the evaluation label files,
- runtime peak-memory + latency samples for the deployed models on holdout_test,
- merges the canonical eval_clean_v2 JSON produced in the same folder.

Usage:
    python train/v4_p00_baseline.py --out-dir runs/v4/p00
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

WEIGHT_GLOBS = [
    "checkpoints/*.onnx",
    "checkpoints/*.safetensors",
    "build_models/models/*.onnx",
    "hf_release/models/*.onnx",
    "hf_release/pytorch/*.safetensors",
    "runs/v2_final/*.onnx",
    "runs/v2_final/*.safetensors",
    "runs/v3_clean_long/sirag_ocr_v3_stage1_fp32.safetensors",
    "runs/v3_clean_long/sirag_ocr_v3_stage2_fp32.safetensors",
    "runs/v3_clean_long/soup_v3_25.safetensors",
    "runs/v3_clean_long/sirag_ocr_v3_soup_fp16w.onnx",
    "runs/v3_clean_long/sirag_ocr_v3_soup_int8.onnx",
]

EVAL_LABEL_FILES = [
    "data/v2_holdout_audited/dev/labels.tsv",
    "data/v2_holdout_audited/test/labels.tsv",
    "data/v2_clean/synth_val/labels.tsv",
    "data/v2_clean/polish_val/labels.tsv",
    "data/v3_holdout_stress/labels.tsv",
    "data/v3_holdout_stress/manifest.json",
    "data/v2_holdout_audited/manifest.json",
]

MEASURE_SCRIPT = r"""
import gc, json, sys, time, psutil
from pathlib import Path
ROOT = Path(sys.argv[2]).resolve()
sys.path.insert(0, str(ROOT / "src"))
from sirag_ocr.ocr import SiragOCR
ocr = SiragOCR(sys.argv[1])
folder = ROOT / "data/v2_holdout_audited/test"
rows = [ln.split("\t", 2) for ln in (folder / "labels.tsv").read_text(encoding="utf-8").splitlines() if ln.strip()]
imgs = [folder / r[0] for r in rows]
# warm-up
ocr.read_many(imgs[:4], crop=True, split=False)
gc.collect()
proc = psutil.Process()
base_rss = proc.memory_info().rss
t0 = time.perf_counter()
preds = ocr.read_many(imgs, crop=True, split=False)
elapsed = time.perf_counter() - t0
info = proc.memory_info()
peak = getattr(info, "peak_wset", info.rss)
print(json.dumps({
    "latency_s": round(elapsed, 4),
    "lines_per_sec": round(len(imgs) / max(elapsed, 1e-9), 2),
    "rss_after_mb": round(info.rss / 1048576, 1),
    "peak_wset_mb": round(peak / 1048576, 1),
    "rss_delta_mb": round((info.rss - base_rss) / 1048576, 1),
    "n_lines": len(imgs),
}))
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _cmd(args: list[str]) -> str:
    try:
        return subprocess.run(args, cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover - best effort provenance
        return f"<error: {exc}>"


def collect_env() -> dict:
    import numpy as np
    import onnxruntime as ort
    import PIL
    import torch

    gpu = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu = {
            "name": props.name,
            "total_vram_gb": round(props.total_memory / 1024**3, 2),
            "cuda_version": torch.version.cuda,
            "capability": list(torch.cuda.get_device_capability(0)),
        }
    try:
        import PySide6

        pyside = PySide6.__version__
    except Exception:
        pyside = None
    import psutil

    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(ROOT)
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_logical": os.cpu_count(),
        "ram_total_gb": round(vm.total / 1024**3, 1),
        "disk_free_gb": round(disk.free / 1024**3, 1),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "gpu": gpu,
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "pyside6": pyside,
        "psutil": psutil.__version__,
        "nvidia_smi": _cmd(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"]),
    }


def measure_model(model_path: Path) -> dict:
    try:
        proc = subprocess.run(
            [sys.executable, "-c", MEASURE_SCRIPT, str(model_path), str(ROOT)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout.strip().splitlines()[-1])
        return {"error": proc.stderr[-800:]}
    except Exception as exc:  # pragma: no cover
        return {"error": str(exc)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "runs/v4/p00")
    parser.add_argument("--skip-measure", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    weights = []
    seen = set()
    for pattern in WEIGHT_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            if not p.is_file() or p in seen:
                continue
            seen.add(p)
            weights.append(
                {
                    "path": p.relative_to(ROOT).as_posix(),
                    "size_bytes": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    weight_manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": "Read-only manifest captured before any V4 training; no published weights are overwritten.",
        "weights": weights,
    }
    (out_dir / "weights_manifest.json").write_text(
        json.dumps(weight_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    eval_files = []
    for rel in EVAL_LABEL_FILES:
        p = ROOT / rel
        if p.is_file():
            eval_files.append({"path": rel, "size_bytes": p.stat().st_size, "sha256": sha256_file(p)})
        else:
            eval_files.append({"path": rel, "missing": True})

    measurements = {}
    if not args.skip_measure:
        for name, rel in [
            ("v1", "checkpoints/v1.onnx"),
            ("v2_deployed_fp16", "build_models/models/v2.onnx"),
            ("v2_deployed_int8", "build_models/models/v2-int8.onnx"),
        ]:
            measurements[name] = measure_model(ROOT / rel)
            print(name, measurements[name], flush=True)

    eval_json = out_dir / "eval_baseline.json"
    eval_results = json.loads(eval_json.read_text(encoding="utf-8")) if eval_json.is_file() else None
    if eval_results is not None and measurements:
        for name, meas in measurements.items():
            if name in eval_results.get("models", {}) and "error" not in meas:
                eval_results["models"][name]["runtime_holdout_test"] = meas
        eval_json.write_text(json.dumps(eval_results, ensure_ascii=False, indent=2), encoding="utf-8")

    baseline = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "plan": "SIRAG_ARABIC_OCR_MASTER_DEVELOPMENT_PLAN_V4_AR.md",
        "phase": "P00",
        "git": {
            "commit": _cmd(["git", "rev-parse", "HEAD"]),
            "origin_main": _cmd(["git", "rev-parse", "origin/main"]),
            "branch": _cmd(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
            "status_porcelain": _cmd(["git", "status", "--porcelain"]),
        },
        "app_version": (ROOT / "VERSION").read_text(encoding="utf-8").strip()
        if (ROOT / "VERSION").is_file()
        else None,
        "architecture_version": "ConvNeXt-style CNN + 6-layer Transformer encoder (d=384) + CTC",
        "training_cycle": "V4 (follows V3 training cycle; app version unchanged)",
        "environment": collect_env(),
        "eval_label_files": eval_files,
        "eval_results": eval_results,
        "runtime_measurements": measurements,
        "r001": {
            "status": "blocked_missing_source_and_attachments",
            "checked": [
                "searchable.pdf",
                "book.docx",
                "R-001 mentions in docs/*.md and README.md",
            ],
            "finding": (
                "The V4 plan references user-provided searchable.pdf and book.docx outputs, but neither file "
                "exists anywhere in the repository or workspace. The original pre-OCR source PDF is also absent. "
                "Only the observations recorded in the plan are available; no claim of executed R-001 re-render is made."
            ),
        },
    }
    (out_dir / "baseline.json").write_text(
        json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {out_dir / 'baseline.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
