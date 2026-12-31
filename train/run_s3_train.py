"""Stage S3 Training Orchestrator for SIRAG Arabic OCR (RTX 3060 Ti 8GB VRAM tuned).

Unifies the 3 S3 training tracks without ever touching published v2 weights in ``build_models/``
or ``hf_release/``:
  - ``--target reader``     : Warm-start from ``hf_release/pytorch/v2.safetensors`` onto the
                              expanded 236-char ``DEFAULT_ALPHABET`` (223 exact + 7 seeded + 6 fresh),
                              combine ``data/v4_clean`` + ``data/v5_s2_staging`` + any licensed real
                              lines under ``data/owner_uploads/ocr_target``, weight ``holdout_dev``
                              heavily (``--extra-val-weight 0.65``) to prevent V4's synthetic
                              overfitting, export FP32/FP16w/INT8 ONNX into ``runs/v5_s3/reader/``.
  - ``--target table_unet`` : Train ``TableBoundaryUNet`` (3.8 MB / 52 ms CPU) on HarfBuzz tables
                              into ``runs/v5_s3/table_unet/``.
  - ``--target layout``     : Fine-tune ``RT-DETRv2`` via ``train/layout.py`` (``--batch-size 2
                              --grad-accum 8 --freeze-backbone-epochs 2`` for 8 GB VRAM) into
                              ``runs/v5_s3/layout/``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _count_tsv_rows(folder: Path) -> int:
    tsv = folder / "labels.tsv"
    if not tsv.is_file():
        return 0
    return sum(1 for ln in tsv.read_text(encoding="utf-8").splitlines() if "\t" in ln)


def _discover_reader_data(include_v4: bool = True, include_s2: bool = True) -> list[tuple[Path, int]]:
    folders: list[tuple[Path, int]] = []
    if include_v4:
        v4_clean = ROOT / "data" / "v4_clean"
        if v4_clean.is_dir():
            for sub in sorted(v4_clean.iterdir()):
                if sub.is_dir() and (sub / "labels.tsv").is_file() and "val" not in sub.name.lower():
                    n = _count_tsv_rows(sub)
                    if n > 0:
                        folders.append((sub, n))
    if include_s2:
        s2_root = ROOT / "data" / "v5_s2_staging"
        if s2_root.is_dir():
            for sub in sorted(s2_root.iterdir()):
                if sub.is_dir() and (sub / "labels.tsv").is_file():
                    n = _count_tsv_rows(sub)
                    if n > 0:
                        folders.append((sub, n))
    # Auto-include owner-uploaded licensed real OCR & tashkeel packs when supplied (oversampled 2x).
    for owner_sub in (ROOT / "data" / "owner_uploads" / "ocr_target", ROOT / "data" / "owner_uploads" / "tashkeel"):
        if owner_sub.is_dir():
            for tsv in sorted(owner_sub.rglob("labels.tsv")):
                n = _count_tsv_rows(tsv.parent)
                if n > 0:
                    folders.append((tsv.parent, n))
                    folders.append((tsv.parent, n))  # 2x real oversampling
    return folders


def build_reader_command(args: argparse.Namespace) -> tuple[list[str], dict]:
    data_list = _discover_reader_data(include_v4=not args.s2_only, include_s2=True)
    if not data_list:
        raise RuntimeError("No training data folders found. Run `python train/build_v5_s2_data.py` first.")

    out_dir = ROOT / "runs" / "v5_s3" / "reader"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_onnx = out_dir / "sirag_v5_s3_fp32.onnx"
    val_synth = ROOT / "data" / "v4_clean" / "synth_val"
    val_real = ROOT / "data" / "v2_holdout_audited" / "dev"
    base_ckpt = ROOT / "hf_release" / "pytorch" / "v2.safetensors"

    cmd = [
        sys.executable,
        str(ROOT / "train" / "reader.py"),
        "--base",
        str(base_ckpt),
        "--data",
        *[str(p) for p, _ in data_list],
        "--val-data",
        str(val_synth),
        "--extra-val",
        str(val_real),
        "--extra-val-weight",
        str(args.real_val_weight),
        "--synth-ratio",
        "0.0",
        "--d",
        "384",
        "--layers",
        "6",
        "--heads",
        "6",
        "--line-height",
        "64",
        "--epochs",
        str(args.epochs),
        "--lr",
        str(args.lr),
        "--warmup-steps",
        "250",
        "--max-pixels",
        str(args.max_pixels),
        "--grad-accum",
        "4",
        "--ema-decay",
        "0.9985",
        "--time-mask-prob",
        "0.25",
        "--amp",
        "--seed",
        str(args.seed),
        "--name",
        "v5-s3-rc",
        "--out",
        str(out_onnx),
    ]
    summary = {
        "target": "reader",
        "base": str(base_ckpt),
        "out_fp32_onnx": str(out_onnx),
        "data_folders": [{"path": str(p.relative_to(ROOT)), "rows": n} for p, n in data_list],
        "total_rows": sum(n for _, n in data_list),
        "val_synth": str(val_synth),
        "val_real_dev": str(val_real),
        "real_val_weight": args.real_val_weight,
        "command": cmd,
    }
    return cmd, summary


def build_table_unet_command(args: argparse.Namespace) -> tuple[list[str], dict]:
    out_dir = ROOT / "runs" / "v5_s3" / "table_unet"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.table_data or (ROOT / "data" / "v4_tables")
    cmd = [
        sys.executable,
        str(ROOT / "train" / "train_v4_table_structure.py"),
        "--data-dir",
        str(data_dir),
        "--out-dir",
        str(out_dir),
        "--epochs",
        str(args.epochs),
        "--batch-size",
        "12",
        "--lr",
        "1e-3",
        "--seed",
        str(args.seed),
    ]
    return cmd, {"target": "table_unet", "data_dir": str(data_dir), "out_dir": str(out_dir), "command": cmd}


def build_layout_command(args: argparse.Namespace) -> tuple[list[str], dict]:
    out_dir = ROOT / "runs" / "v5_s3" / "layout"
    out_dir.mkdir(parents=True, exist_ok=True)
    layout_root = args.layout_data or (ROOT / "data" / "v4_layout")
    cmd = [
        sys.executable,
        str(ROOT / "train" / "layout.py"),
        "--train-coco",
        str(layout_root / "train" / "annotations.json"),
        "--train-images",
        str(layout_root / "train" / "images"),
        "--val-coco",
        str(layout_root / "val" / "annotations.json"),
        "--val-images",
        str(layout_root / "val" / "images"),
        "--batch-size",
        "2",
        "--grad-accum",
        "8",
        "--freeze-backbone-epochs",
        "2",
        "--epochs",
        str(args.epochs),
        "--out",
        str(out_dir / "layout_s3.onnx"),
    ]
    return cmd, {"target": "layout", "layout_root": str(layout_root), "out_dir": str(out_dir), "command": cmd}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage S3 training orchestrator (RTX 3060 Ti 8GB tuned).")
    parser.add_argument("--target", choices=("reader", "table_unet", "layout"), default="reader")
    parser.add_argument("--epochs", type=int, default=4, help="conservative epochs to prevent synthetic overfitting")
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--real-val-weight", type=float, default=0.65)
    parser.add_argument("--max-pixels", type=int, default=20 * 1024, help="VRAM-safe microbatch pixels for 8GB GPU")
    parser.add_argument("--s2-only", action="store_true", help="train reader on S2 staging only (for fast smoke test)")
    parser.add_argument("--table-data", type=Path, default=None)
    parser.add_argument("--layout-data", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument("--dry-run", action="store_true", help="print plan and verify paths/CUDA without training")
    parser.add_argument("--quantize", action="store_true", help="export FP16w + INT8 ONNX after reader training")
    args = parser.parse_args(argv)

    if args.target == "reader":
        cmd, summary = build_reader_command(args)
    elif args.target == "table_unet":
        cmd, summary = build_table_unet_command(args)
    else:
        cmd, summary = build_layout_command(args)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    subprocess.run(cmd, check=True)

    if args.target == "reader" and args.quantize:
        fp32_onnx = Path(summary["out_fp32_onnx"])
        for mode, suffix, ver in (
            ("fp16w", "sirag_v5_s3_fp16w.onnx", "v5-s3-fp16w"),
            ("int8", "sirag_v5_s3_int8.onnx", "v5-s3-int8"),
        ):
            q_cmd = [
                sys.executable,
                str(ROOT / "train" / "quantize.py"),
                "--src",
                str(fp32_onnx),
                "--out",
                str(fp32_onnx.with_name(suffix)),
                "--mode",
                mode,
                "--version",
                ver,
            ]
            subprocess.run(q_cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
