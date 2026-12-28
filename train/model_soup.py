"""Linearly interpolate (weight-soup) two or more compatible SiragOCR safetensors checkpoints.

All inputs must share the same architecture config, alphabet and tensor shapes. Floating-point
tensors are combined as ``sum(weight_i * tensor_i)`` (weights normalised to sum to 1); integer
buffers (e.g. BatchNorm ``num_batches_tracked``) are taken from the first checkpoint. The result is
saved as a full-precision ``.onnx`` + ``.safetensors`` pair using the same exporter as
``train/reader.py``.

Example:
    python train/model_soup.py \
        --model runs/v2_final/sirag_ocr_v2_fp32.safetensors:0.5 \
        --model runs/v3_clean_long/sirag_ocr_v3_stage1_fp32.safetensors:0.5 \
        --out runs/v3_clean_long/soup50.onnx --name v3soup50
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT, ROOT / "src"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from reader import Reader, save_checkpoint  # noqa: E402


def read_meta(path: Path) -> tuple[dict, dict]:
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
    config = json.loads(meta["config"])
    alphabet = json.loads(meta["alphabet"])
    return config, {"meta": meta, "alphabet": alphabet}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", action="append", required=True, help="path.safetensors[:weight]")
    parser.add_argument("--out", type=Path, required=True, help="output FP32 .onnx (sibling .safetensors also written)")
    parser.add_argument("--name", required=True, help="version name embedded in ONNX metadata")
    parser.add_argument("--max-width", type=int, default=2048)
    args = parser.parse_args(argv)

    specs: list[tuple[Path, float]] = []
    for item in args.model:
        path_s, sep, weight_s = item.rpartition(":")
        if sep and weight_s:
            path, weight = Path(path_s), float(weight_s)
        else:
            path, weight = Path(item), 1.0
        if not path.is_file():
            parser.error(f"missing checkpoint {path}")
        specs.append((path, weight))
    if len(specs) < 2:
        parser.error("need at least two --model entries")
    total = sum(w for _, w in specs)
    if total <= 0:
        parser.error("weights must sum to a positive number")
    specs = [(p, w / total) for p, w in specs]

    base_config, base_meta = read_meta(specs[0][0])
    alphabet = base_meta["alphabet"]
    for path, _ in specs[1:]:
        config, info = read_meta(path)
        if config != base_config:
            parser.error(f"config mismatch: {path} has {config}, expected {base_config}")
        if info["alphabet"] != alphabet:
            parser.error(f"alphabet mismatch in {path}")

    state = load_file(str(specs[0][0]))
    mixed = {k: (v.float() * specs[0][1] if v.is_floating_point() else v.clone()) for k, v in state.items()}
    for path, weight in specs[1:]:
        other = load_file(str(path))
        if set(other.keys()) != set(mixed.keys()):
            parser.error(f"state_dict keys mismatch in {path}")
        for k, v in other.items():
            if v.is_floating_point():
                mixed[k] = mixed[k] + v.float() * weight
            elif not torch.equal(mixed[k], v):
                print(f"[warn] integer buffer {k} differs; keeping first checkpoint value", flush=True)
    for k in list(mixed.keys()):
        mixed[k] = mixed[k].to(dtype=state[k].dtype)

    line_height = int(base_config.get("line_height", base_meta["meta"].get("line_height", 64)))
    model = Reader(
        n_classes=int(base_config["n_classes"]),
        d=int(base_config["d"]),
        layers=int(base_config["layers"]),
        heads=int(base_config["heads"]),
        dropout=float(base_config.get("dropout", 0.1)),
        line_height=line_height,
    )
    model.load_state_dict(mixed, strict=True)
    model.eval()
    save_checkpoint(model, alphabet, line_height, args.max_width, args.out, args.name)
    print(
        f"wrote {args.out} ({args.out.stat().st_size} bytes) from " + ", ".join(f"{p.name}:{w:.3f}" for p, w in specs),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
