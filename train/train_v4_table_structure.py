"""Train the V4 A33 table-structure heatmap model on data/v4_tables (synthetic corpus).

Usage:
  python train/train_v4_table_structure.py --data data/v4_tables --out runs/v4/p04/table_structure
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(ROOT / "src"), str(ROOT), str(ROOT / "train"), str(ROOT / "runs" / "v4" / "p04")):
    if p not in sys.path:
        sys.path.insert(0, p)

from v4_table_structure_model import (  # noqa: E402
    INPUT_SIZE,
    TableBoundaryUNet,
    decode_grid,
    dice_bce_loss,
    preprocess_pil,
    render_target,
)
from score_benchmark import (  # noqa: E402
    _adjacency,
    _cells_from_gt,
    _cells_from_grid,
    _dimensions,
    _f1,
    teds_structure,
)


def _read_labels(data: Path, split: str) -> list[dict[str, Any]]:
    path = data / split / "labels.jsonl"
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                row["_root"] = str(data)
                rows.append(row)
    return rows


def _sample_prep(sample: dict[str, Any], root: Path, size: int) -> tuple[np.ndarray, np.ndarray]:
    sample_root = Path(sample["_root"]) if "_root" in sample else root
    img_path = sample_root / sample["split"] / sample["image"]
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        x = preprocess_pil(rgb, size)
    t = render_target(sample, size)
    return x, (t.astype(np.float32) / 255.0)


def _score_one(sample: dict[str, Any], grid: Any) -> dict[str, Any]:
    gt_cells = _cells_from_gt(sample["table"])
    gt_rows, gt_cols = int(sample["table"]["rows"]), int(sample["table"]["cols"])
    if grid is None:
        pred_cells = {}
        pred_rows, pred_cols = 0, 0
    else:
        pred_cells = _cells_from_grid(grid)
        pred_rows, pred_cols = grid.rows, grid.cols
    gt_keys, pred_keys = set(gt_cells), set(pred_cells)
    inter = gt_keys & pred_keys
    pred_edges = _adjacency(pred_cells, pred_rows, pred_cols)
    gt_edges = _adjacency(gt_cells, gt_rows, gt_cols)
    tp = len(gt_edges & pred_edges)
    return {
        "exact_grid": int(gt_keys == pred_keys and gt_rows == pred_rows and gt_cols == pred_cols),
        "cell_f1": _f1(len(inter), len(pred_keys) - len(inter), len(gt_keys) - len(inter)),
        "teds": teds_structure(gt_cells, pred_cells),
        "adjacency_f1": _f1(tp, len(pred_edges) - tp, len(gt_edges) - tp),
        "valid": int(grid is not None),
        "pred_cells": len(pred_keys),
        "gt_cells": len(gt_keys),
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, float]:
    n = max(1, len(rows))
    return {
        "n": len(rows),
        "valid_rate": round(sum(r["valid"] for r in rows) / n, 5),
        "exact_grid_rate": round(sum(r["exact_grid"] for r in rows) / n, 5),
        "cell_precision": round(sum(r["cell_f1"] for r in rows) / n, 5),  # replaced below by aggregate micro
        "mean_cell_f1": round(sum(r["cell_f1"] for r in rows) / n, 5),
        "mean_teds": round(sum(r["teds"] for r in rows) / n, 5),
        "mean_adjacency_f1": round(sum(r["adjacency_f1"] for r in rows) / n, 5),
    }


@torch.no_grad()
def evaluate(
    model: TableBoundaryUNet,
    samples: list[dict[str, Any]],
    data_root: Path,
    device: torch.device,
    size: int,
    decode_args: dict[str, Any],
    *,
    batch_size: int = 16,
    limit: int | None = None,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    model.eval()
    items = samples[:limit] if limit else samples
    per: list[dict[str, Any]] = []
    t0 = time.time()
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        xs = []
        for s in batch:
            sample_root = Path(s["_root"]) if "_root" in s else data_root
            with Image.open(sample_root / s["split"] / s["image"]) as im:
                xs.append(preprocess_pil(im.convert("RGB"), size))
        x = torch.from_numpy(np.stack(xs)).to(device)
        logits = model(x)
        probs = torch.sigmoid(logits).float().cpu().numpy()
        for s, pr in zip(batch, probs):
            grid = decode_grid(pr[0], pr[1], float(s["width"]), float(s["height"]), **decode_args)
            m = _score_one(s, grid)
            m["id"] = s["id"]
            m["template"] = s["template"]
            m["degrade"] = s.get("degrade", "clean")
            per.append(m)
    agg = _aggregate(per)
    agg["seconds"] = round(time.time() - t0, 2)
    return agg, per


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "v4_tables")
    ap.add_argument("--extra-data", type=Path, nargs="*", default=[])
    ap.add_argument("--primary-repeat", type=int, default=1)
    ap.add_argument("--init", type=Path, default=None, help="Optional warm-start checkpoint (.pt)")
    ap.add_argument("--export-onnx", type=Path, default=None, help="Optional ONNX export path for best checkpoint")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "v4" / "p04" / "table_structure")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--pos-weight", type=float, default=6.0)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-dev", type=int, default=0)
    ap.add_argument("--image-size", type=int, default=INPUT_SIZE)
    args = ap.parse_args()
    data_root = args.data
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} torch={torch.__version__} data={data_root} extra={args.extra_data}")

    primary_train = _read_labels(data_root, "train")
    train_rows = list(primary_train) * max(1, int(args.primary_repeat))
    dev_rows = _read_labels(data_root, "dev_seen")
    for extra in args.extra_data:
        train_rows.extend(_read_labels(extra, "train"))
        if (extra / "dev_seen" / "labels.jsonl").is_file():
            dev_rows.extend(_read_labels(extra, "dev_seen"))
    if args.limit_train:
        train_rows = train_rows[: args.limit_train]
    if args.limit_dev:
        dev_rows = dev_rows[: args.limit_dev]
    print(f"train={len(train_rows)} (primary={len(primary_train)}x{args.primary_repeat}) dev={len(dev_rows)}")

    model = TableBoundaryUNet(base=args.base).to(device)
    decode_args = {
        "line_threshold": 0.55,
        "peak_distance": 8,
        "peak_prominence": 0.03,
        "edge_threshold": 0.35,
        "topk_frac": 0.06,
    }
    if args.init is not None and args.init.is_file():
        init_ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ck["model"])
        if isinstance(init_ck.get("config"), dict) and isinstance(init_ck["config"].get("decode"), dict):
            decode_args.update(init_ck["config"]["decode"])
        print(f"warm-started from {args.init} (decode={decode_args})")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"model params={n_params:,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps_per_epoch = math.ceil(len(train_rows) / args.batch)
    total_steps = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=max(1, total_steps), pct_start=0.12, div_factor=10.0, final_div_factor=50.0
    )
    log_path = out / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    best_score = -1.0
    best_epoch = -1
    config = {
        "base": args.base,
        "input_size": args.image_size,
        "decode": decode_args,
        "seed": args.seed,
        "train_samples": len(train_rows),
        "dev_samples": len(dev_rows),
        "epochs": args.epochs,
        "batch": args.batch,
        "lr": args.lr,
        "pos_weight": args.pos_weight,
        "architecture": "TableBoundaryUNet(base)",
        "targets": "horizontal+vertical cell-boundary heatmaps (merged-cell internal edges absent)",
        "selection_metric": "0.4*mean_cell_f1 + 0.3*mean_adjacency_f1 + 0.2*mean_teds/100 + 0.1*exact_grid_rate on dev_seen",
    }
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for epoch in range(1, args.epochs + 1):
            model.train()
            order = list(range(len(train_rows)))
            random.Random(args.seed + epoch).shuffle(order)
            ep_loss = 0.0
            steps = 0
            t_ep = time.time()
            for start in range(0, len(order), args.batch):
                batch_idx = order[start : start + args.batch]
                batch_samples = [train_rows[i] for i in batch_idx]
                prepped = list(pool.map(lambda s: _sample_prep(s, data_root, args.image_size), batch_samples))
                x = torch.from_numpy(np.stack([p[0] for p in prepped])).to(device)
                y = torch.from_numpy(np.stack([p[1] for p in prepped])).to(device)
                opt.zero_grad(set_to_none=True)
                logits = model(x)
                loss = dice_bce_loss(logits, y, pos_weight=args.pos_weight)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                ep_loss += float(loss.detach().cpu())
                steps += 1
                if steps % 50 == 0:
                    print(f"  ep={epoch} step={steps}/{steps_per_epoch} loss={ep_loss/steps:.4f}", flush=True)
            # quick dev evaluation on full dev set (400) each epoch
            agg, _per = evaluate(
                model, dev_rows, data_root, device, args.image_size, decode_args,
                batch_size=args.batch, limit=args.limit_dev or None,
            )
            sel = (
                0.4 * agg["mean_cell_f1"]
                + 0.3 * agg["mean_adjacency_f1"]
                + 0.2 * agg["mean_teds"] / 100.0
                + 0.1 * agg["exact_grid_rate"]
            )
            entry = {
                "epoch": epoch,
                "train_loss": round(ep_loss / max(1, steps), 5),
                "lr_last": round(float(sched.get_last_lr()[0]), 6),
                "epoch_seconds": round(time.time() - t_ep, 1),
                "dev": agg,
                "selection_score": round(sel, 6),
            }
            with log_path.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            print(
                f"epoch {epoch}/{args.epochs} loss={entry['train_loss']:.4f} "
                f"dev exact={agg['exact_grid_rate']:.4f} cellF1={agg['mean_cell_f1']:.4f} "
                f"teds={agg['mean_teds']:.2f} adjF1={agg['mean_adjacency_f1']:.4f} valid={agg['valid_rate']:.4f} "
                f"sel={sel:.5f} ({entry['epoch_seconds']}s)",
                flush=True,
            )
            ckpt = {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "config": config,
                "epoch": epoch,
                "dev_metrics": agg,
                "selection_score": sel,
            }
            if sel > best_score:
                best_score = sel
                best_epoch = epoch
                torch.save(ckpt, out / "best.pt")
                print(f"  * saved new best (epoch {epoch}, score {sel:.5f})", flush=True)
            torch.save(ckpt, out / "last.pt")
    summary = {
        "config": config,
        "best_epoch": best_epoch,
        "best_selection_score": round(best_score, 6),
        "total_seconds": round(time.time() - t_start, 1),
        "best_checkpoint": str(out / "best.pt"),
        "checkpoint_bytes": (out / "best.pt").stat().st_size,
    }
    if args.export_onnx is not None:
        best_ck = torch.load(out / "best.pt", map_location="cpu", weights_only=False)
        export_model = TableBoundaryUNet(base=args.base)
        export_model.load_state_dict(best_ck["model"])
        export_model.eval()
        args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
        dummy = torch.randn(1, 3, args.image_size, args.image_size, dtype=torch.float32)
        torch.onnx.export(
            export_model,
            dummy,
            str(args.export_onnx),
            input_names=["image"],
            output_names=["logits"],
            dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17,
            dynamo=False,
        )
        summary["onnx_path"] = str(args.export_onnx)
        summary["onnx_bytes"] = args.export_onnx.stat().st_size
        print(f"exported ONNX -> {args.export_onnx} ({summary['onnx_bytes']:,} bytes)", flush=True)
    (out / "train_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("done", json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
