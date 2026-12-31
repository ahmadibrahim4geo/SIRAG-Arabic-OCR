"""Run a training/eval command with reproducible artifacts and GPU/VRAM sampling.

Usage:
    python train/run_v4_experiment.py --out-dir runs/v4/p02/pilot_lr6e5 --log-name train.log -- [command ...]

Writes:
  - command.txt       exact argv (UTF-8, one per line)
  - train.log         combined stdout/stderr from the child process (or --log-name)
  - run_meta.json     start/end timestamps, duration, exit code, Python/torch/CUDA info
  - gpu_samples.jsonl periodic nvidia-smi samples (timestamp, used MiB, total MiB, util%, temp C)
  - hashes.json       SHA-256 of produced/final files in --out-dir (optional --hash glob)
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nvidia_smi() -> dict | None:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.check_output(
            [
                exe,
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
    except Exception:
        return None
    rows = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            try:
                rows.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "memory_used_mb": int(float(parts[2])),
                        "memory_total_mb": int(float(parts[3])),
                        "util_pct": int(float(parts[4])),
                        "temp_c": int(float(parts[5])),
                    }
                )
            except ValueError:
                continue
    return {"gpus": rows} if rows else None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--log-name", default="train.log")
    parser.add_argument("--sample-seconds", type=float, default=2.0)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    cmd = list(args.command)
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    if not cmd:
        parser.error("provide command after --")

    out_dir = args.out_dir if args.out_dir.is_absolute() else ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "command.txt").write_text("\n".join(cmd) + "\n", encoding="utf-8")
    log_path = out_dir / args.log_name
    gpu_path = out_dir / "gpu_samples.jsonl"
    if gpu_path.exists():
        gpu_path.unlink()

    py = sys.executable
    env = dict(**__import__("os").environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    started = time.time()
    tz = datetime.now(timezone.utc).astimezone()
    stop = threading.Event()
    peak = {"memory_used_mb": 0, "util_pct": 0, "temp_c": 0}

    def sampler() -> None:
        with gpu_path.open("a", encoding="utf-8") as fh:
            while not stop.is_set():
                s = nvidia_smi()
                if s:
                    rec = {"t": round(time.time() - started, 2), **s}
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    for g in s["gpus"]:
                        peak["memory_used_mb"] = max(peak["memory_used_mb"], g["memory_used_mb"])
                        peak["util_pct"] = max(peak["util_pct"], g["util_pct"])
                        peak["temp_c"] = max(peak["temp_c"], g["temp_c"])
                stop.wait(args.sample_seconds)

    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    rc = 1
    try:
        with log_path.open("w", encoding="utf-8", errors="replace") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
            rc = proc.wait()
    finally:
        stop.set()
        th.join(timeout=5)
    ended = time.time()
    try:
        import torch

        torch_info = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as exc:  # noqa: BLE001
        torch_info = {"error": str(exc)}
    meta = {
        "command": cmd,
        "started_at": tz.isoformat(timespec="seconds"),
        "ended_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "duration_seconds": round(ended - started, 1),
        "returncode": rc,
        "gpu_peak_sample": peak,
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "executable": py,
            "cpu_count": __import__("os").cpu_count(),
        },
        "torch": torch_info,
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    hashes = {}
    for p in sorted(out_dir.rglob("*")):
        if p.is_file() and p.name not in {"hashes.json"}:
            hashes[p.relative_to(out_dir).as_posix()] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    (out_dir / "hashes.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"finished rc={rc} in {ended - started:.1f}s; log={log_path}; gpu_peak={peak}", flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
