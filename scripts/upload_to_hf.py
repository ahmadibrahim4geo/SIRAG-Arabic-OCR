"""Upload the clean, copyright-safe hf_release/ bundle to Hugging Face Hub.

Usage:
    # Option A: login once via CLI
    .venv-build\\Scripts\\hf.exe auth login
    .venv-build\\Scripts\\python.exe scripts/upload_to_hf.py

    # Option B: pass HF_TOKEN via environment variable
    $env:HF_TOKEN = "hf_..."
    .venv-build\\Scripts\\python.exe scripts/upload_to_hf.py
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload SIRAG Arabic OCR v2.0 model release to Hugging Face.")
    parser.add_argument(
        "--repo",
        default="ahmadibrahim4geo/SIRAG-Arabic-OCR",
        help="Target Hugging Face model repo ID.",
    )
    parser.add_argument(
        "--folder",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "hf_release",
        help="Path to the prepared release folder.",
    )
    parser.add_argument(
        "--message",
        default=(
            "Release SIRAG Arabic OCR v2.0 (v2.onnx, v2-int8.onnx, v2.safetensors, 5 book ONNX models"
            " & clean Model Card)"
        ),
        help="Commit message on Hugging Face Hub.",
    )
    args = parser.parse_args()

    if not args.folder.is_dir():
        raise SystemExit(f"Release folder not found: {args.folder}")

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    who = api.whoami()
    print(f"Authenticated on Hugging Face as: {who.get('name', 'unknown')}")

    api.create_repo(repo_id=args.repo, repo_type="model", exist_ok=True)
    print(f"Uploading {args.folder} -> https://huggingface.co/{args.repo} ...")
    commit = api.upload_folder(
        folder_path=str(args.folder),
        repo_id=args.repo,
        repo_type="model",
        commit_message=args.message,
    )
    print(f"Upload complete! Commit URL: {commit.commit_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
