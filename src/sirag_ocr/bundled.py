"""Locate embedded ONNX models inside a frozen portable build, local build_models/, or via SIRAG_OCR_MODEL_DIR."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REQUIRED_BOOK_FILES: tuple[str, ...] = (
    "models/v2.onnx",
    "book/lines.onnx",
    "book/layout.onnx",
    "book/couplets.onnx",
    "book/english.onnx",
    "book/tables.onnx",
)

OPTIONAL_FILES: tuple[str, ...] = (
    "models/v2-int8.onnx",
    "book/table_unet.onnx",
    "config.json",
)


def bundled_model_dir() -> Path | None:
    """Return the embedded or local model directory when running frozen, from source, or via SIRAG_OCR_MODEL_DIR."""
    env_dir = os.environ.get("SIRAG_OCR_MODEL_DIR")
    if env_dir:
        p = Path(env_dir)
        if p.is_dir():
            return p

    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidate = Path(meipass) / "sirag_ocr_models"
        if candidate.is_dir():
            return candidate

    if getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        for rel in ("sirag_ocr_models", "_internal/sirag_ocr_models"):
            candidate = exe_dir / rel
            if candidate.is_dir():
                return candidate

    # Support offline execution directly from a source checkout when build_models/ is populated
    repo_models = Path(__file__).resolve().parents[2] / "build_models"
    if (repo_models / "models" / "v2.onnx").is_file() or (repo_models / "models" / "v1.onnx").is_file():
        return repo_models

    return None


def available_reader_versions(model_dir: Path | None = None) -> list[str]:
    """Return available local reader versions (e.g. ['v2', 'v2-int8']) in preferred order."""
    root = model_dir or bundled_model_dir()
    if root is None:
        return ["v2", "v2-int8"]
    versions: list[str] = []
    for ver in ("v2", "v2-int8", "v1", "v1-int8"):
        if (root / "models" / f"{ver}.onnx").is_file() or (root / f"{ver}.onnx").is_file():
            versions.append(ver)
    return versions or ["v2"]


def bundled_inventory(model_dir: Path | None = None) -> dict[str, bool]:
    """Check presence of all core & optional ONNX models in ``model_dir``."""
    root = model_dir or bundled_model_dir()
    status: dict[str, bool] = {}
    for rel in (*REQUIRED_BOOK_FILES, *OPTIONAL_FILES):
        status[rel] = bool(root is not None and (root / rel).is_file())
    return status
