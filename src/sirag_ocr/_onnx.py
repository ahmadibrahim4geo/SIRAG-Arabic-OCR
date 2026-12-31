"""One place to open ONNX models: automatic accelerator selection (CPU default, optional GPU), warnings off."""

from __future__ import annotations

import os
from pathlib import Path

import onnxruntime as ort


def _resolve_providers() -> list[str]:
    available = ort.get_available_providers()
    pref = os.environ.get("SIRAG_OCR_DEVICE", "auto").strip().lower()
    if pref == "cpu":
        return ["CPUExecutionProvider"]
    ordered: list[str] = []
    for gpu_prov in ("CUDAExecutionProvider", "DmlExecutionProvider"):
        if gpu_prov in available:
            ordered.append(gpu_prov)
    ordered.append("CPUExecutionProvider")
    return ordered


def session(model_path: str | Path, threads: int | None = None) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.log_severity_level = 3  # errors only (some exported graphs carry harmless unused initializers)
    if threads:
        options.intra_op_num_threads = threads
    providers = _resolve_providers()
    try:
        return ort.InferenceSession(str(model_path), options, providers=providers)
    except Exception:
        return ort.InferenceSession(str(model_path), options, providers=["CPUExecutionProvider"])
