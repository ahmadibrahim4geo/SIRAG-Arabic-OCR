"""Automatic hardware detection (CPU cores, RAM, and ONNX accelerators) for SIRAG Arabic OCR.

Eliminates manual guesswork about CPU core counts by computing safe, memory-aware
parallel worker counts tailored to the user's machine.
"""

from __future__ import annotations

import os
import platform
import sys
from dataclasses import dataclass
from pathlib import Path

_PER_WORKER_RAM_GB = 1.4
_RESERVE_RAM_GB = 2.0
_HARD_MAX_WORKERS = 8


@dataclass(frozen=True)
class HardwareProfile:
    cpu_logical_cores: int
    cpu_name: str
    total_ram_gb: float | None
    available_ram_gb: float | None
    onnx_providers: tuple[str, ...]
    gpu_provider: str | None
    recommended_workers: int
    max_safe_workers: int

    @property
    def accelerator_label_ar(self) -> str:
        if self.gpu_provider == "CUDAExecutionProvider":
            return "بطاقة الرسوميات (GPU • CUDA)"
        if self.gpu_provider == "DmlExecutionProvider":
            return "بطاقة الرسوميات (GPU • DirectML)"
        return "المعالج المركزي (CPU • ONNX)"

    def resolve_workers(self, perf_mode: str, custom_workers: int | None = None) -> int:
        mode = (perf_mode or "auto").strip().lower()
        if mode == "eco":
            return max(1, min(2, self.max_safe_workers))
        if mode == "max":
            return max(1, self.max_safe_workers)
        if mode == "custom" and custom_workers is not None:
            return max(1, min(self.max_safe_workers, int(custom_workers)))
        return max(1, self.recommended_workers)

    def summary_ar(self) -> str:
        parts = [f"المعالج: {self.cpu_name} ({self.cpu_logical_cores} نواة)"]
        if self.available_ram_gb is not None and self.total_ram_gb is not None:
            parts.append(f"الذاكرة المتاحة: {self.available_ram_gb:.1f} من {self.total_ram_gb:.0f} GB")
        elif self.available_ram_gb is not None:
            parts.append(f"الذاكرة المتاحة: {self.available_ram_gb:.1f} GB")
        parts.append(f"المحرك: {self.accelerator_label_ar}")
        return "\u200f" + " • ".join(parts)


def _detect_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                cleaned = " ".join(str(val).split())
                if cleaned:
                    return cleaned
        except Exception:
            pass
    proc = " ".join((platform.processor() or "").split())
    if proc and not proc.lower().startswith("intel64 family"):
        return proc
    return "معالج x64"


def _detect_ram_gb() -> tuple[float | None, float | None]:
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            st = _MemStatus()
            st.dwLength = ctypes.sizeof(_MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
                total = st.ullTotalPhys / (1024**3)
                avail = st.ullAvailPhys / (1024**3)
                return round(total, 1), round(avail, 1)
        except Exception:
            return None, None
    else:
        try:
            total_kb: int | None = None
            avail_kb: int | None = None
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemTotal:"):
                    total_kb = int(line.split()[1])
                elif line.startswith("MemAvailable:"):
                    avail_kb = int(line.split()[1])
            return (
                round(total_kb / (1024**2), 1) if total_kb is not None else None,
                round(avail_kb / (1024**2), 1) if avail_kb is not None else None,
            )
        except Exception:
            return None, None
    return None, None


def _detect_onnx_providers() -> tuple[str, ...]:
    try:
        import onnxruntime as ort

        return tuple(ort.get_available_providers())
    except Exception:
        return ("CPUExecutionProvider",)


def compute_worker_limits(
    cpu_cores: int,
    available_ram_gb: float | None,
    *,
    has_gpu: bool = False,
) -> tuple[int, int]:
    """Return ``(recommended_workers, max_safe_workers)`` for the detected hardware."""
    cores = max(1, int(cpu_cores))
    cpu_cap = min(_HARD_MAX_WORKERS, cores)
    if available_ram_gb is not None:
        ram_cap = max(1, int((max(0.0, available_ram_gb - _RESERVE_RAM_GB)) // _PER_WORKER_RAM_GB))
    else:
        ram_cap = min(4, cpu_cap)

    max_safe = max(1, min(cpu_cap, ram_cap))
    if has_gpu:
        # GPU execution shares VRAM across workers, so keep parallel processes conservative by default.
        recommended = max(1, min(2, max_safe))
    else:
        # Balanced default: leave headroom for Windows UI & other user apps.
        target = max(1, min(4, cores // 2))
        recommended = max(1, min(target, max_safe))
    return recommended, max_safe


def detect_hardware() -> HardwareProfile:
    cores = max(1, os.cpu_count() or 2)
    cpu_name = _detect_cpu_name()
    total_ram, avail_ram = _detect_ram_gb()
    providers = _detect_onnx_providers()
    gpu_provider: str | None = None
    for cand in ("CUDAExecutionProvider", "DmlExecutionProvider"):
        if cand in providers:
            gpu_provider = cand
            break
    recommended, max_safe = compute_worker_limits(cores, avail_ram, has_gpu=gpu_provider is not None)
    return HardwareProfile(
        cpu_logical_cores=cores,
        cpu_name=cpu_name,
        total_ram_gb=total_ram,
        available_ram_gb=avail_ram,
        onnx_providers=providers,
        gpu_provider=gpu_provider,
        recommended_workers=recommended,
        max_safe_workers=max_safe,
    )
