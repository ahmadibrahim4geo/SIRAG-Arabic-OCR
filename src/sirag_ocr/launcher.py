"""Unified entrypoint for the portable SiragOCR Windows executable.

- Calls ``multiprocessing.freeze_support()`` first so ``--workers > 1`` works cleanly
  inside PyInstaller builds without re-launching the GUI.
- Double-clicking (no CLI flags) launches the Arabic RTL desktop GUI.
- Passing ``--cli`` or standard CLI flags runs the headless ``sirag_ocr.cli`` entrypoint.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import sys
from pathlib import Path

_CLI_FLAGS = frozenset(
    {
        "--cli",
        "-h",
        "--help",
        "-V",
        "-o",
        "--out",
        "--pages",
        "--page",
        "--title",
        "--version",
        "--model",
        "--layout-model",
        "--model-dir",
        "--workers",
        "--page-breaks",
        "--page-separator",
        "--preserve-layout",
        "--compress-images",
        "--force-searchable-pdf",
        "--hybrid-digital",
        "--diacritics",
        "--no-crop",
        "--no-split",
        "--tta",
        "--no-english",
    }
)


def _close_splash() -> None:
    try:
        import pyi_splash  # type: ignore[import-not-found]

        if pyi_splash.is_alive():
            pyi_splash.close()
    except Exception:
        pass


def _ensure_utf8_streams() -> None:
    """Attach to parent console on Windows if stdout/stderr are missing in windowed CLI mode."""
    if sys.platform == "win32" and (sys.stdout is None or sys.stderr is None):
        try:
            import ctypes

            kernel32 = ctypes.windll.kernel32
            if kernel32.AttachConsole(-1):
                if sys.stdout is None:
                    # The attached console stream intentionally lives for the whole process lifetime.
                    sys.stdout = open(  # noqa: SIM115
                        "CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1
                    )
                if sys.stderr is None:
                    sys.stderr = open(  # noqa: SIM115
                        "CONOUT$", "w", encoding="utf-8", errors="replace", buffering=1
                    )
        except Exception:
            pass
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            with contextlib.suppress(Exception):
                stream.reconfigure(encoding="utf-8", errors="replace")


def _is_cli_invocation(argv: list[str]) -> bool:
    for token in argv:
        if token in _CLI_FLAGS:
            return True
        if token.startswith("--") and "=" in token and token.split("=", 1)[0] in _CLI_FLAGS:
            return True
    return False


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)

    # Keep bundled HuggingFace / offline environment predictable inside frozen builds.
    if getattr(sys, "frozen", False):
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    if _is_cli_invocation(args):
        _close_splash()
        _ensure_utf8_streams()
        cleaned = [a for a in args if a != "--cli"]
        from sirag_ocr.cli import main as cli_main

        return int(cli_main(cleaned))

    initial_files = [str(Path(p)) for p in args if Path(p).exists()]
    from sirag_ocr.gui import run_gui

    return int(run_gui(initial_files=initial_files))


if __name__ == "__main__":
    raise SystemExit(main())
