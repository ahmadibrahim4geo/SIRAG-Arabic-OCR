"""Local, offline review interface for converted books (V4/A50).

Run ``python -m sirag_ocr.review <converted_output_dir>`` and open the printed
loopback URL in a browser.  The server binds only to loopback, serves no
external resources, never edits ``pages/*.json`` or other conversion artifacts,
and stores review state/corrections separately under ``review/`` inside the
output directory:

- ``review/state.json``: page review status (``unreviewed``/``needs_review``/``approved``).
- ``review/corrections.jsonl``: append-only local corrections, each storing the
  original text and the SHA-256 of the unchanged page JSON at correction time.

Corrections are intentionally *not* fed back into the model automatically.
They can later be audited/approved by the owner as a separate training batch.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import sys
import threading
import uuid
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import pypdfium2 as pdfium

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
VALID_STATES = {"unreviewed", "needs_review", "approved"}
MAX_BODY_BYTES = 128 * 1024
MAX_TEXT_LEN = 5000
DEFAULT_THRESHOLD = 0.9

_PAGE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_PDFIUM_LOCK = threading.Lock()
_STATE_LOCK = threading.Lock()
_CORRECTION_LOCK = threading.Lock()


class ReviewError(ValueError):
    """Invalid review request or unusable output directory."""


class ReviewNotFound(ReviewError):
    """Requested output/page/artifact was not found."""


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ReviewNotFound(f"missing file: {path.name}") from exc
    except json.JSONDecodeError as exc:
        raise ReviewError(f"invalid JSON in {path.name}: {exc}") from exc


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp-{uuid.uuid4().hex}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _review_dir(out_dir: Path) -> Path:
    return out_dir / "review"


def _manifest(out_dir: Path) -> dict[str, Any]:
    if not out_dir.is_dir():
        raise ReviewNotFound(f"output directory not found: {out_dir}")
    manifest = _read_json(out_dir / "manifest.json")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("pages"), list):
        raise ReviewError("manifest.json has no pages list")
    return manifest


def _page_ids(out_dir: Path) -> list[str]:
    manifest = _manifest(out_dir)
    ids: list[str] = []
    for entry in manifest["pages"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("id"), str):
            raise ReviewError("manifest page entry has no string id")
        pid = entry["id"]
        if not _PAGE_ID_RE.match(pid):
            raise ReviewError(f"unsafe page id in manifest: {pid!r}")
        ids.append(pid)
    return ids


def _validate_page_id(out_dir: Path, page_id: str) -> str:
    if not isinstance(page_id, str) or not _PAGE_ID_RE.match(page_id):
        raise ReviewNotFound(f"unknown page: {page_id!r}")
    if page_id not in set(_page_ids(out_dir)):
        raise ReviewNotFound(f"unknown page: {page_id!r}")
    return page_id


def _page_json_path(out_dir: Path, page_id: str) -> Path:
    return out_dir / "pages" / f"{page_id}.json"


def _load_page_json(out_dir: Path, page_id: str) -> dict[str, Any]:
    _validate_page_id(out_dir, page_id)
    page = _read_json(_page_json_path(out_dir, page_id))
    if not isinstance(page, dict):
        raise ReviewError(f"page JSON is not an object: {page_id}")
    return page


def _book_texts(out_dir: Path) -> dict[str, str]:
    path = out_dir / "book.jsonl"
    texts: dict[str, str] = {}
    if not path.is_file():
        return texts
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(row, dict):
            continue
        name = row.get("name")
        if isinstance(name, str) and name:
            texts[name] = str(row.get("text", ""))
    return texts


def _layout_by_page(out_dir: Path) -> dict[str, dict[str, Any]]:
    path = out_dir / "book.layout.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}
    result: dict[str, dict[str, Any]] = {}
    if not isinstance(data, dict):
        return result
    manifest_path = out_dir / "manifest.json"
    ids = []
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        ids = [p["id"] for p in manifest.get("pages", []) if isinstance(p, dict) and isinstance(p.get("id"), str)]
    except (OSError, json.JSONDecodeError):
        pass
    for entry in data.get("pages", []) if isinstance(data.get("pages"), list) else []:
        if not isinstance(entry, dict):
            continue
        idx = entry.get("page_index")
        if isinstance(idx, int) and 1 <= idx <= len(ids):
            result[ids[idx - 1]] = entry
    return result


def _table_review_by_page(out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    manifest = _manifest(out_dir)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for entry in manifest.get("table_review", []) or []:
        if not isinstance(entry, dict):
            continue
        page = entry.get("page")
        if isinstance(page, str) and page:
            grouped.setdefault(page, []).append(entry)
    return grouped


def _load_state(out_dir: Path) -> dict[str, Any]:
    path = _review_dir(out_dir) / "state.json"
    if not path.is_file():
        return {"schema_version": 1, "pages": {}, "updated_at_utc": None}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ReviewError(f"invalid review/state.json: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("pages"), dict):
        raise ReviewError("invalid review/state.json structure")
    data.setdefault("schema_version", 1)
    data.setdefault("updated_at_utc", None)
    return data


def read_corrections(out_dir: Path) -> list[dict[str, Any]]:
    """Return locally recorded corrections in append order."""
    path = _review_dir(out_dir) / "corrections.jsonl"
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ReviewError(f"invalid review/corrections.jsonl line {lineno}: {exc}") from exc
        if not isinstance(row, dict):
            raise ReviewError(f"invalid review/corrections.jsonl line {lineno}: not an object")
        records.append(row)
    return records


def _finite_confidence(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _page_summary(
    out_dir: Path,
    page_id: str,
    index: int,
    threshold: float,
    texts: dict[str, str],
    layout_map: dict[str, dict[str, Any]],
    table_map: dict[str, list[dict[str, Any]]],
    state_pages: dict[str, Any],
) -> dict[str, Any]:
    page = _read_json(_page_json_path(out_dir, page_id))
    if not isinstance(page, dict):
        raise ReviewError(f"page JSON is not an object: {page_id}")
    lines = page.get("lines", []) if isinstance(page.get("lines"), list) else []
    confidences = [
        conf
        for line in lines
        if isinstance(line, dict)
        and (conf := _finite_confidence(line.get("confidence"))) is not None
    ]
    low_indices = [
        idx
        for idx, line in enumerate(lines)
        if isinstance(line, dict)
        and (conf := _finite_confidence(line.get("confidence"))) is not None
        and conf < threshold
    ]
    text = texts.get(page_id)
    if text is None:
        text = "".join(str(line.get("text", "")) for line in lines if isinstance(line, dict))
    non_space = len("".join(text.split()))
    layout = layout_map.get(page_id, {})
    overflow_pt = float(layout.get("overflow_pt", 0.0) or 0.0)
    layout_status = str(layout.get("status", ""))
    table_entries = table_map.get(page_id, [])
    flags: list[str] = []
    if low_indices:
        flags.append("low_confidence")
    if non_space < 20:
        flags.append("near_empty")
    if layout_status == "overflow" or overflow_pt > 0:
        flags.append("overflow")
    if table_entries:
        flags.append("table_review")
    state_entry = state_pages.get(page_id) if isinstance(state_pages.get(page_id), dict) else {}
    status = str(state_entry.get("status", "unreviewed"))
    if status not in VALID_STATES:
        status = "unreviewed"
    return {
        "id": page_id,
        "index": index,
        "lines_total": len(lines),
        "lines_low_confidence": len(low_indices),
        "low_confidence_indices": low_indices,
        "min_confidence": round(min(confidences), 4) if confidences else None,
        "avg_confidence": round(sum(confidences) / len(confidences), 4) if confidences else None,
        "non_space_chars": non_space,
        "layout_status": layout_status,
        "overflow_pt": round(overflow_pt, 2),
        "table_review_count": len(table_entries),
        "flags": flags,
        "state": status,
        "state_note": str(state_entry.get("note", "")),
        "needs_attention": bool(flags) or status == "needs_review",
    }


def list_page_summaries(out_dir: Path, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """Summarize all manifest pages with review flags and state counts."""
    if not 0.0 <= float(threshold) <= 1.0:
        raise ReviewError("threshold must be between 0 and 1")
    ids = _page_ids(out_dir)
    texts = _book_texts(out_dir)
    layout_map = _layout_by_page(out_dir)
    table_map = _table_review_by_page(out_dir)
    state = _load_state(out_dir)
    state_pages = state.get("pages", {})
    pages = [
        _page_summary(out_dir, pid, index, threshold, texts, layout_map, table_map, state_pages)
        for index, pid in enumerate(ids)
    ]
    counts = {
        "total": len(pages),
        "issues": sum(1 for p in pages if p["needs_attention"]),
        "low_confidence": sum(1 for p in pages if "low_confidence" in p["flags"]),
        "near_empty": sum(1 for p in pages if "near_empty" in p["flags"]),
        "overflow": sum(1 for p in pages if "overflow" in p["flags"]),
        "table_review": sum(1 for p in pages if "table_review" in p["flags"]),
        "approved": sum(1 for p in pages if p["state"] == "approved"),
        "needs_review": sum(1 for p in pages if p["state"] == "needs_review"),
        "unreviewed": sum(1 for p in pages if p["state"] == "unreviewed"),
    }
    return {
        "output_name": out_dir.name,
        "threshold": threshold,
        "counts": counts,
        "pages": pages,
    }


def get_page_detail(out_dir: Path, page_id: str, threshold: float = DEFAULT_THRESHOLD) -> dict[str, Any]:
    """Return page lines, review flags, table-review items, and local corrections."""
    _validate_page_id(out_dir, page_id)
    page = _load_page_json(out_dir, page_id)
    texts = _book_texts(out_dir)
    layout_map = _layout_by_page(out_dir)
    table_map = _table_review_by_page(out_dir)
    state = _load_state(out_dir)
    ids = _page_ids(out_dir)
    summary = _page_summary(
        out_dir,
        page_id,
        ids.index(page_id),
        threshold,
        texts,
        layout_map,
        table_map,
        state.get("pages", {}),
    )
    # The detail returns every line; the UI highlights low confidence using the threshold.
    lines = []
    for idx, line in enumerate(page.get("lines", []) if isinstance(page.get("lines"), list) else []):
        if not isinstance(line, dict):
            continue
        lines.append(
            {
                "index": idx,
                "text": str(line.get("text", "")),
                "role": str(line.get("role", "")),
                "source": str(line.get("source", "")),
                "confidence": _finite_confidence(line.get("confidence")),
                "box": line.get("box"),
            }
        )
    source = page.get("source") if isinstance(page.get("source"), dict) else {}
    source_pdf = source.get("pdf")
    return {
        "page": summary,
        "lines": lines,
        "table_review": table_map.get(page_id, []),
        "corrections": [row for row in read_corrections(out_dir) if row.get("page_id") == page_id],
        "state": {"status": summary["state"], "note": summary["state_note"]},
        "source_available": bool(isinstance(source_pdf, str) and Path(source_pdf).is_file()),
        "searchable_available": (out_dir / "searchable.pdf").is_file(),
    }


def set_page_state(out_dir: Path, page_id: str, status: str, note: str = "") -> dict[str, Any]:
    """Persist a page review status without touching conversion artifacts."""
    _validate_page_id(out_dir, page_id)
    if status not in VALID_STATES:
        raise ReviewError(f"invalid state: {status!r}; expected one of {sorted(VALID_STATES)}")
    if not isinstance(note, str) or len(note) > 2000:
        raise ReviewError("note must be a string up to 2000 characters")
    with _STATE_LOCK:
        state = _load_state(out_dir)
        state["pages"][page_id] = {"status": status, "note": note, "updated_at_utc": _now_utc()}
        state["updated_at_utc"] = _now_utc()
        _atomic_write_json(_review_dir(out_dir) / "state.json", state)
    return state["pages"][page_id]


def _non_negative_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ReviewError(f"{name} must be a non-negative integer")
    return value


def _table_cell_original(page: dict[str, Any], table_map: dict[str, list[dict[str, Any]]], page_id: str, asset: str, row: int, col: int) -> dict[str, Any]:
    for entry in table_map.get(page_id, []):
        if entry.get("asset") == asset and entry.get("row") == row and entry.get("col") == col:
            return {
                "original_text": str(entry.get("text", "")),
                "flags": list(entry.get("flags", []) or []),
                "table_source": str(entry.get("table_source", "")),
            }
    for asset_entry in page.get("assets", []) if isinstance(page.get("assets"), list) else []:
        if not isinstance(asset_entry, dict) or asset_entry.get("file") != asset:
            continue
        grid = asset_entry.get("table_grid") if isinstance(asset_entry.get("table_grid"), dict) else {}
        grid_cells = grid.get("cells")
        if isinstance(grid_cells, list):
            for cell in grid_cells:
                if isinstance(cell, dict) and cell.get("row") == row and cell.get("col") == col:
                    return {
                        "original_text": str(cell.get("text", "")),
                        "flags": [],
                        "table_source": str(grid.get("source", asset_entry.get("table_source", ""))),
                    }
        cells = asset_entry.get("cells")
        if isinstance(cells, list) and 0 <= row < len(cells) and isinstance(cells[row], list) and 0 <= col < len(cells[row]):
            return {
                "original_text": str(cells[row][col]),
                "flags": [],
                "table_source": str(asset_entry.get("table_source", "")),
            }
    return {"original_text": "", "flags": [], "table_source": ""}


def add_correction(out_dir: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """Append a local correction; original page JSON/output files are never modified."""
    if not isinstance(payload, dict):
        raise ReviewError("correction body must be a JSON object")
    kind = payload.get("kind", "line")
    if kind not in {"line", "table_cell"}:
        raise ReviewError("kind must be 'line' or 'table_cell'")
    page_id = payload.get("page_id")
    if not isinstance(page_id, str):
        raise ReviewError("page_id is required")
    _validate_page_id(out_dir, page_id)
    corrected_text = payload.get("corrected_text")
    if not isinstance(corrected_text, str):
        raise ReviewError("corrected_text must be a string")
    if len(corrected_text) > MAX_TEXT_LEN:
        raise ReviewError(f"corrected_text exceeds {MAX_TEXT_LEN} characters")
    note = payload.get("note", "")
    if not isinstance(note, str) or len(note) > 2000:
        raise ReviewError("note must be a string up to 2000 characters")

    page_path = _page_json_path(out_dir, page_id)
    page = _load_page_json(out_dir, page_id)
    page_sha = _sha256_file(page_path)
    record: dict[str, Any] = {
        "schema_version": 1,
        "id": uuid.uuid4().hex,
        "created_at_utc": _now_utc(),
        "kind": kind,
        "page_id": page_id,
        "corrected_text": corrected_text,
        "note": note,
        "page_json_sha256": page_sha,
    }
    if kind == "line":
        line_index = _non_negative_int(payload.get("line_index"), "line_index")
        lines = page.get("lines", []) if isinstance(page.get("lines"), list) else []
        if line_index >= len(lines) or not isinstance(lines[line_index], dict):
            raise ReviewError(f"line_index {line_index} out of range for {page_id}")
        line = lines[line_index]
        record.update(
            {
                "line_index": line_index,
                "role": str(line.get("role", "")),
                "source": str(line.get("source", "")),
                "confidence": _finite_confidence(line.get("confidence")),
                "original_text": str(line.get("text", "")),
            }
        )
    else:
        asset = payload.get("asset")
        if not isinstance(asset, str) or not asset or len(asset) > 200:
            raise ReviewError("asset must be a non-empty string up to 200 characters")
        row = _non_negative_int(payload.get("row"), "row")
        col = _non_negative_int(payload.get("col"), "col")
        cell = _table_cell_original(page, _table_review_by_page(out_dir), page_id, asset, row, col)
        record.update(
            {
                "asset": asset,
                "row": row,
                "col": col,
                "original_text": cell["original_text"],
                "flags": cell["flags"],
                "table_source": cell["table_source"],
            }
        )
    with _CORRECTION_LOCK:
        review_dir = _review_dir(out_dir)
        review_dir.mkdir(parents=True, exist_ok=True)
        with (review_dir / "corrections.jsonl").open("a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def render_page_png(out_dir: Path, page_id: str, source: str, scale: float = 1.4) -> bytes:
    """Render source PDF page or converted searchable.pdf page as PNG bytes."""
    _validate_page_id(out_dir, page_id)
    if source not in {"source", "output"}:
        raise ReviewError("source must be 'source' or 'output'")
    if not (0.2 <= float(scale) <= 4.0):
        raise ReviewError("scale must be between 0.2 and 4.0")
    if source == "output":
        pdf_path = out_dir / "searchable.pdf"
        index = _page_ids(out_dir).index(page_id)
        if not pdf_path.is_file():
            raise ReviewNotFound("searchable.pdf not found")
    else:
        page = _load_page_json(out_dir, page_id)
        src = page.get("source") if isinstance(page.get("source"), dict) else {}
        raw_pdf = src.get("pdf")
        index = src.get("index")
        if not isinstance(raw_pdf, str) or not raw_pdf:
            raise ReviewNotFound("source PDF path not recorded for this page")
        pdf_path = Path(raw_pdf)
        if not isinstance(index, int) or index < 0:
            raise ReviewNotFound("source page index not recorded for this page")
        if not pdf_path.is_file():
            raise ReviewNotFound("source PDF file is not available on disk")
    try:
        with _PDFIUM_LOCK:
            doc = pdfium.PdfDocument(str(pdf_path))
            try:
                if index >= len(doc):
                    raise ReviewNotFound("page index out of range in PDF")
                image = doc[index].render(scale=float(scale)).to_pil()
            finally:
                doc.close()
    except ReviewError:
        raise
    except Exception as exc:  # noqa: BLE001 - surface renderer failures as review errors
        raise ReviewError(f"could not render page: {exc}") from exc
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def _error_payload(exc: Exception) -> dict[str, str]:
    return {"error": str(exc)}


class _ReviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address: tuple[str, int], out_dir: Path, threshold: float):
        super().__init__(server_address, ReviewRequestHandler)
        self.out_dir = out_dir
        self.threshold = threshold


class ReviewRequestHandler(BaseHTTPRequestHandler):
    server_version = "SiragReview/1.0"

    @property
    def review_server(self) -> _ReviewServer:
        return self.server  # type: ignore[return-value]

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        return

    def _send_bytes(self, status: int, content_type: str, data: bytes, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        if extra_headers:
            for key, value in extra_headers.items():
                self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, status: int, payload: Any) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", data)

    def _read_json_body(self) -> dict[str, Any]:
        raw_len = self.headers.get("Content-Length")
        try:
            length = int(raw_len) if raw_len is not None else -1
        except ValueError as exc:
            raise ReviewError("invalid Content-Length") from exc
        if length < 0:
            raise ReviewError("Content-Length is required")
        if length > MAX_BODY_BYTES:
            raise ReviewError("request body is too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ReviewError("request body must be valid JSON") from exc
        if not isinstance(data, dict):
            raise ReviewError("request body must be a JSON object")
        return data

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path == "/":
                html_doc = _index_html().encode("utf-8")
                self._send_bytes(
                    HTTPStatus.OK,
                    "text/html; charset=utf-8",
                    html_doc,
                    {
                        "Content-Security-Policy": (
                            "default-src 'self'; img-src 'self' data:; style-src 'unsafe-inline'; "
                            "script-src 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'"
                        )
                    },
                )
                return
            if path == "/api/pages":
                params = parse_qs(parsed.query)
                threshold = self.review_server.threshold
                if "threshold" in params and params["threshold"]:
                    try:
                        threshold = float(params["threshold"][0])
                    except ValueError as exc:
                        raise ReviewError("threshold must be numeric") from exc
                self._send_json(HTTPStatus.OK, list_page_summaries(self.review_server.out_dir, threshold))
                return
            if path == "/api/corrections":
                self._send_json(HTTPStatus.OK, {"corrections": read_corrections(self.review_server.out_dir)})
                return
            if path.startswith("/api/page/"):
                page_id = path[len("/api/page/") :]
                detail = get_page_detail(self.review_server.out_dir, page_id, self.review_server.threshold)
                self._send_json(HTTPStatus.OK, detail)
                return
            img_match = re.match(r"^/img/(source|output)/([^/]+)\.png$", path)
            if img_match:
                source, page_id = img_match.groups()
                params = parse_qs(parsed.query)
                try:
                    render_scale = float(params.get("scale", ["1.4"])[0])
                except ValueError as exc:
                    raise ReviewError("scale must be numeric") from exc
                png = render_page_png(self.review_server.out_dir, page_id, source, render_scale)
                self._send_bytes(HTTPStatus.OK, "image/png", png)
                return
            raise ReviewNotFound("route not found")
        except ReviewNotFound as exc:
            self._send_json(HTTPStatus.NOT_FOUND, _error_payload(exc))
        except ReviewError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, _error_payload(exc))
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, _error_payload(exc))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/state/"):
                page_id = path[len("/api/state/") :]
                body = self._read_json_body()
                state = set_page_state(
                    self.review_server.out_dir,
                    page_id,
                    str(body.get("status", "")),
                    str(body.get("note", "")),
                )
                self._send_json(HTTPStatus.OK, {"ok": True, "page_id": page_id, "state": state})
                return
            if path == "/api/correction":
                body = self._read_json_body()
                record = add_correction(self.review_server.out_dir, body)
                self._send_json(HTTPStatus.CREATED, {"ok": True, "correction": record})
                return
            raise ReviewNotFound("route not found")
        except ReviewNotFound as exc:
            self._send_json(HTTPStatus.NOT_FOUND, _error_payload(exc))
        except ReviewError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, _error_payload(exc))
        except Exception as exc:  # noqa: BLE001
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, _error_payload(exc))


def make_server(
    out_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 0,
    threshold: float = DEFAULT_THRESHOLD,
) -> _ReviewServer:
    """Create a loopback-only review server for a converted output directory."""
    out_path = Path(out_dir)
    if host not in LOOPBACK_HOSTS:
        raise ReviewError(f"refusing non-loopback host {host!r}; allowed: {sorted(LOOPBACK_HOSTS)}")
    if not 0.0 <= float(threshold) <= 1.0:
        raise ReviewError("threshold must be between 0 and 1")
    _page_ids(out_path)  # validate manifest early
    if not 0 <= int(port) <= 65535:
        raise ReviewError("port must be between 0 and 65535")
    try:
        return _ReviewServer((host, int(port)), out_path, float(threshold))
    except OSError as exc:
        raise ReviewError(f"cannot bind {host}:{port}: {exc}") from exc


def serve(
    out_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8765,
    threshold: float = DEFAULT_THRESHOLD,
    open_browser: bool = True,
) -> int:
    server = make_server(out_dir, host, port, threshold)
    actual_host, actual_port = server.server_address[:2]
    url = f"http://{actual_host}:{actual_port}/"
    print(
        f"Local review UI (offline, loopback only): {url}\n"
        f"Output: {Path(out_dir).resolve()}\n"
        "No data leaves this machine. Press Ctrl+C to stop.",
        flush=True,
    )
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m sirag_ocr.review",
        description="Local offline review UI for a converted SIRAG OCR output folder (A50).",
    )
    parser.add_argument("output_dir", type=Path, help="converted book output folder containing manifest.json and pages/")
    parser.add_argument("--host", default="127.0.0.1", help="loopback host only (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="local TCP port (default: 8765)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="low-confidence threshold (default: 0.9)")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser automatically")
    args = parser.parse_args(argv)
    try:
        return serve(args.output_dir, args.host, args.port, args.threshold, open_browser=not args.no_browser)
    except ReviewError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _index_html() -> str:
    return _INDEX_HTML


_INDEX_HTML = """<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>مراجعة محلية — SIRAG OCR</title>
<style>
:root { color-scheme: light dark; --bg:#0f172a; --panel:#172033; --line:#2b3852; --text:#e8eefc; --muted:#9fb0cc; --accent:#4f9cf9; --warn:#f5b942; --bad:#f06a6a; --ok:#43c98b; }
* { box-sizing: border-box; }
body { margin:0; font-family: "Segoe UI", Tahoma, Arial, sans-serif; background:#f4f6fb; color:#162033; }
header { padding:16px 22px; background:#10213f; color:#fff; }
header h1 { margin:0 0 6px; font-size:20px; }
header p { margin:0 0 10px; color:#c8d6ef; font-size:13px; }
.badge { display:inline-block; background:#1f6f4a; color:#d8ffe9; border-radius:999px; padding:2px 10px; font-size:12px; vertical-align:middle; }
.stats { display:flex; flex-wrap:wrap; gap:8px; font-size:12px; }
.stats span { background:#1a3158; border:1px solid #315283; border-radius:999px; padding:3px 10px; }
main { display:grid; grid-template-columns: 310px 1fr; min-height: calc(100vh - 112px); }
aside { border-left:1px solid #d8deea; background:#fff; padding:12px; display:flex; flex-direction:column; gap:10px; max-height: calc(100vh - 112px); position:sticky; top:0; }
.filters { display:flex; flex-direction:column; gap:6px; }
input, select, textarea, button { font:inherit; }
input, select, textarea { padding:7px 9px; border:1px solid #b9c4d8; border-radius:7px; background:#fff; color:#162033; }
.list { overflow:auto; display:flex; flex-direction:column; gap:4px; padding-left:2px; }
.page-btn { text-align:right; border:1px solid #d8deea; background:#fff; border-radius:7px; padding:7px 9px; cursor:pointer; display:flex; justify-content:space-between; gap:8px; align-items:center; }
.page-btn:hover { border-color:#6d9ee8; }
.page-btn.active { outline:2px solid #2f6fd6; background:#eef5ff; }
.page-btn .flags { color:#8b5a00; font-size:11px; }
.page-btn .status-approved { color:#1f7a4f; font-size:11px; }
.page-btn .status-needs { color:#b02a2a; font-size:11px; }
#workspace { padding:18px 22px; }
.empty { color:#6b7890; padding:40px 10px; text-align:center; }
.page-head { display:flex; justify-content:space-between; gap:12px; align-items:flex-start; flex-wrap:wrap; margin-bottom:12px; }
.page-head h2 { margin:0 0 6px; }
.actions { display:flex; gap:6px; flex-wrap:wrap; }
button { border:1px solid #2f6fd6; background:#2f6fd6; color:#fff; border-radius:7px; padding:7px 12px; cursor:pointer; }
button.secondary { background:#fff; color:#1c3f77; }
button.small { padding:4px 9px; font-size:12px; }
button:hover { filter:brightness(1.05); }
.flag { display:inline-block; border-radius:999px; padding:2px 9px; font-size:12px; margin-left:5px; background:#fff2d6; color:#7a4c00; border:1px solid #e6c06a; }
.flag.ok { background:#e6f8ee; color:#17633f; border-color:#8fd1ad; }
.preview-grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:10px 0 16px; }
figure { margin:0; background:#fff; border:1px solid #d8deea; border-radius:9px; padding:8px; }
figcaption { font-weight:600; font-size:13px; margin-bottom:6px; color:#39475f; }
figure img { width:100%; height:auto; max-height:75vh; object-fit:contain; background:#f7f8fb; border:1px solid #eef1f6; border-radius:4px; }
.warn { color:#a44200; background:#fff3e0; border:1px solid #f0c28d; border-radius:7px; padding:8px 10px; margin:8px 0; display:none; }
.panel { background:#fff; border:1px solid #d8deea; border-radius:9px; padding:12px; margin-top:14px; }
.panel h3 { margin:0 0 6px; }
.hint { color:#65738b; font-size:12px; margin:0 0 10px; }
.line-card, .cell-card { border:1px solid #e1e6f0; border-radius:8px; padding:8px; margin-top:8px; }
.line-card.low { border-color:#f0b25e; background:#fffaf0; }
.line-meta { display:flex; flex-wrap:wrap; gap:8px; align-items:center; font-size:12px; color:#5b6981; margin-bottom:4px; }
.orig { font-size:12px; color:#6b7890; margin:4px 0; white-space:pre-wrap; }
textarea { width:100%; min-height:52px; resize:vertical; }
.row-actions { display:flex; gap:8px; align-items:center; margin-top:5px; }
.saved { font-size:12px; color:#17633f; }
.error { color:#b02a2a; }
@media (max-width: 900px) { main { grid-template-columns:1fr; } aside { position:static; max-height:280px; border-left:0; border-bottom:1px solid #d8deea; } .preview-grid { grid-template-columns:1fr; } }
</style>
</head>
<body>
<header>
  <h1>مراجعة محلية لمخرجات التحويل <span class="badge">أوفلاين</span></h1>
  <p>لا تُرسل أي بيانات خارج هذا الجهاز. المصدر والناتج يُعرضان جنبًا لجنب، والتصحيحات تُحفظ في <code>review/corrections.jsonl</code> دون تعديل ملفات الصفحات الأصلية.</p>
  <div id="stats" class="stats"></div>
</header>
<main>
  <aside>
    <div class="filters">
      <input id="search" placeholder="بحث بمعرّف الصفحة (مثال p0001)" autocomplete="off">
      <select id="filter">
        <option value="issues">تحتاج مراجعة (ثقة منخفضة/فارغة/تجاوز/جداول)</option>
        <option value="all">كل الصفحات</option>
        <option value="low_confidence">ثقة منخفضة</option>
        <option value="near_empty">شبه فارغة</option>
        <option value="overflow">تجاوز تخطيط</option>
        <option value="table_review">جداول تحتاج مراجعة</option>
        <option value="needs_review">معلّمة "تحتاج مراجعة"</option>
        <option value="approved">معتمدة</option>
        <option value="unreviewed">غير مراجعة</option>
      </select>
    </div>
    <div id="pageList" class="list"></div>
  </aside>
  <section id="workspace">
    <div id="empty" class="empty">جارٍ تحميل الصفحات…</div>
    <div id="message" class="empty" hidden></div>
    <div id="pageView" hidden>
      <div class="page-head">
        <div>
          <h2 id="pageTitle"></h2>
          <div id="pageFlags"></div>
        </div>
        <div class="actions">
          <button onclick="setPageState('approved')">اعتماد الصفحة</button>
          <button class="secondary" onclick="setPageState('needs_review')">تحتاج مراجعة</button>
          <button class="secondary" onclick="setPageState('unreviewed')">إلغاء الحالة</button>
        </div>
      </div>
      <div class="preview-grid">
        <figure><figcaption>المصدر (PDF)</figcaption><img id="srcImg" alt="صفحة المصدر"></figure>
        <figure><figcaption>الناتج (searchable.pdf)</figcaption><img id="outImg" alt="صفحة الناتج"></figure>
      </div>
      <div id="imgErrors" class="warn"></div>
      <section class="panel" id="tablePanel" hidden>
        <h3>خلايا جداول تحتاج مراجعة</h3>
        <p class="hint">تُحفظ التصحيحات محليًا فقط مع الاحتفاظ بالنص الأصلي.</p>
        <div id="tableItems"></div>
      </section>
      <section class="panel">
        <h3>سطور الصفحة وتصحيحها</h3>
        <p class="hint">الحفظ يضيف سجلًا في <code>review/corrections.jsonl</code> ويترك ملف الصفحة الأصلي دون تغيير.</p>
        <div id="lines"></div>
      </section>
    </div>
  </section>
</main>
<script>
let pages = [];
let counts = {};
let threshold = 0.9;
let current = null;
let detail = null;

const $ = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (ch) => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[ch]));

async function api(url, options) {
  const response = await fetch(url, options);
  let data = null;
  try { data = await response.json(); } catch (_) { data = {error: 'استجابة غير صالحة'}; }
  if (!response.ok) throw new Error(data.error || ('HTTP ' + response.status));
  return data;
}

function showMessage(text) {
  $('empty').hidden = true;
  $('pageView').hidden = true;
  $('message').hidden = false;
  $('message').textContent = text;
}

function renderStats() {
  const labels = [
    ['total', 'الإجمالي'], ['issues', 'تحتاج مراجعة'], ['low_confidence', 'ثقة منخفضة'],
    ['near_empty', 'شبه فارغة'], ['overflow', 'تجاوز تخطيط'], ['table_review', 'جداول'],
    ['approved', 'معتمدة'], ['needs_review', 'معلّمة للمراجعة'], ['unreviewed', 'غير مراجعة']
  ];
  $('stats').innerHTML = labels.map(([key, label]) => `<span>${esc(label)}: ${esc(counts[key] ?? 0)}</span>`).join('');
}

function flagLabel(flag) {
  return ({low_confidence:'ثقة منخفضة', near_empty:'شبه فارغة', overflow:'تجاوز تخطيط', table_review:'جداول'})[flag] || flag;
}

function matchesFilter(page, filter) {
  if (filter === 'all') return true;
  if (filter === 'issues') return page.needs_attention;
  if (filter === 'needs_review') return page.state === 'needs_review';
  if (filter === 'approved') return page.state === 'approved';
  if (filter === 'unreviewed') return page.state === 'unreviewed';
  return (page.flags || []).includes(filter);
}

function renderList() {
  const filter = $('filter').value;
  const query = $('search').value.trim().toLowerCase();
  const visible = pages.filter((p) => matchesFilter(p, filter) && (!query || p.id.toLowerCase().includes(query)));
  if (!visible.length) {
    $('pageList').innerHTML = '<div class="empty">لا توجد صفحات مطابقة.</div>';
    return;
  }
  $('pageList').innerHTML = visible.map((p) => {
    const flagText = p.flags.length ? p.flags.map(flagLabel).join('، ') : 'سليمة آليًا';
    const statusText = p.state === 'approved' ? '<span class="status-approved">معتمدة</span>' : (p.state === 'needs_review' ? '<span class="status-needs">تحتاج مراجعة</span>' : '');
    return `<button class="page-btn ${p.id === current ? 'active' : ''}" onclick="selectPage('${esc(p.id)}')">
      <span><strong>${esc(p.id)}</strong><br><span class="flags">${esc(flagText)}</span></span>
      <span>${statusText}<br><span class="flags">${esc(p.lines_total)} سطر</span></span>
    </button>`;
  }).join('');
}

async function loadPages(keepCurrent) {
  const data = await api('/api/pages');
  pages = data.pages;
  counts = data.counts;
  threshold = data.threshold;
  renderStats();
  renderList();
  if (keepCurrent && current) await selectPage(current, true);
}

function latestCorrection(kind, predicate) {
  if (!detail) return null;
  const matches = (detail.corrections || []).filter((c) => c.kind === kind && predicate(c));
  return matches.length ? matches[matches.length - 1] : null;
}

function renderFlags(page) {
  const flags = page.flags.map((f) => `<span class="flag">${esc(flagLabel(f))}</span>`).join('');
  const status = page.state === 'approved' ? '<span class="flag ok">معتمدة</span>' :
    (page.state === 'needs_review' ? '<span class="flag">تحتاج مراجعة</span>' : '<span class="flag ok">غير مراجعة</span>');
  $('pageFlags').innerHTML = flags + status +
    `<span class="flag ok">أسطر: ${esc(page.lines_total)}</span>` +
    (page.min_confidence !== null ? `<span class="flag">أدنى ثقة: ${esc(page.min_confidence)}</span>` : '');
}

function renderDetail() {
  if (!detail) return;
  const p = detail.page;
  $('empty').hidden = true;
  $('message').hidden = true;
  $('pageView').hidden = false;
  $('pageTitle').textContent = `${p.id} — صفحة ${p.index + 1}`;
  renderFlags(p);
  const qs = `?t=${Date.now()}`;
  $('imgErrors').style.display = 'none';
  $('imgErrors').textContent = '';
  const imgProblems = [];
  const srcImg = $('srcImg');
  const outImg = $('outImg');
  srcImg.onerror = () => { imgProblems.push('تعذر عرض صورة المصدر (قد يكون ملف PDF المصدر غير متاح على القرص).'); renderImgErrors(imgProblems); };
  outImg.onerror = () => { imgProblems.push('تعذر عرض صورة الناتج (searchable.pdf).'); renderImgErrors(imgProblems); };
  srcImg.src = `/img/source/${encodeURIComponent(p.id)}.png${qs}`;
  outImg.src = `/img/output/${encodeURIComponent(p.id)}.png${qs}`;

  const tableItems = detail.table_review || [];
  $('tablePanel').hidden = tableItems.length === 0;
  $('tableItems').innerHTML = tableItems.map((item, idx) => {
    const corr = latestCorrection('table_cell', (c) => c.asset === item.asset && c.row === item.row && c.col === item.col);
    const value = corr ? corr.corrected_text : (item.text || '');
    const meta = `صف ${item.row}، عمود ${item.col} — ${item.asset || ''} — ${(item.flags || []).join('، ')}`;
    return `<div class="cell-card">
      <div class="line-meta"><strong>خلية ${idx + 1}</strong><span>${esc(meta)}</span></div>
      ${corr ? `<div class="orig">النص الأصلي المحفوظ: ${esc(corr.original_text)}</div>` : ''}
      <textarea id="cell-${idx}" dir="auto">${esc(value)}</textarea>
      <div class="row-actions">
        <button class="small" onclick="saveCell(${idx})">حفظ تصحيح الخلية</button>
        <span class="saved" id="cellSaved-${idx}">${corr ? 'محفوظ محليًا' : ''}</span>
      </div>
    </div>`;
  }).join('');

  $('lines').innerHTML = (detail.lines || []).map((line) => {
    const corr = latestCorrection('line', (c) => c.line_index === line.index);
    const value = corr ? corr.corrected_text : line.text;
    const low = line.confidence !== null && line.confidence < threshold;
    const conf = line.confidence === null ? '—' : line.confidence.toFixed(3);
    const meta = `#${line.index + 1} — ${line.role || '—'} — ${line.source || '—'} — ثقة ${conf}`;
    return `<div class="line-card ${low ? 'low' : ''}">
      <div class="line-meta"><strong>سطر</strong><span>${esc(meta)}</span></div>
      ${corr ? `<div class="orig">النص الأصلي المحفوظ: ${esc(corr.original_text)}</div>` : `<div class="orig">النص الأصلي: ${esc(line.text)}</div>`}
      <textarea id="line-${line.index}" dir="auto">${esc(value)}</textarea>
      <div class="row-actions">
        <button class="small" onclick="saveLine(${line.index})">حفظ التصحيح المحلي</button>
        <span class="saved" id="lineSaved-${line.index}">${corr ? 'محفوظ محليًا' : ''}</span>
      </div>
    </div>`;
  }).join('') || '<div class="empty">لا توجد سطور مستخرجة في هذه الصفحة.</div>';
}

function renderImgErrors(problems) {
  if (!problems.length) return;
  $('imgErrors').style.display = 'block';
  $('imgErrors').textContent = problems.join(' ');
}

async function selectPage(pageId, keepCurrent) {
  if (!keepCurrent) current = pageId;
  renderList();
  try {
    detail = await api('/api/page/' + encodeURIComponent(pageId));
    renderDetail();
  } catch (error) {
    showMessage('تعذر تحميل الصفحة: ' + error.message);
  }
}

async function setPageState(status) {
  if (!current) return;
  try {
    await api('/api/state/' + encodeURIComponent(current), {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({status: status})
    });
    detail = await api('/api/page/' + encodeURIComponent(current));
    await loadPages(true);
  } catch (error) {
    alert('تعذر حفظ الحالة: ' + error.message);
  }
}

async function saveLine(lineIndex) {
  if (!current) return;
  const textarea = $('line-' + lineIndex);
  try {
    await api('/api/correction', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({kind: 'line', page_id: current, line_index: lineIndex, corrected_text: textarea.value})
    });
    $('lineSaved-' + lineIndex).textContent = 'تم الحفظ محليًا';
    detail = await api('/api/page/' + encodeURIComponent(current));
  } catch (error) {
    alert('تعذر حفظ التصحيح: ' + error.message);
  }
}

async function saveCell(cellIndex) {
  if (!current) return;
  const item = (detail.table_review || [])[cellIndex];
  if (!item) return;
  const textarea = $('cell-' + cellIndex);
  try {
    await api('/api/correction', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({kind: 'table_cell', page_id: current, asset: item.asset, row: item.row, col: item.col, corrected_text: textarea.value})
    });
    $('cellSaved-' + cellIndex).textContent = 'تم الحفظ محليًا';
    detail = await api('/api/page/' + encodeURIComponent(current));
  } catch (error) {
    alert('تعذر حفظ تصحيح الخلية: ' + error.message);
  }
}

$('filter').addEventListener('change', renderList);
$('search').addEventListener('input', renderList);
loadPages(false).catch((error) => showMessage('تعذر تحميل قائمة الصفحات: ' + error.message));
</script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
