from __future__ import annotations

import hashlib
import json
import shutil
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pikepdf
import pytest

from sirag_ocr.review import (
    ReviewError,
    ReviewNotFound,
    add_correction,
    get_page_detail,
    list_page_summaries,
    make_server,
    read_corrections,
    render_page_png,
    set_page_state,
)


def _write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _make_output(tmp_path: Path) -> tuple[Path, Path]:
    out = tmp_path / "converted_book"
    (out / "pages").mkdir(parents=True)
    source_pdf = tmp_path / "source.pdf"
    with pikepdf.Pdf.new() as pdf:
        pdf.add_blank_page(page_size=(300, 400))
        pdf.add_blank_page(page_size=(320, 440))
        pdf.save(source_pdf)
    shutil.copyfile(source_pdf, out / "searchable.pdf")

    page1 = {
        "schema_version": 2,
        "name": "p0001",
        "width": 600,
        "height": 800,
        "lines": [
            {"text": "نص عالي الثقة", "role": "body", "source": "ocr", "confidence": 0.99},
            {"text": "نص منخفض الثقة", "role": "body", "source": "ocr", "confidence": 0.4},
            {"text": "DIGITAL TEXT", "role": "body", "source": "digital"},
        ],
        "order": [0, 1, 2],
        "pairs": [],
        "assets": [],
        "entries": [],
        "rotation": 0,
        "source_name": "s1",
        "image_path": None,
        "source": {"pdf": str(source_pdf), "index": 0, "sha256": "abc"},
        "elements": [],
    }
    page2 = {
        "schema_version": 2,
        "name": "p0002",
        "width": 600,
        "height": 800,
        "lines": [],
        "order": [],
        "pairs": [],
        "assets": [],
        "entries": [],
        "rotation": 0,
        "source_name": "s2",
        "image_path": None,
        "source": {"pdf": str(source_pdf), "index": 1, "sha256": "abc"},
        "elements": [],
    }
    _write_json(out / "pages" / "p0001.json", page1)
    _write_json(out / "pages" / "p0002.json", page2)
    manifest = {
        "schema_version": 1,
        "pages": [{"id": "p0001", "source_name": "s1"}, {"id": "p0002", "source_name": "s2"}],
        "artifact_digests": {},
        "table_review": [
            {
                "page": "p0002",
                "asset": "p0002_00_table.png",
                "table_source": "slanet_plus",
                "row": 1,
                "col": 2,
                "text": "",
                "flags": ["unreadable"],
                "action": "review_required_no_autofill",
            }
        ],
        "manifest_sha256": "0" * 64,
    }
    _write_json(out / "manifest.json", manifest)
    rows = [
        {"page": 1, "name": "p0001", "text": "نص عالي الثقة نص منخفض الثقة DIGITAL TEXT"},
        {"page": 2, "name": "p0002", "text": ""},
    ]
    (out / "book.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    _write_json(
        out / "book.layout.json",
        {
            "schema_version": 1,
            "profile": "visual",
            "strict_fit": False,
            "pages": [
                {"page_index": 1, "status": "fits", "overflow_pt": 0.0},
                {"page_index": 2, "status": "overflow", "overflow_pt": 12.5},
            ],
            "overflow_pages": [2],
        },
    )
    return out, source_pdf


def test_summaries_flags_and_threshold(tmp_path: Path) -> None:
    out, _ = _make_output(tmp_path)
    report = list_page_summaries(out, threshold=0.9)
    assert report["output_name"] == "converted_book"
    assert report["counts"]["total"] == 2
    assert report["counts"]["issues"] == 2
    assert report["counts"]["low_confidence"] == 1
    assert report["counts"]["near_empty"] == 1
    assert report["counts"]["overflow"] == 1
    assert report["counts"]["table_review"] == 1
    assert report["counts"]["unreviewed"] == 2

    p1, p2 = report["pages"]
    assert p1["id"] == "p0001"
    assert p1["lines_low_confidence"] == 1
    assert p1["low_confidence_indices"] == [1]
    assert p1["min_confidence"] == 0.4
    assert p1["flags"] == ["low_confidence"]
    assert p2["flags"] == ["near_empty", "overflow", "table_review"]
    assert p2["overflow_pt"] == 12.5
    assert p2["table_review_count"] == 1

    # Threshold change only affects low-confidence flags, not empty/overflow/table flags.
    strict = list_page_summaries(out, threshold=0.3)
    assert strict["pages"][0]["flags"] == []
    with pytest.raises(ReviewError):
        list_page_summaries(out, threshold=1.5)


def test_state_and_corrections_preserve_original_outputs(tmp_path: Path) -> None:
    out, _ = _make_output(tmp_path)
    page1_path = out / "pages" / "p0001.json"
    page2_path = out / "pages" / "p0002.json"
    manifest_path = out / "manifest.json"
    originals = {p: p.read_bytes() for p in (page1_path, page2_path, manifest_path)}

    state = set_page_state(out, "p0001", "approved", "مراجعة بشرية محلية")
    assert state["status"] == "approved"
    assert state["note"] == "مراجعة بشرية محلية"
    state_file = out / "review" / "state.json"
    assert state_file.is_file()
    report = list_page_summaries(out)
    assert report["counts"]["approved"] == 1
    assert report["pages"][0]["state"] == "approved"

    record = add_correction(
        out,
        {"kind": "line", "page_id": "p0001", "line_index": 1, "corrected_text": "نص مصحح", "note": "اختبار"},
    )
    assert record["original_text"] == "نص منخفض الثقة"
    assert record["corrected_text"] == "نص مصحح"
    assert record["line_index"] == 1
    assert record["role"] == "body"
    assert record["confidence"] == 0.4
    assert record["page_json_sha256"] == hashlib.sha256(page1_path.read_bytes()).hexdigest()

    cell = add_correction(
        out,
        {
            "kind": "table_cell",
            "page_id": "p0002",
            "asset": "p0002_00_table.png",
            "row": 1,
            "col": 2,
            "corrected_text": "قيمة مصححة",
        },
    )
    assert cell["original_text"] == ""
    assert cell["flags"] == ["unreadable"]
    assert cell["asset"] == "p0002_00_table.png"
    assert cell["row"] == 1 and cell["col"] == 2
    assert cell["page_json_sha256"] == hashlib.sha256(page2_path.read_bytes()).hexdigest()

    records = read_corrections(out)
    assert [r["kind"] for r in records] == ["line", "table_cell"]
    correction_file = out / "review" / "corrections.jsonl"
    assert len(correction_file.read_text(encoding="utf-8").splitlines()) == 2

    # Original conversion artifacts are byte-for-byte unchanged.
    for path, original in originals.items():
        assert path.read_bytes() == original
    assert not (out / "review" / "pages").exists()

    detail = get_page_detail(out, "p0001")
    assert detail["state"]["status"] == "approved"
    assert len(detail["lines"]) == 3
    assert len(detail["corrections"]) == 1
    assert detail["source_available"] is True
    assert detail["searchable_available"] is True

    with pytest.raises(ReviewError):
        add_correction(out, {"kind": "line", "page_id": "p0001", "line_index": 99, "corrected_text": "x"})
    with pytest.raises(ReviewError):
        add_correction(out, {"kind": "line", "page_id": "p0001", "line_index": 0, "corrected_text": 123})
    with pytest.raises(ReviewError):
        add_correction(out, {"kind": "table_cell", "page_id": "p0002", "asset": "", "row": 0, "col": 0, "corrected_text": "x"})
    with pytest.raises(ReviewError):
        set_page_state(out, "p0001", "done")
    with pytest.raises(ReviewNotFound):
        set_page_state(out, "../manifest", "approved")
    with pytest.raises(ReviewNotFound):
        get_page_detail(out, "p9999")


def _png_size(data: bytes) -> tuple[int, int]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    return int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")


def test_unsafe_manifest_page_id_rejected_and_non_finite_confidence_ignored(tmp_path: Path) -> None:
    out, _ = _make_output(tmp_path)
    manifest_path = out / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["pages"].append({"id": "../escape", "source_name": "x"})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ReviewError):
        list_page_summaries(out)
    with pytest.raises(ReviewNotFound):
        get_page_detail(out, "../escape")

    # Restore a safe manifest and ensure NaN/Inf confidence values are not emitted.
    manifest["pages"] = manifest["pages"][:2]
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    page1_path = out / "pages" / "p0001.json"
    page1 = json.loads(page1_path.read_text(encoding="utf-8"))
    page1["lines"].append({"text": "nan", "role": "body", "source": "ocr", "confidence": float("nan")})
    page1["lines"].append({"text": "inf", "role": "body", "source": "ocr", "confidence": float("inf")})
    page1_path.write_text(json.dumps(page1, ensure_ascii=False), encoding="utf-8")
    detail = get_page_detail(out, "p0001")
    assert detail["lines"][-2]["confidence"] is None
    assert detail["lines"][-1]["confidence"] is None
    assert detail["page"]["min_confidence"] == 0.4
    json.dumps(list_page_summaries(out), allow_nan=False)
    json.dumps(detail, allow_nan=False)


def test_render_page_png_and_loopback_only(tmp_path: Path) -> None:
    out, _ = _make_output(tmp_path)
    src_png = render_page_png(out, "p0001", "source")
    out_png = render_page_png(out, "p0002", "output", scale=1.0)
    # p0001 is 300x400 pt at the default 1.4 scale -> 420x560 px.
    assert _png_size(src_png) == (420, 560)
    # p0002 is 320x440 pt at scale 1.0 -> 320x440 px.
    assert _png_size(out_png) == (320, 440)
    assert src_png != out_png
    # Source rendering uses the recorded page index, output uses manifest order.
    src_p2 = render_page_png(out, "p0002", "source", scale=1.0)
    assert _png_size(src_p2) == (320, 440)
    with pytest.raises(ReviewError):
        render_page_png(out, "p0001", "other")
    with pytest.raises(ReviewError):
        make_server(out, host="0.0.0.0", port=0)
    with pytest.raises(ReviewNotFound):
        make_server(tmp_path / "missing", host="127.0.0.1", port=0)


def _http(method: str, url: str, payload: object | None = None, raw: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
    data = raw if raw is not None else (json.dumps(payload).encode("utf-8") if payload is not None else None)
    headers = {"Content-Type": "application/json"} if data is not None else {}
    request = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        body = exc.read()
        return exc.code, dict(exc.headers), body


def test_http_server_endpoints_and_offline_html(tmp_path: Path) -> None:
    out, _ = _make_output(tmp_path)
    page1_path = out / "pages" / "p0001.json"
    page1_bytes = page1_path.read_bytes()
    server = make_server(out, host="127.0.0.1", port=0, threshold=0.9)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    try:
        status, headers, body = _http("GET", f"{base}/")
        assert status == 200
        html = body.decode("utf-8")
        assert '<html lang="ar" dir="rtl">' in html
        assert "http://" not in html and "https://" not in html
        assert "default-src 'self'" in headers.get("Content-Security-Policy", "")
        assert "script-src 'unsafe-inline'" in headers.get("Content-Security-Policy", "")

        status, _, body = _http("GET", f"{base}/api/pages")
        assert status == 200
        pages_payload = json.loads(body)
        assert pages_payload["counts"]["total"] == 2
        assert pages_payload["threshold"] == 0.9

        status, _, body = _http("GET", f"{base}/api/page/p0001")
        assert status == 200
        detail = json.loads(body)
        assert [line["index"] for line in detail["lines"]] == [0, 1, 2]
        assert detail["lines"][1]["confidence"] == 0.4

        status, _, body = _http("POST", f"{base}/api/state/p0001", {"status": "needs_review"})
        assert status == 200
        assert json.loads(body)["state"]["status"] == "needs_review"

        status, _, body = _http(
            "POST",
            f"{base}/api/correction",
            {"kind": "line", "page_id": "p0001", "line_index": 1, "corrected_text": "تصحيح عبر الخادم"},
        )
        assert status == 201
        created = json.loads(body)
        assert created["correction"]["original_text"] == "نص منخفض الثقة"

        status, _, body = _http("GET", f"{base}/api/corrections")
        assert status == 200
        assert len(json.loads(body)["corrections"]) == 1

        status, headers, body = _http("GET", f"{base}/img/source/p0001.png")
        assert status == 200
        assert headers.get("Content-Type") == "image/png"
        assert body.startswith(b"\x89PNG\r\n\x1a\n")
        status, headers, body = _http("GET", f"{base}/img/output/p0001.png")
        assert status == 200
        assert body.startswith(b"\x89PNG\r\n\x1a\n")

        status, _, body = _http("GET", f"{base}/api/page/p9999")
        assert status == 404
        assert "error" in json.loads(body)
        status, _, body = _http("GET", f"{base}/unknown")
        assert status == 404
        status, _, body = _http("POST", f"{base}/api/correction", raw=b"{not json")
        assert status == 400
        assert "error" in json.loads(body)
        status, _, body = _http("POST", f"{base}/api/state/p0001", {"status": "bogus"})
        assert status == 400

        assert page1_path.read_bytes() == page1_bytes
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
