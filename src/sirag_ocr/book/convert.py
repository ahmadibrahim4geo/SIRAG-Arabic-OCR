"""PDF or page images -> EPUB, Word (.docx), Markdown, HTML, searchable PDF and per-page JSON."""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import json
import logging
import os
import shutil
import stat
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from pathlib import Path

from ..bundled import bundled_model_dir
from ..ocr import AUX_HUB_REPO, DEFAULT_VERSION, HUB_REPO, SiragOCR, hub_config
from ._paths import (
    _anchor_path,
    _check_destination_file_type,
    _check_regular_read_target,
    _cleanup_empty_dirs,
    _copy_and_hash_regular_file,
    _entry_path,
    _file_sha256,
    _InputProtectionIndex,
    _is_valid_sha256_hex,
    _missing_ancestors,
    _mkdir_tracked,
    _protected_input_paths,
    _read_and_hash_regular_file,
    _validate_dir_ancestors,
    _validate_safe_component,
)
from .academic import extract_pdf_academic_metadata
from .analyze import ASSET_LABELS, Models, _safe_asset_stem, analyze_page
from .book_rules import fix_book
from .couplets import CoupletModel
from .english import EnglishReader
from .epub import write_epub
from .equations import EquationRecord, classify_equation_script, latex_to_mathml, split_equation_number
from .export import DEFAULT_PAGE_SEPARATOR, write_docx, write_jsonl, write_markdown, write_text
from .figure_data import build_figure_data
from .layout_detector import LayoutDetector
from .page import Page
from .render import BookRenderer, html_document
from .searchable_pdf import write_searchable_pdf
from .source import IMAGE_SUFFIXES, iter_pages
from .spatial_layout import analyze_book_layouts, render_spatial_html, spatial_docx_bytes
from .table_export import table_review_entries, xlsx_bytes, xlsx_sheets_from_pages
from .tables import TableModel
from .text_lines import TextLineDetector
from .toc import table_of_contents

log = logging.getLogger(__name__)
BOOK_MODELS = {
    "lines": "book/lines.onnx",
    "layout": "book/layout.onnx",
    "couplets": "book/couplets.onnx",
    "english": "book/english.onnx",
    "tables": "book/tables.onnx",
}
_ELIGIBLE_ROOT_ARTIFACTS = frozenset(
    {
        "book.epub",
        "book.html",
        "book.md",
        "book.docx",
        "book.jsonl",
        "book.txt",
        "book.layout.json",
        "book.xlsx",
        "book.figures.json",
        "book.academic.json",
        "book.equations.json",
        "searchable.pdf",
    }
)
LAYOUT_PROFILES = ("strict", "reflow", "visual", "academic")
# Output-directory manifest schema is independent of the page-record schema (page records are v2
# with a v1 migration path; manifests remain v1 and are still accepted/rewritten as v1).
MANIFEST_SCHEMA_VERSION = 1
_ALLOWED_MANIFEST_KEYS = frozenset(
    {"schema_version", "pages", "artifact_digests", "manifest_sha256", "table_review"}
)
_ALLOWED_MANIFEST_PAGE_KEYS = frozenset({"id", "source_name"})


def resolve_layout_profile(
    profile: str | None,
    *,
    page_breaks: bool,
    preserve_layout: bool,
    compress_images: bool,
    hybrid_digital: bool,
) -> tuple[bool, bool, bool, bool, bool]:
    """Resolve an explicit layout profile into concrete output flags (A44).

    Returns ``(page_breaks, preserve_layout, compress_images, hybrid_digital, strict_fit)``.
    ``profile=None`` keeps legacy explicit-flag behavior. ``strict`` keeps each source page 1:1
    through the spatial engine, prefers clean digital text, leaves lossy image compression off
    unless explicitly requested, and fails loudly when a page cannot fit the measured budget.
    ``visual`` keeps the same page-preserving defaults but records overflow in
    ``book.layout.json`` instead of raising. ``reflow`` selects the classic flowing layout.
    """
    if profile is None or profile == "legacy":
        return page_breaks, preserve_layout, compress_images, hybrid_digital, False
    if profile == "strict":
        return True, True, bool(compress_images), True, True
    if profile == "visual":
        return True, True, bool(compress_images), False, False
    if profile == "reflow":
        return bool(page_breaks), False, bool(compress_images), bool(hybrid_digital), False
    if profile == "academic":
        return False, False, bool(compress_images), True, False
    raise ValueError(f"unknown layout profile {profile!r}; expected one of {LAYOUT_PROFILES} or None")


class ConversionCancelled(Exception):
    """Raised when a cancellation callback asks to stop before anything is published (A45)."""


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _checkpoint_fingerprint(
    supplied_paths: Sequence[Path],
    pdf_snapshots: Mapping[str, tuple[Path, str]],
    pages: Sequence[int] | None,
    *,
    hybrid_digital: bool,
    diacritics_mode: str,
    model_paths: ModelPaths | None,
) -> dict:
    """Identity of a conversion job: inputs + page selection + analysis-affecting options (A45)."""
    inputs: list[dict[str, str]] = []
    for p in supplied_paths:
        canonical = str(p.resolve(strict=False))
        snap = pdf_snapshots.get(canonical)
        digest = snap[1] if snap is not None else _read_and_hash_regular_file(p)
        inputs.append({"name": p.name, "sha256": digest})
    model_spec: object = "default"
    if model_paths is not None:
        model_spec = {f.name: getattr(model_paths, f.name) for f in fields(model_paths)}
    return {
        "inputs": inputs,
        "pages": list(pages) if pages is not None else None,
        "hybrid_digital": bool(hybrid_digital),
        "diacritics_mode": diacritics_mode,
        "model_spec": model_spec,
    }


def _load_checkpoint(
    ckpt: Path, fingerprint: dict, total: int
) -> tuple[dict[int, dict], dict[str, dict]]:
    """Load validated completed pages from ``ckpt``; refuses mixed or tampered checkpoints (A45)."""
    index_path = ckpt / "checkpoint.json"
    if not index_path.exists():
        if any(ckpt.iterdir()):
            raise ValueError(
                f"checkpoint directory {ckpt} is not empty and has no checkpoint.json; choose a fresh directory"
            )
        return {}, {}
    try:
        data = json.loads(index_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"checkpoint {index_path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError(f"unsupported checkpoint format in {index_path}; choose a fresh checkpoint directory")
    if data.get("fingerprint") != fingerprint:
        raise ValueError(
            f"checkpoint {ckpt} belongs to different inputs or conversion options; use a fresh checkpoint directory"
        )
    if data.get("total") != total:
        raise ValueError(f"checkpoint {ckpt} has total={data.get('total')!r}, expected {total}; use a fresh directory")
    raw_completed = data.get("completed")
    if not isinstance(raw_completed, dict):
        raise ValueError(f"invalid completed map in checkpoint {index_path}; choose a fresh checkpoint directory")
    completed: dict[int, dict] = {}
    entries: dict[str, dict] = {}
    for key, entry in raw_completed.items():
        if not isinstance(key, str) or not key.isdigit() or not isinstance(entry, dict):
            raise ValueError(f"invalid completed entry {key!r} in checkpoint {index_path}")
        idx = int(key)
        if not 0 <= idx < total:
            raise ValueError(f"checkpoint page index {idx} out of range 0..{total - 1}")
        pid = entry.get("page_id")
        if pid != _page_id(idx, total):
            raise ValueError(f"checkpoint page id {pid!r} does not match expected {_page_id(idx, total)!r}")
        page_path = ckpt / "pages" / f"{pid}.json"
        if not page_path.is_file():
            raise ValueError(f"checkpoint page record missing: {page_path}")
        if _file_sha256(page_path) != entry.get("sha256"):
            raise ValueError(f"checkpoint page record was modified: {page_path}; use a fresh checkpoint directory")
        try:
            page_obj = Page.from_dict(json.loads(page_path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValueError(f"checkpoint page record {page_path} is invalid: {exc}") from exc
        if page_obj.name != pid:
            raise ValueError(f"checkpoint page record {page_path} has name {page_obj.name!r}, expected {pid!r}")
        scan_rel = entry.get("scan_rel")
        if scan_rel is not None:
            if scan_rel != f"pages/{pid}.jpg":
                raise ValueError(f"invalid scan path {scan_rel!r} in checkpoint {ckpt}")
            scan_path = ckpt / scan_rel
            if not scan_path.is_file() or _file_sha256(scan_path) != entry.get("scan_sha256"):
                raise ValueError(f"checkpoint scan {scan_path} is missing or modified; use a fresh checkpoint directory")
        assets = entry.get("assets")
        if not isinstance(assets, dict):
            raise ValueError(f"invalid assets map for page {pid} in checkpoint {ckpt}")
        for rel, digest in assets.items():
            parts = rel.split("/") if isinstance(rel, str) else []
            if len(parts) != 2 or parts[0] != "assets" or not parts[1] or parts[1] in {".", ".."}:
                raise ValueError(f"invalid asset path {rel!r} in checkpoint {ckpt}")
            asset_path = ckpt / rel
            if not asset_path.is_file() or _file_sha256(asset_path) != digest:
                raise ValueError(
                    f"checkpoint asset {asset_path} is missing or modified; use a fresh checkpoint directory"
                )
        completed[idx] = {"page": page_obj, "scan_rel": scan_rel, "assets": dict(assets)}
        entries[key] = entry
    return completed, entries


def _persist_checkpoint_result(
    ckpt: Path,
    entries: dict[str, dict],
    fingerprint: dict,
    total: int,
    idx: int,
    page: Page,
    scan_rel: str | None,
    gen_assets: Mapping[str, str],
    stage: Path,
) -> None:
    """Copy one analyzed page (record + crops + scan) into the durable checkpoint, then update index."""
    pages_dir = ckpt / "pages"
    assets_dir = ckpt / "assets"
    pages_dir.mkdir(exist_ok=True)
    assets_dir.mkdir(exist_ok=True)
    page_path = pages_dir / f"{page.name}.json"
    _atomic_write_text(page_path, json.dumps(page.to_dict(), ensure_ascii=False))
    stored_assets: dict[str, str] = {}
    for rel in sorted(gen_assets):
        src = stage / rel
        dst = ckpt / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        stored_assets[rel] = _file_sha256(dst)
    scan_sha: str | None = None
    if scan_rel is not None:
        src = stage / scan_rel
        dst = ckpt / scan_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        scan_sha = _file_sha256(dst)
    entries[str(idx)] = {
        "page_id": page.name,
        "sha256": _file_sha256(page_path),
        "scan_rel": scan_rel,
        "scan_sha256": scan_sha,
        "assets": stored_assets,
    }
    index = {
        "schema_version": 1,
        "fingerprint": fingerprint,
        "total": total,
        "completed": entries,
    }
    _atomic_write_text(ckpt / "checkpoint.json", json.dumps(index, ensure_ascii=False, indent=2) + "\n")


def _restore_checkpoint_files(ckpt: Path, completed: Mapping[int, dict], stage: Path) -> None:
    """Copy persisted crops and scan images for resumed pages into the build stage."""
    for entry in completed.values():
        rels = list(entry["assets"])
        if entry["scan_rel"] is not None:
            rels.append(entry["scan_rel"])
        for rel in rels:
            dst = stage / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ckpt / rel, dst)


def _manifest_payload_sha256(data: Mapping[str, object]) -> str:
    """Compute canonical SHA-256 of a manifest object excluding ``manifest_sha256``."""
    payload = {k: v for k, v in data.items() if k != "manifest_sha256"}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


@dataclass
class Result:
    epub: Path
    html: Path
    searchable_pdf: Path | None
    pages: list[Page]
    markdown: Path | None = None
    docx: Path | None = None
    jsonl: Path | None = None
    text: Path | None = None
    manifest: Path | None = None
    xlsx: Path | None = None
    figure_data: Path | None = None


@dataclass(frozen=True)
class ModelPaths:
    reader: str
    lines: str
    layout: str
    couplets: str
    english: str | None = None
    tables: str | None = None
    table_unet: str | None = None


@dataclass(frozen=True)
class _PriorManifest:
    exists: bool
    artifact_digests: dict[str, str]
    manifest_sha256: str | None = None
    manifest_owned: bool = False


def resolve_model_paths(
    version: str = DEFAULT_VERSION,
    repo_id: str = HUB_REPO,
    aux_repo_id: str = AUX_HUB_REPO,
    model_dir: str | Path | None = None,
    reader_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    english: bool = True,
) -> ModelPaths:
    """Resolve local or Hugging Face Hub ONNX paths (auxiliary book models may fall back to ``aux_repo_id``)."""
    if model_dir is None:
        model_dir = bundled_model_dir()

    def resolve(name: str, preferred_repo: str = repo_id, *, allow_aux_fallback: bool = False) -> str:
        if model_dir is not None:
            local = Path(model_dir) / name
            if local.exists():
                return str(local)
        from huggingface_hub import hf_hub_download

        try:
            return hf_hub_download(preferred_repo, name)
        except Exception:
            if allow_aux_fallback and preferred_repo != aux_repo_id:
                return hf_hub_download(aux_repo_id, name)
            raise

    if model_dir is None:
        hub_config(repo_id)

    reader_file = (
        str(reader_path) if reader_path else resolve(f"models/{version}.onnx", repo_id, allow_aux_fallback=False)
    )
    layout_file = str(layout_path) if layout_path else resolve(BOOK_MODELS["layout"], repo_id, allow_aux_fallback=True)
    lines_file = resolve(BOOK_MODELS["lines"], repo_id, allow_aux_fallback=True)
    couplets_file = resolve(BOOK_MODELS["couplets"], repo_id, allow_aux_fallback=True)
    english_file = resolve(BOOK_MODELS["english"], repo_id, allow_aux_fallback=True) if english else None
    tables_file = _optional(lambda: resolve(BOOK_MODELS["tables"], repo_id, allow_aux_fallback=True))
    table_unet_file: str | None = None
    if model_dir is not None:
        local_unet = Path(model_dir) / "book" / "table_unet.onnx"
        if local_unet.is_file():
            table_unet_file = str(local_unet)
    return ModelPaths(
        reader=reader_file,
        lines=lines_file,
        layout=layout_file,
        couplets=couplets_file,
        english=english_file,
        tables=tables_file,
        table_unet=table_unet_file,
    )


def load_models_from_paths(paths: ModelPaths, threads: int | None = None) -> Models:
    """Instantiate ONNX Runtime sessions from already-resolved model file paths."""
    return Models(
        reader=SiragOCR(paths.reader, threads=threads),
        lines=TextLineDetector(paths.lines, threads=threads),
        layout=LayoutDetector(paths.layout, threads=threads),
        couplets=CoupletModel(paths.couplets, threads=threads),
        english=EnglishReader(paths.english, threads=threads) if paths.english else None,
        tables=(
            _optional(lambda: TableModel(paths.tables, threads=threads, unet_path=paths.table_unet))
            if paths.tables
            else None
        ),
    )


def load_models(
    version: str = DEFAULT_VERSION,
    repo_id: str = HUB_REPO,
    aux_repo_id: str = AUX_HUB_REPO,
    model_dir: str | Path | None = None,
    reader_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    english: bool = True,
    threads: int | None = None,
) -> Models:
    """Load ONNX models from ``model_dir`` / explicit overrides, falling back to Hugging Face Hub."""
    paths = resolve_model_paths(
        version=version,
        repo_id=repo_id,
        aux_repo_id=aux_repo_id,
        model_dir=model_dir,
        reader_path=reader_path,
        layout_path=layout_path,
        english=english,
    )
    return load_models_from_paths(paths, threads=threads)


def _optional(load: Callable):
    try:
        return load()
    except Exception as e:
        log.info("table model not loaded (%s): tables from text positions", e)
        return None


_WORKER_MODELS: Models | None = None


def _worker_init(paths: ModelPaths) -> None:
    global _WORKER_MODELS
    import cv2

    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    cv2.setNumThreads(1)
    _WORKER_MODELS = load_models_from_paths(paths, threads=1)


def _page_id(idx: int, total: int) -> str:
    """Globally unique, ASCII-safe, lexicographically sortable page ID."""
    width = max(4, len(str(max(1, total))))
    return f"p{idx + 1:0{width}d}"


def _is_generated_crop_for_stems(leaf: str, asset_stems: set[str]) -> bool:
    """Return True if ``leaf`` matches ``<stem>_<digits>_<label>.(png|jpg|jpeg)`` for a known page stem."""
    lower = leaf.lower()
    suffix = next((ext for ext in (".png", ".jpg", ".jpeg") if lower.endswith(ext)), None)
    if suffix is None or not leaf.endswith(suffix):
        return False
    parts = leaf[: -len(suffix)].rsplit("_", 2)
    if len(parts) != 3:
        return False
    stem, idx_str, label = parts
    return stem in asset_stems and idx_str.isascii() and idx_str.isdigit() and label in ASSET_LABELS


def _validate_page_and_asset_names(pages: Sequence[Page]) -> None:
    seen_pages: set[str] = set()
    for p in pages:
        pid = _validate_safe_component(p.name, label="page name")
        if pid in seen_pages:
            raise ValueError(f"duplicate page name: {pid!r}")
        seen_pages.add(pid)
        for a in p.assets:
            _validate_safe_component(a.file, label="asset filename")


def _parse_manifest_pages(data: Mapping[str, object], manifest_path: Path) -> list[tuple[str, str | None]]:
    version = data.get("schema_version")
    if type(version) is not int or version != MANIFEST_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported manifest schema_version {version!r} in {manifest_path} "
            f"(expected {MANIFEST_SCHEMA_VERSION}); regenerate into a fresh output directory"
        )
    raw_pages = data.get("pages")
    if not isinstance(raw_pages, list):
        raise ValueError(f"invalid pages list in {manifest_path}; regenerate into a fresh output directory")
    parsed: list[tuple[str, str | None]] = []
    seen_ids: set[str] = set()
    for entry in raw_pages:
        if not isinstance(entry, dict):
            raise ValueError(f"invalid page entry in {manifest_path}; regenerate into a fresh output directory")
        raw_id = entry.get("id")
        if not isinstance(raw_id, str):
            raise ValueError(f"missing page id in {manifest_path}; regenerate into a fresh output directory")
        pid = _validate_safe_component(raw_id, label="manifest page id")
        if pid in seen_ids:
            raise ValueError(f"duplicate page id {pid!r} in {manifest_path}; regenerate into a fresh output directory")
        seen_ids.add(pid)
        src_name = entry.get("source_name")
        if src_name is not None and (not isinstance(src_name, str) or "\x00" in src_name):
            raise ValueError(f"invalid source_name in {manifest_path}; regenerate into a fresh output directory")
        parsed.append((pid, src_name))
    return parsed


def _validate_artifact_digest_key(
    rel: object,
    page_ids: set[str],
    asset_stems: set[str],
    manifest_path: Path,
) -> str:
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        raise ValueError(f"invalid artifact_digests key {rel!r} in {manifest_path}")
    if rel in _ELIGIBLE_ROOT_ARTIFACTS:
        return rel
    parts = rel.split("/")
    if len(parts) == 2:
        folder, leaf = parts
        _validate_safe_component(leaf, label="artifact filename")
        if folder == "pages":
            if (leaf.endswith(".json") and leaf[:-5] in page_ids) or (leaf.endswith(".jpg") and leaf[:-4] in page_ids):
                return rel
        elif folder == "assets" and _is_generated_crop_for_stems(leaf, asset_stems):
            return rel
    raise ValueError(
        f"invalid artifact_digests key {rel!r} in {manifest_path}; regenerate into a fresh output directory"
    )


def _load_prior_manifest(out: Path) -> _PriorManifest:
    """Load and strictly validate an existing ``manifest.json`` (schema v1)."""
    manifest_path = out / "manifest.json"
    st = _check_destination_file_type(manifest_path)
    if st is None:
        return _PriorManifest(exists=False, artifact_digests={})
    manifest_sha = _file_sha256(manifest_path)
    raw = manifest_path.read_text(encoding="utf-8-sig")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"existing manifest {manifest_path} is not valid JSON ({exc}); regenerate into a fresh output directory"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"existing manifest {manifest_path} must be a JSON object; regenerate into a fresh output directory"
        )
    parsed_pages = _parse_manifest_pages(data, manifest_path)
    page_ids = {pid for pid, _ in parsed_pages}
    asset_stems = page_ids | {_safe_asset_stem(pid) for pid in page_ids}
    raw_digests = data.get("artifact_digests")
    if not isinstance(raw_digests, dict):
        raise ValueError(
            f"missing or invalid artifact_digests in {manifest_path}; regenerate into a fresh output directory"
        )
    validated_digests: dict[str, str] = {}
    for rel, digest in raw_digests.items():
        key = _validate_artifact_digest_key(rel, page_ids, asset_stems, manifest_path)
        if not _is_valid_sha256_hex(digest):
            raise ValueError(
                f"invalid SHA-256 digest for {key!r} in {manifest_path}; regenerate into a fresh output directory"
            )
        validated_digests[key] = digest
    raw_self_sha = data.get("manifest_sha256")
    raw_pages = data.get("pages", [])
    manifest_owned = (
        set(data) <= _ALLOWED_MANIFEST_KEYS
        and isinstance(raw_pages, list)
        and all(isinstance(entry, dict) and set(entry) <= _ALLOWED_MANIFEST_PAGE_KEYS for entry in raw_pages)
        and _is_valid_sha256_hex(raw_self_sha)
        and raw_self_sha == _manifest_payload_sha256(data)
    )
    return _PriorManifest(
        exists=True,
        artifact_digests=validated_digests,
        manifest_sha256=manifest_sha,
        manifest_owned=manifest_owned,
    )


def _prepare_output_dir(raw_out: Path) -> Path:
    """Validate and resolve the output directory once at operation entry."""
    return _validate_dir_ancestors(raw_out)


def _validate_output_subdirs(out: Path) -> None:
    """Reject symlinked or non-directory ``pages`` / ``assets`` subdirectories."""
    for name in ("pages", "assets"):
        sub = out / name
        try:
            st = os.lstat(sub)
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"refusing to use symlinked output subdirectory: {sub}")
        if not stat.S_ISDIR(st.st_mode):
            raise ValueError(f"output subdirectory is not a directory: {sub}")


@contextlib.contextmanager
def _managed_output_dir(out: Path, *, enabled: bool):
    """Create ``out`` (and missing parents) if absent, removing newly created empty dirs on error."""
    if not enabled:
        yield
        return
    created = _mkdir_tracked(out)
    try:
        yield
    except BaseException:
        _cleanup_empty_dirs(created)
        raise


def _assert_not_input_collision(dst: Path, protected_index: _InputProtectionIndex) -> None:
    if (colliding := protected_index.colliding_source(dst)) is not None:
        raise ValueError(f"output path {dst} collides with input {colliding}; choose a different output directory")


def _check_destination_ownership(
    dst_file: Path,
    out_dir: Path,
    prior: _PriorManifest,
    protected_index: _InputProtectionIndex,
) -> None:
    """Verify ``dst_file`` does not collide with an input and is either absent or an unmodified prior artifact."""
    _assert_not_input_collision(dst_file, protected_index)
    existing = _check_destination_file_type(dst_file)
    if existing is None:
        return
    if dst_file == out_dir / "manifest.json":
        if (
            not prior.exists
            or not prior.manifest_owned
            or prior.manifest_sha256 is None
            or _file_sha256(dst_file) != prior.manifest_sha256
        ):
            raise ValueError(
                f"refusing to overwrite unowned or modified manifest {dst_file}; choose a different output directory"
            )
        return
    rel = dst_file.relative_to(out_dir).as_posix()
    expected = prior.artifact_digests.get(rel)
    if expected is None or _file_sha256(dst_file) != expected:
        raise ValueError(
            f"refusing to overwrite unowned or modified file {dst_file}; choose a different output directory"
        )


def _promote_staged_files(
    out: Path,
    stage: Path,
    promotions: Sequence[tuple[Path, Path]],
    *,
    need_assets: bool,
) -> None:
    """Atomically promote staged files (with ``manifest.json`` last), rolling back cleanly on any failure."""
    backup_dir = Path(tempfile.mkdtemp(dir=stage, prefix=".backup-"))
    created_subdirs: list[Path] = []
    backed_up: list[tuple[Path, Path]] = []
    newly_placed: list[Path] = []
    try:
        created_subdirs.extend(_mkdir_tracked(out / "pages"))
        if need_assets:
            created_subdirs.extend(_mkdir_tracked(out / "assets"))
        for idx, (src, dst) in enumerate(promotions):
            existing = _check_destination_file_type(dst)
            if existing is not None:
                backup = backup_dir / f"bak_{idx:06d}"
                try:
                    os.link(dst, backup)
                except OSError:
                    shutil.copyfile(dst, backup)
                os.replace(src, dst)
                backed_up.append((dst, backup))
            else:
                os.replace(src, dst)
                newly_placed.append(dst)
    except BaseException:
        for dst in reversed(newly_placed):
            with contextlib.suppress(OSError):
                dst.unlink()
        for dst, backup in reversed(backed_up):
            with contextlib.suppress(OSError):
                os.replace(backup, dst)
        _cleanup_empty_dirs(created_subdirs)
        raise


def _retire_stale_artifacts(
    out: Path,
    stale_rels: Iterable[str],
    prior_digests: Mapping[str, str],
    protected_index: _InputProtectionIndex,
    referenced_assets: set[str],
) -> None:
    """Delete previously tracked generated artifacts only when regular, unreferenced, non-input, and unmodified."""
    for rel in sorted(stale_rels):
        if rel in referenced_assets:
            continue
        target = out / rel
        if protected_index.colliding_source(target) is not None:
            continue
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            continue
        if not stat.S_ISREG(st.st_mode):
            continue
        expected = prior_digests.get(rel)
        if expected is None:
            continue
        if _file_sha256(target) == expected:
            target.unlink()


def _snapshot_pdf_inputs(paths: Sequence[Path], snap_dir: Path) -> dict[str, tuple[Path, str]]:
    """Validate all input files and snapshot each distinct PDF once (deduplicated by path and inode)."""
    snapshots: dict[str, tuple[Path, str]] = {}
    by_file_id: dict[tuple[int, int], tuple[Path, str]] = {}
    for p in paths:
        suffix = p.suffix.lower()
        if suffix != ".pdf" and suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"not a PDF or an image: {p}")
        st = _check_regular_read_target(p)
        if suffix == ".pdf":
            canonical = str(p.resolve(strict=False))
            fid = (st.st_dev, st.st_ino)
            if canonical not in snapshots:
                if fid in by_file_id:
                    snapshots[canonical] = by_file_id[fid]
                else:
                    snap_file = snap_dir / f"input_{len(by_file_id)}.pdf"
                    digest = _copy_and_hash_regular_file(p, snap_file)
                    entry = (snap_file, digest)
                    by_file_id[fid] = entry
                    snapshots[canonical] = entry
    return snapshots


def _ensure_verified_pdf_snapshots(
    pages: Sequence[Page],
    snap_dir: Path,
    existing: Mapping[str, tuple[Path, str]] | None = None,
) -> dict[str, tuple[Path, str]]:
    """Verify and snapshot every distinct source PDF once, attaching verified digests when missing."""
    snapshots: dict[str, tuple[Path, str]] = dict(existing or {})
    by_file_id: dict[tuple[int, int], tuple[Path, str]] = {}
    for canon_str, entry in snapshots.items():
        try:
            st = _check_regular_read_target(Path(canon_str))
        except (OSError, ValueError):
            continue
        by_file_id.setdefault((st.st_dev, st.st_ino), entry)
    updates: list[tuple[Page, object]] = []
    for p in pages:
        src = p.source
        if src is None:
            continue
        if src.pdf in snapshots:
            canonical = src.pdf
        else:
            src_path = Path(src.pdf)
            st = _check_regular_read_target(src_path)
            canonical = str(src_path.resolve(strict=True))
            if canonical not in snapshots:
                fid = (st.st_dev, st.st_ino)
                if fid in by_file_id:
                    snapshots[canonical] = by_file_id[fid]
                else:
                    snap_file = snap_dir / f"src_{len(by_file_id)}.pdf"
                    digest = _copy_and_hash_regular_file(src_path, snap_file)
                    entry = (snap_file, digest)
                    by_file_id[fid] = entry
                    snapshots[canonical] = entry
        _snap_path, actual_sha = snapshots[canonical]
        if src.sha256 is not None and actual_sha != src.sha256:
            raise ValueError(
                f"PDF source {src.pdf!r} content changed (expected SHA-256 {src.sha256}, got {actual_sha})"
            )
        if src.sha256 is None or src.pdf != canonical:
            updates.append((p, replace(src, pdf=canonical, sha256=actual_sha)))
    for p, new_src in updates:
        p.source = new_src  # type: ignore[assignment]
    return snapshots


def _verify_present_pdf_sources(
    pages: Sequence[Page],
    existing: Mapping[str, tuple[Path, str]] | None = None,
) -> None:
    """Verify SHA-256 for any source PDFs present on disk during digital-only rebuilds (offline-safe if absent)."""
    by_canonical: dict[str, str] = {k: sha for k, (_snap, sha) in (existing or {}).items()}
    by_file_id: dict[tuple[int, int], str] = {}
    updates: list[tuple[Page, object]] = []
    for p in pages:
        src = p.source
        if src is None:
            continue
        if src.pdf in by_canonical:
            canonical = src.pdf
            actual_sha = by_canonical[canonical]
        else:
            src_path = Path(src.pdf)
            try:
                st = _check_regular_read_target(src_path)
            except FileNotFoundError:
                continue
            canonical = str(src_path.resolve(strict=True))
            actual_sha = by_canonical.get(canonical)
            if actual_sha is None:
                fid = (st.st_dev, st.st_ino)
                actual_sha = by_file_id.get(fid)
                if actual_sha is None:
                    actual_sha = _read_and_hash_regular_file(src_path)
                    by_file_id[fid] = actual_sha
                by_canonical[canonical] = actual_sha
        if src.sha256 is not None and actual_sha != src.sha256:
            raise ValueError(
                f"PDF source {src.pdf!r} content changed (expected SHA-256 {src.sha256}, got {actual_sha})"
            )
        if src.sha256 is None or src.pdf != canonical:
            updates.append((p, replace(src, pdf=canonical, sha256=actual_sha)))
    for p, new_src in updates:
        p.source = new_src  # type: ignore[assignment]


def _plan_chunks(
    paths: Sequence[Path],
    pages: Sequence[int] | None,
    chunk_size: int = 4,
    *,
    pdf_snapshots: Mapping[str, tuple[Path, str]] | None = None,
):
    """Build lightweight (path, page_nums, global_indices) tasks without pre-rendering images."""
    import pypdfium2 as pdfium

    if pages is not None and len(pages) == 0:
        raise ValueError("page selection must not be empty")
    tasks: list[tuple[str, list[int] | None, list[int]]] = []
    cursor = 0
    for path in paths:
        if path.suffix.lower() == ".pdf":
            canonical = str(path.resolve(strict=False))
            open_path = pdf_snapshots[canonical][0] if (pdf_snapshots and canonical in pdf_snapshots) else path
            pdf = pdfium.PdfDocument(open_path)
            try:
                num_pages = len(pdf)
                nums = list(range(1, num_pages + 1)) if pages is None else list(pages)
                for num in nums:
                    if not 1 <= num <= num_pages:
                        raise ValueError(f"{path.name} has {num_pages} pages, no page {num}")
            finally:
                pdf.close()
            for start in range(0, len(nums), chunk_size):
                sub = nums[start : start + chunk_size]
                idxs = list(range(cursor, cursor + len(sub)))
                cursor += len(sub)
                tasks.append((str(path), sub, idxs))
        else:
            tasks.append((str(path), None, [cursor]))
            cursor += 1
    return tasks, cursor


def _stage_analyzed_page(
    stage: Path,
    page_id: str,
    item_image,
    item_source,
    crops: Mapping[str, object],
) -> tuple[str | None, dict[str, str]]:
    """Save converter-generated crops and scan JPEGs into ``stage`` and return their digests."""
    asset_stems = {page_id, _safe_asset_stem(page_id)}
    generated_assets: dict[str, str] = {}
    for name, crop in crops.items():
        safe_name = _validate_safe_component(name, label="asset filename")
        if not _is_generated_crop_for_stems(safe_name, asset_stems):
            raise ValueError(f"unexpected generated asset filename {safe_name!r} for page {page_id!r}")
        crop_path = stage / "assets" / safe_name
        if isinstance(crop, (bytes, bytearray)):
            # Preserve original PDF image bytes (e.g. raw JPEG stream) or pre-rendered PNG bytes
            # exactly as produced; never re-encode through PIL here.
            if not crop:
                raise ValueError(f"empty generated asset bytes for {safe_name!r}")
            crop_path.write_bytes(bytes(crop))
        else:
            crop.save(crop_path)  # type: ignore[attr-defined]
        generated_assets[f"assets/{safe_name}"] = _file_sha256(crop_path)
    scan_rel: str | None = None
    if item_source is not None and item_source.scan:
        scan_path = stage / "pages" / f"{page_id}.jpg"
        item_image.save(scan_path, quality=80)
        scan_rel = f"pages/{page_id}.jpg"
    return scan_rel, generated_assets


def _worker_run_chunk(
    args: tuple[str, str | None, str | None, str | None, list[int] | None, str, list[int], int, bool, str],
) -> list[tuple[int, dict, str | None, dict[str, str]]]:
    (
        path_str,
        canonical_pdf,
        snap_str,
        pdf_sha,
        page_nums,
        stage_str,
        indices,
        total,
        hybrid_digital,
        diacritics_mode,
    ) = args
    assert _WORKER_MODELS is not None
    stage = Path(stage_str)
    supplied = Path(path_str)
    results: list[tuple[int, dict, str | None, dict[str, str]]] = []
    it = iter_pages(
        supplied,
        page_nums,
        _snapshot_path=Path(snap_str) if snap_str is not None else None,
        _pdf_sha256=pdf_sha,
        _canonical_pdf=canonical_pdf,
        _display_stem=supplied.stem,
    )
    for idx, item in zip(indices, it):
        page_id = _page_id(idx, total)
        if hybrid_digital or diacritics_mode != "preserve":
            result = analyze_page(
                _WORKER_MODELS,
                page_id,
                item.image,
                item.source,
                hybrid_digital=hybrid_digital,
                diacritics_mode=diacritics_mode,
                _pdf_snapshot=snap_str,
            )
        else:
            result = analyze_page(_WORKER_MODELS, page_id, item.image, item.source)
        result.page.source_name = item.name
        result.page.image_path = item.image_path if item.source is None else None
        scan_rel, gen_assets = _stage_analyzed_page(stage, page_id, item.image, item.source, result.crops)
        results.append((idx, result.page.to_dict(), scan_rel, gen_assets))
    return results


def _pending_task_units(
    tasks: Sequence[tuple[str, list[int] | None, list[int]]],
    completed: Mapping[int, dict],
) -> list[tuple[str, list[int] | None, list[int]]]:
    """Filter planned chunks to page indices not yet present in a checkpoint (A45)."""
    units: list[tuple[str, list[int] | None, list[int]]] = []
    for p_str, nums, idxs in tasks:
        if nums is None:
            if idxs and idxs[0] not in completed:
                units.append((p_str, None, list(idxs)))
            continue
        pairs = [(num, idx) for num, idx in zip(nums, idxs) if idx not in completed]
        if pairs:
            units.append((p_str, [num for num, _ in pairs], [idx for _, idx in pairs]))
    return units


def _available_ram_bytes() -> int | None:
    """Best-effort available physical RAM in bytes (Windows/Linux), without external deps."""
    import sys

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
                return int(st.ullAvailPhys)
        except Exception:
            return None
    else:
        try:
            for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
        except Exception:
            return None
    return None


def _cap_workers_for_memory(requested: int, total_pages: int) -> int:
    """Cap worker processes against available RAM (~1.4 GB per ONNX worker) to prevent OOM."""
    req = max(1, min(int(requested), max(1, int(total_pages))))
    if req <= 1:
        return 1
    avail = _available_ram_bytes()
    if avail is None:
        return req
    per_worker_bytes = int(1.4 * 1024**3)
    reserve_bytes = int(2.0 * 1024**3)
    safe_cap = max(1, (avail - reserve_bytes) // per_worker_bytes)
    if req > safe_cap:
        log.warning(
            "capping workers from %d to %d based on available RAM (%.1f GB free)",
            req,
            safe_cap,
            avail / (1024**3),
        )
        return int(safe_cap)
    return req


def convert(
    inputs: str | Path | Sequence[str | Path],
    out_dir: str | Path,
    *,
    pages: Sequence[int] | None = None,
    title: str | None = None,
    models: Models | None = None,
    model_paths: ModelPaths | None = None,
    workers: int = 1,
    page_breaks: bool = False,
    page_separator: str = DEFAULT_PAGE_SEPARATOR,
    preserve_layout: bool = False,
    compress_images: bool = False,
    force_searchable_pdf: bool = False,
    hybrid_digital: bool = False,
    diacritics_mode: str = "preserve",
    profile: str | None = None,
    progress: Callable[[int, Page], None] | None = None,
    checkpoint_dir: str | Path | None = None,
    cancel: Callable[[], bool] | None = None,
    xlsx: bool = False,
    figure_data: bool = False,
) -> Result:
    page_breaks, preserve_layout, compress_images, hybrid_digital, strict_fit = resolve_layout_profile(
        profile,
        page_breaks=page_breaks,
        preserve_layout=preserve_layout,
        compress_images=compress_images,
        hybrid_digital=hybrid_digital,
    )
    raw_list = [inputs] if isinstance(inputs, (str, Path)) else list(inputs)
    if not raw_list:
        raise ValueError("at least one input path is required")
    anchored_inputs = [_anchor_path(Path(p)) for p in raw_list]
    for p in anchored_inputs:
        suffix = p.suffix.lower()
        if suffix != ".pdf" and suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"not a PDF or an image: {p}")
        _check_regular_read_target(p)
    supplied_paths = [_entry_path(p) for p in anchored_inputs]
    out = _prepare_output_dir(Path(out_dir))
    _validate_output_subdirs(out)
    prior = _load_prior_manifest(out) if out.is_dir() else _PriorManifest(exists=False, artifact_digests={})

    extra_protected: list[Path] = list(
        dict.fromkeys([*anchored_inputs, *supplied_paths, *(p.resolve(strict=False) for p in anchored_inputs)])
    )
    protected_index = _InputProtectionIndex(extra_protected)
    for anc in _missing_ancestors(out):
        _assert_not_input_collision(anc, protected_index)
    if out.is_dir():
        preflight_names = [
            "book.epub",
            "book.html",
            "book.md",
            "book.docx",
            "book.jsonl",
            "book.txt",
            "book.layout.json",
            "manifest.json",
        ]
        if xlsx:
            preflight_names.append("book.xlsx")
        if figure_data:
            preflight_names.append("book.figures.json")
        for name in preflight_names:
            _check_destination_ownership(out / name, out, prior, protected_index)

    with tempfile.TemporaryDirectory(prefix=".sirag-ocr-inputs-") as input_snap_dir:
        pdf_snapshots = _snapshot_pdf_inputs(supplied_paths, Path(input_snap_dir))
        tasks, total = _plan_chunks(supplied_paths, pages, pdf_snapshots=pdf_snapshots)

        checkpoint: Path | None = None
        fingerprint: dict = {}
        ckpt_entries: dict[str, dict] = {}
        completed_pages: dict[int, dict] = {}
        if checkpoint_dir is not None:
            checkpoint = Path(checkpoint_dir)
            if checkpoint.exists() and not checkpoint.is_dir():
                raise ValueError(f"checkpoint path {checkpoint} is not a directory")
            checkpoint.mkdir(parents=True, exist_ok=True)
            fingerprint = _checkpoint_fingerprint(
                supplied_paths,
                pdf_snapshots,
                pages,
                hybrid_digital=hybrid_digital,
                diacritics_mode=diacritics_mode,
                model_paths=model_paths,
            )
            completed_pages, ckpt_entries = _load_checkpoint(checkpoint, fingerprint, total)
            if completed_pages:
                log.info(
                    "checkpoint %s: resuming with %d/%d pages already analyzed",
                    checkpoint,
                    len(completed_pages),
                    total,
                )

        with contextlib.ExitStack() as stack:
            stack.enter_context(_managed_output_dir(out, enabled=True))
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out, prefix=".sirag-ocr-stage-")))
            (stage / "pages").mkdir(exist_ok=True)
            (stage / "assets").mkdir(exist_ok=True)
            generated_scan_images: set[str] = set()
            generated_assets: dict[str, str] = {}
            processed = 0
            for idx in sorted(completed_pages):
                entry = completed_pages[idx]
                if entry["scan_rel"] is not None:
                    generated_scan_images.add(entry["scan_rel"])
                generated_assets.update(entry["assets"])
            if completed_pages:
                _restore_checkpoint_files(checkpoint, completed_pages, stage)  # type: ignore[arg-type]
                for idx in sorted(completed_pages):
                    if progress:
                        progress(processed, completed_pages[idx]["page"])
                    processed += 1

            if workers > 1 and models is None:
                effective_workers = _cap_workers_for_memory(workers, total)
                ordered: list[Page | None] = [None] * total
                for idx, entry in completed_pages.items():
                    ordered[idx] = entry["page"]
                pending = _pending_task_units(tasks, completed_pages)
                if pending:
                    resolved = model_paths or resolve_model_paths()
                    pool = concurrent.futures.ProcessPoolExecutor(
                        max_workers=effective_workers, initializer=_worker_init, initargs=(resolved,)
                    )
                    futs = []
                    try:
                        for p_str, nums, idxs in pending:
                            if cancel is not None and cancel():
                                raise ConversionCancelled("conversion cancelled")
                            p_obj = Path(p_str)
                            canonical = str(p_obj.resolve(strict=False))
                            snap_info = pdf_snapshots.get(canonical)
                            futs.append(
                                pool.submit(
                                    _worker_run_chunk,
                                    (
                                        p_str,
                                        canonical if snap_info is not None else None,
                                        str(snap_info[0]) if snap_info is not None else None,
                                        snap_info[1] if snap_info is not None else None,
                                        nums,
                                        str(stage),
                                        idxs,
                                        total,
                                        hybrid_digital,
                                        diacritics_mode,
                                    ),
                                )
                            )
                        for fut in concurrent.futures.as_completed(futs):
                            if cancel is not None and cancel():
                                raise ConversionCancelled("conversion cancelled")
                            for idx, page_dict, scan_rel, gen_assets in fut.result():
                                page_obj = Page.from_dict(page_dict)
                                ordered[idx] = page_obj
                                if scan_rel is not None:
                                    generated_scan_images.add(scan_rel)
                                generated_assets.update(gen_assets)
                                if checkpoint is not None:
                                    _persist_checkpoint_result(
                                        checkpoint,
                                        ckpt_entries,
                                        fingerprint,
                                        total,
                                        idx,
                                        page_obj,
                                        scan_rel,
                                        gen_assets,
                                        stage,
                                    )
                                if progress:
                                    progress(processed, page_obj)
                                processed += 1
                    except BaseException:
                        for f in futs:
                            f.cancel()
                        pool.shutdown(wait=True, cancel_futures=True)
                        raise
                    else:
                        pool.shutdown(wait=True)
                analyzed = [p for p in ordered if p is not None]
            else:
                analyzed_map: dict[int, Page] = {idx: entry["page"] for idx, entry in completed_pages.items()}
                units = _pending_task_units(tasks, completed_pages)
                if units:
                    models = models or (load_models_from_paths(model_paths) if model_paths else load_models())
                    for p_str, nums, idxs in units:
                        p = Path(p_str)
                        canonical = str(p.resolve(strict=False))
                        snap_info = pdf_snapshots.get(canonical)
                        it = iter_pages(
                            p,
                            nums,
                            _snapshot_path=snap_info[0] if snap_info is not None else None,
                            _pdf_sha256=snap_info[1] if snap_info is not None else None,
                            _canonical_pdf=canonical if snap_info is not None else None,
                            _display_stem=p.stem,
                        )
                        try:
                            for idx, item in zip(idxs, it):
                                if cancel is not None and cancel():
                                    raise ConversionCancelled("conversion cancelled")
                                page_id = _page_id(idx, total)
                                if hybrid_digital or diacritics_mode != "preserve":
                                    result = analyze_page(
                                        models,
                                        page_id,
                                        item.image,
                                        item.source,
                                        hybrid_digital=hybrid_digital,
                                        diacritics_mode=diacritics_mode,
                                        _pdf_snapshot=str(snap_info[0]) if snap_info is not None else None,
                                    )
                                else:
                                    result = analyze_page(models, page_id, item.image, item.source)
                                result.page.source_name = item.name
                                result.page.image_path = item.image_path if item.source is None else None
                                scan_rel, gen_assets = _stage_analyzed_page(
                                    stage, page_id, item.image, item.source, result.crops
                                )
                                if scan_rel is not None:
                                    generated_scan_images.add(scan_rel)
                                generated_assets.update(gen_assets)
                                if checkpoint is not None:
                                    _persist_checkpoint_result(
                                        checkpoint,
                                        ckpt_entries,
                                        fingerprint,
                                        total,
                                        idx,
                                        result.page,
                                        scan_rel,
                                        gen_assets,
                                        stage,
                                    )
                                analyzed_map[idx] = result.page
                                if progress:
                                    progress(processed, result.page)
                                processed += 1
                        finally:
                            close = getattr(it, "close", None)
                            if close is not None:
                                close()
                analyzed = [analyzed_map[i] for i in range(total) if i in analyzed_map]

            if cancel is not None and cancel():
                raise ConversionCancelled("conversion cancelled")
            return build_outputs(
                analyzed,
                out,
                title or supplied_paths[0].stem,
                page_breaks=page_breaks,
                page_separator=page_separator,
                preserve_layout=preserve_layout,
                compress_images=compress_images,
                force_searchable_pdf=force_searchable_pdf,
                _stage_dir=stage,
                _generated_scan_images=generated_scan_images,
                _generated_assets=generated_assets,
                _verified_snapshots=pdf_snapshots,
                _extra_protected_inputs=extra_protected,
                _prior_manifest=prior,
                profile=profile,
                strict_fit=strict_fit,
                xlsx=xlsx,
                figure_data=figure_data,
            )


def build_outputs(
    pages: list[Page],
    out: str | Path,
    title: str,
    *,
    page_breaks: bool = False,
    page_separator: str = DEFAULT_PAGE_SEPARATOR,
    preserve_layout: bool = False,
    compress_images: bool = False,
    force_searchable_pdf: bool = False,
    _stage_dir: Path | None = None,
    _generated_scan_images: set[str] | None = None,
    _generated_assets: dict[str, str] | None = None,
    _verified_snapshots: Mapping[str, tuple[Path, str]] | None = None,
    _extra_protected_inputs: Sequence[Path] = (),
    _prior_manifest: _PriorManifest | None = None,
    profile: str | None = None,
    strict_fit: bool = False,
    xlsx: bool = False,
    figure_data: bool = False,
) -> Result:
    if profile not in (None, "legacy") and profile not in LAYOUT_PROFILES:
        raise ValueError(f"unknown layout profile {profile!r}; expected one of {LAYOUT_PROFILES} or None")
    out_dir = _prepare_output_dir(Path(out))
    _validate_page_and_asset_names(pages)
    _validate_output_subdirs(out_dir)

    protected_inputs = _protected_input_paths(pages, extra=_extra_protected_inputs)
    protected_index = _InputProtectionIndex(protected_inputs)
    for anc in _missing_ancestors(out_dir):
        _assert_not_input_collision(anc, protected_index)
    prior = (
        _prior_manifest
        if _prior_manifest is not None
        else (_load_prior_manifest(out_dir) if out_dir.is_dir() else _PriorManifest(exists=False, artifact_digests={}))
    )

    needs_searchable_pdf = any(
        (p.source is not None and (force_searchable_pdf or not p.source.has_text))
        or (p.source is None and force_searchable_pdf and p.image_path)
        for p in pages
    )
    early_roots = [
        "book.epub",
        "book.html",
        "book.md",
        "book.docx",
        "book.jsonl",
        "book.txt",
        "book.layout.json",
        "manifest.json",
    ]
    if needs_searchable_pdf:
        early_roots.append("searchable.pdf")
    if xlsx:
        early_roots.append("book.xlsx")
    if figure_data:
        early_roots.append("book.figures.json")
    if profile == "academic":
        early_roots.append("book.academic.json")
        early_roots.append("book.equations.json")
    for name in early_roots:
        _check_destination_ownership(out_dir / name, out_dir, prior, protected_index)
    for p in pages:
        _check_destination_ownership(out_dir / "pages" / f"{p.name}.json", out_dir, prior, protected_index)

    with contextlib.ExitStack() as stack:
        stack.enter_context(_managed_output_dir(out_dir, enabled=_stage_dir is None))
        if _stage_dir is not None:
            stage = _stage_dir
        else:
            stage = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=out_dir, prefix=".sirag-ocr-stage-")))
        stage_pages = stage / "pages"
        stage_assets = stage / "assets"
        stage_pages.mkdir(exist_ok=True)
        stage_assets.mkdir(exist_ok=True)
        asset_root = stage if _stage_dir is not None else out_dir

        verified_snapshots: dict[str, tuple[Path, str]] | None = None
        if needs_searchable_pdf:
            pdf_snap_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".sirag-ocr-pdfsnap-")))
            verified_snapshots = _ensure_verified_pdf_snapshots(pages, pdf_snap_dir, _verified_snapshots)
        elif figure_data:
            # The side-car reads the PDF text layer; verify snapshot hashes when source PDFs are
            # available, and degrade to honest "unreadable" records when an offline rebuild has no PDF.
            pdf_snap_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".sirag-ocr-pdfsnap-")))
            try:
                verified_snapshots = _ensure_verified_pdf_snapshots(pages, pdf_snap_dir, _verified_snapshots)
            except FileNotFoundError:
                verified_snapshots = None
        else:
            _verify_present_pdf_sources(pages, _verified_snapshots)

        fix_book(pages)
        for p in pages:
            (stage_pages / f"{p.name}.json").write_text(json.dumps(p.to_dict(), ensure_ascii=False), encoding="utf-8")

        is_academic = profile == "academic"
        effective_page_breaks = page_breaks or preserve_layout
        page_numbers = [p.page_number if p.page_number is not None else idx for idx, p in enumerate(pages, start=1)]
        renderer = BookRenderer(
            page_breaks=effective_page_breaks,
            preserve_layout=preserve_layout,
            academic_citations=is_academic,
        )
        chunks = renderer.render(pages)
        toc = table_of_contents(renderer.headings, len(chunks))
        used = {a.file for p in pages for a in p.assets}
        assets: dict[str, bytes] = {}
        for name in sorted(used):
            asset_path = asset_root / "assets" / name
            if asset_path.exists() or asset_path.is_symlink():
                _check_regular_read_target(asset_path)
                assets[name] = asset_path.read_bytes()

        write_epub(stage / "book.epub", title, chunks, toc, assets, compress_images=compress_images)
        if preserve_layout:
            spatial_layouts = analyze_book_layouts(pages)
            fit_report: list[dict] = []
            (stage / "book.html").write_text(render_spatial_html(title, spatial_layouts), encoding="utf-8")
            (stage / "book.docx").write_bytes(
                spatial_docx_bytes(
                    spatial_layouts,
                    title,
                    asset_root,
                    compress_images=compress_images,
                    fit_report=fit_report,
                    strict_fit=strict_fit,
                )
            )
            (stage / "book.layout.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "profile": profile or "legacy",
                        "strict_fit": strict_fit,
                        "pages": fit_report,
                        "overflow_pages": [p["page_index"] for p in fit_report if p["status"] == "overflow"],
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        else:
            if effective_page_breaks:
                body_html = "".join(
                    f'<div class="page-marker" data-page="{pnum}">صفحة {pnum}</div>\n{chunk}'
                    for pnum, chunk in zip(page_numbers, chunks)
                )
            else:
                body_html = "<hr/>".join(chunks)
            (stage / "book.html").write_text(html_document(title, body_html), encoding="utf-8")
            write_docx(
                stage / "book.docx",
                chunks,
                toc,
                title,
                asset_root,
                page_breaks=effective_page_breaks,
                page_numbers=page_numbers,
                preserve_layout=preserve_layout,
                compress_images=compress_images,
                stitch_tables=is_academic,
            )
        write_markdown(
            stage / "book.md",
            chunks,
            toc,
            title,
            page_breaks=effective_page_breaks,
            page_numbers=page_numbers,
            stitch_tables=is_academic,
        )
        if is_academic:
            pdf_sources: list[str] = sorted({p.source.pdf for p in pages if p.source is not None and p.source.pdf})
            sources_meta: dict[str, object] = {}
            for src_pdf in pdf_sources:
                snap = verified_snapshots.get(src_pdf) if verified_snapshots else None
                read_target = snap[0] if snap is not None else Path(src_pdf)
                sources_meta[Path(src_pdf).name] = extract_pdf_academic_metadata(read_target)
            (stage / "book.academic.json").write_text(
                json.dumps({"profile": "academic", "sources": sources_meta}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            eq_records: list[dict[str, object]] = []
            for p_idx, pg in enumerate(pages, start=1):
                for a in pg.assets:
                    if a.label == "formula" and a.raw_text.strip():
                        body_tex, eq_num = split_equation_number(a.raw_text.strip())
                        rec = EquationRecord(
                            id=f"eq_{p_idx:04d}_{len(eq_records)+1:03d}",
                            page=p_idx,
                            kind="digital_pdf" if a.source == "digital" else "display",
                            script=classify_equation_script(body_tex),
                            latex=a.raw_text.strip(),
                            mathml=latex_to_mathml(a.raw_text.strip(), display=True),
                            equation_number=eq_num,
                            confidence=float(a.score),
                            box=tuple(float(v) for v in a.box),
                            crop_file=a.file,
                        )
                        eq_records.append(rec.to_dict())
            (stage / "book.equations.json").write_text(
                json.dumps({"count": len(eq_records), "equations": eq_records}, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        write_jsonl(stage / "book.jsonl", pages)
        write_text(stage / "book.txt", pages, page_separator=page_separator)
        if xlsx:
            (stage / "book.xlsx").write_bytes(xlsx_bytes(xlsx_sheets_from_pages(pages)))
        if figure_data:
            figure_payload = build_figure_data(pages, pdf_snapshots=verified_snapshots)
            (stage / "book.figures.json").write_text(
                json.dumps(figure_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        staged_pdf = stage / "searchable.pdf"
        written = write_searchable_pdf(
            pages,
            stage_pages,
            staged_pdf,
            overwrite=True,
            force=force_searchable_pdf,
            _verified_snapshots=verified_snapshots,
        )

        # Build the complete owned artifact digest map for manifest.json (every generated file except manifest.json).
        curr_artifact_digests: dict[str, str] = {}
        if _generated_assets is not None:
            curr_artifact_digests.update(_generated_assets)
        else:
            page_ids = {p.name for p in pages}
            asset_stems = page_ids | {_safe_asset_stem(pid) for pid in page_ids}
            for name in sorted(used):
                rel = f"assets/{name}"
                expected_digest = prior.artifact_digests.get(rel)
                if expected_digest is None or not _is_generated_crop_for_stems(name, asset_stems):
                    continue
                asset_path = out_dir / "assets" / name
                if protected_index.colliding_source(asset_path) is not None:
                    continue
                try:
                    st = os.lstat(asset_path)
                except FileNotFoundError:
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if _file_sha256(asset_path) == expected_digest:
                    curr_artifact_digests[rel] = expected_digest

        for p in pages:
            page_rel = f"pages/{p.name}.json"
            curr_artifact_digests[page_rel] = _file_sha256(stage_pages / f"{p.name}.json")
            img_rel = f"pages/{p.name}.jpg"
            if (
                _generated_scan_images is not None
                and img_rel in _generated_scan_images
                and p.source is not None
                and p.source.scan
                and (stage_pages / f"{p.name}.jpg").exists()
            ):
                curr_artifact_digests[img_rel] = _file_sha256(stage_pages / f"{p.name}.jpg")
            elif _generated_scan_images is None and p.source is not None and p.source.scan:
                expected_img = prior.artifact_digests.get(img_rel)
                existing_img = out_dir / img_rel
                if expected_img is not None and protected_index.colliding_source(existing_img) is None:
                    try:
                        img_st = os.lstat(existing_img)
                    except FileNotFoundError:
                        img_st = None
                    if (
                        img_st is not None
                        and stat.S_ISREG(img_st.st_mode)
                        and _file_sha256(existing_img) == expected_img
                    ):
                        curr_artifact_digests[img_rel] = expected_img

        root_artifact_names = ["book.epub", "book.html", "book.md", "book.docx", "book.jsonl", "book.txt"]
        if preserve_layout:
            root_artifact_names.append("book.layout.json")
        if written:
            root_artifact_names.append("searchable.pdf")
        if xlsx:
            root_artifact_names.append("book.xlsx")
        if figure_data:
            root_artifact_names.append("book.figures.json")
        if is_academic:
            root_artifact_names.append("book.academic.json")
            root_artifact_names.append("book.equations.json")
        for name in root_artifact_names:
            curr_artifact_digests[name] = _file_sha256(stage / name)

        manifest: dict[str, object] = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "pages": [{"id": p.name, "source_name": p.source_name} for p in pages],
            "artifact_digests": dict(sorted(curr_artifact_digests.items())),
            "table_review": table_review_entries(pages),
        }
        manifest["manifest_sha256"] = _manifest_payload_sha256(manifest)
        (stage / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # Preflight every destination uniformly before promoting any file out of staging.
        _validate_output_subdirs(out_dir)
        direct_referenced_assets = (
            [p for name in sorted(used) if ((p := out_dir / "assets" / name).exists() or p.is_symlink())]
            if _stage_dir is None
            else []
        )
        promotion_protected = (
            _InputProtectionIndex([*protected_inputs, *direct_referenced_assets])
            if direct_referenced_assets
            else protected_index
        )
        promotions: list[tuple[Path, Path]] = []
        staged_asset_files = sorted(stage_assets.iterdir())
        for staged_asset in staged_asset_files:
            promotions.append((staged_asset, out_dir / "assets" / staged_asset.name))
        for staged_page in sorted(stage_pages.iterdir()):
            promotions.append((staged_page, out_dir / "pages" / staged_page.name))
        for name in root_artifact_names:
            promotions.append((stage / name, out_dir / name))
        promotions.append((stage / "manifest.json", out_dir / "manifest.json"))

        for _src_file, dst_file in promotions:
            _check_destination_ownership(dst_file, out_dir, prior, promotion_protected)

        _promote_staged_files(out_dir, stage, promotions, need_assets=bool(staged_asset_files))

    # Post-publication cleanup: retire only stale, unmodified converter-owned artifacts.
    stale_rels = set(prior.artifact_digests) - set(curr_artifact_digests)
    if stale_rels:
        try:
            referenced_asset_paths = [
                p for name in sorted(used) if ((p := out_dir / "assets" / name).exists() or p.is_symlink())
            ]
            retire_protected = (
                _InputProtectionIndex([*protected_inputs, *referenced_asset_paths])
                if referenced_asset_paths
                else protected_index
            )
            _retire_stale_artifacts(
                out_dir,
                stale_rels,
                prior.artifact_digests,
                retire_protected,
                referenced_assets={f"assets/{name}" for name in used},
            )
        except Exception as exc:
            log.warning("post-publication cleanup skipped in %s: %s", out_dir, exc)

    pdf_path = out_dir / "searchable.pdf"
    manifest_path = out_dir / "manifest.json"
    log.info("%s: %d pages, %d headings, %d searchable PDF pages", out_dir, len(pages), len(renderer.headings), written)
    return Result(
        out_dir / "book.epub",
        out_dir / "book.html",
        pdf_path if written else None,
        pages,
        out_dir / "book.md",
        out_dir / "book.docx",
        out_dir / "book.jsonl",
        out_dir / "book.txt",
        manifest_path,
        out_dir / "book.xlsx" if xlsx else None,
        out_dir / "book.figures.json" if figure_data else None,
    )


def load_pages(out_dir: str | Path) -> list[Page]:
    """Load cached pages in manifest order without probing source PDFs (page v1/v2 migration)."""
    out = Path(out_dir)
    manifest_path = out / "manifest.json"
    try:
        os.lstat(manifest_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"missing manifest.json in {out}; regenerate into a fresh output directory") from exc
    _check_regular_read_target(manifest_path)
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"manifest {manifest_path} is not valid JSON ({exc}); regenerate into a fresh output directory"
        ) from exc
    if not isinstance(data, dict):
        raise ValueError(f"manifest {manifest_path} must be a JSON object; regenerate into a fresh output directory")
    parsed_pages = _parse_manifest_pages(data, manifest_path)
    if not isinstance(data.get("artifact_digests"), dict):
        raise ValueError(
            f"missing or invalid artifact_digests in {manifest_path}; regenerate into a fresh output directory"
        )
    loaded: list[Page] = []
    for pid, _src_name in parsed_pages:
        page_path = out / "pages" / f"{pid}.json"
        _check_regular_read_target(page_path)
        try:
            rec = json.loads(page_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"page record {page_path} is not valid JSON ({exc}); regenerate into a fresh output directory"
            ) from exc
        page_obj = Page.from_dict(rec)
        if page_obj.name != pid:
            raise ValueError(
                f"page record {page_path} has name {page_obj.name!r}, expected {pid!r}; "
                "regenerate into a fresh output directory"
            )
        loaded.append(page_obj)
    return loaded
