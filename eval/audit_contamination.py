"""Full-suite training-data contamination audit across all locked benchmarks (4,222 external + Al-Ghayah-50).

Screens every locked benchmark item against a versioned, SHA-256-verified inventory of SiragOCR training sources:
  1. SiragOCR's ``base_text`` 5-word n-gram rule (matching ``data/build_corpus.py``).
  2. Nuqta's 50-character KITAB-normalized shingle rule (>= 50% shingle overlap), evaluated BOTH per
     training line AND across genuine ordered documents:
       - Numerically ordered same-page runs for TSV training files (fixing shuffled Stage 3 TSVs).
       - Pre-shuffle ordered Shamela/Tashkeela/Hindawi documents reconstructed via ``data/build_corpus.py``'s
         exact ``seed=42`` replay whenever ``corpus.txt`` matches the v1 SHA-256 (verified byte-for-byte;
         NEVER bridges unrelated shuffled lines).
  3. Book-level SiragOCR Hindawi training exposure from ``eval/hindawi_provenance.json`` (all 200 pages
     attributed across 29 books in shards 0–2: 50 from sampled shard-0 books including 4 exact chapters,
     150 from unsampled books, 0 unattributed).
  4. Word-boundary substring screening for short items (< 50 chars and < 5 words), preserved separately
     as a weaker sensitivity screen rather than silently discarded or conflated with primary overlap.

Separately tracks:
  - Active SiragOCR training sources (``corpus.txt``, ``stage2_train``, ``stage3_train``,
    ``v4_freococo``, ``v4_seemorg``)
  - Validation & unmerged stage source pools (``stage2_val``, ``stage3_val``, ``stage2_lines/*``, ``stage3_lines/*``)
  - v1 development exposure from ``eval/dev_ids.json`` (``previously_evaluated`` vs ``same_book_or_cluster``)
  - Nuqta's vendored ``excluded_ids.json`` (114 PATS text overlaps) AND dataset-level upstream disclosures
    from Nuqta's pinned README (``9274f2a``: 10+200+11+13=234 shared-source images) and paper
    (``arXiv:2612.03484`` pp. 6-8: 468 matches / 25 retained + Misraj 60 / KHATT 20 dev panels).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.run_sirag_ocr import (  # noqa: E402
    DATASET_GROUPS,
    DEFAULT_LOCK_PATH,
    atomic_write_json,
    load_lock,
    load_locked_references,
    sha256_file,
)
from eval.score_suite import DEFAULT_DEV_IDS_PATH, VENDOR_DIR, strip_markup_keep_cells  # noqa: E402
from eval.vendor.kitab_official import preprocess_arabic_text_ocr  # noqa: E402
from sirag_ocr.alphabet import base_text  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_HINDAWI_PROVENANCE_PATH = EVAL_DIR / "hindawi_provenance.json"
V1_CORPUS_SHA256 = "59401893693afae537247bfd3535ff38747526e2687e1f867f3443d472766ee5"

ACTIVE_TRAIN_SOURCES: tuple[tuple[str, str], ...] = (
    ("corpus.txt", "lines"),
    ("stage2_train/labels.tsv", "tsv"),
    ("stage3_train/labels.tsv", "tsv"),
    ("v4_freococo/labels.tsv", "tsv"),
    ("v4_seemorg/labels.tsv", "tsv"),
)
# Qari-OCR-0.4.0 training-text screen (Gate 3): the public Seemorg page corpus Qari's card cites.
QARI_SEEMORG_REPO = "seemorg/books-ocr"
QARI_SEEMORG_COMMIT = "ca9e2ab0f21eb0755db6144a3c015cb2b5d02abb"
QARI_SEEMORG_FILES_SHA256: dict[str, str] = {
    "finetune-data-0.json": "d434d1248f530d47d7f85ea8b9df57f1dc9eb2403dad0f3932d93ca894d73e75",
    "finetune-data-1.json": "649fc4ef01e46b5c3e0e3b3e7f66fb2af531321429d3e4b85486406e8f1a48d4",
    "finetune-data-2.json": "b76dd9ca58d45f688b832336383806cca45f3278214b1ffbf8c19d13193df568",
    "finetune-data-3.json": "7789fcd68426742533a2dfc2ea8ddf6c8d1b2486fdda83336dc2dd3a2bd31e89",
    "finetune-data-4.json": "95c6219eab2c56210dcfbd02eb5a1357e74dc363939a2de06a3abf403f6dc5f7",
}
_HTML_BLOCK_END = re.compile(r"</(?:p|h[1-6]|li|div|tr|td|th|blockquote)\s*>|<br\s*/?>", re.IGNORECASE)
_HTML_TAG = re.compile(r"<[^>]+>")

VAL_SOURCES: tuple[tuple[str, str], ...] = (
    ("stage2_val/labels.tsv", "tsv"),
    ("stage3_val/labels.tsv", "tsv"),
)
POOL_GLOBS: tuple[str, ...] = (
    "stage2_lines/*/labels.tsv",
    "stage3_lines/*/labels.tsv",
)

# Matches page prefix + numeric line index at end of filename (e.g., foo_r00096_000608.png -> ("foo_r00096", 608))
_PAGE_LINE_RE = re.compile(r"^(.*?)[_-](\d+)\.[A-Za-z0-9]+$")

# Upstream dataset-level overlap disclosures (pinned Nuqta README 9274f2a & paper arXiv:2612.03484 pp. 6-8)
NUQTA_UPSTREAM_DATASET_DISCLOSURES: dict[str, dict[str, Any]] = {
    "kitab_patsocr": {
        "text_excluded_ids_json": 114,
        "provenance_status": "item_level_text_exclusions_published",
        "note": (
            "114 PATS-OCR lines excluded via excluded_ids.json "
            "(>=50% 50-char shingle overlap with Nuqta synthetic/Wikisource data)."
        ),
    },
    "kitab_historicalbooks": {
        "readme_shared_source_images": 10,
        "retained_in_training": 10,
        "provenance_status": "all_source_images_in_nuqta_training",
        "note": (
            "Nuqta README (9274f2a: 10 shared-source) & paper (arXiv:2612.03484 §7) confirm all 10/10 "
            "HistoricalBooks source images entered training."
        ),
    },
    "kitab_khattparagraph": {
        "readme_shared_source_images": 200,
        "provenance_status": "shared_source_corpus_disclosed_without_item_ids",
        "note": (
            "Nuqta README (9274f2a) discloses historical source overlap across the 200 "
            "KHATT-paragraph images (part of the 234 shared-source count, separate from 114 PATS text exclusions)."
        ),
    },
    "kitab_khatt": {
        "readme_shared_source_images": 11,
        "dev_panel_items": 20,
        "provenance_status": "shared_source_and_dev_panel_disclosed",
        "note": (
            "Nuqta README (9274f2a) reports 11 shared-source KHATT-line images (without item IDs) and "
            "paper (arXiv:2612.03484 §7) discloses a 20-item KHATT dev panel."
        ),
    },
    "kitab_muharaf": {
        "readme_shared_source_images": 13,
        "retained_in_training": 15,
        "provenance_status": "retained_training_images_without_item_ids",
        "note": (
            "Nuqta README (9274f2a) reports 13 shared-source Muharaf images and paper "
            "(arXiv:2612.03484 §7) reports 15 retained Muharaf training images (item IDs not published)."
        ),
    },
    "misraj_dococr": {
        "dev_panel_items": 60,
        "provenance_status": "dev_panel_and_checkpoint_selection_disclosed",
        "note": (
            "Nuqta paper (arXiv:2612.03484 §7) discloses a 60-page Misraj dev panel and "
            "checkpoint selection using KITAB & Misraj scores."
        ),
    },
}


def _norm_words(text: str) -> list[str]:
    return [w for w in base_text(text).lower().split() if w]


def _word_5grams(text: str) -> set[tuple[str, ...]]:
    words = _norm_words(text)
    if len(words) < 5:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def _shingles_50(kitab_norm: str) -> set[str]:
    if len(kitab_norm) < 50:
        return set()
    return {kitab_norm[i : i + 50] for i in range(len(kitab_norm) - 49)}


def _reconstruct_v1_corpus_ordered_documents(corpus_path: Path) -> tuple[list[str], dict[str, Any]]:
    """Replay ``data/build_corpus.py`` (seed=42) to recover genuine pre-shuffle ordered documents for v1 corpus.txt.

    Verifies the replayed shuffled corpus matches ``corpus_path`` byte-for-byte before returning ordered
    document passages (within genuine Shamela / Tashkeela / Hindawi document boundaries — never crossing books).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from data.build_corpus import _clean_and_split, _synthesize_specialty_lines

    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != V1_CORPUS_SHA256:
        return [], {
            "attempted": False,
            "verified": False,
            "reason": f"corpus.txt SHA-256 ({corpus_sha}) does not match v1 Stage-1 corpus ({V1_CORPUS_SHA256})",
        }

    target = 250_000
    seed = 42
    rng = random.Random(seed)
    n_shamela = int(target * 0.35)
    n_tashkeela = int(target * 0.15)
    n_hindawi = int(target * 0.35)
    n_special = target - n_shamela - n_tashkeela - n_hindawi

    p_shamela = Path(
        hf_hub_download(
            "ReligiousLLMs/shamela_all_diacritized_fully",
            "data/train-00000-of-00008-c5f0411c0d575a99.parquet",
            revision="c19036c328af50471b114ba8a3cd47292c0a34a9",
            repo_type="dataset",
        )
    )
    p_tash = Path(
        hf_hub_download(
            "arbml/tashkeelav2",
            "data/test-00000-of-00001-ffd46a42fa4bfebf.parquet",
            revision="25fed493dae0ac4918682e9baffe58a53630a751",
            repo_type="dataset",
        )
    )
    p_hind = Path(
        hf_hub_download(
            "alielfilali01/Hindawi-Books-dataset",
            "data/train-00000-of-00003-66985de4ae5a39e3.parquet",
            revision="3887016abbe64a46fb0f4aa2448f411dcafd561e",
            repo_type="dataset",
        )
    )

    ordered_docs: list[str] = []
    all_lines: list[str] = []

    # 1. Shamela ordered documents
    t_sh = pq.read_table(p_shamela, columns=["text"])
    idxs = list(range(len(t_sh)))
    rng.shuffle(idxs)
    sh_lines: list[str] = []
    for i in idxs:
        kept = _clean_and_split(t_sh["text"][i].as_py() or "", rng)
        rem = n_shamela - len(sh_lines)
        take = kept[:rem]
        if len(take) > 1:
            ordered_docs.append(" ".join(take))
        sh_lines.extend(take)
        if len(sh_lines) >= n_shamela:
            break
    all_lines.extend(sh_lines[:n_shamela])

    # 2. Tashkeela ordered documents
    t_ta = pq.read_table(p_tash, columns=["diacratized", "text"])
    idxs = list(range(len(t_ta)))
    rng.shuffle(idxs)
    ta_lines: list[str] = []
    for i in idxs:
        col = "diacratized" if rng.random() < 0.75 else "text"
        kept = _clean_and_split(t_ta[col][i].as_py() or "", rng)
        rem = n_tashkeela - len(ta_lines)
        take = kept[:rem]
        if len(take) > 1:
            ordered_docs.append(" ".join(take))
        ta_lines.extend(take)
        if len(ta_lines) >= n_tashkeela:
            break
    all_lines.extend(ta_lines[:n_tashkeela])

    # 3. Hindawi ordered chapters
    t_hi = pq.read_table(p_hind, columns=["ChapterText"])
    idxs = list(range(len(t_hi)))
    rng.shuffle(idxs)
    hi_lines: list[str] = []
    hi_chapters = 0
    for i in idxs:
        kept = _clean_and_split(t_hi["ChapterText"][i].as_py() or "", rng)
        rem = n_hindawi - len(hi_lines)
        take = kept[:rem]
        if take:
            hi_chapters += 1
        if len(take) > 1:
            ordered_docs.append(" ".join(take))
        hi_lines.extend(take)
        if len(hi_lines) >= n_hindawi:
            break
    all_lines.extend(hi_lines[:n_hindawi])

    # 4. Specialty lines + exact final shuffle verification
    special, _ = _synthesize_specialty_lines(all_lines, n_special, rng)
    all_lines.extend(special)
    rng.shuffle(all_lines)
    replay_sha = hashlib.sha256(("\n".join(all_lines) + "\n").encode("utf-8")).hexdigest()
    if replay_sha != corpus_sha:
        raise RuntimeError(
            f"Stage-1 corpus reconstruction hash mismatch: replayed {replay_sha} != corpus.txt {corpus_sha}"
        )

    meta = {
        "attempted": True,
        "verified": True,
        "seed": seed,
        "corpus_txt_sha256": corpus_sha,
        "replayed_sha256": replay_sha,
        "ordered_documents_reconstructed": len(ordered_docs),
        "hindawi_sampled_chapters": hi_chapters,
        "inputs": {
            "shamela_parquet": (
                "ReligiousLLMs/shamela_all_diacritized_fully:data/train-00000-of-00008-c5f0411c0d575a99.parquet"
            ),
            "shamela_sha256": sha256_file(p_shamela),
            "tashkeela_parquet": "arbml/tashkeelav2:data/test-00000-of-00001-ffd46a42fa4bfebf.parquet",
            "tashkeela_sha256": sha256_file(p_tash),
            "hindawi_parquet": (
                "alielfilali01/Hindawi-Books-dataset:data/train-00000-of-00003-66985de4ae5a39e3.parquet"
            ),
            "hindawi_sha256": sha256_file(p_hind),
        },
    }
    return ordered_docs, meta


def _iter_tsv_ordered_units(path: Path) -> Iterator[tuple[str, bool]]:
    """Yield ``(text, is_reconstructed_doc)`` for individual TSV lines AND numerically ordered same-page runs."""
    by_page: dict[str, list[tuple[int, str]]] = defaultdict(list)
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if "\t" not in line:
                continue
            img_rel, txt = line.split("\t", 1)
            txt = txt.strip()
            if not txt:
                continue
            yield txt, False
            fname = Path(img_rel).name
            m = _PAGE_LINE_RE.match(fname)
            if m:
                by_page[m.group(1)].append((int(m.group(2)), txt))

    for items in by_page.values():
        if len(items) <= 1:
            continue
        # Restore exact numeric line order (fixes shuffled Stage 3 TSVs) and split on gaps > 1.
        items.sort(key=lambda x: x[0])
        run: list[str] = [items[0][1]]
        prev_idx = items[0][0]
        for cur_idx, txt in items[1:]:
            if cur_idx - prev_idx <= 1:
                run.append(txt)
            else:
                if len(run) > 1:
                    yield " ".join(run), True
                run = [txt]
            prev_idx = cur_idx
        if len(run) > 1:
            yield " ".join(run), True


def _iter_source_units(path: Path, kind: str) -> Iterator[tuple[str, bool]]:
    if kind == "lines":
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                s = line.strip()
                if s:
                    yield s, False
    elif kind == "tsv":
        yield from _iter_tsv_ordered_units(path)
    else:
        raise ValueError(f"unknown source kind {kind!r}")


def _scan_units_into(
    rel: str,
    units: Iterator[tuple[str, bool]],
    *,
    all_bench_5grams: set[tuple[str, ...]],
    first_words: set[str],
    all_bench_shingles: set[str],
    shingle_prefixes: set[str],
    short_word_tuples: dict[tuple[str, ...], list[str]],
    short_first_words: set[str],
    max_short_len: int,
    found_5g: dict[tuple[str, ...], set[str]],
    found_unit_sh: dict[str, set[str]],
    found_doc_sh: dict[str, set[str]],
    found_short_sub: dict[str, set[str]],
) -> int:
    count = 0
    for text, is_doc in units:
        count += 1
        words = _norm_words(text)
        n_w = len(words)
        if n_w >= 5:
            for i in range(n_w - 4):
                if words[i] in first_words:
                    ng = (words[i], words[i + 1], words[i + 2], words[i + 3], words[i + 4])
                    if ng in all_bench_5grams:
                        found_5g[ng].add(rel)

        kn = preprocess_arabic_text_ocr(text)
        if max_short_len > 0 and kn and not is_doc:
            kn_words = kn.split()
            n_kw = len(kn_words)
            for i, w in enumerate(kn_words):
                if w not in short_first_words:
                    continue
                upper = min(max_short_len, n_kw - i)
                for span in range(1, upper + 1):
                    tup = tuple(kn_words[i : i + span])
                    if tup in short_word_tuples:
                        for key in short_word_tuples[tup]:
                            found_short_sub[key].add(rel)

        n_kn = len(kn)
        if n_kn >= 50:
            for i in range(n_kn - 49):
                if kn[i : i + 12] in shingle_prefixes:
                    sh = kn[i : i + 50]
                    if sh in all_bench_shingles:
                        found_doc_sh[sh].add(rel)
                        if not is_doc:
                            found_unit_sh[sh].add(rel)
    return count


def _html_to_text(fragment: str) -> str:
    import html as html_lib

    return " ".join(html_lib.unescape(_HTML_TAG.sub(" ", fragment)).split())


def _iter_seemorg_units(seemorg_dir: Path) -> tuple[Iterator[tuple[str, bool]], dict[str, Any]]:
    """Verify the pinned Seemorg files, then yield per-paragraph/per-line units and per-page documents.

    Each page yields its reviewed HTML (``reviewedContent`` + ``reviewedFootnotes``) split into block-level
    units plus the whole reviewed page as one document, and the raw ``ocrOutput`` split into lines plus the
    whole OCR page as a second document (the two renderings are kept apart so no shingle spans both).
    """
    meta: dict[str, Any] = {
        "repo": QARI_SEEMORG_REPO,
        "commit": QARI_SEEMORG_COMMIT,
        "files_sha256": {},
        "pages": 0,
        "pages_without_reviewed_content": 0,
    }
    paths: list[Path] = []
    for name, expected in QARI_SEEMORG_FILES_SHA256.items():
        p = seemorg_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"missing pinned Seemorg file {p}")
        got = sha256_file(p)
        if got != expected:
            raise ValueError(f"Seemorg file {name} SHA-256 {got} != pinned {expected}")
        meta["files_sha256"][name] = got
        paths.append(p)

    def gen() -> Iterator[tuple[str, bool]]:
        for p in paths:
            for page in json.loads(p.read_text(encoding="utf-8")):
                meta["pages"] += 1
                reviewed = "".join(page.get(k) or "" for k in ("reviewedContent", "reviewedFootnotes"))
                if not reviewed:
                    meta["pages_without_reviewed_content"] += 1
                else:
                    for block in _HTML_BLOCK_END.split(reviewed):
                        t = _html_to_text(block)
                        if t:
                            yield t, False
                    doc = _html_to_text(reviewed)
                    if doc:
                        yield doc, True
                ocr = page.get("ocrOutput") or ""
                for line in ocr.splitlines():
                    if line.strip():
                        yield line.strip(), False
                if ocr.strip():
                    yield " ".join(ocr.split()), True

    return gen(), meta


def _scan_sources(
    sources: list[tuple[str, Path, str]],
    *,
    all_bench_5grams: set[tuple[str, ...]],
    first_words: set[str],
    all_bench_shingles: set[str],
    shingle_prefixes: set[str],
    short_word_tuples: dict[tuple[str, ...], list[str]],
    short_first_words: set[str],
    extra_ordered_docs: list[tuple[str, list[str]]] = (),
) -> tuple[dict[tuple[str, ...], set[str]], dict[str, set[str]], dict[str, set[str]], dict[str, set[str]], int]:
    """Stream training sources once for 5-grams, per-unit shingles, ordered-document shingles, and short substrings."""
    found_5g: dict[tuple[str, ...], set[str]] = defaultdict(set)
    found_unit_sh: dict[str, set[str]] = defaultdict(set)
    found_doc_sh: dict[str, set[str]] = defaultdict(set)
    found_short_sub: dict[str, set[str]] = defaultdict(set)
    max_short_len = max((len(t) for t in short_word_tuples), default=0)
    unit_count = 0

    for rel, path, kind in sources:
        unit_count += _scan_units_into(
            rel,
            _iter_source_units(path, kind),
            all_bench_5grams=all_bench_5grams,
            first_words=first_words,
            all_bench_shingles=all_bench_shingles,
            shingle_prefixes=shingle_prefixes,
            short_word_tuples=short_word_tuples,
            short_first_words=short_first_words,
            max_short_len=max_short_len,
            found_5g=found_5g,
            found_unit_sh=found_unit_sh,
            found_doc_sh=found_doc_sh,
            found_short_sub=found_short_sub,
        )

    for rel, docs in extra_ordered_docs:
        unit_count += _scan_units_into(
            rel,
            ((d, True) for d in docs),
            all_bench_5grams=all_bench_5grams,
            first_words=first_words,
            all_bench_shingles=all_bench_shingles,
            shingle_prefixes=shingle_prefixes,
            short_word_tuples=short_word_tuples,
            short_first_words=short_first_words,
            max_short_len=max_short_len,
            found_5g=found_5g,
            found_unit_sh=found_unit_sh,
            found_doc_sh=found_doc_sh,
            found_short_sub=found_short_sub,
        )

    return found_5g, found_unit_sh, found_doc_sh, found_short_sub, unit_count


def run_contamination_audit(
    *,
    lock: dict[str, Any],
    data_root: Path,
    dataset_names: list[str],
    data_dir: Path | None = None,
    dev_ids_path: Path = DEFAULT_DEV_IDS_PATH,
    hindawi_provenance_path: Path = DEFAULT_HINDAWI_PROVENANCE_PATH,
    allow_missing_sources: bool = False,
    reconstruct_corpus: bool = True,
    qari_seemorg_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit locked datasets against SiragOCR training sources, dev exposure, and competitor
    disclosures.
    """
    active_sources: list[tuple[str, Path, str]] = []
    missing_active: list[str] = []
    source_file_sha256: dict[str, str] = {}
    for rel, kind in ACTIVE_TRAIN_SOURCES:
        p = data_root / rel
        if p.is_file():
            active_sources.append((rel, p, kind))
            source_file_sha256[rel] = sha256_file(p)
        else:
            missing_active.append(rel)

    if missing_active and not allow_missing_sources:
        raise FileNotFoundError(
            f"missing required active SiragOCR training sources under {data_root}: {missing_active}. "
            "Pass --allow-missing-sources only for synthetic tests."
        )

    val_and_pool_sources: list[tuple[str, Path, str]] = []
    for rel, kind in VAL_SOURCES:
        p = data_root / rel
        if p.is_file():
            val_and_pool_sources.append((rel, p, kind))
            source_file_sha256[rel] = sha256_file(p)
    for pattern in POOL_GLOBS:
        for p in sorted(data_root.glob(pattern)):
            if p.is_file():
                rel = str(p.relative_to(data_root))
                val_and_pool_sources.append((rel, p, "tsv"))
                source_file_sha256[rel] = sha256_file(p)

    # Reconstruct genuine pre-shuffle ordered documents for v1 corpus.txt when SHA-256 matches
    extra_ordered_docs: list[tuple[str, list[str]]] = []
    corpus_recon_meta: dict[str, Any] = {"attempted": False, "verified": False}
    corpus_path = data_root / "corpus.txt"
    if reconstruct_corpus and corpus_path.is_file() and source_file_sha256.get("corpus.txt") == V1_CORPUS_SHA256:
        docs, corpus_recon_meta = _reconstruct_v1_corpus_ordered_documents(corpus_path)
        if docs:
            extra_ordered_docs.append(("corpus.txt (ordered pre-shuffle docs)", docs))

    nuqta_excluded_raw = json.loads((VENDOR_DIR / "nuqta_excluded_ids.json").read_text(encoding="utf-8"))
    nuqta_excluded = {k: set(v) for k, v in nuqta_excluded_raw.items() if not k.startswith("_")}
    dev_data = json.loads(dev_ids_path.read_text(encoding="utf-8")) if dev_ids_path.is_file() else {"datasets": {}}
    hindawi_prov: dict[str, Any] = {}
    if hindawi_provenance_path.is_file():
        hindawi_prov = json.loads(hindawi_provenance_path.read_text(encoding="utf-8"))
        source_file_sha256["eval/hindawi_provenance.json"] = sha256_file(hindawi_provenance_path)

    # 1. Pre-index every benchmark item's 5-grams, 50-char shingles, and short word sequences.
    item_meta: dict[str, dict[str, dict[str, Any]]] = {}
    all_bench_5grams: set[tuple[str, ...]] = set()
    all_bench_shingles: set[str] = set()
    short_word_tuples: dict[tuple[str, ...], list[str]] = defaultdict(list)

    for ds_name in dataset_names:
        spec = lock["datasets"][ds_name]
        refs = load_locked_references(ds_name, lock, data_dir=data_dir)
        ds_items: dict[str, dict[str, Any]] = {}
        for sid, raw_ref in refs.items():
            clean_ref = strip_markup_keep_cells(raw_ref) if spec["recipe"] == "misraj" else raw_ref
            ng5 = _word_5grams(clean_ref)
            kn = preprocess_arabic_text_ocr(clean_ref)
            sh50 = _shingles_50(kn)
            all_bench_5grams.update(ng5)
            all_bench_shingles.update(sh50)
            short_key = None
            if len(kn) < 50 and len(ng5) == 0 and kn:
                tup = tuple(kn.split())
                if tup:
                    short_key = f"{ds_name}/{sid}"
                    short_word_tuples[tup].append(short_key)
            ds_items[sid] = {"ng5": ng5, "sh50": sh50, "short_key": short_key}
        item_meta[ds_name] = ds_items

    first_words = {ng[0] for ng in all_bench_5grams}
    shingle_prefixes = {s[:12] for s in all_bench_shingles}
    short_first_words = {tup[0] for tup in short_word_tuples}

    # 2. Stream active training sources, then validation & stage source pools separately.
    a_5g, a_unit_sh, a_doc_sh, a_short, active_units = _scan_sources(
        active_sources,
        all_bench_5grams=all_bench_5grams,
        first_words=first_words,
        all_bench_shingles=all_bench_shingles,
        shingle_prefixes=shingle_prefixes,
        short_word_tuples=short_word_tuples,
        short_first_words=short_first_words,
        extra_ordered_docs=extra_ordered_docs,
    )
    p_5g, p_unit_sh, p_doc_sh, p_short, pool_units = _scan_sources(
        val_and_pool_sources,
        all_bench_5grams=all_bench_5grams,
        first_words=first_words,
        all_bench_shingles=all_bench_shingles,
        shingle_prefixes=shingle_prefixes,
        short_word_tuples=short_word_tuples,
        short_first_words=short_first_words,
    )

    # 2b. Optional competitor screen: Qari-OCR-0.4.0's public Seemorg training pages (same 5-gram /
    #     50-char-shingle rules as SiragOCR's active sources; short-substring rule not applied).
    q_5g: dict[tuple[str, ...], set[str]] = {}
    q_unit_sh: dict[str, set[str]] = {}
    q_doc_sh: dict[str, set[str]] = {}
    qari_meta: dict[str, Any] | None = None
    if qari_seemorg_dir is not None:
        q_units, qari_meta = _iter_seemorg_units(qari_seemorg_dir)
        q_5g = defaultdict(set)
        q_unit_sh = defaultdict(set)
        q_doc_sh = defaultdict(set)
        qari_meta["units_scanned"] = _scan_units_into(
            "seemorg/books-ocr",
            q_units,
            all_bench_5grams=all_bench_5grams,
            first_words=first_words,
            all_bench_shingles=all_bench_shingles,
            shingle_prefixes=shingle_prefixes,
            short_word_tuples={},
            short_first_words=set(),
            max_short_len=0,
            found_5g=q_5g,
            found_unit_sh=q_unit_sh,
            found_doc_sh=q_doc_sh,
            found_short_sub=defaultdict(set),
        )

    # 3. Aggregate per-dataset flags cleanly without conflating categories.
    results_by_ds: dict[str, Any] = {}
    for ds_name in dataset_names:
        ds_items = item_meta[ds_name]
        w_5g_ids: list[str] = []
        w_unit_sh_ids: list[str] = []
        w_doc_sh_ids: list[str] = []
        w_short_sub_ids: list[str] = []
        w_pool_short_ids: list[str] = []
        w_active_any_ids: list[str] = []
        w_pool_only_ids: list[str] = []
        active_src_counts: dict[str, int] = defaultdict(int)
        pool_src_counts: dict[str, int] = defaultdict(int)
        sample_hits: dict[str, dict[str, Any]] = {}

        for sid, info in ds_items.items():
            ng5: set[tuple[str, ...]] = info["ng5"]
            sh50: set[str] = info["sh50"]
            skey: str | None = info["short_key"]

            m_ng = [ng for ng in ng5 if ng in a_5g]
            m_ush = [sh for sh in sh50 if sh in a_unit_sh]
            m_dsh = [sh for sh in sh50 if sh in a_doc_sh]
            u_ratio = (len(m_ush) / len(sh50)) if sh50 else 0.0
            d_ratio = (len(m_dsh) / len(sh50)) if sh50 else 0.0

            is_5g = len(m_ng) > 0
            is_ush = bool(sh50) and u_ratio >= 0.50
            is_dsh = bool(sh50) and d_ratio >= 0.50
            is_short = skey is not None and skey in a_short
            is_pool_short = skey is not None and skey in p_short and not is_short

            if is_5g:
                w_5g_ids.append(sid)
            if is_ush:
                w_unit_sh_ids.append(sid)
            if is_dsh:
                w_doc_sh_ids.append(sid)
            if is_short:
                w_short_sub_ids.append(sid)
            if is_pool_short:
                w_pool_short_ids.append(sid)

            is_active_hit = is_5g or is_ush or is_dsh
            if is_active_hit:
                w_active_any_ids.append(sid)
                srcs: set[str] = set()
                for ng in m_ng:
                    srcs.update(a_5g[ng])
                for sh in m_dsh:
                    srcs.update(a_doc_sh[sh])
                for s in srcs:
                    active_src_counts[s] += 1
                sample_hits[sid] = {
                    "matched_5grams": len(m_ng),
                    "total_5grams": len(ng5),
                    "unit_shingle50_ratio": round(u_ratio, 4),
                    "ordered_doc_shingle50_ratio": round(d_ratio, 4),
                    "sources": sorted(srcs),
                }

            # Also check val + unmerged stage pools
            pm_ng = [ng for ng in ng5 if ng in p_5g]
            pm_dsh = [sh for sh in sh50 if sh in p_doc_sh]
            p_ratio = (len(pm_dsh) / len(sh50)) if sh50 else 0.0
            if (len(pm_ng) > 0 or (bool(sh50) and p_ratio >= 0.50)) and not is_active_hit:
                w_pool_only_ids.append(sid)
                psrcs: set[str] = set()
                for ng in pm_ng:
                    psrcs.update(p_5g[ng])
                for sh in pm_dsh:
                    psrcs.update(p_doc_sh[sh])
                for s in psrcs:
                    pool_src_counts[s] += 1

        # SiragOCR book-level Hindawi training exposure (README.md:129 + eval/hindawi_provenance.json)
        h_ds = hindawi_prov.get(ds_name, {})
        w_same_book_ids = sorted(set(h_ds.get("sampled_book_ids", [])) & set(ds_items.keys()))
        w_exact_ch_ids = sorted(set(h_ds.get("exact_sampled_chapter_ids", [])) & set(ds_items.keys()))
        w_unattr_ids = sorted(set(h_ds.get("unattributed_ids", [])) & set(ds_items.keys()))
        has_unresolved_sirag_ocr = bool(w_unattr_ids)

        upstream_disc = NUQTA_UPSTREAM_DATASET_DISCLOSURES.get(ds_name)
        whole_dataset_nuqta_train = bool(
            upstream_disc and upstream_disc.get("provenance_status") == "all_source_images_in_nuqta_training"
        )
        nuqta_text_ids = sorted(nuqta_excluded.get(ds_name, set()) & set(ds_items.keys()))
        nuqta_flagged_ids = sorted(ds_items.keys()) if whole_dataset_nuqta_train else nuqta_text_ids
        dev_info = dev_data.get("datasets", {}).get(ds_name, {})
        dev_ids = sorted(set(dev_info.get("dev_ids", [])) & set(ds_items.keys()))

        # Primary flagged IDs exclude active text, val/pool text, SiragOCR same-book training exposure,
        # Nuqta item-level exclusions, AND confirmed whole-dataset Nuqta training sets (HistoricalBooks 10/10).
        # Qari Seemorg screen (only when requested): any 5-gram hit OR >= 50% shingle overlap (unit or page).
        q_5g_ids: list[str] = []
        q_sh_ids: list[str] = []
        q_flagged_ids: list[str] = []
        if qari_meta is not None:
            for sid, info in ds_items.items():
                ng5 = info["ng5"]
                sh50 = info["sh50"]
                hit_5g = any(ng in q_5g for ng in ng5)
                u_ratio = (sum(1 for sh in sh50 if sh in q_unit_sh) / len(sh50)) if sh50 else 0.0
                d_ratio = (sum(1 for sh in sh50 if sh in q_doc_sh) / len(sh50)) if sh50 else 0.0
                hit_sh = bool(sh50) and (u_ratio >= 0.50 or d_ratio >= 0.50)
                if hit_5g:
                    q_5g_ids.append(sid)
                if hit_sh:
                    q_sh_ids.append(sid)
                if hit_5g or hit_sh:
                    q_flagged_ids.append(sid)

        w_all_text_ids = sorted(set(w_active_any_ids) | set(w_pool_only_ids))
        w_all_flagged_ids = sorted(set(w_all_text_ids) | set(w_same_book_ids))
        unflagged_ids = sorted(
            set(ds_items.keys()) - (set(w_all_flagged_ids) | set(nuqta_flagged_ids) | set(q_flagged_ids))
        )
        unflagged_incl_short_ids = sorted(set(unflagged_ids) - (set(w_short_sub_ids) | set(w_pool_short_ids)))

        has_unresolved_upstream = bool(
            upstream_disc
            and upstream_disc.get("provenance_status")
            in (
                "all_source_images_in_nuqta_training",
                "shared_source_corpus_disclosed_without_item_ids",
                "shared_source_and_dev_panel_disclosed",
                "retained_training_images_without_item_ids",
            )
        )
        has_dev_panel_disclosure = bool(upstream_disc and upstream_disc.get("dev_panel_items"))

        results_by_ds[ds_name] = {
            "total_items": len(ds_items),
            "sirag_ocr_active_5gram_hits": len(w_5g_ids),
            "sirag_ocr_active_unit_shingle50_hits": len(w_unit_sh_ids),
            "sirag_ocr_active_ordered_doc_shingle50_hits": len(w_doc_sh_ids),
            "sirag_ocr_active_short_substring_hits": len(w_short_sub_ids),
            "sirag_ocr_active_short_substring_ids": w_short_sub_ids,
            "sirag_ocr_pool_short_substring_hits": len(w_pool_short_ids),
            "sirag_ocr_pool_short_substring_ids": w_pool_short_ids,
            "sirag_ocr_active_flagged_count": len(w_active_any_ids),
            "sirag_ocr_active_flagged_ids": w_active_any_ids,
            "sirag_ocr_pool_or_val_only_count": len(w_pool_only_ids),
            "sirag_ocr_pool_or_val_only_ids": w_pool_only_ids,
            "sirag_ocr_exact_sampled_chapter_ids": w_exact_ch_ids,
            "sirag_ocr_same_book_training_count": len(w_same_book_ids),
            "sirag_ocr_same_book_training_ids": w_same_book_ids,
            "sirag_ocr_unattributed_source_book_count": len(w_unattr_ids),
            "sirag_ocr_text_flagged_ids": w_all_text_ids,
            "sirag_ocr_flagged_ids": w_all_flagged_ids,
            "sirag_ocr_active_source_counts": dict(sorted(active_src_counts.items())),
            "sirag_ocr_pool_source_counts": dict(sorted(pool_src_counts.items())),
            "sirag_ocr_dev_exposed_count": len(dev_ids),
            "nuqta_text_excluded_count": len(nuqta_text_ids),
            "nuqta_whole_dataset_training_exposure": whole_dataset_nuqta_train,
            "nuqta_flagged_ids": nuqta_flagged_ids,
            "qari_seemorg_5gram_hits": len(q_5g_ids),
            "qari_seemorg_shingle50_hits": len(q_sh_ids),
            "qari_flagged_count": len(q_flagged_ids),
            "qari_flagged_ids": sorted(q_flagged_ids),
            "nuqta_upstream_dataset_disclosure": upstream_disc,
            "has_unresolved_upstream_provenance": has_unresolved_upstream,
            "has_unresolved_sirag_ocr_provenance": has_unresolved_sirag_ocr,
            "has_unresolved_provenance": has_unresolved_upstream or has_unresolved_sirag_ocr,
            "has_dev_panel_disclosure": has_dev_panel_disclosure,
            "unflagged_by_available_screens_count": len(unflagged_ids),
            "unflagged_incl_short_substrings_count": len(unflagged_incl_short_ids),
            "sample_hit_details": dict(list(sample_hits.items())[:25]),
        }

    return {
        "schema_version": 3,
        "training_data_root": str(data_root),
        "audited_dataset_count": len(results_by_ds),
        "audited_total_items": sum(v["total_items"] for v in results_by_ds.values()),
        "active_sources_scanned": [rel for rel, _, _ in active_sources],
        "active_sources_missing": missing_active,
        "val_and_pool_sources_scanned": [rel for rel, _, _ in val_and_pool_sources],
        "source_file_sha256": dict(sorted(source_file_sha256.items())),
        "corpus_reconstruction": corpus_recon_meta,
        "active_units_scanned": active_units,
        "val_and_pool_units_scanned": pool_units,
        "model_provenance_disclosures": {
            "sirag_ocr_base_weights": (
                "SiragOCR v1 line reader warm-started from iw4p/ketab-ocr pytorch/v9.safetensors (NOTICE:13). "
                "The upstream Ketab OCR v9 Persian/Arabic base corpus is external and not available locally "
                "for n-gram screening."
            ),
            "sirag_ocr_layout_synthetic": (
                "data/synth_turath contains synthetic page layout bounding boxes only (no OCR line transcriptions); "
                "its generator draws text from data/corpus.txt which is screened above."
            ),
            "sirag_ocr_checkpoint_note": (
                "Published models/v1.onnx corresponds to the Stage 4 (v4) training iteration over "
                "corpus.txt + stage2_train + stage3_train + v4_freococo + v4_seemorg."
            ),
            "sirag_ocr_hindawi_note": (
                "Stage 1 corpus.txt drew 35% of its 250,000 lines from alielfilali01/Hindawi-Books-dataset shard 0 "
                "(354 sampled chapters across 258 books). Across all 3 Hindawi shards (build_hindawi_attribution.py), "
                "all 200 KITAB Hindawi pages are attributed to 29 books: 50 belong to sampled shard-0 books "
                "(4 from exact sampled chapters: :2, :12, :115, :158; 46 from other chapters of those books), "
                "55 belong to unsampled shard-0 books, and 95 belong to 17 books present only in shards 1–2."
            ),
        },
        "competitor_disclosures": {
            "nuqta_ocr": {
                "readme_commit": "9274f2a9b2aa95cb99bb1e7b4d4cc0de90a277c6",
                "pats_text_exclusions": 114,
                "readme_shared_source_kitab_images": 234,
                "readme_shared_source_breakdown": {
                    "kitab_historicalbooks": 10,
                    "kitab_khattparagraph": 200,
                    "kitab_khatt": 11,
                    "kitab_muharaf": 13,
                },
                "paper_arxiv": "2612.03484",
                "paper_source_image_matches": 468,
                "paper_removed_before_training": 443,
                "paper_retained_in_training": 25,
                "paper_dev_panel": "60 Misraj pages + 20 KHATT items; checkpoint selection used KITAB & Misraj scores.",
            },
            "qari_0_4_0": {
                "note": (
                    "Qari-OCR-0.4.0 training data includes ~45,000 Seemorg examples; "
                    "Seemorg-20 is therefore demoted to a disclosed legacy diagnostic."
                ),
                "seemorg_text_screen": qari_meta,
            },
        },
        "datasets": results_by_ds,
    }


def count_refusal_finish_reasons(run_dir: Path) -> dict[str, dict[str, int]]:
    """Per-dataset counts of cloud refusal finish reasons (e.g. Gemini ``RECITATION``) in a run directory."""
    out: dict[str, dict[str, int]] = {}
    for p in sorted(run_dir.glob("*.jsonl")):
        counts: dict[str, int] = defaultdict(int)
        n = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            n += 1
            fr = str(rec.get("finish_reason") or "").upper()
            if fr in ("RECITATION", "SAFETY") and not str(rec.get("hyp") or "").strip():
                counts[fr] += 1
        out[p.stem] = {"items": n, **dict(counts)}
    return out


def _recitation_lines(recitation: dict[str, Any] | None) -> list[str]:
    if not recitation:
        return []
    rows = recitation["datasets"]
    parts = [
        f"`{ds}` {c.get('RECITATION', 0)}/{c['items']}" for ds, c in sorted(rows.items()) if c.get("RECITATION", 0)
    ]
    return [
        f"- **Recitation-filter refusals ({recitation['model']}):** the API stopped with finish reason "
        "`RECITATION` and returned no text on "
        + ", ".join(parts)
        + ". These pages are scored as empty outputs. The flag alone shows neither that the model memorised "
        "these pages nor that their text is online; still, the model may have seen these books, so cloud-model "
        "scores on these sets are not clean-test evidence.",
    ]


def render_contamination_markdown(audit: dict[str, Any], recitation: dict[str, Any] | None = None) -> str:
    """Render ``CONTAMINATION.md`` separating text overlap, book/dev exposure, and upstream provenance."""
    total_items = int(audit.get("audited_total_items", sum(v["total_items"] for v in audit["datasets"].values())))
    n_sets = len(audit["datasets"])
    recon = audit.get("corpus_reconstruction", {})
    recon_note = (
        f"verified pre-shuffle replay (`{recon['replayed_sha256'][:12]}`, "
        f"{recon['ordered_documents_reconstructed']:,} ordered documents)"
        if recon.get("verified")
        else "per-line scan only (no v1 corpus replay)"
    )
    src_hashes = audit.get("source_file_sha256", {})
    active_list = ", ".join(
        f"`{s}` (`{src_hashes[s][:12]}`)" if s in src_hashes else f"`{s}`" for s in audit["active_sources_scanned"]
    )
    pool_list = ", ".join(
        f"`{s}` (`{src_hashes[s][:12]}`)" if s in src_hashes else f"`{s}`"
        for s in audit["val_and_pool_sources_scanned"]
    )

    qari_screen = audit.get("competitor_disclosures", {}).get("qari_0_4_0", {}).get("seemorg_text_screen")
    lines = [
        "# Benchmark Contamination, Dev Exposure & Provenance Audit",
        "",
        f"Screens **{total_items:,}** locked benchmark items across **{n_sets}** dataset(s) against",
        "SiragOCR's local training sources using BOTH SiragOCR's 5-word `base_text` n-gram rule AND Nuqta's",
        "50-character KITAB-normalized shingle rule (>= 50% overlap, evaluated per line and across genuine",
        "ordered documents — numerically ordered same-page TSV runs plus pre-shuffle reconstructed Stage-1",
        "corpus documents, never bridging unrelated shuffled lines).",
        "",
        "## Model & Source Provenance",
        "",
        f"- **Active SiragOCR training sources ({len(audit['active_sources_scanned'])}):** {active_list}",
        f"- **Stage-1 ordered corpus reconstruction:** {recon_note}",
        f"- **Validation & unmerged stage line pools ({len(audit['val_and_pool_sources_scanned'])}):** "
        + (pool_list or "none"),
        f"- **Base model warm start:** {audit['model_provenance_disclosures']['sirag_ocr_base_weights']}",
        f"- **Hindawi Stage-1 provenance:** {audit['model_provenance_disclosures']['sirag_ocr_hindawi_note']}",
        f"- **Synthetic layout data:** {audit['model_provenance_disclosures']['sirag_ocr_layout_synthetic']}",
        f"- **Checkpoint provenance:** {audit['model_provenance_disclosures']['sirag_ocr_checkpoint_note']}",
        "",
        "## Per-Dataset Overlap & Exposure Table",
        "",
        (
            "| Dataset | n | SiragOCR 5-gram | SiragOCR Shingle-50 (ordered doc) | SiragOCR Active Text | "
            "Val/Pool Only | SiragOCR Same-Book | SiragOCR Dev (`dev_ids`) | Nuqta Text Excl. | "
            + ("Qari Seemorg Text | " if qari_screen else "")
            + "Unflagged by Avail. Screens | Short (<50ch) Substring (weaker) |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|" + ("---:|" if qari_screen else "") + "---:|---:|",
    ]
    for ds_name, info in audit["datasets"].items():
        marks = ""
        if info.get("has_unresolved_provenance"):
            marks += " *"
        if info.get("has_dev_panel_disclosure"):
            marks += " †"
        short_tot = info["sirag_ocr_active_short_substring_hits"] + info.get("sirag_ocr_pool_short_substring_hits", 0)
        lines.append(
            f"| `{ds_name}` | {info['total_items']} | {info['sirag_ocr_active_5gram_hits']} | "
            f"{info['sirag_ocr_active_ordered_doc_shingle50_hits']} | {info['sirag_ocr_active_flagged_count']} | "
            f"{info['sirag_ocr_pool_or_val_only_count']} | {info.get('sirag_ocr_same_book_training_count', 0)} | "
            f"{info['sirag_ocr_dev_exposed_count']} | {info['nuqta_text_excluded_count']} | "
            + (f"{info.get('qari_flagged_count', 0)} | " if qari_screen else "")
            + f"{info['unflagged_by_available_screens_count']}{marks} | {short_tot} |"
        )

    lines.extend(
        [
            "",
            "*`*` Datasets marked with an asterisk have unresolved training-source provenance without complete",
            "item-level attribution (for Nuqta: HistoricalBooks 10/10 whole-dataset training exposure, KHATT-Para 200,",
            "KHATT-line 11, Muharaf 13–15; plus any dataset with unattributed SiragOCR source books).",
            'Therefore "Unflagged by Avail. Screens" removes every item flagged by the training-overlap screens',
            "available locally (including SiragOCR's 50 Hindawi sampled-book pages and Nuqta's 10/10 HistoricalBooks)",
            "and MUST NOT be read as proven zero-overlap for all models. It keeps items SiragOCR saw during",
            "development; the never-seen subsets in BENCHMARKS.md remove those.*",
            "",
            "*`†` Datasets marked with a dagger have disclosed Nuqta dev-panel / checkpoint-selection exposure",
            "(Misraj-DocOCR 60-page dev panel; KHATT 20-item dev panel).*",
            "",
            "*Short (<50ch, <5-word) substring hits are preserved as a separate weaker sensitivity screen",
            "(`unflagged_incl_short_substrings` in `scores.json`) rather than merged into primary text overlap,",
            "because common short Arabic words match generic training text by chance.*",
            "",
            "## Upstream Competitor Provenance Disclosures",
            "",
        ]
    )
    nq = audit["competitor_disclosures"]["nuqta_ocr"]
    bd = nq.get("readme_shared_source_breakdown", {})
    lines.extend(
        [
            f"- **Nuqta OCR (README `{nq['readme_commit'][:12]}` + paper arXiv:{nq['paper_arxiv']} pp. 6–8):**",
            f"  - Item-level text exclusions (`excluded_ids.json`): **{nq['pats_text_exclusions']}** PATS-OCR lines.",
            f"  - Shared-source KITAB images (README): **{nq['readme_shared_source_kitab_images']}** "
            f"({bd.get('kitab_historicalbooks', 10)} HistoricalBooks + "
            f"{bd.get('kitab_khattparagraph', 200)} KHATT-Para "
            f"+ {bd.get('kitab_khatt', 11)} KHATT-line + {bd.get('kitab_muharaf', 13)} Muharaf; "
            "separate from the 114 PATS text exclusions).",
            f"  - Source-image audit (paper): **{nq['paper_source_image_matches']}** matches "
            f"(**{nq['paper_removed_before_training']}** removed before training, "
            f"**{nq['paper_retained_in_training']}** retained: 10 HistoricalBooks + 15 Muharaf).",
            f"  - Dev panel & checkpoint selection: {nq['paper_dev_panel']}",
            f"- **Qari-OCR-0.4.0:** {audit['competitor_disclosures']['qari_0_4_0']['note']}",
            *(
                [
                    f"  - Text screen against `{qari_screen['repo']}@{qari_screen['commit'][:8]}` "
                    f"({qari_screen['pages']:,} pages, {qari_screen['units_scanned']:,} units/documents; reviewed "
                    "HTML and raw OCR text scanned separately) with the same 5-gram and >= 50% Shingle-50 rules as "
                    "SiragOCR's active sources (short-substring rule not applied). Flags are counted in the "
                    '"Qari Seemorg Text" column and removed by the `unflagged_qari_text` slice in `scores.json`.',
                ]
                if qari_screen
                else []
            ),
            *_recitation_lines(recitation),
            "",
            "### Per-Dataset Upstream Notes",
            "",
        ]
    )
    for ds_name, disc in NUQTA_UPSTREAM_DATASET_DISCLOSURES.items():
        lines.append(f"- **`{ds_name}`** (`{disc['provenance_status']}`): {disc['note']}")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# V4 local pack contamination extension (P01 / A13)
# ---------------------------------------------------------------------------
# Complements ``train/v4_audit_data.py`` (which already reports exact/stripped label,
# 5-word-gram and sampled image overlap) with:
#   * full (non-sampled) exact-byte SHA-256 and 64-bit dHash perceptual matching of
#     every train/val image against every holdout image;
#   * character-level Levenshtein near-match (>= 0.90 ratio) of labels WITH and
#     WITHOUT diacritics (blocked by normalized length so it stays tractable);
#   * short shared quote/sequence sensitivity screen (3-word sequences, explicitly
#     NOT leak proof on its own);
#   * cross-source label-copy matrix between training splits.
# Limitations: holdouts here are the small local AI-audited/synthetic sets; no
# external locked benchmark images are available locally for image-hash screening.

V4_DEFAULT_HOLDOUTS: dict[str, str] = {
    "holdout_dev": "data/v2_holdout_audited/dev",
    "holdout_test": "data/v2_holdout_audited/test",
    "stress_holdout": "data/v3_holdout_stress",
}


def _v4_read_rows(folder: Path) -> list[tuple[str, str]]:
    tsv = folder / "labels.tsv"
    rows: list[tuple[str, str]] = []
    for ln in tsv.read_text(encoding="utf-8").splitlines():
        if "\t" not in ln:
            continue
        parts = ln.split("\t")
        rows.append((parts[0], parts[1]))
    return rows


def _v4_dhash64(im: Any) -> int:
    import numpy as np
    from PIL import Image

    small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def _v4_scan_split(folder: Path, *, with_images: bool) -> dict[str, Any]:
    import hashlib

    import numpy as np
    from PIL import Image

    from sirag_ocr.alphabet import normalize_label, strip_diacritics

    rows = _v4_read_rows(folder)
    labels = [t for _, t in rows]
    norm_diac = [" ".join(normalize_label(t).split()) for t in labels]
    stripped = [" ".join(strip_diacritics(normalize_label(t)).split()) for t in labels]
    base_words = [tuple(base_text(t).lower().split()) for t in stripped]
    data: dict[str, Any] = {
        "folder": folder.as_posix(),
        "rows": len(rows),
        "names": [n for n, _ in rows],
        "diac_labels": norm_diac,
        "stripped_labels": stripped,
        "base_words": base_words,
        "exact_hashes": [],
        "dhashes": np.zeros(0, dtype=np.uint64),
        "image_names": [],
        "missing_images": 0,
        "broken_images": 0,
    }
    if not with_images:
        return data
    hashes: list[str] = []
    dhashes: list[int] = []
    names: list[str] = []
    for name, _text in rows:
        p = folder / name
        if not p.is_file():
            data["missing_images"] += 1
            continue
        try:
            raw = p.read_bytes()
            hashes.append(hashlib.sha256(raw).hexdigest())
            with Image.open(p) as im:
                dhashes.append(_v4_dhash64(im))
            names.append(name)
        except Exception:  # noqa: BLE001
            data["broken_images"] += 1
    data["exact_hashes"] = hashes
    data["dhashes"] = np.array(dhashes, dtype=np.uint64)
    data["image_names"] = names
    return data


def _v4_popcount_matrix(xor_matrix: "Any") -> "Any":
    import numpy as np

    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    raw = xor_matrix.view(np.uint8).reshape(xor_matrix.shape + (8,))
    return table[raw].sum(axis=-1)


def _v4_dhash_pairs(
    train: dict[str, Any],
    holdout: dict[str, Any],
    *,
    split_name: str,
    holdout_name: str,
    threshold: int = 4,
    max_samples: int = 10,
    chunk: int = 64,
) -> dict[str, Any]:
    import numpy as np

    t_dh = train["dhashes"]
    h_dh = holdout["dhashes"]
    t_names = train["image_names"]
    h_names = holdout["image_names"]
    pairs = 0
    samples: list[dict[str, Any]] = []
    if len(t_dh) and len(h_dh):
        for start in range(0, len(h_dh), chunk):
            h_chunk = h_dh[start : start + chunk]
            xor = np.bitwise_xor(t_dh[:, None], h_chunk[None, :])
            dist = _v4_popcount_matrix(xor)
            ti, hj = np.where(dist <= threshold)
            pairs += int(len(ti))
            if len(samples) < max_samples:
                order = np.argsort(dist[ti, hj])[: max_samples - len(samples)]
                for k in order:
                    a, b = int(ti[k]), int(hj[k])
                    samples.append(
                        {
                            "train_split": split_name,
                            "train_image": t_names[a],
                            "holdout": holdout_name,
                            "holdout_image": h_names[start + b],
                            "hamming_bits": int(dist[a, b]),
                        }
                    )
    return {"pairs_le_threshold": pairs, "threshold_bits": threshold, "samples": samples}


def _v4_levenshtein_near(
    train_items: list[tuple[str, str, str, str]],
    holdout_items: list[tuple[str, str, str]],
    *,
    min_ratio: float = 0.90,
) -> dict[str, Any]:
    """Blocked character-level near-text match.

    train_items: (split, name, diacritized_norm, stripped_norm)
    holdout_items: (holdout, name, stripped_norm)
    Returns pairs with stripped Levenshtein ratio >= min_ratio; also reports the
    diacritized ratio for the same pair.  The length bound is mathematically
    necessary for ratio >= min_ratio, so it cannot drop a true hit.
    """
    import bisect

    from Levenshtein import ratio as lev_ratio

    by_len: dict[int, list[tuple[str, str, str, str]]] = {}
    for item in train_items:
        by_len.setdefault(len(item[3]), []).append(item)
    lengths = sorted(by_len)
    low_factor = min_ratio / (2.0 - min_ratio)
    high_factor = (2.0 - min_ratio) / min_ratio
    checked = 0
    hits = 0
    hits_095 = 0
    examples: list[dict[str, Any]] = []
    by_holdout_split: dict[str, dict[str, int]] = {}
    for hname, name, h_text in holdout_items:
        lh = len(h_text)
        if lh == 0:
            continue
        lo = bisect.bisect_left(lengths, int(lh * low_factor) - 1)
        hi = bisect.bisect_right(lengths, int(lh * high_factor) + 1)
        pair_counts = by_holdout_split.setdefault(hname, {})
        for li in range(lo, hi):
            for split, tname, t_diac, t_text in by_len[lengths[li]]:
                checked += 1
                r = lev_ratio(h_text, t_text)
                if r >= min_ratio:
                    hits += 1
                    pair_counts[split] = pair_counts.get(split, 0) + 1
                    if r >= 0.95:
                        hits_095 += 1
                    if len(examples) < 15:
                        examples.append(
                            {
                                "train_split": split,
                                "train_name": tname,
                                "holdout": hname,
                                "holdout_name": name,
                                "stripped_ratio": round(float(r), 4),
                                "diacritized_ratio": round(float(lev_ratio(t_diac, t_text)), 4),
                                "train_text": t_text[:160],
                                "holdout_text": h_text[:160],
                            }
                        )
    return {
        "candidate_pairs_checked": checked,
        "pairs_ratio_ge_min": hits,
        "pairs_ratio_ge_095": hits_095,
        "min_ratio": min_ratio,
        "by_holdout_split": by_holdout_split,
        "examples": examples,
    }


def _v4_render_markdown(audit: dict[str, Any]) -> str:
    lines = [
        "# V4 local-pack contamination extension (P01 / A13)",
        "",
        f"- Pack: `{audit['pack']}`; generated {audit['generated_at']}",
        f"- Holdouts: {', '.join(audit['holdouts'])}",
        "- Scope: full-image SHA-256 + 64-bit dHash (Hamming <= 4) for EVERY image; "
        "character-level Levenshtein near-text (ratio >= 0.90) on labels with/without diacritics; "
        "3-word short-sequence sensitivity screen (NOT leak proof alone); cross-source label-copy matrix.",
        "- **Caveat:** holdouts are the small local AI-audited/synthetic sets; this is not a substitute "
        "for a closed >=30-document human-reviewed test set.",
        "",
        "## Per-split summary",
        "| Holdout | Split | Rows | Exact image SHA | dHash pairs <=4 | Stripped exact labels | Near labels >=0.90 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for hname, per in audit["per_holdout"].items():
        for split, row in per.items():
            lines.append(
                f"| {hname} | {split} | {row['rows']} | {row['exact_image_overlap']} | "
                f"{row['dhash_pairs_le_threshold']} | {row['stripped_exact_label_overlap']} | {row['near_label_pairs_ge_0_90']} |"
            )
    lines += [
        "",
        "## Short shared 3-word sequences (sensitivity only, not leak proof)",
        "| Holdout | Holdout lines sharing >=1 3-word sequence | Distinct shared 3-word sequences (sample cap) |",
        "|---|---:|---:|",
    ]
    for hname, row in audit["short_shared_sequences"].items():
        lines.append(
            f"| {hname} | {row['holdout_lines_with_shared_3gram']} | {row['shared_3grams_sampled']} |"
        )
    lines += [
        "",
        "## Near-text Levenshtein hits",
        f"- Candidate pairs checked: {audit['near_text']['candidate_pairs_checked']}; "
        f"pairs with stripped ratio >= 0.90: {audit['near_text']['pairs_ratio_ge_min']}; "
        f">= 0.95: {audit['near_text']['pairs_ratio_ge_095']}.",
    ]
    for ex in audit["near_text"]["examples"]:
        lines.append(
            f"  - `{ex['train_split']}/{ex['train_name']}` vs `{ex['holdout']}/{ex['holdout_name']}` "
            f"ratio={ex['stripped_ratio']} (diacritized {ex['diacritized_ratio']}): `{ex['train_text'][:70]}`"
        )
    lines += [
        "",
        "## Cross-source label copies among training splits (stripped exact)",
        "| Split A | Split B | Shared stripped labels |",
        "|---|---|---:|",
    ]
    copies = audit["cross_source_copies"]
    if copies:
        for row in copies:
            lines.append(f"| {row['split_a']} | {row['split_b']} | {row['shared_stripped_labels']} |")
    else:
        lines.append("| — | — | 0 |")
    lines += ["", "## dHash near-duplicate samples (all <=4 bits)"]
    any_samples = False
    for hname, row in audit["dhash_samples"].items():
        for s in row:
            any_samples = True
            lines.append(
                f"- {hname}: `{s['train_split']}/{s['train_image']}` ~ `{s['holdout_image']}` ({s['hamming_bits']} bits)"
            )
    if not any_samples:
        lines.append("- none")
    lines += ["", "## Limitations"]
    for lim in audit["limitations"]:
        lines.append(f"- {lim}")
    lines.append("")
    return "\n".join(lines)


def audit_v4_local_pack(
    pack: Path,
    *,
    holdout_root: Path | None = None,
    holdouts: dict[str, str] | None = None,
    dhash_threshold: int = 4,
    near_ratio: float = 0.90,
    with_images: bool = True,
) -> dict[str, Any]:
    import time

    pack = pack if pack.is_absolute() else REPO_ROOT / pack
    root = holdout_root or REPO_ROOT
    holdout_map = holdouts or V4_DEFAULT_HOLDOUTS
    val_names = {"synth_val", "polish_val"}
    split_dirs = sorted(p for p in pack.iterdir() if p.is_dir() and (p / "labels.tsv").is_file())
    scans: dict[str, dict[str, Any]] = {}
    for folder in split_dirs:
        print(f"[v4-a13] scanning {folder.name} ...", flush=True)
        scans[folder.name] = _v4_scan_split(folder, with_images=with_images)
    holdout_scans: dict[str, dict[str, Any]] = {}
    for hname, rel in holdout_map.items():
        folder = root / rel
        print(f"[v4-a13] scanning holdout {hname} ({rel}) ...", flush=True)
        holdout_scans[hname] = _v4_scan_split(folder, with_images=with_images)

    train_names = [n for n in scans if n not in val_names]
    val_names_present = [n for n in scans if n in val_names]

    # full image overlap + dhash near match
    per_holdout: dict[str, dict[str, Any]] = {}
    dhash_samples: dict[str, list[dict[str, Any]]] = {}
    all_scan_names = train_names + val_names_present
    holdout_sha = {h: set(hs["exact_hashes"]) for h, hs in holdout_scans.items()}
    for hname, hs in holdout_scans.items():
        per_holdout[hname] = {}
        samples: list[dict[str, Any]] = []
        for split in all_scan_names:
            st = scans[split]
            exact_img = len(set(st["exact_hashes"]) & holdout_sha[hname])
            dres = (
                _v4_dhash_pairs(
                    st,
                    hs,
                    split_name=split,
                    holdout_name=hname,
                    threshold=dhash_threshold,
                )
                if with_images
                else {"pairs_le_threshold": 0, "samples": []}
            )
            samples.extend(dres["samples"])
            t_stripped = st["stripped_labels"]
            h_stripped = hs["stripped_labels"]
            h_stripped_set = set(h_stripped)
            per_holdout[hname][split] = {
                "rows": st["rows"],
                "exact_image_overlap": exact_img,
                "dhash_pairs_le_threshold": dres["pairs_le_threshold"],
                "stripped_exact_label_overlap": sum(1 for x in t_stripped if x in h_stripped_set and x),
            }
        dhash_samples[hname] = samples

    # near-text matching (all split scans incl. val vs holdout; train items separated)
    train_items = [
        (split, name, d, s)
        for split in all_scan_names
        for name, d, s in zip(
            scans[split]["names"],
            scans[split]["diac_labels"],
            scans[split]["stripped_labels"],
        )
    ]
    holdout_items = [
        (hname, name, s)
        for hname, hs in holdout_scans.items()
        for name, s in zip(hs["names"], hs["stripped_labels"])
    ]
    print(f"[v4-a13] Levenshtein near-text screen ({len(holdout_items)} holdout lines x train labels) ...", flush=True)
    near = _v4_levenshtein_near(train_items, holdout_items, min_ratio=near_ratio)
    near_counts = near.get("by_holdout_split", {})
    for hname, per in per_holdout.items():
        for split, row in per.items():
            row["near_label_pairs_ge_0_90"] = int(near_counts.get(hname, {}).get(split, 0))
    near["note"] = (
        "Per-split near_label_pairs_ge_0_90 counts every pair with stripped Levenshtein ratio >= min_ratio; "
        "examples lists up to 15 pairs."
    )

    # short shared 3-word sequence sensitivity screen (pre-5-gram region)
    short_seq: dict[str, Any] = {}
    train_3grams: dict[tuple[str, str, str], str] = {}
    for split in all_scan_names:
        for words in scans[split]["base_words"]:
            for i in range(max(0, len(words) - 2)):
                tri = tuple(words[i : i + 3])
                train_3grams.setdefault(tri, split)
    for hname, hs in holdout_scans.items():
        lines_with = 0
        shared_tris: list[str] = []
        seen: set[tuple[str, str, str]] = set()
        for words in hs["base_words"]:
            hit = False
            for i in range(max(0, len(words) - 2)):
                tri = tuple(words[i : i + 3])
                if tri in train_3grams:
                    hit = True
                    if tri not in seen and len(shared_tris) < 25:
                        seen.add(tri)
                        shared_tris.append(" ".join(tri))
            if hit:
                lines_with += 1
        short_seq[hname] = {
            "holdout_lines_with_shared_3gram": lines_with,
            "holdout_rows": hs["rows"],
            "shared_3grams_sampled": len(shared_tris),
            "shared_3grams_sample": shared_tris,
            "sensitivity_only_not_leak_proof": True,
        }

    # cross-source copies among training splits (stripped exact)
    stripped_sets = {s: set(scans[s]["stripped_labels"]) - {""} for s in train_names}
    copies: list[dict[str, Any]] = []
    for i, a in enumerate(train_names):
        for b in train_names[i + 1 :]:
            shared = stripped_sets[a] & stripped_sets[b]
            if shared:
                copies.append(
                    {
                        "split_a": a,
                        "split_b": b,
                        "shared_stripped_labels": len(shared),
                        "examples": sorted(shared)[:5],
                    }
                )
    cross_total = sum(c["shared_stripped_labels"] for c in copies)

    audit = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pack": pack.as_posix(),
        "holdouts": {h: (root / rel).as_posix() for h, rel in holdout_map.items()},
        "image_checks": {
            "scope": "ALL images in ALL splits (no sampling)" if with_images else "disabled",
            "exact_sha256": "full file bytes",
            "perceptual": f"64-bit dHash (9x8 LANCZOS gradient), Hamming <= {dhash_threshold}",
            "images_in_pack": {s: len(scans[s]["exact_hashes"]) for s in all_scan_names},
            "images_in_holdouts": {h: len(hs["exact_hashes"]) for h, hs in holdout_scans.items()},
            "missing_images": {s: scans[s]["missing_images"] for s in all_scan_names},
            "broken_images": {s: scans[s]["broken_images"] for s in all_scan_names},
        },
        "per_holdout": per_holdout,
        "dhash_samples": dhash_samples,
        "near_text": near,
        "short_shared_sequences": short_seq,
        "cross_source_copies": copies,
        "cross_source_shared_stripped_labels_total": cross_total,
        "limitations": [
            "Holdouts are the small local AI-audited/synthetic sets (dev 73, test 192, stress 316 lines); no closed >=30-document human-reviewed set exists locally.",
            "No external locked benchmark data is present locally, so image-hash / near-text screens cover only the local holdouts.",
            "Short shared 3-word sequences are a sensitivity screen only and are NOT treated as leak proof.",
            "Character-level Levenshtein is computed on normalised labels; candidate pairs are length-blocked (necessary bound for ratio>=0.90).",
        ],
    }
    return audit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lock", type=Path, default=DEFAULT_LOCK_PATH)
    ap.add_argument("--data-root", type=Path, default=REPO_ROOT / "data", help="SiragOCR training data root")
    ap.add_argument("--dev-ids", type=Path, default=DEFAULT_DEV_IDS_PATH)
    ap.add_argument("--hindawi-provenance", type=Path, default=DEFAULT_HINDAWI_PROVENANCE_PATH)
    ap.add_argument("--data-dir", type=Path, help="optional local parquet mirror")
    ap.add_argument("--sets", nargs="+", default=["all"], help="groups or dataset names to audit")
    ap.add_argument("--allow-missing-sources", action="store_true", help="allow missing active sources (tests only)")
    ap.add_argument("--no-reconstruct-corpus", action="store_true", help="skip Stage-1 ordered corpus replay")
    ap.add_argument("--json-out", type=Path, help="output contamination_audit.json")
    ap.add_argument("--md-out", type=Path, help="optional output CONTAMINATION.md")
    ap.add_argument("--recitation-run-dir", type=Path, help="cloud run dir whose RECITATION refusals to report")
    ap.add_argument("--recitation-model", default="Gemini 3.8 Flash", help="display name for --recitation-run-dir")
    ap.add_argument(
        "--qari-seemorg-dir",
        type=Path,
        help=f"local {QARI_SEEMORG_REPO}@{QARI_SEEMORG_COMMIT[:8]} snapshot (5 pinned JSON files) for the Qari screen",
    )
    ap.add_argument(
        "--v4-pack",
        type=Path,
        help="run the V4 local-pack extension (A13: full image SHA/dHash, Levenshtein, short sequences, cross-source copies)",
    )
    ap.add_argument("--v4-out-json", type=Path, help="output JSON for the V4 local-pack extension")
    ap.add_argument("--v4-out-md", type=Path, help="optional markdown output for the V4 local-pack extension")
    ap.add_argument("--v4-holdout-root", type=Path, default=REPO_ROOT, help="root holding the default holdout paths")
    args = ap.parse_args(argv)
    if args.json_out is None and args.v4_pack is None:
        ap.error("--json-out is required unless --v4-pack is used")

    if args.json_out is not None:
        lock = load_lock(args.lock)
        names: list[str] = []
        for s in args.sets:
            for ds in DATASET_GROUPS.get(s, [s]):
                if ds not in names:
                    names.append(ds)

        audit = run_contamination_audit(
            lock=lock,
            data_root=args.data_root,
            dataset_names=names,
            data_dir=args.data_dir,
            dev_ids_path=args.dev_ids,
            hindawi_provenance_path=args.hindawi_provenance,
            allow_missing_sources=args.allow_missing_sources,
            reconstruct_corpus=not args.no_reconstruct_corpus,
            qari_seemorg_dir=args.qari_seemorg_dir,
        )
        atomic_write_json(args.json_out, audit)
        print(f"Saved {args.json_out}")
        if args.md_out is not None:
            recitation = None
            if args.recitation_run_dir is not None:
                recitation = {
                    "model": args.recitation_model,
                    "datasets": count_refusal_finish_reasons(args.recitation_run_dir),
                }
            md = render_contamination_markdown(audit, recitation)
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(md, encoding="utf-8")
            print(f"Saved {args.md_out}")

    if args.v4_pack is not None:
        v4_audit = audit_v4_local_pack(args.v4_pack, holdout_root=args.v4_holdout_root)
        out_json = args.v4_out_json or (
            (args.json_out.with_name("v4_contamination_extension.json")) if args.json_out is not None else None
        )
        if out_json is None:
            raise SystemExit("--v4-out-json is required with --v4-pack when --json-out is not given")
        atomic_write_json(out_json, v4_audit)
        print(f"Saved {out_json}")
        if args.v4_out_md is not None:
            args.v4_out_md.parent.mkdir(parents=True, exist_ok=True)
            args.v4_out_md.write_text(_v4_render_markdown(v4_audit), encoding="utf-8")
            print(f"Saved {args.v4_out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
