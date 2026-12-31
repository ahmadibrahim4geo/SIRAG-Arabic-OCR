"""Assemble the leak-checked SIRAG V4 training pack (``data/v4_clean``).

Layout:
- starts from ``data/v3_clean`` (already leak-gated training splits + identical validation splits),
- adds the new V4 staging splits from ``train/build_v4_data.py`` and the expanded real-PDF
  extraction from ``train/extract_pdf_lines.py``,
- applies the same authoritative gates as V3: holdout 5-gram blocking (dev + test + stress),
  val-disjoint labels, cross-split label dedupe, and cap-per-label,
- writes ``clean_manifest.json``, root ``DATA_PROVENANCE.jsonl`` and root ``splits.lock.json``.

Nothing in ``data/v2_*``, ``data/v3_*`` or the holdout directories is modified (hard links only).

Usage:
    python train/build_v4_pack.py --base data/v3_clean --staging data/v4_staging --out data/v4_clean \
        --block-holdout data/v2_holdout_audited/dev data/v2_holdout_audited/test data/v3_holdout_stress --overwrite
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from build_v3_pack import link_or_copy, process_train_split, sha256_file  # noqa: E402
from clean_v2_pack import load_blocked_ngrams, read_rows  # noqa: E402

from sirag_ocr.alphabet import normalize_label, strip_diacritics  # noqa: E402

BASE_SPLITS = [
    "synth_train",
    "polish_train",
    "real_replay",
    "negatives",
    "tashkeel_train",
    "hard_mixed_train",
    "synth_extra_train",
    "pdf_real_train",
]
NEW_SYNTH_SPLITS = [
    "v4_space_train",
    "v4_tashkeel_train",
    "v4_latin_train",
    "v4_numeric_train",
    "v4_kashida_train",
    "v4_glyph_train",
    "v4_general_train",
]


def split_fingerprint(folder: Path) -> dict:
    tsv = folder / "labels.tsv"
    rows = read_rows(folder)
    files = sorted(p.name for p in folder.iterdir() if p.is_file() and p.name != "labels.tsv")
    payload = "\n".join(f"{name}:{(folder / name).stat().st_size}" for name in files).encode("utf-8")
    return {
        "rows": len(rows),
        "image_files": len(files),
        "labels_tsv_sha256": sha256_file(tsv),
        "images_listing_sha256": hashlib.sha256(payload).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", type=Path, default=Path("data/v3_clean"))
    parser.add_argument("--staging", type=Path, default=Path("data/v4_staging"))
    parser.add_argument("--out", type=Path, default=Path("data/v4_clean"))
    parser.add_argument(
        "--block-holdout",
        type=Path,
        nargs="*",
        default=[
            Path("data/v2_holdout_audited/dev"),
            Path("data/v2_holdout_audited/test"),
            Path("data/v3_holdout_stress"),
        ],
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    for split in BASE_SPLITS + ["synth_val", "polish_val"]:
        if not (args.base / split / "labels.tsv").is_file():
            parser.error(f"missing base split: {args.base / split}")
    for split in NEW_SYNTH_SPLITS:
        if not (args.staging / split / "labels.tsv").is_file():
            parser.error(f"missing v4 staging split: {args.staging / split}")

    if args.out.exists() and any(args.out.iterdir()):
        if not args.overwrite:
            parser.error(f"{args.out} exists and is not empty; pass --overwrite")
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    blocked, blocked_from = load_blocked_ngrams(args.block_holdout)
    holdout_exact: set[str] = set()
    holdout_stripped: set[str] = set()
    for d in args.block_holdout:
        for _, text, _ in read_rows(d):
            nt = normalize_label(text)
            holdout_exact.add(nt)
            holdout_stripped.add(strip_diacritics(nt))
    print(
        f"5-gram leak gate: {len(blocked)} n-grams from {blocked_from}; "
        f"exact/stripped holdout labels: {len(holdout_exact)}/{len(holdout_stripped)}",
        flush=True,
    )

    manifest: dict = {
        "schema_version": 2,
        "cycle": "V4",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "base": str(args.base).replace("\\", "/"),
        "staging": str(args.staging).replace("\\", "/"),
        "rules": {
            "block_holdout": {"folders": [str(p).replace("\\", "/") for p in blocked_from], "n_5grams": len(blocked)},
            "val_disjoint": "new training rows whose normalized label appears in synth_val or polish_val are dropped",
            "base_train": "data/v3_clean training splits carried over byte-identical (already V3-gated)",
            "new_train": "V4 targeted synthetic splits cap 2/label and skipped if label exists in base or earlier V4 split",
            "real_pdf_v4": "new PDF line crops cap 1/label, agreement-verified by two checkpoints, skipped if label exists in base or V4 splits",
            "images": "hard-linked from base / staging when possible; sources untouched",
        },
        "val": {},
        "splits": {},
    }

    val_labels: set[str] = set()
    for split in ("synth_val", "polish_val"):
        src = args.base / split
        rows = read_rows(src)
        dst = args.out / split
        dst.mkdir(parents=True, exist_ok=True)
        for name, _, _ in rows:
            link_or_copy(src / name, dst / name)
        shutil.copy2(src / "labels.tsv", dst / "labels.tsv")
        labels = {normalize_label(t) for _, t, _ in rows}
        val_labels |= labels
        manifest["val"][split] = {"rows": len(rows), "unique_labels": len(labels)}
    print(f"validation: {manifest['val']}", flush=True)

    seen_labels: set[str] = set()
    total_train = 0
    total_real = 0

    # 1) Carry over all V3 training splits byte-identically (hard-link images, copy labels.tsv).
    for split in BASE_SPLITS:
        src = args.base / split
        dst = args.out / split
        dst.mkdir(parents=True, exist_ok=True)
        rows = read_rows(src)
        for name, _, _ in rows:
            link_or_copy(src / name, dst / name)
        shutil.copy2(src / "labels.tsv", dst / "labels.tsv")
        labels = {normalize_label(t) for _, t, _ in rows}
        seen_labels |= labels
        manifest["splits"][split] = {"loaded": len(rows), "kept": len(rows), "source": "v3_clean (carried over)"}
        total_train += len(rows)
        if split in ("real_replay", "pdf_real_train"):
            total_real += len(rows)
    print(f"carried over base splits: rows={total_train} unique_labels={len(seen_labels)}", flush=True)

    # 2) New V4 targeted synthetic splits with cross-split dedupe and 5-gram/val gates.
    for split in NEW_SYNTH_SPLITS:
        kept, stats, labels = process_train_split(
            args.staging / split,
            args.out / split,
            blocked=blocked,
            val_labels=val_labels,
            cap=2,
            skip_labels=seen_labels,
            skip_cross_split=True,
            extra_block_labels=holdout_exact,
            extra_block_stripped=holdout_stripped,
        )
        stats["source"] = "v4_staging (targeted synthetic)"
        manifest["splits"][split] = stats
        seen_labels |= labels
        total_train += kept
        print(f"  {split:18s} kept={kept} gate={stats.get('gate_dropped')} exact={stats.get('exact_block_dropped')} val={stats.get('val_overlap_dropped')} dup/cross={stats.get('cross_new_split_dropped')}", flush=True)

    # 3) Expanded real PDF line crops (optional).
    pdf_dir = args.staging / "pdf_real_train"
    if (pdf_dir / "labels.tsv").is_file():
        kept, stats, labels = process_train_split(
            pdf_dir,
            args.out / "pdf_real_train_v4",
            blocked=blocked,
            val_labels=val_labels,
            cap=1,
            skip_labels=seen_labels,
            skip_cross_split=True,
            extra_block_labels=holdout_exact,
            extra_block_stripped=holdout_stripped,
        )
        stats["source"] = "v4_staging pdf_real_train (expanded extraction)"
        manifest["splits"]["pdf_real_train_v4"] = stats
        manifest["pdf_real_extract_v4"] = {
            k: json.loads((pdf_dir / "extract_manifest.json").read_text(encoding="utf-8")).get(k)
            for k in (
                "pdf_dir",
                "models",
                "policy",
                "candidates_total",
                "reject_reasons",
                "verified_by_model",
                "accepted_before_caps",
                "accepted_after_caps",
                "by_pdf",
            )
        } if (pdf_dir / "extract_manifest.json").is_file() else None
        seen_labels |= labels
        total_train += kept
        total_real += kept
        print(f"  pdf_real_train_v4  kept={kept} gate={stats.get('gate_dropped')} exact={stats.get('exact_block_dropped')} val={stats.get('val_overlap_dropped')} cross={stats.get('cross_new_split_dropped')}", flush=True)
    else:
        print(f"optional {pdf_dir} missing; skipping expanded real PDF split", flush=True)

    gen_stats = args.staging / "v4_generation_stats.json"
    if gen_stats.is_file():
        manifest["generation_stats"] = json.loads(gen_stats.read_text(encoding="utf-8"))

    # per-split label hashes
    for split in manifest["splits"]:
        tsv = args.out / split / "labels.tsv"
        if tsv.is_file():
            manifest["splits"][split]["labels_sha256"] = sha256_file(tsv)
    manifest["train_total_rows"] = total_train
    manifest["train_total_without_negatives"] = total_train - manifest["splits"]["negatives"]["kept"]
    manifest["real_rows"] = total_real
    (args.out / "clean_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # 4) Freeze split fingerprints for all train/val/holdout sets.
    locks: dict = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pack": str(args.out).replace("\\", "/"),
        "splits": {},
        "holdouts": {},
    }
    for split in sorted(manifest["splits"]) + ["synth_val", "polish_val"]:
        locks["splits"][split] = split_fingerprint(args.out / split)
    for hp in [
        Path("data/v2_holdout_audited/dev"),
        Path("data/v2_holdout_audited/test"),
        Path("data/v3_holdout_stress"),
    ]:
        locks["holdouts"][hp.as_posix()] = split_fingerprint(hp)
    lock_text = json.dumps(locks, ensure_ascii=False, indent=2)
    (ROOT / "splits.lock.json").write_text(lock_text, encoding="utf-8")
    (args.out / "splits.lock.json").write_text(lock_text, encoding="utf-8")

    # 5) DATA_PROVENANCE.jsonl (one JSON object per source element/split).
    prov: list[dict] = []
    now = time.strftime("%Y-%m-%d", time.gmtime())

    def add(source: str, path: str, kind: str, license_status: str, usage: str, extra: dict | None = None) -> None:
        rec = {
            "date_accessed": now,
            "source": source,
            "path": path,
            "kind": kind,
            "license_status": license_status,
            "usage": usage,
        }
        if extra:
            rec.update(extra)
        prov.append(rec)

    for split in sorted(manifest["splits"]):
        st = manifest["splits"][split]
        if split.startswith("v4_"):
            src_name = "SIRAG V4 local synthetic generator (train/build_v4_data.py)"
            kind, lic = "synthetic_rendered_lines", "project-local generated; no external data fetched"
        elif split == "pdf_real_train_v4":
            src_name = "File Tisting (user-provided born-digital PDFs)"
            kind, lic = "real_pdf_line_crops", "unknown/local-user-provided; not for redistribution or publication"
        elif split in ("real_replay", "pdf_real_train"):
            src_name = "SIRAG V2/V3 prior cycle sources"
            kind, lic = "real_lines_prior_cycle", "see docs/V3_IMPROVEMENT_REPORT.md; local evaluation/training only"
        else:
            src_name = "SIRAG V2/V3 prior cycle synthetic/polish sources"
            kind, lic = "synthetic_prior_cycle", "project-local generated prior cycle"
        add(
            src_name,
            f"{args.out.as_posix()}/{split}",
            kind,
            lic,
            "train",
            {"rows": st["kept"], "labels_sha256": st.get("labels_sha256")},
        )
    for ds in ["synth_val", "polish_val"]:
        add("SIRAG V2/V3 validation split", f"{args.out.as_posix()}/{ds}", "validation_lines", "prior cycle", "validation/selection", {"rows": manifest["val"][ds]["rows"]})
    add("Audited real holdout (single book, AI-visual audit, not independent human)", "data/v2_holdout_audited/dev", "real_line_holdout", "evaluation only", "dev/selection", {"rows": 73})
    add("Audited real holdout (single book, AI-visual audit, not independent human)", "data/v2_holdout_audited/test", "real_line_holdout", "evaluation only", "closed test (limited reuse disclosed)", {"rows": 192})
    add("Synthetic stress benchmark (separate templates)", "data/v3_holdout_stress", "synthetic_holdout", "evaluation only", "diagnostic stress test", {"rows": 316})

    # Per-PDF provenance for the expanded real extraction.
    ext_manifest = pdf_dir / "extract_manifest.json"
    if ext_manifest.is_file():
        ext = json.loads(ext_manifest.read_text(encoding="utf-8"))
        for pdf_name, n in (ext.get("by_pdf") or {}).items():
            add(
                "File Tisting/" + pdf_name,
                "data/v4_staging/pdf_real_train",
                "born_digital_pdf",
                "unknown/local-user-provided; not for redistribution or publication",
                "train (agreement-verified line crops)",
                {"accepted_lines_before_pack_gate": n, "policy": ext.get("policy")},
            )
    with (ROOT / "DATA_PROVENANCE.jsonl").open("w", encoding="utf-8") as fh:
        for rec in prov:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"v4 pack assembled: train_total={total_train} without_neg={total_train - manifest['splits']['negatives']['kept']} real={total_real} -> {args.out}", flush=True)
    for name, st in manifest["splits"].items():
        print(f"  {name:18s} kept={st['kept']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
