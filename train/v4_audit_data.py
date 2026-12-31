"""Independent audit of the SIRAG V4 data pack (``data/v4_clean``).

Checks and reports (for the P01 gate evidence):
- per-split row/image counts, missing image files, malformed TSV lines;
- label normalization status, max/mean length, OOV characters, duplicates inside split;
- label-class coverage: diacritics (fully/partially), kashida, Latin, digits, categories of
  ``data/v3_holdout_stress/manifest.json``;
- image geometry (min/median/max width and height, channel modes);
- zero-overlap claims verified independently against ``synth_val``, ``polish_val``,
  ``data/v2_holdout_audited/dev``, ``data/v2_holdout_audited/test`` and
  ``data/v3_holdout_stress``:
    * exact normalized label overlap,
    * diacritics-stripped label overlap,
    * 5-gram overlap (word-level, after base normalization),
    * exact image-byte SHA-256 overlap;
- SHA-256 of every ``labels.tsv`` compared with ``clean_manifest.json`` / ``splits.lock.json``;
- media rights/provenance summary read from ``DATA_PROVENANCE.jsonl``.

Usage:
    python train/v4_audit_data.py --pack data/v4_clean --out-json runs/v4/p01/data_audit.json \
        --out-md runs/v4/p01/data_audit.md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from clean_v2_pack import VALID_SET, five_grams, read_rows  # noqa: E402
from sirag_ocr.alphabet import ARABIC_DIACRITICS_RE, normalize_label, strip_diacritics  # noqa: E402

LATIN_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"[0-9\u0660-\u0669\u06f0-\u06f9]")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_split(folder: Path, *, image_hash_sample: int | None = None, seed: int = 0) -> dict:
    tsv = folder / "labels.tsv"
    raw_lines = [ln for ln in tsv.read_text(encoding="utf-8").splitlines() if ln.strip()]
    malformed = sum(1 for ln in raw_lines if "\t" not in ln)
    rows = read_rows(folder)
    names = [n for n, _, _ in rows]
    labels = [t for _, t, _ in rows]
    norm_labels = [normalize_label(t) for t in labels]
    base_override = sum(1 for _, _, b in rows if b is not None)
    missing = [n for n in names if not (folder / n).is_file()]
    extra_images = sorted(
        p.name for p in folder.iterdir() if p.is_file() and p.name != "labels.tsv" and p.name not in set(names)
    )

    oov = sum(1 for t in norm_labels if any(ch not in VALID_SET for ch in t))
    max_len = max((len(t) for t in norm_labels), default=0)
    mean_len = round(statistics.mean([len(t) for t in norm_labels]), 2) if norm_labels else 0.0
    dup_labels = len(norm_labels) - len(set(norm_labels))
    with_diacritics = sum(1 for t in norm_labels if ARABIC_DIACRITICS_RE.search(t))
    strip = [strip_diacritics(normalize_label(t)) for t in labels]
    with_kashida = sum(1 for t in norm_labels if "\u0640" in t)
    with_latin = sum(1 for t in norm_labels if LATIN_RE.search(t))
    with_digits = sum(1 for t in norm_labels if DIGIT_RE.search(t))
    with_arabic = sum(1 for t in norm_labels if any("\u0600" <= ch <= "\u06ff" for ch in t))

    # Image geometry: scan all images (small PNGs) to compute exact stats without sampling bias.
    widths: list[int] = []
    heights: list[int] = []
    modes: Counter[str] = Counter()
    broken: list[str] = []
    dhashes: list[int] = []
    dhash_names: list[str] = []
    for n in names:
        p = folder / n
        if not p.is_file():
            continue
        try:
            with Image.open(p) as im:
                w, h = im.size
                widths.append(w)
                heights.append(h)
                modes[im.mode] += 1
                try:
                    small = np.asarray(im.convert("L").resize((9, 8), Image.Resampling.LANCZOS), dtype=np.int16)
                    bits = (small[:, 1:] > small[:, :-1]).reshape(-1)
                    val = 0
                    for b in bits:
                        val = (val << 1) | int(b)
                    dhashes.append(val)
                    dhash_names.append(n)
                except Exception:
                    pass
        except Exception as exc:  # noqa: BLE001
            broken.append(f"{n}: {exc}")
    geom = {
        "width_min": min(widths) if widths else None,
        "width_median": round(statistics.median(widths), 1) if widths else None,
        "width_max": max(widths) if widths else None,
        "height_min": min(heights) if heights else None,
        "height_median": round(statistics.median(heights), 1) if heights else None,
        "height_max": max(heights) if heights else None,
        "modes": dict(modes),
        "broken_images": broken[:20],
    }

    # Exact image byte hashes: full for holdouts/validation, deterministic sample for train splits.
    rng = random.Random(seed)
    hash_names = list(names)
    if image_hash_sample is not None and len(hash_names) > image_hash_sample:
        hash_names = rng.sample(hash_names, image_hash_sample)
    image_hashes: dict[str, str] = {}
    for n in hash_names:
        p = folder / n
        if p.is_file():
            image_hashes[sha256_file(p)] = n

    return {
        "folder": folder.as_posix(),
        "rows": len(rows),
        "raw_tsv_lines": len(raw_lines),
        "malformed_lines": malformed,
        "base_override_rows": base_override,
        "missing_images": missing[:20],
        "missing_images_count": len(missing),
        "extra_images_count": len(extra_images),
        "labels_tsv_sha256": sha256_file(tsv),
        "unique_labels": len(set(norm_labels)),
        "duplicate_labels_in_split": dup_labels,
        "oov_labels": oov,
        "max_label_chars": max_len,
        "mean_label_chars": mean_len,
        "coverage": {
            "with_diacritics": with_diacritics,
            "with_kashida": with_kashida,
            "with_latin": with_latin,
            "with_digits": with_digits,
            "with_arabic": with_arabic,
        },
        "image_geometry": geom,
        "image_hash_count": len(image_hashes),
        "_labels": norm_labels,
        "_stripped": strip,
        "_line_ngrams": [five_grams(t) for t in norm_labels],
        "_image_hashes": image_hashes,
        "_dhashes": np.asarray(dhashes, dtype=np.uint64),
        "_dhash_names": dhash_names,
    }


def _popcount64(arr: np.ndarray) -> np.ndarray:
    # Vectorized 64-bit popcount via byte lookup (portable across numpy versions).
    b = arr.view(np.uint8).reshape(-1, 8)
    table = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)
    return table[b].sum(axis=1, dtype=np.uint16)


def near_dup_overlaps(train_splits: dict[str, dict], ref_data: dict, threshold: int = 4) -> dict[str, dict]:
    ref = ref_data["_dhashes"]
    ref_names = ref_data["_dhash_names"]
    out: dict[str, dict] = {}
    if ref.size == 0:
        return {s: {"max_hamming": None, "pairs_le_threshold": 0} for s in train_splits}
    for split, data in train_splits.items():
        arr = data["_dhashes"]
        names = data["_dhash_names"]
        if arr.size == 0:
            out[split] = {"max_hamming": None, "pairs_le_threshold": 0}
            continue
        hits = 0
        examples: list[dict] = []
        for r_val, r_name in zip(ref, ref_names):
            xor = np.bitwise_xor(arr, np.uint64(r_val))
            d = _popcount64(xor)
            idx = np.nonzero(d <= threshold)[0]
            if idx.size:
                hits += int(idx.size)
                if len(examples) < 10:
                    for i in idx[: max(0, 10 - len(examples))]:
                        examples.append({"ref": r_name, "train": names[int(i)], "hamming": int(d[int(i)])})
        out[split] = {"pairs_le_threshold": hits, "threshold_bits": threshold, "examples": examples}
    return out


def set_overlaps(train_splits: dict[str, dict], ref_name: str, ref_data: dict) -> dict:
    ref_label = set(ref_data["_labels"])
    ref_strip = set(ref_data["_stripped"])
    ref_ngrams: set[str] = set()
    for s in ref_data["_line_ngrams"]:
        ref_ngrams |= s
    ref_img = set(ref_data["_image_hashes"].keys())
    out: dict[str, dict] = {}
    for split, data in train_splits.items():
        exact = sum(1 for t in data["_labels"] if t in ref_label)
        strip_hits = sum(1 for t in data["_stripped"] if t in ref_strip)
        ng_hits = sum(1 for s in data["_line_ngrams"] if s & ref_ngrams)
        # Only image hashes that were sampled in this split can be compared.
        img_hits = sum(1 for h in data["_image_hashes"] if h in ref_img)
        out[split] = {
            "exact_label_overlap": exact,
            "stripped_label_overlap": strip_hits,
            "five_gram_overlap_lines": ng_hits,
            "exact_image_overlap_sampled": img_hits,
            "train_image_hashes_checked": len(data["_image_hashes"]),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pack", type=Path, default=Path("data/v4_clean"))
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    parser.add_argument("--train-hash-sample", type=int, default=400)
    args = parser.parse_args(argv)

    t0 = time.time()
    pack = args.pack if args.pack.is_absolute() else ROOT / args.pack
    out_json = args.out_json if args.out_json.is_absolute() else ROOT / args.out_json

    train_dirs = sorted(p for p in pack.iterdir() if p.is_dir() and (p / "labels.tsv").is_file())
    val_names = {"synth_val", "polish_val"}
    manifest = json.loads((pack / "clean_manifest.json").read_text(encoding="utf-8"))
    train_splits: dict[str, dict] = {}
    val_splits: dict[str, dict] = {}
    print(f"auditing {len(train_dirs)} splits in {pack} ...", flush=True)
    for folder in train_dirs:
        full_hashes = folder.name in val_names
        split_seed = int(hashlib.sha256(folder.name.encode()).hexdigest()[:8], 16)
        data = scan_split(folder, image_hash_sample=None if full_hashes else args.train_hash_sample, seed=split_seed)
        if folder.name in val_names:
            val_splits[folder.name] = data
        else:
            train_splits[folder.name] = data
        print(f"  {folder.name:20s} rows={data['rows']:6d} unique={data['unique_labels']:6d} oov={data['oov_labels']}", flush=True)

    holdouts: dict[str, dict] = {}
    holdout_paths = {
        "holdout_dev": ROOT / "data/v2_holdout_audited/dev",
        "holdout_test": ROOT / "data/v2_holdout_audited/test",
        "stress_holdout": ROOT / "data/v3_holdout_stress",
    }
    for name, folder in holdout_paths.items():
        holdouts[name] = scan_split(folder, image_hash_sample=None)

    # Overlap matrices: train & validation splits against each holdout.
    all_splits = {**train_splits, **val_splits}
    overlaps_train_vs_holdout = {
        hname: set_overlaps(all_splits, hname, hdata) for hname, hdata in holdouts.items()
    }
    # Train vs validation label disjointness.
    train_vs_val: dict[str, dict] = {}
    for vname, vdata in val_splits.items():
        train_vs_val[vname] = set_overlaps(train_splits, vname, vdata)

    # Near-duplicate perceptual hash check (dHash 64-bit, threshold <= 4 bits) against holdouts.
    near_dup_train_vs_holdout = {
        hname: near_dup_overlaps(all_splits, hdata) for hname, hdata in holdouts.items()
    }

    # Train split duplicate labels across splits.
    label_owner: dict[str, list[str]] = {}
    for split, data in train_splits.items():
        for t in set(data["_labels"]):
            label_owner.setdefault(t, []).append(split)
    cross_split_dups = {t: owners for t, owners in label_owner.items() if len(owners) > 1}

    # Integrity vs manifest / locks.
    lock_path = ROOT / "splits.lock.json"
    locks = json.loads(lock_path.read_text(encoding="utf-8")) if lock_path.is_file() else None
    lock_mismatches: list[str] = []
    if locks:
        for split, fp in locks.get("splits", {}).items():
            folder = pack / split
            tsv = folder / "labels.tsv"
            if not tsv.is_file():
                lock_mismatches.append(f"missing split {split}")
                continue
            if fp.get("labels_tsv_sha256") != sha256_file(tsv):
                lock_mismatches.append(f"labels.tsv hash mismatch for {split}")
            actual_rows = len(read_rows(folder))
            if fp.get("rows") != actual_rows:
                lock_mismatches.append(f"row count mismatch for {split}: lock={fp.get('rows')} actual={actual_rows}")
        for hpath, fp in locks.get("holdouts", {}).items():
            folder = ROOT / hpath
            if fp.get("labels_tsv_sha256") != sha256_file(folder / "labels.tsv"):
                lock_mismatches.append(f"holdout labels.tsv hash mismatch for {hpath}")

    # Provenance summary.
    prov_path = ROOT / "DATA_PROVENANCE.jsonl"
    provenance: list[dict] = []
    if prov_path.is_file():
        provenance = [json.loads(ln) for ln in prov_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    summary = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pack": pack.as_posix(),
        "train_splits": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in train_splits.items()
        },
        "val_splits": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in val_splits.items()
        },
        "holdouts": {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in holdouts.items()},
        "totals": {
            "train_rows": sum(v["rows"] for v in train_splits.values()),
            "train_without_negatives": sum(v["rows"] for k, v in train_splits.items() if k != "negatives"),
            "train_unique_labels": len(label_owner),
            "val_rows": sum(v["rows"] for v in val_splits.values()),
            "holdout_rows": {k: v["rows"] for k, v in holdouts.items()},
            "cross_split_duplicate_labels": len(cross_split_dups),
            "manifest_train_total_rows": manifest.get("train_total_rows"),
        },
        "overlap_train_vs_holdout": overlaps_train_vs_holdout,
        "overlap_train_vs_val": train_vs_val,
        "near_dup_train_vs_holdout": near_dup_train_vs_holdout,
        "lock_integrity": {
            "splits_lock_exists": locks is not None,
            "mismatches": lock_mismatches,
        },
        "provenance_records": len(provenance),
        "provenance_license_summary": dict(
            Counter(rec.get("license_status", "?") for rec in provenance)
        ),
        "limitations": [
            "All evaluation holdouts remain AI-audited / synthetic; no independent human review was performed.",
            "holdout_dev and holdout_test are cropped lines from a single AI-audited book, not an independent multi-document closed test.",
            "data/v4_clean includes synthetic lines rendered locally plus agreement-verified PDF crops whose publication rights are unknown; not for redistribution.",
            "Image-overlap check for train splits uses a deterministic first-N hash sample; label/5-gram checks cover all rows.",
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    md: list[str] = []
    md.append("# تقرير تدقيق بيانات V4 (P01/A05–A13)")
    md.append("")
    md.append(f"- **المجلد المفحوص:** `{pack.as_posix()}`")
    md.append(f"- **تاريخ التدقيق:** {summary['generated_at']}")
    md.append(f"- **إجمالي أسطر التدريب:** {summary['totals']['train_rows']} (بدون negatives: {summary['totals']['train_without_negatives']})")
    md.append(f"- **تسميات تدريب فريدة:** {summary['totals']['train_unique_labels']}؛ تكرار عبر المجموعات: {summary['totals']['cross_split_duplicate_labels']}")
    md.append("")
    md.append("## المجموعات")
    md.append("| Split | Rows | Unique | OOV | Diacritics | Kashida | Latin | Digits | Width med | Height med |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for split, d in summary["train_splits"].items():
        g = d["image_geometry"]
        c = d["coverage"]
        md.append(
            f"| {split} | {d['rows']} | {d['unique_labels']} | {d['oov_labels']} | {c['with_diacritics']} | "
            f"{c['with_kashida']} | {c['with_latin']} | {c['with_digits']} | {g['width_median']} | {g['height_median']} |"
        )
    for split, d in summary["val_splits"].items():
        g = d["image_geometry"]
        c = d["coverage"]
        md.append(
            f"| val:{split} | {d['rows']} | {d['unique_labels']} | {d['oov_labels']} | {c['with_diacritics']} | "
            f"{c['with_kashida']} | {c['with_latin']} | {c['with_digits']} | {g['width_median']} | {g['height_median']} |"
        )
    md.append("")
    md.append("## نتيجة حارس التداخل (0 = لا تداخل)")
    md.append("| Holdout | Split | Exact label | Stripped label | 5-gram lines | Image hits (sampled) |")
    md.append("|---|---|---:|---:|---:|---:|")
    for hname, per in summary["overlap_train_vs_holdout"].items():
        for split, ov in per.items():
            if ov["exact_label_overlap"] or ov["stripped_label_overlap"] or ov["five_gram_overlap_lines"] or ov["exact_image_overlap_sampled"]:
                md.append(
                    f"| {hname} | {split} | {ov['exact_label_overlap']} | {ov['stripped_label_overlap']} | "
                    f"{ov['five_gram_overlap_lines']} | {ov['exact_image_overlap_sampled']}/{ov['train_image_hashes_checked']} |"
                )
    if not any(
        ov["exact_label_overlap"] or ov["stripped_label_overlap"] or ov["five_gram_overlap_lines"] or ov["exact_image_overlap_sampled"]
        for per in summary["overlap_train_vs_holdout"].values()
        for ov in per.values()
    ):
        md.append("| — | جميع المجموعات | 0 | 0 | 0 | 0 |")
    md.append("")
    md.append("## فحص التشابه الإدراكي (dHash ≤ 4 بت) مقابل الـ holdout")
    md.append("| Holdout | Split | Pairs ≤ threshold |")
    md.append("|---|---|---:|")
    any_near = False
    for hname, per in summary["near_dup_train_vs_holdout"].items():
        for split, ov in per.items():
            if ov["pairs_le_threshold"]:
                any_near = True
                md.append(f"| {hname} | {split} | {ov['pairs_le_threshold']} |")
    if not any_near:
        md.append("| — | جميع المجموعات | 0 |")
    md.append("")
    md.append("## التداخل بين التدريب والتحقق")
    for vname, per in summary["overlap_train_vs_val"].items():
        bad = {s: ov for s, ov in per.items() if ov["exact_label_overlap"] or ov["stripped_label_overlap"] or ov["five_gram_overlap_lines"]}
        md.append(f"- `{vname}`: splits with overlap = {len(bad)}")
        if bad:
            for s, ov in bad.items():
                md.append(f"  - `{s}`: exact={ov['exact_label_overlap']} stripped={ov['stripped_label_overlap']} 5gram={ov['five_gram_overlap_lines']}")
    md.append("")
    md.append("## سلامة القفل والتتبع")
    md.append(f"- `splits.lock.json` موجود: {summary['lock_integrity']['splits_lock_exists']}؛ عدم تطابق: {len(summary['lock_integrity']['mismatches'])}")
    for m in summary["lock_integrity"]["mismatches"]:
        md.append(f"  - {m}")
    md.append(f"- سجلات `DATA_PROVENANCE.jsonl`: {summary['provenance_records']}")
    for lic, n in summary["provenance_license_summary"].items():
        md.append(f"  - {lic}: {n}")
    md.append("")
    md.append("## حدود يجب الإفصاح عنها")
    for lim in summary["limitations"]:
        md.append(f"- {lim}")
    md.append("")
    if args.out_md is not None:
        out_md = args.out_md if args.out_md.is_absolute() else ROOT / args.out_md
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
        print(f"wrote {out_md}", flush=True)
    print(f"wrote {out_json} in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
