"""Consensus re-labelling of the real anti-forgetting replay lines (replaces v1-only pseudo-labels).

``data/v2_clean/real_replay`` labels were produced by greedy decoding with ``v1.onnx`` alone, so
the model was trained to imitate v1 on those 2,844 real line crops. This tool decodes the same
line crops with several independent checkpoints (default: v1, v2_final and the cleaned retrain),
then keeps only labels that are supported by a model consensus:

- **unanimous**: every model that produced a non-empty prediction agrees on the same label.
- **anchor majority**: the anchor model (default ``v2_final``) and at least one other model agree.
- **other majority** (two non-anchor models agree against the anchor): accepted only when the
  majority mean confidence beats the anchor confidence by ``--disagree-margin`` and is at least
  ``--min-majority-conf``; otherwise the row is dropped as contested.
- No majority / all-different / empty rows are dropped.

All output labels are still filtered by the clean-pack rules (valid alphabet, Latin spacing
artifacts, duplicates, 5-gram leak gate against the audited holdout) and the source base-direction
override column (0/1) is preserved. Inference results are cached so policy thresholds can be
re-evaluated without re-running ONNX.

Usage:
    python train/consensus_replay.py \
        --src data/v2_clean/real_replay --out data/v3_clean/real_replay \
        --model v1=checkpoints/v1.onnx --model v2_final=runs/v2_final/v2.onnx \
        --model clean=runs/v2_clean_short/sirag_ocr_v2_clean_fp16w.onnx \
        --anchor v2_final \
        --block-holdout data/v2_holdout_audited/dev data/v2_holdout_audited/test \
        --out-manifest data/v3_clean/real_replay_manifest.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from clean_v2_pack import (  # noqa: E402
    dedupe_rows,
    filter_rows,
    five_grams,
    load_blocked_ngrams,
    read_rows,
    write_split,
)

from sirag_ocr.alphabet import normalize_label  # noqa: E402
from sirag_ocr.ocr import SiragOCR  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decode_all(
    src: Path,
    rows: list[tuple[str, str, str | None]],
    models: list[tuple[str, Path]],
    cache_path: Path,
    force: bool = False,
) -> dict:
    """Run every ONNX model on every source crop; cache raw texts + confidences."""
    fingerprint = {
        "src": str(src),
        "labels_sha256": sha256_file(src / "labels.tsv"),
        "models": [{"name": n, "path": str(p), "sha256": sha256_file(p)} for n, p in models],
    }
    if cache_path.is_file() and not force:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached.get("fingerprint") == fingerprint:
            print(f"using cached predictions {cache_path}", flush=True)
            return cached
    images = [str(src / name) for name, _, _ in rows]
    outputs: dict[str, list[dict]] = {}
    for name, path in models:
        t0 = time.perf_counter()
        ocr = SiragOCR(str(path))
        recs = ocr.recognize(images, crop=True, split=False)
        outputs[name] = [{"text": normalize_label(r.text), "confidence": round(float(r.confidence), 5)} for r in recs]
        print(
            f"  decoded {len(recs)} crops with {name} ({ocr.version}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )
    cache = {"fingerprint": fingerprint, "rows": [r[0] for r in rows], "outputs": outputs}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return cache


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, default=Path("data/v2_clean/real_replay"))
    parser.add_argument("--out", type=Path, default=Path("data/v3_clean/real_replay"))
    parser.add_argument("--model", action="append", required=True, help="name=path.onnx (repeatable, >=2 models)")
    parser.add_argument("--anchor", default="v2_final", help="anchor model name for majority tie-breaking")
    parser.add_argument("--cache-json", type=Path, default=Path("runs/v3_clean/consensus_predictions.json"))
    parser.add_argument("--force-decode", action="store_true")
    parser.add_argument("--disagree-margin", type=float, default=0.02)
    parser.add_argument("--min-majority-conf", type=float, default=0.90)
    parser.add_argument("--block-holdout", type=Path, nargs="*", default=[])
    parser.add_argument("--out-manifest", type=Path, default=Path("runs/v3_clean/consensus_manifest.json"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="report voting statistics without writing the split")
    args = parser.parse_args(argv)

    models: list[tuple[str, Path]] = []
    for item in args.model:
        name, sep, path = item.partition("=")
        if not sep or not Path(path).is_file():
            parser.error(f"--model must be name=existing_path, got {item!r}")
        models.append((name, Path(path)))
    if len(models) < 2:
        parser.error("consensus needs at least two --model entries")
    model_names = [n for n, _ in models]
    if args.anchor not in model_names:
        parser.error(f"--anchor {args.anchor!r} is not one of {model_names}")

    src = args.src
    rows = read_rows(src)
    if not rows:
        parser.error(f"no rows found in {src / 'labels.tsv'}")
    cache = decode_all(src, rows, models, args.cache_json, force=args.force_decode)
    preds = cache["outputs"]

    blocked, blocked_from = load_blocked_ngrams(args.block_holdout)
    accepted: list[tuple[str, str, str | None, str]] = []
    vote_stats: Counter[str] = Counter()
    votes_hist: Counter[int] = Counter()
    conf_stats: dict[str, list[float]] = {k: [] for k in ("accepted", "contested_dropped", "no_majority")}
    dropped_5gram = 0
    changed_from_old = 0

    for i, (fname, old_label, base) in enumerate(rows):
        labels: dict[str, str] = {}
        confs: dict[str, float] = {}
        for m in model_names:
            rec = preds[m][i]
            if rec["text"]:
                labels[m] = rec["text"]
                confs[m] = float(rec["confidence"])
        if len(labels) < 2:
            vote_stats["too_few_predictions"] += 1
            continue
        counts = Counter(labels.values())
        top_label, top_votes = counts.most_common(1)[0]
        votes_hist[top_votes] += 1
        support = [m for m in model_names if labels.get(m) == top_label]
        other_labels = [labels[m] for m in model_names if labels.get(m) != top_label]
        accepted_label: str | None = None
        reason = ""
        if top_votes == len(model_names):
            accepted_label, reason = top_label, "unanimous"
        elif top_votes >= 2 and top_votes > max((counts[o] for o in other_labels), default=0):
            if args.anchor in support:
                accepted_label, reason = top_label, "anchor_majority"
            else:
                maj_conf = sum(confs[m] for m in support) / len(support)
                anchor_conf = confs.get(args.anchor, 0.0)
                if maj_conf - anchor_conf >= args.disagree_margin and maj_conf >= args.min_majority_conf:
                    accepted_label, reason = top_label, "other_supermajority"
                else:
                    vote_stats["contested_anchor_disagreement"] += 1
                    conf_stats["contested_dropped"].append(maj_conf - anchor_conf)
                    continue
        else:
            vote_stats["no_majority"] += 1
            conf_stats["no_majority"].append(0.0)
            continue

        vote_stats[reason] += 1
        conf_stats["accepted"].append(sum(confs[m] for m in support) / len(support))
        if blocked and five_grams(accepted_label) & blocked:
            dropped_5gram += 1
            continue
        if normalize_label(accepted_label) != normalize_label(old_label):
            changed_from_old += 1
        accepted.append((fname, accepted_label, base, reason))

    # Validate labels and dedupe exactly like clean_v2_pack.
    raw_rows = [(name, text, base) for name, text, base, _ in accepted]
    filtered, filter_stats = filter_rows(raw_rows)
    kept, dedupe_stats = dedupe_rows(filtered, cap=1)

    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": str(src),
        "source_rows": len(rows),
        "models": [{"name": n, "path": str(p), "sha256": sha256_file(p)} for n, p in models],
        "anchor": args.anchor,
        "policy": {
            "unanimous": "all models agree",
            "anchor_majority": "anchor + at least one other model agree",
            "other_supermajority": (
                f"two non-anchor models agree against anchor only if mean confidence >= anchor + "
                f"{args.disagree_margin} and >= {args.min_majority_conf}"
            ),
            "drop": ["contested", "no_majority", "too_few_predictions", "5gram leak", "clean filters"],
        },
        "vote_stats": dict(vote_stats),
        "top_vote_histogram": {str(k): v for k, v in sorted(votes_hist.items())},
        "mean_confidence": {k: (round(sum(v) / len(v), 4) if v else None) for k, v in conf_stats.items()},
        "dropped_5gram": dropped_5gram,
        "dropped_5gram_from": blocked_from,
        "filter_dropped": filter_stats,
        "dedupe_dropped": dedupe_stats,
        "kept": len(kept),
        "keep_rate_pct": round(100.0 * len(kept) / max(1, len(rows)), 2),
        "base_override_rows": sum(1 for _, _, b in kept if b is not None),
        "labels_sha256": "",
        "old_label_changed_rows": changed_from_old,
    }

    args.out_manifest.parent.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    out = args.out
    if out.exists() and any(out.iterdir()):
        if not args.overwrite:
            parser.error(f"{out} already exists and is not empty; pass --overwrite")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, _, _ in kept:
        shutil.copy2(src / name, out / name)
    write_split(out, kept)
    manifest["labels_sha256"] = sha256_file(out / "labels.tsv")
    args.out_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"kept {len(kept)}/{len(rows)} rows ({manifest['keep_rate_pct']}%) -> {out}\n"
        f"votes={manifest['vote_stats']} filter_dropped={filter_stats} dedupe_dropped={dedupe_stats} "
        f"5gram_dropped={dropped_5gram}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
