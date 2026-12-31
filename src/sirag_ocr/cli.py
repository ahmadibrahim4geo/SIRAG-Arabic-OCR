"""Command line interface for SiragOCR.

sirag-ocr book.pdf -o out/             whole book -> out/book.epub, book.docx, book.md, book.html, searchable.pdf
sirag-ocr book.pdf --workers 4         parallel multi-core whole-book conversion
sirag-ocr book.pdf --pages 1-20        some pages only
sirag-ocr line1.png line2.png          single text lines -> text
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from . import __version__
from .book.export import DEFAULT_PAGE_SEPARATOR
from .bundled import bundled_model_dir
from .ocr import DEFAULT_VERSION, SiragOCR

LINE_HELP = "images of single text lines are read as lines; PDFs (or --page images) are converted as books"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="sirag-ocr",
        description="SIRAG Arabic OCR — Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine.",
        epilog=LINE_HELP,
    )
    parser.add_argument("inputs", nargs="+", help="PDF files, page images, or line images")
    parser.add_argument("-o", "--out", type=Path, help="output folder for books (default: next to the first input)")
    parser.add_argument("--pages", help="PDF pages to convert, e.g. 1-20,25 (default: all)")
    parser.add_argument("--page", action="store_true", help="treat images as whole pages, not single lines")
    parser.add_argument("--line", action="store_true", help="force single-line OCR mode for cropped line images")
    parser.add_argument("--title", help="book title in the EPUB/DOCX (default: file name)")
    parser.add_argument(
        "--version",
        default=DEFAULT_VERSION,
        help=f"reader model version (e.g. v1, v1-int8; default: {DEFAULT_VERSION})",
    )
    parser.add_argument("--model", type=Path, help="path to a local reader .onnx model")
    parser.add_argument("--layout-model", type=Path, help="path to a local turath layout .onnx model")
    parser.add_argument("--model-dir", type=Path, help="directory containing local models/ and book/ ONNX files")
    parser.add_argument(
        "--workers", type=int, default=1, help="books: parallel worker processes for multi-core CPU conversion"
    )
    parser.add_argument(
        "--page-breaks",
        action="store_true",
        help="books: keep strict physical page boundaries in EPUB, DOCX, Markdown, and HTML",
    )
    parser.add_argument(
        "--preserve-layout",
        action="store_true",
        help="books: preserve 2-column pages, bilingual glossary tables, figure flow, and page boundaries",
    )
    parser.add_argument(
        "--profile",
        choices=("strict", "reflow", "visual", "academic"),
        default=None,
        help=(
            "books: layout profile. strict = 1:1 spatial pages, hybrid digital text, explicit failure on overflow; "
            "reflow = classic flowing layout; visual = page-preserving spatial layout; academic = researcher mode "
            "(cross-page paragraph stitching with [ص N] citations, hanging-indent bibliography, multi-page table "
            "stitching, and PDF bookmarks/DOIs in book.academic.json)."
        ),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help=(
            "books: durable per-page checkpoint directory (outside the source). Re-running the same "
            "command after Ctrl+C or failure resumes completed pages and publishes atomically."
        ),
    )
    parser.add_argument(
        "--compress-images",
        action="store_true",
        help="books: compress photographic figures as JPEG inside DOCX and EPUB to reduce file size",
    )
    parser.add_argument(
        "--xlsx",
        action="store_true",
        help="books: also export every table as an optional Excel workbook (book.xlsx)",
    )
    parser.add_argument(
        "--figure-data",
        action="store_true",
        help=(
            "books: write an optional independent book.figures.json side-car with explicitly visible "
            "figure/chart numbers and labels (never inferred; does not alter the document)"
        ),
    )
    parser.add_argument(
        "--force-searchable-pdf",
        action="store_true",
        help="books: always build searchable.pdf with clean Arabic OCR layer even if PDF has legacy text",
    )
    parser.add_argument(
        "--hybrid-digital",
        action="store_true",
        help=(
            "books: use 100%% lossless digital text on clean Word-exported PDFs, "
            "auto-falling back to OCR on scans/corrupted CMaps"
        ),
    )
    parser.add_argument(
        "--diacritics",
        choices=("preserve", "strip"),
        default="preserve",
        help="Arabic diacritics (tashkeel) handling: preserve (default) or strip",
    )
    parser.add_argument(
        "--page-separator",
        default=DEFAULT_PAGE_SEPARATOR,
        help="books: per-page separator template for book.txt (supports {page} and {printed_page}; empty disables)",
    )
    parser.add_argument("--no-crop", action="store_true", help="lines: do not auto-crop margins")
    parser.add_argument("--no-split", action="store_true", help="lines: read as one line without splitting")
    parser.add_argument(
        "--tta",
        action="store_true",
        help="lines: max-accuracy mode - average three contrast views per line (about 3x slower)",
    )
    parser.add_argument("--no-english", action="store_true", help="books: disable secondary English reader")
    parser.add_argument("-V", action="version", version=f"SIRAG Arabic OCR {__version__}")
    args = parser.parse_args(argv)

    if args.line:
        is_book = False
    elif args.page or any(Path(p).suffix.lower() == ".pdf" for p in args.inputs):
        is_book = True
    else:
        # Auto-detect full-page / screenshot / phone-photo images vs single cropped text lines.
        from .book.image_preprocess import looks_like_single_line

        is_book = any(
            Path(p).is_file() and not looks_like_single_line(p) for p in args.inputs
        )
    if is_book:
        return _book(args)
    ocr = _load_line_reader(args)
    texts = ocr.read_many(
        args.inputs, crop=not args.no_crop, split=not args.no_split, tta=bool(getattr(args, "tta", False))
    )
    for path, text in zip(args.inputs, texts):
        print(text if len(args.inputs) == 1 else f"{path}\t{text}")
    return 0


def _load_line_reader(args: argparse.Namespace) -> SiragOCR:
    model_dir = args.model_dir or bundled_model_dir()
    if not args.model and not model_dir:
        return SiragOCR.from_hub(args.version)
    lines_path: Path | None = None
    if model_dir:
        for candidate in (model_dir / "book" / "lines.onnx", model_dir / "lines.onnx"):
            if candidate.exists():
                lines_path = candidate
                break
    if args.model:
        return SiragOCR(args.model, lines=lines_path)
    for candidate in (
        model_dir / "models" / f"{args.version}.onnx",
        model_dir / f"{args.version}.onnx",
    ):
        if candidate.exists():
            return SiragOCR(candidate, lines=lines_path)
    raise FileNotFoundError(f"reader model '{args.version}.onnx' not found in {model_dir}")


def _book(args: argparse.Namespace) -> int:
    from .book.convert import convert, resolve_model_paths
    from .book.source import parse_page_range

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    first = Path(args.inputs[0])
    out = args.out or first.with_suffix("")
    pages = parse_page_range(args.pages) if args.pages is not None else None
    model_paths = resolve_model_paths(
        version=args.version,
        model_dir=args.model_dir,
        reader_path=args.model,
        layout_path=args.layout_model,
        english=not args.no_english,
    )

    def progress(k: int, page) -> None:
        print(f"\rpage {k + 1}: {page.name}", end="", file=sys.stderr, flush=True)

    from .book.convert import ConversionCancelled

    try:
        result = convert(
            args.inputs,
            out,
            pages=pages,
            title=args.title,
            model_paths=model_paths,
            workers=max(1, args.workers),
            page_breaks=args.page_breaks,
            page_separator=args.page_separator,
            preserve_layout=args.preserve_layout,
            compress_images=args.compress_images,
            force_searchable_pdf=args.force_searchable_pdf,
            hybrid_digital=args.hybrid_digital,
            diacritics_mode=args.diacritics,
            profile=args.profile,
            progress=progress,
            checkpoint_dir=args.checkpoint_dir,
            xlsx=args.xlsx,
            figure_data=args.figure_data,
        )
    except (KeyboardInterrupt, ConversionCancelled):
        print(file=sys.stderr)
        if args.checkpoint_dir is not None:
            print(
                f"interrupted; completed pages are saved in {args.checkpoint_dir} — rerun the same command to resume",
                file=sys.stderr,
            )
        else:
            print("interrupted; no files were published", file=sys.stderr)
        return 130
    print(file=sys.stderr)
    print(result.epub)
    print(result.docx)
    print(result.markdown)
    print(result.text)
    print(result.jsonl)
    if result.searchable_pdf:
        print(result.searchable_pdf)
    if result.xlsx:
        print(result.xlsx)
    if result.figure_data:
        print(result.figure_data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
