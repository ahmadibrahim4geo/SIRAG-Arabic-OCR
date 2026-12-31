"""Page image in, structured Arabic / turath page out.

1. lines      DBNet line detector boxes every text line
2. regions    RT-DETRv2 layout detector finds text, headings, footnotes, matn, sharh, marginalia, pictures, tables...
3. text       SiragOCR reads every line; mostly-Latin lines also run through the English fallback reader
4. layout     Rules + detector hints assign roles, reading order, paragraph starts, footnote rule & couplets
5. assets     Picture/table crops, SLANet+ table cells filled with SiragOCR's lines, linked captions
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import cv2
import numpy as np
from PIL import Image

from ..alphabet import ARABIC_WORD_RE, strip_diacritics
from ..ocr import Recognition, SiragOCR, flatten_alpha, to_luma_image
from . import decimals, rules
from .academic import detect_ruleless_footnotes
from .arabic_post import clean_arabic_text
from .confidence_repair import repair_academic_line
from .couplets import CoupletModel
from .digital_equations import extract_digital_equation_in_box
from .digital_figures import DigitalFigure, extract_digital_figures
from .digital_tables import extract_digital_tables
from .english import EnglishReader, looks_english, maybe_english
from .equations import decompose_visual_equation_crop, split_equation_number, unicode_expr_to_latex
from .footnotes import apply_separator_rule
from .geometry import Box, area, contains_center, intersection_area, iou, line_height
from .hybrid_digital import DigitalExtraction, extract_digital_page
from .layout_detector import LayoutDetector, Region
from .line_crop import line_crop
from .page import Asset, Line, Page, Source, infer_direction
from .roles import Role
from .table_grid import TableGrid
from .table_marks import local_marks, read_dashes
from .table_structure import reconcile_cells
from .tables import TableMark, TableModel, grid_table, table_cells
from .text_lines import TextLineDetector

log = logging.getLogger(__name__)

ASSET_LABELS = {"picture", "table", "formula", "ornament"}
ASSET_MIN_SCORE = 0.5
FIGURE_LABELS = {"picture"}
CODE_LINE = re.compile(r"^[\x20-\x7e“”’‘]*[=()\[\]{}:;#\"'][\x20-\x7e“”’‘]*$")
STATEMENT = re.compile(
    r"^[\x20-\x7e“”’‘]*(\w\s*[-+*/%]?=\s*\S|^\s*(import|from|def|class|return|#include|public|private)\b|;\s*$)"
    r"[\x20-\x7e“”’‘]*$"
)
NEVER_VERSE = {Role.CODE, Role.TABLE, Role.FIGURE_TEXT, Role.PAGE_NUMBER, Role.MARGINALIA}
REGION_ROLE = {
    "text": Role.BODY,
    "list_item": Role.BODY,
    "formula": Role.BODY,
    "code": Role.CODE,
    "section_header": Role.HEADING,
    "title": Role.HEADING,
    "page_header": Role.HEADER,
    "page_footer": Role.PAGE_NUMBER,
    "footnote": Role.FOOTNOTE,
    "caption": Role.CAPTION,
    "table": Role.TABLE,
    "picture": Role.FIGURE_TEXT,
    # SiragOCR classical turath layout classes
    "matn": Role.MATN,
    "sharh": Role.SHARH,
    "marginalia": Role.MARGINALIA,
}
WATERMARK_INK = (205, 235)
TEXT_PICTURE_LINES = 8
TEXT_PICTURE_SHARE = 0.6
SNIPPET_LINES = 8
TEXT_COVER = 0.5
TEXT_INK = 0.85
WHOLE_PAGE = 0.85
LETTERS = re.compile(r"[^\W\d_]{2,}")
DIGITS = "[0-9۰-۹٠-٩]+"
PAGE_OF = re.compile(
    rf"^[\s\-–—]*(?:(?:صفحة|صفحه|ص\.?|page)\s*{DIGITS}(?:\s*(?:من|از|of|/)\s*{DIGITS})?|"
    rf"{DIGITS}\s*(?:من|از|of)\s*{DIGITS})[\s\-–—]*$",
    re.IGNORECASE,
)
BARE_NUMBER = re.compile(rf"^[\s\-–—]*{DIGITS}[\s\-–—]*$")


@dataclass
class Models:
    reader: SiragOCR
    lines: TextLineDetector
    layout: LayoutDetector
    couplets: CoupletModel
    english: EnglishReader | None = None
    tables: TableModel | None = None


@dataclass
class AnalyzedPage:
    page: Page
    crops: dict[str, Image.Image | bytes]


@dataclass
class Detections:
    boxes: list[Box]
    texts: list[str]
    visuals: list[str]
    english: set[int]
    regions: list[Region]
    marks: dict[int, TableMark] = field(default_factory=dict)  # keyed by page line index
    digital_tables: list[TableGrid] = field(default_factory=list)  # pixel-space vector tables (A29)
    sources: list[str] = field(default_factory=list)  # per-line provenance: "digital" or "ocr" (A28)
    confidences: list[float | None] = field(default_factory=list)  # per-line reader confidence or null (A28)


def _overlaps_any_box(box: Box, accepted: list[Box]) -> bool:
    for a in accepted:
        if iou(box, a) >= 0.35 or contains_center(a, box):
            return True
    return False


def _dedupe_box_indices(boxes: list[Box], sources: list[str] | None = None) -> list[int]:
    """Kept box indices after geometric deduplication with source-id priority (A25).

    Digital text boxes win over OCR boxes on overlap; same-source duplicates are near-identical
    boxes (IoU >= 0.75) or mutually center-contained boxes.  Returned indices preserve original order.
    """
    def _src(i: int) -> str:
        return sources[i] if sources is not None and i < len(sources) else "ocr"

    priority = sorted(range(len(boxes)), key=lambda i: (0 if _src(i) == "digital" else 1, i))
    kept: list[int] = []
    for i in priority:
        b = boxes[i]
        duplicate = False
        for j in kept:
            a = boxes[j]
            cross_source = (_src(i) == "digital") != (_src(j) == "digital")
            if cross_source:
                duplicate = iou(b, a) >= 0.35 or contains_center(a, b) or contains_center(b, a)
            else:
                duplicate = iou(b, a) >= 0.75 or (contains_center(a, b) and contains_center(b, a))
            if duplicate:
                break
        if not duplicate:
            kept.append(i)
    return sorted(kept)


def _is_diacritic_only_text(text: str) -> bool:
    """True for a string made only of whitespace and Arabic combining diacritics (A25)."""
    return bool(text and text.strip()) and strip_diacritics(text).strip() == ""


def _drop_diacritic_only_detections(det: Detections) -> Detections:
    """Remove OCR/digital pseudo-lines whose text is only isolated diacritics (A25)."""
    keep = [i for i, text in enumerate(det.texts) if not _is_diacritic_only_text(text)]
    if len(keep) == len(det.boxes):
        return det
    remap = {old: new for new, old in enumerate(keep)}
    return Detections(
        boxes=[det.boxes[i] for i in keep],
        texts=[det.texts[i] for i in keep],
        visuals=[det.visuals[i] for i in keep],
        english={remap[i] for i in det.english if i in remap},
        regions=det.regions,
        marks={remap[old]: mark for old, mark in det.marks.items() if old in remap},
        digital_tables=list(det.digital_tables),
        sources=[det.sources[i] if i < len(det.sources) else "ocr" for i in keep],
        confidences=[det.confidences[i] if i < len(det.confidences) else None for i in keep],
    )


def _hybrid_detection(
    models: Models,
    gray: Image.Image,
    extraction: DigitalExtraction,
    diacritics_mode: str,
) -> Detections:
    """One source per block (A37/A38): keep healthy digital blocks, OCR only rejected regions."""
    pixels = np.asarray(gray)
    regions = models.layout.detect(gray.convert("RGB"))
    raw_d_boxes = list(extraction.boxes)
    d_keep = _dedupe_box_indices(raw_d_boxes)
    d_boxes = [raw_d_boxes[i] for i in d_keep]
    d_texts = [extraction.texts[i] for i in d_keep]
    det = Detections(
        boxes=list(d_boxes),
        texts=list(d_texts),
        visuals=list(d_texts),
        english=set(),
        regions=regions,
        sources=["digital"] * len(d_boxes),
        confidences=[1.0] * len(d_boxes),
    )
    if not extraction.rejected_boxes:
        return _drop_diacritic_only_detections(det)

    detected = models.lines.detect(pixels)
    ocr_boxes: list[Box] = [b for b in detected if not _overlaps_any_box(b, d_boxes)]
    for rb in extraction.rejected_boxes:
        if _overlaps_any_box(rb, d_boxes) or _overlaps_any_box(rb, ocr_boxes):
            continue
        if any(iou(rb, b) >= 0.4 or contains_center(b, rb) or contains_center(rb, b) for b in ocr_boxes):
            continue
        if detected and (rb[2] - rb[0]) < 1.3 * max(1.0, rb[3] - rb[1]):
            continue
        ocr_boxes.append(rb)
    ocr_boxes = [ocr_boxes[i] for i in _dedupe_box_indices(ocr_boxes)]
    if not ocr_boxes:
        return _drop_diacritic_only_detections(det)

    crops = [line_crop(pixels, b, neighbors=ocr_boxes) for b in ocr_boxes]
    reads = models.reader.recognize(crops, crop=False, split=False) if crops else []
    ocr = _read(models, ocr_boxes, regions, crops, reads)
    n_digital = len(d_boxes)
    ocr_texts = [clean_arabic_text(t, diacritics_mode=diacritics_mode) for t in ocr.texts]
    det = Detections(
        boxes=list(d_boxes) + list(ocr.boxes),
        texts=list(d_texts) + ocr_texts,
        visuals=list(d_texts) + list(ocr.visuals),
        english={n_digital + i for i in ocr.english},
        regions=regions,
        sources=["digital"] * n_digital + list(ocr.sources),
        confidences=[1.0] * n_digital + list(ocr.confidences),
    )
    if any(r.label == "table" and r.score >= ASSET_MIN_SCORE for r in regions):
        det = _table_readings(
            models.reader,
            pixels,
            det,
            crops=[None] * n_digital + list(crops),  # type: ignore[list-item]
            reads=[None] * n_digital + list(reads),  # type: ignore[list-item]
            frozen=set(range(n_digital)),
        )
    return _drop_diacritic_only_detections(det)


def _apply_digital_tables(det: Detections, tables: list[TableGrid]) -> Detections:
    """Attach vector tables and remove duplicate text detections that fall inside them."""
    if not tables:
        return det
    if not det.boxes:
        det.digital_tables = list(tables)
        return det
    keep: list[int] = []
    for i, box in enumerate(det.boxes):
        inside = False
        for grid in tables:
            if contains_center(grid.bbox, box):
                inside = True
                break
            inter = intersection_area(box, grid.bbox)
            if inter > 0 and inter >= 0.5 * max(1.0, area(box)):
                inside = True
                break
        if not inside:
            keep.append(i)
    if len(keep) == len(det.boxes):
        det.digital_tables = list(tables)
        return det
    remap = {old: new for new, old in enumerate(keep)}
    marks = {remap[old]: mark for old, mark in det.marks.items() if old in remap}
    english = {remap[old] for old in det.english if old in remap}
    return Detections(
        boxes=[det.boxes[i] for i in keep],
        texts=[det.texts[i] for i in keep],
        visuals=[det.visuals[i] for i in keep],
        english=english,
        regions=det.regions,
        marks=marks,
        digital_tables=list(tables),
        sources=[det.sources[i] if i < len(det.sources) else "ocr" for i in keep],
        confidences=[det.confidences[i] if i < len(det.confidences) else None for i in keep],
    )


def analyze_page(
    models: Models,
    name: str,
    image: Image.Image,
    source: Source | None = None,
    *,
    hybrid_digital: bool = False,
    diacritics_mode: str = "preserve",
    _pdf_snapshot: str | None = None,
) -> AnalyzedPage:
    image = flatten_alpha(image)
    gray = to_luma_image(image)
    det: Detections | None = None
    angle = 0
    pdf_file = (_pdf_snapshot or source.pdf) if source is not None else None
    # Geometry-first vector tables (A29): parse PDF rules/shading/char runs without OCR for any
    # non-scan PDF source, independently of whether healthy digital text is used for prose.
    digital_tables: list[TableGrid] = []
    table_extraction = None
    if source is not None and not source.scan and pdf_file:
        try:
            table_extraction = extract_digital_tables(pdf_file, source.index)
        except Exception as exc:  # noqa: BLE001 - optional evidence path must not break OCR fallback
            log.warning("digital table extraction skipped for %s page %s: %s", source.pdf, source.index, exc)
            table_extraction = None
        if (
            table_extraction is not None
            and table_extraction.tables
            and table_extraction.width_pt > 0
            and table_extraction.height_pt > 0
        ):
            sx = gray.width / table_extraction.width_pt
            sy = gray.height / table_extraction.height_pt
            try:
                digital_tables = [_mark_unreadable_cells(grid.scaled(sx, sy), gray) for grid in table_extraction.tables]
            except ValueError as exc:
                log.warning("digital table scaling failed for %s page %s: %s", source.pdf, source.index, exc)
                digital_tables = []

    if hybrid_digital and source is not None and not source.scan and pdf_file:
        extraction = extract_digital_page(
            pdf_file,
            source.index,
            source.scale,
            gray.width,
            gray.height,
            is_scan=source.scan,
            diacritics_mode=diacritics_mode,
        )
        if extraction is not None:
            det = _hybrid_detection(models, gray, extraction, diacritics_mode)

    if det is None:
        gray, boxes, angle = _auto_orient(models, gray)
        det = detect(models, gray, boxes=boxes)
        if diacritics_mode == "strip" or hybrid_digital:
            det.texts = [clean_arabic_text(t, diacritics_mode=diacritics_mode) for t in det.texts]

    if digital_tables and angle == 0:
        det = _apply_digital_tables(det, digital_tables)

    # Digital figures / shapes / maps (A35): preserve images and vector graphics independently
    # on non-scan PDF pages before any neural guess, using the PDF's own drawing operators.
    digital_figures: list[DigitalFigure] = []
    if angle == 0 and source is not None and not source.scan and pdf_file:
        try:
            table_boxes = (
                [t.bbox for t in table_extraction.tables] if table_extraction is not None else None
            )
            layout_frames = (
                [f.bbox for f in table_extraction.layout_frames] if table_extraction is not None else None
            )
            figure_extraction = extract_digital_figures(
                pdf_file,
                source.index,
                page_image=image,
                table_boxes=table_boxes,
                layout_frame_boxes=layout_frames,
            )
            digital_figures = list(figure_extraction.figures)
            for fig in digital_figures:
                log.info(
                    "digital figure %s page %s: origin=%s preservation=%s reason=%s box=%s",
                    name,
                    source.index,
                    fig.origin,
                    fig.preservation,
                    fig.reason,
                    tuple(round(v, 1) for v in fig.box_pt),
                )
        except Exception as exc:  # noqa: BLE001 - optional evidence path must not break OCR fallback
            log.warning("digital figure extraction skipped for %s page %s: %s", source.pdf, source.index, exc)
            digital_figures = []

    result = build_page(
        name, gray, det, models.couplets, source, models.tables, digital_figures=digital_figures
    )
    _populate_formula_assets(
        result.page,
        gray,
        models,
        pdf_file=pdf_file if (angle == 0 and source is not None and not source.scan) else None,
        page_index=source.index if source is not None else 0,
    )
    result.page.rotation = angle
    graph_asset_files = {
        a.file for a in result.page.assets if a.source == "digital" and a.label == "picture"
    }
    is_grayscale = image.mode in ("1", "L", "I", "F") or image.mode.startswith("I;16")
    if not is_grayscale:
        colour = image.convert("RGB")
        if angle == 90:
            colour = colour.transpose(Image.Transpose.ROTATE_90)
        elif angle == 270:
            colour = colour.transpose(Image.Transpose.ROTATE_270)
        preserved = {a.file: result.crops.get(a.file) for a in result.page.assets if a.file in graph_asset_files}
        recoloured = {
            a.file: colour.crop(asset_crop_box(a.box, colour.size))
            for a in result.page.assets
            if a.file not in graph_asset_files
        }
        # Digital figure assets already hold either original PDF bytes, lossless decoded PNGs or
        # crops rendered from this same colour page image; never re-crop/overwrite them.
        for file, crop in preserved.items():
            if crop is not None:
                recoloured[file] = crop
        result.crops = recoloured
    return result


def _auto_orient(models: Models, gray: Image.Image) -> tuple[Image.Image, list[Box], int]:
    """Detect 90°/270° sideways pages when initial line detection finds vertical/missing lines."""
    pixels = np.asarray(gray)
    boxes = models.lines.detect(pixels)
    ratios = [(b[2] - b[0]) / max(1.0, b[3] - b[1]) for b in boxes]
    tall_vertical = any((b[3] - b[1]) >= 120 and (b[2] - b[0]) / max(1.0, b[3] - b[1]) < 0.25 for b in boxes)
    suspicious = (
        tall_vertical
        or (bool(ratios) and float(np.median(ratios)) < 0.85)
        or (len(boxes) <= 2 and float((pixels < 200).mean()) > 0.015)
    )
    if not suspicious:
        return gray, boxes, 0

    def _probe(img: Image.Image, bxs: list[Box]) -> float:
        horiz = [b for b in bxs if (b[2] - b[0]) / max(1.0, b[3] - b[1]) >= 1.2]
        if not horiz:
            return 0.0
        arr = np.asarray(img)
        sample = sorted(horiz, key=lambda b: -(b[2] - b[0]))[:5]
        crops = [line_crop(arr, b, neighbors=bxs) for b in sample]
        reads = models.reader.recognize(crops, crop=False, split=False)
        return float(sum(len(r.text.strip()) * r.confidence for r in reads))

    base_score = _probe(gray, boxes)
    best_gray, best_boxes, best_angle, best_score = gray, boxes, 0, base_score
    for angle, xform in ((90, Image.Transpose.ROTATE_90), (270, Image.Transpose.ROTATE_270)):
        rot = gray.transpose(xform)
        rb = models.lines.detect(np.asarray(rot))
        if not any((b[2] - b[0]) / max(1.0, b[3] - b[1]) >= 1.2 for b in rb):
            continue
        sc = _probe(rot, rb)
        if sc >= 6.0 and sc > best_score and (base_score == 0.0 or sc > 1.5 * base_score):
            best_gray, best_boxes, best_angle, best_score = rot, rb, angle, sc
    return best_gray, best_boxes, best_angle


def _filtered_regions(det: Detections, gray: np.ndarray) -> tuple[list[Region], set[int]]:
    height, width = gray.shape
    texty = _text_pictures(det.regions, det.boxes, det.texts)
    prose_pics = {
        id(r)
        for r in det.regions
        if r.label in ("picture", "ornament")
        and r.score >= ASSET_MIN_SCORE
        and _is_prose_picture(r.box, det.boxes, det.texts, gray)
    }
    tabular = (
        _tables_seen_as_pictures(det.regions, det.boxes, det.texts)
        | _covered_by_text(det.regions, det.boxes, det.texts, gray)
        | _prose_seen_as_tables(det.regions, det.boxes)
    )
    regions = [
        r
        for r in det.regions
        if not (id(r) in texty and area(r.box) >= WHOLE_PAGE * width * height)
        and id(r) not in prose_pics
        and id(r) not in tabular
    ]
    # Anti-zero-text fallback: if every wordy text line on the page would still be swallowed
    # by picture regions (e.g., framed Quran pages, posters, colored cards), rescue them.
    wordy_idxs = [
        i for i, t in enumerate(det.texts) if len(LETTERS.findall(strip_diacritics(t or ""))) >= 2
    ]
    if len(wordy_idxs) >= 2:
        pic_regions = [r for r in regions if r.label in ("picture", "ornament") and r.score >= ASSET_MIN_SCORE]
        if pic_regions:
            outside = [
                i for i in wordy_idxs if not any(contains_center(pr.box, det.boxes[i]) for pr in pic_regions)
            ]
            if not outside:
                swallowing = {
                    id(pr)
                    for pr in pic_regions
                    if sum(1 for i in wordy_idxs if contains_center(pr.box, det.boxes[i])) >= 2
                }
                if swallowing:
                    regions = [r for r in regions if id(r) not in swallowing]
    return regions, texty | prose_pics


def _asset_regions(regions: list[Region]) -> list[Region]:
    kept: list[Region] = []
    for r in sorted(
        (r for r in regions if r.label in ASSET_LABELS and r.score >= ASSET_MIN_SCORE), key=lambda r: -r.score
    ):
        if not any(iou(k.box, r.box) > 0.6 for k in kept):
            kept.append(r)
    return sorted(kept, key=lambda r: r.box[1])


def _asset_box(region: Region) -> Box:
    x0, y0, x1, y1 = region.box
    return int(x0), int(y0), int(x1), int(y1)


def _rescue_missed_gap_lines(pixels: np.ndarray, boxes: list[Box], regions: list[Region]) -> list[Box]:
    """Conservatively rescue dark printed text lines dropped by DBNet inside wide prose gaps
    (e.g. heavily underlined lines).
    """
    if len(boxes) < 4:
        return boxes
    h_img, w_img = pixels.shape[:2]
    hm = line_height(boxes)
    if hm < 14:
        return boxes
    assets = [r.box for r in regions if r.label in ASSET_LABELS and r.score >= 0.45]

    ordered = sorted(boxes, key=lambda b: b[1])
    rescued: list[Box] = []
    for a, b in zip(ordered, ordered[1:]):
        gap = b[1] - a[3]
        if not (1.6 * hm <= gap <= 4.5 * hm):
            continue
        wa, wb = a[2] - a[0], b[2] - b[0]
        if wa < 0.25 * w_img or wb < 0.25 * w_img:
            continue
        x_lo = max(0, int(min(a[0], b[0]) - 0.5 * hm))
        x_hi = min(w_img, int(max(a[2], b[2]) + 0.5 * hm))
        y_lo = max(0, int(a[3] + 4))
        y_hi = min(h_img, int(b[1] - 4))
        if y_hi - y_lo < int(0.55 * hm) or x_hi - x_lo < int(3.0 * hm):
            continue
        probe_box: Box = (float(x_lo), float(y_lo), float(x_hi), float(y_hi))
        if any(iou(probe_box, ab) > 0.05 or contains_center(ab, probe_box) for ab in assets):
            continue
        if any(iou(probe_box, eb) > 0.05 for eb in boxes):
            continue

        band = pixels[y_lo:y_hi, x_lo:x_hi]
        ink = band < 180
        row_counts = ink.sum(axis=1)
        active = row_counts >= max(10, int(0.015 * (x_hi - x_lo)))
        if not active.any():
            continue
        ys = np.flatnonzero(active)
        ry0, ry1 = int(ys[0]), int(ys[-1]) + 1
        sub_h = ry1 - ry0
        if not (0.45 * hm <= sub_h <= 2.1 * hm):
            continue
        col_counts = ink[ry0:ry1, :].sum(axis=0)
        xs = np.flatnonzero(col_counts >= 1)
        if xs.size == 0:
            continue
        rx0, rx1 = int(xs[0]), int(xs[-1]) + 1
        if (rx1 - rx0) < max(3.0 * hm, 0.20 * (x_hi - x_lo)):
            continue
        cand: Box = (
            float(max(0, x_lo + rx0 - 4)),
            float(max(0, y_lo + ry0 - 3)),
            float(min(w_img, x_lo + rx1 + 4)),
            float(min(h_img, y_lo + ry1 + 3)),
        )
        if not any(iou(cand, ab) > 0.10 for ab in assets) and not any(iou(cand, eb) > 0.10 for eb in boxes):
            rescued.append(cand)
    return boxes + rescued if rescued else boxes


def detect(models: Models, gray: Image.Image, boxes: list[Box] | None = None) -> Detections:
    pixels = np.asarray(gray)
    if boxes is None:
        boxes = models.lines.detect(pixels)
    else:
        boxes = list(boxes)
    regions = models.layout.detect(gray.convert("RGB"))
    boxes = _rescue_missed_gap_lines(pixels, boxes, regions)
    deduped = _dedupe_box_indices(boxes)
    if len(deduped) != len(boxes):
        boxes = [boxes[i] for i in deduped]
    crops = [line_crop(pixels, b, neighbors=boxes) for b in boxes]
    reads = models.reader.recognize(crops, crop=False, split=False) if crops else []
    det = _read(models, boxes, regions, crops, reads)
    if not any(r.label == "table" and r.score >= ASSET_MIN_SCORE for r in regions):
        return _drop_diacritic_only_detections(det)
    return _drop_diacritic_only_detections(_table_readings(models.reader, pixels, det, crops, reads))


def build_page(
    name: str,
    gray: Image.Image,
    det: Detections,
    couplets: CoupletModel,
    source: Source | None = None,
    tables: TableModel | None = None,
    *,
    digital_figures: Sequence[DigitalFigure] = (),
) -> AnalyzedPage:
    width, height = gray.size
    pixels = np.asarray(gray)
    regions, texty = _filtered_regions(det, pixels)
    layout = structure(det.boxes, det.texts, regions, pixels, couplets)
    roles = _page_numbers(layout.roles, det.texts)
    lines = [
        Line(
            box=tuple(round(v) for v in b),  # type: ignore[arg-type]
            text=(
                repair_academic_line(
                    t,
                    confidence=(
                        float(det.confidences[i])
                        if i < len(det.confidences) and det.confidences[i] is not None
                        else 1.0
                    ),
                    is_quran_or_poetry=(r == Role.POETRY),
                )
                if r in (Role.BODY, Role.HEADING)
                else t
            ),
            visual=v,
            role=r,
            start=i in layout.starts,
            reader="english" if i in det.english else "sirag_ocr",
            raw_text=t,
            direction=infer_direction(t),
            source=det.sources[i] if i < len(det.sources) else "ocr",
            confidence=(
                float(det.confidences[i])
                if i < len(det.confidences) and det.confidences[i] is not None
                else None
            ),
        )
        for i, (b, t, v, r) in enumerate(zip(det.boxes, det.texts, det.visuals, roles))
    ]
    assets, crops = _assets(
        name,
        gray,
        regions,
        det.boxes,
        det.texts,
        texty,
        tables,
        det.marks,
        det.digital_tables,
        digital_figures,
    )
    # Lines whose centre lies inside a digital figure are part of that figure (chart/map labels):
    # suppress them from running text by default so they do not duplicate the preserved image.
    digital_picture_boxes = [
        a.box for a in assets if a.label == "picture" and a.source == "digital" and a.origin.startswith("pdf_")
    ]
    if digital_picture_boxes:
        for line in lines:
            if any(contains_center(box, line.box) for box in digital_picture_boxes):
                line.role = Role.FIGURE_TEXT
    # Every line suppressed as TABLE or FIGURE_TEXT must belong to a retained asset.
    asset_boxes = {
        Role.TABLE: [a.box for a in assets if a.label == "table"],
        Role.FIGURE_TEXT: [a.box for a in assets if a.label == "picture"],
    }
    digital_box_set = set(digital_picture_boxes)
    for line in lines:
        boxes_for_role = asset_boxes.get(line.role)
        if boxes_for_role is not None and not any(contains_center(box, line.box) for box in boxes_for_role):
            line.role = Role.BODY
        elif line.role == Role.FIGURE_TEXT and _FIGURE_BOTTOM_RESCUE.match(strip_diacritics(line.text or "")):
            # Rescue explicit source/caption lines accidentally grazed by the bottom edge of a map/figure box.
            owners = [b for b in asset_boxes[Role.FIGURE_TEXT] if contains_center(b, line.box)]
            if (
                owners
                and not any(b in digital_box_set for b in owners)
                and all((line.box[1] + line.box[3]) * 0.5 >= b[1] + 0.92 * max(1.0, b[3] - b[1]) for b in owners)
            ):
                line.role = Role.BODY
    _link_captions(assets, lines, height)
    page = Page(
        name=name,
        width=width,
        height=height,
        lines=lines,
        order=layout.order,
        pairs=layout.pairs,
        entries=layout.entries,
        assets=assets,
        source=source,
    )
    return AnalyzedPage(page, crops)


@dataclass
class PageStructure:
    roles: list[Role]
    order: list[int]
    starts: set[int]
    pairs: list[tuple[int, int]]
    entries: list[tuple[int, int]]


def structure(
    boxes: list[Box], texts: list[str], regions: list[Region], gray: np.ndarray, couplets: CoupletModel
) -> PageStructure:
    height, width = gray.shape
    hints = {i: _hint(b, regions) for i, b in enumerate(boxes)}
    figures = [r.box for r in regions if r.label in FIGURE_LABELS and r.score >= ASSET_MIN_SCORE]
    base = rules.layout(boxes, texts, width, height, hints, figures)
    roles = [base.roles.get(i, Role.BODY) for i in range(len(boxes))]
    if boxes:
        assets = [r.box for r in regions if r.label in ("table", "picture") and r.score >= ASSET_MIN_SCORE]
        for ids in rules.split_spread(boxes, width, height) or [list(range(len(boxes)))]:
            found = apply_separator_rule(
                {k: roles[i] for k, i in enumerate(ids)}, [boxes[i] for i in ids], gray, assets
            )
            found = detect_ruleless_footnotes(
                found, [boxes[i] for i in ids], [texts[i] for i in ids], float(height)
            )
            for k, i in enumerate(ids):
                roles[i] = found[k]
        roles = _drop_watermarks(roles, boxes, gray)
        _extend_code(roles, boxes, texts)
    pairs = _couplets(couplets.pairs(boxes, texts, width, height, regions, base), roles, base, texts)
    paired_ids = {i for pair in pairs for i in pair}
    starts = set(base.starts)
    rejected_starts = {a for a, _ in base.pairs if a not in paired_ids}
    starts -= rejected_starts
    for i, role in enumerate(roles):
        if role == Role.POETRY and i not in paired_ids:
            roles[i] = Role.BODY
    for a, b in pairs:
        roles[a] = roles[b] = Role.POETRY
        starts.add(a)
    if Role.MATN not in roles:
        roles = [Role.BODY if r == Role.SHARH else r for r in roles]
    elif boxes:
        # In classical matn+sharh pages, MATN sits in one contiguous upper zone above SHARH/BODY.
        # If MATN appears BOTH above AND below SHARH/BODY (e.g. multi-surah Quran pages where
        # alternating surahs get mislabeled matn/sharh/matn), demote both to BODY so strict
        # top-to-bottom vertical reading order is preserved.
        matn_ys = [boxes[i][1] for i, r in enumerate(roles) if r == Role.MATN]
        other_ys = [boxes[i][1] for i, r in enumerate(roles) if r in (Role.SHARH, Role.BODY)]
        if matn_ys and other_ys and min(matn_ys) < min(other_ys) < max(matn_ys):
            roles = [Role.BODY if r in (Role.MATN, Role.SHARH) else r for r in roles]
    # Demote misclassified footnotes that sit in the upper half of the page or above body lines
    # (e.g. underlined numbered bibliography/reference items mislabeled by RT-DETRv2).
    if boxes and Role.FOOTNOTE in roles:
        body_ys = [boxes[i][1] for i, r in enumerate(roles) if r in (Role.BODY, Role.SHARH, Role.HEADING)]
        max_body_y = max(body_ys) if body_ys else -1.0
        for i, r in enumerate(roles):
            if r != Role.FOOTNOTE:
                continue
            y0, y1 = boxes[i][1], boxes[i][3]
            sandwiched = max_body_y > y1 + 0.25 * line_height(boxes)
            upper_half = y1 < 0.45 * height and bool(body_ys)
            if sandwiched or upper_half:
                roles[i] = Role.BODY
    order_asset_boxes = {
        Role.TABLE: [r.box for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE],
        Role.FIGURE_TEXT: [r.box for r in regions if r.label == "picture" and r.score >= ASSET_MIN_SCORE],
    }
    order = rules.order_page(boxes, texts, width, height, roles, pairs, base.entries, asset_boxes=order_asset_boxes)
    return PageStructure(roles=roles, order=order, starts=starts, pairs=pairs, entries=base.entries)


def _extend_code(roles: list[Role], boxes: list[Box], texts: list[str]) -> None:
    h = line_height(boxes)

    def stacked(i: int, j: int) -> bool:
        b, c = boxes[i], boxes[j]
        return min(b[2], c[2]) - max(b[0], c[0]) > 0 and max(b[1] - c[3], c[1] - b[3]) < 0.8 * h

    statements = [
        i
        for i, r in enumerate(roles)
        if r in (Role.BODY, Role.FOOTNOTE, Role.CAPTION) and STATEMENT.match(texts[i] or "")
    ]
    for i in statements:
        if any(stacked(i, j) for j in statements if j != i):
            roles[i] = Role.CODE
    grew = True
    while grew:
        grew = False
        code = [i for i, r in enumerate(roles) if r == Role.CODE]
        for i, r in enumerate(roles):
            if r in (Role.CODE, Role.HEADING, Role.PAGE_NUMBER, Role.HEADER, Role.MATN, Role.MARGINALIA):
                continue
            if not CODE_LINE.match(texts[i] or ""):
                continue
            if any(stacked(i, j) for j in code):
                roles[i] = Role.CODE
                grew = True


_FIGURE_BOTTOM_RESCUE = re.compile(
    r"^\s*[\(\[]?\s*(?:المصدر|المصادر|مصدر الصورة|مصدر المرئية|الشكل|شكل|صورة|خريطة|جدول)\s*[:：(]"
)
_NON_VERSE_LINE = re.compile(r"(?:أ\s*\.\s*د|د\s*\.\s*/|^\s*(?:رئيس|عميد|وكيل|أمين|الأمين|الأستاذ)\s+|/|[0-9]{2,})")


def _couplets(
    found: list[tuple[int, int]], roles: list[Role], base: rules.Layout, texts: list[str]
) -> list[tuple[int, int]]:
    in_entry = {i for e in base.entries for i in e}
    pairs = [
        p
        for p in found
        if not any(roles[i] in NEVER_VERSE or i in in_entry for i in p)
        and all(len(rules.ARABIC_LETTER.findall(texts[i] or "")) >= 2 for i in p)
        and not any(_NON_VERSE_LINE.search(strip_diacritics(texts[i] or "")) for i in p)
    ]
    return [] if rules.is_verse(pairs, texts) is False else pairs


def _read(
    models: Models, boxes: list[Box], regions: list[Region], crops: list[np.ndarray], reads: list[Recognition]
) -> Detections:
    texts = [r.text for r in reads]
    visuals = [r.visual for r in reads]
    confidences: list[float | None] = [float(r.confidence) for r in reads]
    if len(confidences) < len(boxes):
        confidences.extend([None] * (len(boxes) - len(confidences)))
    english: set[int] = set()
    if models.english is not None:
        for i, r in enumerate(reads):
            if maybe_english(r.visual, r.confidence):
                text, confidence = models.english.read(crops[i])
                if not text:
                    continue
                if looks_english(r.visual):
                    if confidence > r.confidence:
                        texts[i] = visuals[i] = text
                        confidences[i] = float(confidence)
                        english.add(i)
                elif looks_english(text) and confidence >= max(0.78, r.confidence + 0.15):
                    texts[i] = visuals[i] = text
                    confidences[i] = float(confidence)
                    english.add(i)
    return Detections(
        boxes,
        texts,
        visuals,
        english,
        regions,
        sources=["ocr"] * len(boxes),
        confidences=confidences[: len(boxes)],
    )


def _table_readings(
    reader: SiragOCR,
    gray: np.ndarray,
    det: Detections,
    crops: list[np.ndarray],
    reads: list[Recognition],
    *,
    frozen: set[int] | None = None,
) -> Detections:
    kept, texty = _filtered_regions(det, gray)
    tables = [_asset_box(r) for r in _asset_regions(kept) if r.label == "table"]
    if not tables:
        return det
    indices = []
    for i, b in enumerate(det.boxes):
        if (frozen and i in frozen) or i in det.english or _hint(b, kept) != Role.TABLE:
            continue
        owners = [t for t in tables if contains_center(t, b)]
        if len(owners) == 1 and contains_center(owners[0], tuple(map(round, b))):
            indices.append(i)
    attempts = decimals.decisions(reader, [crops[i] for i in indices], [reads[i] for i in indices])
    replacements = {i: d.reading for i, d in zip(indices, attempts, strict=True) if d.reading}
    # Use the original readings so a decimal retry cannot supply evidence for a dash.
    additions = [
        (mark, r)
        for mark, r in read_dashes(reader, gray, tables, det.boxes, det.texts)
        if _hint(mark.box, kept) == Role.TABLE
    ]
    if not replacements and not additions:
        return det
    updated = Detections(
        det.boxes + [mark.box for mark, _ in additions],
        det.texts + [r.text for _, r in additions],
        det.visuals + [r.visual for _, r in additions],
        det.english,
        det.regions,
        marks={i: mark for i, (mark, _) in enumerate(additions, len(det.boxes))},
        sources=(list(det.sources) if det.sources else ["ocr"] * len(det.boxes)) + ["ocr"] * len(additions),
        confidences=(list(det.confidences) if det.confidences else [None] * len(det.boxes))
        + [float(r.confidence) for _, r in additions],
    )
    for i, r in replacements.items():
        updated.texts[i], updated.visuals[i] = r.text, r.visual
    # Text coverage and prose filters can change after recognition.
    return updated if _filtered_regions(updated, gray) == (kept, texty) else det


def _hint(box: Box, regions: list[Region]) -> Role:
    hits = [
        r
        for r in regions
        if contains_center(r.box, box) and not (r.label in ("picture", "table") and r.score < ASSET_MIN_SCORE)
    ]
    if not hits:
        return Role.BODY
    return REGION_ROLE.get(min(hits, key=lambda r: area(r.box)).label, Role.OTHER)


def _drop_watermarks(roles: list[Role], boxes: list[Box], gray: np.ndarray) -> list[Role]:
    ink = [
        float(np.percentile(gray[int(b[1]) : int(b[3]), int(b[0]) : int(b[2])], 3))
        if b[3] > b[1] and b[2] > b[0]
        else 255.0
        for b in boxes
    ]
    if min(ink) >= 150:
        return roles
    lo, hi = WATERMARK_INK
    return [Role.OTHER if lo < v < hi else r for r, v in zip(roles, ink)]


def _is_prose_picture(box: Box, boxes: list[Box], texts: list[str], gray: np.ndarray) -> bool:
    """True when a picture/figure region encloses dense prose lines or a running-header bar.

    Distinguishes decorative text frames (dedication pages, illuminated Quran medallions,
    running header bars, framed cards) from genuine maps, charts, and diagrams whose labels
    are short and sparse.
    """
    if not boxes:
        return False
    page_h, page_w = gray.shape[:2]
    bw = max(1.0, box[2] - box[0])
    bh = max(1.0, box[3] - box[1])
    inside = [i for i, b in enumerate(boxes) if contains_center(box, b)]
    if not inside:
        return False

    # Case 1: Thin running header/footer bar at top/bottom margin containing text.
    in_margin = box[3] <= 0.14 * page_h or box[1] >= 0.88 * page_h
    if in_margin and bw >= 0.45 * page_w and bh <= 0.11 * page_h and bw / bh >= 3.0:
        has_words = any(bool(LETTERS.search(strip_diacritics(texts[i] or ""))) for i in inside)
        if has_words:
            return True

    # Case 2: Multi-line prose inside a decorative border or colored medallion.
    word_counts = [len(LETTERS.findall(strip_diacritics(texts[i] or ""))) for i in inside]
    prose_lines = [
        i
        for i, wc in zip(inside, word_counts)
        if wc >= 3 and (boxes[i][2] - boxes[i][0]) >= 0.28 * bw
    ]
    total_words = sum(word_counts)
    if len(prose_lines) >= 4 and total_words >= 18 and len(prose_lines) >= 0.55 * len(inside):
        min_y = min(boxes[i][1] for i in prose_lines)
        max_y = max(boxes[i][3] for i in prose_lines)
        v_span = (max_y - min_y) / bh
        if v_span >= 0.30:
            return True
    return False


def _text_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    out = set()
    for r in regions:
        if r.label != "picture" or r.score < ASSET_MIN_SCORE:
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        wordy = sum(len(ARABIC_WORD_RE.findall(strip_diacritics(texts[i] or ""))) >= 2 for i in inside)
        if wordy >= TEXT_PICTURE_LINES and wordy >= TEXT_PICTURE_SHARE * len(inside):
            out.add(id(r))
    return out


def _prose_seen_as_tables(regions: list[Region], boxes: list[Box]) -> set[int]:
    """Ignore false table detections that enclose plain single-column prose paragraphs."""
    out: set[int] = set()
    if not boxes:
        return out
    hm = line_height(boxes)
    for r in regions:
        if r.label != "table":
            continue
        rw = max(1.0, r.box[2] - r.box[0])
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if len(inside) < 4:
            continue
        wide = sum((boxes[i][2] - boxes[i][0]) >= 0.65 * rw for i in inside)
        n_rows = max(1, len(rules.rows(inside, boxes, hm)))
        if wide >= 0.75 * len(inside) and len(inside) / n_rows <= 1.15:
            out.add(id(r))
    return out


def _tables_seen_as_pictures(regions: list[Region], boxes: list[Box], texts: list[str]) -> set[int]:
    tables = [r for r in regions if r.label == "table" and r.score >= ASSET_MIN_SCORE]
    out = set()
    for r in regions:
        if r.label != "picture" or not any(iou(r.box, t.box) > 0.6 for t in tables):
            continue
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        if (
            sum(len(ARABIC_WORD_RE.findall(strip_diacritics(texts[i] or ""))) >= 2 for i in inside)
            >= TEXT_PICTURE_LINES
        ):
            out.add(id(r))
    return out


def _covered_by_text(regions: list[Region], boxes: list[Box], texts: list[str], gray: np.ndarray) -> set[int]:
    height, width = gray.shape
    pictures = [r for r in regions if r.label in ("picture", "ornament")]
    if not boxes or not pictures or height > SNIPPET_LINES * line_height(boxes):
        return set()
    ink = gray <= cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[0]
    in_lines = np.zeros_like(ink)
    for b in boxes:
        in_lines[int(max(0, b[1])) : int(np.ceil(b[3])), int(max(0, b[0])) : int(np.ceil(b[2]))] = True

    def share(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        total = int(ink[y0:y1, x0:x1].sum())
        return float((ink[y0:y1, x0:x1] & in_lines[y0:y1, x0:x1]).sum()) / total if total else 0.0

    def cover(r: Region) -> float:
        x0, y0 = int(max(0, r.box[0])), int(max(0, r.box[1]))
        x1, y1 = int(min(width, np.ceil(r.box[2]))), int(min(height, np.ceil(r.box[3])))
        return float(in_lines[y0:y1, x0:x1].mean()) if y1 > y0 and x1 > x0 else 0.0

    def wordy(r: Region) -> bool:
        inside = [i for i, b in enumerate(boxes) if contains_center(r.box, b)]
        n = sum(bool(LETTERS.search(strip_diacritics(texts[i] or ""))) for i in inside)
        return bool(inside) and n >= TEXT_PICTURE_SHARE * len(inside)

    weak = {id(r) for r in pictures if r.score < ASSET_MIN_SCORE}
    text = [r for r in pictures if (share(r) >= TEXT_INK or cover(r) >= TEXT_COVER) and wordy(r)]
    if not text:
        return weak
    return weak | {
        id(r)
        for r in pictures
        if any(r is t for t in text) or (share(r) >= TEXT_INK and any(_inside(r, t) for t in text))
    }


def _inside(a: Region, b: Region) -> bool:
    return (
        a.box[0] >= b.box[0] - 2 and a.box[1] >= b.box[1] - 2 and a.box[2] <= b.box[2] + 2 and a.box[3] <= b.box[3] + 2
    )


def _page_numbers(roles: list[Role], texts: list[str]) -> list[Role]:
    return [Role.PAGE_NUMBER if PAGE_OF.match(strip_diacritics(t or "")) else r for r, t in zip(roles, texts)]


_SAFE_ASSET = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_asset_stem(name: str) -> str:
    return _SAFE_ASSET.sub("_", name).strip("._-") or "page"


def _table_direction(rows: list[list[str]] | tuple[list[str], ...]) -> str:
    if rows:
        hdr = " ".join(str(c) for c in rows[0])
        h_ar = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", hdr))
        h_la = len(re.findall(r"[A-Za-z]", hdr))
        if h_ar >= 2 and h_ar >= h_la:
            return "rtl"
    text = " ".join(str(cell) for row in rows for cell in row)
    arabic = len(re.findall(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if latin >= 4 and (arabic == 0 or latin > 3 * arabic):
        return "ltr"
    return "rtl"


def _compact_ocr_empty_rows(
    rows: list[list[str]], spans: list[list[list[int]]] | list[list[tuple[int, int]]]
) -> tuple[list[list[str]], list[list[list[int]]]]:
    """Remove completely blank ghost rows emitted by neural structure models on borderless tables.

    Never drops rows that contain any text in any column (so fillable forms remain untouched),
    and adjusts enclosing rowspans safely if a blank ghost row falls inside a vertical span.
    """
    norm_spans = [[list(s) for s in row] for row in spans] if spans else []
    if len(rows) < 4:
        return rows, norm_spans
    # Track which rows are covered by a vertical span starting on an earlier row.
    span_covered: set[int] = set()
    if len(norm_spans) == len(rows):
        for r, srow in enumerate(norm_spans):
            for s in srow:
                if len(s) >= 2 and int(s[0]) > 1:
                    for rr in range(r, min(len(rows), r + int(s[0]))):
                        span_covered.add(rr)
    blank_free = [
        i
        for i, row in enumerate(rows)
        if i not in span_covered and all(not str(c).strip() for c in row)
    ]
    non_empty_rows = sum(1 for row in rows if any(str(c).strip() for c in row))
    if len(blank_free) < 2 or non_empty_rows < 2:
        return rows, norm_spans
    drop_set = set(blank_free)
    keep = [i for i in range(len(rows)) if i not in drop_set]
    if not keep:
        return rows, norm_spans
    new_rows = [rows[i] for i in keep]
    new_spans = [norm_spans[i] for i in keep] if len(norm_spans) == len(rows) else []
    return new_rows, new_spans


def _is_chart_or_empty_table(rows: list[list[str]]) -> bool:
    """True when an OCR table candidate is actually an empty grid, line chart, or map legend."""
    if not rows:
        return True
    total_cells = sum(len(row) for row in rows)
    non_empty = sum(1 for row in rows for c in row if str(c).strip())
    if non_empty == 0:
        return True
    if total_cells >= 40 and non_empty <= 2:
        header_filled = any(sum(1 for c in row if str(c).strip()) >= 2 for row in rows[:2])
        if not header_filled:
            return True
    return False


def _mark_unreadable_cells(grid: TableGrid, gray: Image.Image) -> TableGrid:
    """Flag empty cells that visibly contain ink (or replacement glyphs) for review (A34).

    The cell keeps its original (empty) text: no text is invented.  A truly blank cell (form)
    stays unflagged; a cell with visible ink but no recognized text is flagged ``unreadable``.
    """
    width, height = gray.size
    pixels = np.asarray(gray)
    changed = False
    cells = []
    for cell in grid.cells:
        flags = list(cell.flags)
        if "\ufffd" in cell.text and "unreadable_glyph" not in flags:
            flags.append("unreadable_glyph")
        if not cell.text.strip() and "unreadable" not in flags:
            x0, y0, x1, y1 = cell.box
            inset = 3.0 if min(x1 - x0, y1 - y0) >= 10.0 else 1.5
            ix0 = max(0, int(round(x0 + inset)))
            iy0 = max(0, int(round(y0 + inset)))
            ix1 = min(width, int(round(x1 - inset)))
            iy1 = min(height, int(round(y1 - inset)))
            if ix1 - ix0 >= 4 and iy1 - iy0 >= 4:
                crop = pixels[iy0:iy1, ix0:ix1].astype(np.float32)
                med = float(np.median(crop))
                dark = float((crop < med - 45.0).mean())
                light = float((crop > med + 45.0).mean())
                if max(dark, light) >= 0.008:
                    flags.append("unreadable")
        if flags != list(cell.flags):
            changed = True
            cell = replace(cell, flags=tuple(flags))
        cells.append(cell)
    if not changed:
        return grid
    out = replace(grid, cells=cells)
    out.validate()
    return out


def _canonical_table_grid(
    rows: list[list[str]],
    spans: list[list[list[int]]] | list[list[tuple[int, int]]],
    box: tuple[float, float, float, float],
    source: str,
    gray: Image.Image | None = None,
) -> dict[str, object] | None:
    if box[2] <= box[0] or box[3] <= box[1]:
        return None
    grid = TableGrid.from_legacy_rows(
        rows,
        spans,
        box,
        source=source,
        direction=_table_direction(rows),
        cell_direction=_table_direction(rows),
    )
    if grid is None:
        return None
    if gray is not None:
        grid = _mark_unreadable_cells(grid, gray)
    return grid.to_dict()


def _box_overlap_fraction(a: Box, b: Box) -> float:
    inter = intersection_area(a, b)
    if inter <= 0:
        return 0.0
    smaller = min(area(a), area(b))
    return inter / smaller if smaller > 0 else 0.0


def _grid_pixel_box(grid: TableGrid, width: int, height: int) -> tuple[int, int, int, int]:
    x0 = max(0, min(width - 1, int(round(grid.bbox[0]))))
    y0 = max(0, min(height - 1, int(round(grid.bbox[1]))))
    x1 = max(x0 + 1, min(width, int(round(grid.bbox[2]))))
    y1 = max(y0 + 1, min(height, int(round(grid.bbox[3]))))
    return x0, y0, x1, y1


def _populate_formula_assets(
    page: Page,
    gray: Image.Image,
    models: Models,
    *,
    pdf_file: str | Path | None = None,
    page_index: int = 0,
) -> None:
    """Populate ``asset.raw_text`` with canonical LaTeX for every detected ``formula`` region."""
    formula_assets = [a for a in page.assets if a.label == "formula"]
    if not formula_assets:
        return

    def _read_sub(arr: np.ndarray) -> str:
        if arr.size == 0 or min(arr.shape[:2]) < 8:
            return ""
        gray_2d = arr if arr.ndim == 2 else cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
        pil_sub = Image.fromarray(gray_2d)
        recs = models.reader.recognize([pil_sub], crop=True, split=False)
        ar_txt = recs[0].text.strip() if recs else ""
        ar_conf = float(recs[0].confidence) if recs else 0.0
        has_math_or_arabic = any(ord(ch) >= 0x00B0 for ch in ar_txt)
        if models.english is not None and not has_math_or_arabic and (not ar_txt or (ar_conf < 0.72 and looks_english(ar_txt))):
            en_txt, en_conf = models.english.read(gray_2d)
            if en_txt and en_conf > ar_conf and looks_english(en_txt):
                return en_txt
        return ar_txt

    resolved_boxes: list[tuple[int, int, int, int]] = []
    for asset in formula_assets:
        if asset.raw_text.strip():
            resolved_boxes.append(asset.box)
            continue
        tex = ""
        eq_num: str | None = None
        if pdf_file is not None:
            dig = extract_digital_equation_in_box(pdf_file, page_index, page.width, page.height, asset.box)
            if dig is not None:
                tex, eq_num = dig
                asset.source = "digital"
        if not tex:
            crop_im = gray.crop(asset_crop_box(asset.box, gray.size))
            tex, eq_num = decompose_visual_equation_crop(np.asarray(crop_im), _read_sub)
        if not tex:
            inside_txts = [
                ln.text.strip()
                for ln in page.lines
                if ln.text.strip() and contains_center(asset.box, ln.box)
            ]
            if inside_txts:
                tex, eq_num = split_equation_number(unicode_expr_to_latex(" ".join(inside_txts)))
        if tex:
            tag_num = eq_num.strip("()[] ") if eq_num else ""
            asset.raw_text = f"{tex} \\tag{{{tag_num}}}" if tag_num else tex
            resolved_boxes.append(asset.box)

    if resolved_boxes:
        for ln in page.lines:
            if ln.role in (Role.BODY, Role.OTHER) and any(contains_center(fb, ln.box) for fb in resolved_boxes):
                ln.role = Role.FIGURE_TEXT


def _table_candidate_stats(table: object) -> tuple[int, int, int, int, int, int]:
    rows = getattr(table, "rows", None) or []
    n_rows = len(rows)
    n_cols = max((len(r) for r in rows), default=0)
    nonempty_rows = sum(1 for r in rows if any(str(c).strip() for c in r))
    empty_rows = n_rows - nonempty_rows
    nonempty_cells = sum(1 for r in rows for c in r if str(c).strip())
    chars = sum(len(str(c).strip()) for r in rows for c in r)
    return n_rows, n_cols, nonempty_rows, empty_rows, nonempty_cells, chars


def _select_ocr_table(sla_found: object | None, unet_found: object | None) -> tuple[object | None, str]:
    """Select the structurally cleaner grid between SLANet+ and TableBoundaryUNet."""
    if unet_found is None:
        return sla_found, "slanet_plus"
    if sla_found is None:
        return unet_found, "table_unet"
    s_rows, s_cols, s_ne_rows, s_empty, s_ne_cells, s_chars = _table_candidate_stats(sla_found)
    u_rows, u_cols, u_ne_rows, u_empty, u_ne_cells, u_chars = _table_candidate_stats(unet_found)
    if s_cols < 2 <= u_cols or s_ne_rows < 2 <= u_ne_rows:
        return unet_found, "table_unet"
    if u_cols < 2 <= s_cols:
        return sla_found, "slanet_plus"
    if s_empty >= 4 and u_empty < s_empty and u_chars >= int(0.92 * s_chars) and u_ne_cells >= int(0.85 * s_ne_cells):
        return unet_found, "table_unet"
    s_fill = s_ne_cells / max(1, s_rows * max(1, s_cols))
    u_fill = u_ne_cells / max(1, u_rows * max(1, u_cols))
    if (
        u_chars >= int(0.95 * s_chars)
        and u_ne_cells >= s_ne_cells
        and u_empty <= s_empty
        and u_fill >= s_fill - 0.05
    ):
        return unet_found, "table_unet"
    return sla_found, "slanet_plus"


def _assets(
    name: str,
    gray: Image.Image,
    regions: list[Region],
    boxes: list[Box],
    texts: list[str],
    texty: frozenset[int] | set[int] = frozenset(),
    table_model: TableModel | None = None,
    marks: dict[int, TableMark] | None = None,
    digital_tables: list[TableGrid] | tuple[TableGrid, ...] = (),
    digital_figures: Sequence[DigitalFigure] = (),
):
    width, height = gray.size
    stem = _safe_asset_stem(name)
    assets: list[Asset] = []
    crops: dict[str, Image.Image | bytes] = {}
    pixels = None
    digital_figure_boxes = [tuple(int(v) for v in fig.box_px) for fig in digital_figures]
    for r in _asset_regions(regions):
        if r.label == "table" and any(
            g.kind != "layout"
            and (_box_overlap_fraction(r.box, g.bbox) >= 0.5 or contains_center(g.bbox, r.box))
            for g in digital_tables
        ):
            continue
        if r.label in ("picture", "ornament") and any(
            _box_overlap_fraction(r.box, fb) >= 0.5
            or contains_center(fb, r.box)
            or contains_center(r.box, fb)
            for fb in digital_figure_boxes
        ):
            # Preserve the exact PDF figure asset instead of duplicating it with a neural crop.
            continue
        x0, y0, x1, y1 = _asset_box(r)
        file = f"{stem}_{len(assets):02d}_{r.label}.png"
        crops[file] = gray.crop(asset_crop_box((x0, y0, x1, y1), (width, height)))
        asset = Asset(
            label=r.label,
            box=(x0, y0, x1, y1),
            file=file,
            score=round(r.score, 3),
            text=id(r) in texty,
            origin="page_render_crop",
            source="ocr",
        )
        if r.label == "table":
            inside = [i for i, b in enumerate(boxes) if contains_center(asset.box, b)]
            line_boxes = [boxes[i] for i in inside]
            line_texts = [texts[i] for i in inside]
            found = None
            found_source = "slanet_plus"
            if table_model is not None:
                if pixels is None:
                    pixels = np.asarray(gray)
                active = [b for b, t in zip(line_boxes, line_texts) if t.strip()]
                cells = table_model.cells(pixels, asset.box)
                cells = reconcile_cells(cells, pixels, asset.box, active)
                sla_found = grid_table(cells, line_boxes, line_texts, gray=pixels, table_box=asset.box, table_id=file)
                unet_found = None
                if getattr(table_model, "has_unet", False):
                    u_cells = table_model.unet_cells(pixels, asset.box)
                    if len(u_cells) >= 2:
                        u_cells = reconcile_cells(u_cells, pixels, asset.box, active)
                        unet_found = grid_table(
                            u_cells, line_boxes, line_texts, gray=pixels, table_box=asset.box, table_id=file
                        )
                found, found_source = _select_ocr_table(sla_found, unet_found)
            if found is not None:
                c_rows, c_spans = _compact_ocr_empty_rows(found.rows, found.spans)
                asset.cells = c_rows
                asset.spans = c_spans
                asset.table_source = found_source
                asset.table_grid = _canonical_table_grid(c_rows, c_spans, asset.box, found_source, gray)
            else:
                recovered = local_marks(marks, inside) if marks else None
                c_rows, _ = _compact_ocr_empty_rows(table_cells(line_boxes, line_texts, marks=recovered), [])
                asset.cells = c_rows
                if asset.cells:
                    asset.table_source = "table_lines"
                    asset.table_grid = _canonical_table_grid(asset.cells, [], asset.box, "table_lines", gray)
            # Chart-vs-Table gate: downgrade empty grids/charts to picture, or drop ghost legends inside figures.
            should_check_empty = bool(asset.cells) or table_model is not None
            if should_check_empty and _is_chart_or_empty_table(asset.cells):
                overlaps_pic = any(
                    _box_overlap_fraction(asset.box, fb) >= 0.45 or contains_center(fb, asset.box)
                    for fb in digital_figure_boxes
                ) or any(
                    a.label == "picture"
                    and (_box_overlap_fraction(asset.box, a.box) >= 0.45 or contains_center(a.box, asset.box))
                    for a in assets
                )
                if overlaps_pic or (x1 - x0) < 100 or (y1 - y0) < 100:
                    crops.pop(file, None)
                    continue
                new_file = f"{stem}_{len(assets):02d}_picture.png"
                crops[new_file] = crops.pop(file)
                asset = Asset(
                    label="picture",
                    box=(x0, y0, x1, y1),
                    file=new_file,
                    score=round(r.score, 3),
                    text=False,
                    origin="page_render_crop",
                    source="ocr",
                )
        assets.append(asset)
    for grid in digital_tables:
        if grid.kind == "layout":
            continue
        box = _grid_pixel_box(grid, width, height)
        rows, spans = grid.to_legacy_rows()
        # Reject 100%-empty digital grids (map legend color swatches, chart grids) that have no text at all.
        if not any(str(c).strip() for row in rows for c in row):
            overlaps_pic = any(
                _box_overlap_fraction(box, fb) >= 0.45 or contains_center(fb, box)
                for fb in digital_figure_boxes
            ) or any(
                a.label == "picture"
                and (_box_overlap_fraction(box, a.box) >= 0.45 or contains_center(a.box, box))
                for a in assets
            )
            if not overlaps_pic and (box[2] - box[0]) >= 120 and (box[3] - box[1]) >= 120:
                file = f"{stem}_{len(assets):02d}_picture.png"
                crops[file] = gray.crop(asset_crop_box(box, (width, height)))
                assets.append(
                    Asset(
                        label="picture",
                        box=box,
                        file=file,
                        score=1.0,
                        text=False,
                        origin="page_render_crop",
                        source="digital",
                    )
                )
            continue
        file = f"{stem}_{len(assets):02d}_table.png"
        crops[file] = gray.crop(asset_crop_box(box, (width, height)))
        asset = Asset(
            label="table",
            box=box,
            file=file,
            score=1.0,
            cells=rows,
            spans=[[list(s) for s in row] for row in spans],
            table_source=grid.source or "pdf_vector",
            table_grid=grid.to_dict(),
            origin="pdf_vector_table",
            source="digital",
        )
        assets.append(asset)
    if pixels is None:
        pixels = np.asarray(gray)
    retained_table_boxes = [a.box for a in assets if a.label == "table"]
    for fig in digital_figures:
        fig_box: Box = tuple(int(v) for v in fig.box_px)  # type: ignore[assignment]
        # Never duplicate a retained OCR or digital table as a digital picture asset.
        if any(
            _box_overlap_fraction(fig_box, tb) >= 0.45
            or iou(fig_box, tb) >= 0.35
            or contains_center(tb, fig_box)
            or contains_center(fig_box, tb)
            for tb in retained_table_boxes
        ):
            continue
        # Never let a decorative border or running-header bar mask readable prose lines.
        if _is_prose_picture(fig_box, boxes, texts, pixels):
            continue
        file = f"{stem}_{len(assets):02d}_picture.{fig.ext}"
        crops[file] = fig.data
        assets.append(
            Asset(
                label="picture",
                box=fig_box,
                file=file,
                score=1.0,
                text=False,
                origin=fig.origin,
                source="digital",
            )
        )
    if digital_tables or digital_figures:
        assets.sort(key=lambda asset: (asset.box[1], asset.box[0]))
    return assets, crops


def asset_crop_box(box: Box, size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = (int(v) for v in box)
    return max(0, x0 - 4), max(0, y0 - 4), min(size[0], x1 + 4), min(size[1], y1 + 4)


def _link_captions(assets: list[Asset], lines: list[Line], height: int) -> None:
    captions = [
        i for i, line in enumerate(lines) if line.role == Role.CAPTION and not BARE_NUMBER.match(line.text or "")
    ]
    for label in sorted({a.label for a in assets} - {"ornament"}):
        targets = [k for k, a in enumerate(assets) if a.label == label]
        links = _caption_links(captions, targets, assets, lines, height, "near")
        if len(targets) >= 2:
            below = _caption_links(captions, targets, assets, lines, height, "below")
            above = _caption_links(captions, targets, assets, lines, height, "above")
            if len(below) != len(above):
                links = max(below, above, key=len)
        for i, k in links.items():
            assets[k].caption_lines.append(i)
        captions = [i for i in captions if i not in links]
    for a in assets:
        a.caption_lines.sort(key=lambda i: lines[i].box[1])


def _caption_links(captions, targets, assets, lines, height, side: str) -> dict[int, int]:
    out: dict[int, int] = {}
    slack = 0.01 * height
    for i in captions:
        b = lines[i].box
        best = None
        for k in targets:
            a = assets[k].box
            under, over = b[1] - a[3], a[1] - b[3]
            gap = {"below": under, "above": over, "near": min(abs(under), abs(over))}[side]
            overlap = min(b[2], a[2]) - max(b[0], a[0])
            if overlap > 0 and -slack < gap < 0.12 * height and (best is None or gap < best[0]):
                best = (gap, k)
        if best:
            out[i] = best[1]
    return out
