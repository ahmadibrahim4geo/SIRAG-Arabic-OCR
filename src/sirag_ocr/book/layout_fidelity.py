"""Layout-preserving helpers for multi-column Arabic books, bilingual glossaries, and compact image packing."""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from PIL import Image

from .geometry import line_height
from .roles import OUT_OF_FLOW, Role

if TYPE_CHECKING:
    from .page import Line, Page

_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_DIGITS_ONLY_RE = re.compile(r"^[\s\-–—()\[\]۰-۹٠-٩0-9.:/]+$")
_TERMINAL_PUNCT_RE = re.compile(r"[.؟!:؛\u06D4\u061F…»\")\]]\s*$")
_SUBHEADING_CUE_RE = re.compile(r"^(?:مراجع مختارة|المراجع|المصادر|تطبيق ميداني|ملحوظة|ملاحظة)\s*[:：]")
_SEEALSO_CUE_RE = re.compile(r"^(?:راجع|انظر)\s*[:：]")


def looks_like_seealso_cue(text: str) -> bool:
    """Return True for cross-reference lines ('راجع:', 'انظر:') that should stay unified with continuation lines."""
    return bool(_SEEALSO_CUE_RE.match((text or "").strip()))


def is_vertical_edge_noise(
    box: Sequence[float],
    text: str,
    page_width: float,
    hm: float,
    row_peer_count: int = 1,
) -> bool:
    """Detect stray 1–2 letter fragments (e.g. 'م', ': م') produced by vertical side-margin banners."""
    if page_width <= 0:
        return False
    t = (text or "").strip()
    if not t or _DIGITS_ONLY_RE.match(t):
        return False
    core = re.sub(r"[\s:：.\-–—،؛/|\\•]+", "", t)
    if not core or len(core) > 2 or len(t) > 4:
        return False
    w = box[2] - box[0]
    if w > max(2.2 * hm, 0.055 * page_width):
        return False
    near_right_edge = box[0] >= 0.90 * page_width
    near_left_edge = box[2] <= 0.10 * page_width
    if not (near_right_edge or near_left_edge):
        return False
    return row_peer_count <= 2


def looks_like_subheading_cue(text: str) -> bool:
    """Return True for recurring encyclopedia subheadings (e.g. 'راجع:', 'مراجع مختارة:') often
    mislabeled as captions.
    """
    return bool(_SUBHEADING_CUE_RE.match((text or "").strip()))


def sentence_looks_incomplete(text: str) -> bool:
    """Return True when an open paragraph does not end with sentence-closing punctuation."""
    t = (text or "").strip()
    if not t:
        return False
    return not bool(_TERMINAL_PUNCT_RE.search(t))


def _script_counts(text: str) -> tuple[int, int]:
    return len(_ARABIC_RE.findall(text)), len(_LATIN_RE.findall(text))


def _split_merged_bilingual(text: str) -> tuple[str, str] | None:
    """Split a single OCR line containing a clean Arabic phrase and Latin phrase into (arabic, english)."""
    tokens = text.strip().split()
    if len(tokens) < 2:
        return None
    ar_tokens: list[str] = []
    la_tokens: list[str] = []
    # Check for contiguous Arabic/Latin blocks (either Arabic-then-Latin or Latin-then-Arabic)
    kinds = []
    for tok in tokens:
        a, la = _script_counts(tok)
        if a > la and a > 0:
            kinds.append("ar")
        elif la > a and la > 0:
            kinds.append("la")
        else:
            kinds.append("neu")
    # Count transitions between 'ar' and 'la' (ignoring neutral punctuation tokens)
    seq = [k for k in kinds if k != "neu"]
    if not seq or "ar" not in seq or "la" not in seq:
        return None
    transitions = sum(1 for x, y in zip(seq, seq[1:]) if x != y)
    if transitions != 1:
        return None
    for tok, k in zip(tokens, kinds):
        if k == "ar":
            ar_tokens.append(tok)
        elif k == "la":
            la_tokens.append(tok)
        else:
            if not la_tokens and ar_tokens:
                ar_tokens.append(tok)
            else:
                la_tokens.append(tok)
    ar_s = " ".join(ar_tokens).strip(" -–—:؛،")
    la_s = " ".join(la_tokens).strip(" -–—:;,")
    if len(_ARABIC_RE.findall(ar_s)) >= 2 and len(_LATIN_RE.findall(la_s)) >= 2:
        return ar_s, la_s
    return None


def _split_into_page_halves(lines: Sequence[Line], width: float) -> list[list[Line]]:
    """Split a portrait page's lines into [right_half, left_half] if there is a clean central vertical gutter."""
    if width <= 0 or len(lines) < 6:
        return [list(lines)]
    mid_lo, mid_hi = 0.44 * width, 0.56 * width
    # Find best vertical cut inside [mid_lo, mid_hi] minimizing crossing lines
    best_x = 0.5 * width
    best_cross = len(lines) + 1
    steps = 25
    for s in range(steps):
        x = mid_lo + (mid_hi - mid_lo) * (s / max(1, steps - 1))
        cross = sum(1 for ln in lines if ln.box[0] < x < ln.box[2])
        if cross < best_cross:
            best_cross = cross
            best_x = x
    right = [ln for ln in lines if (ln.box[0] + ln.box[2]) / 2 >= best_x]
    left = [ln for ln in lines if (ln.box[0] + ln.box[2]) / 2 < best_x]
    if len(right) >= 4 and len(left) >= 4 and best_cross <= max(2, int(0.08 * len(lines))):
        return [right, left]
    return [list(lines)]


def detect_bilingual_glossary_rows(page: Page) -> list[tuple[str, str]] | None:
    """Detect pages structured as a bilingual Arabic <-> English glossary/index.

    Returns ordered ``(arabic_term, english_term)`` rows (right column top-to-bottom, then left column),
    or ``None`` if the page is not a bilingual glossary.
    """
    if any(a.label in ("picture", "table") for a in page.assets):
        return None
    hm = line_height([ln.box for ln in page.lines]) if page.lines else 24.0
    candidates = [
        ln
        for ln in page.lines
        if ln.role not in OUT_OF_FLOW
        and ln.role not in (Role.PAGE_NUMBER, Role.HEADER, Role.FOOTNOTE, Role.MARGINALIA)
        and not is_vertical_edge_noise(ln.box, ln.text, page.width, hm)
    ]
    if len(candidates) < 12:
        return None

    halves = _split_into_page_halves(candidates, page.width)
    paired_rows: list[tuple[str, str]] = []
    total_rows = 0
    matched_rows = 0

    for half in halves:
        # Group lines in this half by vertical baseline
        row_groups: list[tuple[float, list[Line]]] = []
        for ln in sorted(half, key=lambda x: (x.box[1] + x.box[3]) / 2):
            cy = (ln.box[1] + ln.box[3]) / 2
            if row_groups and abs(cy - row_groups[-1][0]) < 0.55 * hm:
                row_groups[-1][1].append(ln)
            else:
                row_groups.append((cy, [ln]))

        for _, grp in row_groups:
            total_rows += 1
            grp_rtl = sorted(grp, key=lambda x: -x.box[2])
            if len(grp_rtl) == 2:
                t_right = grp_rtl[0].text.strip()
                t_left = grp_rtl[1].text.strip()
                ar_r, la_r = _script_counts(t_right)
                ar_l, la_l = _script_counts(t_left)
                if ar_r >= 2 and ar_r > la_r and la_l >= 2 and la_l > ar_l:
                    paired_rows.append((t_right, t_left))
                    matched_rows += 1
                    continue
                if la_r >= 2 and la_r > ar_r and ar_l >= 2 and ar_l > la_l:
                    paired_rows.append((t_left, t_right))
                    matched_rows += 1
                    continue
            elif len(grp_rtl) == 1:
                split = _split_merged_bilingual(grp_rtl[0].text)
                if split is not None:
                    paired_rows.append(split)
                    matched_rows += 1
                    continue
            else:
                # 3+ fragments on one baseline: separate Arabic fragments from Latin fragments
                ar_parts = []
                la_parts = []
                for ln in grp_rtl:
                    a, la = _script_counts(ln.text)
                    if a > la and a > 0:
                        ar_parts.append(ln.text.strip())
                    elif la > a and la > 0:
                        la_parts.append(ln.text.strip())
                if ar_parts and la_parts:
                    paired_rows.append((" ".join(ar_parts), " ".join(reversed(la_parts))))
                    matched_rows += 1
                    continue

    if matched_rows >= 8 and total_rows > 0 and (matched_rows / total_rows) >= 0.62:
        return paired_rows
    return None


def detect_page_columns(page: Page) -> int:
    """Return 2 if ``page`` is a genuine 2-column portrait page, else 1."""
    w, h = float(page.width or 0), float(page.height or 0)
    if w <= 0 or h <= 0 or w > 1.15 * h:
        return 1
    hm = line_height([ln.box for ln in page.lines]) if page.lines else 24.0
    content_boxes: list[tuple[float, float, float, float]] = [
        (float(ln.box[0]), float(ln.box[1]), float(ln.box[2]), float(ln.box[3]))
        for ln in page.lines
        if ln.role not in OUT_OF_FLOW
        and ln.role not in (Role.PAGE_NUMBER, Role.HEADER)
        and not is_vertical_edge_noise(ln.box, ln.text, w, hm)
    ]
    asset_boxes: list[tuple[float, float, float, float]] = [
        (float(a.box[0]), float(a.box[1]), float(a.box[2]), float(a.box[3]))
        for a in page.assets
        if a.label in ("picture", "table")
    ]
    if len(content_boxes) < 6:
        return 1

    # Search for a clear vertical gutter near center [0.44w .. 0.56w]
    best_gutter = 0.5 * w
    best_cross = len(content_boxes) + 1
    for step in range(25):
        gx = (0.44 + 0.12 * (step / 24.0)) * w
        # Allow tiny 0.3% graze at the gutter boundary
        cross = sum(1 for b in content_boxes if b[0] < gx - 0.005 * w and b[2] > gx + 0.005 * w)
        if cross < best_cross:
            best_cross = cross
            best_gutter = gx

    # Wide full-page figures/captions may cross the center (like Page 250 bottom map);
    # what matters is whether body lines above/beside form two distinct side-by-side columns.
    right_lines = [b for b in content_boxes if b[0] >= best_gutter - 0.01 * w]
    left_lines = [b for b in content_boxes if b[2] <= best_gutter + 0.01 * w]
    right_assets = [b for b in asset_boxes if b[0] >= best_gutter - 0.02 * w]
    left_assets = [b for b in asset_boxes if b[2] <= best_gutter + 0.02 * w]

    has_right = len(right_lines) >= 4 or (len(right_lines) >= 1 and len(right_assets) >= 1)
    has_left = len(left_lines) >= 4 or (len(left_lines) >= 1 and len(left_assets) >= 1)
    if not (has_right and has_left):
        return 1

    # Verify vertical overlap between right and left halves (side-by-side, not stacked)
    r_all = right_lines + right_assets
    l_all = left_lines + left_assets
    r_y0, r_y1 = min(b[1] for b in r_all), max(b[3] for b in r_all)
    l_y0, l_y1 = min(b[1] for b in l_all), max(b[3] for b in l_all)
    overlap = min(r_y1, l_y1) - max(r_y0, l_y0)
    min_span = max(1.0, min(r_y1 - r_y0, l_y1 - l_y0))
    if overlap < 0.25 * min_span:
        return 1

    # Crossing text lines must be a small minority (< 22% of text lines)
    if best_cross > max(3, int(0.22 * len(content_boxes))):
        return 1
    return 2


IMAGE_MIME_BY_EXT: dict[str, str] = {
    "png": "image/png",
    "jpg": "image/jpeg",
    "jpeg": "image/jpeg",
    "gif": "image/gif",
    "bmp": "image/bmp",
    "tif": "image/tiff",
    "tiff": "image/tiff",
    "webp": "image/webp",
}
_EXT_BY_FORMAT = {
    "PNG": "png",
    "JPEG": "jpg",
    "JPG": "jpg",
    "GIF": "gif",
    "BMP": "bmp",
    "TIFF": "tiff",
    "WEBP": "webp",
}


def detect_image_format(raw_bytes: bytes, name: str = "") -> tuple[str, str]:
    """Return ``(extension_without_dot, mime)`` for raw image bytes (magic, then PIL, then suffix).

    Used when assets are preserved byte-for-byte (``compress_images=False``) so a preserved
    JPEG is written as ``.jpg`` with ``image/jpeg`` instead of being mislabelled as PNG.
    """
    data = bytes(raw_bytes)
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg", "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png", "image/png"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "gif", "image/gif"
    if data.startswith(b"BM"):
        return "bmp", "image/bmp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff", "image/tiff"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "webp", "image/webp"
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = (im.format or "").upper()
        if fmt in _EXT_BY_FORMAT:
            ext = _EXT_BY_FORMAT[fmt]
            return ext, IMAGE_MIME_BY_EXT[ext]
    except Exception:
        pass
    suffix = Path(name).suffix.lower().lstrip(".")
    if suffix in IMAGE_MIME_BY_EXT:
        ext = "jpg" if suffix == "jpeg" else suffix
        return ext, IMAGE_MIME_BY_EXT[suffix]
    return "png", "image/png"


def optimize_image_bytes(
    raw_bytes: bytes,
    *,
    max_dim: int = 1600,
    jpeg_quality: int = 85,
) -> tuple[bytes, str, tuple[int, int]]:
    """Compress photographic PNGs to JPEG (when significantly smaller) for lean DOCX/EPUB files.

    Returns ``(image_bytes, extension_without_dot, (width, height))``.  When the original bytes
    are kept unchanged (``compress_images`` optimization would not help), the reported extension
    is the real source format (e.g. ``jpg`` for a JPEG, not always ``png``).
    """
    with Image.open(io.BytesIO(raw_bytes)) as im:
        im.load()
        orig_size = im.size
        has_transparency = im.mode in ("RGBA", "LA", "PA", "RGBa") or (im.mode == "P" and "transparency" in im.info)
        work = im
        if max(work.size) > max_dim:
            scale = max_dim / max(work.size)
            new_size = (max(1, round(work.width * scale)), max(1, round(work.height * scale)))
            work = work.resize(new_size, Image.Resampling.LANCZOS)

        if not has_transparency:
            rgb = work if work.mode in ("RGB", "L") else work.convert("RGB")
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=jpeg_quality, optimize=True, progressive=True)
            jpg_bytes = buf.getvalue()
            if len(jpg_bytes) < int(0.8 * len(raw_bytes)) or work.size != orig_size:
                return jpg_bytes, "jpg", rgb.size

        if work.size != orig_size:
            buf = io.BytesIO()
            work.save(buf, format="PNG", optimize=True)
            return buf.getvalue(), "png", work.size
        ext, _mime = detect_image_format(raw_bytes)
        return raw_bytes, ext, orig_size
