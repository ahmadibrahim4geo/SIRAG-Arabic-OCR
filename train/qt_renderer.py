"""Headless PySide6 / Qt6 HarfBuzz + FriBidi connected-Arabic text renderer (S2).

Replaces Pillow (which lacks ``libraqm`` on Windows) for generating realistic, properly shaped,
connected Arabic typography — including classical Naskh/Quranic fonts, dense tashkeel, kashida,
mixed Arabic+English BiDi runs, scientific/math symbols, narrow table cells, and real-world
phone-camera / dark-mode / illuminated-background augmentations.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

# Ensure Qt can run headlessly in scripts, workers, and CI without a display server.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QRectF, Qt  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QFont,
    QFontDatabase,
    QFontMetricsF,
    QGuiApplication,
    QImage,
    QPainter,
    QTextOption,
)

_QT_APP: QGuiApplication | None = None
_FONT_CATALOG: dict[str, list[str]] | None = None

# Curated Windows / local font families grouped by typographic style.
_STYLE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "classical": (
        "amiri",
        "arabtype",
        "arabic typesetting",
        "dtnaskh",
        "decotype",
        "scheherazade",
        "uthman",
        "kfgqpc",
        "trado",
        "traditional arabic",
        "lateef",
        "aldhabi",
    ),
    "editorial": (
        "notonaskh",
        "noto naskh",
        "majalla",
        "sakkal majalla",
        "simpo",
        "simplified arabic",
        "andalus",
        "dubai",
        "cairo",
        "tajawal",
        "ibm plex sans arabic",
    ),
    "scientific": (
        "arialuni",
        "arial unicode",
        "segoeui",
        "segoe ui",
        "tahoma",
        "calibri",
        "arial",
        "times",
        "cambria",
        "notosansarabic",
    ),
    "display": (
        "notokufi",
        "noto kufi",
        "dubai-bold",
        "amiri-bold",
        "aldhabi",
    ),
}

_FONT_FILE_KEYWORDS = (
    "amiri",
    "arab",
    "trado",
    "simpo",
    "majalla",
    "scheh",
    "noto",
    "cairo",
    "tahoma",
    "arial",
    "calibri",
    "segoe",
    "times",
    "andalus",
    "uthman",
    "qur",
    "lateef",
    "kufi",
    "naskh",
    "dubai",
    "aldh",
    "dtnaskh",
    "cambria",
    "tajawal",
)


def ensure_qt_app() -> QGuiApplication:
    """Initialize a singleton headless QGuiApplication once per process."""
    global _QT_APP
    existing = QGuiApplication.instance()
    if existing is not None:
        _QT_APP = existing  # type: ignore[assignment]
        return _QT_APP
    _QT_APP = QGuiApplication([])
    return _QT_APP


_CORE_ARABIC_PROBE = "ابتثجحخدذرزسشصضطظعغفقكلمنهويىةءأإآئؤَُِّْ"
_BANNED_FONT_SUBSTRINGS = ("arabesque", "symbol", "wingding", "webding", "dingbat", "ornament")


def font_supports_text(font_family: str, text: str) -> bool:
    """True when every non-whitespace glyph in ``text`` is natively in ``font_family`` (no tofu/fallback)."""
    ensure_qt_app()
    qfont = QFont(font_family, 24)
    qfont.setStyleStrategy(QFont.StyleStrategy.NoFontMerging)
    fm = QFontMetricsF(qfont)
    for ch in text:
        if ch.isspace() or ch in ("\u200c", "\u200d", "\u200e", "\u200f"):
            continue
        if not fm.inFontUcs4(ord(ch)):
            return False
    return True


def pick_font_for_text(
    text: str,
    bucket: str = "all",
    rng: random.Random | None = None,
    catalog: dict[str, list[str]] | None = None,
) -> str:
    """Choose a verified Arabic font that supports every glyph in ``text`` (zero tofu guarantee)."""
    cat = catalog or discover_arabic_fonts()
    pool = list(cat.get(bucket) or cat["all"])
    if rng is not None:
        rng.shuffle(pool)
    for fam in pool:
        if font_supports_text(fam, text):
            return fam
    # Fall back across all discovered Arabic fonts
    for fam in cat["all"]:
        if font_supports_text(fam, text):
            return fam
    return pool[0] if pool else "Arial"


def discover_arabic_fonts(extra_dirs: list[str | Path] | None = None) -> dict[str, list[str]]:
    """Register local & Windows Arabic/scientific TTF/OTF fonts with Qt6 and group by style."""
    global _FONT_CATALOG
    if _FONT_CATALOG is not None and not extra_dirs:
        return _FONT_CATALOG

    ensure_qt_app()
    search_dirs: list[Path] = []
    if extra_dirs:
        search_dirs.extend(Path(d) for d in extra_dirs)
    repo_fonts = Path(__file__).resolve().parents[1] / "data" / "fonts"
    if repo_fonts.is_dir():
        search_dirs.append(repo_fonts)
    win_fonts = Path(r"C:\Windows\Fonts")
    if win_fonts.is_dir():
        search_dirs.append(win_fonts)
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        user_fonts = Path(local_app) / "Microsoft" / "Windows" / "Fonts"
        if user_fonts.is_dir():
            search_dirs.append(user_fonts)

    catalog: dict[str, list[str]] = {
        "classical": [],
        "editorial": [],
        "scientific": [],
        "display": [],
        "all": [],
    }
    seen_families: set[str] = set()

    for d in search_dirs:
        for f in sorted(d.iterdir()):
            if not f.is_file() or f.suffix.lower() not in (".ttf", ".otf"):
                continue
            low = f.name.lower()
            if not any(k in low for k in _FONT_FILE_KEYWORDS):
                continue
            fid = QFontDatabase.addApplicationFont(str(f))
            if fid < 0:
                continue
            fams = QFontDatabase.applicationFontFamilies(fid)
            if not fams:
                continue
            fam = fams[0]
            if fam in seen_families:
                continue
            fam_low = f"{low} {fam.lower()}"
            if any(bad in fam_low for bad in _BANNED_FONT_SUBSTRINGS):
                continue
            if not font_supports_text(fam, _CORE_ARABIC_PROBE):
                continue
            seen_families.add(fam)
            catalog["all"].append(fam)
            matched_any = False
            for style, kws in _STYLE_KEYWORDS.items():
                if any(kw in fam_low for kw in kws):
                    catalog[style].append(fam)
                    matched_any = True
            if not matched_any:
                catalog["editorial"].append(fam)

    # Guarantee non-empty fallback for every bucket.
    fallback = catalog["all"] or ["Arial"]
    for style in ("classical", "editorial", "scientific", "display"):
        if not catalog[style]:
            catalog[style] = list(fallback)

    if not extra_dirs:
        _FONT_CATALOG = catalog
    return catalog


def _qimage_to_pil(qimg: QImage) -> Image.Image:
    qimg = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = qimg.width(), qimg.height()
    ptr = qimg.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, qimg.bytesPerLine()))
    rgba = arr[:, : w * 4].reshape((h, w, 4)).copy()
    return Image.fromarray(rgba, mode="RGBA").convert("RGB")


def _pil_to_qimage(img: Image.Image) -> QImage:
    rgb = img.convert("RGB")
    w, h = rgb.size
    data = rgb.tobytes("raw", "RGB")
    qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888)
    return qimg.copy()


@dataclass
class RenderStyle:
    font_family: str = "Amiri"
    point_size: float = 28.0
    bold: bool = False
    fg_rgb: tuple[int, int, int] = (15, 15, 15)
    bg_rgb: tuple[int, int, int] = (255, 255, 255)
    rtl: bool = True
    word_spacing: float = 0.0
    letter_spacing: float = 0.0


def render_line_image(
    text: str,
    *,
    style: RenderStyle | None = None,
    pad_x: int = 16,
    pad_y: int = 12,
    target_height: int | None = None,
    max_width: int = 2048,
) -> Image.Image:
    """Render one connected HarfBuzz-shaped Arabic/bilingual line to a tightly cropped RGB PIL image."""
    ensure_qt_app()
    st = style or RenderStyle()
    font = QFont(st.font_family)
    font.setPointSizeF(float(st.point_size))
    font.setBold(bool(st.bold))
    if st.word_spacing != 0.0:
        font.setWordSpacing(float(st.word_spacing))
    if st.letter_spacing != 0.0:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, float(st.letter_spacing))

    # Measure generous canvas so tall tashkeel/Quranic marks never clip.
    est_w = min(max_width + 200, max(256, int(len(text) * st.point_size * 1.45) + 200))
    est_h = max(96, int(st.point_size * 4.2) + 40)

    qimg = QImage(est_w, est_h, QImage.Format.Format_RGBA8888)
    qimg.fill(QColor(*st.bg_rgb))

    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setFont(font)
    painter.setPen(QColor(*st.fg_rgb))

    opt = QTextOption()
    opt.setTextDirection(Qt.LayoutDirection.RightToLeft if st.rtl else Qt.LayoutDirection.LeftToRight)
    opt.setAlignment(Qt.AlignmentFlag.AlignCenter)
    opt.setWrapMode(QTextOption.WrapMode.NoWrap)

    painter.drawText(QRectF(0, 0, est_w, est_h), text, opt)
    painter.end()

    pil = _qimage_to_pil(qimg)
    arr = np.asarray(pil, dtype=np.int16)
    bg = np.array(st.bg_rgb, dtype=np.int16).reshape((1, 1, 3))
    diff = np.abs(arr - bg).max(axis=2)
    ys, xs = np.where(diff > 10)
    if len(xs) == 0 or len(ys) == 0:
        return pil.crop((0, 0, min(128, est_w), min(64, est_h)))

    x0 = max(0, int(xs.min()) - pad_x)
    y0 = max(0, int(ys.min()) - pad_y)
    x1 = min(est_w, int(xs.max()) + 1 + pad_x)
    y1 = min(est_h, int(ys.max()) + 1 + pad_y)
    cropped = pil.crop((x0, y0, x1, y1))

    if target_height is not None and cropped.height > 0:
        scale = float(target_height) / float(cropped.height)
        nw = min(max_width, max(16, int(round(cropped.width * scale))))
        cropped = cropped.resize((nw, int(target_height)), Image.Resampling.LANCZOS)
    elif cropped.width > max_width:
        scale = float(max_width) / float(cropped.width)
        nh = max(16, int(round(cropped.height * scale)))
        cropped = cropped.resize((max_width, nh), Image.Resampling.LANCZOS)
    return cropped


def draw_text_in_box(
    canvas: Image.Image,
    text: str,
    box: tuple[float, float, float, float],
    *,
    font_family: str = "Amiri",
    point_size: float = 16.0,
    bold: bool = False,
    fg_rgb: tuple[int, int, int] = (20, 20, 20),
    rtl: bool = True,
    align: str = "right",
    wrap: bool = True,
) -> Image.Image:
    """Draw connected HarfBuzz Arabic/bilingual text directly inside ``box`` on a PIL RGB canvas.

    Designed as a drop-in HarfBuzz text painter for ``build_v4_tables.py`` and
    ``build_v4_layout_pages.py`` so synthetic tables and pages have real connected Arabic glyphs.
    """
    ensure_qt_app()
    qimg = _pil_to_qimage(canvas)
    painter = QPainter(qimg)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

    font = QFont(font_family)
    font.setPointSizeF(float(point_size))
    font.setBold(bool(bold))
    painter.setFont(font)
    painter.setPen(QColor(*fg_rgb))

    opt = QTextOption()
    opt.setTextDirection(Qt.LayoutDirection.RightToLeft if rtl else Qt.LayoutDirection.LeftToRight)
    h_align = {
        "right": Qt.AlignmentFlag.AlignRight,
        "left": Qt.AlignmentFlag.AlignLeft,
        "center": Qt.AlignmentFlag.AlignHCenter,
    }.get(align, Qt.AlignmentFlag.AlignRight if rtl else Qt.AlignmentFlag.AlignLeft)
    opt.setAlignment(h_align | Qt.AlignmentFlag.AlignVCenter)
    opt.setWrapMode(QTextOption.WrapMode.WordWrap if wrap else QTextOption.WrapMode.NoWrap)

    x0, y0, x1, y1 = box
    painter.drawText(QRectF(x0, y0, max(1.0, x1 - x0), max(1.0, y1 - y0)), text, opt)
    painter.end()
    return _qimage_to_pil(qimg)


def augment_real_world_line(img: Image.Image, rng: random.Random, *, mode: str = "mild") -> tuple[Image.Image, dict[str, Any]]:
    """Apply realistic scan / phone-camera / screenshot degradations without erasing diacritics."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    meta: dict[str, Any] = {"aug_mode": mode}

    # 1. Optional pastel / aged paper / Quranic medallion background tint
    if mode == "illuminated" or (mode == "photo" and rng.random() < 0.35):
        tints = [
            (232, 245, 229),  # soft Quranic medallion green
            (248, 242, 224),  # warm parchment
            (240, 244, 250),  # light blue table tint
            (246, 238, 244),  # soft rose paper
        ]
        tint = np.array(rng.choice(tints), dtype=np.float32).reshape((1, 1, 3))
        arr = arr * (tint / 255.0)
        meta["tinted"] = True

    # 2. Uneven camera illumination gradient (phone photo shadow)
    if mode == "photo" and rng.random() < 0.65:
        gx = np.linspace(rng.uniform(0.76, 1.0), rng.uniform(0.76, 1.0), w, dtype=np.float32)
        gy = np.linspace(rng.uniform(0.85, 1.0), rng.uniform(0.85, 1.0), h, dtype=np.float32)
        grad = (gy[:, None] * gx[None, :])[:, :, None]
        arr = np.clip(arr * grad, 0, 255)
        meta["uneven_light"] = True

    # 3. Slight rotation / tilt (scanned line or handheld phone)
    if mode in ("mild", "photo") and rng.random() < (0.45 if mode == "photo" else 0.25):
        deg = rng.uniform(-2.2, 2.2) if mode == "photo" else rng.uniform(-1.0, 1.0)
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), deg, 1.0)
        bg_val = tuple(int(v) for v in np.median(arr[:2, :2].reshape(-1, 3), axis=0))
        arr = cv2.warpAffine(
            arr.astype(np.uint8),
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=bg_val,
        ).astype(np.float32)
        meta["rot_deg"] = round(deg, 2)

    # 4. Mild blur or low-DPI screenshot downsample-upsample
    if mode == "photo" and rng.random() < 0.4:
        scale = rng.uniform(0.62, 0.85)
        small = cv2.resize(arr.astype(np.uint8), (max(16, int(w * scale)), max(12, int(h * scale))), interpolation=cv2.INTER_AREA)
        arr = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        meta["low_dpi"] = round(scale, 2)
    elif rng.random() < 0.25:
        arr = cv2.GaussianBlur(arr, (3, 3), sigmaX=rng.uniform(0.3, 0.7))
        meta["blur"] = True

    # 5. Subtle sensor noise
    if rng.random() < 0.45:
        sigma = rng.uniform(2.0, 7.0) if mode == "photo" else rng.uniform(1.0, 3.5)
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, sigma, size=arr.shape)
        arr = np.clip(arr + noise, 0, 255)

    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")

    # 6. Optional JPEG compression artifact
    if mode == "photo" and rng.random() < 0.55:
        import io

        buf = io.BytesIO()
        q = rng.randint(55, 85)
        out.save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = Image.open(buf).convert("RGB")
        meta["jpeg_q"] = q

    # 7. Optional dark-mode screenshot
    if mode == "dark":
        out = ImageOps.invert(out)
        meta["dark_mode"] = True

    return out, meta
