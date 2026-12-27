"""Render production SIRAG Arabic OCR icon (.ico), PNG logos, and splash screen from vector SVG masters.

Strictly enforces the official SIRAG Brand Kit palette:
  Banner Dark:   #062F28
  Deep Green:    #0B4D2C
  Warm Gold:     #C08A14
  Light Gold:    #E7B94B
  Ivory Cream:   #F8F5E9
  Dark Support:  #1E2A24
"""

from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent
BRAND_DIR = ROOT_DIR / "assets" / "branding"

# Official SIRAG Brand Palette (RGB)
BANNER_DARK = (6, 47, 40)      # #062F28
DEEP_GREEN = (11, 77, 44)      # #0B4D2C
WARM_GOLD = (192, 138, 20)     # #C08A14
LIGHT_GOLD = (231, 185, 75)    # #E7B94B
CREAM = (248, 245, 233)        # #F8F5E9
DARK_SUPPORT = (30, 42, 36)    # #1E2A24

DEFAULT_SVG_MASTER = BRAND_DIR / "sirag-ocr-emblem.svg"


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\tahomabd.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeui.ttf",
            r"C:\Windows\Fonts\tahoma.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ]
    )
    for path in candidates:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_svg_to_png(svg_path: Path, out_png: Path, size: int = 512) -> Path:
    """Rasterize crisp vector SVG to PNG using PySide6 QtSvg (available in build venv)."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QGuiApplication, QImage, QPainter
    from PySide6.QtSvg import QSvgRenderer

    app = QGuiApplication.instance() or QGuiApplication([])
    renderer = QSvgRenderer(str(svg_path))
    if not renderer.isValid():
        raise ValueError(f"Invalid SVG file: {svg_path}")

    vb = renderer.viewBoxF()
    aspect = vb.width() / max(1.0, vb.height())
    if aspect >= 1.0:
        w, h = size, max(1, int(round(size / aspect)))
    else:
        w, h = max(1, int(round(size * aspect))), size

    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    dx = (size - w) / 2.0
    dy = (size - h) / 2.0
    renderer.render(painter, QRectF(dx, dy, w, h))
    painter.end()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(str(out_png), "PNG")
    _ = app
    return out_png


def build_logo_and_icon(logo_src: Path) -> tuple[Path, Path]:
    BRAND_DIR.mkdir(parents=True, exist_ok=True)
    brand_logo_png = BRAND_DIR / "sirag-ocr-emblem-512.png"
    pkg_logo_png = PKG_DIR / "sirag_ocr_logo.png"
    ico_path = PKG_DIR / "sirag_ocr.ico"

    if logo_src.suffix.lower() == ".svg":
        render_svg_to_png(logo_src, brand_logo_png, size=512)
        clean_png = Image.open(brand_logo_png).convert("RGBA")
    else:
        clean_png = Image.open(logo_src).convert("RGBA").resize((512, 512), Image.Resampling.LANCZOS)
        clean_png.save(brand_logo_png, format="PNG", optimize=True)

    clean_png.save(pkg_logo_png, format="PNG", optimize=True)
    clean_png.save(
        ico_path,
        format="ICO",
        sizes=[(256, 256), (128, 128), (64, 64), (48, 48), (32, 32), (16, 16)],
    )
    return brand_logo_png, ico_path


def build_splash(logo_png: Path) -> Path:
    w, h = 580, 310
    img = Image.new("RGB", (w, h), BANNER_DARK)
    draw = ImageDraw.Draw(img)

    # Flat crisp SIRAG architectural surface (#062F28) with subtle deep-green right accent
    draw.rectangle([0, 0, w, 5], fill=LIGHT_GOLD)
    draw.rectangle([0, h - 4, w, h], fill=WARM_GOLD)
    draw.rectangle([0, 0, w - 1, h - 1], outline=WARM_GOLD, width=2)

    icon = Image.open(logo_png).convert("RGBA").resize((116, 116), Image.Resampling.LANCZOS)
    img.paste(icon, (32, 56), icon)

    title_font = _load_font(34, bold=True)
    sub_font = _load_font(15, bold=False)
    badge_font = _load_font(13, bold=True)
    foot_font = _load_font(13, bold=False)

    draw.text((168, 60), "SIRAG Arabic OCR", font=title_font, fill=LIGHT_GOLD)
    draw.text((170, 106), "Offline Neural Arabic OCR & 1-to-1 Layout Engine", font=sub_font, fill=CREAM)

    badge_text = "100% OFFLINE  |  HYBRID DIGITAL + 7 ONNX MODELS"
    tb = draw.textbbox((0, 0), badge_text, font=badge_font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    bx, by = 170, 142
    pad_x, pad_y = 14, 7
    draw.rounded_rectangle(
        [bx, by, bx + tw + 2 * pad_x, by + th + 2 * pad_y],
        radius=(th + 2 * pad_y) // 2,
        fill=DEEP_GREEN,
        outline=LIGHT_GOLD,
        width=1,
    )
    draw.text((bx + pad_x, by + pad_y - tb[1]), badge_text, font=badge_font, fill=CREAM)

    draw.line([(32, 224), (w - 32, 224)], fill=(25, 92, 68), width=1)
    draw.text((32, 242), "Starting SIRAG Arabic OCR v2 engine...", font=foot_font, fill=(195, 220, 208))
    draw.text((w - 134, 242), "v2.0.0  •  SIRAG", font=foot_font, fill=LIGHT_GOLD)

    splash_path = PKG_DIR / "splash.png"
    img.save(splash_path, format="PNG")
    return splash_path


def build_installer_bitmaps(logo_png: Path) -> tuple[Path, Path]:
    """Generate branded 24-bit BMP banners for Inno Setup 6 modern wizard."""
    # Left/side wizard image: 164x314
    sw, sh = 164, 314
    side = Image.new("RGB", (sw, sh), BANNER_DARK)
    sd = ImageDraw.Draw(side)
    sd.rectangle([0, 0, sw, 5], fill=LIGHT_GOLD)
    sd.rectangle([0, sh - 5, sw, sh], fill=WARM_GOLD)
    sd.line([(sw - 1, 0), (sw - 1, sh)], fill=WARM_GOLD, width=2)

    icon = Image.open(logo_png).convert("RGBA").resize((104, 104), Image.Resampling.LANCZOS)
    side.paste(icon, ((sw - 104) // 2, 42), icon)

    f_title = _load_font(18, bold=True)
    f_sub = _load_font(11, bold=False)
    f_ver = _load_font(11, bold=True)

    t1 = "SIRAG"
    b1 = sd.textbbox((0, 0), t1, font=f_title)
    sd.text(((sw - (b1[2] - b1[0])) // 2, 162), t1, font=f_title, fill=LIGHT_GOLD)

    t2 = "Arabic OCR"
    b2 = sd.textbbox((0, 0), t2, font=f_sub)
    sd.text(((sw - (b2[2] - b2[0])) // 2, 188), t2, font=f_sub, fill=CREAM)

    sd.line([(26, 220), (sw - 26, 220)], fill=(25, 92, 68), width=1)

    t3 = "v2.0.0"
    b3 = sd.textbbox((0, 0), t3, font=f_ver)
    sd.text(((sw - (b3[2] - b3[0])) // 2, 234), t3, font=f_ver, fill=LIGHT_GOLD)

    t4 = "100% Offline"
    b4 = sd.textbbox((0, 0), t4, font=f_sub)
    sd.text(((sw - (b4[2] - b4[0])) // 2, 256), t4, font=f_sub, fill=(195, 220, 208))

    side_path = PKG_DIR / "wizard_side.bmp"
    side.save(side_path, format="BMP")

    # Small header wizard icon: 55x55
    small = Image.new("RGB", (55, 55), BANNER_DARK)
    sm_icon = Image.open(logo_png).convert("RGBA").resize((47, 47), Image.Resampling.LANCZOS)
    small.paste(sm_icon, (4, 4), sm_icon)
    small_path = PKG_DIR / "wizard_small.bmp"
    small.save(small_path, format="BMP")
    return side_path, small_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build SIRAG Arabic OCR desktop brand assets.")
    parser.add_argument(
        "--logo",
        type=Path,
        default=DEFAULT_SVG_MASTER,
        help="Path to vector SVG or PNG logo master (default: assets/branding/sirag-ocr-emblem.svg)",
    )
    args = parser.parse_args()
    logo_png, ico = build_logo_and_icon(args.logo)
    splash = build_splash(logo_png)
    side_bmp, small_bmp = build_installer_bitmaps(logo_png)
    print(
        "Generated SIRAG Arabic OCR Brand Assets:\n"
        f"  Logo:   {logo_png}\n"
        f"  Icon:   {ico}\n"
        f"  Splash: {splash}\n"
        f"  Wizard: {side_bmp}, {small_bmp}"
    )
