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

from PIL import Image

PKG_DIR = Path(__file__).resolve().parent
ROOT_DIR = PKG_DIR.parent
BRAND_DIR = ROOT_DIR / "assets" / "branding"

# Official SIRAG Brand Palette (RGB)
BANNER_DARK = (6, 47, 40)  # #062F28
DEEP_GREEN = (11, 77, 44)  # #0B4D2C
WARM_GOLD = (192, 138, 20)  # #C08A14
LIGHT_GOLD = (231, 185, 75)  # #E7B94B
CREAM = (248, 245, 233)  # #F8F5E9
DARK_SUPPORT = (30, 42, 36)  # #1E2A24

DEFAULT_SVG_MASTER = BRAND_DIR / "sirag-ocr-emblem.svg"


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


def _read_version() -> str:
    ver_file = ROOT_DIR / "VERSION"
    if ver_file.is_file():
        return ver_file.read_text(encoding="utf-8").strip() or "2.0.0"
    return "2.0.0"


def _qt_app():
    from PySide6.QtGui import QGuiApplication

    return QGuiApplication.instance() or QGuiApplication([])


def _arabic_font(pt_size: int, *, bold: bool = False):
    from PySide6.QtGui import QFont

    for fam in ("Segoe UI", "Cairo", "Tahoma", "Arial"):
        f = QFont(fam, pt_size)
        f.setBold(bold)
        if f.exactMatch() or fam == "Arial":
            return f
    f = QFont("Segoe UI", pt_size)
    f.setBold(bold)
    return f


def build_splash(logo_png: Path) -> Path:
    """Render crisp 100% Arabic RTL splash screen using PySide6 QPainter and the official SIRAG emblem."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap

    _ = _qt_app()
    version = _read_version()
    w, h = 600, 320
    scale = 2  # Render at 2x then smooth-downscale for razor-sharp Arabic text & logo
    img = QImage(w * scale, h * scale, QImage.Format.Format_ARGB32)
    img.fill(QColor(*BANNER_DARK))

    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    p.scale(scale, scale)

    # Subtle emerald depth gradient matching the GUI header
    bg_grad = QLinearGradient(0, 0, w, h)
    bg_grad.setColorAt(0.0, QColor("#052620"))
    bg_grad.setColorAt(0.6, QColor("#062F28"))
    bg_grad.setColorAt(1.0, QColor("#0B4D2C"))
    p.fillRect(QRectF(0, 0, w, h), bg_grad)

    # Top & bottom gold accent bars + crisp outer gold frame
    p.fillRect(QRectF(0, 0, w, 5), QColor(*LIGHT_GOLD))
    p.fillRect(QRectF(0, h - 4, w, 4), QColor(*WARM_GOLD))
    p.setPen(QPen(QColor(*WARM_GOLD), 2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(1, 1, w - 2, h - 2))

    # Official SIRAG Arabic OCR emblem placed on the right (RTL natural reading start)
    logo_size = 128
    logo_x = w - 34 - logo_size
    logo_y = 54
    logo_pix = QPixmap(str(logo_png)).scaled(
        logo_size * scale,
        logo_size * scale,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    logo_pix.setDevicePixelRatio(scale)
    p.drawPixmap(logo_x, logo_y, logo_pix)

    # Arabic RTL text column to the left of the logo
    text_left = 28
    text_right = logo_x - 22
    text_w = text_right - text_left
    rtl_flags = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter

    # Title
    p.setFont(_arabic_font(20, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(QRectF(text_left, 56, text_w, 42), rtl_flags, "سِرَاج للتعرف الضوئي العربي")

    # Subtitle
    p.setFont(_arabic_font(10, bold=False))
    p.setPen(QColor(*CREAM))
    p.drawText(
        QRectF(text_left, 102, text_w, 28),
        rtl_flags,
        "محرك عربي عصبي أوفلاين • تخطيط 1-إلى-1 وحفظ التشكيل",
    )

    # Feature pill badge (RTL right-aligned)
    badge_text = "أوفلاين 100%  •  محرك هجين + 8 نماذج ذكاء اصطناعي"
    badge_font = _arabic_font(9, bold=True)
    p.setFont(badge_font)
    fm = p.fontMetrics()
    bw = min(text_w, fm.horizontalAdvance(badge_text) + 30)
    bh = 32
    bx = text_right - bw
    by = 140
    pill_path = QPainterPath()
    pill_path.addRoundedRect(QRectF(bx, by, bw, bh), bh / 2.0, bh / 2.0)
    p.fillPath(pill_path, QColor(*DEEP_GREEN))
    p.setPen(QPen(QColor(*LIGHT_GOLD), 1.2))
    p.drawPath(pill_path)
    p.setPen(QColor(*CREAM))
    p.drawText(QRectF(bx, by, bw, bh), Qt.AlignmentFlag.AlignCenter, badge_text)

    # Developer attribution cleanly tucked right below the offline pill
    p.setFont(_arabic_font(9, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(
        QRectF(text_left, by + bh + 10, text_w, 24),
        rtl_flags,
        "بواسطة أحمد إبراهيم  •  منظومة سِرَاج",
    )

    # Divider line
    p.setPen(QPen(QColor(25, 92, 68), 1.2))
    p.drawLine(30, 224, w - 30, 224)

    # Footer status (right) + version (left)
    p.setFont(_arabic_font(9, bold=False))
    p.setPen(QColor(195, 220, 208))
    p.drawText(
        QRectF(180, 240, w - 210, 28),
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        "جاري تهيئة محرك سِرَاج والنماذج المدمجة...",
    )

    p.setFont(_arabic_font(9, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(
        QRectF(30, 240, 150, 28),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        f"الإصدار {version}  •  سِرَاج",
    )

    # Subtle bottom progress rail decoration
    rail_path = QPainterPath()
    rail_path.addRoundedRect(QRectF(30, 280, w - 60, 5), 2.5, 2.5)
    p.fillPath(rail_path, QColor(14, 72, 56))
    chunk_grad = QLinearGradient(w - 30, 0, w - 250, 0)
    chunk_grad.setColorAt(0.0, QColor(*LIGHT_GOLD))
    chunk_grad.setColorAt(1.0, QColor("#18804C"))
    chunk_path = QPainterPath()
    chunk_path.addRoundedRect(QRectF(w - 30 - 210, 280, 210, 5), 2.5, 2.5)
    p.fillPath(chunk_path, chunk_grad)

    p.end()

    final_img = img.scaled(
        w,
        h,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    splash_path = PKG_DIR / "splash.png"
    final_img.save(str(splash_path), "PNG")
    return splash_path


def build_installer_bitmaps(logo_png: Path) -> tuple[Path, Path]:
    """Generate crisp high-DPI Arabic 24-bit BMP banners for Inno Setup 6 modern wizard using the official logo."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap

    _ = _qt_app()
    version = _read_version()

    # Modern high-DPI wizard side panel (246x471 preserves exact 164:314 ratio cleanly)
    sw, sh = 246, 471
    scale = 2
    side_img = QImage(sw * scale, sh * scale, QImage.Format.Format_RGB888)
    side_img.fill(QColor(*BANNER_DARK))

    p = QPainter(side_img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    p.scale(scale, scale)

    bg = QLinearGradient(0, 0, sw, sh)
    bg.setColorAt(0.0, QColor("#041F1A"))
    bg.setColorAt(0.55, QColor("#062F28"))
    bg.setColorAt(1.0, QColor("#0B4D2C"))
    p.fillRect(QRectF(0, 0, sw, sh), bg)

    p.fillRect(QRectF(0, 0, sw, 6), QColor(*LIGHT_GOLD))
    p.fillRect(QRectF(0, sh - 6, sw, 6), QColor(*WARM_GOLD))
    p.setPen(QPen(QColor(*WARM_GOLD), 2))
    p.drawLine(sw - 1, 0, sw - 1, sh)

    # Official SIRAG emblem
    icon_size = 136
    icon_pix = QPixmap(str(logo_png)).scaled(
        icon_size * scale,
        icon_size * scale,
        Qt.AspectRatioMode.KeepAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    icon_pix.setDevicePixelRatio(scale)
    p.drawPixmap((sw - icon_size) // 2, 48, icon_pix)

    p.setFont(_arabic_font(20, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(QRectF(14, 202, sw - 28, 38), Qt.AlignmentFlag.AlignCenter, "سِرَاج")

    p.setFont(_arabic_font(12, bold=True))
    p.setPen(QColor(*CREAM))
    p.drawText(QRectF(14, 244, sw - 28, 30), Qt.AlignmentFlag.AlignCenter, "للتعرف الضوئي العربي")

    # Gold-bordered version pill
    pill_w, pill_h = 148, 30
    pill_x, pill_y = (sw - pill_w) / 2.0, 290.0
    pill = QPainterPath()
    pill.addRoundedRect(QRectF(pill_x, pill_y, pill_w, pill_h), 15, 15)
    p.fillPath(pill, QColor(*DEEP_GREEN))
    p.setPen(QPen(QColor(*LIGHT_GOLD), 1.3))
    p.drawPath(pill)
    p.setFont(_arabic_font(10, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(QRectF(pill_x, pill_y, pill_w, pill_h), Qt.AlignmentFlag.AlignCenter, f"الإصدار {version}")

    p.setPen(QPen(QColor(25, 92, 68), 1.2))
    p.drawLine(32, 344, sw - 32, 344)

    p.setFont(_arabic_font(10, bold=False))
    p.setPen(QColor(195, 220, 208))
    p.drawText(QRectF(14, 360, sw - 28, 26), Qt.AlignmentFlag.AlignCenter, "أوفلاين 100% • 8 نماذج")

    p.setFont(_arabic_font(9, bold=False))
    p.setPen(QColor(175, 208, 192))
    p.drawText(QRectF(14, 388, sw - 28, 24), Qt.AlignmentFlag.AlignCenter, "نسق 1:1 • معادلات • جداول")

    p.setFont(_arabic_font(10, bold=True))
    p.setPen(QColor(*LIGHT_GOLD))
    p.drawText(QRectF(14, 424, sw - 28, 26), Qt.AlignmentFlag.AlignCenter, "بواسطة أحمد إبراهيم")
    p.end()

    side_final = side_img.scaled(
        sw,
        sh,
        Qt.AspectRatioMode.IgnoreAspectRatio,
        Qt.TransformationMode.SmoothTransformation,
    )
    side_path = PKG_DIR / "wizard_side.bmp"
    side_final.save(str(side_path), "BMP")

    # High-DPI small header wizard icon (84x84 with official SIRAG emblem)
    small = Image.new("RGB", (84, 84), BANNER_DARK)
    sm_icon = Image.open(logo_png).convert("RGBA").resize((72, 72), Image.Resampling.LANCZOS)
    small.paste(sm_icon, (6, 6), sm_icon)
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
