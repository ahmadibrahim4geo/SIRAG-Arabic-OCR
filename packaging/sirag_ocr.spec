# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for building the SIRAG Arabic OCR v3.0.0 (--onedir) application bundle for Inno Setup."""

from pathlib import Path
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_dynamic_libs, collect_submodules

ROOT = Path(SPECPATH).resolve().parent
SRC = ROOT / "src"
MODELS_DIR = ROOT / "build_models"
PKG_DIR = ROOT / "packaging"
BRAND_DIR = ROOT / "assets" / "branding"

if not (MODELS_DIR / "models" / "v2.onnx").is_file():
    raise SystemExit(f"Missing bundled v2 models in {MODELS_DIR}. Ensure models/v2.onnx exists.")

ico_file = PKG_DIR / "sirag_ocr.ico"
logo_file = PKG_DIR / "sirag_ocr_logo.png"
emblem_512 = BRAND_DIR / "sirag-ocr-emblem-512.png"
splash_file = PKG_DIR / "splash.png"

datas = [
    (str(MODELS_DIR), "sirag_ocr_models"),
    (str(ico_file), "sirag_ocr_assets"),
    (str(logo_file), "sirag_ocr_assets"),
]
if emblem_512.is_file():
    datas.append((str(emblem_512), "sirag_ocr_assets"))
datas.append((str(ROOT / "LICENSE"), "."))
datas.append((str(ROOT / "NOTICE"), "."))
binaries = []
hiddenimports = [
    "PySide6.QtSvg",
    "sirag_ocr",
    "sirag_ocr.cli",
    "sirag_ocr.gui",
    "sirag_ocr.hardware",
    "sirag_ocr.ocr",
    "sirag_ocr.bundled",
    "sirag_ocr.review",
    "sirag_ocr.book.academic",
    "sirag_ocr.book.confidence_repair",
    "sirag_ocr.book.convert",
    "sirag_ocr.book.digital_equations",
    "sirag_ocr.book.digital_figures",
    "sirag_ocr.book.digital_tables",
    "sirag_ocr.book.equations",
    "sirag_ocr.book.searchable_pdf",
    "sirag_ocr.book.export",
    "sirag_ocr.book.epub",
    "sirag_ocr.book.render",
    "sirag_ocr.book.layout_fidelity",
    "sirag_ocr.book.spatial_layout",
    "sirag_ocr.book.table_unet",
    "sirag_ocr.book.hybrid_digital",
    "sirag_ocr.book.arabic_post",
    "sirag_ocr.book.image_preprocess",
    "sirag_ocr.book.table_unet",
    "sirag_ocr.book.academic",
    "sirag_ocr.book.equations",
    "sirag_ocr.book.digital_equations",
    "sirag_ocr.book.confidence_repair",
    "pyclipper",
    "fontTools.ttLib",
    "fontTools.subset",
]

for pkg in ("pypdfium2", "pypdfium2_raw", "pikepdf"):
    try:
        p_datas, p_bins, p_hidden = collect_all(pkg)
        datas += p_datas
        binaries += p_bins
        hiddenimports += p_hidden
    except Exception:
        pass

binaries += collect_dynamic_libs("onnxruntime")
datas += collect_data_files("onnxruntime")
hiddenimports += collect_submodules("onnxruntime")

binaries += collect_dynamic_libs("cv2")
datas += collect_data_files("cv2")

hiddenimports += collect_submodules("sirag_ocr")

excludes = [
    "torch",
    "torchvision",
    "scipy",
    "matplotlib",
    "pandas",
    "pytest",
    "ruff",
    "IPython",
    "jupyter",
    "PySide6.QtQml",
    "PySide6.QtQuick",
    "PySide6.QtQuickWidgets",
    "PySide6.QtWebEngineCore",
    "PySide6.QtWebEngineWidgets",
    "PySide6.QtMultimedia",
    "PySide6.QtMultimediaWidgets",
    "PySide6.Qt3DCore",
    "PySide6.Qt3DRender",
    "PySide6.QtSql",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPdf",
    "PySide6.QtPdfWidgets",
    "PySide6.QtCharts",
    "PySide6.QtTest",
    "PySide6.QtDesigner",
    "PySide6.QtHelp",
    "PySide6.QtNetwork",
    "PySide6.QtPrintSupport",
    "PySide6.QtXml",
    "PySide6.QtDBus",
    "PySide6.QtPositioning",
    "PySide6.QtSensors",
    "PySide6.QtSerialPort",
    "PySide6.QtWebChannel",
    "PySide6.QtWebSockets",
]

a = Analysis(
    [str(SRC / "sirag_ocr" / "launcher.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

_DROP_BIN_PREFIXES = (
    "qt6qml",
    "qt6quick",
    "qt6pdf",
    "qt6opengl",
    "qt6network",
    "qt6sql",
    "qt6multimedia",
    "qt6web",
    "qt6virtualkeyboard",
    "qt6printsupport",
    "opengl32sw",
    "d3dcompiler_",
    "qt6designer",
    "qt6dbus",
    "qt6xml",
)


def _keep_binary(entry):
    name = Path(entry[0]).name.lower()
    return not any(name.startswith(pref) for pref in _DROP_BIN_PREFIXES)


a.binaries = [b for b in a.binaries if _keep_binary(b)]


def _keep_data(entry):
    norm = entry[0].replace("\\", "/").lower()
    if "/translations/" in norm and norm.endswith(".qm"):
        fname = Path(norm).name
        return fname.startswith(("qtbase_ar", "qtbase_en", "qt_ar", "qt_en"))
    return True


a.datas = [d for d in a.datas if _keep_data(d)]

pyz = PYZ(a.pure)

splash = Splash(
    str(splash_file),
    binaries=a.binaries,
    datas=a.datas,
    text_pos=None,
    minify_script=True,
    always_on_top=False,
)

exe = EXE(
    pyz,
    a.scripts,
    splash,
    [],
    exclude_binaries=True,
    name="SIRAG-Arabic-OCR",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ico_file),
    version=str(PKG_DIR / "version_info.txt"),
)

coll = COLLECT(
    exe,
    splash.binaries,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SIRAG-Arabic-OCR",
)
