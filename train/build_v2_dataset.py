"""Dataset packager, Real-Line Anti-Forgetting Replay builder & Hold-out Benchmark for SIRAG-Arabic-OCR v2.onnx.

Designed specifically for Windows + RTX 3060 Ti (and Linux/Colab) without requiring Pillow libraqm:
- Uses PySide6 Qt (Windows DirectWrite / HarfBuzz native shaping) with explicit QTextOption BiDi
  direction matching ``sirag_ocr.bidi.paragraph_base(text)`` so rendered images 100% align with
  CTC target ``visual_label`` across mixed Arabic+English lines.
- Covers 20 real installed Arabic academic/publishing fonts including DecoType Naskh (Variants/Special),
  Traditional Arabic, Adobe Arabic, Sakkal Majalla, Arabic Typesetting, Simplified Arabic, Calibri,
  Arial, Times New Roman, Amiri, Scheherazade, and Noto Naskh/Sans Arabic.
- Extracts strictly leak-free real anti-forgetting replay lines + natural Arabic sentences from
  NON-holdout pages (5-gram leak gate against all locked HOLDOUT_PAGES).
- Compares v1.onnx vs v2.onnx on Strict CER, No-Tashkeel CER, Base CER, Stacked-الم accuracy,
  and Mixed-Latin token accuracy.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from sirag_ocr.alphabet import DEFAULT_ALPHABET, base_text, normalize_label, strip_diacritics
from sirag_ocr.bidi import paragraph_base, visual_label
from sirag_ocr.ocr import SiragOCR

# Locked page-level holdout pages across the 5 document families (NEVER used for training/replay)
HOLDOUT_PAGES: dict[str, list[int]] = {
    "searchable.pdf": [4, 80, 140, 250, 350],
    "anbar_files_phd_thesis_2015.pdf": [5, 96, 100, 104, 109, 145, 180, 220],
    "الجغرافيا ج1 الصف السادس.pdf": [18, 42, 55],
    "الجغرافيا ج2 الصف التاسع.pdf": [10, 32, 58],
    "Guidelines-for-AI-Usage-Controls.pdf": [5, 16, 28, 40],
}

# Real installed Arabic publishing fonts (heavy weights on exact PDF fonts found via pikepdf)
V2_FONT_FAMILIES: list[tuple[str, float]] = [
    ("DecoType Naskh", 3.5),  # Exact vertical stacked لم / المـ / في Naskh ligatures
    ("DecoType Naskh Special", 3.2),  # Found inside PhD thesis PDF!
    ("DecoType Naskh Variants", 3.0),  # Found inside PhD thesis p.5 Quranic PDF!
    ("DecoType Naskh Extensions", 2.0),
    ("Traditional Arabic", 3.5),  # Classic stacked لم / المـ / في academic font
    ("Adobe Arabic", 2.8),  # Stacked لم / المـ publishing font
    ("Sakkal Majalla", 2.4),  # Found inside PhD thesis PDF!
    ("Arabic Typesetting", 2.4),  # Found inside SCU AI Report PDF!
    ("Simplified Arabic", 2.2),
    ("Calibri", 2.8),  # Exact SCU AI Report font (regular/bold/italic + mixed Latin)
    ("Calibri Light", 1.4),
    ("Arial", 2.2),  # Found in PhD thesis + SCU + Grade 9
    ("Times New Roman", 2.0),  # Found in PhD thesis + SCU + Grade 6/9
    ("Amiri", 2.0),
    ("Scheherazade", 1.8),
    ("Noto Naskh Arabic", 1.8),
    ("Noto Sans Arabic", 1.5),
    ("Andalus", 1.2),
    ("Segoe UI", 1.2),
    ("Tahoma", 1.2),
]

# Targeted Track B vocabulary & frames (combinatorially enriched with natural corpus sentences)
_AL_MEEM_WORDS = [
    "المُناخ",
    "المُناخيَّة",
    "المُنخفضات",
    "المُرتفع",
    "المَطر",
    "المَدارين",
    "المَداريَّة",
    "المَصريَّة",
    "المُمكنة",
    "المَحسوبة",
    "المُعَدَّل",
    "المُعَدَّلات",
    "المَئويَّة",
    "المَسئولة",
    "المُوجبة",
    "المَدينة",
    "المَناجم",
    "المُسلَّحة",
    "المَعلومات",
    "المُتوسِّط",
    "المَوسميَّة",
    "المَحمِيَّات",
    "المُتجدِّدة",
    "المُستدامة",
    "المُصنَّعة",
    "المَصادر",
    "المَناطق",
    "المُؤثِّرة",
    "المُجتمع",
    "المُختبرات",
    "المُحاضِر",
    "المُتعلِّم",
    "المَناهج",
    "المَراجع",
    "المَيدانيَّة",
    "المُتباينة",
    "المُتزايدة",
    "المُحيطات",
    "المِياه",
    "المَوسوعة",
    "المُسطَّحة",
    "المُتداخلة",
    "العِلميَّة",
    "التَّعليميَّة",
    "العِلمي",
    "التَّعليمي",
    "الحَضري",
    "الحَرارة",
    "الجَويَّة",
    "البَحريَّة",
    "الجُغرافيَّة",
    "الحَديثة",
    "الحَياتيَّة",
    "الخَريطة",
    "الخَرائط",
    "الجَداول",
    "المَكان",
    "المَكانيَّة",
    "المَشهد",
    "المَظاهر",
    "المَقاييس",
    "المُناظرة",
    "المُستقبل",
    "المُحافظة",
    "المُحافظات",
    "المَركز",
    "المَركزيَّة",
    "المَساحة",
    "المَساحيَّة",
    "المُنتجات",
]
_MIXED_TECH_TERMS = [
    "ArcGIS 9.3",
    "ArcGIS 10.8",
    "ArcGIS Pro 3.2",
    "QGIS 3.36",
    "Google Earth Pro 7.3",
    "Landsat 7 ETM+",
    "Landsat 8 OLI",
    "Sentinel-2 MSI",
    "TensorFlow",
    "PyTorch",
    "Apache Spark",
    "IBM Watson",
    "Google Vertex AI",
    "Google AI",
    "NumPy",
    "Pandas",
    "SciPy",
    "NVivo",
    "Google Colab",
    "LinkedIn Learning",
    "Pluralsight",
    "Smart Sparrow",
    "Duolingo",
    "ALEKS",
    "Gradescope",
    "Coursera",
    "Moodle with AI plugins",
    "Bergschrund",
    "Sognefjord",
    "Nordfjord",
    "Jostedalsbreen",
    "Stratocumulus (Sc)",
    "Altostratus (As)",
    "Monthly Range",
    "Annual Range",
    "Absolute Range",
    "ONNX Runtime",
    "GeoTIFF",
    "WGS 84 / UTM Zone 35N",
    "1:250,000",
    "1:50,000",
    "Socratic by Google",
    "Microsoft Immersive Reader",
    "Grok Learning",
    "CurrikiStudio",
    "Squirrel AI",
    "Lumen Learning",
    "SRTM 30m DEM",
    "MODIS NDVI",
    "EPSG:4326",
    "Python 3.12",
    "PostGIS",
    "MapLibre GL",
    "UNESCO",
    "NASA",
    "USGS",
    "ChatGPT",
    "Gemini",
]
_QURAN_TURATH_LINES = [
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "قَالَ اللَّهُ تَعَالَى: ﴿وَجَعَلْنَا مِنَ الْمَاءِ كُلَّ شَيْءٍ حَيٍّ﴾.",
    "قَالَ تَعَالَى: ﴿وَهُوَ الَّذِي أَنزَلَ مِنَ السَّمَاءِ مَاءً فَأَخْرَجْنَا بِهِ نَبَاتَ كُلِّ شَيْءٍ﴾.",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ، وَالصَّلَاةُ وَالسَّلَامُ عَلَى رَسُولِ اللَّهِ ﷺ.",
    "وَمِنْ آيَاتِهِ خَلْقُ السَّمَاوَاتِ وَالْأَرْضِ وَاخْتِلَافُ أَلْسِنَتِكُمْ وَأَلْوَانِكُمْ.",
    "خَامِسًا: نِظَامُ الْمَعْلُومَاتِ الْجُغْرَافِيَّةِ",
    "ثَانِيًا: أَهَمِّيَّةُ الْغِلَافِ الْجَوِّيِّ فِي الْحِفَاظِ عَلَى الْحَيَاةِ",
    "فَكِّرْ: مَا أَهَمِّيَّةُ الْمُحَافَظَةِ عَلَى الْمَوَارِدِ الطَّبِيعِيَّةِ؟",
    "نَشَاطٌ: تَأَمَّلِ الشَّكْلَ الآتِيَ ثُمَّ أَجِبْ عَنِ الْأَسْئِلَةِ.",
    "أَوَّلًا: الطَّاقَةُ الْمُتَجَدِّدَةُ وَغَيْرُ الْمُتَجَدِّدَةِ",
    "ثَالِثًا: التَّنْمِيَةُ الْمُسْتَدَامَةُ لِلْغِلَافِ الْحَيَوِيِّ",
]
_PROSE_FRAMES = [
    "تُشيرُ الدِّراساتُ العِلميَّةُ والتَّعليميَّةُ في {w1} إلى تَزايُدِ أَهميَّةِ {w2} خِلالَ العَقْدِ الأَخيرِ.",
    "يَعتمدُ تَحليلُ {w1} على بَياناتِ {tech} لِقياسِ {w2} بِدقَّةٍ مَكانيَّةٍ تَصلُ إلى {num} مِترًا.",
    "أَوضحتِ الجَداولُ الإِحصائيَّةُ أَنَّ نِسبةَ {w1} تَبلغُ {pct}% في فَصلِ الصَّيفِ مُقارَنةً بِـ {w2}.",
    "تُوفِّرُ مَنصَّاتُ {tech} أَدواتٍ ذَكيَّةً لِدعمِ البَحثِ العِلميِّ وتَحليلِ {w1} وتَطويرِ {w2}.",
    "يُعَدُّ مُتوسِّطُ {w1} مِن أَهمِّ العَناصرِ {w2} في دِراسةِ السُّطوعِ الشَّمسيِّ وكميَّاتِ الأَمطارِ.",
    "تُستَخدمُ خَرائطُ {tech} بِمقياسِ {scale} في رَسمِ {w1} وتَحديدِ نِطاقاتِ {w2}.",
    "يُسهمُ الذَّكاءُ الاصْطِناعيُّ وتَطبيقاتُ {tech} في تَحسينِ البَحثِ العِلميِّ ودِراسةِ {w1} و{w2}.",
    "الفَصلُ الثَّاني: تَحليلُ {w1} و{w2} بِاستخدامِ نُظمِ المَعلوماتِ الجُغرافيَّةِ ({tech}).",
    "جَدول ({n1}): {w1} الشَّهريَّةُ والسَّنويَّةُ ({num} | {num2} | {pct}%) في مَحطَّةِ الأَرصادِ.",
    "١- تَطويرُ مَهاراتِ البَحثِ العِلميِّ في {w1} عَبرَ تَطبيقاتِ {tech} الحَديثةِ.",
    "تُتيحُ أَداةُ {tech} وَمَنصَّةُ {tech2} لِلمُحاضرينَ والباحثينَ تَحليلَ {w1} ودعمَ {w2}.",
    "المَصدرُ: مِن عَمَلِ الباحِثِ باستخدامِ {tech}، مِقياس {scale}، ومُعَدَّل {num} ({pct}%).",
    "بِالمُقارنةِ بينَ {w1} و{w2} نَجدُ أنَّ {w3} يرتبطُ ارتباطًا وَثيقًا بتقنياتِ {tech}.",
    "تَشملُ دِراسةُ {w1} مُقارنةَ {w2} وَتَقييمَ {w3} بِاستخدامِ {tech} و{tech2}.",
    "يَصلُ مُعَدَّلُ {w1} إلى ({num} = {pct}%) في حينِ يبلغُ {w2} نحو ({num2}) سنويًّا.",
]

VALID_SET = set(DEFAULT_ALPHABET)
_AL_MEEM_RE = re.compile(r"\bالم[\u0621-\u065F\u0670]+")
_LATIN_TOK_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]{1,}")
_BROKEN_REPLAY_RE = re.compile(r"(?:\ufffd|[\uE000-\uF8FF]|\b(?:ام[نطرمدحس]|امل[نطرمدحس]|اال|األ|اإل)\S*)")


def _edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, cb in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (ca != cb))
    return row[-1]


def _load_5grams(paths: list[Path]) -> set[str]:
    ng: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8", errors="ignore").splitlines():
            txt = ln.split("\t", 1)[1] if "\t" in ln else ln
            ws = base_text(txt).split()
            for i in range(len(ws) - 4):
                ng.add(" ".join(ws[i : i + 5]))
    return ng


def _has_5gram_overlap(text: str, blocked_5g: set[str]) -> bool:
    if not blocked_5g:
        return False
    ws = base_text(text).split()
    return any(" ".join(ws[i : i + 5]) in blocked_5g for i in range(len(ws) - 4))


def _inject_kashida(text: str, rng: random.Random) -> str:
    """Occasionally stretch 1-2 Arabic letters with tatweel (كشيدة) for calligraphic robustness."""
    out = list(text)
    connectable = set("بتثجحخسشصضطظعغفقكلمنهيئ")
    idxs = [i for i in range(len(out) - 1) if out[i] in connectable and "\u0621" <= out[i + 1] <= "\u064a"]
    if not idxs:
        return text
    for pos in rng.sample(idxs, k=min(len(idxs), rng.randint(1, 2))):
        out[pos] = out[pos] + ("ـ" * rng.randint(1, 3))
    return "".join(out)


def _synth_text_sample(rng: random.Random, natural_pool: list[str] | None = None) -> str:
    mode = rng.random()
    # 45% real diverse natural Arabic sentences (with optional tashkeel/mixed-tech augmentation)
    if natural_pool and mode < 0.45:
        base_line = rng.choice(natural_pool)
        if rng.random() < 0.25:
            base_line = strip_diacritics(base_line)
        if rng.random() < 0.10:
            # Sprinkle an Arabic stacked-Al-Meem word or mixed tech term naturally
            w = rng.choice(_AL_MEEM_WORDS)
            base_line = f"{w}: {base_line}" if len(base_line) < 75 else base_line
        return normalize_label(base_line)

    w1, w2, w3 = rng.sample(_AL_MEEM_WORDS, 3)
    tech, tech2 = rng.sample(_MIXED_TECH_TERMS, 2)
    if mode < 0.52:
        text = rng.choice(_QURAN_TURATH_LINES)
        if rng.random() < 0.25:
            text = _inject_kashida(text, rng)
        return normalize_label(text)
    if mode < 0.62:
        # Tight tabular numeric / Arabic-Indic line (with occasional vertical bar mimicry avoided in label)
        use_indic = rng.random() < 0.72
        nums = [f"{rng.uniform(0.1, 99.9):.1f}" for _ in range(rng.randint(3, 6))]
        sep = rng.choice(["   ", "  ", " - "])
        s = sep.join(nums)
        if use_indic:
            s = s.translate(str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫"))
        return normalize_label(f"{w1} {s}")
    if mode < 0.70:
        # Dense stacked-Al-Meem drill line (targets Traditional Arabic / DecoType لم ligatures directly)
        words = rng.sample(_AL_MEEM_WORDS, rng.randint(5, 8))
        line = "، ".join(words[:3]) + " في " + " و".join(words[3:]) + "."
        if rng.random() < 0.35:
            line = strip_diacritics(line)
        return normalize_label(line)

    frame = rng.choice(_PROSE_FRAMES)
    num = f"{rng.uniform(0.1, 45.0):.1f}"
    num2 = f"{rng.uniform(0.1, 45.0):.1f}"
    pct = f"{rng.uniform(1.2, 98.5):.1f}"
    n1 = str(rng.randint(1, 38))
    scale = rng.choice(["١:٥٠٬٠٠٠", "١:٢٥٠٬٠٠٠", "1:100,000", "1:25,000"])
    if rng.random() < 0.6:
        trans = str.maketrans("0123456789.", "٠١٢٣٤٥٦٧٨٩٫")
        num, num2, pct, n1 = num.translate(trans), num2.translate(trans), pct.translate(trans), n1.translate(trans)
    text = frame.format(w1=w1, w2=w2, w3=w3, tech=tech, tech2=tech2, num=num, num2=num2, pct=pct, n1=n1, scale=scale)
    if rng.random() < 0.35:
        text = strip_diacritics(text)
    return normalize_label(text)


def _render_line_qt(
    text: str,
    family: str,
    pt_size: int,
    *,
    bold: bool = False,
    italic: bool = False,
    underline: bool = False,
    dashed_underline: bool = False,
    inverted_badge: bool = False,
    colored_ink: bool = False,
    base_override: int | None = None,
    rng: random.Random,
) -> np.ndarray | None:
    """Render one shaped Arabic/BiDi text line via PySide6 Qt matching ``base`` (0=LTR, 1=RTL) exactly."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QImage, QPainter, QPen, QTextOption

    _app = QGuiApplication.instance() or QGuiApplication([])
    font = QFont(family, pt_size)
    font.setBold(bold)
    font.setItalic(italic)
    font.setUnderline(underline)
    fm = QFontMetrics(font)
    br = fm.boundingRect(text)
    w = max(36, br.width() + 56)
    h = max(36, fm.height() + 26)
    if w > 1850:
        return None

    img = QImage(w, h, QImage.Format.Format_RGB32)
    if inverted_badge:
        bg = QColor(rng.randint(25, 80), rng.randint(40, 110), rng.randint(60, 135))
        fg = QColor(rng.randint(235, 255), rng.randint(235, 255), rng.randint(235, 255))
    else:
        bg_v = rng.randint(236, 255)
        bg = QColor(bg_v, bg_v, max(224, bg_v - rng.randint(0, 10)))
        if colored_ink:
            fg = rng.choice([QColor(175, 20, 20), QColor(15, 115, 60), QColor(20, 55, 135)])
        else:
            fg_v = rng.randint(5, 48)
            fg = QColor(fg_v, fg_v, fg_v)

    img.fill(bg)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    p.setFont(font)
    p.setPen(fg)

    # CRITICAL: Match CTC visual_label base (0=LTR, 1=RTL) 100% so image order == label order!
    base = paragraph_base(text) if base_override is None else base_override
    opt = QTextOption()
    if base == 1:
        opt.setTextDirection(Qt.LayoutDirection.RightToLeft)
        opt.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
    else:
        opt.setTextDirection(Qt.LayoutDirection.LeftToRight)
        opt.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
    p.drawText(QRectF(img.rect().adjusted(16, 6, -16, -6)), text, opt)

    if dashed_underline and not underline:
        pen = QPen(fg, max(1, pt_size // 14), Qt.PenStyle.DashLine)
        p.setPen(pen)
        y_u = min(h - 4, h // 2 + fm.descent() + 2)
        p.drawLine(18, y_u, w - 18, y_u)
    p.end()

    ptr = img.bits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))[:, :, :3]
    gray = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if inverted_badge:
        gray = 255 - gray

    # Realistic scan/PDF degradations (blur, downscale, stroke thicken/thin, grain, JPEG)
    if rng.random() < 0.16 and h >= 32:
        sc = rng.uniform(0.55, 0.80)
        small = cv2.resize(gray, (max(12, int(w * sc)), max(16, int(h * sc))), interpolation=cv2.INTER_AREA)
        gray = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.30:
        gray = cv2.GaussianBlur(gray, (3, 3), rng.uniform(0.3, 0.85))
    if rng.random() < 0.40:
        noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0, rng.uniform(1.8, 6.5), gray.shape)
        gray = np.clip(gray.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.30:
        _, buf = cv2.imencode(".jpg", gray, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(58, 92)])
        gray = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return gray


def cmd_build_replay(args: argparse.Namespace) -> int:
    """Extract high-confidence anti-forgetting real lines + natural Arabic corpus from NON-holdout pages."""
    import pypdfium2 as pdfium

    from sirag_ocr.book.convert import load_models
    from sirag_ocr.book.line_crop import line_crop
    from sirag_ocr.book.source import iter_pages

    replay_dir = args.out / "real_replay"
    replay_dir.mkdir(parents=True, exist_ok=True)
    blocked_5g = _load_5grams([args.holdout_dir / "labels_v1_draft.tsv", args.holdout_dir / "labels.tsv"])
    print(f"Loaded {len(blocked_5g)} holdout 5-grams for strict leak protection.")

    models = load_models()
    rng = random.Random(args.seed)
    # Sample evenly from NON-holdout pages across the 4 clean-read books (skip broken thesis for pseudo-labels!)
    sources = [
        ("searchable.pdf", 32),
        ("الجغرافيا ج1 الصف السادس.pdf", 24),
        ("الجغرافيا ج2 الصف التاسع.pdf", 24),
        ("Guidelines-for-AI-Usage-Controls.pdf", 18),
    ]

    replay_rows: list[str] = []
    natural_lines: list[str] = []
    seen_norm: set[str] = set()
    idx = 0

    for fname, n_pages_pick in sources:
        pdf_path = args.pdf_dir / fname
        if not pdf_path.is_file():
            continue
        doc = pdfium.PdfDocument(str(pdf_path))
        total_p = len(doc)
        doc.close()
        blocked_pages = set(HOLDOUT_PAGES.get(fname, []))
        # Avoid cover/TOC pages (1..3) and all holdout pages
        candidates = [p for p in range(4, total_p + 1) if p not in blocked_pages]
        rng.shuffle(candidates)
        picked = sorted(candidates[: min(n_pages_pick, len(candidates))])
        print(f"Sampling {len(picked)} non-holdout pages from {fname}...")

        for item in iter_pages(pdf_path, pages=picked):
            gray = np.asarray(item.image.convert("L"))
            boxes = models.lines.detect(gray)
            crops = [line_crop(gray, b, neighbors=boxes) for b in boxes]
            reads = models.reader.recognize(crops, crop=False, split=False) if crops else []
            for crop, rec in zip(crops, reads):
                txt = normalize_label(rec.text.strip())
                if len(txt) < 10 or len(txt) > 130:
                    continue
                if rec.confidence < args.min_conf:
                    continue
                if _BROKEN_REPLAY_RE.search(txt):
                    continue
                vis = visual_label(txt, base=paragraph_base(txt))
                if any(ch not in VALID_SET for ch in vis):
                    continue
                if _has_5gram_overlap(txt, blocked_5g):
                    continue
                if txt in seen_norm:
                    continue
                seen_norm.add(txt)
                natural_lines.append(txt)
                if idx < args.max_replay:
                    out_name = f"rep_{idx:05d}.png"
                    Image.fromarray(crop).save(replay_dir / out_name)
                    # Real Arabic book/PDF lines with Arabic text are RTL paragraphs (base=1),
                    # even when starting with Latin!
                    if paragraph_base(txt) == 0 and any("\u0600" <= c <= "\u06ff" for c in txt):
                        replay_rows.append(f"{out_name}\t{txt}\t1")
                    else:
                        replay_rows.append(f"{out_name}\t{txt}")
                    idx += 1

    (replay_dir / "labels.tsv").write_text("\n".join(replay_rows) + "\n", encoding="utf-8")
    corpus_path = args.out / "natural_corpus.txt"
    corpus_path.write_text("\n".join(natural_lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(replay_rows)} high-confidence real replay lines -> {replay_dir}")
    print(f"Wrote {len(natural_lines)} leak-free natural Arabic sentences -> {corpus_path}")
    return 0


def cmd_generate_synth(args: argparse.Namespace) -> int:
    from PySide6.QtGui import QFontDatabase, QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication([])
    installed = set(QFontDatabase.families())
    fonts = [(f, w) for f, w in V2_FONT_FAMILIES if f in installed]
    if not fonts:
        raise RuntimeError("No target Arabic fonts installed on this system.")
    print(f"Using {len(fonts)} installed Arabic fonts:", [f for f, _ in fonts])

    natural_pool: list[str] = []
    if args.corpus and args.corpus.is_file():
        natural_pool = [ln.strip() for ln in args.corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
        print(f"Loaded {len(natural_pool)} natural Arabic corpus lines from {args.corpus}")

    blocked_5g = _load_5grams(
        [args.holdout_dir / "labels_v1_draft.tsv", args.holdout_dir / "labels.tsv"] if args.holdout_dir else []
    )
    if blocked_5g:
        print(f"Active 5-gram leak guard: {len(blocked_5g)} holdout 5-grams blocked.")

    f_names = [f for f, _ in fonts]
    f_weights = [w for _, w in fonts]
    rng = random.Random(args.seed)

    # Split natural_pool cleanly into train/val disjoint halves when available
    rng.shuffle(natural_pool)
    split_cut = max(1, int(0.90 * len(natural_pool))) if natural_pool else 0
    pools = {
        "synth_train": natural_pool[:split_cut] if natural_pool else None,
        "synth_val": natural_pool[split_cut:] if natural_pool else None,
    }

    for split_name, count in (("synth_train", args.train_count), ("synth_val", args.val_count)):
        split_dir = args.out / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        # Clear any stale images from smaller earlier runs
        for old_png in split_dir.glob("line_*.png"):
            old_png.unlink()
        rows: list[str] = []
        pool = pools[split_name]
        i = 0
        while i < count:
            text = _synth_text_sample(rng, natural_pool=pool)
            vis = visual_label(text, base=paragraph_base(text))
            if not text or any(ch not in VALID_SET for ch in vis) or _has_5gram_overlap(text, blocked_5g):
                continue
            fam = rng.choices(f_names, weights=f_weights, k=1)[0]
            pt = rng.randint(14, 26)
            img = _render_line_qt(
                text,
                fam,
                pt,
                bold=rng.random() < 0.30,
                italic=rng.random() < 0.14,
                underline=rng.random() < 0.16,
                dashed_underline=rng.random() < 0.10,
                inverted_badge=rng.random() < 0.06,
                colored_ink=rng.random() < 0.12,
                rng=rng,
            )
            if img is None:
                continue
            fname = f"line_{i:06d}.png"
            Image.fromarray(img).save(split_dir / fname)
            rows.append(f"{fname}\t{text}")
            i += 1
        (split_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} lines -> {split_dir}")
    return 0


def cmd_extract_holdout(args: argparse.Namespace) -> int:
    """Extract DBNet line crops + v1 draft labels from locked HOLDOUT_PAGES for human verification."""
    from sirag_ocr.book.convert import load_models
    from sirag_ocr.book.line_crop import line_crop
    from sirag_ocr.book.source import iter_pages

    args.out.mkdir(parents=True, exist_ok=True)
    models = load_models()
    draft_rows: list[str] = []
    manifest: list[dict] = []
    idx = 0

    for filename, pages in HOLDOUT_PAGES.items():
        pdf_path = args.pdf_dir / filename
        if not pdf_path.is_file():
            print(f"[skip] missing {pdf_path}")
            continue
        for pno, item in zip(pages, iter_pages(pdf_path, pages=pages)):
            gray = np.asarray(item.image.convert("L"))
            boxes = models.lines.detect(gray)
            crops = [line_crop(gray, b, neighbors=boxes) for b in boxes]
            reads = models.reader.recognize(crops, crop=False, split=False) if crops else []
            for b, crop, rec in zip(boxes, crops, reads):
                txt = rec.text.strip()
                if len(txt) < 3:
                    continue
                fname = f"ho_{idx:05d}.png"
                Image.fromarray(crop).save(args.out / fname)
                draft_rows.append(f"{fname}\t{txt}")
                manifest.append({"file": fname, "source_pdf": filename, "page": pno, "box": [round(x) for x in b]})
                idx += 1

    (args.out / "labels_v1_draft.tsv").write_text("\n".join(draft_rows) + "\n", encoding="utf-8")
    (args.out / "holdout_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Extracted {idx} holdout line crops -> {args.out}")
    print("Verify/correct labels_v1_draft.tsv -> save as labels.tsv before running eval-compare.")
    return 0


def _score_model(model_path: Path, bench_dir: Path) -> dict[str, float]:
    ocr = SiragOCR(model_path)
    rows = [
        (ln.split("\t")[0], ln.split("\t")[1])
        for ln in (bench_dir / "labels.tsv").read_text(encoding="utf-8").splitlines()
        if "\t" in ln
    ]
    imgs = [bench_dir / f for f, _ in rows]
    preds = ocr.read_many(imgs, crop=True, split=False)

    s_err = s_tot = nd_err = nd_tot = b_err = b_tot = 0
    alm_hit = alm_tot = lat_hit = lat_tot = 0
    for (_, truth), pred in zip(rows, preds):
        t = normalize_label(truth)
        p = normalize_label(pred)
        s_err += _edit_distance(p, t)
        s_tot += len(t)
        t_nd, p_nd = strip_diacritics(t), strip_diacritics(p)
        nd_err += _edit_distance(p_nd, t_nd)
        nd_tot += len(t_nd)
        t_b, p_b = base_text(t), base_text(p)
        b_err += _edit_distance(p_b, t_b)
        b_tot += len(t_b)
        for tok in _AL_MEEM_RE.findall(t_nd):
            alm_tot += 1
            if tok in p_nd:
                alm_hit += 1
        for tok in _LATIN_TOK_RE.findall(t):
            lat_tot += 1
            if tok in p:
                lat_hit += 1

    return {
        "n_lines": len(rows),
        "cer_strict_pct": round(100.0 * s_err / max(1, s_tot), 3),
        "cer_no_tashkeel_pct": round(100.0 * nd_err / max(1, nd_tot), 3),
        "cer_base_pct": round(100.0 * b_err / max(1, b_tot), 3),
        "stacked_almeem_acc_pct": round(100.0 * alm_hit / max(1, alm_tot), 2) if alm_tot else 100.0,
        "mixed_latin_acc_pct": round(100.0 * lat_hit / max(1, lat_tot), 2) if lat_tot else 100.0,
    }


_RTL_LEAD_LATIN_FRAMES = [
    "{tech} و {tech2} تستخدم الذكاء الاصطناعي لتعديل المحتوى التعليمي وتحليل {w1}.",
    "{tech} تطبيق متطور لفهم أسئلة الطلاب وتقديم حلول تفصيلية في {w1} و{w2}.",
    "{tech}: هي أداة ذكية تساعد المحاضرين والباحثين على فهم {w1} وتحسين {w2}.",
    "{tech} يقدم نظامًا تفاعليًّا مبتكرًا لدعم البحث العلمي ودراسة {w1}.",
    "{tech} هو منصة متكاملة لإنشاء محتوى تعليمي مخصص وتطوير {w1} و{w2}.",
    "{tech} حيث تُستخدم التقنيات الحديثة لتوصية الدورات المناسبة ودعم {w1}.",
    "• {tech}: أداة متقدمة لتحليل البيانات المكانية وخرائط {w1} بدقة عالية.",
    "• {tech} و {tech2} من أبرز المنصات العالمية في مجال {w1} والبحث العلمي.",
    "{tech} للمحاضرين والباحثين للوصول إلى مصادر متخصصة في {w1} و{w2}.",
    "{tech} يعمل على تحليل البيانات الضخمة والنماذج الإحصائية في {w1}.",
]


def cmd_generate_polish(args: argparse.Namespace) -> int:
    """Generate focused v2.1 polish dataset featuring explicit RTL-base=1 right-margin-English lines."""
    from PySide6.QtGui import QFontDatabase, QGuiApplication

    _app = QGuiApplication.instance() or QGuiApplication([])
    installed = set(QFontDatabase.families())
    fonts = [(f, w) for f, w in V2_FONT_FAMILIES if f in installed]
    f_names = [f for f, _ in fonts]
    f_weights = [w for _, w in fonts]
    # Modern office/report fonts specifically weighted for RTL-lead-Latin lines
    latin_lead_fonts = [
        f
        for f in (
            "Calibri",
            "Calibri Light",
            "Arial",
            "Times New Roman",
            "Segoe UI",
            "Tahoma",
            "Sakkal Majalla",
            "Traditional Arabic",
            "Arabic Typesetting",
            "Amiri",
        )
        if f in installed
    ]

    natural_pool: list[str] = []
    if args.corpus and args.corpus.is_file():
        natural_pool = [ln.strip() for ln in args.corpus.read_text(encoding="utf-8").splitlines() if ln.strip()]
    blocked_5g = _load_5grams(
        [args.holdout_dir / "labels_v1_draft.tsv", args.holdout_dir / "labels.tsv"] if args.holdout_dir else []
    )
    rng = random.Random(args.seed)

    for split_name, n_rtl_latin, n_general in (
        ("polish_train", args.rtl_latin_count, args.general_count),
        ("polish_val", args.val_rtl_latin, args.val_general),
    ):
        split_dir = args.out / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        for old_png in split_dir.glob("pol_*.png"):
            old_png.unlink()
        rows: list[str] = []
        idx = 0

        # 1) Explicit RTL (base=1) lines starting on the FAR RIGHT with English tool/term names
        while idx < n_rtl_latin:
            w1, w2 = rng.sample(_AL_MEEM_WORDS, 2)
            t1, t2 = rng.sample(_MIXED_TECH_TERMS, 2)
            frame = rng.choice(_RTL_LEAD_LATIN_FRAMES)
            txt = normalize_label(frame.format(tech=t1, tech2=t2, w1=w1, w2=w2))
            if rng.random() < 0.70:
                txt = strip_diacritics(txt)
            vis = visual_label(txt, base=1)
            if not txt or any(ch not in VALID_SET for ch in vis) or _has_5gram_overlap(txt, blocked_5g):
                continue
            fam = rng.choice(latin_lead_fonts)
            pt = rng.randint(14, 24)
            img = _render_line_qt(
                txt,
                fam,
                pt,
                bold=rng.random() < 0.45,
                italic=rng.random() < 0.35,
                underline=rng.random() < 0.08,
                base_override=1,
                rng=rng,
            )
            if img is None:
                continue
            fname = f"pol_{idx:06d}.png"
            Image.fromarray(img).save(split_dir / fname)
            rows.append(f"{fname}\t{txt}\t1")
            idx += 1

        # 2) Fresh diverse stacked-الم / underlined / vocalized Arabic lines
        target_total = n_rtl_latin + n_general
        while idx < target_total:
            txt = _synth_text_sample(rng, natural_pool=natural_pool or None)
            vis = visual_label(txt, base=paragraph_base(txt))
            if not txt or any(ch not in VALID_SET for ch in vis) or _has_5gram_overlap(txt, blocked_5g):
                continue
            fam = rng.choices(f_names, weights=f_weights, k=1)[0]
            pt = rng.randint(14, 26)
            img = _render_line_qt(
                txt,
                fam,
                pt,
                bold=rng.random() < 0.32,
                italic=rng.random() < 0.14,
                underline=rng.random() < 0.18,
                dashed_underline=rng.random() < 0.12,
                inverted_badge=rng.random() < 0.06,
                colored_ink=rng.random() < 0.12,
                rng=rng,
            )
            if img is None:
                continue
            fname = f"pol_{idx:06d}.png"
            Image.fromarray(img).save(split_dir / fname)
            rows.append(f"{fname}\t{txt}")
            idx += 1

        (split_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} polish lines ({n_rtl_latin} RTL-lead-Latin + {n_general} general) -> {split_dir}")
    return 0


def cmd_eval_compare(args: argparse.Namespace) -> int:
    m1 = _score_model(args.v1, args.benchmark)
    m2 = _score_model(args.v2, args.benchmark)
    print(json.dumps({"v1": m1, "v2": m2}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="SIRAG-Arabic-OCR v2 dataset builder & holdout benchmark evaluator.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser(
        "build-replay", help="Extract high-confidence anti-forgetting real lines from NON-holdout pages."
    )
    r.add_argument("--pdf-dir", type=Path, required=True)
    r.add_argument("--holdout-dir", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--min-conf", type=float, default=0.94)
    r.add_argument("--max-replay", type=int, default=3000)
    r.add_argument("--seed", type=int, default=42)

    g = sub.add_parser("generate-synth", help="Render targeted v2 synthetic Arabic lines via Qt DirectWrite/HarfBuzz.")
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--corpus", type=Path, default=None)
    g.add_argument("--holdout-dir", type=Path, default=None)
    g.add_argument("--train-count", type=int, default=18000)
    g.add_argument("--val-count", type=int, default=1000)
    g.add_argument("--seed", type=int, default=42)

    e = sub.add_parser("extract-holdout", help="Extract locked holdout line crops from File Tisting PDFs.")
    e.add_argument("--pdf-dir", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)

    c = sub.add_parser("eval-compare", help="Compare v1.onnx vs v2.onnx on a labeled holdout benchmark.")
    c.add_argument("--benchmark", type=Path, required=True)
    c.add_argument("--v1", type=Path, required=True)
    c.add_argument("--v2", type=Path, required=True)

    pol = sub.add_parser(
        "generate-polish", help="Generate v2.1 polish pack with explicit RTL-base=1 right-margin-English lines."
    )
    pol.add_argument("--out", type=Path, required=True)
    pol.add_argument("--corpus", type=Path, default=None)
    pol.add_argument("--holdout-dir", type=Path, default=None)
    pol.add_argument("--rtl-latin-count", type=int, default=3000)
    pol.add_argument("--general-count", type=int, default=3000)
    pol.add_argument("--val-rtl-latin", type=int, default=200)
    pol.add_argument("--val-general", type=int, default=300)
    pol.add_argument("--seed", type=int, default=2026)

    args = p.parse_args(argv)
    if args.cmd == "build-replay":
        return cmd_build_replay(args)
    if args.cmd == "generate-synth":
        return cmd_generate_synth(args)
    if args.cmd == "generate-polish":
        return cmd_generate_polish(args)
    if args.cmd == "extract-holdout":
        return cmd_extract_holdout(args)
    return cmd_eval_compare(args)


if __name__ == "__main__":
    raise SystemExit(main())
