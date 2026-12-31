"""Stage S2 targeted connected-Arabic dataset generator powered by Qt6 / HarfBuzz (PySide6).

Generates 5 leak-guarded, zero-tofu, HarfBuzz-shaped training splits targeting every empirical
failure mode diagnosed in the V4 File Tisting audit:
  1. s2_uthmani_tashkeel   : Dense diacritics, Uthmani marks (ٱ ٰ ۡ ﴿ ﴾ ﷺ ﷻ), illuminated tints
  2. s2_stem_bilingual     : Mixed Arabic+English, &, <, >, ∞, π, ², ³, ≤, ≥, ≠, ≈, ∑, √, DOIs, codes
  3. s2_short_cells_kashida: Narrow single-word/numeric table cells (مكية/مدنية/ممتاز/٣١٤١) & kashida
  4. s2_spacing_confusables: Hard confusables (فِئَات/فِنَات، تَسْقُطُ، بِالتَّسَاوِي، [١]) + varied spacing
  5. s2_real_photo_dark    : Phone-camera uneven shadows, JPEG artifacts, low-DPI, tilt, & dark mode

Every generated line is strictly checked against:
  - ``DEFAULT_ALPHABET`` coverage (every character representable by the CTC head);
  - Native font glyph coverage via ``NoFontMerging`` (zero tofu boxes guaranteed);
  - 5-gram leakage guard against ``v2_holdout_audited/{dev,test}`` and ``v3_holdout_stress``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label, strip_diacritics  # noqa: E402
from train.qt_renderer import (  # noqa: E402
    RenderStyle,
    augment_real_world_line,
    discover_arabic_fonts,
    pick_font_for_text,
    render_line_image,
)

HOLDOUT_DIRS = (
    ROOT / "data" / "v2_holdout_audited" / "dev",
    ROOT / "data" / "v2_holdout_audited" / "test",
    ROOT / "data" / "v3_holdout_stress",
)

ALPHABET_SET = set(DEFAULT_ALPHABET)
_WS_RE = re.compile(r"\s+")


def _five_grams(text: str) -> set[tuple[str, ...]]:
    """5-word shingle guard (matching build_v4_data.py) to prevent holdout text leakage."""
    clean = _WS_RE.sub(" ", strip_diacritics(normalize_label(text))).strip()
    words = clean.split()
    if len(words) < 5:
        return set()
    return {tuple(words[i : i + 5]) for i in range(len(words) - 4)}


def load_blocked_5grams() -> set[tuple[str, ...]]:
    blocked: set[tuple[str, ...]] = set()
    for folder in HOLDOUT_DIRS:
        tsv = folder / "labels.tsv"
        if not tsv.is_file():
            continue
        for ln in tsv.read_text(encoding="utf-8").splitlines():
            parts = ln.split("\t", 1)
            if len(parts) == 2:
                blocked |= _five_grams(parts[1])
    return blocked


def _in_alphabet(text: str) -> bool:
    return bool(text) and all(ch in ALPHABET_SET for ch in text)


# --------------------------------------------------------------------------- Text banks

_UTHMANI_TEMPLATES = [
    "بِسْمِ اللَّهِ الرَّحْمَٰنِ الرَّحِيمِ",
    "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ ﴿{a}﴾ الرَّحْمَٰنِ الرَّحِيمِ ﴿{b}﴾",
    "إِيَّاكَ نَعْبُدُ وَإِيَّاكَ نَسْتَعِينُ ﴿{a}﴾ اهْدِنَا الصِّرَاطَ الْمُسْتَقِيمَ ﴿{b}﴾",
    "ذَٰلِكَ الْكِتَابُ لَا رَيْبَ فِيهِ هُدًى لِّلْمُتَّقِينَ ﴿{a}﴾",
    "الَّذِينَ يُؤْمِنُونَ بِالْغَيْبِ وَيُقِيمُونَ الصَّلَاةَ وَمِمَّا رَزَقْنَاهُمْ يُنفِقُونَ ﴿{a}﴾",
    "أُولَٰئِكَ عَلَىٰ هُدًى مِّن رَّبِّهِمْ وَأُولَٰئِكَ هُمُ الْمُفْلِحُونَ ﴿{a}﴾",
    "قَالَ رَسُولُ اللَّهِ ﷺ: «خَيْرُكُمْ مَنْ تَعَلَّمَ الْقُرْآنَ وَعَلَّمَهُ».",
    "قَالَ اللَّهُ ﷻ فِي مُحْكَمِ تَنْزِيلِهِ: ﴿إِنَّ الصَّلَاةَ كَانَتْ عَلَى الْمُؤْمِنِينَ كِتَابًا مَّوْقُوتًا﴾.",
    "سُورَةُ {surah} — {type} — عَدَدُ آيَاتِهَا {n} آيَةً ۞",
    "الْجُزْءُ {juz} — الْحِزْبُ {hizb} — صَفْحَةٌ {p}",
    "وَمِنَ النَّاسِ مَن يَقُولُ آمَنَّا بِاللَّهِ وَبِالْيَوْمِ الْآخِرِ وَمَا هُم بِمُؤْمِنِينَ ﴿{a}﴾",
    "إِنَّ اللَّهَ عَلَىٰ كُلِّ شَيْءٍ قَدِيرٌ ﴿{a}﴾ وَهُوَ السَّمِيعُ الْعَلِيمُ ﴿{b}﴾",
    "وَالْعَصْرِ ﴿١﴾ إِنَّ الْإِنسَانَ لَفِي خُسْرٍ ﴿٢﴾ إِلَّا الَّذِينَ آمَنُوا وَعَمِلُوا الصَّالِحَاتِ ﴿٣﴾",
    "أَلَمْ تَرَ كَيْفَ فَعَلَ رَبُّكَ بِأَصْحَابِ الْفِيلِ ﴿١﴾ أَلَمْ يَجْعَلْ كَيْدَهُمْ فِي تَضْلِيلٍ ﴿٢﴾",
    "سُبْحَانَ اللَّهِ وَبِحَمْدِهِ، سُبْحَانَ اللَّهِ الْعَظِيمِ ﴿{a}﴾",
    "قَالَ ﷺ ﴿مَنْ صَلَّى فِي يَوْمٍ وَلَيْلَةٍ اثْنَتَيْ عَشْرَةَ رَكْعَةً تَطَوُّعًا﴾.",
]

_SURAH_NAMES = [
    "الْفَاتِحَةِ", "الْبَقَرَةِ", "آلِ عِمْرَانَ", "النِّسَاءِ", "الْمَائِدَةِ", "الْأَنْعَامِ",
    "الْأَعْرَافِ", "الْأَنْفَالِ", "التَّوْبَةِ", "يُونُسَ", "هُودٍ", "يُوسُفَ",
    "الرَّعْدِ", "إِبْرَاهِيمَ", "الْحِجْرِ", "النَّحْلِ", "الْإِسْرَاءِ", "الْكَهْفِ",
    "مَرْيَمَ", "طَهَ", "الْأَنْبِيَاءِ", "الْحَجِّ", "الْمُؤْمِنُونَ", "النُّورِ",
    "الْفُرْقَانِ", "الشُّعَرَاءِ", "النَّمْلِ", "الْقَصَصِ", "الْعَصْرِ", "الْهُمَزَةِ", "الْفِيلِ",
]

_AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def _ar_num(n: int) -> str:
    return str(n).translate(_AR_DIGITS)


def gen_uthmani_text(rng: random.Random) -> str:
    tmpl = rng.choice(_UTHMANI_TEMPLATES)
    return normalize_label(
        tmpl.format(
            a=_ar_num(rng.randint(1, 286)),
            b=_ar_num(rng.randint(2, 286)),
            surah=rng.choice(_SURAH_NAMES),
            type=rng.choice(["مَكِّيَّةٌ", "مَدَنِيَّةٌ"]),
            n=_ar_num(rng.randint(3, 286)),
            juz=rng.choice(["الْأَوَّلُ", "الثَّانِي", "الْخَامِسُ", "الْعَاشِرُ", "الثَّلَاثُونَ"]),
            hizb=_ar_num(rng.randint(1, 60)),
            p=_ar_num(rng.randint(1, 604)),
        )
    )


_STEM_AUTHORS = [
    "Anselin, L.", "Moran, P. A. P.", "Geary, R. C.", "Getis, A. & Ord, J. K.",
    "Qi, C. R., Su, H., Mo, K. & Guibas, L. J.", "Janowicz, K., Gao, S. & Mai, G.",
    "VoPham, T. & Hart, J. E.", "Goodchild, M. F. & Li, W.", "Breiman, L.",
    "Openshaw, S. & Taylor, P. J.", "Whitaker, J. & others", "Snyder, J. P. & Voxland, P. M.",
]

_STEM_MODELS = [
    "PointNet++", "DGCNN", "VoxNet", "PointPillars", "RandLA-Net", "SqueezeSeg",
    "GeoAI", "K-Means", "DBSCAN", "Support Vector Machine (SVM)", "Kernel SVM (KSVM)",
    "Visual Question Answering (VQA)", "Question Answering (QA)", "Cross-Entropy Loss",
    "Minimax Loss", "Triplet Loss", "Log Loss", "L1 Loss", "L2 Loss", "Moran's I",
    "Geary's C", "Getis-Ord G*", "Ripley's K", "ResNet-50", "UNet++", "CNN & ViT",
]

_STEM_TEMPLATES = [
    "({idx}) {author} ({yr}). Spatial analysis & GeoAI methods, pp. {p1}–{p2}.",
    "تطبيق خوارزمية {model} في التحليل المكاني ضمن نطاق 0 إلى ∞ بدقة {acc}%.",
    "معادلة التجمع المكاني: K(d) > πd² عند المسافة d ≤ {d} كم، و K(d) < πd² للتشتت.",
    "المدى الإحصائي: من -{v1} إلى +{v2} | قيمة Z ≥ {z} (نقطة ساخنة) و Z ≤ -{z} (باردة).",
    "نظام الإحداثيات EPSG:{epsg} — دقة مكانية {res}m — النطاق الطيفي {b1}–{b2} μm.",
    "حساب التباين: s² = (1/N) ∑ (x - m)² ≈ {val} مع جذر √{r} ≠ 0.",
    "المقارنة بين {m1} و {m2}: تحسّن بنسبة {acc}% (p ≤ 0.0{p}، n = {n}).",
    "المصدر: {model} | {ar_term} | صفحة {p1} | https://doi.org/10.1016/j.geoai.{yr}.{doi}",
    "التحوّل المكاني: X ∈ R³ → Y ∈ R² مع علاقة ثنائية A ↔ B و A & B.",
    "جدول ({t1}/{t2}): مقارنة بنيات {m1} & {m2} لمعالجة بيانات LiDAR و GIS.",
]

_AR_TERMS = [
    "آلة المتجهات الداعمة", "آلية الانتباه", "خسارة الإنتروبيا التقاطعية", "إجابة الأسئلة المرئية",
    "أخذ عينات المرشحين", "إدارة دورة حياة الوكلاء", "تحليل النقاط الساخنة", "الارتباط الذاتي المكاني",
    "الشبكات العصبية التلافيفية", "التحقق التبادلي المكاني", "الانحدار الموزون جغرافيًا",
]


def gen_stem_text(rng: random.Random) -> str:
    tmpl = rng.choice(_STEM_TEMPLATES)
    txt = tmpl.format(
        idx=rng.randint(1, 99),
        author=rng.choice(_STEM_AUTHORS),
        yr=rng.randint(1964, 2026),
        p1=rng.randint(10, 400),
        p2=rng.randint(401, 999),
        model=rng.choice(_STEM_MODELS),
        m1=rng.choice(_STEM_MODELS),
        m2=rng.choice(_STEM_MODELS),
        acc=f"{rng.uniform(72.0, 99.8):.1f}",
        d=f"{rng.uniform(0.5, 50.0):.1f}",
        v1=f"{rng.uniform(0.1, 9.9):.2f}",
        v2=f"{rng.uniform(0.1, 9.9):.2f}",
        z=f"{rng.uniform(1.65, 3.29):.2f}",
        epsg=rng.choice([4326, 3857, 32636, 32637, 32638]),
        res=rng.choice([0.5, 1, 2.5, 10, 30]),
        b1=f"{rng.uniform(0.40, 0.80):.2f}",
        b2=f"{rng.uniform(0.81, 2.35):.2f}",
        val=f"{rng.uniform(0.01, 99.9):.3f}",
        r=rng.randint(2, 256),
        p=rng.randint(1, 5),
        n=rng.randint(50, 5000),
        ar_term=rng.choice(_AR_TERMS),
        doi=rng.randint(100000, 999999),
        t1=_ar_num(rng.randint(1, 12)),
        t2=_ar_num(rng.randint(1, 9)),
    )
    # Remove any stray char outside alphabet (e.g. subscript i or mu)
    txt = txt.replace("ᵢ", "").replace("μ", "u")
    return normalize_label(txt)


_SHORT_CELL_WORDS = [
    "مَكِّيَّة", "مَدَنِيَّة", "ممتاز", "جيد جدًا", "جيد", "متوسط", "مقبول", "ضعيف",
    "الرقم", "السورة", "البيان", "الصفحة", "الخصائص", "الأهمية", "المصدر", "السنة",
    "البنية", "النوع", "المدى", "التفسير", "عالمي", "محلي", "متغير", "فصل", "باب",
    "قسم رئيسي", "قسم فرعي", "الفجر", "الظهر", "العصر", "المغرب", "العشاء",
    "السـبت", "الأحـد", "الاثنـين", "الثـلاثاء", "الأربعـاء", "الخـميس", "الجـمعة",
    "التروبوسفير", "الستراتوسفير", "الميزوسفير", "الثيرموسفير", "المديرون",
    "قــسم رئـيسي", "مجمـوعات المـهن", "درجـة", "ركعـات", "إجمـالي",
]


def gen_short_cell_kashida(rng: random.Random) -> str:
    kind = rng.random()
    if kind < 0.45:
        return normalize_label(rng.choice(_SHORT_CELL_WORDS))
    if kind < 0.70:
        # Numeric ISCO / page / score cell
        n = rng.randint(1, 9999)
        if rng.random() < 0.5:
            return _ar_num(n)
        return f"{n}" if rng.random() < 0.5 else f"-{rng.uniform(0.1, 425.0):.1f}"
    if kind < 0.85:
        w1 = rng.choice(_SHORT_CELL_WORDS)
        w2 = rng.choice(_SHORT_CELL_WORDS)
        return normalize_label(f"{w1} — {w2}")
    # Kashida title / header line
    words = [
        "تـصـنـيـف", "الـمـهـن", "الـمـوحـد", "الـجـدول", "الأسـبوعي",
        "الـذّكـاء", "الاصـطـنـاعـي", "الـجـغـرافـي", "الـمـتـقـدّم", "الـفـهـرس",
    ]
    return normalize_label(" ".join(rng.sample(words, k=rng.randint(2, 4))))


_CONFUSABLE_SENTENCES = [
    "تَتَوَزَّعُ فِئَاتُ الْغِطَاءِ النَّبَاتِيِّ بِالتَّسَاوِي عَلَى سَطْحِ الْيَابِسَةِ وَحَوَافِّ الْغَمْرِ [{a}].",
    "قَدْ تَسْقُطُ الْأَمْطَارُ عَلَى جَانِبَيْ تَلٍّ صَغِيرٍ ثُمَّ تَتَّجِهُ إِلَى رَافِدٍ مُجَاوِرٍ [{a}].",
    "تَخْتَلِفُ إِزَالَةُ الْغَابَةِ عَنْ تَدَهْوُرِهَا، وَيَصْعُبُ تَمْيِيزُهَا فِي الصُّوَرِ الْعَامَّةِ [{a}].",
    "لَا يَكْفِي رَصْدُ مَرْكَزٍ صِحِّيٍّ قُرْبَ قَرْيَةٍ دُونَ انْتِظَارِ وَسِيلَةِ نَقْلٍ مَائِيَّةٍ [{a}].",
    "تَتَغَيَّرُ مَوَاضِعُ الضِّفَافِ وَقَدْ تَنْفَصِلُ بَعْضُ الثَّنَايَا النَّهْرِيَّةِ عَنِ الْمَجْرَى [{a}].",
    "مُقَارَنَةُ النَّتِيجَةِ بِبَيَانَاتٍ مُسْتَقِلَّةٍ تَكْشِفُ فِئَاتِ الِاسْتِعْمَالِ بِأَلْوَانٍ مُتَمَايِزَةٍ [{a}].",
    "فِي الْمَوْسِمِ الْجَافِّ تَنْخَفِضُ مَنَاسِيبُ الْمِيَاهِ وَيَتَبَدَّلُ مَجْمُوعُ الْمِسَاحَاتِ الْمَغْمُورَةِ [{a}].",
    "يَتَطَلَّبُ تَحْلِيلُ الْجَفَافِ سِلْسِلَةً زَمَنِيَّةً طَوِيلَةً لِتَمْيِيزِ الْفِئَاتِ السَّهْلَةِ وَالصَّعْبَةِ [{a}].",
    "خَالِصُ الشُّكْرِ وَالتَّقْدِيرِ لِكُلِّ مَنْ سَاهَمَ فِي إِعْدَادِ وَتَنْسِيقِ هَذَا الْكِتَابِ الْعِلْمِيِّ.",
    "تَبْدَأُ الدِّرَاسَةُ بِسُؤَالٍ يُمْكِنُ اخْتِبَارُهُ بِبَيَانَاتٍ مَرْجِعِيَّةٍ مُعْتَمَدَةٍ [{a}] وَ[{b}].",
]


def gen_confusable_text(rng: random.Random) -> str:
    tmpl = rng.choice(_CONFUSABLE_SENTENCES)
    return normalize_label(tmpl.format(a=_ar_num(rng.randint(1, 25)), b=_ar_num(rng.randint(26, 60))))


_PHOTO_CARD_SENTENCES = [
    "إعلان هام: يبدأ التسجيل للفصل الدراسي الثاني يوم الأحد الموافق {d}/{m}/2026.",
    "تقرير المتابعة اليومي — إجمالي الدرجات: {score} من 350 درجة بنسبة {pct}%.",
    "فاتورة رقم #{inv} — الإجمالي المستحق: {amt} جنيهًا مصريًا شامل الضريبة.",
    "ملاحظة: يُرجى التحقق من جودة الصورة قبل الحفظ وتصدير ملف Word و PDF القابل للبحث.",
    "النظام الجغرافي يدعم قراءة الخرائط والجداول والصور الملتقطة بكاميرا الهاتف المحمول.",
    "العنوان: القاهرة — شارع التحرير، الدور {fl}، شقة رقم {ap} — هاتف: 010{ph}.",
    "تم استخراج النص العربي بدقة عالية مع الحفاظ على التشكيل والأرقام العربية {an} واللاتينية {ln}.",
    "تنبيه تقني: عند تفعيل الوضع الداكن (Dark Mode) يتم عكس الألوان تلقائيًا قبل التحليل.",
]


def gen_photo_text(rng: random.Random) -> str:
    tmpl = rng.choice(_PHOTO_CARD_SENTENCES)
    return normalize_label(
        tmpl.format(
            d=rng.randint(1, 28),
            m=rng.randint(1, 12),
            score=rng.randint(120, 350),
            pct=f"{rng.uniform(45.0, 99.5):.1f}",
            inv=rng.randint(10000, 99999),
            amt=f"{rng.uniform(50.0, 9500.0):.2f}",
            fl=rng.randint(1, 12),
            ap=rng.randint(1, 40),
            ph=rng.randint(10000000, 99999999),
            an=_ar_num(rng.randint(100, 999)),
            ln=rng.randint(100, 999),
        )
    )


SPLIT_SPECS = [
    ("s2_uthmani_tashkeel", 3000, gen_uthmani_text, "classical", ("illuminated", "mild", "photo")),
    ("s2_stem_bilingual", 2500, gen_stem_text, "scientific", ("mild", "photo")),
    ("s2_short_cells_kashida", 2000, gen_short_cell_kashida, "editorial", ("mild", "photo")),
    ("s2_spacing_confusables", 2000, gen_confusable_text, "classical", ("mild", "photo")),
    ("s2_real_photo_dark", 2000, gen_photo_text, "editorial", ("photo", "dark")),
]


def build_split(
    name: str,
    target_n: int,
    gen_fn,
    font_bucket: str,
    aug_modes: tuple[str, ...],
    out_root: Path,
    fonts: dict[str, list[str]],
    blocked_5grams: set[str],
    seed: int,
) -> dict:
    rng = random.Random(seed)
    split_dir = out_root / name
    split_dir.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    skipped = Counter()
    font_counts = Counter()
    aug_counts = Counter()
    attempts = 0
    max_attempts = max(target_n * 5, 500)

    while len(rows) < target_n and attempts < max_attempts:
        attempts += 1
        text = gen_fn(rng)
        if not _in_alphabet(text):
            skipped["out_of_alphabet"] += 1
            continue
        if _five_grams(text) & blocked_5grams:
            skipped["blocked_5gram"] += 1
            continue

        fam = pick_font_for_text(text, font_bucket, rng, fonts)
        pt = rng.uniform(22.0, 36.0)
        bold = rng.random() < 0.18
        word_sp = rng.uniform(-1.0, 5.0) if name == "s2_spacing_confusables" else rng.uniform(0.0, 2.0)
        fg_val = rng.randint(5, 45)
        st = RenderStyle(
            font_family=fam,
            point_size=pt,
            bold=bold,
            fg_rgb=(fg_val, fg_val, fg_val),
            bg_rgb=(255, 255, 255),
            rtl=True,
            word_spacing=word_sp,
        )
        img = render_line_image(text, style=st, pad_x=rng.randint(10, 22), pad_y=rng.randint(8, 16))
        aug_mode = rng.choice(aug_modes)
        img, _meta = augment_real_world_line(img, rng, mode=aug_mode)

        idx = len(rows) + 1
        fname = f"{name}_{idx:06d}.png"
        img.save(split_dir / fname, format="PNG")
        rows.append(f"{fname}\t{text}")
        font_counts[fam] += 1
        aug_counts[aug_mode] += 1

    tsv_path = split_dir / "labels.tsv"
    tsv_bytes = ("\n".join(rows) + "\n").encode("utf-8")
    tsv_path.write_bytes(tsv_bytes)
    return {
        "name": name,
        "requested": target_n,
        "written": len(rows),
        "attempts": attempts,
        "skipped": dict(skipped),
        "fonts_top5": font_counts.most_common(5),
        "aug_modes": dict(aug_counts),
        "labels_sha256": hashlib.sha256(tsv_bytes).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage S2 Qt6/HarfBuzz connected-Arabic training splits.")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "v5_s2_staging")
    parser.add_argument("--scale", type=float, default=1.0, help="dataset scale factor (e.g. 0.05 for smoke test)")
    parser.add_argument("--seed", type=int, default=20261230)
    args = parser.parse_args(argv)

    fonts = discover_arabic_fonts()
    blocked = load_blocked_5grams()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "renderer": "PySide6/Qt6 HarfBuzz + FriBidi (connected Arabic, NoFontMerging verified)",
        "alphabet_size": len(DEFAULT_ALPHABET),
        "scale": args.scale,
        "seed": args.seed,
        "blocked_5grams": len(blocked),
        "verified_font_families": len(fonts["all"]),
        "splits": {},
    }

    for i, (name, base_n, fn, bucket, augs) in enumerate(SPLIT_SPECS):
        target_n = max(10, int(round(base_n * args.scale)))
        print(f"[S2] Generating {name} ({target_n} lines, bucket={bucket})...", flush=True)
        info = build_split(name, target_n, fn, bucket, augs, args.out, fonts, blocked, args.seed + i * 97)
        stats["splits"][name] = info
        print(f"  done: {info['written']}/{target_n} (skipped={info['skipped']})", flush=True)

    stats_path = args.out / "s2_generation_stats.json"
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved S2 stats to {stats_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
