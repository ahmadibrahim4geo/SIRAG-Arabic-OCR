"""Generate SIRAG V4 targeted synthetic line splits from V3 error-taxonomy findings.

Targeted weaknesses from ``runs/v3_clean_long/error_taxonomy_v3_soup.json``:
- spacing around punctuation / bullets / dashes / parentheses / slashes (25-36% of real-book edits),
- missing diacritics on vocalized text (29.6% of stress edits; 43% of polish edits),
- mixed Arabic/Latin runs and Latin term casing (28.3% of stress edits),
- digits, ranges, percentages, units and date formats,
- kashida deletion (64.9% of kashida stress edits),
- letter confusions such as ن/ت and آ/ا on low-resolution print.

All images are rendered with PySide6 Qt (HarfBuzz shaping) and labels are exact by construction
(NFC-normalized logical text). Holdout 5-grams (audited dev/test + stress + optional extra guard)
are blocked at generation time; the final pack builder applies the authoritative leak gate,
val-disjoint and cross-split dedupe rules.

Usage:
    python train/build_v4_data.py --out data/v4_staging \
        --block-holdout data/v2_holdout_audited/dev data/v2_holdout_audited/test data/v3_holdout_stress \
        --seed 20261229
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "train"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from build_v2_dataset import (  # noqa: E402
    _AL_MEEM_WORDS,
    _MIXED_TECH_TERMS,
    _PROSE_FRAMES,
    _QURAN_TURATH_LINES,
    _RTL_LEAD_LATIN_FRAMES,
    _has_5gram_overlap,
    _inject_kashida,
    _load_5grams,
)
from build_v3_data import (  # noqa: E402
    ARABIC_INDIC,
    VALID_SET,
    _DARK_TRAIN_TEMPLATES,
    _TRAIN_KASHIDA_FRAMES,
    _TRAIN_MIXED_AR,
    _TRAIN_NUMERIC,
    _TRAIN_TASHKEEL,
    _has_diacritics,
    _installed_fonts,
    _num_variants,
    _pick_font,
    _render_line_v3,
)

from sirag_ocr.alphabet import ARABIC_DIACRITICS_RE, DEFAULT_ALPHABET, normalize_label, strip_diacritics  # noqa: E402
from sirag_ocr.bidi import paragraph_base, visual_label  # noqa: E402

AR_PLAIN = [
    "التنمية",
    "الاقتصاد",
    "الوطني",
    "المعلومات",
    "الجغرافية",
    "الدراسة",
    "البحث",
    "العلمي",
    "البيانات",
    "التحليل",
    "النتائج",
    "المجتمع",
    "التعليم",
    "الصناعة",
    "الزراعة",
    "البيئة",
    "المناخ",
    "الموارد",
    "المياه",
    "الطاقة",
    "الخريطة",
    "الخرائط",
    "الجدول",
    "الدراسات",
    "السكان",
    "الخدمات",
    "الصحة",
    "الجامعة",
    "الطلاب",
    "التقنية",
    "الرقمية",
    "الحديثة",
    "المختلفة",
    "المحلية",
    "العربية",
    "الإنجليزية",
    "الإنتاج",
    "التوزيع",
    "المساحة",
    "المقياس",
    "الاتجاه",
    "الشمال",
    "الجنوب",
    "الشرق",
    "الغرب",
    "المحطة",
    "المنطقة",
    "العام",
    "الخاص",
    "الأولى",
    "الثانية",
    "الثالثة",
    "النتائج",
    "المقارنة",
    "المرحلة",
    "الوثيقة",
    "المصدر",
    "المرجع",
    "الملاحظات",
]
LATIN_PHRASES = [
    "SIRAG OCR",
    "Deep Learning",
    "Machine Learning",
    "Remote Sensing",
    "Geographic Information System",
    "Field Survey",
    "Data Analysis",
    "Research Center",
    "Open Source",
    "Quality Control",
    "Case Study",
    "Table 2",
    "Figure 3",
    "Volume 12",
    "No. 4",
    "Python 3.12",
    "ArcGIS Pro 3.2",
    "QGIS 3.36",
    "PostGIS",
    "OpenAI",
    "GitHub",
    "Sentinel-2 MSI",
    "Landsat 8 OLI",
    "WGS 84",
    "EPSG:32636",
    "EPSG:4326",
    "Band 8",
    "UTM Zone 35N",
    "ONNX Runtime",
    "GeoTIFF",
]
UNITS = ["متر", "كم", "كم2", "درجة", "سنة", "عام", "مليون", "ألف", "هـ", "م", "سم", "كجم", "نسمة", "هكتار", "فدان"]
GLYPH_SENTENCES = [
    "تتميز التنمية الوطنية بالتنوع والإنتاج",
    "المنتجات التقنية والصناعات الحديثة",
    "التقنيات الحديثة في التعليم والتدريب",
    "تنظيم البيانات والإحصاءات السكانية",
    "الطلاب ينتجون تقارير متميزة",
    "النتائج النهائية للدراسة التنموية",
    "آثار التغيرات المناخية في آسيا وأفريقيا",
    "آلاف الأمثلة والإحصاءات الأولية",
    "الإنتاج الزراعي والأمن الغذائي",
    "الأقمار الصناعية وأنظمة الإنذار المبكر",
    "الآبار الجوفية والمياه السطحية",
    "الإقليم الشمالي والأقاليم الجنوبية",
    "الجامعة الوطنية تهتم بالبحث العلمي",
    "المستشفى الجامعي يقدم الخدمة الصحية",
    "المؤتمر السنوي يناقش قضايا البيئة",
    "الرئيس التنفيذي يترأس الاجتماع الأخير",
    "اللجنة الفنية تدرس الملاحظات النهائية",
    "المقدمـــة والملخص والعنوان الرئيسي",
    "شركة التقنية تنتج أنظمة متطورة للمعلومات",
    "المشروعات القومية الكبرى في مصر والسودان",
]


class Ctx:
    def __init__(self, rng: random.Random, vocalized_pool: list[str], plain_pool: list[str], vocalized_frames: list[str]):
        self.rng = rng
        self.vocalized_pool = vocalized_pool
        self.plain_pool = plain_pool
        self.vocalized_frames = vocalized_frames

    def fields(self) -> dict[str, str]:
        rng = self.rng
        w1, w2, w3 = rng.sample(AR_PLAIN, 3)
        fw1, fw2, fw3 = rng.sample(_AL_MEEM_WORDS, 3)
        tech, tech2 = rng.sample(_MIXED_TECH_TERMS, 2)
        lp, lp2 = rng.sample(LATIN_PHRASES, 2)
        year = rng.randint(1995, 2026)
        y1, y2 = sorted((rng.randint(1990, 2012), rng.randint(2013, 2026)))
        use_indic = rng.random() < 0.5
        raw1, ind1 = _num_variants(rng, rng.uniform(0.5, 99.9), 1)
        raw2, ind2 = _num_variants(rng, rng.uniform(10.0, 950.0), 1)
        pct_raw, pct_ind = _num_variants(rng, rng.uniform(1.5, 98.5), 1)
        int_val = rng.randint(2, 950)
        return {
            "w1": w1,
            "w2": w2,
            "w3": w3,
            "fw1": fw1,
            "fw2": fw2,
            "fw3": fw3,
            "tech": tech,
            "tech2": tech2,
            "lp": lp,
            "lp2": lp2,
            "unit": rng.choice(UNITS),
            "unit2": rng.choice(UNITS),
            "num": ind1 if use_indic else raw1,
            "num2": ind2 if use_indic else raw2,
            "pct": pct_ind if use_indic else pct_raw,
            "int": str(int_val).translate(ARABIC_INDIC) if use_indic else str(int_val),
            "int_w": str(int_val),
            "year": str(year).translate(ARABIC_INDIC) if use_indic else str(year),
            "year1": str(y1).translate(ARABIC_INDIC) if use_indic else str(y1),
            "year2": str(y2).translate(ARABIC_INDIC) if use_indic else str(y2),
            "n": str(rng.randint(1, 9)).translate(ARABIC_INDIC) if use_indic else str(rng.randint(1, 9)),
            "n1": str(rng.randint(1, 38)).translate(ARABIC_INDIC) if use_indic else str(rng.randint(1, 38)),
            "m": str(rng.randint(1, 9)),
            "scale": rng.choice(["1:100,000", "1:25,000", "1:50,000", "1:250,000"]),
            "ord": rng.choice(["الأول", "الثاني", "الثالث", "الرابع", "الخامس", "السادس"]),
        }


SPACE_TEMPLATES = [
    "{w1} {w2} {w3}.",
    "{w1}، {w2}؛ {w3}.",
    "- {w1} {w2}.",
    "* {w1} {w2}.",
    "• {w1}: {w2}.",
    "-{n} {w1} {w2}.",
    "{n}- {w1} {w2}.",
    "(1) {w1}: {w2} ({year}).",
    "(2) {w1}: {w2}، {w3}، ص({n}) {year}.",
    "{w1} ({num}) {w2} / {w3}.",
    "{w1}: {num}% ({w2}) – {year}.",
    "{w1} — {w2} (ص.{n}).",
    'قال {w1}: "{w2} {w3}".',
    "«{w1} {w2}»: {w3}.",
    "{w1} / {w2} / {w3}.",
    "{w1}/{w2} ({year}).",
    "{w1} :- {w2} {w3}.",
    "{w1}: {w2}؛ {w3}؟",
    "{w1} [{w2}] (ص {n}، {m}).",
    "{w1} .. {w2} .. {w3}.",
    "* {w1} ({w2}) :- {w3}.",
    "• {w1} / {w2} / {w3}.",
    "{w1}، {w2}، {w3}؛ انظر: ص {n}.",
    "{lp} – {w1} ({year}).",
    "{w1} ({lp}) {w2}.",
    "{lp}: {w1} {w2}.",
    "{w1} يعتمد على {tech} في {w2}.",
    "{tech} و{tech2}: {w1} ({year}).",
    "{w1} ({tech}) / {w2}.",
    "{w1}: {lp} [{year}].",
]
for _t in _TRAIN_MIXED_AR + _TRAIN_KASHIDA_FRAMES:
    SPACE_TEMPLATES.append(_t)

TASHKEEL_FRAMES = [
    "تُشيرُ دِراسةُ {fw1} إلى أَهميَّةِ {fw2} في {fw3}.",
    "تُعَدُّ {fw1} مِن أَبرزِ الظَّواهرِ {fw3} في المَنطقةِ.",
    "يُوضِّحُ الجَدولُ مُعَدَّلَ {fw1} خِلالَ الفَترةِ {year1}–{year2}.",
    "تَبلُغُ نِسبةُ {fw1} حَوالَي {pct}% في {fw2} خِلالَ {year}.",
    "أَثبتَتِ الدِّراسةُ أَنَّ {fw1} يرتبطُ ارتباطًا وَثيقًا بِـ {fw2}.",
    "يَهدِفُ البَحثُ إلى تَحليلِ {fw1} وَمُقارنةِ {fw2} بِاستخدامِ {tech}.",
    "وَجَدَتِ الدِّراسةُ أَنَّ {fw1} وَ {fw2} يَتَغيَّرانِ بِشَكلٍ مَلحوظٍ خِلالَ {fw3}.",
    "كَمَا تُشيرُ النَّتائجُ إلى تَزايُدِ أَهميَّةِ {fw1} وَ {fw2} في {fw3}.",
    "المُعَدَّلُ الشَّهريُّ لِـ {fw1} هُوَ {num} مِترًا، أَي بِنسبةِ {pct}%.",
    "المَصدرُ: {fw1}، {fw2}، {fw3}، {year}م.",
]

LATIN_TEMPLATES = [
    "{lp} ({w1})",
    "يُستخدم {lp} في تحليل {w1} {w2}.",
    "{lp}: أداة رئيسية في {w1}.",
    "وفق {lp} بلغت النسبة {pct}% عام {year}.",
    "{w1} {w2} {lp} ({year}).",
    "تم تطبيق {lp} و{tech} على {w1}.",
    "الطريقة: {lp} + {lp2}.",
    "{tech} / {tech2} – {w1} ({year}).",
    "DOI: 10.1234/sirag.{year}.{n}",
    "Email: info@sirag-ocr.org",
    "https://example.org/{w1}/{n}",
    "Vol. {m}, No. {n}, pp. {int_w}–{year}.",
    "{lp} v{m}.{n} ({tech})",
    "SIRAG-Arabic-OCR v{m}.{n}",
    "{w1} ({lp}: {pct}%) – {w2}.",
    "In {lp}, we compare {tech} and {tech2}.",
    "Table {n}: {lp} Results ({year})",
    "Figure {m}. {w1} & {w2} – {lp}",
    "{w1} — {lp} [{tech}]",
    "A {m}-year study of {w1} using {lp} ({year})",
]
for _t in _RTL_LEAD_LATIN_FRAMES:
    LATIN_TEMPLATES.append(_t)

NUMERIC_TEMPLATES = [
    "تبلغ النسبة {pct}% خلال الفترة {year1}–{year2}.",
    "المعدل من {num} إلى {num2} {unit} بنسبة {pct}%.",
    "درجة الحرارة -2.5°م والتغير 0.43–0.45.",
    "النطاق {num} - {num2} {unit} لعام {year}.",
    "القيمة {num}±0.5 {unit} عند المستوى {int}.",
    "المساحة {int} كم2 والسكان {num} {unit}.",
    "المقياس {scale} والدقة {int} {unit}.",
    "الأرقام: 0.43–0.45 و-2.5 و١٢٣ وBand 8 وEPSG:32636.",
    "الفترة من {year1} إلى {year2} ({int} سنة).",
    "التاريخ {day}/{month}/{year} م.",
    "التاريخ {day}-{month}-{year} هـ.",
    "نسبة النمو ({pct}%) مقابل ({num}%) في {year}.",
    "الوزن {num} كجم، الطول {num2} سم، الحجم {int} م3.",
    "المعدل {int} ÷ {n} = {m} تقريبًا.",
    "الزاوية {num}° والاتجاه {int}±{m}°.",
    "الرقم {int_w} / {int} / ١٢٣ / ۰۱۲۳.",
    "{w1}: {num} {unit}، {w2}: {num2} {unit}.",
    "ينمو بمعدل {pct}% سنويًا من {year1}–{year2}.",
    "الفرق {int} - {m} = {n} في عام {year}.",
    "المحطة رقم ({int}) على خط طول {num}°.",
]
for _t in _TRAIN_NUMERIC + _DARK_TRAIN_TEMPLATES:
    if "{" in _t:
        NUMERIC_TEMPLATES.append(_t)

KASHIDA_TEMPLATES = [
    "المقدمـــة",
    "المستخلـــص",
    "الفصـــل الأول",
    "البحـــث العلمـــي",
    "المعلومـــات الجغرافيـــة",
    "الدراســـة الميدانيـــة",
    "التنميـــة المستدامـــة",
    "الجامعـــة الوطنيـــة",
    "المشـــروع البحثـــي",
    "النتائـــج النهائيـــة",
    "الخريطـــة الجغرافيـــة",
    "المصـــادر والمراجـــع",
    "التقنيـــات الحديثـــة",
    "التحليـــل الإحصائي",
    "المحافظـــات الشماليـــة",
    "{w1} {w2} {w3}.",
]


def sample_space(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    tpl = rng.choice(SPACE_TEMPLATES)
    text = normalize_label(tpl.format(**ctx.fields()))
    # Randomly inject bullet/number prefix or trailing reference-like token.
    r = rng.random()
    if r < 0.12:
        text = normalize_label(f"- {text}")
    elif r < 0.20:
        text = normalize_label(f"* {text}")
    elif r < 0.28:
        text = normalize_label(f"({rng.randint(1, 12)}) {text}")
    return text, None, {}


def sample_tashkeel(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    mode = rng.random()
    if mode < 0.30:
        text = rng.choice(TASHKEEL_FRAMES).format(**ctx.fields())
    elif mode < 0.48:
        text = rng.choice(_PROSE_FRAMES).format(**ctx.fields())
    elif mode < 0.58:
        text = rng.choice(_QURAN_TURATH_LINES)
    elif mode < 0.80 and ctx.vocalized_frames:
        text = rng.choice(ctx.vocalized_frames)
    elif mode < 0.92 and ctx.vocalized_pool:
        text = rng.choice(ctx.vocalized_pool)
    else:
        text = rng.choice(_TRAIN_TASHKEEL).format(**ctx.fields())
    text = normalize_label(text)
    # Partial vocalization: deterministically strip a random subset of marks (GT = rendered text).
    if rng.random() < 0.45:
        marks = list(ARABIC_DIACRITICS_RE.finditer(text))
        if marks:
            keep_prob = rng.uniform(0.30, 0.80)
            kept = []
            last = 0
            for m in marks:
                kept.append(text[last : m.start()])
                if rng.random() < keep_prob:
                    kept.append(m.group(0))
                last = m.end()
            kept.append(text[last:])
            candidate = normalize_label("".join(kept))
            if _has_diacritics(candidate):
                text = candidate
    if rng.random() < 0.12:
        text = normalize_label(_inject_kashida(text, rng))
    return text, None, {}


def sample_latin(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    tpl = rng.choice(LATIN_TEMPLATES)
    text = normalize_label(tpl.format(**ctx.fields()))
    base_override = None
    # Lines starting with a Latin run but predominantly Arabic keep an RTL paragraph base.
    lead = text[0]
    if (lead.isascii() and lead.isalpha()) and any("\u0600" <= ch <= "\u06ff" for ch in text):
        base_override = 1
    return text, base_override, {}


def sample_numeric(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    tpl = rng.choice(NUMERIC_TEMPLATES)
    f = ctx.fields()
    # Provide day/month fields.
    d = rng.randint(1, 28)
    mth = rng.randint(1, 12)
    use_indic = rng.random() < 0.5
    f["day"] = f"{d:02d}".translate(ARABIC_INDIC) if use_indic else f"{d:02d}"
    f["month"] = f"{mth:02d}".translate(ARABIC_INDIC) if use_indic else f"{mth:02d}"
    text = normalize_label(tpl.format(**f))
    return text, None, {}


def sample_kashida(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    if rng.random() < 0.40:
        text = rng.choice(KASHIDA_TEMPLATES).format(**ctx.fields())
    elif rng.random() < 0.70 and ctx.plain_pool:
        text = rng.choice(ctx.plain_pool)
    else:
        text = rng.choice(SPACE_TEMPLATES + TASHKEEL_FRAMES).format(**ctx.fields())
    text = normalize_label(text)
    if "ـ" not in text:
        text = _inject_kashida(text, rng)
    # Sometimes reinforce explicit kashida even when injected once.
    if rng.random() < 0.30:
        text = _inject_kashida(text, rng)
    return normalize_label(text), None, {}


def sample_glyph(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    f = ctx.fields()
    base = rng.choice(GLYPH_SENTENCES)
    r = rng.random()
    if r < 0.35:
        text = f"{base} في {f['w1']} و{f['w2']} ({f['year']})."
    elif r < 0.60:
        text = f"{base}: {f['w1']}، {f['w2']}، {f['year']}."
    elif r < 0.80:
        text = f"({f['n']}) {base} – {f['w1']}."
    else:
        text = base
    # Mix in occasional vocalized version for the same sentence.
    if rng.random() < 0.20:
        vocalized_words = re.findall(r"\S+", base)
        voc = [rng.choice(_AL_MEEM_WORDS) if (len(w) > 4 and rng.random() < 0.4) else w for w in vocalized_words]
        text = " ".join(voc)
    return normalize_label(text), None, {}


def sample_general(ctx: Ctx) -> tuple[str, int | None, dict]:
    rng = ctx.rng
    if ctx.plain_pool and rng.random() < 0.6:
        text = rng.choice(ctx.plain_pool)
    else:
        text = rng.choice(SPACE_TEMPLATES).format(**ctx.fields())
    return normalize_label(text), None, {}


SPLITS = {
    "v4_space_train": (2500, sample_space, 0.16, 0.22),
    "v4_tashkeel_train": (4000, sample_tashkeel, 0.30, 0.35),
    "v4_latin_train": (2500, sample_latin, 0.22, 0.28),
    "v4_numeric_train": (2000, sample_numeric, 0.25, 0.30),
    "v4_kashida_train": (1500, sample_kashida, 0.20, 0.25),
    "v4_glyph_train": (2500, sample_glyph, 0.35, 0.30),
    "v4_general_train": (1500, sample_general, 0.25, 0.30),
}


def _load_vocalized_pool(blocked: set[str]) -> tuple[list[str], list[str], list[str]]:
    vocalized: list[str] = []
    seen: set[str] = set()
    for rel in ["data/v3_clean/tashkeel_train/labels.tsv", "data/v2_pack/synth_train/labels.tsv"]:
        p = ROOT / rel
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            txt = normalize_label(ln.split("\t", 1)[1])
            if (
                txt
                and _has_diacritics(txt)
                and len(txt) >= 8
                and txt not in seen
                and not _has_5gram_overlap(txt, blocked)
                and all(ch in VALID_SET for ch in txt)
            ):
                seen.add(txt)
                vocalized.append(txt)
    plain: list[str] = []
    seen_plain: set[str] = set()
    for rel in ["data/v3_clean/synth_train/labels.tsv", "data/v3_clean/polish_train/labels.tsv", "data/v3_clean/real_replay/labels.tsv"]:
        p = ROOT / rel
        if not p.is_file():
            continue
        for ln in p.read_text(encoding="utf-8").splitlines():
            if "\t" not in ln:
                continue
            txt = normalize_label(ln.split("\t", 1)[1])
            if (
                txt
                and not _has_diacritics(txt)
                and 12 <= len(txt) <= 140
                and txt not in seen_plain
                and not _has_5gram_overlap(txt, blocked)
                and all(ch in VALID_SET for ch in txt)
            ):
                seen_plain.add(txt)
                plain.append(txt)
    frames: list[str] = []
    for ln in _load_lines_unique(ROOT / "data/v3_clean/tashkeel_train/labels.tsv", blocked):
        frames.append(ln)
    return vocalized, plain, frames


def _load_lines_unique(path: Path, blocked: set[str]) -> list[str]:
    if not path.is_file():
        return []
    out: list[str] = []
    seen: set[str] = set()
    for ln in path.read_text(encoding="utf-8").splitlines():
        if "\t" not in ln:
            continue
        txt = normalize_label(ln.split("\t", 1)[1])
        if txt and txt not in seen and len(txt) <= 140 and not _has_5gram_overlap(txt, blocked):
            seen.add(txt)
            out.append(txt)
    return out


def _write_split_v4(
    out_dir: Path,
    count: int,
    sampler,
    fonts,
    rng: random.Random,
    blocked: set[str],
    ctx: Ctx,
    split_name: str,
    *,
    bold_prob: float = 0.35,
    dark_prob: float = 0.08,
    max_per_label: int = 2,
    max_attempts_multiplier: int = 40,
) -> dict:
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()
    rows: list[str] = []
    label_counts: Counter[str] = Counter()
    attempts = 0
    skipped = Counter()
    max_attempts = max(400, count * max_attempts_multiplier)
    while len(rows) < count and attempts < max_attempts:
        attempts += 1
        text, base_override, _meta = sampler(ctx)
        text = normalize_label(text)
        if not text or len(text) > 160:
            skipped["empty_or_long"] += 1
            continue
        if any(ch not in VALID_SET for ch in text):
            skipped["oov_text"] += 1
            continue
        base = paragraph_base(text) if base_override is None else base_override
        vis = visual_label(text, base=base)
        if any(ch not in VALID_SET for ch in vis):
            skipped["oov_visual"] += 1
            continue
        if _has_5gram_overlap(text, blocked):
            skipped["blocked_5gram"] += 1
            continue
        if label_counts[text] >= max_per_label:
            skipped["duplicate"] += 1
            continue
        fam = _pick_font(fonts, rng)
        pt = rng.randint(13, 25)
        dark = rng.random() < dark_prob
        bold = rng.random() < bold_prob
        img = _render_line_v3(
            text,
            fam,
            pt,
            bold=bold,
            italic=(not dark) and rng.random() < 0.18,
            underline=(not dark) and rng.random() < 0.15,
            dashed_underline=(not dark) and rng.random() < 0.10,
            colored_ink=(not dark) and rng.random() < 0.16,
            dark_mode=dark,
            base_override=base_override,
            rng=rng,
        )
        if img is None:
            skipped["render_none"] += 1
            continue
        fname = f"{split_name}_{len(rows):06d}.png"
        Image.fromarray(img).save(out_dir / fname)
        if base_override is not None:
            rows.append(f"{fname}\t{text}\t{base_override}")
        else:
            rows.append(f"{fname}\t{text}")
        label_counts[text] += 1
    (out_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    stats = {
        "requested": count,
        "written": len(rows),
        "attempts": attempts,
        "unique_labels": len(label_counts),
        "skipped": dict(skipped),
        "with_diacritics": sum(1 for r in rows if _has_diacritics(r.split("\t")[1])),
        "with_kashida": sum(1 for r in rows if "ـ" in r.split("\t")[1]),
        "with_latin": sum(1 for r in rows if any("A" <= ch <= "z" for ch in r.split("\t")[1])),
        "with_digits": sum(1 for r in rows if any(ch.isdigit() or ch in "٠١٢٣٤٥٦٧٨٩" for ch in r.split("\t")[1])),
    }
    print(f"  {split_name}: {json.dumps(stats, ensure_ascii=False)}", flush=True)
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("data/v4_staging"))
    parser.add_argument(
        "--block-holdout",
        type=Path,
        nargs="*",
        default=[
            Path("data/v2_holdout_audited/dev"),
            Path("data/v2_holdout_audited/test"),
            Path("data/v3_holdout_stress"),
        ],
    )
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--scale", type=float, default=1.0, help="multiply split counts (for quick pilots)")
    args = parser.parse_args(argv)
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    fonts = _installed_fonts()
    print(f"Using {len(fonts[0])} installed Arabic fonts", flush=True)
    blocked_paths = [d / "labels.tsv" for d in args.block_holdout if (d / "labels.tsv").is_file()]
    blocked = _load_5grams(blocked_paths)
    print(f"5-gram guard: {len(blocked)} holdout 5-grams from {len(blocked_paths)} files", flush=True)
    vocalized_pool, plain_pool, vocalized_frames = _load_vocalized_pool(blocked)
    print(
        f"Pools: vocalized={len(vocalized_pool)} frames={len(vocalized_frames)} plain={len(plain_pool)}",
        flush=True,
    )

    t0 = time.time()
    stats: dict = {}
    for i, (split_name, (count, sampler, bold_p, dark_p)) in enumerate(SPLITS.items()):
        scaled = max(100, int(round(count * args.scale)))
        rng = random.Random(args.seed + 101 * (i + 1))
        ctx = Ctx(rng, vocalized_pool, plain_pool, vocalized_frames)
        stats[split_name] = _write_split_v4(
            out / split_name,
            scaled,
            sampler,
            fonts,
            rng,
            blocked,
            ctx,
            split_name,
            bold_prob=bold_p,
            dark_prob=dark_p,
        )
    manifest = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seed": args.seed,
        "scale": args.scale,
        "blocked_holdouts": [d.as_posix() for d in args.block_holdout],
        "blocked_5grams": len(blocked),
        "splits": stats,
        "total_written": sum(s["written"] for s in stats.values()),
        "notes": (
            "Synthetic ground truth by construction (Qt/HarfBuzz renderer). New templates target "
            "V3 error-taxonomy weaknesses: spacing/punctuation, diacritics, mixed Latin, numerals, "
            "kashida and glyph confusion. Provenance: locally generated from project word pools. "
            "Not human-audited; no holdout labels are used as training labels (5-gram blocked)."
        ),
    }
    (out / "v4_generation_stats.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.1f}s -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
