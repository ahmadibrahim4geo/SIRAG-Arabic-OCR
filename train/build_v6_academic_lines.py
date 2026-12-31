"""Generate connected-Arabic Academic, Greek/Statistical, Equation-inline & Small-Footnote lines via Qt6/HarfBuzz (V6 Stage A4).

Teaches Reader S4 all newly added academic symbols (Greek α..Ω, superscripts ⁰..⁹⁺⁻, subscripts ₀..₉,
calculus ∂∇∏∫, equilibrium ⇌↑↓, per-mille ‰) alongside bilingual citations, APA statistics, and 8pt-10pt footnotes.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "src"), str(ROOT / "train")):
    if p not in sys.path:
        sys.path.insert(0, p)

from qt_renderer import (
    RenderStyle,
    augment_real_world_line,
    discover_arabic_fonts,
    ensure_qt_app,
    pick_font_for_text,
    render_line_image,
)
from sirag_ocr.alphabet import DEFAULT_ALPHABET, normalize_label

ALPHA_SET = set(DEFAULT_ALPHABET)

GREEK_STAT_TEMPLATES = [
    "بلغ معامل كرونباخ ألفا (α = {v1}) ومعامل الانحدار المعياري (β₁ = {v2}, p ≤ {p}) في العينة.",
    "تُقدَّر معادلة الانحدار المكاني: yᵢ = β₀ + β₁ x₁ + β₂ x₂ + εᵢ حيث σ² = {v1} و μ = {v2}.",
    "أظهرت قيمة مربع كاي (χ² = {chi}, df = {df}) وفروق المتوسطات (Δ = {v1} ± {v2}) دلالة إحصائية.",
    "تُحسب دالة الكثافة الاحتمالية من العلاقة: f(x; μ, σ) = 1 / √(2π σ²) · exp(-(x - μ)² / 2σ²).",
    "في النموذج الفيزيائي: ∂u/∂t + ∇·F = λ ΔT حيث Ω ∈ [0, ∞) ومقاومة الوسط R = {n} Ω.",
    "مجموع الجداءات القياسية: ∑ xᵢ² · ∏ (1 + γᵢ) ≥ θ₀ عند زاوية طور φ = {deg}° وتركيز {pm}‰.",
    "التوازن الكيميائي في المحلول المائي: CO₂ + H₂O ⇌ H⁺ + HCO₃⁻ مع انطلاق غاز O₂ ↑ وترسب ↓.",
    "الصيغ الأسية والذرية في التفاعلات: 10⁻⁴ × {v1} + x⁰ + y¹ + z⁴ - w⁵ + a⁶ - b⁷ + c⁸ + d⁹ = {v2}.",
    "المتتاليات والمركبات المرقمة سفلياً: H₂O + N₂ + O₃ → x₀ + x₁ + x₂ + x₃ + x₄ + x₅ + x₆ + x₇ + x₈ + x₉.",
    "المعادلة التربيعية العربية: ص = أ س² + ب س + جـ ، حيث المميز Δ = ب² - ٤ أ جـ ≥ ٠.",
]

ACADEMIC_CITE_TEMPLATES = [
    "أكدت دراسة (Zhang & Li, 2024, pp. 45–62) ودراسة (إبراهيم والمنصور، ٢٠٢٣، ص ١١٨) تفوق النماذج الهجينة.",
    "({fn}) انظر: د. خالد الشريف، الجغرافيا الكمية ونظم المعلومات، دار النهضة العربية، ٢٠٢٢، ص ص ٣٤-٥٩.",
    "[{fn}] المصدر: حسابات الباحث استناداً إلى مخرجات برنامج (SPSS v28) وبيانات الاستشعار عن بُعد (R² = {v1}).",
    "• Anselin, L., & Rey, S. J. (2022). Spatial Econometrics in Practice (2nd ed.). doi:10.1016/j.spasta.{yr}",
    "المتغير المستقل: الكثافة العمرانية | المتوسط = {v1} ± {v2} | قيمة t = -{chi}** | الدلالة p = {p}",
]


def _make_text(rng: random.Random, bucket: str) -> str:
    tpl = rng.choice(GREEK_STAT_TEMPLATES if bucket == "greek_math" else ACADEMIC_CITE_TEMPLATES)
    txt = tpl.format(
        v1=f"{rng.uniform(0.12, 9.85):.2f}",
        v2=f"{rng.uniform(0.05, 3.40):.2f}",
        p=rng.choice(["0.001", "0.005", "0.01", "0.042"]),
        chi=f"{rng.uniform(4.2, 48.9):.2f}",
        df=rng.randint(2, 240),
        n=rng.randint(10, 950),
        deg=rng.randint(15, 180),
        pm=rng.randint(2, 45),
        fn=rng.choice(["١", "٢", "٣", "٤", "1", "2", "3"]),
        yr=rng.randint(2018, 2025),
    )
    norm = normalize_label(txt)
    return "".join(ch for ch in norm if ch in ALPHA_SET)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "v6_academic_lines")
    ap.add_argument("--greek-n", type=int, default=3200)
    ap.add_argument("--cite-n", type=int, default=1800)
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    ensure_qt_app()
    catalog = discover_arabic_fonts()
    rng = random.Random(args.seed)

    for sub_name, count, bucket in (
        ("v6_greek_equations", args.greek_n, "greek_math"),
        ("v6_academic_citations", args.cite_n, "cite"),
    ):
        sub_dir = args.out / sub_name
        sub_dir.mkdir(parents=True, exist_ok=True)
        rows: list[str] = []
        written = 0
        attempts = 0
        while written < count and attempts < count * 4:
            attempts += 1
            txt = _make_text(rng, bucket)
            if len(txt) < 12:
                continue
            # Prefer fonts with full Unicode Greek/superscript coverage (Arial, Segoe UI, Tahoma, Times New Roman, Calibri)
            fam = pick_font_for_text(txt, bucket="all", rng=rng, catalog=catalog)
            if not fam:
                fam = "Arial"
            pt = rng.randint(11, 16) if bucket != "cite" else rng.randint(9, 15)
            im = render_line_image(txt, style=RenderStyle(font_family=fam, point_size=float(pt)))
            if im is None:
                continue
            if rng.random() < 0.65:
                im, _ = augment_real_world_line(im, rng)
            fname = f"{sub_name}_{written + 1:05d}.png"
            im.save(sub_dir / fname, format="PNG")
            rows.append(f"{fname}\t{txt}")
            written += 1
            if written % 500 == 0:
                print(f"  [{sub_name}] {written}/{count} lines...", flush=True)
        (sub_dir / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        print(f"Saved {written} lines -> {sub_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
