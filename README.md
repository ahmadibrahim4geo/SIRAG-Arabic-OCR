<div align="center">

<img src="assets/branding/sirag-ocr-banner.svg" alt="SIRAG Arabic OCR — Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine" width="100%" />

<br />

### SIRAG Arabic OCR v2.0 &nbsp;|&nbsp; سِرَاج للتعرف الضوئي العربي

**Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine for Scanned Books, Classical *Turath*, and Digital PDFs**  
**محرك عربي هجين يعمل أوفلاين 100% لتحويل الكتب والوثائق الممسوحة والرقمية إلى Word و HTML و EPUB و Markdown و PDF قابل للبحث بنفس ترتيب ونسق الصفحات الأصلي (1-إلى-1)**

[![License](https://img.shields.io/badge/License-Apache_2.0-0B4D2C.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-2.0.0-C08A14.svg)](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v2.0.0)
[![Windows Installer](https://img.shields.io/badge/Download-Windows_Setup_v2.0.0-0B4D2C.svg)](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/latest)
[![Python](https://img.shields.io/badge/Python-3.10%2B-062F28.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-SIRAG--Arabic--OCR-E7B94B.svg)](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR)
[![Offline ONNX](https://img.shields.io/badge/Models-7_Embedded_ONNX_(CPU)-0B4D2C.svg)](#architecture--embedded-models)

</div>

---

## واجهة تطبيق سطح المكتب | Desktop Application Preview

<p align="center">
  <img src="assets/branding/gui_main.png" alt="SIRAG Arabic OCR v2.0 Desktop GUI" width="49%" />
  <img src="assets/branding/gui_properties.png" alt="SIRAG Arabic OCR v2.0 Engine Properties" width="49%" />
</p>

---

## الجديد في الإصدار v2.0 | What's New in v2.0

- **نموذج قراءة عربي مطوَّر (`SIRAG-Arabic-OCR v2.onnx` & `v2-int8.onnx`):**
  - تدريب تكميلي متخصص على 20 خطاً عربياً وأكاديمياً وتراثياً مع التشكيل الكامل والأرقام العربية/الهندية والنصوص الثنائية (عربي + إنجليزي) والخطوط العريضة والمائلة والسطور المسطّرة.
  - قياسات محلية قابلة لإعادة الإنتاج (`ONNX Runtime CPU` عبر `train/eval_clean_v2.py`) على holdout حقيقي مدقّق بصرياً من كتاب واحد (11 صفحة: 3 `dev` و8 `test`؛ 265 سطراً نهائياً منها 192 سطر اختبار / 14,499 محرفاً): بلغ `Strict CER` لـ `models/v2.onnx` (نموذج v3 النهائي: مزيج أوزان 75% `v2_final` + 25% `v3_stage1`، FP16 weights) **`0.800%`** على `test` مقابل **`1.104%`** لـ `v1.onnx` و**`0.855%`** لـ `v2_final`، وعلى `dev` **`0.912%`** مقابل **`1.494%`** لـ `v1` و**`0.931%`** لـ `v2_final`، وعلى `synth_val` المنظّف **`0.741%`** مقابل **`8.047%`** لـ `v1`، وعلى `polish_val` المصحّح **`0.234%`**، ومجموعة الضغط `stress_holdout` **`5.549%`** مقابل **`6.126%`** لـ `v2_final`. التدقيق بصري آلي بواسطة وكيل وليس تحققاً بشرياً مستقلاً؛ التفاصيل والحدود الكاملة في [BENCHMARKS.md](BENCHMARKS.md#local-v2-clean-pack-and-audited-holdout-checks-not-part-of-score_suite) و[docs/V3_IMPROVEMENT_REPORT.md](docs/V3_IMPROVEMENT_REPORT.md).
  - بُني `models/v2.onnx` و`models/v2-int8.onnx` (المضمّنان في التطبيق والمثبّت وحزمة Hugging Face) من دورة تحسين v3: حزمة تدريب `data/v3_clean` (30,918 صفاً؛ replay بتوافق 3 نماذج + 449 سطر PDF حقيقي + تشكيل + مختلط صعب + اصطناعي موسّع)، تدريب 12 حقبة من `v2_final` ثم ضبط دقيق 3 حقب، ثم مزيج أوزان اختير لأنه يتجاوز `v2_final` على جميع المجموعات (`dev` و`test` و`synth_val` و`polish_val` و`stress_holdout`). النموذجان السابقان محفوظان في `runs/v2_clean_short/` (إعادة التدريب المنظّف) و`runs/v2_final/` (الأساس `v2_final`).
- **تحسينات هندسية عميقة في التخطيط وبناء مستندات Word 1-إلى-1:**
  - **جداول Word مدمجة حقيقية (`w:gridSpan` و `w:vMerge`)** وتظليل صفوف العناوين تلقائياً.
  - **فصل القوائم والفقرات المرقّمة والبنود الفرعية** تلقائياً دون دمجها في فقرة واحدة.
  - **احترام كامل لترتيب الأوراق وأرقام الصفحات الأصلية** (الزوايا الأربع والأرقام الرومانية، مع ترك صفحات الغلاف نظيفة دون ترقيم مصطنع).
  - **المحرك الهجين الذكي (`Hybrid Digital + Neural OCR`):** يكتشف تلقائياً خرائط CMap المعطوبة وترميز PUA والانقلابات (مثل `اال / األ`) ويتحول تلقائياً للمسح العصبي `v2.onnx`.
- **تطبيق سطح مكتب عربي عصري ومثبّت ويندوز رسمي (تثبيت وإلغاء تثبيت نظيف):**
  - واجهة مدمجة (`940×650`) تعتمد **الوضع الأفضل افتراضياً** مع نافذة **«خصائص»** مخصصة وتحديد نطاق الأوراق بدءاً من الورقة 1 شاملةً الغلاف.
  - مُثبّت Windows احترافي (`SIRAG-Arabic-OCR-Setup-2.0.0.exe`) يوفّر تثبيتاً فورياً وإلغاء تثبيت كاملاً من إعدادات Windows (Apps & Features).

---

## التشغيل السريع | Quick Start

### 1. مثبّت Windows الرسمي (تثبيت وإلغاء تثبيت كامل — أوفلاين 100%)
شغّل **`SIRAG-Arabic-OCR-Setup-2.0.0.exe`** لإتمام التثبيت مع اختصار سطح المكتب وقائمة ابدأ، وإلغاء تثبيت نظيف في أي وقت من **التطبيقات المثبّتة (Apps & Features)**. جميع النماذج السبعة مدمجة ولا يتطلب البرنامج إنترنت أو Python.

### 2. سطر الأوامر (CLI)
```bash
# تحويل كتاب أو وثيقة بنسق 1-إلى-1 + المحرك الهجين + ضغط الصور + PDF قابل للبحث
sirag-ocr book.pdf -o out/ --workers 4 --hybrid-digital --preserve-layout --compress-images --force-searchable-pdf

# إزالة التشكيل لنص صافي للبحث
sirag-ocr book.pdf -o out/ --diacritics strip --preserve-layout

# تحديد نطاق أوراق (يبدأ من الورقة 1 شاملةً الغلاف)
sirag-ocr book.pdf -o out/ --pages 1-25 --preserve-layout

# قراءة سطور نصية من صور
sirag-ocr line.png
```

### 3. استخدام مكتبة Python (`sirag_ocr`)
```python
from sirag_ocr import SiragOCR
from sirag_ocr.book import convert

ocr = SiragOCR.from_hub()  # loads v2.onnx by default
print(ocr.read("line.png"))

res = convert(
    "book.pdf",
    "out_book/",
    workers=4,
    hybrid_digital=True,
    preserve_layout=True,
    compress_images=True,
    force_searchable_pdf=True,
)
print(res.docx, res.searchable_pdf)
```

### 4. التثبيت من المصدر (Python 3.10+)
```bash
git clone https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR.git
cd SIRAG-Arabic-OCR
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install -e .
```

### 5. بناء مثبّت Windows محلياً
```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_sirag_ocr.ps1
```

---

## البنية والنماذج المدمجة | Architecture & Embedded Models

جميع النماذج السبعة تعمل محلياً على المعالج (`CPU ONNX Runtime` — بدون PyTorch وبدون API خارجي):

| النموذج | الدور | الحجم |
| :--- | :--- | ---: |
| `models/v2.onnx` | **القارئ العربي الرئيسي `v2` (FP16 weights — تشكيل + ثنائي اللغة)** | 23.1 MB |
| `models/v2-int8.onnx` | القارئ العربي السريع `v2` (INT8 dynamic quantization) | 13.8 MB |
| `book/lines.onnx` | كاشف الأسطر النصية (PP-OCRv5 DBNet) | 4.6 MB |
| `book/layout.onnx` | كاشف التخطيط التراثي والأكاديمي (20 فئة) | 163.8 MB |
| `book/couplets.onnx` | منسّق أبيات الشعر (الشطرين) | 7.3 MB |
| `book/english.onnx` | القارئ المساعد للنصوص اللاتينية/الإنجليزية | 7.5 MB |
| `book/tables.onnx` | كاشف بنية الجداول (SLANet+) | 7.4 MB |

---

## الهوية البصرية | Brand Identity

تتبع جميع أصول الهوية (`assets/branding/`) الدليل البصري الرسمي لمنظومة **سِرَاج (SIRAG)**:
- Deep Banner Emerald `#062F28` · Deep Forest Green `#0B4D2C` · Warm Gold `#C08A14` · Light Gold `#E7B94B` · Ivory Cream `#F8F5E9` · Dark Support `#1E2A24`.

---

## الرخصة والإسناد | License & Attribution

مرخّص بموجب رخصة **[Apache-2.0](LICENSE)** مع الالتزام الكامل بإشعار الحقوق والإسناد القانوني للأسس مفتوحة المصدر في ملف **[NOTICE](NOTICE)**.
