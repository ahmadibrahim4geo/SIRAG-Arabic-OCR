<div align="center">

<img src="assets/branding/sirag-ocr-banner.svg" alt="SIRAG Arabic OCR v3.0 — Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine" width="100%" />

<br />

### SIRAG Arabic OCR v3.0 &nbsp;|&nbsp; سِرَاج للتعرف الضوئي العربي

**Offline Neural Arabic OCR & 1-to-1 Spatial Page Layout Engine for Scanned Books, Classical *Turath*, Scientific Equations, and Digital PDFs**  
**محرك عربي هجين يعمل أوفلاين 100% (8 نماذج ONNX مدمجة) لتحويل الكتب والوثائق الممسوحة والرقمية إلى Word و Excel و HTML و EPUB و Markdown و PDF قابل للبحث بنفس ترتيب ونسق الصفحات الأصلي (1-إلى-1)**

[![License](https://img.shields.io/badge/License-Apache_2.0-0B4D2C.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-3.0.0-C08A14.svg)](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v3.0.0)
[![Windows Installer](https://img.shields.io/badge/Download-Windows_Setup_v3.0.0-0B4D2C.svg)](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v3.0.0)
[![Project Page](https://img.shields.io/badge/Web_Portal-GitHub_Pages-062F28.svg)](https://ahmadibrahim4geo.github.io/SIRAG-Arabic-OCR/)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-SIRAG--Arabic--OCR-E7B94B.svg)](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR)
[![Offline ONNX](https://img.shields.io/badge/Models-8_Embedded_ONNX_(157.1_MB)-0B4D2C.svg)](#architecture--embedded-models)

**الروابط الرسمية | Official Links:**  
[🚀 تجربة حية في المتصفح (HF Space)](https://huggingface.co/spaces/ahmadibrahim4geo/SIRAG-Arabic-OCR) · [🌐 صفحة المشروع (Project Portal)](https://ahmadibrahim4geo.github.io/SIRAG-Arabic-OCR/) · [🤗 النموذج على Hugging Face](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR) · [⬇ تحميل مثبّت Windows v3.0.0](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v3.0.0) · [👤 معرض أعمال المطوّر (Ahmad Ibrahim)](https://ahmadibrahim4geo.github.io/AhmadIbrahim.Portfolio_Preview/)

</div>

---

## واجهة تطبيق سطح المكتب v3.0 | Desktop Application Preview

<p align="center">
  <img src="assets/branding/gui_main.png" alt="SIRAG Arabic OCR v3.0 Desktop GUI — Master-Detail Workspace" width="49%" />
  <img src="assets/branding/gui_properties.png" alt="SIRAG Arabic OCR v3.0 Settings & Hardware Auto-Detection" width="49%" />
</p>
<p align="center">
  <img src="packaging/splash.png" alt="SIRAG Arabic OCR v3.0 Arabic Splash Screen" width="49%" />
  <img src="assets/branding/gui_about.png" alt="SIRAG Arabic OCR v3.0 About Dialog" width="49%" />
</p>

---

## الجديد في الإصدار v3.0.0 | What's New in v3.0.0

- **حزمة النماذج العصبية المطوَّرة (8 نماذج ONNX مدمجة بحجم 157.1 MB فقط — تقليص 31% مع قفزة في الدقة):**
  - **القارئ العربي الجديد (`models/v2.onnx` — إصدار التدريب `v6-s4-aligned_soup_v6_plus-fp16w` بأبجدية 284 رمزاً) + `models/v2-int8.onnx`:**
    - على اختبار الكتب الحقيقي (192 سطراً مدققاً بصرياً آلياً): انخفض `Strict CER` من **`1.104%`** (`v1`) و**`0.800%`** (`v2.0`) إلى **`0.717%`**، وارتفع التطابق الحرفي الكامل للسطر (`Exact Match`) من **`64.58%`** إلى **`70.83%`** مع **`0.0%` DER**.
    - على مجموعة الضغط الصعبة `stress_holdout` (316 سطراً): انخفض `Strict CER` من **`5.549%`** إلى **`5.002%`** وارتفع `Exact Match` من **`45.25%`** إلى **`54.75%`**.
  - **نموذج ثامن جديد لتقطيع الجداول (`book/table_unet.onnx` — 3.65 MB):** يعزز دقة شبكات الجداول المعقدة ويدعم لحم الجداول الممتدة عبر عدة صفحات وتصديرها مباشرة إلى **Excel (`.xlsx`)**.
  - **ضغط وتحسين كاشف التخطيط (`book/layout.onnx`):** انخفض حجمه من `163.8 MB` إلى **`82.4 MB`** مع الحفاظ على دقة الـ 20 فئة التراثية والأكاديمية.
  - **المعادلات العلمية وتصحيح الكاميرا:** دعم 7 أنماط معادلات علمية ورياضية مع صلاحية **100% OMML** في Word و**100% MathML** في HTML/EPUB، بالإضافة إلى تصحيح منظور الكاميرا وانحناء كعب الكتب (`camera_perspective` + `camera_spine_dewarp`) وإصلاح ملفات Word-to-PDF.
- **تطوير جذري لواجهة سطح المكتب العربية (PySide6 RTL):**
  - **قائمة ملفات متعددة احترافية (بدون تمرير أفقي):** بطاقات ملفات نظيفة مع اختصار ذكي للأسماء الطويلة، وحالة حية لكل ملف، وخيار التبديل بين **«مخرجات لكل ملف»** أو **«دمج ككتاب واحد»**.
  - **ربط فوري بالملف المحدد (Master-Detail):** النقر على أي ملف في القائمة يعرض فوراً **ملفاته الناتجة** الخاصة به، و**المعاينة النصية** الخاصة به (مع بحث وتظليل وتكبير/تصغير الخط)، و**سجل العمليات الحيّ** الملوّن.
  - **نافذة «الإعدادات» مع كشف العتاد التلقائي:** يكتشف التطبيق المعالج وعدد أنويته والذاكرة المتاحة تلقائياً ليضبط الأداء على **«تلقائي (مُوصى به)»** بدون تخمين يدوي، مع حفظ دائم للإعدادات (`QSettings`) واختيار النموذج (`v2` / `v2-int8`) وتفعيل Excel و`TTA` وقفل المفاتيح المتداخلة تلقائياً.
  - **إصلاح وضع «صورة لنص سريع» ولصق الصور (`Ctrl+V`)** وإضافة نافذة **«عن البرنامج»** وشاشة بداية عربية 100% بالشعار الرسمي وتوقيع المطوّر.
- **مثبّت Windows v3.0.0 احترافي بتحديث نظيف تلقائي:**
  - يكتشف المثبّت [`SIRAG-Arabic-OCR-Setup-3.0.0.exe`](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v3.0.0) أي إصدار سابق على جهازك ويزيله تلقائياً من جذوره قبل تثبيت الإصدار الثالث النظيف.

---

## نتائج التقييم | Reproducible CPU Benchmarks

المصدر: `runs/v6_academic_eval.json` و[`BENCHMARKS.md`](BENCHMARKS.md) (تشغيل محلي على `ONNX Runtime CPU`):

| المقياس | `v1.onnx` | `v2.0` | **`v3.0.0` (`v6-s4`)** |
| :--- | ---: | ---: | ---: |
| **Strict CER — Real-book Holdout Test (192 lines)** | 1.104% | 0.800% | **0.717%** |
| **Exact Match — Real-book Holdout Test** | 58.33% | 64.58% | **70.83%** |
| **DER — Real-book Holdout Test** | 0.000% | 0.000% | **0.000%** |
| **Strict CER — Stress Holdout (316 lines)** | — | 5.549% | **5.002%** |
| **Exact Match — Stress Holdout** | — | 45.25% | **54.75%** |
| **Scientific Equations (7 types, OMML & MathML valid)** | — | — | **100%** |
| **Total Embedded ONNX Bundle Size** | 227.5 MB (7) | 227.5 MB (7) | **157.1 MB (8)** |

---

## التشغيل السريع | Quick Start

### 1. مثبّت Windows الرسمي v3.0.0 (أوفلاين 100% — تحديث تلقائي نظيف)
نزّل وشغّل [**`SIRAG-Arabic-OCR-Setup-3.0.0.exe`**](https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR/releases/tag/v3.0.0). جميع النماذج الثمانية مدمجة ولا يتطلب البرنامج إنترنت أو Python. في حال وجود إصدار قديم على جهازك، يُزيله المثبّت تلقائياً من جذوره ويثبّت v3.0.0.

### 2. سطر الأوامر (CLI)
```bash
# تحويل كتاب أو وثيقة بنسق 1-إلى-1 + المحرك الهجين + جداول Excel + PDF قابل للبحث
sirag-ocr book.pdf -o out/ --workers 4 --hybrid-digital --preserve-layout --compress-images --force-searchable-pdf --xlsx

# إزالة التشكيل لنص صافي للبحث
sirag-ocr book.pdf -o out/ --diacritics strip --preserve-layout

# تحديد نطاق أوراق (يبدأ من الورقة 1 شاملةً الغلاف)
sirag-ocr book.pdf -o out/ --pages 1-25 --preserve-layout
```

### 3. استخدام مكتبة Python (`sirag_ocr`)
```python
from sirag_ocr import SiragOCR
from sirag_ocr.book import convert

ocr = SiragOCR.from_hub()  # downloads/loads v3 bundle from Hugging Face Hub
print(ocr.read("line.png"))

res = convert(
    "book.pdf",
    "out_book/",
    workers=4,
    hybrid_digital=True,
    preserve_layout=True,
    compress_images=True,
    force_searchable_pdf=True,
    xlsx=True,
)
print(res.docx, res.searchable_pdf, res.xlsx)
```

### 4. التثبيت من المصدر (Python 3.10+) وبناء المثبّت محلياً
```bash
git clone https://github.com/ahmadibrahim4geo/SIRAG-Arabic-OCR.git
cd SIRAG-Arabic-OCR
uv venv --python 3.12 .venv
.venv\Scripts\activate
uv pip install -e .
```
```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_sirag_ocr.ps1
```

---

## البنية والنماذج المدمجة | Architecture & Embedded Models

جميع النماذج الثمانية منشورة على [**Hugging Face (`ahmadibrahim4geo/SIRAG-Arabic-OCR`)**](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR) وتعمل محلياً على المعالج (`ONNX Runtime CPU` أوفلاين 100%):

| النموذج | الدور | الحجم | SHA-256 (بادئة) |
| :--- | :--- | ---: | :--- |
| [`models/v2.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/models/v2.onnx) | **القارئ العربي الرئيسي `v3` (`v6-s4` FP16 — 284 رمزاً)** | 23.18 MB | `29A11D6C72D38E9A` |
| [`models/v2-int8.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/models/v2-int8.onnx) | القارئ العربي السريع الخفيف (INT8 dynamic quantization) | 13.78 MB | `6CFB69BC90B186F5` |
| [`book/layout.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/layout.onnx) | كاشف التخطيط التراثي والأكاديمي (20 فئة — محسن بنصف الحجم) | 82.41 MB | `301EB7E466735C71` |
| [`book/table_unet.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/table_unet.onnx) | **نموذج جديد لتقطيع شبكة الجداول المعقدة (Table U-Net)** | 3.65 MB | `B8773DA092144C9D` |
| [`book/tables.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/tables.onnx) | كاشف بنية الجداول ودمج الخلايا (SLANet+) | 7.40 MB | — |
| [`book/lines.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/lines.onnx) | كاشف الأسطر النصية (PP-OCRv5 DBNet) | 4.60 MB | — |
| [`book/english.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/english.onnx) | القارئ المساعد للنصوص اللاتينية والإنجليزية | 7.49 MB | — |
| [`book/couplets.onnx`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/book/couplets.onnx) | منسّق أبيات الشعر العربي (الشطرين) | 7.30 MB | — |
| [`pytorch/v2.safetensors`](https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR/blob/main/pytorch/v2.safetensors) | أوزان PyTorch الكاملة FP32 للباحثين وإعادة التدريب | 45.04 MB | `524A5C797085031C` |

---

## المطوّر والرخصة | Developer & License

- **المطوّر:** **أحمد إبراهيم (Ahmad Ibrahim)** — منظومة **سِرَاج العلمية (SIRAG Scientific Ecosystem)**
- **معرض الأعمال (Portfolio):** https://ahmadibrahim4geo.github.io/AhmadIbrahim.Portfolio_Preview/
- **GitHub:** https://github.com/ahmadibrahim4geo
- **صفحة المشروع (Web Portal):** https://ahmadibrahim4geo.github.io/SIRAG-Arabic-OCR/
- **Hugging Face Model Hub:** https://huggingface.co/ahmadibrahim4geo/SIRAG-Arabic-OCR
- **الرخصة:** مرخّص بموجب **[Apache-2.0](LICENSE)** مع الالتزام الكامل بإشعار الحقوق والإسناد القانوني في **[NOTICE](NOTICE)**.
