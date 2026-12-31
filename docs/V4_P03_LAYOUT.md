# تقرير P03 — كاشف الأسطر والتخطيط المعقد (دورة V4)

**التاريخ:** 2026-12-30  
**المرجع:** `SIRAG_ARABIC_OCR_MASTER_DEVELOPMENT_PLAN_V4_AR.md` — P03 (A23–A28)  
**حالة البوابة:** **لم تُجتز** — أُنجز A28 (schema v2) ونصف A24 الاصطناعي (3,600 صفحة/180 وثيقة اصطناعية بـ10 أنماط، تقسيم document-level، مدقّقة `all_ok=true`) وقياس فجوة A26 على الاصطناعي فقط مع A23/A25/A27 (خط أساس)؛ لكن A24 يتطلب أيضًا 500–1,000 صفحة حقيقية موسومة بشريًا من ≥30 وثيقة (0 محليًا)، والقياس الحالي على مولّد إجرائي واحد بخطوط عربية منفصلة غير مشكّلة (Pillow بلا libraqm) فهو **ليس** اجتيازًا للبوابة ولا بديلًا عن مراجعة بشرية/وثائق حقيقية.  
**الأوزان المنشورة:** لم تُعدَّل `build_models/book/layout.onnx` (SHA-256 `5ce841cb...b399e`) ولا `build_models/book/lines.onnx` ولا `build_models/models/v2*.onnx`؛ لم يُجرَ تدريب layout أو نشر أو commit/push.

---

## 1) ملخص حالة البنود

| البند | الحالة | الدليل/الملاحظة |
|---|---|---|
| A23 تدقيق `train/layout.py` و`layout_detector.py` و`synth_turath_pages.py` + mapping ثابت + علاقات | **منفّذ جزئيًا** | `src/sirag_ocr/book/layout_schema.py` (20 فئة → مجموعات ثابتة + علاقات)، `data/synth_turath_pages.py` (polygon/reading_order/relations)، `runs/v4/p03/p03_selfcheck.json`، `tests/test_layout_schema_v4.py`؛ لا فئات جديدة ولا إعادة ترتيب؛ التدريب لا يستخدم العلاقات (كاشف boxes) |
| A24 بيانات 3,000–5,000 صفحة اصطناعية + 500–1,000 حقيقية موسومة من ≥30 وثيقة | **جزئي (اصطناعي فقط)** | `data/v4_layout/`: 3,600 صفحة/180 وثيقة اصطناعية، 10 أنماط (منها academic/map/index/form/landscape)، تقسيم 2,800/400/400 على مستوى الوثيقة (140/20/20 وثيقة، تقاطع 0)، polygons/reading order/relations (`reading_order` 21,642 + `figure_caption` 1,628 + `footnote_reference` 2,412)، مدقّق `runs/v4/p03/a24_layout_validation.json` (`all_ok=true`، 0 أخطاء)؛ **ناقص:** 0 صفحة حقيقية موسومة بشريًا من ≥30 وثيقة، والخط العربي منفصل غير مشكّل (fallback بلا libraqm) |
| A25 إصلاح التداخل + اتجاه الصفحة قبل inference + إحداثيات مستقلة عن DPI/الدوران + تكبير/tiling + dedup + منع الحركات المفردة + الثقة/الاستدعاء | **جزئي** | `book/analyze.py`: `_dedupe_box_indices` (أولوية digital + IoU/احتواء)، `_drop_diacritic_only_detections`، `_auto_orient` (فحص 90/270 قبل layout/OCR الكامل) واختباراتها؛ zoom للصور الصغيرة في `TextLineDetector`؛ **لا tiling كامل للصفحة** ولا قياس recall/ثقة على layout موسوم |
| A26 تدريب layout تكميلي اختياري | **قياس الفجوة تم على الاصطناعي؛ التدريب لم يُنفَّذ (اختياري)** | `runs/v4/p03/eval_layout_gap_a26.py` → `a26_gap_report.{json,md}` على `val`/`test` (400/400 صفحة): mAP@0.5 0.6957/0.6889، micro P/R/F1 0.6024/0.6482/0.6244 و0.6027/0.6484/0.6247، split GT 194/182، merge pred 44/32، ترتيب قراءة هندسي 0.9927/0.9917، 337.7/336.4 ms/صفحة؛ **ليس بوابة P03** لغياب بيانات حقيقية موسومة؛ لم يُدرَّب شيء |
| A27 مقارنة كاشف الأسطر مع مرشح خفيف | **خط أساس فقط** | `runs/v4/p03/line_detector_baseline.json` قياس split/merge على صور سطر مفرد للكاشف الحالي `lines.onnx`؛ لا مرشح خفيف مثبّت/مدقّق ولا مقارنة صفحات كاملة |
| A28 نموذج بيانات وسطي schema جديد + ترحيل + إعادة تصدير دون OCR ثانٍ | **منفّذ ومُختبر** | `book/page.py` (`SCHEMA_VERSION=2`, `SUPPORTED_SCHEMA_VERSIONS=(1,2)`)، `book/convert.py` (`MANIFEST_SCHEMA_VERSION=1`)، `book/analyze.py` (sources/confidences/origin)، `tests/test_page_schema_v2.py` 11 اختبارات |
| بوابة P03 | **لم تُجتز** | لا mAP/precision/recall لكل فئة، لا split/merge ودقة ترتيب قراءة على مجموعة موسومة، لا إثبات عدم انهيار على وثائق حقيقية متعددة الأعمدة/أفقية |

---

## 2) A23 — تدقيق النموذج والفئات والعلاقات

### 2.1 تدقيق النموذج القائم (بدون تعديل)

`runs/v4/p03/p03_selfcheck.json` (مُولَّد بـ`runs/v4/p03/p03_selfcheck.py`):

- `build_models/book/layout.onnx`: 171,773,250 بايت، SHA-256 `5ce841cb310364d095f77e3093f5c105f87ee31292b3699cc8827713740b399e`.
- المدخل `[1, 3, 640, 640]`، المخرجات `[1, 300, 20]` (logits) و`[1, 300, 4]` (boxes)، `input_size=640`.
- بيانات `labels` في ONNX تساوي `TURATH_LAYOUT_LABELS` بالترتيب نفسه: 17 فئة Heron أساسية (`caption, footnote, formula, list_item, page_footer, page_header, picture, section_header, table, text, title, document_index, code, checkbox_selected, checkbox_unselected, form, key_value_region`) + 3 فئات تراثية (`matn, sharh, marginalia`) = 20 فئة.
- `train/layout.py`: `INPUT_SIZE = 640`، `CocoLayoutDataset` يقرأ bbox/class فقط من COCO (يتجاهل polygon/relations بأمان لأنه كاشف boxes)، يوسّع رأس التصنيف 17→20 وينسخ صفوف الفئات القديمة ويعطي الفئات الجديدة bias ابتدائي `-4.595`، يدعم `--batch-size` (افتراضي 2)، `--grad-accum` (8)، `--freeze-backbone-epochs` (2)، ويصدّر FP32 ONNX مع metadata. **لم يُشغَّل** التدريب ولا اختبار تحميل أوزان Heron من Hugging Face (غير متحقق محليًا) ولا توجد اختبارات وحدة لتوسيع الرأس.

### 2.2 التصنيف الثابت والعلاقات (`book/layout_schema.py`)

- `LAYOUT_SCHEMA_VERSION = 1`؛ لا تغيير في أسماء/ترتيب فئات الكاشف أو فهارسها (0..19)؛ COCO categories بمعرّفات 1..20 تحمل `name`, `group`, `model_index`.
- mapping ثابت يغطي 20 فئة → 13 مجموعة مطلوبة في الخطة (`title, text, list, footnote, header, footer, picture, table, equation, caption, matn, sharh, marginalia`) + مجموعتان مساعدتان (`form`, `other`):
  - `title` + `section_header` → `title`؛ `formula` → `equation`؛ `page_header` → `header`؛ `page_footer` → `footer`؛ `list_item` → `list`؛ `checkbox_selected/checkbox_unselected/form/key_value_region` → `form`؛ `document_index/code` → `other`.
- مخطط علاقات منفصل عن الفئات: `reading_order`، `figure_caption` (picture/table → caption)، `footnote_reference` (footnote → كتلة نصية/جدول مسموح)، مع رفض المفاتيح غير المعروفة، الأطراف المجهولة، الروابط الذاتية، التكرار، والدورات في `reading_order` لكل `image_id`.
- `polygon_from_box`/`validate_polygon` لمتعدد النقاط (≥3 نقاط رقمية `[x,y]`).

### 2.3 تحديث مولّد الصفحات (`data/synth_turath_pages.py`)

- كل annotation يحمل الآن: `polygon` رباعي النقاط، `element_id` ثابت (`p<image>:a<ann>`)، `reading_order` (رتبة 1..n)، مع الحقول القديمة `bbox`, `area`, `iscrowd`, `category_id`.
- categories تحمل `group` و`model_index`؛ المستوى الأعلى يحتوي `relations` وقاعدة/اتفاقيات موثقة:
  - ترتيب القراءة: `page_header` → العمود الرئيسي (matn/sharh/نص/عناوين/جداول/رسوم/تسميات) من أعلى لأسفل مع كسر التعادل يمينًا لليسار → `marginalia` → `footnote` → `page_footer`.
  - `figure_caption`: التسمية تُربط بأقرب picture/table متداخل أفقيًا ضمن ≤4 ارتفاعات تسمية.
  - `footnote_reference`: الحاشية تُربط بأقرب كتلة نص رئيسية فوقها (اتفاقية اصطناعية موثقة لعدم وجود علامة مرجع مطبوعة في المولّد).
- تُتحقق كل العلاقات بـ`validate_layout_relations` قبل كتابة `annotations.json`.
- **قيد بيئة وحلّه:** Pillow 13.0.0 في `.venv-train` و`.venv-build` بُني بدون libraqm؛ `ImageDraw.textbbox(direction="rtl")` يرفع `KeyError: 'setting text direction, language or font features is not supported without libraqm'`. أُضيف في `data/synth_turath_pages.py` مسار بديل `RasterFont` يلفّ `AmiriFont`/`layout_text` من `runs/v4/p04/bench_pdf.py` ويرسم العربية **بأشكال حروف منفصلة** (advance يدوي وترتيب بصري UAX#9-شبيه). المولّد يعمل الآن محليًا، لكن التايبوغرافيا ليست عربية مشكّلة/متّصلة واقعية وهذا قيد مُعلن. اختبار العلاقات في `tests/test_layout_schema_v4.py` يختبر منطق الترتيب/الروابط مباشرة، وإخفاقات `test_data_pipeline.py` الأربعة (Pillow بلا libraqm في `data/synth_lines.py`) تبقى pre-existing منفصلة عن مولّد layout.

---

## 3) A24 — البيانات: النصف الاصطناعي منجز؛ النصف الحقيقي غير محقق

- **المطلوب:** 3,000–5,000 صفحة اصطناعية متعددة الأنماط + 500–1,000 صفحة حقيقية موسومة من ≥30 وثيقة، مع polygons/boxes وreading order edges وروابط figure-caption/footnote-reference، وقوالب أكاديمية/خرائط/فهارس/استمارات.

### 3.1 المجموعة الاصطناعية المولّدة `data/v4_layout/`

- **الأداة:** `data/synth_turath_pages.py` (10 أنماط: `matn_sharh`, `matn_sharh_marginalia`, `modern_prose`, `poetry_turath`, `table_figure`, `academic_two_column`, `map_landscape`, `index_page`, `form_page`, `landscape_tables`) + `train/build_v4_layout_pages.py` (seed `20261230`، 20 صفحة/وثيقة، 6 وثائق/نمط/تقسيم: 14/2/2 وثيقة train/val/test لكل نمط = 140/20/20 وثيقة).
- **النطاق:** 3,600 صفحة إجمالًا (2,800 train / 400 val / 400 test)، 180 وثيقة اصطناعية، فصل **document-level** (تقاطع documents بين التقسيمات = 0 في `a24_layout_validation.json`)، صفحات أفقية 560/80/80.
- **الوسوم:** `annotations.json` لكل تقسيم COCO مع polygons رباعية، `reading_order` (1..n) و`relations` مُتحقَّق منها بـ`validate_layout_relations`: إجمالي 25,682 علاقة (train 19,950 / val 2,885 / test 2,847): `reading_order` 21,642، `figure_caption` 1,628، `footnote_reference` 2,412. الحقيقة الأرضية دقيقة بالإنشاء (بُنية المولّد) وليست بشرية.
- **الفئات:** 14 فئة ظاهرة في المجموعة من فئات الكاشف الـ20 (`page_header, page_footer, section_header, text, picture, caption, footnote, form, title, document_index, table, matn, sharh, marginalia`).
- **التدقيق (`runs/v4/p03/validate_v4_layout.py` → `a24_layout_validation.json` + `a24_layout_contact.jpg`):** `all_ok=true`، 0 أخطاء في train/val/test (تحقق من وجود الصور، تطابق polygon/bbox، العلاقات، `reading_order`، حدود الصفحة، الفصل بين الوثائق)، `manifest_sha256=95f9bd7e...eeda3`. حجم الصور 663.0/89.9/91.3 MB.
- **الحدود المُعلنة:** (1) اصطناعي بالكامل من مولّد إجرائي واحد (لا domain shift حقيقي)؛ (2) العربية بأشكال حروف منفصلة غير مشكّلة (Pillow بلا libraqm) — بنية التخطيط دقيقة لكن التايبوغرافيا ليست واقعية؛ (3) العلاقات اتفاقيات مولّد (الحاشية لأقرب كتلة نص سابقة، التسمية لأقرب شكل/جدول متداخل أفقيًا) وليست مراجعة بشرية؛ (4) **0 صفحة حقيقية موسومة من ≥30 وثيقة**.

### 3.2 ما ينقص A24

- **500–1,000 صفحة حقيقية موسومة بشريًا من ≥30 وثيقة** (0 محليًا)؛ R-001 غائب (انظر `docs/V4_P00_BASELINE.md` و`docs/V4_OWNER_REQUESTS_AR.md`) ولا تُستخدم بيانات ذات حقوق غير واضحة للتوسيع دون إذن.

---

## 4) A25 — التداخل والاتجاه والحركات المفردة (جزئي)

### المُنفَّذ والمُختبر

- **dedup هندسي بمعرفة المصدر** (`book/analyze.py::_dedupe_box_indices`):
  - عند تداخل digital/OCR: يفوز الصندوق الرقمي إذا `IoU ≥ 0.35` أو احتواء مركز؛
  - داخل المصدر نفسه: تكرار إذا `IoU ≥ 0.75` أو احتواء متبادل للمركزين؛
  - يُطبَّق على صناديق digital، صناديق OCR، و`detect()` مع الحفاظ على الترتيب الأصلي وإعادة تعيين `marks`/`english`/`sources`/`confidences`.
- **منع الحركات المفردة** (`_is_diacritic_only_text` / `_drop_diacritic_only_detections`): يُزيل أي سطر OCR/رقمي نصه فقط مسافات + حركات عربية (بعد `strip_diacritics` يصبح فارغًا) مع إعادة تعيين الفهارس والمصادر والثقة والعلامات؛ مُطبَّق في مسارات hybrid/OCR/table.
- **اتجاه الصفحة** (`_auto_orient`): يكتشف الصفحات الجانبية (صندوق عمودي طويل، وسيط نسبة العرض/الارتفاع <0.85، أو ≤2 صناديق مع حبر كافٍ)، يجرب 90°/270° بكاشف الأسطر + probe OCR محدود، ويختار الأفضل قبل تشغيل layout/OCR الكامل على الصفحة المدوّرة؛ تُسجَّل `Page.rotation` وتُدوَّر الصورة والقصاصات. الاختبارات تؤكد تحويل 300×600 → 600×300 مع `rotation=90` ووصول الصفحة المدوّرة إلى layout detector، واسترجاع 270 أيضًا.
- **إحداثيات مستقلة عن DPI/الدوران:** `Source` يحفظ `width_pt/height_pt/rotation/crop_box/scale` لكل صفحة من PDF، وتحويلات `px↔pt↔twip/EMU` في `book/geometry.py` و`Source.px_box_to_pt` (اختبارات P05 `test_source_geometry_v4.py`)، دون افتراض A4 ثابت. تكبير الصور الصغيرة في `TextLineDetector.detect` (`SMALL`/`MAX_ZOOM`) و`line_crop` يحافظ على الخطوط الرفيعة.
- **الاختبارات:** `tests/test_layout_schema_v4.py` (9 اختبارات: التصنيف، polygon، العلاقات/الدورات، dedup بالأولوية، فلتر الحركات، detect/hybrid، علاقات القراءة الاصطناعية، دوران 90/270 قبل layout) + `tests/test_page_schema_v2.py` (11) ضمن 92 اختبارًا مستهدفًا ناجحًا (`runs/v4/p03/pytest_p03_targeted.log`).

### الفجوات المعلنة

- لا يوجد مصنّف اتجاه خفيف يعمل **قبل** أي inference؛ `_auto_orient` نفسه يشغّل كاشف الأسطر وقد يشغّل حتى probe OCR لجلستين (90/270). المسار الرقمي الهجين (`hybrid_digital`) لا يمر بـ`_auto_orient` (يعتمد على تدوير PDF المُصيَّر وبيانات المصدر).
- **لا tiling كامل للصفحة** لاكتشاف الخطوط الدقيقة/الحواشي/التشكيل؛ الموجود zoom للصور الصغيرة و`line_crop` لكل سطر.
- لا قياس recall/precision أو معايرة ثقة لكاشف الأسطر/التخطيط على صفحات موسومة؛ قياس A27 أدناه على صور سطر مفرد فقط وليس صفحات كاملة.

---

## 5) A26 — قياس فجوة الكشف على الاصطناعي (والتدريب لم يُنفَّذ؛ اختياري)

- `train/layout.py` جاهز هيكليًا: Heron 20 فئة، مدخل 640، microbatch 2، grad-accum 8، freeze backbone أول 2 epochs، تصدير FP32 ONNX مع metadata.
- لم يُشغَّل لأن الخطة تشترطه «بعد قياس فجوة الكشف» على بيانات layout موسومة، والقياس المتاح اصطناعي فقط؛ الفجوة الحقيقية غير مقيسة لغياب 500–1,000 صفحة حقيقية موسومة (A24). **قياس الفجوة تم على `data/v4_layout/{val,test}` بـ`runs/v4/p03/eval_layout_gap_a26.py` (انظر §9.1)؛ التدريب التكميلي لم يُنفَّذ.**
- لم تُختبر إعادة تصدير ONNX ولا توسيع رأس Heron محليًا؛ لا أدعاء بذلك.

### 9.1 نتائج قياس الفجوة A26 (`a26_gap_report.json/.md`)

- **النموذج:** `build_models/book/layout.onnx` غير المعدّل (SHA-256 `5ce841cb…b399e`، 171,773,250 بايت، 20 فئة، إدخال 640px، CPU)، عتبة ثقة 0.3، على `data/v4_layout` الاصطناعي فقط (400 val + 400 test صفحة، 10 أنماط، تقسيم document-level).
- **المنهج:** مطابقة مثلى (Hungarian) بين التوقعات والحقيقة عند IoU≥0.5؛ AP@0.5 بنمط VOC على الفئات الحاضرة؛ split = صناديق GT مغطاة بتوقع واحد أكبر (IoU≥0.5 دون مطابقة 1:1)؛ merge = توقعات تغطي عدة GT؛ ترتيب القراءة = خط أساس هندسي (بلا رأس تدريب) على الصناديق المطابقة؛ الفئات الغائبة عن الحقيقة (5 فئات في val و6 في test) مستبعدة من mAP.

| التقسيم | صفحات | mAP@0.5 | precision | recall | F1 | split GT | merge pred | GT مغطاة بلا مطابقة | دقة أزواج الترتيب | Kendall τ | صفحات بترتيب مطابق | ms/صفحة (mean / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `val` | 400 | 0.6957 | 0.6024 | 0.6482 | 0.6244 | 194 (6.86%) | 44 (1.45%) | 900 (31.82%) | 0.9927 | 0.9885 | 374/398 (0.9397) | 337.7 / 377.2 |
| `test` | 400 | 0.6889 | 0.6027 | 0.6484 | 0.6247 | 182 (6.51%) | 32 (1.06%) | 912 (32.62%) | 0.9917 | 0.9879 | 373/396 (0.9419) | 336.4 / 378.2 |

**فئات ضعيفة/فاشلة على الاصطناعي (test):** `page_footer` 0/400 TP و400 FP (كلها تُصنَّف خطأً)، `title` 0/120 و`document_index` 0/280 (استدعاء 0)، `section_header` استدعاء 1.000 لكن دقة 0.453 (193 FP)، `text` P 0.500 / R 0.735، `form` R 0.700. **قوية:** `page_header` 0.992/1.000، `picture` 0.914/1.000، `table` 1.000/0.950، `caption` 0.904/0.915، `footnote` 0.779/0.985، `matn/sharh/marginalia` استدعاء 1.0 مع دقة 0.65–0.70.

**حسب النمط (test):** الأضعف `index_page` (F1 0.198؛ 44 split GT، 506 توقعًا) و`form_page` (0.639، 60 split)؛ `academic_two_column` 0.638 (13 split GT / 32 merge pred)؛ `landscape_tables` 0.616 (40 split GT — معظم الجداول/الخلايا تنقسم)؛ `map_landscape` 0.633 (7 split)؛ `poetry_turath` 0.698؛ `modern_prose` 0.747؛ `matn_sharh` 0.787؛ `matn_sharh_marginalia` 0.818؛ `table_figure` 0.855.

- **التفسير:** الفجوة كبيرة على الاصطناعي (F1 ≈ 0.62، نحو ثلث GT مغطى بتوقعات غير مطابقة 1:1، وفئات كاملة باستدعاء 0)، وهذا يبرر تدريبًا تكميليًا **لكن** القياس على مولّد إجرائي واحد بخطوط منفصلة غير مشكّلة؛ لا يمكن تعميمه على وثائق حقيقية ولا اعتماده لبدء تدريب يحسّن أرقامًا اصطناعية فقط. التدريب التكميلي يبقى مؤجلًا حتى تتوفر بيانات حقيقية موسومة.

---

## 6) A27 — خط أساس كاشف الأسطر الحالي (مقارنة المرشح غير منفّذة)

تشغيل `runs/v4/p03/audit_line_detector.py` → `runs/v4/p03/line_detector_baseline.json` على صور سطر مفرد (حقيقة أرضية = سطر واحد لكل صورة) لـ`build_models/book/lines.onnx` (metadata: `PaddlePaddle/PP-OCRv5_mobile_det_onnx`, Apache-2.0):

| المجموعة | صور | صندوق واحد | بلا صندوق | >1 صندوق (تجزئة/زائد) | متوسط صناديق | متوسط ms |
|---|---:|---:|---:|---:|---:|---:|
| `synth_val` | 538 | 501 (93.12%) | 1 (0.19%) | 36 (6.69%) | 1.1245 | 15.87 |
| `polish_val` | 348 | 341 (97.99%) | 0 | 7 (2.01%) | 1.0374 | 15.24 |

- توزيع `synth_val`: `{0:1, 1:501, 2:19, 3:10, 4:2, 5:4, 8:1}`؛ `polish_val`: `{1:341, 2:5, 5:2}`.
- **حدود:** هذا ليس اختبار بوابة P03 ولا مقارنة مرشح؛ لا يقيس split/merge على صفحات كاملة متعددة الأعمدة ولا أخطاء التشكيل/دمج الكلمات، ولا يوجد نموذج خفيف مرشح مثبت/مدقق للمقارنة. لم يُنتقل إلى VLM.

---

## 7) A28 — نموذج الصفحة الوسيط schema v2 (منفّذ)

- **`book/page.py`:**
  - `SCHEMA_VERSION = 2`, `SUPPORTED_SCHEMA_VERSIONS = (1, 2)`؛ `from_dict` يقبل v1 (ترحيل حتمي: `Line.source="ocr"`, `raw_text=text`, الاتجاه يُستنتج من النص، `Asset.source="digital"` إذا `table_source=="pdf_vector"` وإلا `"ocr"`, `image_origin` مشتق) وv2 (يتحقق أن `elements` تطابق `build_elements()` بالضبط)؛ يرفض الإصدارات الأخرى/المفقودة/المنطقية برسالة `unsupported page schema_version ...` مع إرشاد لإعادة التوليد في مجلد جديد.
  - حقول `Line`: `raw_text`, `direction`, `source` (`ocr`/`digital`), `confidence`, `polygon`؛ حقول `Asset`: `origin`, `source`, `raw_text`.
  - `Page.build_elements()` يعيد كل عنصر مرة واحدة فقط بمعرّفات ثابتة `<page>:L%04d` / `<page>:A%04d`، بترتيب القراءة (الأصول المضمّنة قبل سطرها، وغير المرتبطة بعد الأسطر حسب الهندسة)، بمفاتيح إلزامية: `id, type, index, role, bbox, polygon, reading_order, direction, text, raw_text, source, confidence, image_origin, file, caption_ids, table_grid`.
  - `_validate_structure()` يرفض ترتيب قراءة غير صالح، أزواج/مداخل سيئة، اتجاه/مصدر/ثقة غير صالحة، polygon سيئ، إشارات captions مفقودة، ونوع `table_grid` خاطئ. لا إسقاط صامت لعنصر.
- **`book/convert.py`:** `MANIFEST_SCHEMA_VERSION = 1` منفصل عن schema الصفحة؛ تحميل صفحات v2 وإعادة التصدير (`build_outputs` مع `profile="reflow"` و`xlsx=True`) دون استدعاء OCR ثانٍ مُختبَر.
- **`book/analyze.py`:** `Detections.sources`/`confidences`، تمييز `digital`/`ocr` في `_hybrid_detection` و`_read` (مع استبدال الإنجليزية وتسجيل ثقتها)، وتمرير `raw_text`/`direction`/`source`/`confidence` إلى `Line` و`origin`/`source` إلى `Asset`.
- **الاختبارات (`tests/test_page_schema_v2.py` — 11 ناجحة):** v2 elements/IDs/captions/grid؛ ترحيل v1→v2 حتمي (سجل v1 أدنى + استنتاج `table_source`)؛ رفض missing/duplicate/edited/reordered elements؛ رفض مفاتيح/أنواع/ثقة/مصدر/polygon سيئة؛ انتشار المصدر/الثقة/الاتجاه من `build_page`؛ تحميل v2 وإعادة تصدير دون OCR مع بقاء manifest v1.

---

## 8) الاختبارات والسجلات

| التشغيل | النتيجة | السجل | ملاحظات |
|---|---:|---|---|
| مستهدف P03+P04/P05 | **92 passed** في 15.02s | `runs/v4/p03/pytest_p03_targeted.log` | `test_layout_schema_v4.py` (9), `test_page_schema_v2.py` (11), `test_v4_layout_corpus.py` (5 جديد), `test_table_export.py`, `test_table_grid.py`, `test_digital_tables.py`, `test_analyze_digital_tables.py`, `test_spatial_layout_v4.py`, `test_convert_v4_profiles_checkpoint.py`, `test_source_geometry_v4.py`, `test_hybrid_digital.py` |
| `tests/test_v4_layout_corpus.py` | **5 passed** في 10.64s | `runs/v4/p03/pytest_p03_layout_corpus.log` | فصل document-level، 10 أنماط داخل الحدود + fallback، تصغير/التفاف العناوين الطويلة، `build_page_annotations`، تشغيل مولّد صغير |
| `tests/test_turath_book_pipeline.py` | 10 failed / 161 passed في 55.22s | `runs/v4/p03/pytest_p03_pipeline.log` | كل الإخفاقات العشرة بيئية Windows سابقة: اسم ملف يحتوي `"`/`#` (Errno 22)، `resource` غير موجود في subprocess، صلاحية symlink WinError 1314 (×5)، pikepdf rename WinError 87، حارس hardlink/extensionless symlink |
| بقية `tests/` (باستثناء pipeline وeval_harness) | 4 failed / 605 passed / 5 skipped في 9.84s | `runs/v4/p03/pytest_p03_nonpipeline.log` | الإخفاقات الأربعة كلها `test_data_pipeline.py` بسبب Pillow بدون libraqm في `data/synth_lines.py` (مسار بديل المولّد الجديد خاص بـ`synth_turath_pages.py`) |
| `tests/test_eval_harness.py` | **36 passed** في 166.69s بعد تثبيت حزم `bench` | `runs/v4/p03/pytest_p03_eval_harness_after_deps.log` | أُزيل مانع collection السابق (`sacrebleu`/`Levenshtein`)؛ السجل القديم `pytest_p03_eval_harness.log` (collection error) محفوظ |

السجلات مكتوبة عبر PowerShell `Tee-Object` (UTF-16LE)؛ تُقرأ بـ`encoding="utf-16"`.

---

## 9) مخرجات P03 والبوابة

**المخرجات:**
- `src/sirag_ocr/book/layout_schema.py` (جديد)
- `src/sirag_ocr/book/page.py`, `convert.py`, `analyze.py` (تعديلات A28/A25)
- `data/synth_turath_pages.py` (polygon/reading order/relations + 10 أنماط + fallback `RasterFont`)
- `train/build_v4_layout_pages.py` (جديد) → `data/v4_layout/` (3,600 صفحة/180 وثيقة) + `runs/v4/p03/build_v4_layout.log`
- `runs/v4/p03/validate_v4_layout.py` + `a24_layout_validation.json` + `a24_layout_contact.jpg` + `validate_v4_layout.log`
- `runs/v4/p03/eval_layout_gap_a26.py` → `a26_gap_report.json/.md` + `a26_gap_{val,test}_per_page.jsonl` + `a26_gap_run.log`
- `data/synth_turath_pages.py` + `tests/test_layout_schema_v4.py` (9), `tests/test_page_schema_v2.py` (11), `tests/test_v4_layout_corpus.py` (5)
- `runs/v4/p03/p03_selfcheck.py` + `p03_selfcheck.json`
- `runs/v4/p03/audit_line_detector.py` + `line_detector_baseline.json`
- سجلات pytest أعلاه + 3 سجلات provenance لـ`data/v4_layout` في `DATA_PROVENANCE.jsonl`
- `docs/V4_P03_LAYOUT.md` (هذا التقرير)

**بوابة P03 — لم تُجتز؛ الناقص:**
1. قياس mAP/precision/recall لكل فئة على صفحات layout موسومة (حقيقية أو على الأقل مجموعة تحقق موسومة معتمدة).
2. قياس split/merge ودقة ترتيب القراءة.
3. إثبات عدم الانهيار عند وثائق متعددة الأعمدة أو صفحات أفقية على بيانات حقيقية موسومة.
4. مجموعتا A24 بالمقياس المطلوب (3,000–5,000 اصطناعي + 500–1,000 حقيقي من ≥30 وثيقة) ومراجعة بشرية وفصل document-level.
5. R-001 الأصلي/الذهب الإنساني؛ لا يُدّعى أي رقم بوابة غير مقيس.
