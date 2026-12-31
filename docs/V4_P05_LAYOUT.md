# تقرير P05 — المحرك الهجين وتخطيط صفحات Word (A37–A45)

**التاريخ:** 2026-12-29  
**النطاق:** الدورة V4 — P05 (A37–A45) على نفس المستودع، دون تعديل أوزان v2 المنشورة أو البيانات الأصلية.  
**المخرجات الرئيسية:** `src/sirag_ocr/book/{hybrid_digital,analyze,geometry,page,source,spatial_layout,convert}.py`، `src/sirag_ocr/{cli,gui}.py`، الاختبارات الجديدة `tests/test_hybrid_digital.py` و`tests/test_spatial_layout_v4.py` و`tests/test_source_geometry_v4.py` و`tests/test_convert_v4_profiles_checkpoint.py`، وأدلة P05 في `runs/v4/p05/`.

---

## 1) ملخص الحالة

| البند | الحالة | الدليل |
|---|---|---|
| A37/A38 الاستخراج الهجين على مستوى الكتلة/السطر، فحص صحة النص الرقمي، منع التكرار، ودمج digital+OCR | منجز ومختبر بوحدات وهمية لـ PDF | `tests/test_hybrid_digital.py` (8 نجحت) |
| A39 أبعاد الصفحة والتدوير وCropBox من PDF وتحويلات px↔pt↔twip/EMU | منجز ومختبر | `tests/test_source_geometry_v4.py` (2 نجحت) |
| A40 إسناد العناصر إلى bands/blocks | قائم جزئيًا (FullBand/عمودان/GlossaryBand)؛ لم يُتحقق مقابل R-001 | `spatial_fit_check.py` + الاختبارات |
| A41 ملاءمة مقيسة بدل ميزانية 635pt، تقليص مسجل، فشل صريح عند التعذر | منجز ومختبر + تصيير LibreOffice وWord حقيقي | `spatial_fit_report.json`، `geometry_render_report.json`، `word_render_report.json` |
| A42 RTL/المحاذاة/الجداول/النص المنطقي | منجز ومختبر | `test_table_direction_inferred_from_content_and_logical_text_kept` |
| A43 الحواشي/التذييلات/الترقيم المطبوع/الفهرس | جزئي: الحواشي تُثبَّت أسفل الصفحة في strict، الترقيم المطبوع في تذييل الاستشهاد، الفهرس في EPUB/HTML؛ لا ترقيم اصطناعي للغلاف. لا إعادة ترقيم تلقائية شاملة ولا تحقق مقابل R-001 | `spatial_layout.py`، `tests/test_turath_book_pipeline.py` (161 نجحت) |
| A44 ملفات تعريف صريحة strict/reflow/visual/tلقائي + CLI/GUI/API | منجز ومختبر | `tests/test_convert_v4_profiles_checkpoint.py` (8 نجحت) |
| A45 كتب 100 و520 صفحة، streaming، checkpoint/استئناف/إلغاء | منجز ومختبر (محلل بديل لعزل الذاكرة) | `long_book_report.json` |
| **بوابة P05** | **لم تُجتز بعد** | R-001 وصفحات 27 ديسمبر الذهبية والمجموعة المغلقة غير متوفرة محليًا (R-001) |

---

## 2) A37/A38 — المحرك الهجين

- `book/hybrid_digital.py`:
  - `extract_digital_page` يعيد `DigitalExtraction` مع عدّادات تشخيصية: صفحات ممسوحة تُتخطى، رفض كتلة/صفحة عند فساد العربية على مستوى الصفحة (`_PAGE_ARABIC_CORRUPT_REASONS`)، فحص صحة عبر `assess_pdf_block_health`، إزالة التكرار للشظايا المتطابقة المتداخلة، ودمج الشظايا بترتيب منطقي RTL/LTR صحيح.
  - إصلاح خطأ عدّ التشكيل (`len(_DIACRITIC_RE.findall(...))` بدل `sum`)، وتجاهل التشكيل المكدّس.
  - `extract_digital_lines` صار غلافًا متوافقًا حول `extract_digital_page`.
- `book/analyze.py`:
  - `_hybrid_detection`: إبقاء الكتل الرقمية المقبولة، إسقاط صناديق الكاشف المتداخلة معها (IoU≥0.35 أو احتواء المركز)، إضافة الكتل الرقمية المرفوضة، ثم OCR فقط لما تبقّى؛ تمرير `frozen=set(range(n_digital))` إلى `_table_readings` حتى لا تُقرأ جداول الكتل الرقمية بالـOCR.
  - `analyze_page` يستدعي `extract_digital_page` ثم `_hybrid_detection`، و`clean OCR text` للناتج البصري.
- سياسة الطبقات: في Word الصارم تُحفظ الصور/الأشكال كـ PNG مقصوصة دون إدخال OCR داخلها؛ searchable PDF ملف منفصل يُبنى من أسطر الصفحة المحلَّلة (`searchable_pdf.py`) وليس من إعادة OCR للصور المحفوظة.
- الاختبارات: `tests/test_hybrid_digital.py` غطّت رفض الصفحة الفاسدة، اختلاف الكتل (كتلة سليمة + كتلة فاسدة)، الصفحة النظيفة، دمج كتلة رقمية + كتلة OCR مع استدعاء OCR واحد فقط، والتشكيل المكدّس — **8 نجحت**.

## 3) A39 — هندسة المصدر

- `book/source.py` يلتقط لكل صفحة PDF: `width_pt`، `height_pt`، `rotation`، `crop_box` من واجهة pdfium المعروضة (`get_size/get_rotation/get_cropbox`).
- `book/page.py`: `Source` يتحقق من القيم ويحفظها في `to_dict` (متوافق خلفيًا؛ الحقول تظهر فقط عند تعبئتها) مع دوال تحويل px↔pt↔twip↔EMU.
- `book/geometry.py`: وحدات التحويل المركزية.
- الاختبارات: `tests/test_source_geometry_v4.py` (PDF حقيقي مُدوَّر + تحقق/توافق الشكل القديم) — **2 نجحت**؛ تحديث توقّع قاموس `Source` في `test_turath_book_pipeline.py`.

## 4) A41/A42 — الملاءمة المقيسة والاتجاه

- `book/spatial_layout.py`:
  - إزالة الاعتماد على `BUDGET_H_PT = 635`؛ `_fit_page_style` يقيس ارتفاع النص العربي/اللاتيني الفعلي ويجرّب درجات تقليص مسجّلة (`MIN_LAYOUT_SCALE=0.72`، خطوة 0.02) ويوقف عند أول ملاءمة؛ عند التعذر يُرفع `LayoutOverflowError` في `strict_fit=True` أو يُسجَّل `status="overflow"` و`overflow_pt` في `book.layout.json` للوضع البصري.
  - لكل صفحة هندسة من المصدر (`page_width_pt/page_height_pt/rotation/crop_box`)؛ الصفحات مختلفة الهندسة تُخرج أقسام Word منفصلة عبر `<w:sectPr>` لكل صفحة (دون `<w:br>`)، وتُعرض أبعاد الصفحة في تقرير الملاءمة.
  - الجداول: `w:bidiVisual` يُستنتج من محتوى الجدول (جداول لاتينية بلا `bidiVisual`، عربية مع `bidiVisual`) والنص المنطقي محفوظ حرفيًا (أرقام مثل `0.43–0.45` و`EPSG:32636`).
  - جداول القاموس `_glossary_plan` تقيس الصفوف وتلتزم بالارتفاع المتاح.
- أدلة القياس:
  - `runs/v4/p05/spatial_fit_report.json`: صفحة كثيفة تلائم وتُصيَّر PDF من صفحة واحدة؛ صفحة أكبر تُقلَّص؛ صفحة مستحيلة → `strict_fit_raised: true` مع رسالة صريحة؛ اختبار الجداول والاتجاه والنص المنطقي ناجح.
  - `runs/v4/p05/geometry_render_report.json`: landscape (841.89×595.28)، mixed (3 صفحات: 595.28×841.89 → 841.89×595.28 → 595.28×841.89)، custom (500×700) بعد تصيير LibreOffice (تدوير تقريب renderer بحدود 0.1pt).

## 5) A43 — الحواشي/العناوين/الترقيم/الفهرس

- الحواشي تُبنى كتلًا من نوع `note` في نهاية الصفحة داخل `FullBand` (ثابتة على الصفحة في strict)، والمتن/الشرح/الحواشي الجانبية/الشعر/الجداول/الأشكال لها أنواع كتل مستقلة.
- الترقيم المطبوع (`printed_page`) يُستعمل في تذييل الاستشهاد فقط ولا يُولَّد رقم اصطناعي للغلاف/الصفحات غير المرقمة (`_format_cite_label`).
- الفهرس (`toc.py`) يُستخدم في EPUB/HTML؛ Word الصارم لا يضيف حقل فهرس تلقائيًا.
- **فجوة صريحة:** لا إعادة ترقيم تلقائية شاملة للحواشي/الجداول/الأشكال، ولا تحقق مقابل صفحات R-001 الذهبية لقياس مطابقة الحواشي والعناوين.

## 6) A44 — توحيد GUI/CLI/API وملفات التصميم

- `convert.py`:
  - `LAYOUT_PROFILES = ("strict", "reflow", "visual")` و`resolve_layout_profile(...)` يحدد السلوك:
    - `strict`: `page_breaks=True, preserve_layout=True, compress_images=False (إلا إذا طُلب صراحة), hybrid_digital=True, strict_fit=True`.
    - `visual`: تخطيط/هجين، لا فشل عند التجاوز، تسجيل التجاوز في `book.layout.json`.
    - `reflow`: تدفق كلاسيكي (`page_breaks=True, preserve_layout=False`).
    - `legacy`/`None`: السلوك القديم دون تغيير.
  - تحقق من صحة `profile` في `convert()` و`build_outputs()` (قيمة غير معروفة → `ValueError`).
  - `book.layout.json` يُكتب عند `preserve_layout` ويُدرج في `manifest.json`.
- `cli.py`: خيار `--profile {strict,reflow,visual}` (سابقًا) وخيار جديد `--checkpoint-dir`، ومعالجة Ctrl+C بإرجاع 130 دون نشر.
- `gui.py`: `PropertiesDialog` يحتوي `SegmentedControl` لاختيار ملف التخطيط (تلقائي/صارم 1:1/بصري/تدفق)، يُحدِّث `EngineOptions.profile` والملخص، ويُمرَّر إلى `convert`؛ الحفظ في `RunConfig`.
- الاختبارات: `tests/test_convert_v4_profiles_checkpoint.py` — **8 نجحت** (مصفوفة الحل، تحقق API/CLI/GUI، strict يكتب التقرير دون ضغط PNG، تجاوز strict يرفع ولا ينشر، visual يسجل التجاوز، واختبارات checkpoint/الإلغاء).

## 7) A45 — الذاكرة والـcheckpoint والإلغاء/الاستئناف

- `convert.py` أضيف له:
  - `checkpoint_dir`: مجلد خارج المصدر؛ `checkpoint.json` يحوي `schema_version=1` + بصمة (`fingerprint`) تشمل تجزئات المدخلات، الصفحات المختارة، `hybrid_digital`، `diacritics_mode`، ومواصفات النماذج. رفض الخلط مع مدخلات/خيارات مختلفة، ورفض مجلد غير فارغ بلا `checkpoint.json`، وفحص تجزئات سجلات الصفحات والصور والـassets عند الاستئناف (كشف العبث).
  - كل صفحة تُحفظ ذريًا (`pages/<id>.json`، `assets/...`، `pages/<id>.jpg` عند الحاجة) ثم يُحدَّث الفهرس؛ عند الاستئناف تُنسخ ملفات الصفحات المكتملة إلى staging ويُحلَّل الناقص فقط.
  - `cancel`: دالة تُستدعى بين الصفحات/الوحدات؛ إن أعادت True يُرفع `ConversionCancelled` قبل أي نشر (لا manifest ولا مخرجات نهائية).
  - مسار workers>1 يدعم الإلغاء والـcheckpoint أيضًا مع إغلاق نظيف للمجمّع.
  - الحفاظ على staging/manifest/promotion/output-ownership كما هي.
- `cli.py --checkpoint-dir` يطبع إرشاد الاستئناف عند الانقطاع ويعيد 130.
- `gui.py` يستخدم checkpoint مخفيًا داخل مجلد الإخراج ويمرر `cancel=lambda: self._cancel_requested`، ويحذف الـcheckpoint بعد النجاح؛ الإلغاء يُعرض كإلغاء مستخدم.
- **دليل 100 و520 صفحة** (`runs/v4/p05/long_book_check.py` → `runs/v4/p05/long_book_report.json`) بمحلل بديل خفيف لعزل سلوك خط الأنابيب/الذاكرة:

| الصفحات | الوضع | الزمن (ث) | استدعاءات التحليل | Peak RSS (MB) | ΔRSS (MB) | SHA المصدر |
|---:|---|---:|---:|---:|---:|---|
| 100 | كامل | 2.07 | 100 | 96.5 | 21.2 | ثابت |
| 100 | إلغاء عند 50 ثم استئناف | 1.04 + 1.44 | 50 + 50 = 100 | 99.9 | 17.5 | ثابت |
| 520 | كامل | 10.60 | 520 | 100.1 | 17.1 | ثابت |
| 520 | إلغاء عند 260 ثم استئناف | 5.01 + 7.96 | 260 + 260 = 520 | 105.9 | 17.8 | ثابت |

- في كل حالات الإلغاء: `no_manifest_after_cancel=true`، وعدد سجلات الـcheckpoint بعد الاستئناف = عدد الصفحات، و`manifest_pages` مطابق. هذه قياسات pipeline وليست زمن OCR neural حقيقي (الذاكرة الثابتة للنموذج تُضاف فوقها؛ حد 8GB VRAM و32GB RAM الفعلي يحتاج اختبارًا بالنموذج الحقيقي).

## 8) اختبار Word الحقيقي (Microsoft Word COM)

- السكربت: `runs/v4/p05/word_com_render.vbs` (Word 16.0 عبر COM، فتح للقراءة فقط ثم `ExportAsFixedFormat` PDF) والتحقق `runs/v4/p05/word_render_verify.py`.
- النتيجة (`runs/v4/p05/word_render_report.json`): **5/5 نجحت** — `landscape_geometry.docx` (صفحة 841.92×595.32)، `mixed_geometry.docx` (3 صفحات 595.32×841.92 / 841.92×595.32 / 595.32×841.92)، `custom_size.docx` (500.04×699.96)، `fit_page.docx` (A4 صفحة واحدة)، `tables.docx` (3 صفحات A4). المطابقة مع الهندسة المتوقعة ضمن ≤0.05pt، وطبقة النص موجودة وتحتوي الرموز الرقمية/اللاتينية (`0.43`, `EPSG`).
- **ملاحظة اكتُشفت وأُصلحت في سكربت الفحص:** `tables.docx` القديم كان ZIP يحتوي `word/document.xml` فقط (بلا `[Content_Types].xml`)، فرفضه Word كملف تالف؛ أُصلح `spatial_fit_check.py` ليكتب حزمة DOCX كاملة وأُعيد التوليد فنجح Word.
- **ملاحظة صدق:** تصدير Word لملفات PDF يُظهر بعض الحروف العربية كأشكال عرض/روابط (مثل لام-ألف) عند استخراج النص، بينما نص DOCX يبقى Unicode منطقيًا؛ ستُقاس جودة copy/search للـPDF في P06/A47.

## 9) الاختبارات المنفذة

| الأمر | النتيجة |
|---|---|
| `pytest tests/test_hybrid_digital.py tests/test_spatial_layout_v4.py tests/test_source_geometry_v4.py -q` | **16 نجحت** |
| `pytest tests/test_convert_v4_profiles_checkpoint.py -q` | **8 نجحت** |
| `pytest tests/test_turath_book_pipeline.py -q` | **161 نجحت، 10 فشل بيئية** (صلاحيات symlink WinError 1314، وحدة `resource` غير موجودة على Windows، أسماء ملفات بنقطتين) — ليست ناتجة عن تغييرات V4 |
| `python runs/v4/p05/long_book_check.py` | نجح (الجدول أعلاه) |
| Word COM render + verify | 5/5 نجحت |

## 10) فجوات بوابة P05 (صراحة)

1. **R-001 غير موجود:** لا `searchable.pdf` أصلي ولا `book.docx` ولا PDF المصدر قبل OCR؛ لا يمكن قياس مطابقة مواضع/حواشي/جداول مقابل الصفحات الذهبية (27 ديسمبر) ولا مقارنة قبل/بعد.
2. **المجموعة المغلقة الجديدة غير متوفرة** ولا صفحات ذهبية مرخّصة.
3. **A40/A43 غير مكتملين:** لا اعتماد text boxes للقوالب المركبة، ولا إعادة ترقيم شاملة للحواشي/الجداول/الأشكال، ولا تحقق تقاطعات الأعمدة/الجداول المتجاورة على R-001.
4. **قياس 100/520 صفحة** جرى بمحلل بديل؛ لم يُشغَّل نموذج OCR حقيقي على كتاب بهذا الطول (وقت/ذاكرة GPU لم يُقَسا بعد).
5. **Word حقيقي** تم على صفحات تركيبية من `spatial_docx_bytes` وليس على مخرجات كتاب R-001 الكامل؛ ولم يُختبر فتح/بحث Word داخل التطبيق المثبّت.
6. **الخطوط:** لم يُضَف تضمين خطوط جديدة؛ لم يُثبَّت بديل خطي عربي/license audit كامل بعد (A42 يتطلب ذلك).

لذلك: **لا إعلان نجاح 1:1 لبوابة P05**؛ ما أُنجز هو البنية البرمجية والأدلة التركيبية والاختبارات اللازمة، وتظل البوابة مشروطة بتوفير R-001/الصفحات الذهبية/المجموعة المغلقة واعتماد المالك.
