# تقرير P06 — التقييم العلمي المستقل وإدارة الثقة (A46–A50)

**التاريخ:** 2026-12-30 (تحديث توفّر `eval/score_suite.py` بعد حزم bench)  
**الحالة:** **الأداة مبنية ومختبرة، لكن بوابة P06 لم تُجتز** (لا كتب حقيقية/مرجع بشري/مجموعة مغلقة).  
**الأدلة الرئيسية:** `eval/book_audit.py` (جديد)، `eval/word_com_render.vbs` (جديد)، `tests/test_book_audit.py` (5 اختبارات ناجحة)، `runs/v4/p06/make_p06_bundle.py`، `runs/v4/p06/bundle/`، `runs/v4/p06/report/`، `runs/v4/p06/PAGE_FIDELITY_REPORT.md`.

---

## 1) ملخص العناصر

| البند | الحالة | الدليل |
|---|---|---|
| A46 أداة موحدة + Word COM + LibreOffice + sidecars | منجز | `eval/book_audit.py`؛ يستعيد `eval.benchmark.edit_distance` و`eval.pdf.compare` و`eval.tables.metrics`؛ `eval.score_suite.py` أصبح قابلاً للاستيراد بعد تثبيت حزم `bench` في `.venv-train` (`sacrebleu 2.6.0`, `levenshtein 0.28.0`, `apted 1.1.0`, `distance 0.1.3`, `beautifulsoup4 4.15.0`) ونجحت `tests/test_eval_harness.py` **36 passed** في 166.69s (`runs/v4/p03/pytest_p03_eval_harness_after_deps.log`)؛ sidecars لكل صفحة بجانب `report.json` دون لمس ملفات الصفحة الأصلية |
| A47 CER/WER/DER/عناصر مفقودة/ترتيب الأرقام/خلايا/هوية + نسخ وبحث | منجز على حزمة CI اصطناعية | `runs/v4/p06/report/report.json` + `PAGE_FIDELITY_REPORT.md` |
| A48 layout/bbox/IoU/مركز mm/تغطية/قص/تداخل + SSIM/MAE | منجز على الحزمة الاصطناعية | مرجع الصفحات + sidecars؛ SSIM مساعد والمحتوى مستقل |
| A49 macro/micro/per-class/bootstrap/calibration/قاعدة عدم الادعاء | منجز؛ calibration غير متاح | bootstrap cluster بالوثيقة 1000 عينة؛ `claim_general_superiority=False` لكل المقارنات (n=3<30)؛ calibration `available=False` لعدم وجود ثقة في JSON الخام؛ `eval/score_suite.py` الآن قابل للاستيراد و36 اختبار harness ناجحة |
| A50 واجهة مراجعة اختيارية | منجز محليًا (اختياري) | `src/sirag_ocr/review.py` + `tests/test_review_interface.py` (**5 passed**): خادم loopback فقط `python -m sirag_ocr.review <out_dir>`، يعرض المصدر والناتج جنبًا لجنب، ويثير ثقة منخفضة/فارغة/تجاوز/جداول، ويحفظ الحالة في `review/state.json` والتصحيحات في `review/corrections.jsonl` مع النص الأصلي وSHA-256 لملف الصفحة دون تعديل أي ملف تحويل. لا اتصال خارجي (CSP ذاتي)؛ التصحيحات لا تُستخدم للتعلم التلقائي بل كدفعة منفصلة بانتظار تدقيق/موافقة المالك. الأدلة: `runs/v4/p06/pytest_a50_review.log`، `runs/v4/p06/a50_review_probe.json` (فحص على 3 مخرجات محلية حقيقية: 1/69/267 صفحة، دون إنشاء `review/` في مخرجات التحويل)، والاختبار الكامل `runs/v4/p06/pytest_full_after_a50.log` (840 passed، 5 skipped، 13 إخفاقًا بيئيًا معروفًا) |
| **بوابة P06** | **لم تُجتز** | لا R-001/golden/مجموعة مغلقة/مراجعة بشرية؛ الحزمة اصطناعية 3 مستندات/4 صفحات فقط |

## 2) نتائج الحزمة الاصطناعية (مختصر)

- `raw_ocr`: CER micro 4.821% / exact 1/3 مستندات / DER 100% (حذف تشكيل محقون) / ترتيب أرقام 81.25% / CER حقيبة المحارف 2.528%.
- `docx_text`: CER 3.929% / WER 6.707% / DER 0% / exact 1/3 (doc_prose نظيف، doc_tables به خلية خاطئة واحدة مكتشفة، doc_degraded فيه حذف/زيادة مكتشفة).
- `word_pdf`: CER 34.554% لكن CER حقيبة المحارف 3.891% (مطابق لـdocx) — الفرق من ترتيب/أشكال العرض في طبقة PDF؛ SSIM مقابل مرجع LibreOffice 0.967–0.981؛ مقاسات الصفحة ضمن 0.04 pt.
- `libreoffice_pdf`: CER 47.500% / حقيبة 3.891% / SSIM 0.976–1.0 (1.0 للمستندات النظيفة لأن المرجع من نفس المحرك — غير معلوماتي).
- الجداول: 6 خلايا، 6 مطابقة، 5 تامة (83.33%)، خطأ الخلية المحقون (`EPSG:32638`) مكتشف.
- النسخ/البحث: DOCX XML 11/11 (100%)، raw_ocr 10/11، Word 6/11، LO 7/11، searchable البديل 2/5؛ فشل Word/LO بسبب الترتيب البصري للاتينية.
- Tashkeel/derive: DER صحيح على docx 0% وعلى raw 100% (الحقن)، ولا يُقاس على مشكول حقيقي.
- **اكتشاف مهم:** `doc_degraded` حذف كلمات/رقمًا وأضاف سطرًا لكن SSIM بقي ~0.97–0.976 → دليل عملي أن SSIM وحده لا يكفي، والمحتوى يقاس مستقلًا (وهو ما تفعله الأداة).

## 3) ما أُصلح أثناء التنفيذ

- Word COM: Python `write_text` على Windows حوّل CRLF إلى CRCRLF فرفض Word اسم التصدير (`-2147467259 This is not a valid filename`)؛ أُصلح بفتح الملف بـ`newline=""` وتنظيف `vbCr` في VBScript. النتيجة 3/3 Word + 3/3 LibreOffice.
- أُضيف قياس `glyph_bag_cer_pct` و`pdfium_search_hits` (بحث PDFium الحقيقي) وتوثيق حدودهما؛ NUM_RE يستثني الأرقام داخل معرفات لاتينية.
- `content_metrics` تشمل الآن missing/wrong/extra marks وDER المجمّع.

## 4) كيف تُستخدم الأداة على كتاب حقيقي عند توفره

```powershell
.venv-train\Scripts\python.exe eval\book_audit.py `
  --spec path\to\real_book_spec.json `
  --out runs\v4\p06\real_book `
  --engines word,libreoffice --bootstrap 1000 --seed 0 --scale 1.0
```

`spec.json` يحدد لكل مستند: `source_pdf`، `reference.pages` (نص/سطور/خلايا/هوية/صنف/bboxes)، ومخرجات `docx`/`raw_ocr_pages_dir`/`searchable_pdf`. لا تُكتب ملفات الصفحات الأصلية؛ النواتج في مجلد `--out` فقط.

## 5) الفجوات المعلنة

1. **لا بيانات حقيقية في P06:** `run/v4/p06` كله اصطناعي؛ R-001 وgolden والمجموعة المغلقة غير متوفرة، ومراجعة بشرية مستقلة غير متاحة.
2. **`eval/score_suite.py` قابل للاستيراد الآن** بعد تثبيت حزم `bench` الاختيارية في `.venv-train` (كان مفقودًا سابقًا: Levenshtein/sacrebleu)؛ `tests/test_eval_harness.py` 36/36 ناجحة. لا يزال غير مُشغَّل على كتاب حقيقي لغياب المرجع البشري/المجموعة المغلقة، وما زالت `book_audit.py` الحزمة الاصطناعية لا تستخدمه بعد.
3. **لا معايرة ثقة** لأن نموذج السطر لا يُخرج ثقة موثوقة في JSON الخام؛ لم تُختلق أرقام ECE/Brier.
4. **`searchable_pdf` في الحزمة بديل** (تصيير LO نظيف) ولم يُختبر مسار إنشاء searchable.pdf في هذه الجولة (اختُبر في P00/P05 فقط حسب القديم).
5. **A50 (واجهة المراجعة) منفذة محليًا كعنصر اختياري** (`src/sirag_ocr/review.py`، 5 اختبارات ناجحة، وتحققت على مخرجات محلية حقيقية) لكن **لم تُجرَ مراجعة بشرية فعلية بعد**، والتصحيحات المحلية لا تُغذّي النموذج تلقائيًا ولا تُعدّ بيانات ذهبية إلا بعد تدقيق وموافقة المالك. وتبقى P06 غير مجتازة.
6. **حجم العينة 3 مستندات** → bootstrap وصفي فقط، ولا استنتاجات إحصائية عامة.

**الخلاصة:** أدوات P06 جاهزة ومختبرة وتنتظر مستندات حقيقية مرخّصة؛ لا يجوز استخدام أرقام الحزمة الاصطناعية للإعلان عن دقة المنتج.
