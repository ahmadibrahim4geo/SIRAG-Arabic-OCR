# تقرير P00 — خط الأساس وتثبيت المسؤوليات (دورة V4)

**التاريخ:** 2026-12-29  
**المرجع:** `SIRAG_ARABIC_OCR_MASTER_DEVELOPMENT_PLAN_V4_AR.md` — المرحلة P00 (A01–A04)  
**حالة البوابة:** baseline.json + weights_manifest.json + جدول الفجوات + توثيق R-001 محفوظة؛ R-001 على المصدر الأصلي **متوقف** لعدم وجود الملفات المرفقة/المصدر في مجلد العمل.

---

## A01 — المستودع، الأوزان، والبيئة

- **الالتزام المحلي = origin/main:** `85dc09bf0e671f687403d80de5b2c988532559d2` على الفرع `main` (تم `git fetch --all --prune`؛ لا تعديلات متتبعة قبل بدء العمل).
- **إصدار التطبيق:** `VERSION = 2.0.0` (لم يُغيَّر).
- **المعمارية:** ConvNeXt-style CNN + Transformer encoder (6 طبقات، d=384) + CTC. دورة التدريب الحالية تسمّى **V4** (تلي دورة V3) ولا تغيّر إصدار التطبيق المنشور.
- **البيئة (محفوظة في `runs/v4/p00/baseline.json`):**
  - Windows 11، Python 3.12.14 (`.venv-train`)
  - PyTorch `2.14.1+cu126`، CUDA متاح، NVIDIA GeForce RTX 3060 Ti (8.0 GB VRAM، sm_86)
  - ONNX Runtime `1.32.0` (CPUExecutionProvider فقط)
  - NumPy `2.5.5`، Pillow `13.0.0`، PySide6 `6.12.1`، psutil `7.2.2`
  - 24 خيطًا منطقيًا، ذاكرة 31.8 GB، مساحة حرة على D: ≈121 GB
- **تجزئات الأوزان (SHA-256 كامل في `runs/v4/p00/weights_manifest.json`):**
  - `checkpoints/v1.onnx` (24,262,301 بايت) — `4b365feb518204c4…`
  - `checkpoints/v1-int8.onnx` (14,430,201) — `37acb6288f5d557b…`
  - `build_models/models/v2.onnx` = `hf_release/models/v2.onnx` (24,255,571) — `08fbd82a25781789…`
  - `build_models/models/v2-int8.onnx` = `hf_release/models/v2-int8.onnx` (14,423,939) — `3288d7e485749310…`
  - `hf_release/pytorch/v2.safetensors` (47,132,616) — `6e269faaa28ee867…`
  - `runs/v3_clean_long/sirag_ocr_v3_soup_fp16w.onnx` يطابق بايتًا لبايت `build_models/models/v2.onnx`.
  - لم تُستبدل أي أوزان منشورة أثناء P00.

## A02 — جرد المسارات وما نُفّذ من خطة 27 ديسمبر

تم فحص: `train/reader.py`، `train/layout.py`، `train/build_v3_data.py`، `train/build_v3_pack.py`، `train/extract_pdf_lines.py`، `train/eval_clean_v2.py`، `train/error_taxonomy.py`، `src/sirag_ocr/book/` (convert/hybrid_digital/analyze/spatial_layout/tables/table_structure/table_rules/source/page/render/export)، `eval/tables/`، `eval/pdf/`، `eval/score_suite.py`، `tests/`، وتقارير `docs/PDF_TO_WORD_COMPARISON_AND_PLAN.md` و`docs/V3_IMPROVEMENT_REPORT.md`.

**فجوات مؤكدة بالفحص المباشر (مع تحديث الحالة بعد المراحل اللاحقة — تخص P03–P05):**
| البند | الدليل في الشيفرة | الحالة |
|---|---|---|
| ميزانية ارتفاع ثابتة 635pt وضغط الصفحة | `src/sirag_ocr/book/spatial_layout.py:941` (`BUDGET_H_PT = 635.0`) واستخدامها في `:1491` | مفتوح — P05/A41 |
| `bidiVisual` مفروض على كل الجداول | `spatial_layout.py:1180,1246,1268,1383,1549` و`export.py:317` | مفتوح — P05/A42 |
| مسار `spatial_docx_bytes` | `convert.py:943` | يحتاج إعدادات صارمة صريحة — P05/A40/A44 |
| افتراضيات `preserve_layout=False` و`page_breaks=False` في CLI | `cli.py:155-157` | مفتوح — P05/A44 |
| غياب `schema_version` موحد لعناصر الصفحة | `book/page.py` (`SCHEMA_VERSION=2`, `elements`, ترحيل v1) و`book/convert.py` (`MANIFEST_SCHEMA_VERSION=1`) | أُغلق في P03/A28 — `docs/V4_P03_LAYOUT.md` |
| `eval/tables` 15 جدولًا اصطناعيًا فقط (11 شبكة مطابقة)، لا مسوح حقيقية | `eval/tables/README.md` | مفتوح — P04/A32 |
| لا يوجد اختبار مستقل مغلق متعدد الكتب | `docs/V3_IMPROVEMENT_REPORT.md` §3.6 | مفتوح — P01/A11 |

## A03 — إعادة تقييم v1 و v2 المنشور (ONNX Runtime CPU)

الأمر المنفّذ: `train/eval_clean_v2.py --model v1=checkpoints/v1.onnx --model v2_deployed_fp16=build_models/models/v2.onnx --model v2_deployed_int8=build_models/models/v2-int8.onnx --datasets holdout_dev holdout_test synth_val_clean polish_val_clean stress_holdout`  
النتائج الخام: `runs/v4/p00/eval_baseline.json` و`runs/v4/p00/eval_baseline.log`.

**Strict CER % (الأقل أفضل) / Exact Match %:**

| النموذج | holdout_dev (73) | holdout_test (192) | synth_val (538) | polish_val (348) | stress_holdout (316) |
|---|---:|---:|---:|---:|---:|
| v1 | 1.494 / 49.32 | 1.104 / 53.12 | 8.047 / 24.16 | 5.729 / 29.31 | 10.700 / 15.19 |
| v2 المنشور FP16w | 0.912 / 67.12 | 0.800 / 64.58 | 0.741 / 90.89 | 0.234 / 94.83 | 5.549 / 45.25 |
| v2 المنشور INT8 | 0.931 / 65.75 | 0.800 / 64.58 | 0.744 / 90.33 | 0.245 / 94.83 | 5.474 / 46.20 |

- كل النماذج: 0 تنبؤات فارغة، و`guard all_empty=True` على تركيبات الفراغ/الضجيج/الخطوط.
- **الزمن/الذاكرة على 192 سطر holdout_test (عملية مستقلة لكل نموذج):**

| النموذج | زمن (s) | سطر/ثانية | RSS بعد التحميل (MB) | Peak Working Set (MB) | حجم الملف (MB) |
|---|---:|---:|---:|---:|---:|
| v1 | 9.35 | 20.54 | 1412.8 | 1446.2 | 24.26 |
| v2 FP16w | 9.07 | 21.16 | 1414.1 | 1446.2 | 24.26 |
| v2 INT8 | 7.96 | 24.13 | 1125.0 | 1156.8 | 14.42 |

- الأرقام تعيد إنتاج تقرير V3 بدقة (0.912/0.800/0.741/0.234/5.549 لـFP16w)؛ لا إعادة استخدام لأرقام v1 كأرقام v2.

## A04 / R-001 — الفحص والنتيجة

- بحث شامل في المستودع ومجلد العمل عن `searchable.pdf` و`book.docx` (بما فيها `File Tisting`): **غير موجودين**، وPDF المصدر الأصلي غير مرفق. الموجود في `File Tisting` ستة PDF عربية سابقة استُخدمت لاستخراج أسطر التدريب/القياس.
- لذلك لا يمكن إعادة التصيير أو إثبات النجاح/الفشل على R-001 الأصلي، ولا يُدّعى أي فحص غير منفّذ. الملفات المذكورة في الخطة لم تُعدَّل.
- المطلوب لفتح R-001: إرفاق PDF المصدر الأصلي (قبل OCR) داخل `File Tisting` أو مسار محدد، مع تأكيد الإذن باستخدامه في الاختبار فقط.
- بديل CI (مرحلة P04/P05): بناء نسخة اصطناعية مماثلة هندسيًا (A4 أفقي، 3 جداول، 25 صفًا/خلايا مدمجة/فراغات) عبر `eval/tables` أو مولّد صفحات جديد.

## جدول الفجوات مقابل عناصر الخطة (A01–A54)

| البند | الحالة | الدليل/الملاحظة |
|---|---|---|
| A01–A03 | منفّذ | هذا التقرير + `runs/v4/p00/baseline.json` + `weights_manifest.json` |
| A04 (R-001) | متوقف جزئيًا | المرفقات والمصدر غير موجودة؛ موثق أعلاه |
| A05–A13 (P01) | منفّذ مع فجوات معلنة | `docs/V4_P01_DATA.md` + `runs/v4/p01/data_audit.json` + `runs/v4/p01/contamination_extension.json/.md`؛ 46,763 سطرًا (3,548 سطرًا حقيقيًا من 6 PDFs)، تداخل holdout تام/مجرد/5-gram/صور = 0، A13 الممتد: SHA-256 + dHash لكل الصور بلا sampling (0 مع dev/test؛ 5 أزواج ≤4 بت مع stress فقط)، ليزنشتاين ≥0.90: 423 زوجًا من 8,352,588 (6 ≥0.95: عناوين كشيدة مفردة في dev/test، والباقي قوالب stress التشخيصية)، سلاسل 3 كلمات حساسية فقط (dev 5/73، test 3/192، stress 249/316)، 19 زوجًا من نسخ التسميات داخل التدريب (أبرزها real_replay×synth_train 1,819)؛ أهداف المصادر الحقيقية المرخّصة (10,000 سطر/≥30 وثيقة) والمراجعة البشرية ومجموعة الاختبار المغلقة غير محققة ومعلنة |
| A14–A22 (P02) | منفّذ مع فجوات؛ البوابة لم تُجتز | `docs/V4_P02_TRAINING.md` + `runs/v4/p02/`؛ pilots ثم full 7 حقب (أفضل selection عند epoch 1 EMA 0.7233%) ثم soup 0.5/0.5 (selection 0.7685%) هو المرشح المجمّد `v4_candidate_{fp32,fp16w,int8}.onnx`؛ dev 0.815/68.49، synth 0.722/91.08 DER 1.192، polish 0.202/95.11 DER 0.990، stress 5.164/52.53 DER 4.602، وtest مرة واحدة بعد التجميد 0.828/65.62 مقابل v2 0.800/64.58 — لا اختبار مغلق جديد ولا مشكول بشري، والهدف النسبي 15–20% غير محقق |
| A23–A28 (P03) | منفّذ جزئيًا (البوابة لم تُجتز) | `docs/V4_P03_LAYOUT.md` + `runs/v4/p03/{p03_selfcheck.json,line_detector_baseline.json,a24_layout_validation.json,a26_gap_report.json}` + 92 اختبارًا مستهدفًا ناجحًا (`pytest_p03_targeted.log`) و5 اختبارات جديدة لمدونة layout (`pytest_p03_layout_corpus.log`)؛ A28 schema v2 مع `elements`/ترحيل v1/إعادة تصدير دون OCR منفّذ ومُختبر؛ A23 mapping ثابت 20 فئة + علاقات reading_order/figure_caption/footnote_reference مع polygon/ترتيب قراءة في مولّد COCO وتدقيق model metadata (20 فئة، 640px)؛ A25 dedup هندسي بأولوية digital + فلتر الحركات المفردة + `_auto_orient` قبل layout/OCR مع اختبارات 90/270؛ A27 خط أساس فقط لكاشف الأسطر على صور سطر مفرد (synth_val 93.12% صندوق واحد، 6.69% متعدد؛ polish_val 97.99%، 2.01%)؛ A24: النصف الاصطناعي منجز `data/v4_layout/` (3,600 صفحة/180 وثيقة اصطناعية، 10 أنماط منها academic/map/index/form/landscape، تقسيم document-level 2,800/400/400، 25,682 علاقة، 14 فئة ظاهرة، `all_ok=true`؛ خط عربي بأشكال منفصلة عبر fallback بلا libraqm) لكن 500–1,000 صفحة حقيقية موسومة من ≥30 وثيقة غائبة (0)؛ A26 قياس فجوة `layout.onnx` غير المعدّل على الاصطناعي فقط (val/test 400/400): mAP@0.5 0.6957/0.6889، micro P 0.6024/0.6027، R 0.6482/0.6484، F1 0.6244/0.6247، split GT 194/182، merge pred 44/32، ترتيب قراءة هندسي 0.9927/0.9917، ~337 ms/صفحة؛ التدريب التكميلي لم يُنفَّذ (لا بيانات حقيقية موسومة)، A27 بلا مرشح خفيف مُقارن؛ R-001 والمراجعة البشرية غائبان |
| A29–A36 (P04) | منفّذ جزئيًا (البوابة لم تُجتز) | `docs/V4_P04_TABLES.md` + `runs/v4/p04/benchmark/{report.md,results.json}`: A29/A30 هندسة PDF متجهية + شبكة canonical محقّقة + دمج `analyze.py`؛ A34 تصدير Word/HTML/XLSX مع `gridSpan`/`vMerge`/عروض/حدود/تظليل/RTL-LTR/علامات مراجعة، متحقق منه بتصيير Word COM حقيقي (`a34_word_check/report.json` `all_ok=true`) وضمن 87 اختبارًا مستهدفًا ناجحًا (P03+P04/P05، `runs/v4/p03/pytest_p03_targeted.log`)؛ اختبار بنيوي اصطناعي 27 جدولًا: الهندسة 27/27 TEDS 100 مقابل SLANet+ القديم 22/27 TEDS 97.27 (قصّ GT)، ومجسّ بلا حدود 0/1 يتطلب fallback؛ A31 أُنجز على 400 جدول `dev_seen`: V4 exact 93.75%/TEDS 98.44/cellF1 98.38/52ms؛ SLANeXt wired 91.25%/97.90/98.18/2261ms؛ SLANeXt wireless 88.5%/97.65/98.34/2262ms؛ Table Transformer 30.25%/84.78/86.57/189ms؛ SLANet+ القديم 79.5%/95.60/96.29/21ms؛ أوزان/رخص/مراجعات مثبتة (MIT/Apache-2.0) وحجم Paddle venv ~0.96GB وكل SLANeXt 365.75MB، بلا دمج افتراضي (`runs/v4/p04/a31_candidates/{report.md,report.json}`)؛ A32 مدونة اصطناعية جديدة 6,100 جدول (5,200/400/500، 19/14 قالبًا، `data/v4_tables/`، `train/build_v4_tables.py`، 3 سجلات provenance) تغطي استمارات/رؤوس متعددة/دمج/بلا خطوط/عربي-إنجليزي/كتاب متعدد الأعمدة/قيم ووحدات/ناقص/عمودي/تدهور، لكن 300–500 جدول حقيقي مرخّص/موسوم ما زال غير متوفر (`docs/V4_OWNER_REQUESTS_AR.md`)؛ A33 منفّذ ومُقيَّم على اصطناعي (`train/v4_table_structure_model.py`، `train/train_v4_table_structure.py`، `runs/v4/p04/table_structure/best.pt` epoch 9، معايرة فك على `dev_seen` فقط؛ `runs/v4/p04/a33_structure/` و`a33_cells/`): بنية `test_new` 500 جدول/14 قالبًا جديدًا: V4 exact 89.0% TEDS 97.29 cellF1 97.58 adjF1 96.93 مقابل SLANet+ 62.6%/93.91/93.75/88.69 لكن V4 أضعف في `new_borderless` 24% مقابل 58%؛ OCR خلايا (مرشح v4 FP16w) CER micro 24.81% (عربية 37.05% لحروف منفصلة غير مشكّلة، لاتينية 10.22%، رقمية 19.41%)، هلوسة فارغة 0/1,842، قطبية 100% باتفاق `_is_dark` 99.76%، اتجاه 97.18%؛ object-to-cell oracle: 174/8,067 (2.16%) خلية خاطئة/مدمجة و78/4,181 (1.87%) قيمة رقمية خاطئة، ونقل رقمي فعلي خاطئ 60/4,075 (1.47%) — غير صفر ويحتاج معالجة قبل البوابة؛ A35 منفّذ: `book/digital_figures.py` + تكامل `analyze/convert/export/spatial/epub` (JPEG خام بايت-لبايت، SMask/دوران/قصّ PNG lossless، تجميع المتجهات ككتلة، تصيير منطقة كاملة بسبب موثّق، استبعاد الجداول/الخلفيات) و7 حالات اصطناعية ناجحة + مجسّ محلي تشخيصي (الجغرافيا 69 صفحة: 199 شكلًا)؛ A36 منفّذ side-car اختياري `--figure-data`→`book.figures.json` من النص المرئي فقط (قيم observed/unreadable، `inferred:false`، لا اختراع)؛ 90 اختبارًا مستهدفًا ناجحًا (`runs/v4/p04/pytest_p04.log`) ودليل `runs/v4/p04/a35_a36_check/report.json`؛ يبقى R-001/مراجعة بشرية/جداول حقيقية مرخّصة |
| A37–A45 (P05) | منفّذ جزئيًا (البوابة لم تُجتز) | `docs/V4_P05_LAYOUT.md` + `runs/v4/p05/` (hybrid routing، هندسة الصفحة، ملاءمة مقيسة، ملفات strict/reflow/visual، checkpoint/إلغاء، 100/520 صفحة، Word COM 5/5)؛ R-001/الصفحات الذهبية/المجموعة المغلقة غير متوفرة |
| A46–A50 (P06) | منفّذ جزئيًا (البوابة لم تُجتز) | `docs/V4_P06_AUDIT.md` + `eval/book_audit.py` + `eval/word_com_render.vbs` + `runs/v4/p06/{report.json,report.md,PAGE_FIDELITY_REPORT.md}`؛ أداة موحدة + sidecars + bootstrap/per-class/جداول/نسخ وبحث + Word/LibreOffice 3/3 على حزمة اصطناعية 3 مستندات/4 صفحات (ليست R-001/ذهبية)؛ `tests/test_book_audit.py` 5/5؛ score_suite غير متاح (Levenshtein/sacrebleu غائبان)، calibration غير متاح، A50 واجهة المراجعة الاختيارية غير منفذة |
| A51–A54 (P07) | حزمة مرشح محلية فقط؛ لم يُنشر | `docs/V4_P07_RELEASE.md` + `runs/v4/p07/release_candidate/` (`v4-rc1`: ONNX FP16w/INT8/FP32 + safetensors + manifest/hash/NOTICE/evidence)؛ CPU تحقق وسائط/كمون + CLI e2e لصفحة اصطناعية (`verify_candidate_cpu.json`, `cli_e2e.json`)؛ المثبّت/GUI مع المرشح غير مختبَرين، README/BENCHMARKS أُضيف لهما قسم محلي معلّم، v2 المنشور غير ممسوس، لا نشر/رفع/commit قبل موافقة المالك |

## اختبارات الوحدة في بيئة التدريب

نُفّذ: `.venv-train\Scripts\python.exe -m pytest -q tests\test_alphabet_bidi.py tests\test_data_pipeline.py tests\test_eval_clean_v2.py tests\test_error_taxonomy.py` (السجل: `runs/v4/p00/pytest_reader_eval.log`):
- **38 ناجحًا، 4 فاشلة** — جميع الإخفاقات الأربعة في `tests/test_data_pipeline.py` بسبب أن Pillow 13.0.0 داخل `.venv-train` بُني **بدون libraqm** (`RuntimeError: Pillow was built without libraqm`)، وليس بسبب تغيير في الشيفرة. لا يُستخدم Pillow/HarfBuzz في توليد V4 (استُخدم PySide6/Qt في `train/build_v3_data.py` و`train/build_v4_data.py`)، لذا لا يؤثر على مسار البيانات الجديد؛ يُوثَّق كقيد بيئة.

## مخرجات P00

- `runs/v4/p00/baseline.json` (بيئة + التزام + نتائج + قياسات ذاكرة/سرعة)
- `runs/v4/p00/weights_manifest.json` (SHA-256 لكل الوزنات ذات الصلة)
- `runs/v4/p00/eval_baseline.json` و`eval_baseline.log`
- `train/v4_p00_baseline.py` (سكربت إعادة التوليد)
- `docs/V4_P00_BASELINE.md` (هذا التقرير)

## ملحق تشخيصي لاحق (خارج البوابات) — ملف `File Tisting/Amazon_Basin_Full_Diacritized_AR.pdf`

- أُضيف لاحقًا ملف PDF تجريبي مشكول (5 صفحات) في `File Tisting`؛ ملاحظته الداخلية (ص5) تنص صراحةً أن نصه «للتجربة» ولم يخضع لمراجعة بشرية مستقلة ولا يُستخدم عيّنة مرجعية معتمدة لتقييم التشكيل.
- أُعيد بناء طبقة نصه المعطوبة من تدفق محتوى Word (134 سطرًا) وأُجري تشخيص استكشافي فقط (خارج P01/P02 والبوابات، وغير مُدرج في التدريب/الاختيار/الاختبار): v2 المنشور CER 0.460% / DER 0.884% / Exact 63.43%؛ مرشح v4 FP16w CER 0.484% / DER 0.914% / Exact 61.94%؛ INT8 CER 0.472% / DER 0.899% / Exact 63.43% (134 سطرًا، 6,676 علامة).
- التقرير والملفات: `runs/v4/diag_amazon/REPORT.md` و`eval_probe.{json,md}` و`amazon_reconstructed_text.txt`. لا تغيير على حكم بوابة P02.
