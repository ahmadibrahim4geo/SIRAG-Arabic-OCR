# تقرير تحسين نموذج SIRAG Arabic OCR (v3): تنفيذ P0–P4

**تاريخ التنفيذ:** 2026-12-27  
**النطاق:** تنفيذ كل مقترحات التحسين P0 (إصلاح القياس + تحليل الأخطاء + holdout)، P1 (تدريب أطول)، P2 (بيانات v3: إعادة تسمية replay بالتوافق + توليد اصطناعي موجّه + تشكيل + أمثلة مختلطة صعبة + أسطر حقيقية من PDF)، P3 (تدريب مرحلتين + TTA/Ensemble + self-training اختياري)، P4 (بوابة قبول ونشر).

> **حدود التدقيق (تُذكر صراحةً):** مجموعة `data/v2_holdout_audited` (dev = 73 سطراً، test = 192 سطراً، 14,499 محرفاً) مستخرجة من كتاب PDF رقمي واحد (11 صفحة) ودُقّقت بصرياً بواسطة **وكيل ذكاء اصطناعي** وليست تحققاً بشرياً مستقلاً، ولا توجد حتى الآن مجموعة تحقق بشرية خارجية متعددة الكتب. مجموعة `stress_holdout` (316 سطراً) توليدية لاختبار حالات ضغط محددة وليست توزيعاً طبيعياً. `holdout_draft_circular` (1,017 سطراً) تسمياتها من v1 فهي دائرية بالنسبة لـ v1 وليست holdout حقيقياً. لم تُعدَّل `data/v2_pack` ولا `data/v2_holdout_audited` ولا `data/v2_clean` أثناء بناء v3.

---

## 1) P0 — إصلاح القياس وإعادة التقييم وتحليل الأخطاء

### 1.1 الخطأ المُكتشف وإصلاحه
كان `train/eval_clean_v2.py::load_rows` يقرأ السطر كاملاً كتسمية مرجعية، بينما 190 صفاً من `polish_val` تحمل عموداً ثالثاً (`base_override` = 0/1) لاتجاه القاعدة، فكان الرقم يُلحق بالتسمية المرجعية ويُحسب خطأً. أصبح القارئ يأخذ أول عمودين فقط (اسم الملف، النص)، وأُضيف اختبار انحدار في `tests/test_eval_clean_v2.py`.

**الأثر على `polish_val_clean` (348 سطراً / 27,788 محرفاً):**

| النموذج | Strict CER قديم (خطأ) | Strict CER مصحّح | Exact قديم | Exact مصحّح |
|---|---:|---:|---:|---:|
| `v1` | 6.997% | 5.729% | 13.22% | 29.31% |
| `v2_final` | 1.630% | **0.284%** | 40.52% | **93.97%** |
| clean retrain FP32 / FP16w (المنشور) | 1.892% | 0.551% | 35.92% | 86.49% |
| clean retrain INT8 | 1.906% | 0.565% | 35.92% | 85.92% |

أرقام `holdout_dev` و`holdout_test` و`synth_val_clean` لم تتأثر (لا تحتوي العمود الثالث). التصحيح موثّق في `BENCHMARKS.md` ومحفوظ في `runs/v2_clean_short/eval_results.json`.

### 1.2 تحليل الأخطاء بالفئات (`train/error_taxonomy.py`)
أداة محاذاة Levenshtein دقيقة تُنسب كل عملية تعديل (استبدال/حذف/إدراج) إلى فئة المحرف: `space`, `tashkeel`, `arabic_letter`, `digit`, `latin`, `tatweel`, `punct_symbol`، مع CER مُطبَّع للمسافات. أُصلحت أيضاً ثلاثة أخطاء في حساب المقامات (الأسطر المطابقة تماماً كانت تُستبعد من مقام `spacing_norm`/`no_tashkeel`/`base`) وأُضيف اختبار لذلك.

**ملخص النتائج المصحّحة (`runs/v2_clean_short/error_taxonomy.json` و`.md`):**

| النموذج | المجموعة | أسطر | Strict % | Spacing-norm % | No-tashkeel % | Base % | تعديلات مسافات (% من الأخطاء) |
|---|---|---:|---:|---:|---:|---:|---:|
| `v2_final` | holdout_dev | 73 | 0.931 | 0.683 | 0.931 | 0.139 | 18 (37.5%) |
| `v2_final` | holdout_test | 192 | 0.855 | 0.724 | 0.856 | 0.204 | 35 (28.2%) |
| `v2_final` | synth_val_clean | 538 | 0.809 | 0.828 | 0.696 | 0.687 | 37 (11.1%) |
| `v2_final` | polish_val_clean | 348 | 0.284 | 0.306 | 0.189 | 0.188 | 6 (7.6%) |
| `v2_final` | stress_holdout | 316 | 6.126 | 6.329 | 5.941 | 5.134 | 107 (7.6%) |
| المنشور `clean_fp16w` | holdout_dev | 73 | 1.320 | 0.729 | 1.281 | 0.199 | 37 (54.4%) |
| المنشور `clean_fp16w` | holdout_test | 192 | 1.014 | 0.756 | 1.014 | 0.204 | 54 (36.7%) |
| المنشور `clean_fp16w` | synth_val_clean | 538 | 1.575 | 1.620 | 1.192 | 1.154 | 71 (10.9%) |
| المنشور `clean_fp16w` | polish_val_clean | 348 | 0.551 | 0.596 | 0.340 | 0.324 | 11 (7.2%) |
| المنشور `clean_fp16w` | stress_holdout | 316 | 6.751 | 6.921 | 6.447 | 5.500 | 128 (8.3%) |

أبرز الاستنتاجات:
- على الواقع (`holdout_dev`/`holdout_test`) المسافات هي أكبر مساهم في أخطاء `v2_final` (28–38% من كل التعديلات)، ثم الحروف العربية والترقيم؛ أخطاء الأرقام عالية نسبياً لأن عددها صغير (27–43 محرفاً) لكن أثرها في Strict CER محدود.
- على `stress_holdout` تظهر نقاط ضعف موجّهة: حذف التشكيل (428 تعديلاً)، الكشيدة/التطويل (109 من 148 محرفاً)، المسافات في النصوص اللاتينية المختلطة (359 تعديلاً).
- تحليل المنشور `clean_fp16w` يفسر تراجعه عن `v2_final`: زيادة أخطاء المسافات على الواقع (37 مقابل 18 على dev) وأخطاء التشكيل/الحروف على الاصطناعي.

### 1.3 مجموعة ضغط إضافية (`stress_holdout`)
`train/build_v3_data.py` يبني `data/v3_holdout_stress` (316 سطراً) من قوالب ضغط منفصلة عن قوالب التدريب: `tashkeel` 56، `mixed_latin` 56، `digits_percent` 48، `dark_header` 48، `styled` 44، `kashida` 32، `tabular` 32. تُستخدم هذه المجموعة في حارس 5-gram ضد التدريب ولا تدخل التدريب.

---

## 2) P2 — بناء حزمة البيانات v3 (`data/v3_clean`)

### 2.1 إعادة تسمية `real_replay` بتصويت النماذج (`train/consensus_replay.py`)
بدلاً من تسميات v1 الضعيفة، فُكّت 2,844 صورة حقيقية بثلاثة نماذج (`v1`, `v2_final`, والمنشور `clean`) وأُبقي فقط ما يحظى بتوافق:

| النتيجة | عدد الأسطر |
|---|---:|
| إجماع كامل (3/3) | 1,727 |
| أغلبية مع المرساة `v2_final` (2/3) | 547 |
| أغلبية غير المرساة (سوبر ماجوريتي بثقة أعلى) | 6 |
| مُسقَط: خلاف مع المرساة تحت العتبة | 237 |
| مُسقَط: لا أغلبية | 327 |
| **المُبقي بعد الحارس والحد الأقصى للتسمية (cap=1)** | **2,273 (79.92%)** |
| أسطر تغيّرت تسميتها عن تسمية v1 القديمة (ضمن المُبقي) | 198 |

الحفظ: `data/v3_staging/real_replay_manifest.json` وكاش التنبؤات `runs/v3_clean/consensus_predictions.json`.

### 2.2 بيانات اصطناعية موجّهة
`train/build_v3_data.py` ولّد إلى `data/v3_staging` باستخدام 20 خطاً عربياً مثبتة:
- `tashkeel_train`: 4,000 سطر (3,889 تسمية فريدة) — نصوص مشكولة من مخزون 7,735 سطراً.
- `hard_mixed_train`: 3,000 سطر (2,982 تسمية فريدة) — عربي/لاتيني/أرقام/نِسب/رموز مختلطة.
- `synth_extra_train`: 5,000 سطر (4,938 تسمية فريدة) — تنويع إضافي للخطوط والخلفيات والتشويش.
- `stress_holdout` (مستقل، ليس للتدريب): 316 سطراً.

### 2.3 أسطر حقيقية من PDF (`train/extract_pdf_lines.py`)
استُخرجت أسطر من 6 ملفات PDF في `File Tisting` (خارج holdout): 30 صفحة عشوائية لكل ملف (تخطي أول 14 صفحة)، 1,585 سطراً مرشحاً من طبقة النص المدمجة. ثم فُكّ كل مرشح بنموذجي `v2_final` و`clean`، وقُبل فقط ما اتفق مع النص المدمج بنسبة تعديل ≤ 3% وثقة ≥ 0.78:

| النتيجة | العدد |
|---|---:|
| مرشحات مستخرجة | 1,585 |
| مرفوضة (نسبة تعديل > 3%) | 1,104 |
| مقبولة قبل الحدود | 481 |
| مقبولة نهائية (متوسط نسبة التعديل 0.00765، متوسط الثقة 0.9981) | 481 |
| تحقق بواسطة `v2_final` / `clean` | 430 / 51 |
| موزعة حسب الملف | GIS 188، معجم البيانات 138، التغيرات الجيومورفولوجية 92، تطبيقات الاستشعار 61، أساسيات الذكاء الاصطناعي 2، كتاب الذكاء الاصطناعي الجغرافي 0 |
| الصافي بعد إزالة 32 تكراراً مع تسميات تدريب أخرى | **449** |

ملاحظة: الملفات ذات طبقة النص المعكوسة أو المشفّرة (`أساسيات الذكاء الاصطناعي` معكوس، `كتاب الذكاء الاصطناعي الجغرافي المتقدم` مشفّر) رُفضت تلقائياً؛ لم تُقبل إلا الأسطر المتحقق منها. الحفظ: `data/v3_staging/pdf_real_train/extract_manifest.json`.

### 2.4 تجميع `data/v3_clean` وبوابة التسريب
`train/build_v3_pack.py` جمع المصادر مع حارس 5-gram ضد `dev` + `test` + `stress_holdout` (3,585 خماسياً) واستبعاد أي تسمية تدريب تظهر في `synth_val`/`polish_val` (886 تسمية):

| المجموعة | صفوف مُحمّلة | حذف بوابة 5-gram | حذف تقاطع val | حذف تكرار/تقاطع | **المُبقى** |
|---|---:|---:|---:|---:|---:|
| `synth_train` | 12,458 | 150 | 0 | 0 | 12,308 |
| `polish_train` | 4,635 | 142 | 0 | 0 | 4,493 |
| `real_replay` (توافق) | 2,273 | 0 | 0 | 0 | 2,273 |
| `tashkeel_train` | 4,000 | 249 | 3 | 0 (+1 غير صالح) | 3,747 |
| `hard_mixed_train` | 3,000 | 201 | 0 | 48 | 2,751 |
| `synth_extra_train` | 5,000 | 365 | 4 | 154 | 4,477 |
| `pdf_real_train` | 481 | 0 | 0 | 32 | 449 |
| `negatives` | 420 | 0 | 0 | 0 | 420 |
| **الإجمالي** | | | | | **30,918** (30,498 بدون negatives) |

- `synth_val` (538) و`polish_val` (348) منسوختان كما هما لضمان قابلية مقارنة القياسات.
- تحقق مستقل بعد البناء: كل الصور موجودة، لا تسريب 5-gram (0)، لا تقاطع val (0)، إجمالي الصفوف يطابق البيان.
- البيان الكامل: `data/v3_clean/clean_manifest.json`.

---

## 3) P1 + P3 — التدريب الطويل، التدريب المرحلتين، TTA/Ensemble/self-training

### 3.1 اختيار نقطة البداية
نقطة البداية: `runs/v2_final/sirag_ocr_v2_fp32.safetensors` لأن `v2_final` هو الأفضل على كل القياسات الحالية (`dev` 0.931%، `test` 0.855%، `synth_val` 0.809%، `polish_val` المصحّح 0.284%).

### 3.2 TTA (ثلاث عروض) — نتيجة ضبط تجريبي
نُفذ TTA ثلاثي العروض (أصل + حبر أسمك + حبر أخف بمتوسط الاحتمالات قبل فك CTC) في `src/sirag_ocr/ocr.py` مع مفتاح `--tta` في CLI ومتغير بيئة `SIRAG_OCR_TTA`. اختبار التحكم على `v2_final`:

| المجموعة | v2_final عادي | v2_final + TTA | الفرق |
|---|---:|---:|---:|
| holdout_dev | 0.931% | 0.930% | -0.001 |
| holdout_test | 0.855% | 0.86% | +0.005 |
| synth_val_clean | 0.809% | 0.80% | -0.009 |
| polish_val_clean | 0.284% | 0.29% | +0.006 |
| stress_holdout | 6.126% | 6.16% | +0.034 |

السرعة انخفضت إلى نحو الثلث (7–8 سطر/ثانية مقابل 24). الخلاصة: TTA لا يحقق مكسباً ذا معنى (فروق ضمن حدود الضجيج/التقريب) مع تكلفة ×3؛ يبقى اختيارياً (opt-in) ولا يُفعّل افتراضياً. تفاصيل `runs/v2_clean_short/eval_tta_v2_final.json`.

### 3.3 P1 — التدريب الطويل من `v2_final` (Stage 1) والضبط الدقيق (Stage 2)

**Stage 1** (`runs/v3_clean_long/v3clean_stage1_history.jsonl`، السجل `runs/v3_clean/stage1_train.log`):
- 12 حقبة كاملة على `data/v3_clean` (30,878 سطراً حمّلها المُحمّل بعد تخطي 40 سطراً ضيقاً؛ 294 خطوة محسّنة/حقبة، 3,528 خطوة إجمالاً)، على RTX 3060 Ti بـ CUDA + AMP + EMA(0.998)، `lr=6e-5` مع تسخين 100 خطوة، `grad-accum=4`، `max-pixels=24576`، بذرة 42.
- اختيار الحفظ على `synth_val` (وزن 0.5) + `holdout_dev` (وزن 0.5) فقط. أفضل درجة اختيار **0.7196%** عند الحقبة 4 (وزن live؛ EMA 0.537%/1.009% في تلك الحقبة)، ثم لم تتحسن لاحقاً؛ لذلك النموذج المحفوظ هو أفضل حالة عند الحقبة 4. زمن التدريب ≈ 39 دقيقة (2,351 ثانية).
- تقييم ONNX Runtime CPU النهائي (Strict CER): `dev` 0.931% (Exact 61.64%)، `test` 0.835% (Exact 65.10%)، `synth_val_clean` 0.678% (Exact 91.08%)، `polish_val_clean` 0.191% (Exact 95.11%)، `stress_holdout` 4.849% (Exact 59.81%). لا تنبؤات فارغة و`guard all_empty=True`.

**Stage 2** (`runs/v3_clean_long/v3clean_stage2_history.jsonl`، السجل `runs/v3_clean/stage2_train.log`):
- 3 حقب ضبط دقيق `lr=2.5e-5` من `sirag_ocr_v3_stage1_fp32.safetensors` على `tashkeel_train` + `hard_mixed_train` + `synth_extra_train` + `pdf_real_train` + `real_replay` + `polish_train` + `negatives` (18,581 سطراً محمّلاً؛ 549 خطوة محسّنة). أفضل درجة اختيار بقيت **0.7196%** (خط الأساس قبل التدريب)؛ لأن `reader.py` يحفظ أفضل حالة (بما فيها حالة ما قبل التدريب) عادت الأوزان المحفوظة إلى حالة Stage 1. لذلك `sirag_ocr_v3_stage2_fp32.onnx` و`sirag_ocr_v3_stage1_fp32.onnx` متطابقان قياسياً (0.931/0.835/0.678/0.191/4.849).

### 3.4 P3 — TTA وEnsemble وModel Soup

**TTA:** أُضيف لـ v3 أيضاً فحص `--tta` على المجموعات الأربع غير الاختبارية: `dev` 0.93%، `synth_val` 0.68%، `polish_val` 0.19%، `stress_holdout` 4.89% (مقابل 4.849 بدون TTA)؛ لا مكسب يُعتد به مع تكلفة ×2.9 في الزمن. يبقى `--tta`/`SIRAG_OCR_TTA` اختيارياً وغير مفعّل افتراضياً.

**Confidence Ensemble** (`train/eval_ensemble.py`؛ يختار لكل سطر تنبؤ النموذج الأعلى ثقة متوسطة CTC، مع `v2_final` + `v3_fp16w`):

| المجموعة | `v2_final` | `v3_fp16w` | Ensemble | عدد اختيارات (v2_final / v3) |
|---|---:|---:|---:|---|
| holdout_dev | 0.931% | 0.931% | **0.873%** | 61 / 12 |
| holdout_test | 0.855% | 0.835% | **0.821%** | 167 / 25 |
| synth_val_clean | 0.809% | **0.678%** | 0.756% | 328 / 210 |
| polish_val_clean | 0.284% | **0.191%** | 0.223% | 206 / 142 |
| stress_holdout | 6.126% | **4.849%** | 5.453% | 121 / 195 |

التكلفة ضعف النماذج والزمن، والـ Ensemble أسوأ من `v3` منفرداً على 3 مجموعات ومن الـ soup أدناه على `test`؛ لذلك لا يُنشر.

**Model Soup** (`train/model_soup.py`؛ مزج خطي لأوزان نقطتي تفتيش متوافقتين في البنية والأبجدية):

| وزن `v3_stage1` (α) | dev | synth_val | polish_val | stress_holdout | Exact (dev / synth / polish) |
|---:|---:|---:|---:|---:|---|
| 0.00 (`v2_final`) | 0.931 | 0.809 | 0.284 | 6.126 | 65.75 / 89.22 / 93.97 |
| **0.25 (`soup25` المعتمد)** | **0.912** | **0.741** | **0.234** | **5.549** | 67.12 / 90.89 / 94.83 |
| 0.40 | 0.931 | 0.710 | 0.212 | 5.243 | 65.75 / 91.64 / 94.83 |
| 0.50 | 0.951 | 0.700 | 0.202 | 5.120 | 65.75 / 91.82 / 95.40 |
| 0.60 | 0.951 | 0.705 | 0.187 | 5.015 | 65.75 / 91.82 / 95.40 |
| 0.75 | 0.951 | 0.719 | 0.176 | 4.919 | 63.01 / 91.45 / 95.69 |

`soup25` (75% `v2_final` + 25% `v3_stage1`) هو المرشح الوحيد الذي تجاوز `v2_final` بدقة على كل مجموعات الاختيار الأربع (dev + synth + polish + stress)، ثم قُيّم على `holdout_test` مرة واحدة (0.807% FP32) فاجتاز بوابة P4. أما `v3` وحده فيتفوق على `soup25` في synth/polish/stress لكنه يتعادل مع `v2_final` في Strict CER على `dev` (0.931% لكل منهما) ويهبط في Exact Match على `dev` (61.64% مقابل 65.75%)، لذلك يُحفظ كمرشح بحثي في `runs/v3_clean_long/` ولا يُنشر وفق البوابة الصارمة.

**Self-training الاختياري:** لم تُنفَّذ جولة إضافية من التسمية الذاتية على صور غير موسومة؛ إعادة تسمية `real_replay` بتصويت 3 نماذج (القسم 2.1) هي جولة التسمية الوحيدة، وتكرارها كان سيخاطر بتضخيم أخطاء النماذج الحالية (confirmation bias) مع محدودية الصور الحقيقية المتاحة. يبقى self-training إضافي بنداً تجريبياً غير منفّذ.

### 3.5 P4 — بوابة القبول والنتائج النهائية والنشر

**بوابة القبول (Strict CER % على ONNX Runtime CPU؛ الأقل أفضل):**

| النموذج | dev | test | synth_val | polish_val | stress_holdout | اجتياز البوابة |
|---|---:|---:|---:|---:|---:|---|
| `v2_final` (الأساس) | 0.931 | 0.855 | 0.809 | 0.284 | 6.126 | — |
| المنشور السابق `clean_fp16w` | 1.320 | 1.014 | 1.575 | 0.551 | 6.751 | لا |
| `v3_stage1` FP16w (بحثي) | 0.931 | 0.835 | 0.678 | 0.191 | 4.849 | لا (تعادل dev) |
| `soup25` FP32 | 0.912 | 0.807 | 0.741 | 0.234 | 5.549 | **نعم** |
| **`soup25` FP16w (المُنشَر `models/v2.onnx`)** | **0.912** | **0.800** | **0.741** | **0.234** | **5.549** | **نعم** |
| **`soup25` INT8 (المُنشَر `models/v2-int8.onnx`)** | 0.931 | **0.800** | 0.744 | 0.245 | **5.474** | نعم (تعادل dev) |

النموذج الأولي FP16w يتجاوز `v2_final` على كل المجموعات الخمس: dev 0.912<0.931، test 0.800<0.855، synth 0.741<0.809، polish 0.234<0.284، stress 5.549<6.126. كما يحسّن Exact Match على الخمس: dev 67.12% مقابل 65.75%، test 64.58% مقابل 63.02%، synth 90.89% مقابل 89.22%، polish 94.83% مقابل 93.97%، stress 45.25% مقابل 37.97%؛ وBase CER لا يزيد على dev (0.139%) ويحسّن الباقي (test 0.176<0.204، synth 0.641<0.687، polish 0.140<0.188، stress 4.884<5.134). كل النماذج: 0 تنبؤات فارغة على المجموعات الخمس و`guard all_empty=True`.

**التكميم:** FP16w يطابق FP32 ضمن ≤0.007 نقطة مئوية (test 0.807→0.800، base test 0.190→0.176، وبقية القيم متطابقة). INT8 يختلف عن FP32 بـ: dev +0.019، test -0.007، synth +0.003، polish +0.011، stress -0.075 (تحسّن)؛ ويظل يتجاوز `v2_final` على test/synth/polish/stress ويتعادل معه على dev. تفاصيل `runs/v3_clean_long/eval_final_all.json`.

**تحليل الأخطاء للنموذج المنشور** (`runs/v3_clean_long/error_taxonomy_v3_soup.json` و`.md`):

| المجموعة | Strict % | Spacing-norm % | No-tashkeel % | Base % | Exact % | تعديلات مسافات (% من الأخطاء) |
|---|---:|---:|---:|---:|---:|---:|
| holdout_dev | 0.912 | 0.683 | 0.912 | 0.139 | 67.12 | 17 (36.2%) |
| holdout_test | 0.800 | 0.707 | 0.800 | 0.176 | 64.58 | 30 (25.9%) |
| synth_val_clean | 0.741 | 0.756 | 0.646 | 0.641 | 90.89 | 34 (11.1%) |
| polish_val_clean | 0.234 | 0.248 | 0.139 | 0.140 | 94.83 | 6 (9.2%) |
| stress_holdout | 5.549 | 5.722 | 5.447 | 4.884 | 45.25 | 98 (7.7%) |

أخطاء `stress_holdout` يتصدرها التشكيل (375 تعديلاً، 29.6%)، اللاتينية (359، 28.3%)، الحروف العربية (250، 19.7%)، والتطويل (96، 7.6%). وعلى الواقع (dev/test) تبقى المسافات أكبر مساهم منفرد (25.9–36.2% من التعديلات).

**النشر:** استُبدل `build_models/models/v2.onnx` و`v2-int8.onnx` و`hf_release/` (المجلدات مستثناة من git) بنسخ `soup25`:
- `v2.onnx` (FP16w): 24,255,571 بايت، SHA-256 `08FBD82A2578178911A57AE69ACDD8B196B58DA4E62B0BB0CD81FE52BE65AB43`.
- `v2-int8.onnx`: 14,423,939 بايت، SHA-256 `3288D7E485749310575C06712E25266599B5EAAC0C5E532C86F51D5B387E1C1F`.
- `hf_release/pytorch/v2.safetensors` (FP32 soup): 47,132,616 بايت، SHA-256 `6E269FAAA28EE867A3A27E692CCAAADCFEDA92551896C17340460063E730DA75`.
- النسخ السابقة محفوظة: إعادة التدريب المنظّف في `runs/v2_clean_short/` (`652AA6C7EB75A2B0` / `314911CDDEE0C9A7`) و`v2_final` في `runs/v2_final/`.
- أُعيد بناء تطبيق Windows والمثبّت عبر `packaging/build_sirag_ocr.ps1` (السجل `runs/v3_clean_long/build_app.log`): حزمة `dist\SIRAG-Arabic-OCR` تحمل نفس النموذجين الجديدين (24,255,571 و14,423,939 بايت)، والمثبّت `SIRAG_Arabic_OCR_Installer\SIRAG-Arabic-OCR-Setup-2.0.0.exe` بحجم 312,733,678 بايت وSHA-256 `EF451B0234D05D7AF5FC862FC10487F08D165A7FD22DC1510B308B1AC6793215` (تحذيرات PyInstaller غير المؤثرة على `pikepdf.pdfa` و`onnxruntime.quantization` ظهرت في السجل لكن البناء اكتمل والتحقق نجح). لم يُرفع شيء إلى Hugging Face ولم تُجرَ commit كما هو مطلوب.

### 3.6 حدود وشفافية

- **الـ holdout:** كتاب واحد (11 صفحة: 3 dev و8 test؛ 73 و192 سطراً)، وتسمياته مدقّقة بصرياً بواسطة وكيل ذكاء اصطناعي (مع `independent_human_validation: false`) وليست تحققاً بشرياً مستقلاً؛ التباين عالٍ ولا يمكن تعميم الأرقام على كتب/خطوط أخرى بثقة.
- **نظرات متعددة إلى `holdout_test`:** استُخدم `holdout_test` في التقييم النهائي لعدة مرشحين قبل الحسم (v3 0.835%، Ensemble 0.821%، soup25 FP32 0.807%) ثم للتحقق من التكميم (FP16w/INT8 0.800%). اختيار α للـ soup جرى على dev/synth/polish/stress فقط دون النظر إلى test، لكن تكرار النظر إلى test (192 سطراً) يزيد خطر المبالغة في التقدير ويُفصح عنه صراحة.
- **`dev` صغير (73 سطراً / 5,153 محرفاً)** واستُخدم في اختيار الحفظ أثناء Stage 1/2 (`extra_val_weight=0.5`)، لذا أي فارق صغير مثل 0.019 نقطة مئوية قد يكون ضجيجاً.
- **`stress_holdout` اصطناعي** وغير موزّع طبيعياً؛ ومجموعات `synth` مولّدة آلياً. `data/v3_clean` يضم تسميات توافق مشتقة من نماذج سابقة (replay) وأسطر PDF حقيقية متحقق منها آلياً ضد طبقة النص المدمجة (449 سطراً من 6 ملفات فقط؛ ملفان رُفضا بسبب عكس/ترميز مشوّه).
- **TTA/Ensemble/self-training:** TTA بلا مكسب مع تكلفة ×3، Ensemble بلا نشر مع تكلفة ×2، وself-training الإضافي غير منفّذ تجنباً لتضخيم الأخطاء.
- **التحقق البشري المستقل (20–30% من الـ holdout)** غير متاح حالياً؛ لا تدّعي هذه النسخة وجوده.

> جميع الملفات الخام للأرقام محفوظة في `runs/v3_clean_long/` (`eval_valonly.json`، `eval_test_final.json`، `eval_ensemble_valonly.json`، `eval_ensemble_test.json`، `eval_soup_valonly.json`، `eval_test_soup25.json`، `eval_final_all.json`، `error_taxonomy_v3*.json/.md`، سجلّات التدريب والتقييم).

---

## 4) إعادة الإنتاج المختصر

```powershell
# P0: إعادة التقييم المصحّحة وتحليل الأخطاء
.venv-train\Scripts\python.exe train\eval_clean_v2.py --out-json runs\v2_clean_short\eval_results.json `
  --model v1=checkpoints\v1.onnx --model v2_final=runs\v2_final\v2.onnx `
  --model new_fp32=runs\v2_clean_short\sirag_ocr_v2_clean_fp32.onnx `
  --model new_fp16w=runs\v2_clean_short\sirag_ocr_v2_clean_fp16w.onnx `
  --model new_int8=runs\v2_clean_short\sirag_ocr_v2_clean_int8.onnx
.venv-train\Scripts\python.exe train\error_taxonomy.py `
  --model v2_final=runs\v2_final\v2.onnx --model deployed=runs\v2_clean_short\sirag_ocr_v2_clean_fp16w.onnx `
  --datasets holdout_dev holdout_test synth_val_clean polish_val_clean stress_holdout `
  --out-json runs\v2_clean_short\error_taxonomy.json --out-markdown runs\v2_clean_short\error_taxonomy.md

# P2: staging v3 + إعادة تسمية replay + PDF حقيقي + تجميع الحزمة
.venv-train\Scripts\python.exe train\build_v3_data.py --out data\v3_staging --stress-out data\v3_holdout_stress `
  --block-holdout data\v2_holdout_audited\dev data\v2_holdout_audited\test
.venv-train\Scripts\python.exe train\consensus_replay.py --src data\v2_clean\real_replay --out data\v3_staging\real_replay `
  --model v1=checkpoints\v1.onnx --model v2_final=runs\v2_final\v2.onnx `
  --model clean=runs\v2_clean_short\sirag_ocr_v2_clean_fp16w.onnx --anchor v2_final `
  --block-holdout data\v2_holdout_audited\dev data\v2_holdout_audited\test `
  --cache-json runs\v3_clean\consensus_predictions.json `
  --out-manifest data\v3_staging\real_replay_manifest.json --overwrite
.venv-train\Scripts\python.exe train\extract_pdf_lines.py --pdf-dir "File Tisting" --out data\v3_staging\pdf_real_train `
  --model v2_final=runs\v2_final\v2.onnx --model clean=runs\v2_clean_short\sirag_ocr_v2_clean_fp16w.onnx `
  --pages-per-pdf 30 --skip-first 14 --random-pages --max-edit-ratio 0.03 --min-conf 0.78 `
  --keep-per-pdf 300 --max-total 1400 --seed 20261228
.venv-train\Scripts\python.exe train\build_v3_pack.py --base data\v2_clean --staging data\v3_staging --out data\v3_clean `
  --block-holdout data\v2_holdout_audited\dev data\v2_holdout_audited\test data\v3_holdout_stress --overwrite

# P1: تدريب v3 (Stage 1 ثم Stage 2)
.venv-train\Scripts\python.exe train\reader.py --base runs\v2_final\sirag_ocr_v2_fp32.safetensors `
  --data data\v3_clean\synth_train data\v3_clean\polish_train data\v3_clean\real_replay `
  data\v3_clean\tashkeel_train data\v3_clean\hard_mixed_train data\v3_clean\synth_extra_train `
  data\v3_clean\pdf_real_train data\v3_clean\negatives `
  --val-data data\v3_clean\synth_val --extra-val data\v2_holdout_audited\dev --extra-val-weight 0.5 `
  --d 384 --heads 6 --layers 6 --line-height 64 --epochs 12 --lr 6e-5 --warmup-steps 100 `
  --max-pixels 24576 --grad-accum 4 --ema-decay 0.998 --amp --seed 42 `
  --out runs\v3_clean_long\sirag_ocr_v3_stage1_fp32.onnx --name v3clean_stage1
.venv-train\Scripts\python.exe train\reader.py --base runs\v3_clean_long\sirag_ocr_v3_stage1_fp32.safetensors `
  --data data\v3_clean\tashkeel_train data\v3_clean\hard_mixed_train data\v3_clean\synth_extra_train `
  data\v3_clean\pdf_real_train data\v3_clean\real_replay data\v3_clean\polish_train data\v3_clean\negatives `
  --val-data data\v3_clean\synth_val --extra-val data\v2_holdout_audited\dev --extra-val-weight 0.5 `
  --d 384 --heads 6 --layers 6 --line-height 64 --epochs 3 --lr 2.5e-5 --warmup-steps 50 `
  --max-pixels 24576 --grad-accum 4 --ema-decay 0.998 --amp --seed 42 `
  --out runs\v3_clean_long\sirag_ocr_v3_stage2_fp32.onnx --name v3clean_stage2

# P3/P4: soup + تكميم + تقييم نهائي + تحليل أخطاء
.venv-train\Scripts\python.exe train\model_soup.py `
  --model runs\v2_final\sirag_ocr_v2_fp32.safetensors:0.75 `
  --model runs\v3_clean_long\sirag_ocr_v3_stage1_fp32.safetensors:0.25 `
  --out runs\v3_clean_long\soup_v3_25.onnx --name v3soup25
.venv-train\Scripts\python.exe train\quantize.py --src runs\v3_clean_long\soup_v3_25.onnx `
  --out runs\v3_clean_long\sirag_ocr_v3_soup_fp16w.onnx --mode fp16w --version v3-clean-fp16w
.venv-train\Scripts\python.exe train\quantize.py --src runs\v3_clean_long\soup_v3_25.onnx `
  --out runs\v3_clean_long\sirag_ocr_v3_soup_int8.onnx --mode int8 --version v3-clean-int8
.venv-train\Scripts\python.exe train\eval_clean_v2.py --out-json runs\v3_clean_long\eval_final_all.json `
  --model v2_final=runs\v2_final\v2.onnx --model v3_soup_fp32=runs\v3_clean_long\soup_v3_25.onnx `
  --model v3_soup_fp16w=runs\v3_clean_long\sirag_ocr_v3_soup_fp16w.onnx `
  --model v3_soup_int8=runs\v3_clean_long\sirag_ocr_v3_soup_int8.onnx `
  --datasets holdout_dev holdout_test synth_val_clean polish_val_clean stress_holdout
.venv-train\Scripts\python.exe train\error_taxonomy.py `
  --model deployed_v3_soup=runs\v3_clean_long\sirag_ocr_v3_soup_fp16w.onnx `
  --datasets holdout_dev holdout_test synth_val_clean polish_val_clean stress_holdout `
  --out-json runs\v3_clean_long\error_taxonomy_v3_soup.json `
  --out-markdown runs\v3_clean_long\error_taxonomy_v3_soup.md

# P4: نسخ النموذج المعتمد وإعادة بناء التطبيق والمثبّت (المستجدات في build_models/ و hf_release/ و dist/)
Copy-Item runs\v3_clean_long\sirag_ocr_v3_soup_fp16w.onnx build_models\models\v2.onnx -Force
Copy-Item runs\v3_clean_long\sirag_ocr_v3_soup_int8.onnx build_models\models\v2-int8.onnx -Force
Copy-Item runs\v3_clean_long\sirag_ocr_v3_soup_fp16w.onnx hf_release\models\v2.onnx -Force
Copy-Item runs\v3_clean_long\sirag_ocr_v3_soup_int8.onnx hf_release\models\v2-int8.onnx -Force
Copy-Item runs\v3_clean_long\soup_v3_25.safetensors hf_release\pytorch\v2.safetensors -Force
powershell -ExecutionPolicy Bypass -File packaging\build_sirag_ocr.ps1
```
