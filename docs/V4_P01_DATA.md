# تقرير P01 — بيانات V4 وفحص التسريب والتتبع (A05–A13)

**التاريخ:** 2026-12-30  
**المخرجات الأساسية:** `data/v4_clean/`، `data/v4_clean/clean_manifest.json`، `splits.lock.json` (ونسخة داخل الحزمة)، `DATA_PROVENANCE.jsonl`، `runs/v4/p01/data_audit.json` + `.md` + `.log`، `runs/v4/p01/build_v4_pack.log`، `runs/v4/p01/build_v4_data.log`، `runs/v4/p01/extract_pdf_lines.log`، `runs/v4/p01/sample_check_deployed.json`. `runs/v4/p01/contamination_extension.json` + `.md` + `.log` (A13 الممتد).

---

## 1) ما أُنجز

### 1.1 الأساس المستعمل دون تعديل
- بدأت الحزمة من `data/v3_clean` (المنتجة في دورة V3، 30,918 سطرًا) بنفس المجموعات والصور (روابط صلبة hard links حيث أمكن؛ المصدر لم يُعدّل). التحقق: بايتات `labels.tsv` لكل مجموعة أساس مطابقة لما في `data/v3_clean` ومنعكسة في `DATA_PROVENANCE.jsonl` و`splits.lock.json`.
- لم تُعدَّل `data/v2_*` ولا `data/v3_*` ولا أي مجموعة تحقق/اختبار.

### 1.2 توليد اصطناعي موجّه من أخطاء V3 (جديد)
- السكربت: `train/build_v4_data.py` — يرسم بـ PySide6/Qt (HarfBuzz) بخطوط عربية مثبتة (20 عائلة)، والتسمية = النص المنطقي المطبوع بعد NFC (ground truth بالبناء).
- استُهدفت مواطن ضعف خط الأساس من `runs/v3_clean_long/error_taxonomy_v3_soup.json`: المسافات/الترقيم، التشكيل الناقص/الجزئي، اللاتينية المختلطة وحالة الأحرف، الأرقام/النسب/الوحدات/التواريخ، الكشيدة/التطويل، والتباسات الحروف (ن/ت، آ/ا...).
- القوالب الجديدة منفصلة عن قوالب `data/v3_holdout_stress`؛ إضافةً إلى حارس 5-gram وفلترة التسمية المطابقة/المجردة من التشكيل لكل مجموعة holdout في مرحلة التجميع.
- المُولَّد: **16,500 سطر** في 7 مجموعات (`v4_space/tashkeel/latin/numeric/kashida/glyph/general_train`)، دخل منها **15,019 سطرًا** إلى الحزمة بعد إسقاط التكرار/التقاطع (تفاصيل في `v4_generation_stats.json` وسجل التجميع).

### 1.3 توسيع أسطر PDF الحقيقية
- السكربت: `train/extract_pdf_lines.py` على مجلد `File Tisting` (6 ملفات PDF عربية مقدَّمة محليًا) بإعدادات: 70 صفحة/PDF، تخطي أول 8، عيّنة صفحات عشوائية ببذرة 20261229، حد تعديل 0.03، ثقة ≥0.78، سقف 400/PDF و2,500 إجمالي.
- التحقق: نموذجان (`v2_deployed` المنشور و`v3_stage1` البحثي) يقارنان نص طبقة PDF؛ المرشحات: 3,343 سطرًا، الرَّفض 2,211 (نسبة تعديل)، المقبول 1,132، بعد السقوف 1,017، بعد حارس V4 والتكرار **826**.
- التوزيع حسب الملف: 515، 239، 228، 148، 2، و0 لملف `كتاب الذكاء الاصطناعي الجغرافي المتقدم` (طبقة النص مشفرة/غير قابلة للاستخراج — رُفض تلقائيًا). المتوسط: نسبة تعديل 0.00834، ثقة 0.9986. التفاصيل في `runs/v4/p01/extract_pdf_lines.log` و`data/v4_staging/pdf_real_train/extract_manifest.json`.

### 1.4 حجم الحزمة النهائية (`data/v4_clean`)

| Split | Rows | Unique | Diacritics | Kashida | Latin | Digits | Width med | Height med |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| synth_train | 12,308 | 12,128 | 7,694 | 515 | 3,979 | 5,817 | 588 | 66 |
| polish_train | 4,493 | 4,446 | 2,010 | 54 | 3,365 | 1,504 | 735 | 61 |
| real_replay | 2,273 | 2,273 | 469 | 8 | 432 | 509 | 617 | 55 |
| negatives (فراغات/ضجيج) | 420 | 1 (نص فارغ) | 0 | 0 | 0 | 0 | 655.5 | 63 |
| tashkeel_train | 3,747 | 3,637 | 3,747 | 1,191 | 1,859 | 1,969 | 690 | 65 |
| hard_mixed_train | 2,751 | 2,748 | 2,751 | 270 | 1,689 | 1,322 | 523 | 65 |
| synth_extra_train | 4,477 | 4,458 | 4,422 | 1,179 | 2,505 | 2,311 | 641 | 65 |
| pdf_real_train (V3) | 449 | 449 | 47 | 0 | 174 | 17 | 1,104 | 53 |
| v4_space_train | 2,500 | 2,498 | 434 | 105 | 807 | 1,186 | 293 | 64 |
| v4_tashkeel_train | 3,191 | 3,187 | 3,191 | 1,029 | 1,021 | 1,407 | 562 | 65 |
| v4_latin_train | 2,498 | 2,444 | 263 | 0 | 2,469 | 1,601 | 469 | 64 |
| v4_numeric_train | 2,000 | 1,998 | 931 | 138 | 267 | 1,763 | 353 | 65 |
| v4_kashida_train | 1,462 | 1,425 | 119 | 1,462 | 523 | 585 | 441.5 | 63 |
| v4_glyph_train | 2,500 | 2,474 | 535 | 122 | 0 | 1,925 | 458 | 64 |
| v4_general_train | 868 | 850 | 100 | 33 | 449 | 523 | 359 | 64 |
| pdf_real_train_v4 (جديد) | 826 | 826 | 78 | 0 | 277 | 81 | 1,104 | 53 |
| **مجموع التدريب** | **46,763** | **42,797 (فريدة عبر الحزمة)** | | | | | | |
| **بدون negatives** | **46,343** | | | | | | | |
| val: synth_val | 538 | 538 | 381 | 23 | 197 | 287 | 638 | 67 |
| val: polish_val | 348 | 348 | 175 | 6 | 250 | 143 | 754 | 61 |

- أسطر حقيقية: **3,548** (2,273 `real_replay` + 449 `pdf_real_train` + 826 `pdf_real_train_v4`)؛ الباقي اصطناعي/سلبيات.
- OOV: **0** في كل المجموعات؛ لا ملفات صور مفقودة؛ لا أسطر TSV مشوّهة (انظر `data_audit.json`).
- تكرار التسميات داخل/عبر مجموعات التدريب: 2,993 تسمية مشتركة بين أكثر من مجموعة تدريب (تمثيل بصري متعدد مقصود/قائم من V2–V3، وليس تسريبًا لأن التسميات نفسها غير موجودة في val/holdout — انظر §2).

## 2) نتيجة حارس التسريب (مستقل، `train/v4_audit_data.py`)

### 2.1 مقابل مجموعات holdout (dev + test + stress)
- **holdout_dev:** 0 تطابق تسمية تام، 0 بعد إزالة التشكيل، 0 سطر بتداخل 5-gram، 0 تطابق صورة (عيّنة 400 صورة/مجموعة) — بعد إصلاح ذاتي: في البناء الأول ظهرت تسميتان `المقدمـــة` في `v4_kashida_train` تطابقان `holdout_dev/p04_00.png`؛ عُدِّل حارس التجميع ليشمل التطابق التام والمجرد من التشكيل لكل holdout، فأُسقطتا (سجل التجميع النهائي: `exact=2` في `v4_kashida_train`) وأُعيد التدقيق فصار التداخل 0.
- **holdout_test:** 0 في كل الفحوص.
- **stress_holdout:** 0 في كل فحوص التدريب (تسمية/مجرد/5-gram/صورة).
- **تحذير معروف (ليس تدريبًا):** مجموعتا التحقق `synth_val` و`polish_val` تشتركان في 11 سطرًا لكل منهما مع `stress_holdout` في 5-grams (بدون تطابق تسمية تام). هاتان مجموعتا اختيار داخلي من V2، و`stress_holdout` تشخيصي فقط؛ نُفصح عن ذلك ولا يُدَّعى استقلال تام.

### 2.2 التشابه الإدراكي (dHash 64-بت ≤ 4 بت) مقابل holdout
- `holdout_dev` و`holdout_test`: **صفر** أزواج.
- `stress_holdout`: 5 أزواج سطحية (3 `synth_extra_train`، 1 `synth_train`، 1 `v4_numeric_train`)؛ فُحصت التسميات يدويًا فوجدت **مختلفة تمامًا** (مثال: `stress_0020` "وتشير الملاحظات إلى ارتفاع المصرية بنسبة 5.2% عام 2016م" مقابل `v3_002229` "وتشير الملاحظات إلى ارتفاع المسلحة بنسبة 27.0% عام 2006م")؛ إذن هي التباسات dHash على سطور متشابهة التخطيط والخط وليست نسخًا. التفاصيل في `runs/v4/p01/data_audit.json` تحت `near_dup_train_vs_holdout`.

### 2.3 التدريب مقابل مجموعات التحقق
- **تطابق تسمية تام:** 0 مع `synth_val` و`polish_val` لجميع مجموعات التدريب.
- **بعد إزالة التشكيل:** تبقى تطابقات قليلة في مجموعات V2/V3 القديمة (مثل 7 في `synth_train` مع `polish_val`، 14 في `real_replay` مع `synth_val`، 3 في `polish_train` مع `polish_val`، 2 في `synth_extra_train` مع `polish_val`، 2 في `tashkeel_train` مع `synth_val`، 1 في `polish_train` مع `synth_val`) ناتجة عن جمل قصيرة/كلمات مشكولة اختلافًا جزئيًا؛ مجموعات V4 الجديدة: **0** مع `polish_val` جميعها، وتطابق واحد فقط في `v4_tashkeel_train` مع `synth_val` — القيم الكاملة في `data_audit.json`.
- **تداخل 5-gram مع مجموعات التحقق:** موجود بكثافة في مجموعات V2/V3/V4 الاصطناعية (مثال `synth_train` 3,768 سطرًا مع `synth_val` و3,217 مع `polish_val`؛ و`polish_train` 3,394 مع `polish_val`؛ و`v4_tashkeel_train` 837 مع `synth_val` و741 مع `polish_val`) لأن `synth_val`/`polish_val` مسحوبتان من نفس توزيع/قوالب التوليد القديم. هذا **قيد معروف** في خط الأساس V3؛ لم نُعدّل مجموعات التحقق حفاظًا على قابلية المقارنة مع خط الأساس، لذا لا تُعد `synth_val`/`polish_val` اختبارًا مستقلًا تمامًا؛ تُستخدم للاختيار فقط مع الإفصاح، والاعتماد النهائي على `holdout_dev`/`holdout_test` (المعزولتين تمامًا) و`stress_holdout` (تشخيصي).

### 2.4 سلامة القفل والتتبع
- `splits.lock.json` يحتوي بصمات (rows، عدد الصور، SHA-256 لـ labels.tsv، بصمة قائمة الصور) لكل مجموعة تدريب/تحقق وholdout؛ فحص التطابق أعاد **0 عدم تطابق**.
- `DATA_PROVENANCE.jsonl`: 32 سجلًا تغطي كل مجموعة + كل PDF مستخرج + holdouts؛ الحالة الحقوقية:
  - اصطناعي V2/V3/V4: مولَّد محليًا من مخزونات مشروع (لا جلب خارجي جديد).
  - `File Tisting/*.pdf`: مقدَّم من المستخدم محليًا، **حقوق النشر غير معروفة** → لا يُعاد توزيعه/نشره؛ للتدريب والتقييم المحلي فقط.
  - holdouts: تقييم فقط. أُضيفت 6 سجلات اصطناعية جديدة في الدورة V4: `synthetic_raster_tables_a32` (3: `data/v4_tables/{train,dev_seen,test_new}`) و`synthetic_raster_layout_a24` (3: `data/v4_layout/{train,val,test}`)؛ كلها مولّدة محليًا وغير مرخّصة للنشر الخارجي قبل موافقة المالك.


### 2.5 تدقيق التسريب الممتد A13 (`eval/audit_contamination.py --v4-pack`)

الأمر: `.venv-train\Scripts\python.exe eval/audit_contamination.py --v4-pack data\v4_clean --v4-out-json runs\v4\p01\contamination_extension.json --v4-out-md runs\v4\p01\contamination_extension.md` (السجل: `runs/v4/p01/contamination_extension.log`؛ الاختبارات: `tests/test_v4_contamination_extension.py` اختبار واحد ناجح في `runs/v4/p01/pytest_v4_contamination_extension.log`، و`tests/test_eval_harness.py -k contamination` اختبار KITAB ناجح في `runs/v4/p01/pytest_audit_contamination.log`).

- **صور كاملة غير معيّنة (كل الصور، بلا sampling):** 46,343 صورة تدريب/تحقق (46,763 صفًا منها 420 negative) مقابل 581 صورة holdout (73 dev + 192 test + 316 stress)؛ **تطابق SHA-256 تام = 0** في كل الأزواج؛ **dHash 64-بت (Hamming ≤ 4) = 0** مع `holdout_dev` و`holdout_test`؛ فقط `stress_holdout` 5 أزواج (3 `synth_extra_train`، 1 `synth_train`، 1 `v4_numeric_train`) هي نفسها المعلنة في §2.2 (تسمياتها مختلفة، التشابه تخطيطي/خطي).
- **ليزنشتاين حرفي (نسبة ≥ 0.90) على التسميات المجردة من التشكيل:** 8,352,588 زوجًا مرشحًا (حصر الطول ضروري رياضيًا لنسبة ≥0.90) → **423 زوجًا ≥0.90** منها **6 أزواج ≥0.95** (الإجمالي عبر جميع الـ holdouts):
  - `holdout_dev`: 9 أزواج كلها من `v4_kashida_train` مقابل `p04_00.png` — كلمات عنوان مفردة بتمديد كشيدة (`المقدمــــة`, `المـقدمـــة`, ...) بنسبة 0.909–0.952 (المجرد من التشكيل لا يزيل الكشيدة؛ التطابق التام المجرد سبق إسقاطه في البناء). تشابه عنوان مفرد، لا نسخ سطر محتوى.
  - `holdout_test`: زوجان من `v4_kashida_train` مقابل `p03_12.png` (`المستخلـــص`، نسبة 0.90).
  - `stress_holdout`: 411 زوجًا (164 `tashkeel_train`، 138 `v4_tashkeel_train`، 88 `synth_extra_train`، 20 `hard_mixed_train`، 2 `v4_space_train`) — جمل قوالب اصطناعية متشابهة بتبديل كلمة/كلمتين (مثل «تظهر نتائج … بوضوح عند مقارنتها بـ … في المناطق الجبلية»)؛ `stress_holdout` تشخيصي وليس اختبارًا نهائيًا.
  - ملاحظة: النسبة على النص المشكول تُسجَّل أيضًا لكل مثال (أمثلة القوالب 0.79–0.80 بعد إزالة التشكيل مقابل ~0.90 مشكولة).
- **سلاسل 3 كلمات مشتركة (فحص حساسية فقط، ليس إثبات تسريب):** `holdout_dev` 5/73 سطرًا، `holdout_test` 3/192، `stress_holdout` 249/316 (عيّنة 25 سلسلة).
- **مصفوفة النسخ بين مجموعات التدريب (تطابق مجرد تام):** 19 زوجًا من مجموعات التدريب تتشارك تسميات مجردة؛ الأبرز `real_replay` × `synth_train` = 1,819 تسمية (المولّد الاصطناعي يعيد استعمال نصوص كتاب حقيقي بتصيير مختلف؛ تكرار داخل التدريب لا تسريب إلى holdout)، `synth_train` × `tashkeel_train` = 964، `tashkeel_train` × `v4_tashkeel_train` = 400، `synth_train` × `synth_extra_train` = 293، `polish_train` × `synth_train` 45/`synth_extra_train` 34/`real_replay` 29. القائمة الكاملة في `contamination_extension.json`.
- **حدود:** الـ holdouts محلية صغيرة (AI-audited/اصطناعية)؛ لا مجموعة خارجية مقفلة محليًا لفحص الصور/النص؛ سلاسل 3 كلمات حساسية فقط ولا تُعدّ دليل تسريب؛ ليزنشتاين على التسميات المطبَّعة فقط وبحصر الطول (لا يُسقط أي مرشح حقيقي عند ≥0.90).

## 3) فحص جودة الرسم (سريع)
- شُغّل النموذج المنشور `build_models/models/v2.onnx` على 30 سطرًا موزعة من كل مجموعة V4 جديدة (`runs/v4/p01/sample_check_deployed.json`):
  - `v4_glyph` 0.68% CER / 76.7% exact، `v4_numeric` 3.85% / 56.7%، `v4_tashkeel` 3.49% / 43.3%، `v4_space` 4.92% / 63.3%، `v4_latin` 8.27% / 50.0%، `v4_kashida` 16.07% / 0%، `v4_general` 15.44% / 56.7%، `pdf_real_train_v4` 1.06% / 53.3%.
  - الأخطاء أعلى من خط الأساس على المجموعات الصعبة (كشيدة/عام) كما هو متوقع لأنها مستهدفة؛ لا يوجد انزياح منهجي يمنع التدريب.

## 4) الفجوات المعلنة (لا ادعاء إنجاز ما لم يتحقق)
- **A05:** سجل المصدر موجود لكل مجموعة/PDF، لكن حقوق PDFs المقدمة من المستخدم غير محددة؛ عُزلت بعدم النشر/إعادة التوزيع.
- **A06:** أُعيد استعمال `train/extract_pdf_lines.py` على وثائق جديدة (70 صفحة/PDF، بذرة مختلفة)؛ لم تُشغَّل `data/build_corpus.py`/`build_real_lines.py`/`align_books.py` لأن قاعدة V3 تستخدم مخرجاتها سابقًا ولم تُطلب إعادة توليدها.
- **A07 (هدف 10,000 سطر حقيقي مرخّص من ≥30 وثيقة):** غير محقق؛ المتاح 3,548 سطرًا حقيقيًا من 6 ملفات PDF + كتاب واحد للـ holdout. الهدف المرحلي للاصطناعي الموجّه (20,000) شبه مكتمل (15,019 موجهة V4 + الموجّه السابق V3 = 10,975 في `tashkeel_train`/`hard_mixed_train`/`synth_extra_train` = 26,000 إجمالًا).
- **A08/A09:** التغطية الاصطناعية تشمل التشكيل الجزئي/الكامل، الكشيدة، اللاتينية، الأرقام، خلفيات داكنة/أنماط/خطوط/تحت خط/ألوان، لكن لم تُضف مسوح حقيقية 150–600 DPI أو ميل/تشوه كتاب أو خط يدوي جديدة.
- **A10:** pseudo-labels: أسطر PDF الحقيقية من طبقة نص مدمجة + تحقق اتفاق نموذجين بثقة ≥0.78 ونسبة تعديل ≤0.03 (وليست مراجعة بشرية)؛ أُسقطت تلقائيًا الملفات ذات الطبقة المعكوسة/المشفّرة.
- **A11:** التقسيم على مستوى المصدر/الوثيقة للـ holdout غير ممكن محليًا (لا توجد وثائق كافية)؛ holdout_dev/test من كتاب واحد بتدقيق AI؛ لا توجد مجموعة اختبار نهائية مغلقة من ≥30 وثيقة مستقلة ولا ≥1,000 سطر مشكول حقيقي.
- **A12:** لا مراجعة بشرية مستقلة؛ جميع فحوص الجودة آلية/بصرية AI ويُفصح عن ذلك.
- **A13:** نُفِّذ التدقيق المحلي في `train/v4_audit_data.py` ثم وُسِّع في `eval/audit_contamination.py --v4-pack` (`runs/v4/p01/contamination_extension.json/.md`): صور SHA-256 + dHash لكل الصور بلا sampling، ليزنشتاين قبل/بعد إزالة التشكيل (423 زوجًا ≥0.90 منها 6 ≥0.95: عناوين كشيدة مفردة في dev/test وقوالب stress)، سلاسل 3 كلمات للحساسية، ومصفوفة نسخ بين مصادر التدريب. يُفصح عن النتائج أعلاه؛ لم تُفحص مصادر خارجية/بنك KITAB الكامل محليًا (الاختبارات فقط) ولا توجد مجموعة اختبار مغلقة ≥30 وثيقة؛ تبقى المراجعة البشرية والترخيص بندين مفتوحين.

## 5) أوامر إعادة الإنتاج
```powershell
# 1) توليد V4 اصطناعي (16,500 سطر)
.venv-train\Scripts\python.exe train\build_v4_data.py --out data\v4_staging --scale 1.0 --seed 20261229
# 2) استخراج أسطر PDF موسّع (1,017 مقبول)
.venv-train\Scripts\python.exe train\extract_pdf_lines.py --pdf-dir "File Tisting" --out data\v4_staging\pdf_real_train `
  --model v2_deployed=build_models\models\v2.onnx --model v3_stage1=runs\v3_clean_long\sirag_ocr_v3_stage1_fp32.onnx `
  --pages-per-pdf 70 --skip-first 8 --random-pages --max-edit-ratio 0.03 --min-conf 0.78 --keep-per-pdf 400 --max-total 2500 --seed 20261229
# 3) تجميع الحزمة مع الحارس
.venv-train\Scripts\python.exe train\build_v4_pack.py --base data\v3_clean --staging data\v4_staging --out data\v4_clean `
  --block-holdout data\v2_holdout_audited\dev data\v2_holdout_audited\test data\v3_holdout_stress --overwrite
# 4) تدقيق مستقل
.venv-train\Scripts\python.exe train\v4_audit_data.py --pack data\v4_clean --out-json runs\v4\p01\data_audit.json --out-md runs\v4\p01\data_audit.md
# 5) مجموعة pilot (4,800 سطرًا)
.venv-train\Scripts\python.exe train\make_v4_pilot.py --src data\v4_clean --out data\v4_pilot --lines 4800 --seed 42
# 6) التدقيق الممتد A13 (صور/ليزنشتاين/سلاسل قصيرة/نسخ بين المصادر)
.venv-train\Scripts\python.exe eval\audit_contamination.py --v4-pack data\v4_clean --v4-out-json runs\v4\p01\contamination_extension.json --v4-out-md runs\v4\p01\contamination_extension.md
```
