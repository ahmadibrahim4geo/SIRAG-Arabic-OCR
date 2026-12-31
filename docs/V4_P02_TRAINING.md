# تقرير P02 — تدريب Reader العربي وإزالة أخطاء القراءة (A14–A22)

**التاريخ:** 2026-12-29  
**النطاق:** الدورة V4 — P02 على نفس المستودع، دون تعديل أوزان v2 المنشورة (`build_models/`، `hf_release/`) ودون إعادة كتابة أي بيانات أصلية.  
**الأوزان الأساس:** `hf_release/pytorch/v2.safetensors` (SHA-256 `6e269faaa28ee867a3a27e692ccaaadcfeda92551896c17340460063e730da75`، وهو soup25 V3 المنشور).  
**المخرجات:** `runs/v4/p02/{pilot_lr6e5,pilot_lr2p5e5,full_lr6e5,soup_trials,candidate}/`، والأدوات `train/{build_v4_data,make_v4_pilot,run_v4_experiment,eval_v4,v4_audit_data}.py`، والبيانات `data/v4_clean/` + `splits.lock.json` + `DATA_PROVENANCE.jsonl`.

---

## 1) ملخص الحالة

| البند | الحالة | الدليل |
|---|---|---|
| A14 نقطة بداية v2 + فحص SHA/metadata | منجز | `runs/v4/p02/full_lr6e5/run_meta.json`، `command.txt` |
| A15–A17 pilots LR 6e-5 و2.5e-5 مع EMA 0.998 | منجز | `runs/v4/p02/pilot_lr6e5/`، `pilot_lr2p5e5/` |
| A18 تدريب full (7 حقب) + اختيار على `synth_val`+`holdout_dev` فقط | منجز، لكن أفضل selection تراجع عن pilot | `runs/v4/p02/full_lr6e5/train.log` |
| A19 قياس DER/الحركات/الأرقام/اللاتينية | منجز | `eval_candidate_dev.json`، `error_taxonomy_dev.json` |
| A20 فحص OCR الخام وpost-processing | جزئي: قياس وتصنيف أخطاء فقط؛ لا تعديل جديد لـpost-processing في هذه الدورة | `error_taxonomy_dev.md` |
| A21 beam/lexicon | لم يُنفّذ (اختياري استرشادي؛ لا دليل) | — |
| A22 FP32 → FP16w/INT8 وتقييم ONNX Runtime | منجز | `runs/v4/p02/candidate/` + `eval_candidate_dev.json` + `eval_test_frozen.json` |
| **بوابة P02 الكمية** | **لم تُجتز** | لا اختبار مغلق جديد؛ التحسن النسبي على المجموعات المتاحة أقل من هدف 15–20%؛ `holdout_test` مستعمل سابقًا وصغير (192 سطرًا)؛ لا مشكول حقيقي بشري |

---

## 2) البيانات المستخدمة (P01)

- `data/v4_clean/`: **46,763** سطرًا (46,343 بلا negatives)، **42,797** نصًا فريدًا، **3,548** سطرًا حقيقيًا من 6 ملفات PDF محلية.
- التدريب الكامل استخدم 16 مجلدًا: `synth_train, polish_train, real_replay, negatives, tashkeel_train, hard_mixed_train, synth_extra_train, pdf_real_train, v4_space_train, v4_tashkeel_train, v4_latin_train, v4_numeric_train, v4_kashida_train, v4_glyph_train, v4_general_train, pdf_real_train_v4` (المجموع 46,714 سطرًا بعد التصفية في السجل).
- التحقق أثناء التدريب: `synth_val` (538) بوزن 1 و`v2_holdout_audited/dev` (73) بوزن 0.5؛ الاختيار = `0.5*strict_cer(synth_val) + 0.5*strict_cer(holdout_dev)`.
- التدقيق (`runs/v4/p01/data_audit.json`): لا تطابق تام/مجرّد/5-gram/صورة بين train وholdout؛ توجد تداخلات 5-gram بين val وبعض بيانات التدريب (معلنة في `docs/V4_P01_DATA.md`). `holdout_test` لم يُستخدم في التدريب ولا في الاختيار.
- قيود معلنة: 3,548 سطرًا حقيقيًا فقط من 6 PDFs (هدف A07 ≥10,000 من ≥30 وثيقة غير محقق)، حقوق ملفات `File Tisting` غير معروفة (محلية فقط، لا إعادة نشر)، مراجعة بشرية مستقلة غير متوفرة.

---

## 3) التجارب الأولية (Pilots)

| التشغيل | LR | الحقب | الزمن | أفضل selection | أفضل epoch | نتيجة dev/synth/stress (strict CER %) |
|---|---:|---:|---:|---:|---:|---|
| `pilot_lr6e5` | 6e-5 | 5 | 401.6s | **0.6918%** | 3 | dev 0.815 / synth 0.724 / polish 0.234 / stress 5.251 |
| `pilot_lr2p5e5` | 2.5e-5 | 5 | 389.7s | 0.74% | — | أبطأ/أسوأ → استُبعد |

- اختير `lr=6e-5` للتدريب الكامل، مع batch grad-accum 4 (417 خطوة/حقبة، 2919 خطوة إجمالًا)، warmup 150، EMA 0.998، `d=384, layers=6, heads=6, line_height=64, max_pixels=24576, seed=42`، AMP على RTX 3060 Ti 8 GB (ذروة VRAM 4039 MB، استغلال 91%، 61°C — `gpu_samples.jsonl`).
- سجل pilot_lr6e5: epoch1 val strict 0.622% extra 0.951%؛ epoch2 0.593/0.893؛ epoch3 0.568/0.815 (الأفضل)؛ epoch4 0.583/0.893؛ epoch5 0.585/0.931.
- زمن حقب التدريب الكامل: 508.0s (أولى) ثم 295.4/248.6/244.6/251.3/247.0/240.7s، إجمالي 2390.2s حتى التصدير.

## 4) التدريب الكامل (7 حقب) — ملاحظة مهمة

| epoch | loss | lr | val strict (raw/ema) | extra (dev) strict (raw/ema) | selection % (ema) | أفضل؟ |
|---:|---:|---:|---|---|---:|---|
| 1 | 0.0711 | 5.87e-5 | 0.585 / 0.573 | 1.087 / 0.873 | **0.7233** | ✅ نعم |
| 2 | 0.0481 | 5.19e-5 | 0.556 / 0.537 | 1.417 / 1.436 | 0.986 | لا |
| 3 | 0.0438 | 4.05e-5 | 0.530 / 0.517 | 2.076 / 1.747 | 1.132 | لا |
| 4 | 0.0413 | 2.72e-5 | 0.517 / 0.522 | 1.999 / 2.057 | 1.290 | لا |
| 5 | 0.0389 | 1.49e-5 | 0.510 / 0.513 | 2.426 / 2.445 | 1.479 | لا |
| 6 | 0.0386 | 6.15e-6 | 0.491 / 0.491 | 2.348 / 2.309 | 1.400 | لا |
| 7 | 0.0379 | 3.00e-6 | 0.500 / 0.498 | 2.484 / 2.445 | 1.472 | لا |

**قراءة صادقة:** الحقب اللاحقة حسّنت `synth_val` (0.573→0.498%) لكنها أدهورت `holdout_dev` الحقيقي (0.873→2.445%)، فأفضل selection بقي عند الحقبة 1 EMA (0.7233%) وهو أسوأ من أفضل pilot (0.6918%). الملف المحفوظ `v4_full_lr6e5.onnx` هو checkpoint الحقبة 1 EMA. سبب محتمل: تكرار/تشابه توزيع التدريب الاصطناعي الكبير مقابل 73 سطر dev فقط، دون قدرة تعميم كافية — وهذا يؤكد فجوة البيانات الحقيقية (A07) لا يُخفيها المتوسط.

## 5) مزج الأوزان (Soup) واختيار المرشح

بعد ملاحظة أن التدريب الكامل وحده لم يتفوق على خط الأساس، جُرّبت 3 أمزجة خطية ثابتة بين `full_lr6e5` و`v2` المنشور (نفس البنية/الأبجدية)، واختير الأمثل على مقياس الاختيار فقط (dev+synth، دون test):

| المرشح | selection % (0.5 dev + 0.5 synth) | dev strict/exact | synth strict/exact | DER synth |
|---|---:|---|---|---:|
| full_lr6e5 (epoch1 EMA) | 0.8035 | 0.873 / 61.64 | 0.734 / 88.66 | 1.135 |
| soup 0.75×v4 + 0.25×v2 | 0.7765 | 0.834 / 65.75 | 0.719 / 89.78 | 1.115 |
| **soup 0.50×v4 + 0.50×v2** | **0.7685** | **0.815 / 68.49** | **0.722 / 91.08** | **1.192** |
| soup 0.25×v4 + 0.75×v2 | 0.8015 | 0.893 / 65.75 | 0.710 / 91.26 | 1.212 |

- **المرشح المجمّد:** `soup 0.50/0.50` → `runs/v4/p02/candidate/v4_candidate_fp32.onnx` + `.safetensors`، ثم `v4_candidate_fp16w.onnx` (المُوصى به أساسي) و`v4_candidate_int8.onnx` (خفيف).
- التشخيص (polish + stress) للمرشحين:
  - soup0p75: polish 0.20 / exact 95.1 / DER 0.99 / num 99.6 / lat 99.6؛ stress 5.08 / exact 55.4 / DER 4.48 / num 96.9 / lat 96.4.
  - soup0p5: polish 0.20 / 95.1 / DER 0.99 / num 99.6 / lat 99.6؛ stress 5.17 / 52.5 / DER 4.60 / num 96.3 / lat 96.4.
- سبب اختيار soup0p5 رغم تفوق soup0p75 قليلًا في stress: قاعدة الاختيار المعلنة مسبقًا هي dev+synth فقط (0.7685 مقابل 0.7765) وexact على dev/synth أعلى؛ stress Diagnostique لا يُختار عليه.
- `freeze_manifest.json` يثبّت الهاشات وتاريخ التجميد ويعلن أن `holdout_test` يُقيَّم مرة واحدة بعد التجميد.

## 6) نتائج المرشح مقابل خط الأساس V2

كل الأرقام strict CER % (أقل أفضل)، Exact % (أعلى أفضل)، DER % (أقل أفضل؛ n/a حيث لا حركات مرجعية):

| المجموعة | v2 المنشور (FP16w) | المرشح FP32 | المرشح **FP16w** | المرشح INT8 |
|---|---|---|---|---|
| `holdout_dev` (73) | 0.912 / 67.12 / DER n/a / num 70.59 / lat 0 | 0.815 / 68.49 / n/a / 70.59 / 0 | **0.815 / 68.49** / n/a / 70.59 / 0 | 0.796 / 68.49 / n/a / 70.59 / 0 |
| `synth_val_clean` (538) | 0.741 / 90.89 / 1.288 / 99.02 / 99.04 | 0.722 / 91.08 / 1.192 / 99.02 / 99.28 | **0.722 / 91.08 / 1.192** / 99.02 / 99.28 | 0.729 / 90.89 / 1.173 / 99.02 / 99.28 |
| `polish_val_clean` (348) | 0.234 / 94.83 / 1.302 / 99.64 / 99.38 | 0.202 / 95.11 / 0.990 / 99.64 / 99.59 | **0.202 / 95.11 / 0.990** / 99.64 / 99.59 | 0.220 / 94.83 / 1.042 / 99.28 / 99.38 |
| `stress_holdout` (316) | 5.549 / 45.25 / 5.035 / 87.41 / 96.36 | 5.168 / 52.53 / 4.618 / 96.26 / 96.36 | **5.164 / 52.53 / 4.602** / 96.26 / 96.36 | 5.177 / 51.90 / 4.602 / 96.26 / 96.36 |
| `holdout_test` (192) — تقييم مجمّد واحد | 0.800 / 64.58 / 0.000 / 37.04 / 0.00 | 0.828 / 65.62 / 0.000 / 37.04 / 0.00 | **0.828 / 65.62 / 0.000** / 37.04 / 0.00 | 0.841 / 65.62 / 0.000 / 37.04 / 0.00 |

- **أرقام `holdout_test`:** تحسن طفيف جدًا في Exact (+1.04 نقطة مئوية) وتراجع طفيف في Strict CER (+0.028 نقطة مئوية، 0.800→0.828)؛ المجموعة صغيرة (192 سطرًا) ومستعملة سابقًا في V3 (معلن في P00)، لذا الفرق ليس دليل تفوق أو انحدار مؤثر. DER 0.000 (6/6 حركات) لا يعني شيئًا إحصائيًا.
- **بلا تنبؤات فارغة** في كل النماذج والمجموعات (`empty=0`)، و`guard all_empty=True`.

### 6.1 فئات الضغط (stress_holdout) — FP16w مقابل v2

| الفئة | n | v2 strict / exact / DER | المرشح FP16w strict / exact / DER |
|---|---:|---|---|
| dark_header | 48 | 0.783 / 70.83 / 1.508 | 0.744 / 72.92 / 1.508 |
| digits_percent | 48 | 3.528 / 39.58 / 4.573 | 2.677 / 56.25 / 3.969 |
| kashida | 32 | 6.977 / 0.00 / 6.487 | 6.395 / 6.25 / 6.242 |
| mixed_latin | 56 | 12.878 / 48.21 / 4.352 | 12.743 / 50.00 / 3.925 |
| styled | 44 | 3.396 / 31.82 / 5.405 | 2.976 / 36.36 / 5.135 |
| tabular | 32 | 2.816 / 50.00 / 4.000 | 1.877 / 68.75 / 4.000 |
| tashkeel | 56 | 4.376 / 58.93 / 6.549 | 4.238 / 64.29 / 5.822 |

تحسن في كل الفئات (CER) وفي exact لمعظمها؛ أكبر مكسب `digits_percent` و`tabular`. `kashida` لا يزال صعبًا (exact 6.25% فقط).

## 7) تكميم ONNX (A22)

- FP32 → FP16-weights: فرق ضئيل جدًا (stress 5.164 مقابل 5.168؛ DER 4.602 مقابل 4.618؛ نفس dev/synth/polish).
- INT8: انحدار صغير (synth 0.729 مقابل 0.722؛ polish 0.220 مقابل 0.202؛ stress 5.177 مقابل 5.164؛ test 0.841 مقابل 0.828) مع سرعة أعلى وحجم 14.42 MB مقابل 24.26 MB (FP16w) و47.74 MB (FP32).
- التصدير عبر `train/quantize.py` مع وسوم الإصدار `v4-candidate-fp16w` / `v4-candidate-int8` (مؤكدة في metadata بواسطة `runs/v4/p07/verify_candidate_cpu.json`).

## 8) تحليل الأخطاء (error taxonomy — FP32)

`runs/v4/p02/candidate/error_taxonomy_dev.{json,md}`:

| المجموعة | strict % | spacing-normalized % | أهم الفئات (عدد التعديلات) |
|---|---:|---:|---|
| holdout_dev | 0.815 | 0.683 | space 12 (28.6%)، punct 11، arabic_letter 9، digit 5، tatweel 5 |
| synth_val_clean | 0.722 | 0.740 | arabic_letter 115، tashkeel 69، digit 36، latin 28، space 28 |
| polish_val_clean | 0.202 | 0.207 | arabic_letter 27، tashkeel 20، space 6، latin 2 |
| stress_holdout | 5.168 | 5.328 | latin 358، tashkeel 341، arabic_letter 248، space 86، tatweel 81، digit 33، punct 35 |

- على `holdout_dev` نسبة كبيرة من الأخطاء مسافات (28.6%)؛ على stress الأخطاء موزعة على latin/tashkeel/letters (فئات متعمّدة الصعوبة).

## 9) لماذا لا تُعلَن بوابة P02؟

1. **لا اختبار مغلق جديد:** `holdout_test` (192 سطرًا) مستعمل في V3؛ النتيجة 0.828% مقابل 0.800% للخط الأساس (فرق ضئيل سلبي في Strict، إيجابي طفيف في Exact) ولا يمكن اعتباره إثبات تفوق.
2. **هدف خفض CER النسبي ≥15–20% غير محقق:** التحسينات النسبية على المجموعات المتاحة: dev 10.6%، synth 2.6%، polish 13.7%، stress 6.9% (والأرقام بلا فترات ثقة على عينات حقيقية صغيرة).
3. **DER على مشكول حقيقي:** لا تتوفر مجموعة تَشْكِيل حقيقية بشرية؛ DER تحسن على `synth_val` 1.288→1.192 (-7.5%) و`polish_val` 1.302→0.990 (-24.0%) وstress 5.035→4.602 (-8.6%)، دون هدف ≥15% على مشكول حقيقي.
4. **حجم البيانات الحقيقية:** 3,548 سطرًا من 6 PDFs فقط دون حقوق معلومة/مراجعة بشرية.
5. **A21 (beam/lexicon) وA20 (تعديلات post-processing):** لم يُنفذا/جزئيان.

## 10) الملفات والهاشات (مختصر — التفاصيل في `freeze_manifest.json` و`release_candidate/manifest.json`)

| الملف | الحجم (بايت) | SHA-256 |
|---|---:|---|
| `runs/v4/p02/full_lr6e5/v4_full_lr6e5.onnx` | 47,736,956 | `99d45d47…107bd0` |
| `runs/v4/p02/full_lr6e5/v4_full_lr6e5.safetensors` | 47,132,624 | `2dec8ce5…0d9943` |
| `runs/v4/p02/candidate/v4_candidate_fp32.onnx` | 47,735,198 | `5bf3a57c…fbb001` |
| `runs/v4/p02/candidate/v4_candidate_fp32.safetensors` | 47,132,616 | `4e303d64…b0f301` |
| `runs/v4/p02/candidate/v4_candidate_fp16w.onnx` | 24,255,575 | `893e0cc2…c5560a6` |
| `runs/v4/p02/candidate/v4_candidate_int8.onnx` | 14,423,943 | `2c85b9df…f8ab1053` |

أوامر إعادة الإنتاج محفوظة في `runs/v4/p02/full_lr6e5/command.txt` و`manifest.json` الخاص بحزمة P07. **لم تُعدَّل** أوزان v2 المنشورة (تحقق الهاش في `verify_candidate_cpu.json` وبانية P07).
