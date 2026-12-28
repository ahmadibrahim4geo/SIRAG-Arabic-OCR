# SIRAG-Arabic-OCR v2.onnx — خطة التدريب التكميلي وحزمة البيانات ومعيار القياس المعزول

> **الهدف:** رفع دقة القارئ العصبي (`SIRAG-Arabic-OCR v2.onnx` — بنية `CNN + Transformer + CTC` بـ `11.8M` معامل، ارتفاع سطر `64px`، بدون تغيير حجم أو سرعة تشغيل CPU في النسخة المحمولة) لسد الفجوات العصبية المُشخَّصة عملياً على ملفات الاختبار الحقيقية (`File Tisting`) مع الحفاظ على صفر تراجع في نصوص التراث والموسوعات.

---

## 1. قرار بيئة التدريب (محلياً على RTX 3060 Ti vs سحابياً)

- **العتاد المحلي المتاح:** `NVIDIA GeForce RTX 3060 Ti (8 GB VRAM, Driver 610.88, CUDA 13.3)`.
- **متطلبات النموذج:** نموذج `Reader` (`d=384, layers=6, heads=6, line_height=64`) مع `--amp` و`--max-pixels 24576` يستهلك **~3.2–4.0 GB VRAM فقط**.
- **القرار الموصى به:** **التدريب محلياً بالكامل على كارت RTX 3060 Ti** داخل بيئة معزولة `.venv-train` (`Python 3.12 + PyTorch CUDA + train/requirements.txt`) بدون الحاجة لـ Colab أو قيود جلسات Kaggle.
  - **ملاحظة Windows:** حزمة `Pillow` على Windows غالباً تأتي بدون `libraqm`، لذلك يستخدم سكربت `train/build_v2_dataset.py` محرك **PySide6 Qt (`QTextLayout` / Windows DirectWrite + HarfBuzz)** لتوليد سطور عربية اصطناعية بتشكيل وترابط خطوط Windows الحقيقية (`Traditional Arabic`, `Simplified Arabic`, `Sakkal Majalla`, `Calibri`, `Arial`, `Amiri`, `Aldhabi`, `Uthmanic`) بدقة 100% ومطابقة كاملة لملفات Word/PDF العربية.
  - مع ذلك، يمكن تشغيل نفس حزمة البيانات (`train_v2/` + `val_v2/` + `holdout_bench_v2/`) على Google Colab / Kaggle T4 بنفس الأمر دون أي تعديل.

---

## 2. الفجوات العصبية المستهدفة (Track B) المستخرجة من التشخيص العملي

| الفجوة العصبية (Track B) | الدليل العملي في `File Tisting` | النسبة المستهدفة في حزمة التدريب |
| :--- | :--- | :---: |
| **1. تراكب اللام والميم (`لم / المـ`) و(`لح/لج/لخ/في`) في `Traditional Arabic`** | رسالة الدكتوراه (`p.96, 100, 145, 220`): `امدارين/املدارين`، `امُنخفضات/املُنخفضات`، `امُناخ`، `امطر`، `امصريَّة` (>50% من أخطاء الرسالة!) | **30%** |
| **2. النصوص العربية الممزوجة بمصطلحات إنجليزية/تقنية (`Mixed BiDi`)** | تقرير المجلس الأعلى للجامعات (`p.16, 28`) والموسوعة (`p.80, 250`): `LinkedIn Learning`→`inkedln earning)`، `Pluralsight`→`Puralsigh`، `IBM Watson`→`JBM Watson`، `NumPy`→`NuPy`، `Sognefjord`→`Sognefford` | **22%** |
| **3. التسطير المتصل والمتقطع + الخط العريض والمائل (`Bold/Italic/Underline`)** | رسالة الدكتوراه (`p.96, 145`) وتقرير المجلس (`p.28`): `العلمي`→`العطمي`، `التعليمية`→`التعطيمية`، `تميّز`→`تمَكيُز`، وتشويش السطر تحت الأرقام | **16%** |
| **4. التشكيل الكثيف والخط القرآني/العثماني مع الكشيدة والحبر الملون/الأحمر** | رسالة الدكتوراه (`p.5` آية إبراهيم) وكتابي الصف السادس والتاسع (`p.18, 42, 55`): ضياع حروف مع الكشيدة الطويلة وتباين الأحمر/الأخضر/الأبيض على خلفية داكنة | **16%** |
| **5. خلايا الجداول الضيقة والأرقام العربية-الهندية والكسور والنسب** | جداول الرسالة (`p.96, 104, 109`): `١٤٫٠`→`١٤٠٠`، فواصل عشرية، نسب مئوية `%`، ومقاييس الخرائط `1:250,000` | **10%** |
| **6. عينات تثبيت التراث والموسوعات (Anti-Forgetting Replay)** | سطور من الموسوعة وكتب التراث/الهنداوي لمنع أي نسيان كارثي (`Catastrophic Forgetting`) لأداء `v1.onnx` الممتاز | **6%** |

---

## 3. تصميم مجموعة الاختبار المعزولة (`Hold-out Benchmark v2`)

لضمان قياس **التحسن الحقيقي بالأرقام** بدون أي تسرب (`Zero Data Leakage`):

1. **العزل على مستوى الصفحات (Page-level Isolation):**
   - تُعزل **صفحات اختبار ثابتة ومغلقة** من كل عائلة وثائقية في `File Tisting` قبل توليد أو قص أي سطر تدريبي:
     - **الموسوعة الجيومورفولوجية (`searchable.pdf`):** الصفحات `[4, 80, 140, 250, 350]` (مسرد ثنائي + عمودين + خرائط + مراجع إنجليزية).
     - **رسالة الدكتوراه المشكّلة (`anbar_files_phd_thesis_2015.pdf`):** الصفحات `[5, 96, 100, 104, 109, 145, 180, 220]` (تشكيل قرآني + `Traditional Arabic` + جداول + خرائط).
     - **جغرافيا الصف السادس (`الجغرافيا ج1 الصف السادس.pdf`):** الصفحات `[18, 42, 55]`.
     - **جغرافيا الصف التاسع (`الجغرافيا ج2 الصف التاسع.pdf`):** الصفحات `[10, 32, 58]`.
     - **تقرير المجلس الأعلى للجامعات (`Guidelines-for-AI-Usage-Controls.pdf`):** الصفحات `[5, 16, 28, 40]`.
2. **حجم المعيار المعزول (`holdout_bench_v2`):**
   - **300–450 سطراً حقيقياً** مقصوصة بدقة ومراجعة بشرياً (`labels.tsv`) موزعة بالتساوي على العائلات الخمس + **500 سطر اصطناعي معزول بنصوص وخطوط غير مستخدمة في التدريب**.
   - **بوابة منع التسرب (`5-gram Leak Gate`):** يُرفض تلقائياً أي سطر تدريبي يتشارك 5 كلمات متتالية (`base_text 5-gram`) مع أي سطر في `holdout_bench_v2` أو مجموعات KITAB.
3. **مقاييس القبول قبل اعتماد `v2.onnx` ودمجه في EXE أو رفعه على Hugging Face:**
   - **Strict CER (بالتشكيل الكامل):** انخفاض ملموس لا يقل عن **-40% نسبياً** على صفحات الرسالة المشكّلة، و**≤ 1.5%** على كتابي التعليم الأساسي وتقرير المجلس.
   - **No-Tashkeel CER و Base CER:** تحسّن واضح في كل العائلات الخمس، مع **تراجع = 0.00% (أو ≤ +0.10 pp)** على الموسوعة والتراث.
   - **Stacked-`الم` Accuracy:** ارتفاع دقة كلمات `الم...` في `Traditional Arabic` من ~45% إلى **≥ 97%**.
   - **Mixed-Latin Token Accuracy:** ارتفاع دقة المصطلحات الإنجليزية الممزوجة (`ALEKS`, `IBM Watson`, `NumPy`, `ArcGIS`, `Sognefjord`) إلى **≥ 95%**.
   - **التكميم (`FP16w` و `INT8`):** فارق `≤ 0.02% CER` بين `v2-fp32.onnx` و `v2.onnx (fp16w)` و `v2-int8.onnx`.

---

## 4. خطوات التنفيذ العملية (أوامر جاهزة)

### الخطوة 1: إنشاء بيئة التدريب المعزولة `.venv-train` مع PyTorch CUDA
```powershell
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-train\Scripts\python.exe -e ".[data,train]"
uv pip install --python .venv-train\Scripts\python.exe PySide6
```

### الخطوة 2: توليد حزمة البيانات الاصطناعية المستهدفة + استخراج قصاصات المعيار المعزول
```powershell
# 1) توليد بيانات التدريب والتحقق المستهدفة لـ v2 عبر محرك Windows DirectWrite/Qt (بدون حاجة لـ libraqm)
.venv-train\Scripts\python.exe train\build_v2_dataset.py generate-synth --out data\v2_pack --train-count 25000 --val-count 1500

# 2) استخراج قصاصات السطور من صفحات Hold-out المعزولة لمراجعتها وتقييم v1 مقابل v2
.venv-train\Scripts\python.exe train\build_v2_dataset.py extract-holdout --pdf-dir "File Tisting" --out data\v2_pack\holdout_real
```

### الخطوة 3: التدريب التكميلي (Warm-Start من أوزان v1)
```powershell
# تنزيل/استخدام نقطة البداية v1.safetensors ثم التدريب التكميلي بمعدل تعلم منخفض + EMA + AMP
.venv-train\Scripts\python.exe train\reader.py `
  --base checkpoints\v1.safetensors `
  --data data\v2_pack\synth_train `
  --val-data data\v2_pack\synth_val `
  --extra-val data\v2_pack\holdout_real `
  --d 384 --heads 6 --layers 6 --line-height 64 `
  --epochs 12 --lr 1.5e-4 --warmup-steps 300 --max-pixels 24576 --grad-accum 4 `
  --ema-decay 0.998 --amp `
  --out runs\v2\sirag_ocr_v2_fp32.onnx --name v2
```

### الخطوة 4: التكميم ومقارنة `v1.onnx` مقابل `v2.onnx` بالأرقام
```powershell
.venv-train\Scripts\python.exe train\quantize.py --src runs\v2\sirag_ocr_v2_fp32.onnx --out runs\v2\v2.onnx --mode fp16w --version v2
.venv-train\Scripts\python.exe train\quantize.py --src runs\v2\sirag_ocr_v2_fp32.onnx --out runs\v2\v2-int8.onnx --mode int8 --version v2-int8
.venv-train\Scripts\python.exe train\build_v2_dataset.py eval-compare `
  --benchmark data\v2_pack\holdout_real `
  --v1 build_models\models\v1.onnx `
  --v2 runs\v2\v2.onnx
```

---

## 5. حالة التنفيذ الفعلي — المرحلة P1 (2026-12-27)

> هذا القسم يوثّق ما نُفِّذ فعلياً بأرقام مقاسة، وليس أهداف الخطة أعلاه. التفاصيل الكاملة والجداول والحدود في قسم **Local v2 Clean-Pack and Audited-Holdout Checks** داخل [`BENCHMARKS.md`](../BENCHMARKS.md).

- **حزمة التدريب المنظفة:** `train/clean_v2_pack.py` يبني `data/v2_clean` من `data/v2_pack` دون تعديل الأصل: استُبعد `pdf_mixed_detox` كاملاً (1,200 صورة بيضاء فارغة رغم وجود تسميات نصية)، وأُزيلت عيوب تباعد اللاتينية، وحُدّدت التكرارات، وأنشئت 420 عينة سلبية فارغة التسمية، وطُبّقت بوابة 5-gram (`2,157` 5-gram من `dev`+`test`؛ `0` صف محجوب). الحصيلة: `20,357` صف تدريب (`19,937` بدون السلبيات) و`538`+`348` صف تحقق.
- **holdout مدقّق:** `train/build_holdout_audited.py` + `data/v2_holdout_audited`: كتاب «الصناعات الحرفية في العراق» (SHA-256 `7a043ad88186284a707f877bb0e46363e0fa26271fdbe1a23591a557c75425c5`)، `dev` = الصفحات 4–6 (73 سطراً) و`test` = الصفحات 3، 8، 10، 14، 16، 18، 19، 22 (192 سطراً / 14,499 محرفاً). استُبعد 13 صفاً وصُحّح 46 صفاً موثقاً في `audit/audit_corrections.json`.
- **حدود التدقيق:** التدقيق البصري أجراه وكيل برمجي (OpenCode / DeepSeek V4.1 Flash) بمراجعة كل قصّة سطر مقابل الـ PDF، و`independent_human_validation: false` في `manifest.json`. التسميات ليست حقيقة أرضية مدققة بشرياً مستقلاً، والنطاق كتاب واحد و8 صفحات اختبار فقط. مسافات الفواصل المطبوعة مثل `:-` حُفظت كما في المطبوع.
- **تدريب قصير موثق:** 3 حقب من `checkpoints/v1.safetensors` على `data/v2_clean` (CUDA + AMP + EMA، 594 خطوة محسّنة، مرور واحد كامل لكل حقبة، `extra_val_weight 0.5` على `dev`). النتيجة عبر ONNX Runtime CPU (`train/eval_clean_v2.py`): `v2_final` هو الأفضل على holdout `test` (`0.855%` Strict CER مقابل `1.104%` لـ `v1`) وعلى `dev` (`0.931%`)، بينما حقق تدريب P1 القصير `1.014%` على `test` و`1.320%` على `dev` — تفوّق على `v1` لكنه لم يتجاوز `v2_final`. FP16w يطابق FP32 وINT8 ضمن `≤0.039` نقطة مئوية.
- **تحديث لاحق (نفس اليوم 2026-12-27):** قرار المالك الصريح استبدل `models/v2.onnx` آنذاك بنموذج إعادة التدريب المنظّف (`1.014%` test)، ثم نُفِّذت دورة تحسين v3 كاملة (P0–P4) واعتُمد مزيج أوزان `75% v2_final + 25% v3_stage1` (Soup) بعد أن تجاوز `v2_final` على كل المجموعات (`0.807%` test، `0.912%` dev). التفاصيل الكاملة والتدقيق والحدود في [`docs/V3_IMPROVEMENT_REPORT.md`](../docs/V3_IMPROVEMENT_REPORT.md) و[`BENCHMARKS.md`](../BENCHMARKS.md).
