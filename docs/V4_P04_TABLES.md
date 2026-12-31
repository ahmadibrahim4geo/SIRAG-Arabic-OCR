# تقرير P04 — الجداول المركبة والأشكال (دورة V4)

**التاريخ:** 2026-12-30  
**المرجع:** `SIRAG_ARABIC_OCR_MASTER_DEVELOPMENT_PLAN_V4_AR.md` — P04 (A29–A36)  
**حالة البوابة:** **لم تُجتز** — أُنجز المسار الهندسي أولًا + A34 بتحقق Word حقيقي + A35/A36 بأصول مستقلة وside-car اختياري + A31 مقارنة مرجعية على 400 جدول dev (V4 Heatmap 93.75% exact/TEDS 98.44؛ SLANeXt wired 91.25%/97.90؛ SLANeXt wireless 88.5%/97.65؛ Table Transformer 30.25%/84.78؛ SLANet+ القديم 79.5%/95.60) + A32 مدونة اصطناعية 6,100 جدول + A33 تدريب/تقييم نموذج البنية وOCR الخلايا على اصطناعي، لكن R-001/جداول حقيقية 300–500 مرخّصة/مراجعة بشرية غير متوفرة؛ كما أن نموذج A33 أضعف من SLANet+ في الجداول بلا خطوط وغير مدمج في خط الإنتاج الافتراضي، ومرشحو A31 (خاصة SLANeXt 365MB و2.26 ثانية/جدول CPU) لم يُدمجوا كاستدلال ثانٍ قبل تقييم حقيقي (v2 غير ممسوس).

---

## 1) ملخص حالة البنود

| البند | الحالة | الدليل |
|---|---|---|
| A29 فصل البيانات/التخطيط/الاستمارات + هندسة PDF | منفّذ للمتجهي الصلب | `book/digital_tables.py`، `book/analyze.py`، `tests/test_digital_tables.py`، `test_analyze_digital_tables.py`، تقرير `runs/v4/p04/benchmark/report.md` |
| A30 شبكة canonical + spans/حدود/تظليل/عرض أعمدة/رفض overlap | منفّذ | `book/table_grid.py` (تحقق كامل `validate()`)، `tests/test_table_grid.py` |
| A31 مقارنة مرشحي SLANeXt / Table Transformer | **منفّذ (تقييم مرجعي على dev؛ غير مدمج افتراضيًا)** | `runs/v4/p04/a31_candidates/{report.md,report.json}` على 400 جدول `dev_seen`: V4 93.75% exact/TEDS 98.44/cellF1 98.38/52ms؛ SLANeXt wired 91.25%/97.90/98.18/2261ms؛ SLANeXt wireless 88.5%/97.65/98.34/2262ms؛ Table Transformer 30.25%/84.78/86.57/189ms؛ SLANet+ القديم 79.5%/95.60/96.29/21ms؛ تثبيت مراجعات/رخص/هاشات وأحجام في `a31_slanex/*_meta.json` و`a31_table_transformer/report.json` |
| A32 بيانات تدريب ≥5,000 جدول + 300–500 حقيقي | **جزئي/غير محقق** | مدونة اصطناعية **6,100 جدول** (5,200 تدريب/400 تطوير/500 اختبار بقوالب جديدة، 19/14 قالبًا، فصل قوالب تام) في `data/v4_tables/` + `train/build_v4_tables.py` + `manifest.json` + 3 سجلات في `DATA_PROVENANCE.jsonl`؛ **300–500 جدول حقيقي مرخّص وموسوم ما زال غير متوفر** (طلب المالك: `docs/V4_OWNER_REQUESTS_AR.md`) |
| A33 تدريب بنية/OCR خلايا | **منفّذ ومُقيَّم على اصطناعي (غير مدمج في الافتراضي)** | `train/v4_table_structure_model.py` + `train/train_v4_table_structure.py` → `runs/v4/p04/table_structure/best.pt` (epoch 9، اختيار على `dev_seen` فقط)؛ تقييم بنية على `test_new` (`runs/v4/p04/a33_structure/`: TEDS 97.29 مقابل SLANet+ 93.91، exact 89.0% مقابل 62.6%)؛ OCR خلايا + object-to-cell + نقل أرقام (`runs/v4/p04/a33_cells/`)؛ اتجاه/قطبية (`direction_polarity.json`)؛ 4 اختبارات `tests/test_v4_table_structure.py` |
| A34 تمرير الجدول إلى Word/HTML/Excel + gridSpan/vMerge/عروض/RTL/LTR/أرقام/خلايا فارغة/غير مقروءة | **منفّذ ومُتحقق منه** | `book/table_export.py`، `export.py`، `spatial_layout.py`، `convert.py`، `cli.py`؛ Word COM في `runs/v4/p04/a34_word_check/` |
| A35 حفظ الرسوم/الأشكال/الخرائط كأصول مستقلة (XObject/mask/vector) | **منفّذ ومُختبر على اصطناعي** | `book/digital_figures.py` + تكامل `analyze.py`/`convert.py`/`export.py`/`spatial_layout.py`/`epub.py`/`layout_fidelity.py`؛ `runs/v4/p04/a35_a36_check/report.json`؛ 18 اختبار A35/A36 |
| A36 استخراج مستقل للرسوم (نص مرئي/legend/scale) | **منفّذ (نص مرئي فقط) + side-car اختياري** | `book/figure_data.py`، `convert(..., figure_data=True)`، `--figure-data`، `book.figures.json`؛ القيم المرصودة فقط ولا اختراع/استنتاج |
| بوابة P04 | **لم تُجتز** | R-001 ومجموعة ذهبية/جداول حقيقية مرخّصة وeval/tables الموسّع غير متوفرة |

---

## 2) الاستخراج الهندسي (A29/A30)

- **`book/digital_tables.py`** يقرأ تدفق محتوى PDF بمفسّر حالة رسومية بسيط ليجمع:
  - الخطوط الأفقية/الرأسية المرسومة (strokes) والمستطيلات الرفيعة المملوءة,
  - مستطيلات تظليل الخلايا (لون RGB)،
  - ثم يدمج الخطوط المتعامدة/المتواصلة ويبني مكوّنات مغلقة ذات شبكة مستطيلة كاملة.
- يبني شبكة `rows × cols` قانونية، يدمج الفتحات المتجاورة عند غياب الحد الفاصل (رؤوس/عناوين/صفوف سفلية)، يرفض أي دمج غير مستطيل أو span خارج الحدود، ويحتفظ بالخلايا الفارغة كخلايا حقيقية.
- **فصل الإطارات:** الإطارات/الإطارات الزخرفية التي لا تشكّل شبكة خلايا بيانات تُصنّف `layout_frames` منفصلة عن الجداول؛ الاستمارات الفارغة الشبكية تبقى جدولًا من نوع `form`.
- **النص:** يُقرأ من مربعات حروف PDFium (char boxes) ويُسند إلى الخلايا هندسيًا؛ تُستعاد الكلمات بفواصل فروق مربعات glyphs، ويُعاد بناء النص المنطقي RTL/LTR (عكس رموز/كلمات، مرآة الأقواس، أرقام/فواصل مثل `.,:/%`، تشكيل) دون OCR.
- **العقد الهندسي:** `GridCell.row/col` بترتيب بصري (صفوف من أعلى لأسفل، أعمدة من اليسار لليمين، العمود 0 هو الأيسر)؛ `TableGrid.to_legacy_rows()` يخرج صفوفًا من اليمين لليسار لتوافق `Asset.cells` القديم. اتجاه الخلية الرقمية يورث اتجاه الجدول، واللاتينية البحتة `ltr`، والعربية `rtl`.
- **التكامل في `analyze.py`:** يعمل الاستخراج الهندسي للجداول لكل PDF رقمي (`source is not None and not source.scan`) حتى لو كان `hybrid_digital=False`؛ تُقاس الإحداثيات إلى بكسل الصفحة، وتُزال اكتشافات النص الرقمي المكررة داخل الجداول، وتُتخطى مناطق الجداول من كاشف التخطيط. تُحفظ الشبكة القانونية في `Asset.table_grid` مع `Asset.table_source` مع إبقاء `Asset.cells/spans` القديمة. في مسار النموذج/fallback تُبنى الشبكة القانونية عبر `TableGrid.from_legacy_rows`.
- **حدود معلنة:** الصفحات المدوّرة/المائلة، الخطوط المتقطعة/المنقّطة، الجداول بلا حدود، جداول الصور/الـvector glyphs، والجداول المتداخلة لا تُخمَّن هندسيًا ويجب أن تسقط لمسار الصور/fallback. مجسّ `limitation_borderless` في الاختبار يثبت 0 كشف ويشير إلى الحاجة للمسار العصبي.

---

## 3) الشبكة القانونية (A30)

`book/table_grid.py`:
- `GridCell`: row/col/rowspan/colspan/box/text/direction/is_header/shading/borders/overflow/... مع تحقق من الحدود وعدم التداخل.
- `TableGrid`: rows/cols/cells/bbox/direction/col_widths/row_heights/header_rows/source/kind، و`validate()` يرفض: overlap، span خارج الحدود، فجوات غير مغطاة، أبعاد غير متسقة، تكرار (row,col)، خلايا خارج الشبكة.
- `to_dict()/from_dict()` مع serialization ثابتة، و`from_legacy_rows` لإعادة بناء شبكة من مسار النموذج القديم مع اختبار توافق A34.

---

## 4) الاختبار البنيوي النزيه (A31/A32/A33)

**التقرير الكامل:** `runs/v4/p04/benchmark/report.md` — **الخام:** `runs/v4/p04/benchmark/results.json` — **السجل:** `score_run.log`.

- **27 جدولًا اصطناعيًا متجهيًا** (10 `template_train` + 17 `new_template`) + مجسّ حدّي بلا حدود. الحقيقة الأرضية من نفس الشبكة القانونية للرسم.
- **العدالة:** الهندسة أولًا على صفحة PDF كاملة بلا مربع GT (تكتشف الجداول وتفصل الإطارات بنفسها)؛ SLANet+ القديم على صفحة مصيّرة + قصّ مستطيل GT الدقيق.
- **الهندسة أولًا:** 27/27 شبكة مطابقة، TEDS 100، adjacency F1 1.0، cell P/R/F1 1.0، 0 خلايا مفقودة/زائدة/مكررة، 0 جداول مفقودة، 27/27 إعادة تصدير A34، 27/27 نوع صحيح؛ النص 325/325 خلية غير فارغة، 43/43 فارغة محفوظة، 0 ملفّق، 149/149 أرقام/وحدات، 368/368 اتجاه، 368/368 تظليل، 27/27 رأس/اتجاه جدول/عرض أعمدة؛ متوسط 7.33 ms/صفحة.
- **SLANet+ القديم:** 22/27 شبكة مطابقة (9/10 قديم، 13/17 جديد)، TEDS 97.2727، adjacency F1 0.95798، cell P 0.96354/R 0.97965/F1 0.97116، 8 خلايا مفقودة و16 زائدة؛ الفشل الخمسة كلها رؤوس LTR مدمجة متعددة المستويات؛ 27/27 شبكات قانونية صالحة بعد إعادة البناء و27/27 تصدير A34؛ متوسط 18.21 ms/جدول + 12.53 ms/صفحة تصيير.
- **المجسّ الحدّي:** 0/1 كشف، `fallback_required=true`.
- **حدود صريحة:** اصطناعي متجهي فقط، حروف Amiri منفصلة غير مشكّلة، لا صور ممسوحة/ميل/ضوضاء/CMap معطوب حقيقي، لا R-001، لا جداول حقيقية مرخّصة، SLANet+ بلا OCR خلايا (النص/الاتجاه/التظليل غير محتسبة له)؛ أُنجزت مقارنة مرشحي A31 على 400 جدول dev في القسم 4.3 أدناه.

### 4.1) A32 — مدونة الجداول الاصطناعية (6,100 جدول)

- المولّد `train/build_v4_tables.py` (SHA-256 في `data/v4_tables/manifest.json`، البذرة 20261230) يرسم جداول raster بـPIL بخط `Amiri-Regular.ttf` (SHA-256 `d26cd956…`) مع حقيقة أرضية canonical: `rows/cols/spans/box/text/direction/polarity` + `col_widths/row_heights/header_rows/borderless/shading` + كائنات نصية لكل سطر مع `cell_index` واتجاه/polarity ومواضع دقيقة.
- الفصل: **5,200 تدريب** (19 قالبًا) / **400 تطوير `dev_seen`** (نفس قوالب التدريب للاختيار والمعايرة فقط) / **500 اختبار `test_new`** (14 قالبًا جديدًا لم يظهر في التدريب: `new_arabic_indic`, `new_borderless`, `new_bottom_span`, `new_corner_form`, `new_dark_single_row`, `new_dense_form_grid`, `new_matrix_spans`, `new_mixed_direction`, `new_multi_column_book`, `new_multilevel_grid`, `new_multilevel_rtl`, `new_numeric_hard`, `new_partial`, `new_vertical_headers`)؛ تقاطع قوالب train/test_new = 0 (يتحقق منه سكربت التقييم ويرفض التشغيل عند أي تسرب).
- التغطية المطلوبة في A32: استمارات فارغة/نماذج مؤطرة (`blank_form`, `labelled_form`, `corner_form`)، رؤوس متعددة المستويات (`multilevel_*`, `ltr_header_merge`)، خلايا مدمجة أفقية/رأسية (`merged_*`, `matrix_spans`, `bottom_span`, `few_spans`)، بلا خطوط (`borderless`, `new_borderless`)، عربية/إنجليزية/مختلطة (`rtl_basic`, `ltr_basic`, `mixed_direction`)، كتاب متعدد الأعمدة (`book_columns_wide`, `new_multi_column_book`)، قيم سالبة/عشرية/وحدات/نسب/مديات/أرقام هندية (`numbers_units`, `wide_numeric`, `numeric_hard`, `arabic_indic`)، جداول ناقصة (`partial`)، رؤوس عمودية (`vertical_headers`)، طويلة/عمودية (`tall_portrait`)، صف داكن واحد (112 خلية `light_on_dark` في الاختبار)، وتدهور (`gray_scan`, `blur`, `noise`, `jpeg`, `sepia`؛ 155 جدولًا في `test_new`).
- canonicalization: إزالة خطوط الشبكة الوهمية التي لا تفصل خليتين (`_canonicalize_grid`) ثم تحقق كامل `validate_sample`؛ 0 عدم تطابق شبكة في كل الانقسامات. توزيع فئات `test_new`: merged 237، mixed_cell_direction 245، multi_level_header 125، borderless 50، multi_column_book 50، form_or_partial 75، degraded 155، light_on_dark 25.
- الملفات: `data/v4_tables/{train,dev_seen,test_new}/{labels.jsonl,images}` + `manifest.json` (روابط SHA-256 للسكربتات والخط والتسميات)؛ أُضيفت 3 سجلات `synthetic_raster_tables_a32` إلى `DATA_PROVENANCE.jsonl` (محلية فقط، النشر لم يُعتمد).
- **حدود:** اصطناعي فقط؛ الجزء الحقيقي 300–500 جدول مرخّص/موسوم غير متوفر؛ العربية مرسومة كحروف منفصلة غير موصولة/مشكّلة (ليست اختبار طباعة عربية حقيقية)؛ الجداول محاذية للمحاور ومستطيلة فقط بلا ميل/منظور ولا صور ممسوحة حقيقية.

### 4.2) A33 — نموذج البنية وOCR الخلايا والتحقق من نقل القيم

**أ) نموذج البنية (`TableBoundaryUNet`)** — `train/v4_table_structure_model.py` و`train/train_v4_table_structure.py`:

- شبكة UNet خفيفة (`base=16`، **948,514 معامل**، دخل 384×384) تتنبأ بخريطتي حدود خلايا (أفقية/رأسية)؛ الحدود الداخلية للخلايا المدمجة غائبة عن الهدف. الخسارة BCE (`pos_weight=6`) + Dice. `decode_grid` يستخرج القمم/العتبات ويبني `TableGrid` قانونيًا متحققًا (`validate()`)، ويعيد `None` عند الفشل.
- التدريب: 12 حقبة، batch 16، lr 0.002، بذرة 20261230، GPU (RTX 3060 Ti) في 807.2 ثانية؛ الاختيار على `dev_seen` فقط بمعيار مُعلن مسبقًا: `0.4×mean_cell_f1 + 0.3×mean_adjacency_f1 + 0.2×TEDS/100 + 0.1×exact_grid_rate`. أفضل حقبة 9: exact 90.0%، cellF1 95.47، TEDS 97.11، adjF1 94.26 (قبل معايرة الفك).
- معايرة الفك على `dev_seen` فقط (`runs/v4/p04/table_structure/decode_calibration.json`): `line_threshold=0.55, peak_distance=8, peak_prominence=0.03, edge_threshold=0.35, topk_frac=0.06` → exact 93.75%، cellF1 97.90، TEDS 98.44، adjF1 97.02. لم يُلمس `test_new` قبل التقييم الواحد النهائي.
- **تقييم `test_new`** (500 جدول، 14 قالبًا جديدًا، CPU، نفس قصّة الجدول ومربع GT للطريقتين): `runs/v4/p04/a33_structure/{report.json,report.md}` والسجل `a33_structure_run.log`.

| المقياس | V4 TableBoundaryUNet | SLANet+ القديم (ONNX غير معدّل) |
|---|---:|---:|
| valid_rate | 1.000 | 1.000 |
| exact_grid_rate | 0.890 (445/500) | 0.626 (313/500) |
| cell precision/recall/F1 micro | 0.9742 / 0.9773 / 0.9758 | 0.9292 / 0.9459 / 0.9375 |
| cell F1 macro | 0.9581 | 0.9304 |
| TEDS (structure) | 97.29 | 93.91 |
| adjacency F1 micro / macro | 0.9693 / 0.9420 | 0.8869 / 0.8818 |
| duplicates | 0 | 0 |
| زمن CPU متوسط/جدول | 74.48 ms | 24.90 ms |

- **تفصيل:** V4 يتفوق على القوالب المرسومة/المدمجة/متعددة المستويات (7 قوالب 100% exact؛ `new_multilevel_rtl` 97.3%، `new_bottom_span` 96%، `new_multilevel_grid` 92%، `new_multi_column_book` 90%)؛ merged 97.0% exact، multi-level header 96.8%، ruled (borderless=no) 96.2%. **ضعف صريح:** `new_borderless` 24% exact فقط (cellF1 67.7، TEDS 79.46) مقابل SLANet+ **58%** (cellF1 90.98، TEDS 90.01)؛ وكذلك `gray_scan` 60.9% exact و`blur` 91.7%. الخلاصة: لا استبدال أعمى لـSLANet+؛ يلزم توجيه/رأي ثانٍ للجداول بلا خطوط أو منخفضة الثقة؛ أُنجزت مقارنة A31 في القسم 4.3 وأكدت أن SLANeXt wireless أفضل من V4 في cellF1 للجداول بلا خطوط (87.32% مقابل 72.36%) لكن SLANet+ القديم يبقى الأفضل exact بلا خطوط (51.85%).

**ب) OCR الخلايا + object-to-cell + نقل القيم** — `runs/v4/p04/eval_a33_cells.py` → `runs/v4/p04/a33_cells/{report.json,report.md}`:

- يقصّ كل خلية GT بداخل 3px (لإزالة خطوط الشبكة) ويقرأها منفردة عبر `SiragOCR` بالمرشح `runs/v4/p02/candidate/v4_candidate_fp16w.onnx` (SHA-256 `893e0cc27f3e91f8`، `crop=True, split=True, tta=False`)؛ الدمج داخل الخلية فقط ولا دمج بين خلايا. 9,244 خلية (7,402 غير فارغة، 1,842 فارغة).
- **OCR على خلايا GT:** CER micro **24.81%** / macro 23.25%، تطابق تام 42.08%، هلوسة في الخلايا الفارغة **0/1,842 (0.0%)**، استرجاع الرموز الرقمية 78.39%، تطابق القيمة الرقمية الكاملة 53.71%. حسب الفئة: عربية 2,833 خلية CER 37.05% (تطابق 4.1%)؛ لاتينية فقط 2,373 CER 10.22% (70.4%)؛ رقمية فقط 2,196 CER 19.41% (60.5%)؛ مختلطة 237 CER 16.49%؛ فاتح على داكن 94 CER 18.64% (53.2%)؛ متدهورة 2,313 CER 26.17%؛ متعددة الأسطر 309 CER 51.97%؛ عمودية مكدّسة 108 CER 97.02% (0%)؛ صغيرة 1,762 CER 28.09%؛ بلا حدود 451 CER 19.80%؛ hard_union 3,808 CER 26.91% (37.9%).
- **OCR على الخلايا المتوقعة من نموذج البنية:** 9,273 خلية متوقعة؛ 9,033 ضمن نفس منطقة خلية GT (IoU≥0.8) و240 خلية بمنطقة غير مطابقة (131 منها بنص)؛ الخلايا المطابقة غير الفارغة 7,255: CER micro 24.91%، تطابق 41.97%، هلوسة فارغة 0/1,778.
- **Object-to-cell (OCR مثالي/oracle):** 8,067 كائنًا نصيًا. المدقّق الآمن (مركز الكائن داخل الخلية + ≥50% من مساحة الكائن داخل الخلية، وإلا علامة مراجعة بلا تخمين) يطابق 8,064/8,067 (99.963%) على بنية GT (3 حالات غامضة مُعلَّمة). على البنية المتوقعة: 7,890 (97.81%) في نفس الخلية، **174 (2.157%) في خلية/منطقة خاطئة أو مدمجة**، 3 (0.037%) غير مسندة للمراجعة، و19 حدث دمج خلايا (السبب الرئيسي: فقدان فاصل عمود).
- **نقل القيم العددية الفريدة مع OCR مثالي:** 4,181 قيمة رقمية فريدة → 4,103 في الخلية الصحيحة، **78 (1.865%) في خلية خاطئة**، 0 غير مسندة. أي أن خطأ البنية وحده ينقل قيمًا خاطئة رغم CER=0.
- **نقل الرموز العددية الفريدة مع OCR الفعلي:** 4,075 رمزًا فريدًا → 3,134 في الخلية الصحيحة، **60 (1.472%) في خلية خاطئة فقط**، 881 غير معروف، 23 مكرر في مكان آخر. النسبة ليست صفرًا بعد؛ يجب إبقاء علامات المراجعة/التحقق الثاني/رفض عدم اليقين قبل ادعاء منع النقل الخاطئ.
- **القطبية والاتجاه** (`eval_a33_direction_polarity.py` → `direction_polarity.json`): 9,244 خلية بعلاقة 1:1 صحيحة (بلا دمج نتائج خلايا). القطبية من وسيط إضاءة داخل الخلية: **100%** (9,132 داكن على فاتح، 112 فاتح على داكن) وتوافق `_is_dark` الداخلي للقارئ 99.762%. تصنيف اتجاه run (أول run قوي RTL/LTR، والمحايد/الأرقام يرث اتجاه الجدول) على 7,298 خلية بنص مُتعرَّف: **97.18%** (RTL 97.43%، LTR 96.83%، الخلايا المختلطة GT 237/237 = 100%)؛ 230 خلية فيها run‌ات RTL وLTR معًا. الأخطاء ناتجة عن OCR (مثل `1427 هـ` → `. 1427`) لا عن مصنّف بصري مستقل؛ الاتجاه يعتمد على إخراج OCR.
- السجلات: `gt_cell_ocr_per_cell.jsonl`، `predicted_cell_ocr_per_cell.jsonl`، `a33_cells_run.log`، `a33_direction_run.log`.
- **حدود معلنة:** المدونة اصطناعية بحروف عربية منفصلة غير موصولة، لذا CER العربية 37% مؤشر تشخيصي للمسار فقط وليس دقة OCR عربية مطبوعة حقيقية؛ لا جداول حقيقية مرخّصة بعد؛ نموذج A33 تجريبي غير مدمج في `analyze.py`/المرشح المنشور وv2 الافتراضي غير ممسوس؛ ضعف بلا حدود والعمودي/متعدد الأسطر يحتاج معالجة لاحقة؛ يلزم تقييم على 300–500 جدول حقيقي ومراجعة بشرية قبل بوابة P04. طلب البيانات الرسمي: `docs/V4_OWNER_REQUESTS_AR.md`.

### 4.3) A31 — مقارنة مرشحي SLANeXt wired/wireless وTable Transformer على 400 جدول dev

- **العيّنة والبروتوكول:** 400 جدول `dev_seen` من `data/v4_tables` (نفس قوالب التدريب الـ19؛ مقارنة تطوير فقط و`test_new` لم يُلمس). V4 يعمل على الصفحة الكاملة (مدخله الطبيعي)؛ المرشحون الخارجيون على قصّ `table_box` الدقيق نفسه: Table Transformer بتبطين أبيض 24px وعتبة 0.5، وSLANeXt بإعادة تحجيم 512 الداخلية. لا OCR نصي ولا احتساب للهندسة/النص/الاتجاه/التظليل؛ المقاييس بنيوية فقط (خلايا canonical، adjacency، TEDS). لا يوجد تدريب لأي مرشح على هذه المدونة.
- **تثبيت الأوزان والرخص والإصدارات** (الهاشات الكاملة في `runs/v4/p04/a31_candidates/report.json` و`a31_slanex/*_meta.json`):
  - **Table Transformer:** `microsoft/table-transformer-structure-recognition`، رخصة MIT، مراجعة HF `f4d4bdc85c3fe4b1fa49658882a5d38bbdd0f343`، أوزان safetensors 115,434,268 بايت (SHA-256 `f581da65…`)، 28,828,619 معامل؛ `transformers 5.27.1` + `torch 2.14.1+cu126` (المثبتتان) وأُضيف `timm 1.0.32`؛ الوزن نُزّل إلى كاش HF المحلي فقط. التحويل إلى شبكة canonical heuristic حتمي (عناقيد صفوف/أعمدة من `table row`/`table projected row header`/`table column` واستخدام `table spanning cell` للدمج).
  - **SLANeXt_wired:** `PaddlePaddle/SLANeXt_wired`، رخصة Apache-2.0، مراجعة HF `763069fcda6a065f2171753205a32bf899a88d15`؛ `inference.pdiparams` 364,771,513 بايت (SHA-256 `ff0362a3…`)؛ PaddleOCR `3.8.0` / PaddleX `3.8.0` / PaddlePaddle `3.3.1` CPU في بيئة معزولة.
  - **SLANeXt_wireless:** `PaddlePaddle/SLANeXt_wireless`، رخصة Apache-2.0، مراجعة HF `1b73e05c752d2e0763b5d205846dec23122e5808`؛ `inference.pdiparams` 364,771,513 بايت (SHA-256 `6bf0568e…`، طابق LFS OID)؛ نفس إصدارات Paddle.
  - **V4:** `runs/v4/p04/table_structure/best.pt` (SHA-256 `a44a3164…`، 948,514 معامل، 3,810,385 بايت). **SLANet+ القديم:** `build_models/book/tables.onnx` غير معدّل (SHA-256 `d57a942a…`، 7,758,305 بايت).
  - **الحجم والأداء (CPU):** مجلد كل SLANeXt 365.75 MB؛ بيئة Paddle المعزولة المثبتة 963,018,710 بايت (~0.96 GB)؛ Table Transformer 115.43 MB؛ زمن متوسط/جدول: SLANeXt wired 2260.5ms وwireless 2261.6ms (المتوسط يشمل أول استدعاء/تسخين)، Table Transformer 188.6ms، V4 52.1ms، SLANet+ 21.0ms.
- **النتائج الإجمالية (400 جدول):** `runs/v4/p04/a31_candidates/report.md` / `report.json`.

| المقياس | V4 heatmap | SLANet+ القديم | Table Transformer | SLANeXt wired | SLANeXt wireless |
|---|---:|---:|---:|---:|---:|
| valid_rate | 1.0 | 1.0 | 0.9975 | 1.0 | 1.0 |
| exact_grid_rate (عدد) | 0.9375 (375) | 0.795 (318) | 0.3025 (121) | 0.9125 (365) | 0.885 (354) |
| cell P/R/F1 micro | 0.9815/0.9861/0.9838 | 0.9603/0.9655/0.9629 | 0.8366/0.8969/0.8657 | 0.9749/0.9888/0.9818 | 0.9805/0.9864/0.9834 |
| cell F1 macro | 0.9790 | 0.9496 | 0.8501 | 0.9793 | 0.9758 |
| TEDS | 98.44 | 95.60 | 84.78 | 97.90 | 97.65 |
| adjacency F1 micro/macro | 0.9778/0.9702 | 0.9412/0.9203 | 0.8052/0.7868 | 0.9747/0.9705 | 0.9744/0.9621 |
| duplicate_cells | 0 | 0 | 0 | 0 | 0 |
| CPU ms/جدول | 52.1 | 21.0 | 188.6 | 2260.5 | 2261.6 |

- **القراءة:** V4 يبقى الأفضل إجمالًا (exact وTEDS وcellF1 وadjacency) وأسرع ~43× من SLANeXt؛ SLANeXt wireless قريب جدًا في cellF1 (98.34% مقابل 98.38%) لكن exact 88.5% وTEDS 97.65% وبتكلفة 365MB و2.26 ثانية/جدول CPU. Table Transformer (28.8M معامل) أضعف كثيرًا على هذه المدونة الاصطناعية العربية/الإنجليزية (30.25% exact)؛ لا يمكن الاعتماد على الدقة المعلنة للصينية/الإنجليزية كدليل عربي.
- **شرائح مهمة:** الخلايا المدمجة: V4 100% exact مقابل SLANeXt wired 85.05% وwireless 75.70% وTable Transformer 5.61%؛ `few_spans`: V4 100% مقابل wired 52.17% وwireless 21.74%؛ الجداول بلا خطوط (27): SLANet+ القديم الأفضل exact 51.85% (cellF1 90.24، TEDS 86.34)، ثم SLANeXt wireless 40.74% (cellF1 87.32، TEDS 82.96)، وSLANeXt wired 40.74% exact، وV4 37.04% (cellF1 72.36، TEDS 82.56، adjacency 59.42)؛ `frame_and_table` (15): SLANeXt wired/wireless 80% مقابل V4 53.33% وSLANet+ 66.67%.
- **الاستدلال الثاني والتعارض:** عند مقارنة exact-grid مع V4: wired يصحّح 11 حالة فشل فيها V4 بينما V4 يصحّح 21 حالة فشل فيها wired (كلاهما صحيح 354، كلاهما خطأ 14)؛ wireless يصحّح 10 مقابل 31 لصالح V4 (كلاهما 344/15). مقابل SLANet+ القديم: wired يصحّح 55 حالة مقابل 8 فقط للقديم (كلاهما 310/27)؛ wireless 50 مقابل 14 (304/32). أي أن المرشحين الخارجيين يقدّمان إشارة تكميلية حقيقية (خصوصًا على borderless/frame_and_table) لكن استبدال المحرك الحالي أو تشغيلهما دائمًا غير مبرر؛ التشغيل عند تعارض/ثقة منخفضة يبقى قرارًا يحتاج ضبطًا على جداول حقيقية.
- **تحليل HTML لـSLANeXt:** 400/400 تنبؤ مُحلّل لكل نموذج، 0 تداخل خلايا، 0 شبكات فارغة، 0 تحذيرات وسوم؛ السجلات الخام والدرجات: `runs/v4/p04/a31_slanex/SLANeXt_{wired,wireless}_{raw,scored}.jsonl` مع SHA-256 في التقرير.
- **حدود صريحة:** `dev_seen` يتشارك قوالب التدريب (ليس اختبار قوالب جديدة؛ `test_new` خاص بـA33)؛ المدونة اصطناعية بحروف عربية منفصلة غير موصولة؛ النماذج الخارجية جاهزة PubTables-1M/PaddleOCR وغير مدرّبة على المدونة ولا على جداول عربية حقيقية؛ لا تُقاس هنا جودة OCR الخلايا ولا الاتجاه/التظليل/الصناديق الهندسية للمرشحين؛ لا R-001 ولا 300–500 جدول حقيقي مرخّص/مراجَع؛ لذلك P04 ما زالت غير مجتازة ولا دمج افتراضي/نشر.
- **الملفات:** `runs/v4/p04/eval_a31_candidates.py`، `eval_a31_slanext_predict.py`، `eval_a31_slanext_score.py`؛ `runs/v4/p04/a31_table_transformer/`؛ `runs/v4/p04/a31_slanex/`؛ `runs/v4/p04/a31_candidates/{report.md,report.json}`؛ السجلات `a31_run.log`، `a31_slanex_wired.log`، `a31_slanex_wireless.log`، `a31_score.log`.

---

## 5) A34 — التصدير إلى Word/HTML/Excel

- **`book/table_export.py`**:
  - `docx_table_xml`: يخرج جدول Word أصليًا من الشبكة القانونية: `w:tbl` + `w:tblGrid` + `w:tr`/`w:tc` مع `w:gridSpan` و`w:vMerge` حقيقيين، عروض أعمدة محسوبة (twips) مع الحفاظ على المجموع، حدود/تظليل لكل خلية، واتجاه الجدول/الخلية RTL/LTR (`w:bidiVisual` + `w:bidi` للفقرات؛ تحت `w:bidiVisual` تُعكس خلايا الصف وترتيب `w:gridCol` معًا)، الرموز/الأرقام تُحفظ Unicode منطقيًا.
  - `html_table`: HTML بنفس الشبكة/الخلايا المدمجة/الاتجاه/التظليل/العروض.
  - `xlsx_bytes` / `xlsx_sheets_from_pages`: مصنف `book.xlsx` اختياري (SpreadsheetML عبر zipfile، أوراق لكل صفحة/جدول، دمج خلايا `mergeCell`، أنماط أساسية) دون تبعية openpyxl.
  - الخلايا الفارغة لا تُكتب كنص مُشترك؛ الخلية غير المقروءة (`unreadable`/`unreadable_glyph`) تبقى في الشبكة وتُسجّل علامة مراجعة في `manifest.json` تحت `table_review` دون ملء آلي.
- **التكامل:** `Block.table_grid`/`FlowBlock.table_grid` في `export.py` و`spatial_layout.py`، و`_Reader` يقرأ `data-grid` من HTML، و`convert.py`/`cli.py` يدعمان `--xlsx`؛ إعادة التوليد بدون `--xlsx` تحذف `book.xlsx` القديم مع إبقاء `table_review`.
- **التحقق من Word الحقيقي (COM):** `runs/v4/p04/verify_a34_word.py` → `runs/v4/p04/a34_word_check/report.json` (`all_ok: true`)
  - 3 مستندات DOCX صُيّرت عبر Word 16 COM إلى PDF: `reflow_rtl`، `reflow_ltr`، `spatial` (صفحتان: RTL وLTR).
  - استُخرجت حدود الأعمدة من بكسل الصفحة: RTL `[0, 0.45, 0.75, 1.0]` (reflow) و`[0, 0.4498, 0.75, 1.0]` (spatial)؛ LTR `[0, 0.4, 1.0]` (reflow) و`[0, 0.4006, 1.0]` (spatial).
  - الرموز `HDRMERGE`, `HDR2`, `R1C0`, `R1C1`, `LEFTCELL`, `RIGHTCELL`, `0.43–0.45`, `EPSG:32636` ظهرت مرة واحدة لكل منها؛ 6 حروف عربية في الصفحة RTL؛ ترتيب `0.43–0.45` قبل `EPSG:32636` بصريًا في السطر المختلط.
  - ملاحظة: PDFium `get_text_range()` يعيد ترتيب مقاطع RTL المختلطة بصريًا؛ اعتمد الفحص على مواضع x للـglyphs مجمّعة حسب خط الأساس + بكسلات الحدود المصيّرة، لا على البحث النصي المباشر.

---

## 6) A35 — حفظ الرسوم والأشكال والخرائط كأصول مستقلة

- **`book/digital_figures.py`** يمشي في content stream لـ PDF دون OCR:
  - حالة رسومية كاملة: `q/Q/cm/clip/W/W*`، الشفافية `/gs/BM/ca/CA`، الألوان/عرض الخط، و`Do` للـ Form XObjects (بـ `/Matrix` و`/BBox` وموارد متداخلة) والصور المضمّنة `INLINE IMAGE`.
  - يميّز صور XObject (`raster_image`) والأشكال المتجهة (`vector_graphic`)؛ تجميع union-find يدمج الصور (فجوة 3pt) والأشكال (12pt) والصور مع الأشكال (6pt) في كتلة واحدة، فلا يُجزّأ الإنفوجرافيك/الإطار/الرموز إلى أجزاء.
  - يستبعد: خلفيات الصفحة (≥85% مساحة)، الصور الصغيرة جدًا، مناطق جداول الاستخراج الهندسي، إطارات التخطيط (`layout_frames`)، مجموعات خطوط فقط، حدود الصفحة، والمتجهات الصغيرة الكثيفة الشبيهة بالنص المحدَّد.
- **هرمية الحفظ:**
  1. **أصل بلا إعادة ترميز:** JPEG XObject (`/DCTDecode`) قائم الزوايا، معتم، غير مقصوص، بلا mask/Decode/overlay، ونسبة أبعاده مطابقة للتحويل → يُؤخذ `bytes(obj.get_raw_stream_buffer())` كما هو (`pdf_image_xobject:raw`، `original_bytes`، امتداد `jpg`) بايت-لبايت.
  2. **فك lossless إلى PNG:** وجود `/SMask` (ألفا RGBA)، أو دوران/قلب/transpose (transpose عبر PIL)، أو قصّ clip مستطيل دقيق (قصّ البكسل)، أو شفافية ثابتة `ca`؛ (`pdf_image_xobject:png` / `pdf_inline_image:png`، `lossless_png`) مع تسجيل `orientation`/`clip_cropped_px`/`alpha`.
  3. **تصيير المنطقة الكاملة** من صورة الصفحة المصيّرة بنفس مقياس المصدر مع سبب موثّق في `reason`/`details` (`pdf_figure_region:render` أو `pdf_vector_figure:render`، `rendered_region`): قناع stencil/blend/overlay نصي/دوران غير محوري/تشويه/مجموعات المتجهات.
- **التكامل في `analyze.py`:**
  - يعمل للـ PDF الرقمي غير الممسوح عند `angle == 0` (بعد تثبيت الاتجاه)، ويُمرَّر إلى `build_page` عبر `digital_figures`.
  - الأصول: `label="picture"`، `source="digital"`، `origin` من الاستخراج، `box=fig.box_px` الدقيق دون حشو +4، واسم الملف بامتداد البايتات الفعلي (`.jpg`/`.png`)، وتُخزَّن البايتات مباشرة في `crops` دون إعادة قصّ/ترميز.
  - تُتخطى مناطق `picture`/`ornament` من كاشف التخطيط المتداخلة ≥50% مع أصل رقمي (منع التكرار)؛ والنص المركزي داخل صندوق الشكل الرقمي يُصنَّف `Role.FIGURE_TEXT` (خارج النص الجاري افتراضيًا)، وتُستثنى صناديق الأشكال الرقمية من `_FIGURE_BOTTOM_RESCUE`.
- **التخزين والتصدير:**
  - `convert.py` يكتب بايتات الأصل كما هي في `assets/` والـcheckpoint، ويقبل `_is_generated_crop_for_stems` الامتدادات `.png/.jpg/.jpeg`؛
  - `export.py` و`spatial_layout.py` يكتشفان الامتداد/MIME الحقيقيين (`detect_image_format`) عند عدم الضغط ويضيفان `<Default Extension="jpg" ContentType="image/jpeg"/>` إلى `[Content_Types].xml`؛ و`layout_fidelity.optimize_image_bytes` يعيد الامتداد الحقيقي عند إبقاء الأصل؛ و`epub.py` يشتق MIME من البايتات/الامتداد.
  - الضغط الاختياري صريح فقط عبر `compress_images` (الافتراضي عدم إعادة الترميز)؛ موضع/حجم الأصل في Word مبنيان من `Asset.box` نفسه دون تغيير.
- **الدليل:**
  - `runs/v4/p04/a35_a36_check/report.json` (مولّد بـ `runs/v4/p04/a35_a36_check.py`): 8 حالات اصطناعية كلها `ok` (JPEG خام بايتات متطابقة، SMask→RGBA PNG، شفافية ثابتة ca=0.5→RGBA PNG، overlay→تصيير منطقة كاملة، إنفوجرافيك متجهي كبلوك واحد، خطوط جدول مستبعدة، خلفية مستبعدة، A36 مرصود/غير مقروء).
  - مجسّ تشخيصي محلي على `File Tisting/الجغرافيا ج2 الصف التاسع.pdf` (69 صفحة): 199 شكلًا (49 composite، 61 صورة raster، 89 متجهي) — **تشخيصي فقط، حقوقه غير معروفة، وليس بيانات/تقييمًا ولا يدخل التدريب/الاختيار/splits**.
  - اختبارات: `tests/test_digital_figures.py` (10) + `tests/test_digital_figures_integration.py` (8).
- **حدود معلنة:** عتبات التجميع/الاستبعاد اجتهادية وتحتاج مراجعة بشرية على صفحات ذهبية؛ الصور المقصوصة/المقنّعة/المدوّرة/الممزوجة والمتجهات تُصيَّر كمنطقة كاملة (لا قناة ألفا منفصلة للأشكال المتجهة)؛ CMYK/JPX/فلاتر غير مدعومة تسقط للتصيير؛ النص المرئي داخل الشكل يُحفظ في الصورة المصيّرة ولا يُستخرج OCR داخل الصورة في الإخراج الصارم؛ لا مراجعة بشرية/مجموعة ذهبية بعد.

---

## 7) A36 — الاستخراج المستقل للرسوم (side-car اختياري)

- **`book/figure_data.py`** + `convert(..., figure_data=True)` + `--figure-data` + `Result.figure_data` + `book.figures.json`:
  - يُكتب **فقط عند الطلب**؛ لا يُغيّر المستند (Markdown/HTML/Word/EPUB) ولا موضع/حجم الأصل في Word ولا مخطط الصفحة (schema v2)؛ يُسجَّل في `manifest.json` ضمن `artifact_digests`، وله فحوص ملكية/تقادم مثل بقية المخرجات.
  - لكل أصل `picture` يقرأ حروف طبقة النص المرئية داخل صندوق الشكل عبر PDFium (بإسقاط إحداثيات point→pixel)، ويجمعها سطورًا/رموزًا، ويخرج:
    - `labels`: النص المنطقي + البصري + الصندوق (عناوين/legend/scale المرئية)؛
    - `values`: الأرقام الصريحة المطبوعة فقط مع `observed_text`، `normalized` (تحويل الأرقام العربية/الهندية والفواصل العشرية/الآلاف)، `unit` فقط إن طُبعت الوحدة، الصندوق والسطر، و`status:"observed"`.
  - الحالة `status:"observed"` فقط عند وجود قيمة رقمية صريحة مرئية؛ وإلا `status/value_status:"unreadable"` مع سبب صريح (صفحة ممسوحة، صفحة صورة بلا PDF، لا طبقة نص، لا نص مرئي داخل الصندوق، نص بلا أرقام، صفحة مدوّرة، PDF مفقود...). كل سجل يحمل `inferred:false`.
  - لا تُقاس أطوال الأعمدة/النسب ولا تُستنتج قيم مفقودة أو محاور غير مطبوعة؛ الصور/الخرائط الممسوحة تبقى غير مقروءة ولا تُحوَّل إلى أرقام مخترعة.
- **الدليل:** `runs/v4/p04/a35_a36_check/report.json` (حالة observed برقم 42، حالة scan unreadable، قيم range `0.43–0.45` كنقطتين مرصودتين، وحدة `%` مطبوعة، عكس RTL للنص العربي) + مجسّ الصفحات 1–3 من الجغرافيا (أرقام مرصودة فعلية في بعض الأشكال و`unreadable` في أخرى — تشخيصي فقط)؛ اختبارات `tests/test_digital_figures_integration.py`.
- **حدود معلنة:** يعتمد على جودة CMap/طبقة النص في PDF؛ يفترض أن النص العربي المخزّن بترتيب بصري في الخطوط البسيطة ويطبّق عكسًا heuristicًا للرموز العربية؛ لا قياس هندسي لمحاور/أعمدة ولا معايرة scale للخرائط؛ side-car مستقل فقط وليس مدمجًا في نسخة Word.

---

## 8) الاختبارات الآلية

الأمر (السجل: `runs/v4/p04/pytest_p04.log`):

```powershell
$env:PYTHONPATH=(Get-Location).Path
.venv-train\Scripts\python.exe -m pytest -q tests\test_table_export.py tests\test_table_grid.py tests\test_digital_tables.py tests\test_analyze_digital_tables.py tests\test_spatial_layout_v4.py tests\test_convert_v4_profiles_checkpoint.py tests\test_digital_figures.py tests\test_digital_figures_integration.py tests\test_page_schema_v2.py tests\test_v4_table_structure.py
```

النتيجة: **90 ناجحًا** (0 فشل).

- `tests/test_digital_tables.py`: استخراج الخطوط/الشبكة/الدمج/التظليل/النص ثنائي الاتجاه/الأرقام والوحدات/الإطارات/الاستمارات/الحدود.
- `tests/test_table_grid.py`: تحقق الشبكة (رفض overlap/الخارج/الفجوات)، serialization، تحويل الصفوف القديمة.
- `tests/test_analyze_digital_tables.py`: تكامل `analyze.py`، إزالة النص المكرر، حفظ `table_grid`، علامات الخلايا غير المقروءة.
- `tests/test_table_export.py`: اختبارات DOCX/HTML/XLSX، عكس `gridCol` تحت `bidiVisual`، bidi الفقرات، XML صالح، تقادم `book.xlsx`، استمارة فارغة.
- `tests/test_spatial_layout_v4.py`: مسار التخطيط المكاني مع الشبكات القانونية.
- `tests/test_convert_v4_profiles_checkpoint.py`: `--xlsx` وملفات التعريف والـcheckpoint.
- `tests/test_digital_figures.py` (10): أصل JPEG خام بالبايتات نفسها، SMask→RGBA، شفافية ثابتة ca=0.5→RGBA، دوران/قلب lossless، قصّ clip، تجميع الإنفوجرافيك المتجهي كبلوك واحد، صورة inline، استبعاد الخلفية، استبعاد خطوط الجدول، overlay→تصيير كامل.
- `tests/test_digital_figures_integration.py` (8): تكامل `analyze_page` (حفظ JPEG/الصندوق الدقيق، FIGURE_TEXT ومنع التكرار)، `convert` (بايتات الأصل في staging، side-car عند الطلب فقط، DOCX/EPUB/HTML بامتداد/MIME صحيح، المسار المكاني، `--figure-data`)، منطق A36 (RTL/أرقام عربية/مدى/وحدة، unreadable بلا اختراع، PDF مفقود).
- `tests/test_page_schema_v2.py`: مخطط الصفحة v2 وترحيل v1 والتحقق الصارم.
- `tests/test_v4_table_structure.py` (4): فكّ الشبكة من هدف oracle مع خلايا مدمجة، غياب الحد الداخلي للخلية المدمجة في الهدف، رفض خرائط الاحتمال الفارغة، وتشكيل/خسارة النموذج.

سجلات إضافية: `runs/v4/p04/table_structure_train.log`، `runs/v4/p04/a33_structure_run.log`، `runs/v4/p04/a33_cells_run.log`، `runs/v4/p04/a33_direction_run.log`، وسجلات A31: `a31_run.log`، `a31_slanex_wired.log`، `a31_slanex_wireless.log`، `a31_score.log`؛ فحوص `py_compile` للسكربتات الجديدة ناجحة.

---

## 9) المطلوب لفتح بوابة P04

1. **R-001 الأصلي** (`searchable.pdf`/`book.docx`/PDF المصدر) للمقارنة البصرية والبنية والمراجعة البشرية — غير موجود.
2. **مجموعة جداول حقيقية مرخّصة وموسومة** (300–500 بند A32) وتوسيع `eval/tables` الحالي (15 جدولًا اصطناعيًا قديمًا) — غير متوفرة.
3. **A31:** أُنجزت المقارنة المرجعية على 400 جدول `dev_seen` مع تثبيت المراجعات/الرخص/الهاشات وقياس CPU/الحجم (القسم 4.3)؛ لم يُدمج أي مرشح في خط الإنتاج الافتراضي: V4 هو الأفضل إجمالًا (948,514 معامل، 52ms) وSLANeXt يقدّم إشارة تكميلية على borderless/frame_and_table لكنه 365MB و2.26s/جدول CPU، وTable Transformer أضعف على المدونة. يبقى قرار الاستدلال الثاني/التوجيه معلّقًا على نتائج الجداول الحقيقية 300–500 قبل بوابة P04.
4. **A33:** أُنجز التدريب والتقييم الاصطناعي أعلاه؛ المتبقي: تقييم على الجداول الحقيقية 300–500 المرخّصة/الموسومة، معالجة ضعف الجداول بلا خطوط (توجيه/رأي ثانٍ أو إعادة تدريب)، تقليل نقل القيم الخاطئ (1.47% فعلي و1.87% oracle) عبر التحقق/علامات المراجعة، ثم قرار دمج المرشح في خط الإنتاج دون لمس v2.
5. **A35/A36:** مراجعة بشرية لنتائج فصل الأشكال/التجميع على صفحات ذهبية (حدود الخلفيات/الإطارات/الزخارف) وقياس حالات observed/unreadable للرسوم على مجموعة مرخّصة؛ لا تغيير معماري مطلوب قبل ذلك.
6. **طلبات المالك:** إرسال `docs/V4_OWNER_REQUESTS_AR.md` (R-001، 300–500 جدول حقيقي، OCR مغلق/تشكيل، تراخيص، موافقة نشر `v4-rc1`)؛ لا نشر/رفع/commit قبل موافقة مكتوبة.
