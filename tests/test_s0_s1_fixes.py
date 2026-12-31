"""Regression tests for S0 (pipeline/table/reading-order/chrome fixes) and S1 (standalone image engine)."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from sirag_ocr.book.analyze import (
    _compact_ocr_empty_rows,
    _is_chart_or_empty_table,
    _is_prose_picture,
    _table_direction,
)
from sirag_ocr.book.convert import _cap_workers_for_memory
from sirag_ocr.book.hybrid_digital import assess_pdf_text_health
from sirag_ocr.book.image_preprocess import (
    looks_like_single_line,
    open_image_safe,
    preprocess_standalone_image,
)
from sirag_ocr.book.page import Line, Page
from sirag_ocr.book.roles import Role
from sirag_ocr.book.rules import order_page


def test_table_direction_keeps_arabic_header_and_bilingual_rtl():
    # GeoAI p150 style: Arabic header row + English algorithm names in body
    rows_geoai = [
        ["البنية", "تمثيل الإدخال", "الابتكار الرئيسي", "التطبيقات الأساسية"],
        ["PointNet++", "نقاط أولية", "MLP", "LiDAR classification"],
        ["DGCNN", "Voxel grid", "EdgeConv", "PointPillars BEV"],
    ]
    assert _table_direction(rows_geoai) == "rtl"

    # Data AI Dictionary p7 style: bilingual index with longer English terms than Arabic
    rows_dict = [
        ["آلة المتجهات الداعمة", "247", "Support Vector Machine (SVM)"],
        ["آلة بولتزمان المقيدة", "229", "Restricted Boltzmann Machine (RBM)"],
        ["أتمتة العمليات الروبوتية", "231", "Robotic Process Automation (RPA)"],
    ]
    assert _table_direction(rows_dict) == "rtl"

    # Pure Latin table stays LTR
    rows_en = [
        ["Band", "Wavelength", "Resolution"],
        ["B1", "0.43-0.45", "30m"],
        ["B2", "0.45-0.51", "30m"],
    ]
    assert _table_direction(rows_en) == "ltr"


def test_compact_ocr_empty_rows_and_chart_gate():
    rows = [
        ["قسم رئيسي", "قسم فرعي", "باب", "فصل"],
        ["", "٣٢", "٣١٤", "٣١٣٩"],
        ["", "", "", ""],
        ["", "", "", ""],
        ["", "", "", "٣١٤١"],
        ["", "", "", ""],
    ]
    c_rows, _ = _compact_ocr_empty_rows(rows, [])
    assert len(c_rows) == 3
    assert c_rows[1][-1] == "٣١٣٩"
    assert c_rows[2][-1] == "٣١٤١"

    # Chart / map-legend empty table detection
    assert _is_chart_or_empty_table([["", "", ""], ["", "", ""]]) is True
    assert _is_chart_or_empty_table([[""] * 10 for _ in range(8)]) is True
    # Genuine fillable table with filled header & labels is NOT rejected
    assert _is_chart_or_empty_table([["الصلاة", "السبت", "الأحد"], ["الفجر", "", ""]]) is False


def test_prose_picture_detects_framed_text_and_running_header():
    gray = np.full((2000, 1400), 255, dtype=np.uint8)
    # Framed dedication page (GeoAI p7 pattern)
    frame_box = (150, 200, 1250, 1750)
    boxes = [
        (300, 300, 1100, 360),
        (250, 420, 1150, 480),
        (250, 540, 1150, 600),
        (250, 660, 1150, 720),
        (250, 780, 1150, 840),
        (250, 900, 1150, 960),
    ]
    texts = [
        "خالص الشكر والتقدير لإبني الغالي على مساعدته",
        "وتشجيعه المستمر خلال إنجاز هذا الكتاب العلمي",
        "والشكر موصول للصديق المخلص الأستاذ الدكتور",
        "أستاذ جغرافية العمران ونظم المعلومات الجغرافية",
        "ووافر الشكر لزوجتي الأستاذة الدكتورة على تشجيعها",
        "وتهيئة البيئة الملهمة أثناء إعداد هذا الكتاب",
    ]
    assert _is_prose_picture(frame_box, boxes, texts, gray) is True

    # Thin running header strip at top margin
    hdr_box = (120, 80, 1280, 180)
    assert _is_prose_picture(hdr_box, [(800, 95, 1220, 145)], ["الجزء الأول: الأسس والمفاهيم"], gray) is True

    # Real map/figure with sparse short labels is NOT misclassified as prose picture
    map_box = (120, 400, 1280, 1300)
    assert _is_prose_picture(map_box, [(300, 600, 420, 635), (800, 900, 910, 935)], ["المحيط", "الشمال"], gray) is False


def test_printed_page_filters_multi_number_table_garbage():
    page = Page(
        name="p0474",
        width=1650,
        height=2300,
        lines=[
            Line((100, 2100, 600, 2160), "٧٥٣ ٧٥٢٣ ٧٥٣١ ٤٧٤", "", Role.PAGE_NUMBER, False),
            Line((100, 1100, 200, 1160), "2026", "", Role.PAGE_NUMBER, False),  # mid-page, not margin
            Line((780, 2180, 860, 2230), "٤٧٤", "", Role.PAGE_NUMBER, False),
        ],
        order=[0, 1, 2],
        pairs=[],
        assets=[],
    )
    assert page.printed_page == "٤٧٤"


def test_hybrid_digital_rejects_ipa_corrupted_arabic_cmap():
    garbled = "الʱعʙدǽة الأدبॽة ؛ اسʛʵʱاج الʺعʛفة؛ الॽʰانات الʹʵʺة الʺȞانॽة نʤام علʺي"
    health = assess_pdf_text_health(garbled)
    assert health.usable is False
    assert health.reason == "corrupted_arabic_cmap_symbols"


def test_order_page_does_not_hoist_matn_without_sharh():
    boxes = [
        (200, 200, 1200, 260),  # 0: matn (surah 1)
        (200, 400, 1200, 460),  # 1: body (surah 2)
        (200, 600, 1200, 660),  # 2: matn (surah 3)
    ]
    texts = ["والعصر إن الإنسان لفي خسر", "ويل لكل همزة لمزة", "ألم تر كيف فعل ربك"]
    roles = [Role.MATN, Role.BODY, Role.MATN]
    order = order_page(boxes, texts, 1400, 2000, roles, [], [])
    assert order == [0, 1, 2]


def test_cap_workers_for_memory_always_at_least_one():
    assert _cap_workers_for_memory(1, 100) == 1
    capped = _cap_workers_for_memory(64, 500)
    assert 1 <= capped <= 64


def test_standalone_image_preprocess_exif_dark_mode_upscale_deskew(tmp_path):
    # 1. EXIF orientation transpose
    img = Image.new("RGB", (300, 500), (255, 255, 255))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 CW -> transposed becomes 500x300
    p = tmp_path / "rotated.jpg"
    img.save(p, format="JPEG", exif=exif)
    opened, ometa = open_image_safe(p)
    assert ometa["exif_transposed"] is True
    assert opened.size == (500, 300)

    # 2. Dark-mode screenshot auto-inversion + smart upscale
    dark = Image.new("RGB", (500, 400), (20, 22, 26))
    draw = ImageDraw.Draw(dark)
    for y in range(60, 340, 45):
        draw.rectangle([50, y, 450, y + 14], fill=(235, 235, 235))
    prepped, pmeta = preprocess_standalone_image(dark, deskew=False)
    assert pmeta["dark_mode_inverted"] is True
    assert pmeta["upscale_factor"] > 1.0
    assert float(np.median(np.asarray(prepped.convert("L")))) > 200.0

    # 3. Single-line vs page heuristic
    assert looks_like_single_line(Image.new("L", (640, 64), 255)) is True
    assert looks_like_single_line(Image.new("L", (1200, 1600), 255)) is False
    assert looks_like_single_line(Image.new("L", (800, 600), 255)) is False

    # 4. Deskew synthetic tilted text lines (~5 degrees)
    base = Image.new("L", (900, 700), 255)
    d2 = ImageDraw.Draw(base)
    for y in range(100, 600, 45):
        d2.rectangle([100, y, 800, y + 12], fill=20)
    tilted = base.rotate(-5.0, expand=True, fillcolor=255)
    deskewed, dmeta = preprocess_standalone_image(tilted, upscale=False, normalize_lighting=False)
    assert abs(dmeta["deskew_deg"]) >= 3.0
    assert deskewed.size[0] > 0
