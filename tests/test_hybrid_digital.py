"""Unit tests for SIRAG Arabic OCR Hybrid Digital-PDF health checks and Track A layout guards."""

from __future__ import annotations

from sirag_ocr.book.analyze import _FIGURE_BOTTOM_RESCUE, _NON_VERSE_LINE
from sirag_ocr.book.hybrid_digital import assess_pdf_text_health


def test_assess_pdf_text_health_accepts_clean_modern_arabic_with_palindromes_and_lugha():
    text = (
        "تهدف هذه الدراسة إلى تطوير محرك عربي مفتوح المصدر للغة العربية الفصحى "
        "بدقة عالية للغاية في حفظ التشكيل الكامل والجداول والخرائط الأكاديمية."
    )
    health = assess_pdf_text_health(text, is_scan=False)
    assert health.usable is True
    assert health.reason == "clean_digital_unicode"
    assert health.arabic_count > 60


def test_assess_pdf_text_health_rejects_broken_lam_alef_word_export():
    text = (
        "الدليل االسترشادي لضوابط استخدام الذكاء االصطناعي في التعليم العالي "
        "والبحث العلمي المجلس األعلى للجامعات اإلصدار الثاني فبراير 2025"
    )
    health = assess_pdf_text_health(text, is_scan=False)
    assert health.usable is False
    assert health.reason == "broken_arabic_cmap_ligatures"


def test_assess_pdf_text_health_rejects_pua_ufffd_reversed_and_scans():
    assert assess_pdf_text_health("الفهارس \uf05b5\uf05d فهرس الجداول والأشكال", is_scan=False).reason == (
        "contains_private_use_glyphs"
    )
    assert assess_pdf_text_health("النا\ufffds وزارة التربية والتعليم إدارة المناهج", is_scan=False).reason == (
        "contains_replacement_char_U+FFFD"
    )
    assert assess_pdf_text_health("هذه دراسة يف الجغرافيا ىلع مستوى المحافظة", is_scan=False).reason == (
        "reversed_arabic_text_layer"
    )
    assert assess_pdf_text_health("أي نص رقمي موجود فوق صورة ممسوحة", is_scan=True).reason == "scanned_image_page"


def test_track_a_non_verse_and_figure_bottom_source_guards():
    assert _NON_VERSE_LINE.search("أ. د./ إيمان على ثروت إسماعيل")
    assert _NON_VERSE_LINE.search("رئيس لجنة قطاع علوم الحاسب والمعلوماتية")
    assert not _NON_VERSE_LINE.search("قفا نبك من ذكرى حبيب ومنزل")
    assert _FIGURE_BOTTOM_RESCUE.match("المصادر: من عمل الطالب، باستخدام برنامج ArcGIS 9.3")
    assert _FIGURE_BOTTOM_RESCUE.match("المصدر: الإدارة العامة للمناخ")


def test_list_items_page_numbers_cover_and_merged_word_tables():
    from sirag_ocr.book.spatial_layout import (
        FlowBlock,
        _data_table_xml,
        _format_cite_label,
        _starts_labeled_item,
        _starts_numbered_item,
    )

    # Numbered lists, bullets, sub-levels, ordinals, and labeled sub-items must never melt together
    for sample in (
        "1. المرحلة الأولى من المشروع",
        "١- جمع البيانات الجغرافية",
        "3.2. تطبيقات الذكاء الاصطناعي",
        "• تطوير المهارات المهنية",
        "أولاً: العوامل المناخية",
        "المرحلة الثانية من الدراسة",
        "(ب) نمط العمران الحضري",
    ):
        assert _starts_numbered_item(sample), f"failed to detect list item: {sample}"
    assert _starts_labeled_item("تطوير المهارات المهنية: تتيح المنصات للمحاضرين دورات متخصصة")
    assert not _starts_labeled_item("هذه جملة عادية طويلة بدون نقطتين في بدايتها")

    # Authentic printed page numbers only (Roman + Arabic + Western) and ZERO fabricated footer on cover pages
    assert _format_cite_label(1, None) is None
    assert _format_cite_label(16, "8") == "ص 8"
    assert _format_cite_label(145, "(١٣٥)") == "ص ١٣٥"
    assert _format_cite_label(5, "v") == "ص v"
    assert _format_cite_label(2, "ii") == "ص ii"

    # Merged-cell Word table emits true w:gridSpan and w:vMerge XML
    tbl = FlowBlock(
        kind="table",
        y0=0,
        y1=100,
        box=(0, 0, 500, 100),
        rows=[["العنصر", "الشتاء", "المعدل"], ["ديسمبر", "يناير", "فبراير"], ["السطوع", "10.2", "9.9", "9.6", "9.9"]],
        spans=[[(2, 1), (1, 3), (2, 1)], [(1, 1), (1, 1), (1, 1)], [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1)]],
    )
    xml = _data_table_xml(tbl, 9000, 20, 16)
    assert '<w:gridSpan w:val="3"/>' in xml
    assert '<w:vMerge w:val="restart"/>' in xml
    assert "<w:vMerge/>" in xml

