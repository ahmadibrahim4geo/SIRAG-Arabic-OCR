"""Unit tests for SIRAG Arabic OCR Hybrid Digital-PDF health checks and Track A layout guards."""

from __future__ import annotations

from sirag_ocr.book.analyze import _FIGURE_BOTTOM_RESCUE, _NON_VERSE_LINE, _hybrid_detection, Models
from sirag_ocr.book.hybrid_digital import (
    DigitalExtraction,
    DigitalTextHealth,
    assess_pdf_block_health,
    assess_pdf_text_health,
    extract_digital_page,
)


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


class _FakeTextPage:
    def __init__(self, rects, full_text):
        self.rects = list(rects)
        self.full_text = full_text

    def get_text_bounded(self, *, left=None, bottom=None, right=None, top=None):
        if left is None:
            return self.full_text
        key = (left, bottom, right, top)
        for bounds, text in self.rects:
            if tuple(bounds) == tuple(key):
                return text
        return ""

    def count_rects(self):
        return len(self.rects)

    def get_rect(self, idx):
        return self.rects[idx][0]

    def close(self):
        pass


class _FakePdfPage:
    def __init__(self, rects, full_text):
        self.tp = _FakeTextPage(rects, full_text)
        self.closed = False

    def get_size(self):
        return (600.0, 800.0)

    def get_textpage(self):
        return self.tp

    def close(self):
        self.closed = True


class _FakePdfDocument:
    rects: list = []
    full_text = ""

    def __init__(self, path):
        self.page = _FakePdfPage(self.rects, self.full_text)

    def __getitem__(self, idx):
        return self.page

    def close(self):
        pass


def _install_fake_pdf(monkeypatch, rects, full_text):
    import sirag_ocr.book.hybrid_digital as hd

    _FakePdfDocument.rects = rects
    _FakePdfDocument.full_text = full_text
    monkeypatch.setattr(hd.pdfium, "PdfDocument", _FakePdfDocument)


def test_block_health_accepts_clean_latin_and_digits_rejects_broken_arabic():
    assert assess_pdf_block_health("Band 8 wavelength 0.43-0.45 EPSG:32636").usable is True
    assert assess_pdf_block_health("0.43–0.45").usable is True
    assert assess_pdf_block_health("الدليل االسترشادي لضوابط االصطناعي").usable is False
    assert assess_pdf_block_health("Typography \uf05b5\uf05d only").usable is False
    assert assess_pdf_block_health("هذه دراسة يف الجغرافيا ىلع مستوى المحافظة").usable is False
    # Correctly attached diacritics remain usable; detached/floating marks are rejected.
    assert assess_pdf_block_health("بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ").usable is True
    assert assess_pdf_block_health("ََمرحبا بكم").usable is False


def test_mixed_page_keeps_clean_english_and_marks_broken_arabic_for_ocr(monkeypatch):
    broken = "الدليل االسترشادي لضوابط استخدام الذكاء االصطناعي في التعليم العالي والبحث العلمي"
    english = "Band 8 wavelength 0.43-0.45 EPSG:32636 and clean English abstract text"
    rects = [
        ((40, 700, 560, 760), broken),
        ((40, 600, 560, 630), english),
        ((40, 600, 560, 630), english),  # overlapping duplicate hidden fragment
    ]
    _install_fake_pdf(monkeypatch, rects, f"{broken}\n{english}")
    ext = extract_digital_page("fake.pdf", 0, 1.0, 600, 800)
    assert ext is not None
    assert ext.used_block_level is True
    assert ext.health.usable is False
    assert ext.texts == [english]
    assert len(ext.boxes) == 1
    assert len(ext.rejected_boxes) == 1
    assert ext.rejected_reasons.get("broken_arabic_cmap_ligatures") == 1 or ext.rejected_reasons.get(
        "page_level_arabic_corruption"
    ) == 1
    # Pixel coordinate conversion from PDF bottom-left origin
    assert ext.boxes[0] == (40.0, 170.0, 560.0, 200.0)
    assert ext.diagnostics["duplicate_fragments"] == 1
    assert ext.diagnostics["total_rects"] == 3
    # A scan never mixes a hidden OCR sandwich text layer.
    assert extract_digital_page("fake.pdf", 0, 1.0, 600, 800, is_scan=True) is None


def test_clean_page_all_blocks_accepted_and_mixed_analysis_merges_one_source(monkeypatch):
    from types import SimpleNamespace

    import numpy as np
    from PIL import Image

    from sirag_ocr.ocr import Recognition

    english = "Clean digital page with enough Latin characters to pass the page health threshold."
    rects = [((40, 600, 560, 630), english)]
    _install_fake_pdf(monkeypatch, rects, english)
    ext = extract_digital_page("fake.pdf", 0, 1.0, 600, 800)
    assert ext is not None and ext.used_block_level is False and ext.rejected_boxes == []
    assert ext.texts == [english]

    # Mixed merge: one accepted digital block + one rejected block OCR'd once; overlapping detector
    # box on the digital block is dropped (no duplicate text).
    digital_box = (10.0, 10.0, 190.0, 40.0)
    rejected_box = (10.0, 50.0, 190.0, 80.0)
    extraction = DigitalExtraction(
        boxes=[digital_box],
        texts=["Hello clean digital abstract 0.43-0.45"],
        health=DigitalTextHealth(False, "broken_arabic_cmap_ligatures", 100, 50, 0, 0),
        rejected_boxes=[rejected_box],
        rejected_reasons={"broken_arabic_cmap_ligatures": 1},
        diagnostics={},
        used_block_level=True,
    )
    calls = []

    class FakeReader:
        def recognize(self, crops, crop=False, split=False):
            calls.append(len(crops))
            return [Recognition("نص عربي مقروء", "نص عربي مقروء", 0.9) for _ in crops]

    class FakeLines:
        def detect(self, pixels):
            # Includes a spurious box over the digital block and the rejected block.
            return [digital_box, rejected_box]

    class FakeLayout:
        def detect(self, rgb):
            return []

    models = SimpleNamespace(
        reader=FakeReader(), lines=FakeLines(), layout=FakeLayout(), english=None, couplets=None, tables=None
    )
    gray = Image.fromarray(np.full((100, 200), 255, dtype=np.uint8))
    det = _hybrid_detection(models, gray, extraction, "preserve")
    assert calls == [1]
    assert len(det.boxes) == 2
    assert det.texts[0] == "Hello clean digital abstract 0.43-0.45"
    assert det.texts[1] == "نص عربي مقروء"
    assert det.boxes == [digital_box, rejected_box]
