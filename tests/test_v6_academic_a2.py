"""Unit tests for V6 Stage A2/A3 Academic profile, footnotes, citations, bibliography, and table stitching."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
import pikepdf

from sirag_ocr.book.academic import (
    detect_ruleless_footnotes,
    extract_pdf_academic_metadata,
    is_bibliography_heading,
    stitch_multipage_tables,
)
from sirag_ocr.book.arabic_post import clean_arabic_text, repair_word_pdf_lam_alef
from sirag_ocr.book.convert import build_outputs, resolve_layout_profile
from sirag_ocr.book.export import Block
from sirag_ocr.book.footnotes import separator_rules
from sirag_ocr.book.page import Line, Page
from sirag_ocr.book.roles import Role


def test_word_pdf_lam_alef_and_bidi_citation_parens():
    broken = "الدليل االسترشادي لضوابط االصطناعي المجلس األعلى اإلصدار واالبتكار لالستخدام"
    fixed = repair_word_pdf_lam_alef(broken)
    assert fixed == "الدليل الاسترشادي لضوابط الاصطناعي المجلس الأعلى الإصدار والابتكار للاستخدام"

    cite = "أكدت الدراسات الحديثة )Zhang & Li, 2024( ونتائج المسح )٢٠٢٣( دقة النموذج."
    cleaned = clean_arabic_text(cite, repair_lam_alef=True)
    assert "(Zhang & Li, 2024)" in cleaned
    assert "(٢٠٢٣)" in cleaned


def test_faint_grey_and_ruleless_academic_footnotes():
    # 1. Faint grey separator rule (intensity 175 on 250 white paper) is detected
    gray = np.full((1000, 700), 250, dtype=np.uint8)
    gray[780:782, 420:630] = 175
    found = separator_rules(gray)
    assert any(abs(y - 781.0) <= 2.0 for _, _, y in found)

    # 2. Ruleless bottom footnotes (smaller font + (١)/(2) prefix + vertical gap)
    boxes = [
        (80, 120, 620, 156),
        (80, 180, 620, 216),
        (80, 240, 620, 276),
        (80, 810, 620, 836),  # height 26 <= 0.88 * 36
        (80, 845, 620, 871),
    ]
    texts = [
        "فقرة علمية أولى في المتن الرئيسي للبحث.",
        "فقرة علمية ثانية تعرض نتائج التحليل الإحصائي.",
        "فقرة علمية ثالثة تناقش الدلالات الجغرافية.",
        "(١) انظر: المرجع السابق، ص ٤٥.",
        "(2) See: Anselin (2022), p. 112.",
    ]
    roles = {i: Role.BODY for i in range(5)}
    out = detect_ruleless_footnotes(roles, boxes, texts, 1000.0)
    assert out[0] == Role.BODY and out[2] == Role.BODY
    assert out[3] == Role.FOOTNOTE and out[4] == Role.FOOTNOTE


def test_multipage_table_stitching():
    t1 = Block(
        kind="table",
        caption="جدول (٣): نتائج الانحدار",
        rows=[["المتغير", "المعامل", "الدلالة"], ["الكثافة", "٠.٤٥", "0.001"]],
    )
    fn = Block(kind="note", text="(١) هامش الصفحة الأولى.")
    pb = Block(kind="page_break", text="24")
    t2 = Block(
        kind="table",
        caption="تابع جدول (٣)",
        rows=[["المتغير", "المعامل", "الدلالة"], ["الارتفاع", "-٠.٢٢", "0.014"]],
    )
    stitched = stitch_multipage_tables([t1, fn, pb, t2])
    tbls = [b for b in stitched if b.kind == "table"]
    assert len(tbls) == 1
    assert tbls[0].rows == [
        ["المتغير", "المعامل", "الدلالة"],
        ["الكثافة", "٠.٤٥", "0.001"],
        ["الارتفاع", "-٠.٢٢", "0.014"],
    ]


def test_academic_profile_cross_page_stitch_and_bibliography_docx(tmp_path: Path):
    pb, pl, ci, hd, sf = resolve_layout_profile(
        "academic", page_breaks=True, preserve_layout=True, compress_images=False, hybrid_digital=False
    )
    assert (pb, pl, hd, sf) == (False, False, True, False)
    assert is_bibliography_heading("قائمة المراجع والمصادر:")

    p1 = Page(
        "p0001",
        800,
        1100,
        [
            Line((80, 100, 720, 140), "١- الإطار النظري", "١- الإطار النظري", Role.HEADING, start=True),
            Line((80, 180, 720, 220), "تُشير البيانات المكانية إلى أن التوسع العمراني", "تُشير البيانات المكانية إلى أن التوسع العمراني", Role.BODY, start=True),
            Line((80, 920, 720, 948), "(١) هامش سفلي مستقل في الصفحة الأولى.", "(١) هامش سفلي مستقل في الصفحة الأولى.", Role.FOOTNOTE, start=True),
            Line((380, 1030, 420, 1060), "٢٤", "٢٤", Role.PAGE_NUMBER, start=True),
        ],
        [0, 1, 2, 3],
        [],
        [],
    )
    p2 = Page(
        "p0002",
        800,
        1100,
        [
            Line((80, 100, 720, 140), "يرتبط ارتباطاً وثيقاً بشبكات النقل الإقليمية.", "يرتبط ارتباطاً وثيقاً بشبكات النقل الإقليمية.", Role.BODY, start=False),
            Line((80, 200, 720, 240), "قائمة المراجع والمصادر", "قائمة المراجع والمصادر", Role.HEADING, start=True),
            Line((80, 260, 720, 300), "إبراهيم، محمد (٢٠٢٣). الجغرافيا الكمية. القاهرة.", "إبراهيم، محمد (٢٠٢٣). الجغرافيا الكمية. القاهرة.", Role.BODY, start=False),
            Line((80, 315, 720, 355), "الشريف، سارة (٢٠٢٤). تحليل البيانات المكانية. الرياض.", "الشريف، سارة (٢٠٢٤). تحليل البيانات المكانية. الرياض.", Role.BODY, start=False),
            Line((380, 1030, 420, 1060), "٢٥", "٢٥", Role.PAGE_NUMBER, start=True),
        ],
        [0, 1, 2, 3, 4],
        [],
        [],
    )

    out_dir = tmp_path / "acad_out"
    build_outputs([p1, p2], out_dir, "بحث تجريبي", profile="academic")

    md = (out_dir / "book.md").read_text(encoding="utf-8")
    # Cross-page sentence stitched cleanly with [ص ٢٤] citation tag and footnote isolated!
    assert "التوسع العمراني \\[ص ٢٤\\] يرتبط ارتباطاً وثيقاً" in md
    assert "- إبراهيم، محمد" in md and "- الشريف، سارة" in md
    assert (out_dir / "book.academic.json").is_file()

    with zipfile.ZipFile(out_dir / "book.docx") as zf:
        doc_xml = zf.read("word/document.xml").decode("utf-8")
        styles_xml = zf.read("word/styles.xml").decode("utf-8")
    assert 'w:styleId="Bibliography"' in styles_xml
    assert 'w:hanging="540"' in styles_xml
    assert 'w:pStyle w:val="Bibliography"' in doc_xml


def test_extract_pdf_academic_metadata_bookmarks_and_dois(tmp_path: Path):
    pdf_path = tmp_path / "paper.pdf"
    with pikepdf.Pdf.new() as pdf:
        pg = pdf.add_blank_page(page_size=(595, 842))
        annot = pikepdf.Dictionary(
            Type=pikepdf.Name("/Annot"),
            Subtype=pikepdf.Name("/Link"),
            Rect=[50, 700, 300, 730],
            A=pikepdf.Dictionary(S=pikepdf.Name("/URI"), URI="https://doi.org/10.1016/j.jag.2024.103921"),
        )
        pg.Annots = pdf.make_indirect([pdf.make_indirect(annot)])
        with pdf.open_outline() as outline:
            outline.root.append(pikepdf.OutlineItem("الفصل الأول: المقدمة", 0))
        pdf.save(pdf_path)

    meta = extract_pdf_academic_metadata(pdf_path)
    assert meta["bookmarks"] == [{"title": "الفصل الأول: المقدمة", "page": 1, "level": 1}]
    assert "10.1016/j.jag.2024.103921" in meta["dois"]
