"""Reading-order completeness regression tests.

A real hybrid-digital conversion of a Geography textbook page raised
``ValueError: page.order must list every line index exactly once`` because
``Role.OTHER`` lines (ornaments / watermarks) were dropped from ``rules._order``.
"""

from __future__ import annotations

from sirag_ocr.book.page import Line, Page
from sirag_ocr.book.roles import Role
from sirag_ocr.book.rules import order_page


def test_order_includes_role_other_once():
    boxes = [
        (100.0, 20.0, 500.0, 45.0),  # header
        (100.0, 80.0, 900.0, 110.0),  # body 1
        (100.0, 120.0, 820.0, 150.0),  # body 2
        (650.0, 400.0, 900.0, 700.0),  # OTHER stamp/ornament
        (450.0, 950.0, 500.0, 975.0),  # page number
    ]
    texts = ["ترويسة", "سطر أول", "سطر ثان", "ختم", "١٢"]
    roles = [Role.HEADER, Role.BODY, Role.BODY, Role.OTHER, Role.PAGE_NUMBER]

    order = order_page(boxes, texts, 1000.0, 1000.0, roles)

    assert sorted(order) == list(range(len(boxes)))
    assert len(order) == len(set(order))
    assert order[0] == 0
    # Semantic flow stays intact and the OTHER line remains present after the flow.
    assert order.index(1) < order.index(2) < order.index(4)
    assert order.index(3) > order.index(4)


def test_page_accepts_complete_order_with_other_line():
    boxes = [
        (100, 80, 900, 110),
        (650, 400, 900, 700),
    ]
    texts = ["نص", "ختم"]
    roles = [Role.BODY, Role.OTHER]
    order = order_page(boxes, texts, 1000.0, 1000.0, roles)
    page = Page(
        name="p0001",
        width=1000,
        height=1000,
        lines=[
            Line(box=boxes[i], text=texts[i], visual=texts[i], role=roles[i]) for i in range(len(boxes))
        ],
        order=order,
        pairs=[],
        assets=[],
    )
    assert [line.role for line in page.lines] == [Role.BODY, Role.OTHER]
    assert sorted(page.order) == [0, 1]
