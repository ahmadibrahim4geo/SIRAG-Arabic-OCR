"""EPUB 3 writer for Arabic books: RTL page progression, nested TOC, semantic turath styles."""

from __future__ import annotations

import uuid
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from urllib.parse import quote

from .layout_fidelity import detect_image_format, optimize_image_bytes
from .render import CSS
from .toc import TocEntry, chunk_file, nav_html

XHTML = (
    '<?xml version="1.0" encoding="utf-8"?><html xmlns="http://www.w3.org/1999/xhtml" xml:lang="ar" dir="rtl">'
    '<head><title>{title}</title><link rel="stylesheet" href="style.css"/></head><body>{body}</body></html>'
)


def write_epub(
    path: str | Path,
    title: str,
    chunks: Sequence[str],
    toc: Sequence[TocEntry],
    assets: dict[str, bytes],
    *,
    compress_images: bool = False,
) -> None:
    items, spine = [], []
    packed_assets: list[tuple[str, bytes, str]] = []
    href_rewrites: dict[str, str] = {}

    for name, data in sorted(assets.items()):
        out_name, out_data = name, data
        if compress_images:
            opt_data, ext, _ = optimize_image_bytes(data)
            out_data = opt_data
            suffix = Path(name).suffix.lower()
            wanted = ".jpg" if ext == "jpg" else f".{ext}"
            keep_suffix = suffix == wanted or (ext == "jpg" and suffix == ".jpeg")
            if not keep_suffix:
                out_name = str(Path(name).with_suffix(wanted)).replace("\\", "/")
                old_href = escape(quote(name, safe="/._-~"), quote=True)
                new_href = escape(quote(out_name, safe="/._-~"), quote=True)
                href_rewrites[f"assets/{old_href}"] = f"assets/{new_href}"
        _ext, mime = detect_image_format(out_data, out_name)
        packed_assets.append((out_name, out_data, mime))

    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("mimetype", "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        z.writestr(
            "META-INF/container.xml",
            '<?xml version="1.0"?>'
            '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
            '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
            "</rootfiles></container>",
        )
        for k, body in enumerate(chunks):
            if href_rewrites:
                for old_s, new_s in href_rewrites.items():
                    if old_s in body:
                        body = body.replace(old_s, new_s)
            z.writestr(f"OEBPS/{chunk_file(k)}", XHTML.format(title=k + 1, body=body))
            items.append(f'<item id="p{k}" href="{chunk_file(k)}" media-type="application/xhtml+xml"/>')
            spine.append(f'<itemref idref="p{k}"/>')
        for k, (name, data, mime) in enumerate(packed_assets):
            z.writestr(f"OEBPS/assets/{name}", data, compress_type=zipfile.ZIP_STORED)
            href = escape(quote(name, safe="/._-~"), quote=True)
            items.append(f'<item id="a{k}" href="assets/{href}" media-type="{mime}"/>')
        z.writestr("OEBPS/style.css", CSS)
        z.writestr(
            "OEBPS/nav.xhtml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<html xmlns="http://www.w3.org/1999/xhtml" '
            'xmlns:epub="http://www.idpf.org/2007/ops" xml:lang="ar" dir="rtl">'
            f"<head><title>{escape(title)}</title></head>"
            f'<body><nav epub:type="toc">{nav_html(toc)}</nav></body></html>',
        )
        modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        z.writestr(
            "OEBPS/content.opf",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="id">'
            '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
            f'<dc:identifier id="id">urn:uuid:{uuid.uuid4()}</dc:identifier>'
            f"<dc:title>{escape(title)}</dc:title><dc:language>ar</dc:language>"
            f'<meta property="dcterms:modified">{modified}</meta></metadata>'
            '<manifest><item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
            f'<item id="css" href="style.css" media-type="text/css"/>{"".join(items)}</manifest>'
            f'<spine page-progression-direction="rtl">{"".join(spine)}</spine></package>',
        )
