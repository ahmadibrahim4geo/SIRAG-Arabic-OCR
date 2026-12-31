"""Arabic Unicode normalization, stacked-ligature rescue, diacritic control, and RTL cleanup for SIRAG Arabic OCR."""

from __future__ import annotations

import re
import unicodedata

from ..alphabet import strip_diacritics

# Arabic Presentation Forms-A (FB50..FDFF) & Forms-B (FE70..FEFF) -> canonical Arabic (0600..06FF)
_PRES_FORMS_RE = re.compile(r"[\uFB50-\uFDFF\uFE70-\uFEFF]")
# Stray invisible BiDi / zero-width control chars that corrupt Word RTL rendering
_BIDI_JUNK_RE = re.compile(r"[\u200B\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([،؛؟.!:,;])")
_ARABIC_LETTER_RE = re.compile(r"[\u0621-\u064A\u0671-\u06D3]")

# Unambiguous OCR misreads of the stacked vertical 'في' ligature strictly between Arabic letters/words.
# None of these isolated tokens (ي، ف، يج، يخ، يح، يف، يفخ، فخ، ـي) is a valid standalone Arabic word in prose.
_STACKED_FI_RE = re.compile(
    r"(?<=[\u0621-\u064A\u0671-\u06D3\u064B-\u065F»)])\s+(?:ي|ف|يج|يخ|يح|يف|يفخ|فخ|ـي)\s+(?=[\u0621-\u064A\u0671-\u06D3«(0-9٠-٩])"
)
# Specific unambiguous desktop-publishing OCR artifacts
_PROF_DOT_RE = re.compile(r"أ\s*٠\s*د\s*\.")
_JUGHRAAFI_RE = re.compile(r"\b(ال)?جغرايف\b")
# Word-to-PDF decomposed Lam-Alef ligatures (e.g. االسترشادي -> الاسترشادي, األعلى -> الأعلى, اإلصدار -> الإصدار)
_BROKEN_LAM_ALEF_RE = re.compile(
    r"(?<!\S)(و|ف|ب|ك|ل)?(?:(اال)(?=[\u0621-\u064A]{2})|(األ)|(اإل)|(اآل))"
)
_BROKEN_LIL_ALEF_RE = re.compile(r"(?<!\S)لال(?=ست|عت|خت|قت|شت|نت|بت|لت|كت|جت|مت|رت|طلا|صط)")
# Inverted parentheses around academic years or Latin citations in BiDi Word PDFs: )2024( or )Smith, 2023(
_INVERTED_CITE_PARENS_RE = re.compile(
    r"\)([0-9٠-٩]{1,4}(?:\s*[-–/،,]\s*[0-9٠-٩]{1,4})?|[A-Za-z][A-Za-z0-9\s.,;&\-]{1,60}[0-9]{2,4}[a-z]?)\("
)

# Quranic symbols & marks we never corrupt when normalizing presentation forms
_KEEP_CHARS = frozenset("ﷺﷻ۝۞﴾﴿")


def normalize_arabic_presentation_forms(text: str) -> str:
    """Normalize legacy Arabic Presentation Forms (FB50-FDFF, FE70-FEFF) to standard Unicode Arabic."""
    if not text or not _PRES_FORMS_RE.search(text):
        return text
    out: list[str] = []
    for ch in text:
        if ch in _KEEP_CHARS:
            out.append(ch)
        elif "\ufb50" <= ch <= "\ufdff" or "\ufe70" <= ch <= "\ufeff":
            out.append(unicodedata.normalize("NFKC", ch))
        else:
            out.append(ch)
    return "".join(out)


def rescue_stacked_arabic_ocr_ligatures(text: str) -> str:
    """Conservatively rescue unambiguous stacked-font OCR artifacts (such as vertical 'في' ligatures)."""
    if not text or not _ARABIC_LETTER_RE.search(text):
        return text
    s = _STACKED_FI_RE.sub(" في ", text)
    # Run a second pass for back-to-back stacked 'في' tokens on the same line
    s = _STACKED_FI_RE.sub(" في ", s)
    s = _PROF_DOT_RE.sub("أ.د.", s)
    s = _JUGHRAAFI_RE.sub(lambda m: f"{m.group(1) or ''}جغرافي", s)
    return s


def repair_word_pdf_lam_alef(text: str) -> str:
    """Repair decomposed Word-to-PDF Lam-Alef sequences (اال->الا, األ->الأ, اإل->الإ, اآل->الآ)."""
    if not text or not _ARABIC_LETTER_RE.search(text):
        return text

    def _repl(m: re.Match[str]) -> str:
        pre = m.group(1) or ""
        if m.group(2):
            return f"{pre}الا"
        if m.group(3):
            return f"{pre}الأ"
        if m.group(4):
            return f"{pre}الإ"
        return f"{pre}الآ"

    s = _BROKEN_LAM_ALEF_RE.sub(_repl, text)
    s = _BROKEN_LIL_ALEF_RE.sub("للا", s)
    return s


def clean_arabic_text(
    text: str,
    *,
    diacritics_mode: str = "preserve",
    rescue_ligatures: bool = True,
    repair_lam_alef: bool = False,
) -> str:
    """Clean Arabic/bilingual OCR or digital-PDF text safely without altering real words.

    ``diacritics_mode``:
      - ``"preserve"`` (default): keeps all printed tashkeel and Quranic glyphs intact.
      - ``"strip"``: removes Arabic diacritical marks for clean unvocalized searchable text.
    """
    if not text:
        return ""
    s = normalize_arabic_presentation_forms(text)
    s = _BIDI_JUNK_RE.sub("", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    if _ARABIC_LETTER_RE.search(s):
        if rescue_ligatures:
            s = rescue_stacked_arabic_ocr_ligatures(s)
        if repair_lam_alef:
            s = repair_word_pdf_lam_alef(s)
        s = _INVERTED_CITE_PARENS_RE.sub(r"(\1)", s)
        s = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", s)
        # Fix inverted Arabic guillemets »text« -> «text» when clearly swapped
        if "»" in s and "«" in s and s.find("»") < s.find("«") and s.count("»") == s.count("«"):
            s = s.replace("»", "\x00").replace("«", "»").replace("\x00", "«")
    if diacritics_mode == "strip":
        s = strip_diacritics(s)
    return s
