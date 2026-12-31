"""Arabic + classical turath alphabet and Unicode normalization helpers.

Philosophy: **strictly as printed**.
- Every character is kept as visually inked on the page (tashkeel, ``٠-٩`` vs ``0-9``,
  dotted final ``ي`` vs dotless ``ى``, ``ة`` vs ``ه``, Quranic/Islamic glyphs).
- Labels are normalized with Unicode NFC so stacked Arabic diacritics always appear in a
  single canonical combining order (e.g. fatha/damma/kasra before shadda, shadda before
  dagger alef ``ٰ``).
- The default SiragOCR alphabet appends the missing Arabic & turath characters onto the exact
  Ketab OCR v9 alphabet so that warm-starting from ``iw4p/ketab-ocr`` ``pytorch/v9.safetensors``
  preserves 1:1 weights for all 181 shared classes and seeds visually identical Arabic classes
  from their closest v9 counterparts.
"""

from __future__ import annotations

import re
import unicodedata

# Exact 181-character alphabet of iw4p/ketab-ocr v9 (index 0 is reserved for CTC blank).
KETAB_V9_ALPHABET: tuple[str, ...] = (
    " ",
    "ا",
    "ی",
    "ر",
    "د",
    "ن",
    "ه",
    "م",
    "و",
    "ب",
    "ت",
    "ک",
    "س",
    "ش",
    "ل",
    "ز",
    "‌",
    ".",
    "گ",
    "ف",
    "خ",
    "ق",
    "ع",
    "،",
    "ج",
    "آ",
    "ح",
    "پ",
    "چ",
    "ط",
    "ص",
    ":",
    "غ",
    "«",
    "»",
    "ذ",
    "ض",
    "ظ",
    "؟",
    "ث",
    "ئ",
    "ِ",
    "e",
    "ً",
    "*",
    "-",
    "!",
    ")",
    "(",
    "a",
    "؛",
    "i",
    "n",
    "o",
    "ژ",
    "۱",
    "ٔ",
    "r",
    "t",
    "1",
    "َ",
    '"',
    "s",
    "ـ",
    "أ",
    "l",
    "2",
    "ّ",
    "۲",
    ",",
    "0",
    "ُ",
    "c",
    "۰",
    "۳",
    "d",
    "3",
    "h",
    "۹",
    "u",
    "ؤ",
    "9",
    "۵",
    "m",
    "۴",
    "5",
    "4",
    "۸",
    "ْ",
    "g",
    "6",
    "۶",
    "p",
    "۷",
    "8",
    "7",
    "y",
    "f",
    "S",
    "A",
    "ء",
    "P",
    "C",
    "b",
    "/",
    "M",
    "v",
    "w",
    "T",
    "k",
    "B",
    "D",
    "R",
    "I",
    "ة",
    "–",
    "E",
    "_",
    "[",
    "]",
    "L",
    "N",
    "H",
    "F",
    "G",
    "W",
    "J",
    "•",
    "O",
    "”",
    "“",
    "إ",
    ";",
    "K",
    "x",
    "z",
    "…",
    "V",
    "U",
    "—",
    "'",
    "=",
    "Y",
    "&",
    "+",
    "ٌ",
    "%",
    "j",
    "’",
    "←",
    "q",
    "Q",
    "Z",
    "·",
    "X",
    "#",
    "é",
    "{",
    "}",
    "ٍ",
    "‘",
    "|",
    "?",
    "$",
    "`",
    ">",
    "×",
    "@",
    "٬",
    "٪",
    "›",
    "٫",
    "ü",
    "‹",
    "\\",
    "^",
    "о",
    "è",
    "<",
    "ö",
    "ä",
)

# Arabic letters, Arabic-Indic digits, diacritics, and classical turath / Quranic symbols
# absent from KETAB_V9_ALPHABET.
ARABIC_EXTRA_CHARS: tuple[str, ...] = (
    # Core Arabic letters missing from Persian v9
    "ك",  # U+0643 ARABIC LETTER KAF
    "ي",  # U+064A ARABIC LETTER YEH (dotted)
    "ى",  # U+0649 ARABIC LETTER ALEF MAKSURA (dotless)
    "ٱ",  # U+0671 ARABIC LETTER ALEF WASLA
    # Arabic-Indic digits (Mashriqi / standard Arabic books)
    "٠",  # U+0660
    "١",  # U+0661
    "٢",  # U+0662
    "٣",  # U+0663
    "٤",  # U+0664
    "٥",  # U+0665
    "٦",  # U+0666
    "٧",  # U+0667
    "٨",  # U+0668
    "٩",  # U+0669
    # Essential Arabic / Quranic diacritics and combining marks
    "\u0670",  # ٰ  ARABIC LETTER SUPERSCRIPT ALEF (dagger alef)
    "\u0653",  # ٓ  ARABIC MADDAH ABOVE
    "\u0655",  # ٕ  ARABIC HAMZA BELOW
    "\u0656",  # ٖ  ARABIC SUBSCRIPT ALEF
    "\u0657",  # ٗ  ARABIC INVERTED DAMMA
    "\u06e1",  # ۡ  ARABIC SMALL HIGH DOTLESS HEAD OF KHAH (Quranic sukun)
    "\u06df",  # ۟  ARABIC SMALL HIGH ROUNDED ZERO
    "\u06e5",  # ۥ  ARABIC SMALL WAW
    "\u06e6",  # ۦ  ARABIC SMALL YEH
    # Honorific signs & classical Islamic / Quranic typographic symbols
    "﴾",  # U+FD3E ORNATE LEFT PARENTHESIS
    "﴿",  # U+FD3F ORNATE RIGHT PARENTHESIS
    "ﷺ",  # U+FDFA ARABIC LIGATURE SALLALLAHOU ALAYHE WASALLAM
    "ﷻ",  # U+FDFB ARABIC LIGATURE JALLAJALALOUHOU
    "۝",  # U+06DD ARABIC END OF AYAH
    "۞",  # U+06DE ARABIC START OF RUB EL HIZB
    "۩",  # U+06E9 ARABIC PLACE OF SAJDAH
    "\u0610",  # ؐ  ARABIC SIGN SALLALLAHOU ALAYHE WASSALLAM
    "\u0611",  # ؑ  ARABIC SIGN ALAYHE ASSALLAM
    "\u0612",  # ؒ  ARABIC SIGN RAHMATULLAH ALAYHE
    "\u0613",  # ؓ  ARABIC SIGN RADI ALLAHOU ANHU
    "٭",  # U+066D ARABIC FIVE POINTED STAR
    "؍",  # U+060D ARABIC DATE SEPARATOR
    "؞",  # U+061E ARABIC TRIPLE DOT PUNCTUATION MARK
    "~",
    "§",
    "÷",
    "±",
    "°",
    # Scientific & mathematical symbols observed in STEM/GeoAI Arabic books (S2)
    "∞",  # U+221E INFINITY
    "π",  # U+03C0 GREEK SMALL LETTER PI
    "²",  # U+00B2 SUPERSCRIPT TWO
    "³",  # U+00B3 SUPERSCRIPT THREE
    "≤",  # U+2264 LESS-THAN OR EQUAL TO
    "≥",  # U+2265 GREATER-THAN OR EQUAL TO
    "≠",  # U+2260 NOT EQUAL TO
    "≈",  # U+2248 ALMOST EQUAL TO
    "∑",  # U+2211 N-ARY SUMMATION
    "√",  # U+221A SQUARE ROOT
    "∈",  # U+2208 ELEMENT OF
    "→",  # U+2192 RIGHTWARDS ARROW
    "↔",  # U+2194 LEFT RIGHT ARROW
    # Academic Greek, Calculus, Statistical, and Chemical superscript/subscript symbols (V6 Stage A4)
    # Appended strictly AFTER index 235 so existing 236-char S3.2 weights remain an exact prefix.
    "α",  # U+03B1 GREEK SMALL LETTER ALPHA
    "β",  # U+03B2 GREEK SMALL LETTER BETA
    "γ",  # U+03B3 GREEK SMALL LETTER GAMMA
    "δ",  # U+03B4 GREEK SMALL LETTER DELTA
    "ε",  # U+03B5 GREEK SMALL LETTER EPSILON
    "θ",  # U+03B8 GREEK SMALL LETTER THETA
    "λ",  # U+03BB GREEK SMALL LETTER LAMDA
    "μ",  # U+03BC GREEK SMALL LETTER MU
    "ρ",  # U+03C1 GREEK SMALL LETTER RHO
    "σ",  # U+03C3 GREEK SMALL LETTER SIGMA
    "τ",  # U+03C4 GREEK SMALL LETTER TAU
    "φ",  # U+03C6 GREEK SMALL LETTER PHI
    "χ",  # U+03C7 GREEK SMALL LETTER CHI
    "ω",  # U+03C9 GREEK SMALL LETTER OMEGA
    "Δ",  # U+0394 GREEK CAPITAL LETTER DELTA
    "Θ",  # U+0398 GREEK CAPITAL LETTER THETA
    "Λ",  # U+039B GREEK CAPITAL LETTER LAMDA
    "Σ",  # U+03A3 GREEK CAPITAL LETTER SIGMA
    "Φ",  # U+03A6 GREEK CAPITAL LETTER PHI
    "Ω",  # U+03A9 GREEK CAPITAL LETTER OMEGA
    "∂",  # U+2202 PARTIAL DIFFERENTIAL
    "∇",  # U+2207 NABLA
    "∏",  # U+220F N-ARY PRODUCT
    "∫",  # U+222B INTEGRAL
    "⇌",  # U+21CC RIGHTWARDS HARPOON OVER LEFTWARDS HARPOON (chemical equilibrium)
    "↑",  # U+2191 UPWARDS ARROW
    "↓",  # U+2193 DOWNWARDS ARROW
    "‰",  # U+2030 PER MILLE SIGN
    "⁰",  # U+2070 SUPERSCRIPT ZERO
    "¹",  # U+00B9 SUPERSCRIPT ONE
    "⁴",  # U+2074 SUPERSCRIPT FOUR
    "⁵",  # U+2075 SUPERSCRIPT FIVE
    "⁶",  # U+2076 SUPERSCRIPT SIX
    "⁷",  # U+2077 SUPERSCRIPT SEVEN
    "⁸",  # U+2078 SUPERSCRIPT EIGHT
    "⁹",  # U+2079 SUPERSCRIPT NINE
    "⁺",  # U+207A SUPERSCRIPT PLUS SIGN
    "⁻",  # U+207B SUPERSCRIPT MINUS SIGN
    "₀",  # U+2080 SUBSCRIPT ZERO
    "₁",  # U+2081 SUBSCRIPT ONE
    "₂",  # U+2082 SUBSCRIPT TWO
    "₃",  # U+2083 SUBSCRIPT THREE
    "₄",  # U+2084 SUBSCRIPT FOUR
    "₅",  # U+2085 SUBSCRIPT FIVE
    "₆",  # U+2086 SUBSCRIPT SIX
    "₇",  # U+2087 SUBSCRIPT SEVEN
    "₈",  # U+2088 SUBSCRIPT EIGHT
    "₉",  # U+2089 SUBSCRIPT NINE
    "»",  # filtered by dedup below if already present
)


def _dedup(seq: tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for ch in seq:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    return tuple(out)


DEFAULT_ALPHABET: list[str] = list(_dedup(KETAB_V9_ALPHABET + ARABIC_EXTRA_CHARS))

# When warm-starting the CTC linear head from Ketab OCR v9, copy weights from visually
# identical (or very close) v9 characters for new Arabic classes instead of cold random init.
# Note: ٤, ٥, ٦ are intentionally omitted because their shapes differ from Persian ۴, ۵, ۶.
WARM_START_FALLBACK: dict[str, str] = {
    "ك": "ک",
    "ي": "ی",
    "ى": "ی",
    "ٱ": "ا",
    "٠": "۰",
    "١": "۱",
    "٢": "۲",
    "٣": "۳",
    "٧": "۷",
    "٨": "۸",
    "٩": "۹",
    "٭": "*",
    "≤": "<",
    "≥": ">",
    "≠": "=",
    "≈": "=",
    "²": "2",
    "³": "3",
    "→": "←",
    "⁰": "0",
    "¹": "1",
    "⁴": "4",
    "⁵": "5",
    "⁶": "6",
    "⁷": "7",
    "⁸": "8",
    "⁹": "9",
    "⁺": "+",
    "⁻": "-",
    "₀": "0",
    "₁": "1",
    "₂": "2",
    "₃": "3",
    "₄": "4",
    "₅": "5",
    "₆": "6",
    "₇": "7",
    "₈": "8",
    "₉": "9",
    "μ": "u",
    "ρ": "p",
    "ω": "w",
    "χ": "x",
}

ARABIC_DIACRITICS_RE = re.compile(r"[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]")
ARABIC_LETTER_RE = re.compile(r"[\u0621-\u063a\u0641-\u064a\u0671\u067e\u0686\u0698\u06a9\u06af\u06cc]")
ARABIC_WORD_RE = re.compile(r"[\u0621-\u064a\u0671-\u06d3\u06fa-\u06fc]{2,}")

# Fold Persian/Arabic variants and hamza carriers for diagnostic scoring & consensus alignment
# (NEVER applied to printed-page training labels!).
BASE_FOLD = str.maketrans(
    {
        "ي": "ى",
        "ی": "ى",
        "ئ": "ى",
        "ک": "ك",
        "ة": "ه",
        "ۀ": "ه",
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "ـ": "",
        "۰": "0",
        "۱": "1",
        "۲": "2",
        "۳": "3",
        "۴": "4",
        "۵": "5",
        "۶": "6",
        "۷": "7",
        "۸": "8",
        "۹": "9",
        "٠": "0",
        "١": "1",
        "٢": "2",
        "٣": "3",
        "٤": "4",
        "٥": "5",
        "٦": "6",
        "٧": "7",
        "٨": "8",
        "٩": "9",
    }
)

# Dotless Arabic/Persian skeleton (rasm) for cross-page running header matching tolerant of dot errors.
RASM_SKELETON = str.maketrans(
    {
        **dict.fromkeys("بپتثنیيئى", "ٮ"),
        **dict.fromkeys("جچحخ", "ح"),
        **dict.fromkeys("دذ", "د"),
        **dict.fromkeys("رزژ", "ر"),
        **dict.fromkeys("سش", "س"),
        **dict.fromkeys("صض", "ص"),
        **dict.fromkeys("طظ", "ط"),
        **dict.fromkeys("عغ", "ع"),
        **dict.fromkeys("فق", "ف"),
        **dict.fromkeys("کكگ", "ک"),
        **dict.fromkeys("آأإٱ", "ا"),
        **dict.fromkeys("ةهۀ", "ه"),
    }
)


def normalize_label(text: str) -> str:
    """Canonical printed-page label normalization: NFC (deterministic diacritic order) + edge whitespace strip."""
    text = unicodedata.normalize("NFC", text.strip())
    # Collapse repeated spaces inside a line while preserving single spaces and ZWNJ.
    return re.sub(r"[ \t\u00a0]+", " ", text)


def strip_diacritics(text: str) -> str:
    """Remove Arabic combining diacritics/tashkeel (for diagnostic scoring & base-letter consensus)."""
    return ARABIC_DIACRITICS_RE.sub("", text)


def base_text(text: str) -> str:
    """Diacritic-stripped, dot/hamza/digit-folded base text for robust consensus alignment."""
    s = strip_diacritics(unicodedata.normalize("NFC", text or ""))
    s = s.translate(BASE_FOLD)
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def rasm_skeleton(text: str) -> str:
    """Dotless, diacritic-free skeleton of letters only (for matching running headers across pages)."""
    s = strip_diacritics(text or "")
    s = re.sub(r"[0-9۰-۹٠-٩\s\W_ـ]", "", s)
    return s.translate(RASM_SKELETON)
