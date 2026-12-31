"""Comprehensive Academic & Scientific Equation Engine for SIRAG Arabic OCR (V6 Stage A4).

Handles all 7 categories of mathematical, statistical, chemical, and Arabic-script academic
equations across scanned books, bilingual research papers, and Word/LaTeX-to-PDF documents:
  1. Display numbered & multi-line equations (separating margin equation numbers like (1), (١-٢), [3.4]);
  2. Inline mathematical & statistical spans inside RTL Arabic prose (BiDi-safe signs & inequalities);
  3. Arabic-script & verbal academic fractions (``ص = أ س² + ب س``, ``الكثافة = عدد السكان / المساحة``);
  4. Advanced calculus, sums, products, integrals, radicals, and matrices;
  5. Statistical & econometric notation (``X̄ ± SD``, ``β̂₁``, ``χ²``, ``R²``, ``p ≤ 0.001***``);
  6. Chemical reactions, equilibrium arrows, ions, isotopes, and compound SI units (``CO₂ + H₂O ⇌ H₂CO₃``, ``Fe³⁺``);
  7. Native clean-room conversion: ``LaTeX / Unicode Math -> AST -> Word OOXML OMML (<m:oMath>) + W3C MathML + LaTeX``.

100% Apache-2.0 clean-room implementation with zero proprietary XSLT files and zero heavy runtime dependencies.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from html import escape as html_escape
from typing import Any
from xml.sax.saxutils import escape as xml_escape

import cv2
import numpy as np

M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

SUP_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁼": "=", "ⁿ": "n", "ⁱ": "i",
}
SUB_MAP = {
    "₀": "0", "₁": "1", "₂": "2", "₃": "3", "₄": "4",
    "₅": "5", "₆": "6", "₇": "7", "₈": "8", "₉": "9",
    "₊": "+", "₋": "-", "₌": "=", "ᵢ": "i", "ⱼ": "j", "ₖ": "k", "ₙ": "n",
}

LATEX_SYMBOLS: dict[str, str] = {
    "\\alpha": "α", "\\beta": "β", "\\gamma": "γ", "\\delta": "δ", "\\epsilon": "ε", "\\varepsilon": "ε",
    "\\zeta": "ζ", "\\eta": "η", "\\theta": "θ", "\\vartheta": "ϑ", "\\iota": "ι", "\\kappa": "κ",
    "\\lambda": "λ", "\\mu": "μ", "\\nu": "ν", "\\xi": "ξ", "\\pi": "π", "\\rho": "ρ",
    "\\sigma": "σ", "\\tau": "τ", "\\upsilon": "υ", "\\phi": "φ", "\\varphi": "ϕ", "\\chi": "χ",
    "\\psi": "ψ", "\\omega": "ω",
    "\\Gamma": "Γ", "\\Delta": "Δ", "\\Theta": "Θ", "\\Lambda": "Λ", "\\Xi": "Ξ", "\\Pi": "Π",
    "\\Sigma": "Σ", "\\Phi": "Φ", "\\Psi": "Ψ", "\\Omega": "Ω",
    "\\pm": "±", "\\mp": "∓", "\\times": "×", "\\div": "÷", "\\cdot": "·", "\\ast": "∗",
    "\\le": "≤", "\\leq": "≤", "\\ge": "≥", "\\geq": "≥", "\\neq": "≠", "\\ne": "≠",
    "\\approx": "≈", "\\equiv": "≡", "\\sim": "∼", "\\simeq": "≃", "\\propto": "∝",
    "\\infty": "∞", "\\partial": "∂", "\\nabla": "∇", "\\in": "∈", "\\notin": "∉",
    "\\subset": "⊂", "\\subseteq": "⊆", "\\cup": "∪", "\\cap": "∩", "\\emptyset": "∅",
    "\\forall": "∀", "\\exists": "∃", "\\to": "→", "\\rightarrow": "→", "\\leftarrow": "←",
    "\\leftrightarrow": "↔", "\\Rightarrow": "⇒", "\\Leftrightarrow": "⇔",
    "\\rightleftharpoons": "⇌", "\\uparrow": "↑", "\\downarrow": "↓",
    "\\degree": "°", "\\permil": "‰", "\\ldots": "…", "\\cdots": "⋯",
    "\\quad": "  ", "\\qquad": "    ", "\\,": " ", "\\;": " ", "\\:": " ", "\\!": "",
}

NARY_COMMANDS: dict[str, str] = {
    "\\sum": "∑",
    "\\prod": "∏",
    "\\coprod": "∐",
    "\\int": "∫",
    "\\iint": "∬",
    "\\iiint": "∭",
    "\\oint": "∮",
    "\\bigcup": "⋃",
    "\\bigcap": "⋂",
}
NARY_CHARS = frozenset(NARY_COMMANDS.values())

ACCENT_COMMANDS: dict[str, str] = {
    "\\bar": "\u0305",
    "\\overline": "\u0305",
    "\\hat": "\u0302",
    "\\widehat": "\u0302",
    "\\tilde": "\u0303",
    "\\widetilde": "\u0303",
    "\\vec": "\u20d7",
    "\\dot": "\u0307",
    "\\ddot": "\u0308",
}

# Margin equation number pattern: (1), (2.4), (١), (٢-٣), [3.1]
_EQ_NUM_EDGE_RE = re.compile(
    r"^(?P<lead>[\(\[][0-9٠-٩۰-۹]{1,3}(?:\s*[.\-–/]\s*[0-9٠-٩۰-۹]{1,3})?[\)\]])\s+(?P<body>.+)$"
    r"|^(?P<body2>.+?)\s+(?P<trail>[\(\[][0-9٠-٩۰-۹]{1,3}(?:\s*[.\-–/]\s*[0-9٠-٩۰-۹]{1,3})?[\)\]])$"
)

# Inline math / chemical / statistical expression detector inside Arabic prose
INLINE_EQUATION_RE = re.compile(
    r"(?:\$(?P<tex>[^$\n]{1,160})\$)"
    r"|(?P<chem>\b(?:[A-Z][a-z]?[₀-₉0-9]*(?:[²³⁴-⁹⁰¹]?[⁺⁻])?)(?:\s*(?:\+|→|⇌|↔)\s*(?:[0-9]*[A-Z][a-z]?[₀-₉0-9]*(?:[²³⁴-⁹⁰¹]?[⁺⁻])?))+)"
    r"|(?P<stat>(?:[A-Za-zα-ωΑ-Ωχ][₀-₉0-9²³ᵢⱼₖ]*|R²|χ²|X\u0304|β\u0302)\s*(?:=|<|>|≤|≥|≠|≈)\s*[-−+]?[0-9٠-٩]+(?:[.,٫][0-9٠-٩]+)?(?:\*{1,3}|%)?)"
    r"|(?P<ar_eq>(?:ص|ق\s*\(\s*س\s*\)|د\s*\(\s*س\s*\))\s*=\s*[^\n،.؛؟]{3,65}[²³+\-×÷=][^\n،.؛؟]{0,40})"
)


@dataclass
class EquationRecord:
    """Structured metadata record for ``book.equations.json`` and page side-cars."""

    id: str
    page: int
    kind: str  # display, inline, digital_pdf
    script: str  # latin, arabic, hybrid, chemical
    latex: str
    mathml: str
    equation_number: str | None = None
    confidence: float = 1.0
    box: tuple[float, float, float, float] | None = None
    crop_file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "page": self.page,
            "kind": self.kind,
            "script": self.script,
            "equation_number": self.equation_number,
            "latex": self.latex,
            "mathml": self.mathml,
            "confidence": round(float(self.confidence), 4),
            "box": [round(float(v), 1) for v in self.box] if self.box else None,
            "crop_file": self.crop_file,
        }


def normalize_unicode_math_chars(text: str) -> str:
    """Fold Unicode Mathematical Alphanumeric Symbols (U+1D400..U+1D7FF from Cambria Math / LaTeX PDFs) to clean chars."""
    if not text:
        return ""
    out: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0x1D400 <= cp <= 0x1D7FF or 0x1EE00 <= cp <= 0x1EEFF:
            out.append(unicodedata.normalize("NFKC", ch))
        elif ch == "−":  # U+2212 MINUS SIGN -> ASCII '-'
            out.append("-")
        else:
            out.append(ch)
    return "".join(out)


def classify_equation_script(latex_or_text: str) -> str:
    s = latex_or_text or ""
    if "⇌" in s or re.search(r"\b(?:CO₂|H₂O|NaCl|O₂|N₂)\b", s):
        return "chemical"
    # Strip LaTeX command names (\frac, \text, \times, \sqrt, etc.) before checking script letters
    stripped = re.sub(r"\\[A-Za-z]+", " ", s)
    has_ar = bool(ARABIC_CHAR_RE.search(stripped))
    has_lat = bool(re.search(r"[A-Za-zα-ωΑ-Ω]", stripped))
    if has_ar and has_lat:
        return "hybrid"
    if has_ar:
        return "arabic"
    return "latin"


def split_equation_number(raw: str) -> tuple[str, str | None]:
    """Separate a leading or trailing equation number ``(1)``, ``(١-٢)``, ``[3.4]`` from the equation body."""
    s = (raw or "").strip()
    # Explicit \tag{...}
    tag_m = re.search(r"\\tag\{([^{}]+)\}", s)
    if tag_m:
        num = f"({tag_m.group(1).strip('()[] ')})"
        body = (s[: tag_m.start()] + s[tag_m.end() :]).strip()
        return body, num
    m = _EQ_NUM_EDGE_RE.match(s)
    if m:
        if m.group("lead") and m.group("body"):
            body = m.group("body").strip()
            if any(op in body for op in ("=", "+", "-", "×", "÷", "\\frac", "\\sum", "\\int", "⇌", "≤", "≥", "^", "_")):
                return body, m.group("lead")
        if m.group("trail") and m.group("body2"):
            body = m.group("body2").strip()
            if any(op in body for op in ("=", "+", "-", "×", "÷", "\\frac", "\\sum", "\\int", "⇌", "≤", "≥", "^", "_")):
                return body, m.group("trail")
    return s, None


def unicode_expr_to_latex(text: str) -> str:
    """Upgrade plain/Unicode mathematical, Arabic, statistical, or chemical text into clean LaTeX."""
    s = normalize_unicode_math_chars(text).strip()
    if not s:
        return ""
    # Convert combining bar/hat (e.g. X\u0304 -> \bar{X}, β\u0302 -> \hat{β})
    s = re.sub(r"([A-Za-zα-ωΑ-Ω\u0621-\u064A])\u0304", r"\\bar{\1}", s)
    s = re.sub(r"([A-Za-zα-ωΑ-Ω\u0621-\u064A])\u0302", r"\\hat{\1}", s)
    s = re.sub(r"([A-Za-zα-ωΑ-Ω\u0621-\u064A])\u0303", r"\\tilde{\1}", s)

    # Convert runs of Unicode superscripts/subscripts into ^{...} and _{...}
    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if s[i] in SUP_MAP:
            buf = []
            while i < n and s[i] in SUP_MAP:
                buf.append(SUP_MAP[s[i]])
                i += 1
            out.append(f"^{{{''.join(buf)}}}")
            continue
        if s[i] in SUB_MAP:
            buf = []
            while i < n and s[i] in SUB_MAP:
                buf.append(SUB_MAP[s[i]])
                i += 1
            out.append(f"_{{{''.join(buf)}}}")
            continue
        out.append(s[i])
        i += 1
    res = "".join(out)
    # Square root symbol √(...) or √x -> \sqrt{...}
    res = re.sub(r"√\(([^()]+)\)", r"\\sqrt{\1}", res)
    res = re.sub(r"√([A-Za-z0-9α-ωΑ-Ω\u0621-\u064A\u0660-\u0669]+)", r"\\sqrt{\1}", res)
    return res


# ---------------------------------------------------------------- Clean-room LaTeX AST Parser


@dataclass
class MathNode:
    kind: str  # row, tok, text, frac, sqrt, sup, sub, subsup, nary, delim, matrix, cases, accent
    val: str = ""
    children: list[MathNode] = field(default_factory=list)
    open_delim: str = "("
    close_delim: str = ")"


class _LatexParser:
    def __init__(self, src: str) -> None:
        self.src = normalize_unicode_math_chars(src)
        self.pos = 0
        self.n = len(self.src)

    def _peek(self) -> str:
        return self.src[self.pos] if self.pos < self.n else ""

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos] in (" ", "\t", "\r", "\n"):
            self.pos += 1

    def _read_cmd(self) -> str:
        start = self.pos
        self.pos += 1  # '\'
        if self.pos < self.n and not self.src[self.pos].isalpha():
            self.pos += 1
            return self.src[start : self.pos]
        while self.pos < self.n and self.src[self.pos].isalpha():
            self.pos += 1
        return self.src[start : self.pos]

    def _read_braced_raw(self) -> str:
        self._skip_ws()
        if self._peek() != "{":
            return self._peek_and_advance()
        self.pos += 1
        depth = 1
        start = self.pos
        while self.pos < self.n and depth > 0:
            ch = self.src[self.pos]
            if ch == "\\" and self.pos + 1 < self.n:
                self.pos += 2
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    res = self.src[start : self.pos]
                    self.pos += 1
                    return res
            self.pos += 1
        return self.src[start : self.pos]

    def _peek_and_advance(self) -> str:
        if self.pos >= self.n:
            return ""
        ch = self.src[self.pos]
        self.pos += 1
        return ch

    def _read_group_or_atom(self) -> MathNode:
        self._skip_ws()
        if self._peek() == "{":
            self.pos += 1
            node = self.parse_until(stop_chars=("}",))
            if self._peek() == "}":
                self.pos += 1
            return node
        atom = self._parse_base_atom()
        return atom if atom is not None else MathNode("tok", "")

    def _read_bracket_opt(self) -> MathNode | None:
        self._skip_ws()
        if self._peek() != "[":
            return None
        self.pos += 1
        node = self.parse_until(stop_chars=("]",))
        if self._peek() == "]":
            self.pos += 1
        return node

    def parse_until(self, stop_chars: tuple[str, ...] = (), stop_cmd: str | None = None) -> MathNode:
        items: list[MathNode] = []
        while self.pos < self.n:
            if self._peek() in stop_chars:
                break
            if stop_cmd and self.src.startswith(stop_cmd, self.pos):
                break
            if self.src[self.pos] in (" ", "\t", "\r", "\n"):
                # Preserve spacing inside Arabic verbal math runs
                self.pos += 1
                if items and items[-1].kind == "tok" and ARABIC_CHAR_RE.search(items[-1].val):
                    items.append(MathNode("tok", " "))
                continue
            node = self._parse_scripted_atom(stop_chars=stop_chars)
            if node is None:
                break
            # Merge adjacent Arabic token runs so HarfBuzz / Word keeps Arabic words connected!
            if (
                items
                and items[-1].kind == "tok"
                and node.kind == "tok"
                and (ARABIC_CHAR_RE.search(items[-1].val) or items[-1].val.endswith(" "))
                and (ARABIC_CHAR_RE.search(node.val) or node.val == " ")
            ):
                items[-1].val += node.val
            else:
                items.append(node)
        if len(items) == 1:
            return items[0]
        return MathNode("row", children=items)

    def _parse_scripted_atom(self, stop_chars: tuple[str, ...] = ()) -> MathNode | None:
        base = self._parse_base_atom(stop_chars=stop_chars)
        if base is None:
            return None

        sub_node: MathNode | None = None
        sup_node: MathNode | None = None
        while True:
            save = self.pos
            self._skip_ws()
            ch = self._peek()
            if ch == "_" and sub_node is None:
                self.pos += 1
                sub_node = self._read_group_or_atom()
            elif ch == "^" and sup_node is None:
                self.pos += 1
                sup_node = self._read_group_or_atom()
            elif ch in SUP_MAP and sup_node is None:
                buf = []
                while self.pos < self.n and self.src[self.pos] in SUP_MAP:
                    buf.append(SUP_MAP[self.src[self.pos]])
                    self.pos += 1
                sup_node = MathNode("tok", "".join(buf))
            elif ch in SUB_MAP and sub_node is None:
                buf = []
                while self.pos < self.n and self.src[self.pos] in SUB_MAP:
                    buf.append(SUB_MAP[self.src[self.pos]])
                    self.pos += 1
                sub_node = MathNode("tok", "".join(buf))
            else:
                self.pos = save
                break

        # N-ary operators (\sum, \int, \prod, ∑, ∫) absorb limits + body expression
        if base.kind == "nary":
            body = self._parse_scripted_atom(stop_chars=stop_chars) or MathNode("tok", "")
            base.children = [
                sub_node or MathNode("row"),
                sup_node or MathNode("row"),
                body,
            ]
            return base

        if sub_node is not None and sup_node is not None:
            return MathNode("subsup", children=[base, sub_node, sup_node])
        if sup_node is not None:
            return MathNode("sup", children=[base, sup_node])
        if sub_node is not None:
            return MathNode("sub", children=[base, sub_node])
        return base

    def _parse_base_atom(self, stop_chars: tuple[str, ...] = ()) -> MathNode | None:
        self._skip_ws()
        if self.pos >= self.n or self._peek() in stop_chars:
            return None
        ch = self._peek()
        if ch == "{":
            self.pos += 1
            inner = self.parse_until(stop_chars=("}",))
            if self._peek() == "}":
                self.pos += 1
            return inner

        if ch in NARY_CHARS:
            self.pos += 1
            return MathNode("nary", val=ch)

        if ch == "√":
            self.pos += 1
            if self._peek() == "(":
                self.pos += 1
                rad_e = self.parse_until(stop_chars=(")",))
                if self._peek() == ")":
                    self.pos += 1
            else:
                rad_e = self._read_group_or_atom()
            return MathNode("sqrt", children=[rad_e])

        if ch == "\\":
            if self.src.startswith("\\\\", self.pos):
                self.pos += 2
                return MathNode("tok", "\n")
            cmd = self._read_cmd()
            if cmd in ("\\frac", "\\dfrac", "\\tfrac", "\\cfrac"):
                num = self._read_group_or_atom()
                den = self._read_group_or_atom()
                return MathNode("frac", children=[num, den])
            if cmd == "\\sqrt":
                deg = self._read_bracket_opt()
                rad = self._read_group_or_atom()
                return MathNode("sqrt", children=[rad, deg] if deg is not None else [rad])
            if cmd in NARY_COMMANDS:
                return MathNode("nary", val=NARY_COMMANDS[cmd])
            if cmd in ACCENT_COMMANDS:
                target = self._read_group_or_atom()
                return MathNode("accent", val=ACCENT_COMMANDS[cmd], children=[target])
            if cmd in ("\\text", "\\textrm", "\\textbf", "\\mathrm", "\\mathbf", "\\mathcal", "\\operatorname"):
                txt = self._read_braced_raw()
                return MathNode("text", val=txt)
            if cmd == "\\left":
                self._skip_ws()
                od = self._read_delim_token()
                inner = self.parse_until(stop_cmd="\\right")
                cd = ")"
                if self.src.startswith("\\right", self.pos):
                    self.pos += len("\\right")
                    self._skip_ws()
                    cd = self._read_delim_token()
                return MathNode("delim", open_delim="" if od == "." else od, close_delim="" if cd == "." else cd, children=[inner])
            if cmd == "\\begin":
                env = self._read_braced_raw().strip()
                end_marker = f"\\end{{{env}}}"
                end_idx = self.src.find(end_marker, self.pos)
                if end_idx == -1:
                    body_raw = self.src[self.pos :]
                    self.pos = self.n
                else:
                    body_raw = self.src[self.pos : end_idx]
                    self.pos = end_idx + len(end_marker)
                return self._parse_environment(env, body_raw)
            if cmd == "\\tag":
                _ = self._read_braced_raw()
                return MathNode("tok", "")
            if cmd in LATEX_SYMBOLS:
                return MathNode("tok", val=LATEX_SYMBOLS[cmd])
            return MathNode("tok", val=cmd.lstrip("\\"))

        # Multi-character Arabic word or number run
        if ARABIC_CHAR_RE.match(ch):
            start = self.pos
            while self.pos < self.n and (
                ARABIC_CHAR_RE.match(self.src[self.pos]) or self.src[self.pos] in "ـ"
            ):
                self.pos += 1
            return MathNode("tok", val=self.src[start : self.pos])
        if ch.isdigit() or ("٠" <= ch <= "٩"):
            start = self.pos
            while self.pos < self.n and (
                self.src[self.pos].isdigit()
                or ("٠" <= self.src[self.pos] <= "٩")
                or (self.src[self.pos] in ".,٫" and self.pos + 1 < self.n and (self.src[self.pos + 1].isdigit() or ("٠" <= self.src[self.pos + 1] <= "٩")))
            ):
                self.pos += 1
            return MathNode("tok", val=self.src[start : self.pos])

        self.pos += 1
        # Check immediate combining accent like X\u0304
        if self.pos < self.n and self.src[self.pos] in ("\u0304", "\u0305", "\u0302", "\u0303", "\u20d7"):
            comb = self.src[self.pos]
            self.pos += 1
            mapped = "\u0305" if comb == "\u0304" else comb
            return MathNode("accent", val=mapped, children=[MathNode("tok", val=ch)])
        return MathNode("tok", val=ch)

    def _read_delim_token(self) -> str:
        if self.pos >= self.n:
            return ""
        if self.src[self.pos] == "\\":
            cmd = self._read_cmd()
            return {"\\{": "{", "\\}": "}", "\\langle": "⟨", "\\rangle": "⟩", "\\|": "‖"}.get(cmd, cmd.lstrip("\\"))
        ch = self.src[self.pos]
        self.pos += 1
        return ch

    def _parse_environment(self, env: str, body_raw: str) -> MathNode:
        row_strs = [r.strip() for r in re.split(r"\\\\", body_raw) if r.strip()]
        rows: list[MathNode] = []
        for r_str in row_strs:
            cell_strs = [c.strip() for c in r_str.split("&")]
            cells = [parse_latex_ast(c) for c in cell_strs]
            rows.append(MathNode("row", children=cells))
        if env == "cases":
            return MathNode("cases", open_delim="{", close_delim="", children=rows)
        delims = {
            "pmatrix": ("(", ")"),
            "bmatrix": ("[", "]"),
            "Bmatrix": ("{", "}"),
            "vmatrix": ("|", "|"),
            "Vmatrix": ("‖", "‖"),
        }.get(env, ("", ""))
        return MathNode("matrix", open_delim=delims[0], close_delim=delims[1], children=rows)


def parse_latex_ast(latex: str) -> MathNode:
    cleaned = (latex or "").strip()
    if cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) >= 4:
        cleaned = cleaned[2:-2].strip()
    elif cleaned.startswith("$") and cleaned.endswith("$") and len(cleaned) >= 2:
        cleaned = cleaned[1:-1].strip()
    parser = _LatexParser(cleaned)
    return parser.parse_until()


# ---------------------------------------------------------------- Native Word OOXML OMML (<m:oMath>) Exporter


def _omml_run(text: str, *, normal: bool = False) -> str:
    if not text:
        return ""
    is_ar = bool(ARABIC_CHAR_RE.search(text))
    rpr = "<m:rPr><m:nor/></m:rPr>" if (normal or is_ar or " " in text) else ""
    space_attr = ' xml:space="preserve"' if (text.startswith(" ") or text.endswith(" ") or "  " in text) else ""
    return f"<m:r>{rpr}<m:t{space_attr}>{xml_escape(text)}</m:t></m:r>"


def _ast_to_omml_inner(node: MathNode) -> str:
    k = node.kind
    if k == "tok":
        return _omml_run(node.val)
    if k == "text":
        return _omml_run(node.val, normal=True)
    if k == "row":
        return "".join(_ast_to_omml_inner(c) for c in node.children)
    if k == "frac":
        num = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        den = _ast_to_omml_inner(node.children[1]) or _omml_run(" ")
        return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"
    if k == "sqrt":
        rad = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        if len(node.children) > 1 and node.children[1].children or (len(node.children) > 1 and node.children[1].val):
            deg = _ast_to_omml_inner(node.children[1])
            return f"<m:rad><m:deg>{deg}</m:deg><m:e>{rad}</m:e></m:rad>"
        return f'<m:rad><m:radPr><m:degHide m:val="on"/></m:radPr><m:deg/><m:e>{rad}</m:e></m:rad>'
    if k == "sup":
        base = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        sup = _ast_to_omml_inner(node.children[1]) or _omml_run(" ")
        return f"<m:sSup><m:e>{base}</m:e><m:sup>{sup}</m:sup></m:sSup>"
    if k == "sub":
        base = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        sub = _ast_to_omml_inner(node.children[1]) or _omml_run(" ")
        return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"
    if k == "subsup":
        base = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        sub = _ast_to_omml_inner(node.children[1]) or _omml_run(" ")
        sup = _ast_to_omml_inner(node.children[2]) or _omml_run(" ")
        return f"<m:sSubSup><m:e>{base}</m:e><m:sub>{sub}</m:sub><m:sup>{sup}</m:sup></m:sSubSup>"
    if k == "nary":
        sub = _ast_to_omml_inner(node.children[0]) if len(node.children) > 0 else ""
        sup = _ast_to_omml_inner(node.children[1]) if len(node.children) > 1 else ""
        body = _ast_to_omml_inner(node.children[2]) if len(node.children) > 2 else _omml_run(" ")
        sub_hide = "" if sub else '<m:subHide m:val="on"/>'
        sup_hide = "" if sup else '<m:supHide m:val="on"/>'
        ch_attr = xml_escape(node.val or "∑")
        return (
            f'<m:nary><m:naryPr><m:chr m:val="{ch_attr}"/>{sub_hide}{sup_hide}</m:naryPr>'
            f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body or _omml_run(' ')}</m:e></m:nary>"
        )
    if k == "accent":
        base = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        ch_attr = xml_escape(node.val or "\u0305")
        return f'<m:acc><m:accPr><m:chr m:val="{ch_attr}"/></m:accPr><m:e>{base}</m:e></m:acc>'
    if k == "delim":
        inner = _ast_to_omml_inner(node.children[0]) or _omml_run(" ")
        od = xml_escape(node.open_delim)
        cd = xml_escape(node.close_delim)
        return f'<m:d><m:dPr><m:begChr m:val="{od}"/><m:endChr m:val="{cd}"/></m:dPr><m:e>{inner}</m:e></m:d>'
    if k in ("matrix", "cases"):
        mrs = []
        for r_node in node.children:
            cells = "".join(f"<m:e>{_ast_to_omml_inner(c) or _omml_run(' ')}</m:e>" for c in r_node.children)
            mrs.append(f"<m:mr>{cells}</m:mr>")
        m_xml = f"<m:m>{''.join(mrs)}</m:m>"
        if node.open_delim or node.close_delim:
            od = xml_escape(node.open_delim)
            cd = xml_escape(node.close_delim)
            return f'<m:d><m:dPr><m:begChr m:val="{od}"/><m:endChr m:val="{cd}"/></m:dPr><m:e>{m_xml}</m:e></m:d>'
        return m_xml
    return ""


def latex_to_omml(
    latex: str,
    *,
    display: bool = True,
    rtl: bool | None = None,
    eq_number: str | None = None,
    include_ns: bool = True,
) -> str:
    """Convert LaTeX or Unicode math expression into native Microsoft Word OOXML OMML."""
    body_tex, auto_num = split_equation_number(latex)
    num = eq_number or auto_num
    is_rtl = bool(ARABIC_CHAR_RE.search(body_tex)) if rtl is None else rtl
    ast = parse_latex_ast(body_tex)
    inner = _ast_to_omml_inner(ast) or _omml_run(body_tex)
    if num and display:
        inner += _omml_run(f"    {num}", normal=True)
    ns = f" {M_NS}" if include_ns else ""
    rtl_tag = "<m:rtl/>" if is_rtl else ""
    omath = f"<m:oMath{ns}>{rtl_tag}{inner}</m:oMath>"
    if display:
        return f"<m:oMathPara{ns}><m:oMathParaPr><m:jc m:val=\"center\"/></m:oMathParaPr><m:oMath>{rtl_tag}{inner}</m:oMath></m:oMathPara>"
    return omath


# ---------------------------------------------------------------- Offline W3C MathML Exporter (HTML & EPUB)


def _ast_to_mathml_inner(node: MathNode) -> str:
    k = node.kind
    if k == "tok":
        v = node.val
        if not v:
            return ""
        if v.isdigit() or ("٠" <= v[0] <= "٩"):
            return f"<mn>{html_escape(v)}</mn>"
        if ARABIC_CHAR_RE.search(v):
            return f"<mtext>{html_escape(v)}</mtext>"
        if len(v) == 1 and v in "+-=×÷±≤≥≠≈<>∈∑∏∫⇌→←↔":
            return f"<mo>{html_escape(v)}</mo>"
        return f"<mi>{html_escape(v)}</mi>"
    if k == "text":
        return f"<mtext>{html_escape(node.val)}</mtext>"
    if k == "row":
        return "<mrow>" + "".join(_ast_to_mathml_inner(c) for c in node.children) + "</mrow>"
    if k == "frac":
        return f"<mfrac>{_ast_to_mathml_inner(node.children[0])}{_ast_to_mathml_inner(node.children[1])}</mfrac>"
    if k == "sqrt":
        if len(node.children) > 1 and (node.children[1].children or node.children[1].val):
            return f"<mroot>{_ast_to_mathml_inner(node.children[0])}{_ast_to_mathml_inner(node.children[1])}</mroot>"
        return f"<msqrt>{_ast_to_mathml_inner(node.children[0])}</msqrt>"
    if k == "sup":
        return f"<msup>{_ast_to_mathml_inner(node.children[0])}{_ast_to_mathml_inner(node.children[1])}</msup>"
    if k == "sub":
        return f"<msub>{_ast_to_mathml_inner(node.children[0])}{_ast_to_mathml_inner(node.children[1])}</msub>"
    if k == "subsup":
        return (
            f"<msubsup>{_ast_to_mathml_inner(node.children[0])}"
            f"{_ast_to_mathml_inner(node.children[1])}{_ast_to_mathml_inner(node.children[2])}</msubsup>"
        )
    if k == "nary":
        op = f"<mo>{html_escape(node.val or '∑')}</mo>"
        sub = _ast_to_mathml_inner(node.children[0]) if len(node.children) > 0 and (node.children[0].children or node.children[0].val) else ""
        sup = _ast_to_mathml_inner(node.children[1]) if len(node.children) > 1 and (node.children[1].children or node.children[1].val) else ""
        body = _ast_to_mathml_inner(node.children[2]) if len(node.children) > 2 else ""
        if sub and sup:
            head = f"<munderover>{op}{sub}{sup}</munderover>"
        elif sub:
            head = f"<munder>{op}{sub}</munder>"
        elif sup:
            head = f"<mover>{op}{sup}</mover>"
        else:
            head = op
        return f"<mrow>{head}{body}</mrow>"
    if k == "accent":
        acc_glyph = {"\u0305": "¯", "\u0302": "^", "\u0303": "~", "\u20d7": "→", "\u0307": "˙", "\u0308": "¨"}.get(node.val, "¯")
        return f'<mover accent="true">{_ast_to_mathml_inner(node.children[0])}<mo>{html_escape(acc_glyph)}</mo></mover>'
    if k == "delim":
        od = f"<mo>{html_escape(node.open_delim)}</mo>" if node.open_delim else ""
        cd = f"<mo>{html_escape(node.close_delim)}</mo>" if node.close_delim else ""
        return f"<mrow>{od}{_ast_to_mathml_inner(node.children[0])}{cd}</mrow>"
    if k in ("matrix", "cases"):
        trs = []
        for r_node in node.children:
            tds = "".join(f"<mtd>{_ast_to_mathml_inner(c)}</mtd>" for c in r_node.children)
            trs.append(f"<mtr>{tds}</mtr>")
        tbl = f"<mtable>{''.join(trs)}</mtable>"
        od = f"<mo>{html_escape(node.open_delim)}</mo>" if node.open_delim else ""
        cd = f"<mo>{html_escape(node.close_delim)}</mo>" if node.close_delim else ""
        return f"<mrow>{od}{tbl}{cd}</mrow>"
    return ""


def latex_to_mathml(
    latex: str,
    *,
    display: bool = True,
    rtl: bool | None = None,
    eq_number: str | None = None,
) -> str:
    """Convert LaTeX or Unicode math expression into offline W3C MathML."""
    body_tex, auto_num = split_equation_number(latex)
    num = eq_number or auto_num
    is_rtl = bool(ARABIC_CHAR_RE.search(body_tex)) if rtl is None else rtl
    ast = parse_latex_ast(body_tex)
    inner = _ast_to_mathml_inner(ast)
    if num and display:
        inner += f'<mspace width="2em"/><mtext>{html_escape(num)}</mtext>'
    disp = "block" if display else "inline"
    dir_attr = ' dir="rtl"' if is_rtl else ' dir="ltr"'
    return f'<math xmlns="http://www.w3.org/1998/Math/MathML" display="{disp}"{dir_attr} data-latex="{html_escape(latex)}">{inner}</math>'


# ---------------------------------------------------------------- Visual 2D Structural Equation Decomposer


def decompose_visual_equation_crop(
    crop_gray: np.ndarray,
    read_subcrop: Callable[[np.ndarray], str],
) -> tuple[str, str | None]:
    """Decompose a 2D display equation image (fractions, Arabic verbal fractions, equation numbers) into LaTeX.

    Detects horizontal fraction bars via morphological horizontal line extraction, reads numerator,
    denominator, left/right expressions, and margin equation numbers using ``read_subcrop``, and
    assembles canonical LaTeX (working for BOTH Arabic verbal fractions and international STEM math!).
    """
    if crop_gray.size == 0:
        return "", None
    gray = crop_gray if crop_gray.ndim == 2 else cv2.cvtColor(crop_gray, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape[:2]
    if h < 14 or w < 24:
        raw = unicode_expr_to_latex(read_subcrop(gray))
        return split_equation_number(raw)

    paper = float(np.percentile(gray, 88))
    ink = (gray < max(90.0, paper - 42.0)).astype(np.uint8) * 255

    # Detect horizontal fraction bar(s): thin horizontal strokes at least 14% of box width (min 36 px)
    min_bar_w = max(36, int(0.14 * w))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (min_bar_w, 1))
    horiz = cv2.morphologyEx(ink, cv2.MORPH_OPEN, horiz_kernel)
    num_labels, _labels, stats, _centroids = cv2.connectedComponentsWithStats(horiz, connectivity=8)

    bars: list[tuple[int, int, int, int]] = []
    for lbl in range(1, num_labels):
        bx, by, bw, bh, _area = (int(stats[lbl, k]) for k in range(5))
        # Must sit vertically inside the middle 18%..82% of the equation box and be thin (<= 8 px)
        if bw >= min_bar_w and bh <= max(8, h // 10) and int(0.16 * h) <= by <= int(0.84 * h):
            # Confirm ink exists both above (numerator) and below (denominator) this bar!
            above_ink = ink[max(0, by - int(0.45 * h)) : max(0, by - 2), bx : bx + bw]
            below_ink = ink[min(h, by + bh + 2) : min(h, by + bh + int(0.45 * h)), bx : bx + bw]
            if above_ink.size > 0 and below_ink.size > 0 and above_ink.sum() > 255 * 10 and below_ink.sum() > 255 * 10:
                bars.append((bx, by, bx + bw, by + bh))

    if not bars:
        # Single-line or multi-line non-fraction display equation
        raw = unicode_expr_to_latex(read_subcrop(gray))
        return split_equation_number(raw)

    # Sort fraction bars left-to-right; process the primary fraction bar
    bars.sort(key=lambda b: -(b[2] - b[0]))
    bx0, by0, bx1, by1 = bars[0]
    pad_x = 4

    num_crop = gray[0 : max(1, by0 - 1), max(0, bx0 - pad_x) : min(w, bx1 + pad_x)]
    den_crop = gray[min(h - 1, by1 + 1) : h, max(0, bx0 - pad_x) : min(w, bx1 + pad_x)]
    left_crop = gray[:, 0 : max(0, bx0 - pad_x)] if bx0 > 24 else None
    right_crop = gray[:, min(w, bx1 + pad_x) : w] if (w - bx1) > 24 else None

    num_txt = unicode_expr_to_latex(read_subcrop(num_crop)) if num_crop.size > 0 else ""
    den_txt = unicode_expr_to_latex(read_subcrop(den_crop)) if den_crop.size > 0 else ""
    left_txt = unicode_expr_to_latex(read_subcrop(left_crop)) if left_crop is not None and left_crop.size > 0 else ""
    right_txt = unicode_expr_to_latex(read_subcrop(right_crop)) if right_crop is not None and right_crop.size > 0 else ""

    # Only wrap genuine Arabic verbal phrases (not Latin/Greek formulas with an Arabic-Indic equation number)
    def _has_arabic_phrase(part: str) -> bool:
        ar_lets = len(re.findall(r"[\u0621-\u064A]", part))
        math_lets = len(re.findall(r"[A-Za-z\u0391-\u03C9]", part))
        return ar_lets >= 3 and ar_lets >= 0.35 * (ar_lets + math_lets)

    def _wrap_ar(part: str) -> str:
        p = part.strip()
        if _has_arabic_phrase(p) and not p.startswith("\\text{"):
            return f"\\text{{{p}}}"
        return p or "1"

    frac_tex = f"\\frac{{{_wrap_ar(num_txt)}}}{{{_wrap_ar(den_txt)}}}"
    is_ar = _has_arabic_phrase(left_txt + " " + right_txt + " " + num_txt + " " + den_txt)
    pure_num_re = re.compile(r"^[\(\[]\s*[0-9٠-٩۰-۹]+(?:[.\-–/][0-9٠-٩۰-۹]+)*\s*[\)\]]$")

    # Extract equation number from margin crop (supports both RTL left-margin and LTR right-margin tags)
    eq_num: str | None = None
    if is_ar:
        left_clean, eq_num = split_equation_number(left_txt)
        if not eq_num and pure_num_re.fullmatch(left_txt.strip()):
            eq_num, left_clean = left_txt.strip(), ""
        right_clean = right_txt.strip()
        if not eq_num and pure_num_re.fullmatch(right_clean):
            eq_num, right_clean = right_clean, ""
        rhs_head = f"\\text{{{right_clean}}} " if _has_arabic_phrase(right_clean) else (f"{right_clean} " if right_clean else "")
        lhs_tail = f" {left_clean.strip()}" if left_clean.strip() else ""
        assembled = f"{rhs_head}{frac_tex}{lhs_tail}".strip()
    else:
        right_clean, eq_num = split_equation_number(right_txt)
        if not eq_num and pure_num_re.fullmatch(right_txt.strip()):
            eq_num, right_clean = right_txt.strip(), ""
        left_clean = left_txt.strip()
        if not eq_num and pure_num_re.fullmatch(left_clean):
            eq_num, left_clean = left_clean, ""
        lhs_head = f"{left_clean} " if left_clean else ""
        rhs_tail = f" {right_clean.strip()}" if right_clean.strip() else ""
        assembled = f"{lhs_head}{frac_tex}{rhs_tail}".strip()

    return assembled, eq_num


def wrap_inline_academic_equations(text: str) -> str:
    """Detect inline statistical, chemical, and algebraic spans inside prose and wrap them as ``$...$``."""
    if not text or len(text) < 3:
        return text

    def _repl(m: re.Match[str]) -> str:
        if m.group("tex") is not None:
            return m.group(0)  # already $...$
        raw = m.group(0).strip()
        tex = unicode_expr_to_latex(raw)
        return f"${tex}$"

    return INLINE_EQUATION_RE.sub(_repl, text)
