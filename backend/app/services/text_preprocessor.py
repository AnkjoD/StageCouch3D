"""Academic Text & Formula Preprocessor for PDFs, Slides, and MiniLM Embeddings."""

from __future__ import annotations

import re


LATEXIT_RE = re.compile(r"<latexit[^>]*>.*?</latexit>", re.IGNORECASE | re.DOTALL)
XML_TAG_RE = re.compile(r"<[^>]{1,120}>")
INLINE_LATEX_RE = re.compile(r"\$[^$]{1,200}\$")
LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\s*(?:\{[^}]*\})*")
BINARY_TABLE_RE = re.compile(r"(?:(?:\b[01]\b)\s+){6,}\b[01]\b")
PDF_HYPHEN_RE = re.compile(r"([a-zA-ZÀ-ỹ])-\s*\n\s*([a-zA-ZÀ-ỹ])")
DENSE_MATH_EXPR_RE = re.compile(
    r"[A-Za-z0-9_]*\([^()\n]*\|[^()\n]*\)(?:\|\|\s*[A-Za-z0-9_]*\([^()\n]*\))?"
)


def clean_academic_text(text: str) -> str:
    """Strip <latexit> base64 tags, LaTeX commands, binary bit tables, and PDF hyphen breaks."""
    if not text:
        return ""
    s = LATEXIT_RE.sub(" ", text)
    s = XML_TAG_RE.sub(" ", s)
    s = INLINE_LATEX_RE.sub(" ", s)
    s = LATEX_CMD_RE.sub(" ", s)
    s = BINARY_TABLE_RE.sub(" ", s)
    s = PDF_HYPHEN_RE.sub(r"\1\2", s)
    s = re.sub(r"[ \t]+", " ", s)
    return s.strip()


def clean_for_embedding(text: str) -> str:
    """Clean text and strip dense symbolic math expressions before MiniLM tokenization."""
    s = clean_academic_text(text)
    s = DENSE_MATH_EXPR_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s if s else text.strip()
