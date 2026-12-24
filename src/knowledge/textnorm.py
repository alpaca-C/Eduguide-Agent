# Text normalization for knowledge-graph construction.
#
# Two jobs:
#   1. Make substring comparison trustworthy.  PDF extraction inserts spaces
#      between every CJK character in some books (measured: 48% of CJK chars
#      in 《电磁学》 are followed by a space), so a verbatim evidence quote can
#      only be verified after whitespace is stripped from both sides.
#   2. Recognise front matter (copyright page, ISBN, preface) so it never
#      becomes a concept.

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..documents.chunker import TextChunk


# Whitespace plus zero-width characters that PDF parsers like to emit.
_WS_RE = re.compile(r"[\s ​-‍⁠﻿]+")
# Full-width / half-width brackets: remove the bracket and its contents.
_PAREN_RE = re.compile(r"[（(【\[][^）)】\]]*[）)】\]]")
# Everything that is not a letter/digit/CJK character.
_NON_WORD_RE = re.compile(r"[\W_]+")

# Front-matter markers, split by how likely they are to occur in body text.
# Strong markers can appear anywhere in the leading region; weak ones (e.g.
# "出版社" in a citation) are only trusted for the first few chunks.
_STRONG_RE = re.compile(
    r"ISBN|图书在版编目|版权所有|经销|印刷|定价|开本|责任编辑|封面设计|"
    r"二维码|Abook|数字课程|在线课程|服务热线",
    re.IGNORECASE,
)
# "出版社" is deliberately absent: it shows up in body-text citations
# (measured false positive at chapter 1, chunk 1 of 《数学物理方法》).
_WEAK_RE = re.compile(r"前\s*言|序\s*言|目\s*录|编\s*者|主\s*编")
_WEAK_MAX_INDEX = 8

# Backwards-compatible alias used by scripts/tests.
_FRONT_MATTER_RE = re.compile(
    _STRONG_RE.pattern + "|" + _WEAK_RE.pattern, re.IGNORECASE
)

# How many leading chunks of chapter 1 may count as front matter.  One imported
# book carries a 14-chunk table of contents, so the window has to be generous;
# the keyword/TOC tests do the actual selecting.
FRONT_MATTER_MAX_INDEX = 40
# A real TOC sits at the very front.  A "TOC-looking" chunk far into chapter 1
# is body prose with section numbers, so it must not anchor the region rule —
# otherwise everything before it (most of the chapter) is dropped.
FRONT_MATTER_TOC_MAX_INDEX = 20
# Minimum evidence length (after normalization) — short quotes match everywhere.
MIN_QUOTE_LEN = 8

_SECTION_RE = re.compile(r"\d+\.\d+")
# Dot leaders only count when they lead to a page number or line end. Chinese
# prose uses "……" as an ellipsis, so a bare "…" run is not a TOC signal.
_DOTS_RE = re.compile(r"(?:\.{3,}|…{2,}|·{3,}|．{3,})\s*(?=\d)")
# A TOC line ends with a page number ("1.1 概述 2"); body lines end with 。/字.
_PAGE_END_RE = re.compile(r"\d{1,4}\s*$")
_CJK_CHAR_RE = re.compile(r"[㐀-䶿一-鿿]")
_ASCII_LETTER_RE = re.compile(r"[A-Za-z]")


def normalize_cjk(text: str) -> str:
    """NFKC + strip *all* whitespace, for substring comparison only."""
    if not text:
        return ""
    return _WS_RE.sub("", unicodedata.normalize("NFKC", text))


def verify_quote(quote: str, chunk_text: str, min_len: int = MIN_QUOTE_LEN) -> bool:
    """True if `quote` appears verbatim in `chunk_text` (whitespace-insensitive)."""
    q = normalize_cjk(quote)
    if len(q) < min_len:
        return False
    return q in normalize_cjk(chunk_text)


def normalize_concept_name(name: str) -> str:
    """Collapse spelling variants to one dedup key.

    '  关系 模型（Relational Model） ' -> '关系模型'
    'Cauchy - Riemann 方程'            -> 'cauchyriemann方程'  (hyphen/space gone)
    """
    if not name:
        return ""
    s = unicodedata.normalize("NFKC", name).strip().lower()
    s = _PAREN_RE.sub("", s)
    return _NON_WORD_RE.sub("", s)


def chunk_position(chunk_id: str, fallback_index: int = 0) -> tuple[int, int]:
    """(chapter_number, index_in_chapter) derived from a chunk id.

    Falls back to (1, fallback_index) when the id carries no chapter slug —
    which is exactly the failed-chapter-detection case.
    """
    m = re.search(r"_Ch(\d+)_(\d+)(?:_v\d+)?$", chunk_id or "")
    if m:
        return int(m.group(1)), int(m.group(2))
    return 1, fallback_index


def _keyword_hit(text: str, index_in_chapter: int) -> bool:
    if _STRONG_RE.search(text):
        return True
    return index_in_chapter <= _WEAK_MAX_INDEX and bool(_WEAK_RE.search(text))


def looks_like_toc(text: str) -> bool:
    """Table-of-contents heuristic: section numbers and dot leaders, densely.

    Measured on the real books: real textbook prose contains section names
    ("1.1 数据库系统概述") but almost never dot leaders, while a TOC chunk has
    8-17 `N.M` markers or a run of `......`.

    A high ``N.M`` count alone is not enough: chapter bodies with subsection
    headings ("8.1.1 词形态分析") also reach 8+ markers (measured: 23 of 92
    body chunks of a hand-formatted NLP handout). Real TOC lines are short and
    end with a page number, so require that shape for this branch.
    """
    text = text or ""
    sections = len(_SECTION_RE.findall(text))
    dots = len(_DOTS_RE.findall(text))
    if dots >= 2 or (dots >= 1 and sections >= 2):
        return True
    if sections >= 8:
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        page_ends = sum(
            1 for ln in lines
            if len(ln) <= 60 and _SECTION_RE.search(ln) and _PAGE_END_RE.search(ln)
        )
        return page_ends >= 3
    return False


def looks_like_ocr_junk(text: str) -> bool:
    """Mostly Latin letters but almost no Chinese — garbled scan noise."""
    text = text or ""
    if len(text) < 30:
        return False
    letters = len(_ASCII_LETTER_RE.findall(text))
    cjk = len(_CJK_CHAR_RE.findall(text))
    return letters / len(text) > 0.35 and cjk / len(text) < 0.25


def is_front_matter(chunk: "TextChunk", doc_chunk_index: int | None = None) -> bool:
    """True for copyright/ISBN/preface/TOC/OCR-noise chunks.

    Position gate first (cheap), then keyword, TOC density or junk ratio.
    Works per chunk; `classify_front_matter` adds the contiguous-region rule
    that catches preface prose sitting between the copyright page and the TOC.
    """
    idx = chunk.chunk_index if doc_chunk_index is None else doc_chunk_index
    chapter_no, index_in_chapter = chunk_position(
        getattr(chunk, "chunk_id", ""), idx
    )
    if chapter_no != 1 or index_in_chapter > FRONT_MATTER_MAX_INDEX:
        return False
    text = getattr(chunk, "text", "") or ""
    return bool(
        _keyword_hit(text, index_in_chapter)
        or looks_like_toc(text)
        or looks_like_ocr_junk(text)
    )


def classify_front_matter(chunks: list["TextChunk"]) -> set[str]:
    """Chunk ids that must not be fed to concept extraction.

    Everything before the last TOC-looking block in the leading region is
    front matter: a preface is prose with no ISBN and no dot leaders, so a
    per-chunk test alone would keep it.
    """
    by_doc: dict[str, list] = {}
    for ch in chunks:
        chapter_no, idx = chunk_position(
            getattr(ch, "chunk_id", ""), getattr(ch, "chunk_index", 0)
        )
        if chapter_no != 1 or idx > FRONT_MATTER_MAX_INDEX:
            continue
        by_doc.setdefault(getattr(ch, "doc_filename", ""), []).append((idx, ch))

    dropped: set[str] = set()
    for _doc, entries in by_doc.items():
        entries.sort(key=lambda x: x[0])
        last_toc = -1
        for i, (idx, ch) in enumerate(entries):
            if (idx <= FRONT_MATTER_TOC_MAX_INDEX
                    and looks_like_toc(getattr(ch, "text", "") or "")):
                last_toc = i
        for i, (idx, ch) in enumerate(entries):
            text = getattr(ch, "text", "") or ""
            if (i <= last_toc
                    or _keyword_hit(text, idx)
                    or looks_like_ocr_junk(text)):
                dropped.add(ch.chunk_id)

    # Chunk ids are only unique when the title yields a chapter slug. Documents
    # with unnumbered chapter titles reuse ids across chapters (file_0, file_1,
    # …), so dropping one id would drop the same index of every chapter —
    # measured: one hand-formatted handout lost 86 of 92 chunks this way.
    # Only drop an id when *every* chunk carrying it is a candidate; otherwise
    # leave the body chunks in and let a few front-matter lines through.
    counts = Counter(getattr(ch, "chunk_id", "") for ch in chunks)
    dropped_counts = Counter(
        getattr(ch, "chunk_id", "") for ch in chunks
        if getattr(ch, "chunk_id", "") in dropped
    )
    return {cid for cid in dropped if dropped_counts[cid] == counts[cid]}
