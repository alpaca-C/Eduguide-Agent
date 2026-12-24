# Text Chunker — split documents into overlapping chunks for embedding

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field

from .elements import FormulaElement, ImageElement, TableElement
from .parser import WHOLE_DOCUMENT_TITLE, Document

# Chinese numeral → digit mapping
_CN_NUM = {
    '零': 0, '〇': 0, '一': 1, '二': 2, '三': 3, '四': 4,
    '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10,
}


def _parse_cn_number(s: str) -> int:
    """Parse Chinese numeral string to int. '十二' -> 12, '一百二十三' -> 123."""
    s = s.strip()
    if s.isdigit():
        return int(s)
    # Simple case: just digits 0-10 or "十二" = 12
    result = 0
    if '百' in s:
        parts = s.split('百')
        result += _CN_NUM.get(parts[0], 0) * 100
        s = parts[1] if len(parts) > 1 else ''
    if '十' in s:
        parts = s.split('十')
        if parts[0]:
            result += _CN_NUM.get(parts[0], 0) * 10
        else:
            result += 10
        s = parts[1] if len(parts) > 1 else ''
    if s:
        result += _CN_NUM.get(s, 0)
    return result


def _chapter_slug(chapter_title: str) -> str:
    """Extract chapter number from title to make chunk_ids unique per chapter.

    '第1章 绪论' -> 'Ch1'
    '第6章 关系数据理论' -> 'Ch6'
    '第十二章 数学物理方程' -> 'Ch12'
    '8.1 LA 词法分析' -> 'Ch8001'   (chapter 8, unit 1)
    '8.14语言资源和评估' -> 'Ch8014'
    '1 绪论' -> 'Ch1'
    '绪论' / '附录A' -> 'Ch<hash>'   (stable per title)
    '全文' -> ''                    (whole-document import)
    '' -> ''
    """
    if not chapter_title:
        return ''
    m = re.match(r'第\s*([零〇一二三四五六七八九十百千\d]+)\s*[章童篇]', chapter_title)
    if not m:
        m = re.match(r'Chapter\s+(\d+)', chapter_title, re.IGNORECASE)
    if m:
        try:
            num = _parse_cn_number(m.group(1))
            return f'_Ch{num}'
        except (ValueError, KeyError):
            pass
    # Section-numbered titles ("8.1 ...", "8.13.HMD ..."). Encode the whole
    # path as a sortable integer so each unit gets its own slug: 8.1 → 8001.
    # Without this every unit of such a document gets slug '' — chunk ids then
    # collide across chapters, ``chunk_position`` reads every chunk as
    # chapter 1, and the front-matter filter can drop most of the book.
    m = re.match(r'^\s*(\d{1,3}(?:\.\d{1,3})+)(?!\d)', chapter_title)
    if m:
        key = 0
        for part in m.group(1).split('.')[:3]:
            key = key * 1000 + int(part)
        return f'_Ch{key}'
    # Single-number titles: "1 绪论", "3. 方法".
    m = re.match(r'^\s*(\d{1,3})(?=[\s:：、.．]|$)', chapter_title)
    if m:
        return f'_Ch{int(m.group(1))}'
    # Any other title ("绪论", "附录A"): derive a stable id from the title so
    # chapters cannot share chunk ids, and keep it away from _Ch1 so the
    # front-matter filter only applies to real chapter 1 / whole-document
    # imports. Chapter order inside an extraction window is preserved because
    # all chunks of one chapter share this slug.
    if chapter_title == WHOLE_DOCUMENT_TITLE:
        return ''
    digest = hashlib.md5(chapter_title.encode("utf-8")).hexdigest()
    # Offset keeps hashed ids away from the small numbers used by real
    # chapters, so they can never be mistaken for chapter 1.
    return f'_Ch{int(digest[:8], 16) + 2_000_000_000}'


@dataclass
class TextChunk:
    """A chunk of text with positional metadata."""
    chunk_id: str
    text: str
    doc_filename: str
    chunk_index: int
    chapter_title: str = ""    # 所属章节标题
    element_type: str = "text"  # "text" | "image" | "table" | "formula"
    metadata: dict = field(default_factory=dict)


def _page_meta_for_range(
    page_spans: list[dict], start: int, end: int,
) -> dict:
    """Attach page locators to a text chunk from its source character range.

    Scanned PDFs keep one rendered image per page. The chunk needs the page
    number and image path(s) so the QA layer can send the right page to a
    vision model when the question is about a figure/table/formula.
    """
    if not page_spans:
        return {}
    hits = [
        span for span in page_spans
        if int(span.get("end", 0)) > start and int(span.get("start", 0)) < end
    ]
    if not hits:
        return {}

    page_images = [
        {"page": int(span.get("page", 0)), "path": span.get("image_path", "")}
        for span in hits
        if span.get("image_path")
    ]
    meta = {
        "page_start": int(hits[0].get("page", 0)),
        "page_end": int(hits[-1].get("page", 0)),
    }
    if page_images:
        meta["page_image_path"] = page_images[0]["path"]
        # Chroma metadata is flat: serialize the list rather than dropping it.
        meta["page_image_paths"] = json.dumps(page_images, ensure_ascii=False)
    return meta


def chunk_document(
    doc: Document,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    chapter_title: str = "",
) -> list[TextChunk]:
    """Split a document into overlapping text chunks + element chunks.

    Keep a single paragraph intact up to 120% of chunk_size. Longer ones
    split at sentence or line boundaries with overlap. Text offsets are
    half-open character ranges in doc.content, relative to this import.
    Multi-modal elements (images, tables, formulas) each become a single
    chunk with appropriate ``element_type`` tag.
    """
    chunks: list[TextChunk] = []
    text = doc.content

    page_spans = doc.metadata.get("page_spans") or []
    for start, end in _text_ranges(text, chunk_size, chunk_overlap):
        meta = _page_meta_for_range(page_spans, start, end)
        meta.update(char_start=start, char_end=end)
        chunks.append(TextChunk(
            chunk_id="", text=text[start:end], doc_filename=doc.filename,
            chunk_index=len(chunks), chapter_title=chapter_title, metadata=meta,
        ))

    # One chunk per non-text element.
    for el_idx, el in enumerate(doc.elements):
        if isinstance(el, ImageElement):
            caption = el.caption or f"图片 (第{el.metadata.get('page', '?')}页)"
            chunks.append(TextChunk(
                chunk_id="", text=f"[图片] {caption}",
                doc_filename=doc.filename, chapter_title=chapter_title,
                chunk_index=len(chunks),
                element_type="image",
                metadata={
                    "image_path": el.image_path,
                    "page": el.metadata.get("page", 0),
                    "caption": el.caption,
                    "paragraph_index": el.metadata.get("paragraph_index"),
                },
            ))
        elif isinstance(el, TableElement):
            caption = el.caption or ""
            table_text = f"[表格] {caption}\n{el.markdown}" if caption else f"[表格]\n{el.markdown}"
            chunks.append(TextChunk(
                chunk_id="", text=table_text,
                doc_filename=doc.filename, chapter_title=chapter_title,
                chunk_index=len(chunks),
                element_type="table",
                metadata={
                    "caption": caption,
                    "page": el.metadata.get("page", 0),
                    "rows": el.metadata.get("rows"),
                    "cols": el.metadata.get("cols"),
                    "table_index": el.metadata.get("table_index"),
                    "paragraph_index": el.metadata.get("paragraph_index"),
                    "offset": el.metadata.get("offset"),
                },
            ))
        elif isinstance(el, FormulaElement):
            prefix = "$$" if el.display else "$"
            chunks.append(TextChunk(
                chunk_id="", text=f"{prefix}{el.latex}{prefix}",
                doc_filename=doc.filename, chapter_title=chapter_title,
                chunk_index=len(chunks),
                element_type="formula",
                metadata={
                    "display": el.display,
                    "page": el.metadata.get("page", 0),
                    "paragraph_index": el.metadata.get("paragraph_index"),
                    "offset": el.metadata.get("offset"),
                },
            ))

    # ── Reindex all chunks ──
    slug = _chapter_slug(chapter_title)
    for i, ch in enumerate(chunks):
        ch.chunk_index = i
        ch.chunk_id = f"{doc.filename}{slug}_{i}"

    return chunks


# Preserve source offsets, including the original whitespace inside each chunk.
_SENTENCE_END = re.compile(r"""(?:[。！？!?]|(?<!\d)\.|\.(?!\d))["'”’」』）)]*""")


def _split_long_paragraph(
    text: str, start: int, end: int, size: int, overlap: int,
) -> Iterator[tuple[int, int]]:
    """Prefer sentence and line boundaries, then split even an unbroken token."""
    # A small caller-supplied size can be below the default overlap.
    overlap = overlap if 0 < overlap < size else 0
    min_length = max(1, size // 2)
    while end - start > size:
        limit = start + size
        # Avoid tiny chunks from a stray full stop near the start of a window.
        minimum = start + min_length
        cut = 0
        for match in _SENTENCE_END.finditer(text, minimum - 1, limit):
            cut = match.end()
        if not cut:
            cut = text.rfind("\n", minimum, limit)
            if cut < 0:
                cut = text.rfind(" ", minimum, limit)
            if cut < 0:
                cut = limit
        stop = cut
        while stop > start and text[stop - 1].isspace():
            stop -= 1
        if stop > start:
            yield start, stop
        # Include new content even if the overlap ends in punctuation or
        # is followed by whitespace longer than the next window.
        next_char = cut
        while next_char < end and text[next_char].isspace():
            next_char += 1
        start = max(cut - overlap, next_char - min_length + 1)
        while start < end and text[start].isspace():
            start += 1
    if start < end:
        yield start, end


def _text_ranges(text: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Pack complete paragraphs together. Overlap only within a long paragraph."""
    if size <= 0:
        raise ValueError("chunk_size must be positive")
    pending = None
    cursor = 0
    for piece in re.split(r"(\n\s*\n)", text):
        start = cursor + len(piece) - len(piece.lstrip())
        stop = cursor + len(piece.rstrip())
        cursor += len(piece)
        if start >= stop:
            continue
        if pending is not None:
            if stop - pending[0] <= size:
                pending = (pending[0], stop)
                continue
            yield pending
            pending = None
        # Keep the existing 20% tolerance for a single intact paragraph.
        if stop - start > size * 1.2:
            yield from _split_long_paragraph(text, start, stop, size, overlap)
        else:
            pending = (start, stop)
    if pending is not None:
        yield pending
