# Session attachment loading → context block for the QA prompt.
#
# Attachments uploaded from the chat composer stay session-scoped. The
# retrieval side is a small, local index: PDFs are chunked per page (one
# slide per page for PPT exports), other documents per paragraph. Each turn
# ranks those chunks against the current question plus the previous user
# question(s), so a follow-up can still find the page it refers to.
#
# Visual questions reuse the existing page-image reader: candidate pages are
# rendered to PNG and sent to the same vision model used by the textbook
# retrieval path. Nothing here is written to ChromaDB, the knowledge graph or
# episodic memory; deleting the session removes chunks and rendered pages.

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from pathlib import Path

logger = logging.getLogger(__name__)

DEFAULT_CONTEXT_CHARS = 8000
DEFAULT_CHUNK_CHARS = 800
DEFAULT_TOP_K = 6
DEFAULT_VISUAL_MAX_PAGES = 3
DEFAULT_VISUAL_CHARS = 1500
VISUAL_DPI = 150


def _as_dict(att) -> dict:
    """Accept Attachment dataclass or plain dict."""
    if isinstance(att, dict):
        return att
    return att.to_dict(include_text=True)


def _get(att: dict, key: str, default=""):
    return att.get(key, default)


# ── Document text extraction ────────────────────────────────────────────

def extract_document_text(path: str | Path) -> tuple[str, str]:
    """Extract plain text from a session attachment.

    Returns ``(text, status)`` where status is one of
    ``ok | empty | scanned_pdf | error``.
    """
    chunks, status = extract_document_chunks(path)
    text = "\n\n".join(c["text"] for c in chunks if c["text"].strip())
    return text.strip(), status


def extract_document_chunks(
    path: str | Path,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
) -> tuple[list[dict], str]:
    """Extract page/paragraph chunks plus an attachment status.

    Chunk dicts have ``idx, page, heading, text, has_image``. PDF pages with
    no text but with an image still yield an empty chunk so a visual question
    can target that page.
    """
    path = Path(path)
    if not path.is_file():
        return [], "error"
    suffix = path.suffix.lower()
    try:
        if suffix in (".txt", ".md"):
            text = path.read_text(encoding="utf-8", errors="replace")
            chunks = _chunks_from_text(text, chunk_chars)
        elif suffix == ".docx":
            chunks = _chunks_from_text(_docx_text(path), chunk_chars)
        elif suffix == ".pptx":
            return _pptx_chunks(path, chunk_chars)
        elif suffix == ".pdf":
            return _pdf_chunks(path, chunk_chars)
        else:
            return [], "error"
    except Exception as e:
        logger.warning("[ATTACHMENT] extract failed for %s: %s", path.name, e)
        return [], "error"

    if any(c["text"].strip() for c in chunks):
        return chunks, "ok"
    return [], "empty"


def _docx_text(path: Path) -> str:
    """Paragraphs + tables, without the image extraction done by import."""
    try:
        from docx import Document as DocxDocument
    except ImportError:
        return ""
    doc = DocxDocument(str(path))
    parts: list[str] = []
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if text:
            parts.append(text)
    for table in doc.tables:
        rows = []
        for row in table.rows:
            cells = [(cell.text or "").strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append("[表格]\n" + "\n".join(rows))
    return "\n\n".join(parts)


def _pptx_chunks(path: Path, chunk_chars: int) -> tuple[list[dict], str]:
    """Per-slide chunks so "第 N 页" can address one slide.

    Images are not rendered for chat attachments (visual reads stay PDF-only);
    ``has_image`` only records that the slide contains a picture.
    """
    try:
        from pptx import Presentation
    except ImportError:
        return [], "error"
    from .parser import _iter_pptx_shapes, _pptx_table_markdown

    chunks: list[dict] = []
    has_text = False
    try:
        prs = Presentation(str(path))
        for slide_no, slide in enumerate(prs.slides, start=1):
            parts: list[str] = []
            has_image = False
            for shape in _iter_pptx_shapes(slide.shapes):
                if getattr(shape, "has_table", False):
                    try:
                        markdown, _, _ = _pptx_table_markdown(shape.table)
                    except Exception:
                        markdown = ""
                    if markdown:
                        parts.append("[表格]\n" + markdown)
                    continue
                if getattr(shape, "has_text_frame", False):
                    text = (shape.text_frame.text or "").strip()
                    if text:
                        parts.append(text)
                        continue
                try:
                    if shape.image.blob:
                        has_image = True
                except Exception:
                    pass
            try:
                if slide.has_notes_slide:
                    note = (slide.notes_slide.notes_text_frame.text or "").strip()
                    if note:
                        parts.append("[备注] " + note)
            except Exception:
                pass

            text = "\n".join(parts)
            if not text:
                continue
            has_text = True
            for sub in _split_text(text, chunk_chars):
                chunks.append({
                    "idx": len(chunks),
                    "page": slide_no,
                    "heading": _first_line(sub),
                    "text": sub,
                    "has_image": has_image,
                })
    except Exception as e:
        logger.warning("[ATTACHMENT] pptx extract failed for %s: %s", path.name, e)
        return [], "error"

    if has_text:
        return chunks, "ok"
    return [], "empty"


def _pdf_chunks(path: Path, chunk_chars: int) -> tuple[list[dict], str]:
    """Per-page chunks; page numbers make PPT slides addressable."""
    try:
        import fitz
    except ImportError:
        return [], "error"

    chunks: list[dict] = []
    has_text = False
    try:
        with fitz.open(str(path)) as doc:
            for pno in range(1, doc.page_count + 1):
                page = doc[pno - 1]
                text = (page.get_text("text") or "").strip()
                try:
                    has_image = bool(page.get_images(full=True))
                except Exception:
                    has_image = False
                if text:
                    has_text = True
                    for sub in _split_text(text, chunk_chars):
                        chunks.append({
                            "idx": len(chunks),
                            "page": pno,
                            "heading": _first_line(sub),
                            "text": sub,
                            "has_image": has_image,
                        })
                elif has_image:
                    # Keep the page addressable for on-demand visual reads.
                    chunks.append({
                        "idx": len(chunks),
                        "page": pno,
                        "heading": "",
                        "text": "",
                        "has_image": True,
                    })
    except Exception as e:
        logger.warning("[ATTACHMENT] PDF extract failed for %s: %s", path.name, e)
        return [], "error"

    return chunks, ("ok" if has_text else "scanned_pdf")


def _chunks_from_text(text: str, chunk_chars: int) -> list[dict]:
    text = (text or "").strip()
    if not text:
        return []
    chunks = []
    for segment in _split_text(text, chunk_chars):
        chunks.append({
            "idx": len(chunks),
            "page": 0,
            "heading": _first_line(segment),
            "text": segment,
            "has_image": False,
        })
    return chunks


def _split_text(text: str, chunk_chars: int) -> list[str]:
    """Split by paragraphs, then hard-split any oversized paragraph."""
    out: list[str] = []
    for segment in _segments(text, chunk_chars):
        if len(segment) <= chunk_chars:
            out.append(segment)
        else:
            out.extend(
                segment[i:i + chunk_chars]
                for i in range(0, len(segment), chunk_chars)
            )
    return [s.strip() for s in out if s.strip()]


def _first_line(text: str) -> str:
    for line in (text or "").splitlines():
        line = line.strip()
        if line:
            return line[:80]
    return ""


# ── Tokenization and ranking ────────────────────────────────────────────

def _tokenize(text: str) -> list[str]:
    try:
        import jieba

        words = [w.strip().lower() for w in jieba.cut(text or "")]
    except Exception:
        words = re.findall(r"[A-Za-z0-9_]+|[一-鿿]{2,}", (text or "").lower())
    return [w for w in words if len(w) >= 2 and not w.isnumeric()]


def _query_weights(question: str, history_questions: list[str] | None) -> Counter:
    """Current question dominates; the previous user question(s) only help
    resolve follow-ups such as "这里面的示例"."""
    weights: Counter = Counter()
    for term in _tokenize(question):
        weights[term] += 1.0
    for prev in (history_questions or [])[-2:]:
        for term in _tokenize(prev):
            weights[term] += 0.5
    return weights


def _bm25_scores(chunks: list[dict], query_weights: Counter) -> list[float]:
    """A small in-session BM25. No embedding, no cross-session store."""
    token_lists = [_tokenize(c.get("text", "")) for c in chunks]
    text_indices = [i for i, tokens in enumerate(token_lists) if tokens]
    scores = [0.0] * len(chunks)
    if not text_indices or not query_weights:
        return scores

    n = len(text_indices)
    avgdl = sum(len(token_lists[i]) for i in text_indices) / n
    df: Counter = Counter()
    for i in text_indices:
        for term in set(token_lists[i]):
            df[term] += 1
    idf = {
        term: math.log(1 + (n - count + 0.5) / (count + 0.5))
        for term, count in df.items()
    }

    k1, b = 1.5, 0.75
    for i in text_indices:
        tokens = token_lists[i]
        dl = len(tokens) or 1
        tf = Counter(tokens)
        heading_tokens = set(_tokenize(chunks[i].get("heading", "")))
        score = 0.0
        for term, weight in query_weights.items():
            freq = tf.get(term, 0)
            if freq:
                denom = freq + k1 * (1 - b + b * dl / avgdl)
                score += weight * idf.get(term, 0.0) * freq * (k1 + 1) / denom
            if term in heading_tokens:
                score += 0.5 * weight * idf.get(term, 0.0)
        scores[i] = score
    return scores


def _ranked_indices(scores: list[float]) -> list[int]:
    return sorted(
        (i for i, score in enumerate(scores) if score > 0),
        key=lambda i: (-scores[i], i),
    )


def _evenly_spaced_indices(n: int, count: int) -> list[int]:
    if n <= 0:
        return []
    if n <= count:
        return list(range(n))
    count = max(1, count)
    if count == 1:
        return [0]
    return sorted({round(i * (n - 1) / (count - 1)) for i in range(count)})


def _select_chunks(
    chunks: list[dict],
    scores: list[float],
    top_k: int,
    budget_chars: int,
) -> list[dict]:
    """Pick chunks for this turn, in document order."""
    text_indices = [i for i, c in enumerate(chunks) if (c.get("text") or "").strip()]
    if not text_indices:
        return []

    total = sum(len(chunks[i]["text"]) for i in text_indices)
    if total <= budget_chars:
        return [chunks[i] for i in text_indices]

    ranked = _ranked_indices(scores)
    if ranked:
        selected = set(ranked[:top_k])
        # Neighbour pages are often needed to make sense of a table/figure.
        for i in list(selected):
            for neighbour in (i - 1, i + 1):
                if (
                    0 <= neighbour < len(chunks)
                    and neighbour in text_indices
                    and len(selected) < top_k + 3
                ):
                    selected.add(neighbour)
        ordered = sorted(selected)
    else:
        ordered = _evenly_spaced_indices(len(text_indices), top_k)
        ordered = [text_indices[i] for i in ordered]

    picked: list[dict] = []
    used = 0
    for i in ordered:
        text = chunks[i].get("text", "").strip()
        if not text:
            continue
        remaining = budget_chars - used
        if remaining <= 0 and picked:
            break
        if len(text) > remaining:
            if picked:
                continue
            text = text[:max(0, remaining)]
        if not text:
            continue
        item = dict(chunks[i])
        item["text"] = text
        picked.append(item)
        used += len(text)
        if used >= budget_chars:
            break

    if not picked:
        # Extremely small budget: always return something rather than nothing.
        first = dict(chunks[text_indices[0]])
        first["text"] = first["text"][:max(1, budget_chars)]
        picked.append(first)
    return picked


def _format_excerpt(chunks: list[dict]) -> str:
    parts = []
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        page = int(chunk.get("page") or 0)
        heading = (chunk.get("heading") or "").strip()
        label = f"[第 {page} 页]" if page else f"[片段 {int(chunk.get('idx', 0)) + 1}]"
        if heading and not text.startswith(heading):
            label += f" {heading}"
        parts.append(f"{label}\n{text}")
    return "\n\n".join(parts)


# ── Legacy excerpt helper (kept for callers/tests) ──────────────────────

def _segments(text: str, segment_chars: int = DEFAULT_CHUNK_CHARS) -> list[str]:
    """Group paragraphs into segments close to segment_chars."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
    if not paras:
        return []
    out: list[str] = []
    current = ""
    for para in paras:
        if current and len(current) + len(para) + 2 > segment_chars:
            out.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}".strip() if current else para
    if current:
        out.append(current)
    return out


def select_relevant_excerpts(
    text: str,
    question: str,
    budget_chars: int,
    segment_chars: int = DEFAULT_CHUNK_CHARS,
) -> str:
    """Return question-relevant segments, falling back to even coverage.

    Kept for callers that already have a flat text blob. The chat path uses
    page-level chunks instead, so it can cite page numbers and drop empty
    pages into the visual path.
    """
    text = (text or "").strip()
    if not text:
        return ""
    if len(text) <= budget_chars:
        return text

    segments = _segments(text, segment_chars)
    if not segments:
        return text[:budget_chars]

    query_terms = set(_tokenize(question))
    scores = [
        sum(1 for term in _tokenize(segment) if term in query_terms)
        if query_terms else 0
        for segment in segments
    ]

    if not any(scores):
        # No lexical overlap: spread the budget over the whole document
        # instead of sending only the head (the old behaviour).
        picked = _evenly_spaced_indices(len(segments), max(1, budget_chars // segment_chars))
        parts, used = [], 0
        for idx in picked:
            segment = segments[idx]
            if used + len(segment) > budget_chars and parts:
                continue
            parts.append(segment)
            used += len(segment)
            if used >= budget_chars:
                break
        return "\n\n".join(parts)[:budget_chars] + "\n...（未命中关键词，已均匀选取全文片段）"

    ranked = sorted(range(len(segments)), key=lambda i: (-scores[i], i))
    picked, used = [], 0
    for idx in ranked:
        segment = segments[idx]
        if used + len(segment) > budget_chars and picked:
            continue
        picked.append(idx)
        used += len(segment)
        if used >= budget_chars:
            break

    picked.sort()
    result = "\n\n".join(segments[i] for i in picked)
    if len(result) > budget_chars:
        result = result[:budget_chars] + "\n...（已截断）"
    elif len(picked) < len(segments):
        result += "\n...（附件较长，仅显示与问题相关的片段）"
    return result


# ── Chunk loading / caching ─────────────────────────────────────────────

def _load_chunks(att: dict, store, chunk_chars: int) -> tuple[list[dict], str]:
    """Load cached page chunks, extracting and caching them on first use."""
    att_id = _get(att, "id") or ""
    owner_id = _get(att, "owner_id") or ""
    path = _get(att, "path") or ""
    cached: list = []
    if store is not None and att_id:
        getter = getattr(store, "get_chunks", None)
        if callable(getter):
            try:
                cached = getter(owner_id, att_id)
            except Exception as e:
                logger.warning("[ATTACHMENT] chunk cache read failed: %s", e)
            if not isinstance(cached, list):
                cached = []

    if cached:
        chunks = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in cached
        ]
        status = _get(att, "status") or "ok"
        if status in ("pending", ""):
            status = "ok" if any(c.get("text", "").strip() for c in chunks) else "empty"
        return chunks, status

    cached_text = _get(att, "text") or ""
    status = _get(att, "status") or "pending"
    if cached_text and not path.lower().endswith(".pdf"):
        chunks = _chunks_from_text(cached_text, chunk_chars)
        status = status if status not in ("pending", "") else "ok"
    else:
        # Re-extract PDFs even when a legacy text cache exists: page numbers
        # are required for both citations and visual page selection.
        chunks, status = extract_document_chunks(path, chunk_chars)

    if store is not None and att_id:
        try:
            if callable(getattr(store, "replace_chunks", None)):
                store.replace_chunks(
                    owner_id, att_id, _get(att, "session_id"), chunks,
                )
            if callable(getattr(store, "update_text", None)):
                text = "\n\n".join(c["text"] for c in chunks if c["text"].strip())
                store.update_text(owner_id, att_id, text, status)
        except Exception as e:
            logger.warning("[ATTACHMENT] chunk cache write failed: %s", e)
    return chunks, status


# ── Visual evidence (reuses the textbook page-image reader) ─────────────

def _visual_pages(
    chunks: list[dict],
    scores: list[float],
    top_k: int,
    max_pages: int,
) -> list[int]:
    """Candidate PDF pages for a visual question, best page first."""
    candidates: list[tuple[int, int, float]] = []
    ranked = _ranked_indices(scores)
    if ranked:
        for i in ranked[:top_k]:
            chunk = chunks[i]
            page = int(chunk.get("page") or 0)
            if page:
                candidates.append(
                    (page, int(bool(chunk.get("has_image"))), scores[i])
                )
    if not candidates:
        # No lexical hit: image-bearing pages are still worth looking at.
        for chunk in chunks:
            page = int(chunk.get("page") or 0)
            if page and chunk.get("has_image"):
                candidates.append((page, 1, 0.0))

    seen: set[int] = set()
    picked: list[int] = []
    for page, _has_image, _score in sorted(
        candidates, key=lambda x: (-x[1], -x[2], x[0]),
    ):
        if page in seen:
            continue
        seen.add(page)
        picked.append(page)
        if len(picked) >= max_pages:
            break
    return picked


def _render_pdf_pages(
    path: str,
    name: str,
    pages: list[int],
    prefix: str,
) -> list[dict]:
    """Render selected PDF pages into the session's upload directory."""
    try:
        import fitz
    except ImportError:
        return []

    out_dir = Path(path).parent / "pages"
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning("[ATTACHMENT] cannot create page dir: %s", e)
        return []

    citations: list[dict] = []
    try:
        with fitz.open(str(path)) as doc:
            for page_no in pages:
                if page_no < 1 or page_no > doc.page_count:
                    continue
                out = out_dir / f"{prefix}-p{page_no}.png"
                try:
                    if not out.is_file() or out.stat().st_size == 0:
                        page = doc[page_no - 1]
                        matrix = fitz.Matrix(VISUAL_DPI / 72, VISUAL_DPI / 72)
                        pix = page.get_pixmap(matrix=matrix, alpha=False)
                        pix.save(str(out))
                    citations.append({
                        "path": str(out),
                        "page": page_no,
                        "doc_filename": name,
                    })
                except Exception as e:
                    logger.warning(
                        "[ATTACHMENT] render page %d of %s failed: %s",
                        page_no, name, e,
                    )
    except Exception as e:
        logger.warning("[ATTACHMENT] open PDF for rendering failed: %s", e)
    return citations


async def _read_visual_evidence(
    question: str,
    visual_specs: list[tuple[dict, list[int]]],
    max_pages: int,
) -> str:
    citations: list[dict] = []
    seen: set[str] = set()
    for att, pages in visual_specs:
        if len(citations) >= max_pages:
            break
        path = _get(att, "path") or ""
        name = _get(att, "filename") or Path(path).name
        prefix = _get(att, "id") or Path(path).stem
        for citation in _render_pdf_pages(path, name, pages, prefix):
            if citation["path"] in seen:
                continue
            seen.add(citation["path"])
            citations.append(citation)
            if len(citations) >= max_pages:
                break
    if not citations:
        return ""
    try:
        from ..tools.visual_read import visual_read

        result = await visual_read(
            question, citations, max_images=max_pages,
        )
        return (getattr(result, "content", "") or "").strip()
    except Exception as e:
        logger.warning("[ATTACHMENT] visual read failed: %s", e)
        return ""


# ── Public builder ──────────────────────────────────────────────────────

async def build_attachment_context(
    question: str,
    attachments: list,
    config=None,
    store=None,
    max_chars: int | None = None,
    history_questions: list[str] | None = None,
    want_visual: bool = False,
) -> str:
    """Build the session-attachment evidence block for one QA request.

    ``store`` (WorkingAttachmentStore) is optional; when supplied, page
    chunks are cached so a PDF is parsed once. ``history_questions`` lets a
    pronoun-style follow-up ("这里面的示例") still match the slide the
    student means. ``want_visual`` renders the best-matching PDF pages and
    asks the existing vision model for figure/table evidence.
    """
    items = [_as_dict(a) for a in (attachments or [])]
    if not items:
        return ""

    max_chars = int(
        max_chars
        or getattr(config, "chat_attachment_context_chars", DEFAULT_CONTEXT_CHARS)
    )
    chunk_chars = int(
        getattr(config, "chat_attachment_chunk_chars", DEFAULT_CHUNK_CHARS)
    )
    top_k = int(getattr(config, "chat_attachment_top_k", DEFAULT_TOP_K))
    visual_max = int(
        getattr(config, "chat_attachment_visual_max_pages", DEFAULT_VISUAL_MAX_PAGES)
    )
    query_weights = _query_weights(question, history_questions)

    documents = [a for a in items if _get(a, "kind") == "document"]
    images = [a for a in items if _get(a, "kind") == "image"]

    text_parts: list[str] = []
    visual_specs: list[tuple[dict, list[int]]] = []
    remaining = max_chars
    per_doc = max(1200, max_chars // max(1, len(documents))) if documents else 0

    for att in documents:
        chunks, status = _load_chunks(att, store, chunk_chars)
        name = _get(att, "filename") or "附件"
        path = _get(att, "path") or ""

        if status == "scanned_pdf" or (
            path.lower().endswith(".pdf")
            and not any(c.get("text", "").strip() for c in chunks)
        ):
            text_parts.append(
                f"### 附件：{name}\n"
                "（该 PDF 没有可读取的文字层，答疑区不做整份 OCR。"
                "如需按扫描版处理，请在「文件管理」模块上传并导入。）"
            )
            continue
        if not chunks or not any(c.get("text", "").strip() for c in chunks):
            text_parts.append(f"### 附件：{name}\n（无法从该文件中提取文本内容）")
            continue

        scores = _bm25_scores(chunks, query_weights)
        budget = min(per_doc, max(1200, remaining))
        selected = _select_chunks(chunks, scores, top_k, budget)
        excerpt = _format_excerpt(selected)
        if excerpt:
            text_parts.append(f"### 附件：{name}（文档）\n{excerpt}")
            remaining -= min(len(excerpt), budget)

        if want_visual and path.lower().endswith(".pdf"):
            pages = _visual_pages(chunks, scores, top_k, visual_max)
            if pages:
                visual_specs.append((att, pages))

    visual_text = ""
    if want_visual and visual_specs:
        visual_text = await _read_visual_evidence(
            question, visual_specs, visual_max,
        )

    if images:
        image_paths = [_get(a, "path") for a in images if _get(a, "path")]
        image_text = ""
        if image_paths:
            try:
                from ..tools.visual_read import describe_attached_images

                image_text, _ = await describe_attached_images(question, image_paths)
            except Exception as e:
                logger.warning("[ATTACHMENT] image read failed: %s", e)
        names = "、".join(_get(a, "filename") or "图片" for a in images)
        if image_text:
            text_parts.append(f"### 附件图片：{names}\n{image_text}")
        else:
            text_parts.append(
                f"### 附件图片：{names}\n（图片已上传，但视觉模型暂时无法读取）"
            )

    if not text_parts and not visual_text:
        return ""

    body = "\n\n".join(text_parts)
    if len(body) > max_chars:
        body = body[:max_chars] + "\n...（附件上下文已截断）"
    if visual_text:
        body += "\n\n### 附件页面视觉证据\n" + visual_text[:DEFAULT_VISUAL_CHARS]
    elif want_visual and visual_specs:
        body += "\n\n### 附件页面视觉证据\n（相关页已定位，但视觉模型未能提取到有用信息）"

    block = (
        "=== 本次会话附件资料（仅当前会话有效，禁止写入跨会话记忆） ===\n"
        + body
    )
    cap = max_chars + DEFAULT_VISUAL_CHARS + 600
    if len(block) > cap:
        block = block[:cap] + "\n...（附件上下文已截断）"
    return block
