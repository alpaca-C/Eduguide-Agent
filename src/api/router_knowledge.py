"""Knowledge processing — SSE streaming: parse → chunk → index → extract KG."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time as _time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from src.agents.chapterizer import _normalize_title, _split_by_meta
from src.agents.extractor import extract_full_document
from src.auth.dependencies import get_current_user
from src.auth.store import User
from src.config import Configuration
from src.documents.chunker import chunk_document as chunk_doc_func
from src.documents.elements import FormulaElement, ImageElement, TableElement
from src.documents.parser import (
    WHOLE_DOCUMENT_TITLE,
    Document,
    parse_document,
    parse_document_full,
)
from src.knowledge.chapter_concepts import rebuild_doc_concept_chapters

from .deps import (  # noqa: F401 — UPLOAD_DIR/chapters_cache/uploaded_files are test patch targets
    UPLOAD_DIR,
    _load_chapters,
    chapter_cache_clear,
    chapter_cache_get,
    chapter_cache_items,
    chapter_cache_pop,
    chapters_cache,
    kg,
    safe_filename,
    tenant_key,
    upload_dir_for,
    uploaded_files,
    uploaded_path,
    vs,
)
from .schemas import ProcessRequest

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


def _norm_key(title: str) -> str:
    """Normalize a chapter title for matching across detection/parsing."""
    return re.sub(r"[\s：:、.。，,]+", "", title or "").lower()


def _build_segments(doc: Document, chapters: list[dict]) -> dict[str, str]:
    """Build normalized-title → text segments for one file.

    DOCX uses exact heading offsets from the parser. Other formats fall back
    to text-marker splitting (``_split_by_meta``).
    """
    segments: dict[str, str] = {}

    headings = doc.metadata.get("docx_headings") or []
    if headings:
        ordered = sorted(headings, key=lambda h: int(h.get("offset", 0)))
        for i, h in enumerate(ordered):
            start = max(0, int(h.get("offset", 0)))
            end = (
                int(ordered[i + 1].get("offset", len(doc.content)))
                if i + 1 < len(ordered) else len(doc.content)
            )
            text = doc.content[start:end].strip()
            title = _normalize_title(h.get("title", ""))
            if title and text:
                segments[_norm_key(title)] = text
                segments.setdefault(_norm_key(h.get("title", "")), text)
        if segments:
            return segments

    markers = [
        {"title": c.get("title", ""), "start_marker": c.get("start_marker") or c.get("title", "")}
        for c in chapters
    ]
    for ch in _split_by_meta(doc.content, markers):
        text = (ch.text or "").strip()
        # Skip placeholders emitted for headings whose body is not in the
        # parsed text (beyond the preview window / TOC-only chapter lists).
        if not text or any(
            tag in text
            for tag in ("正文在20页之后", "VLM检测，正文位置见页码", "PDF内置目录")
        ):
            continue
        segments[_norm_key(ch.title)] = text
        segments.setdefault(_norm_key(ch.start_marker), text)
    return segments


def _match_segment(segments: dict[str, str], title: str, marker: str = "") -> str | None:
    for key in (title, marker):
        k = _norm_key(key)
        if k and k in segments:
            return segments[k]
    return None


def _content_elements(doc: Document) -> list[ImageElement | TableElement | FormulaElement]:
    """Multi-modal elements extracted from this parse."""
    return [
        el for el in doc.elements
        if isinstance(el, (ImageElement, TableElement, FormulaElement))
    ]


def _elements_for_text(doc: Document, text: str) -> list[ImageElement | TableElement | FormulaElement]:
    """Elements whose offset falls inside a chapter segment."""
    if not text:
        return []
    start = doc.content.find(text)
    if start < 0:
        probe = text[:80].strip()
        start = doc.content.find(probe) if probe else -1
        if start < 0:
            return []
    end = start + len(text)
    # Segment text is stripped, so an equation/table paragraph just before
    # the next heading sits in the stripped separator ("\n\n"). Extend over
    # that whitespace or the element is assigned to the following chapter.
    while end < len(doc.content) and doc.content[end].isspace():
        end += 1
    out: list[ImageElement | TableElement | FormulaElement] = []
    for el in _content_elements(doc):
        offset = el.metadata.get("offset")
        if isinstance(offset, int) and start <= offset < end:
            out.append(el)
    return out


_PAGE_META_KEYS = ("page_spans", "page_images")


def _copy_page_metadata(doc: Document) -> dict:
    """Carry scanned-page provenance through a Document rebuild."""
    return {
        key: doc.metadata[key]
        for key in _PAGE_META_KEYS
        if doc.metadata.get(key)
    }


def _shift_page_metadata(meta: dict, offset: int) -> dict:
    """Shift page spans by a prepended header so chunk offsets stay valid."""
    out = {key: meta[key] for key in _PAGE_META_KEYS if meta.get(key)}
    if offset and out.get("page_spans"):
        out["page_spans"] = [
            {
                **span,
                "start": int(span.get("start", 0)) + offset,
                "end": int(span.get("end", 0)) + offset,
            }
            for span in out["page_spans"]
        ]
    return out


def _page_metadata_for_text(doc: Document, text: str) -> dict:
    """Slice page spans/images down to a chapter segment."""
    if not text:
        return {}
    start = doc.content.find(text)
    if start < 0:
        probe = text[:80].strip()
        start = doc.content.find(probe) if probe else -1
        if start < 0:
            return {}
    end = start + len(text)
    while end < len(doc.content) and doc.content[end].isspace():
        end += 1

    spans = []
    pages: set[int] = set()
    for span in doc.metadata.get("page_spans") or []:
        span_start = int(span.get("start", 0))
        span_end = int(span.get("end", 0))
        if span_end <= start or span_start >= end:
            continue
        clipped = {
            **span,
            "start": max(span_start, start) - start,
            "end": min(span_end, end) - start,
        }
        spans.append(clipped)
        pages.add(int(span.get("page", 0)))

    out: dict = {}
    if spans:
        out["page_spans"] = spans
    images = [
        image for image in (doc.metadata.get("page_images") or [])
        if int(image.get("page", 0)) in pages
    ]
    if images:
        out["page_images"] = images
    return out


def _build_file_plan(doc: Document, chapters: list[dict]) -> tuple[dict[str, str], list[dict]]:
    """Return (segments, unlocatable chapters) for a file."""
    segments = _build_segments(doc, chapters)
    missing = [
        c for c in chapters
        if _match_segment(segments, c.get("title", ""), c.get("start_marker", "")) is None
    ]
    return segments, missing


def _resolve_chapter_meta(
    ci: dict, fname: str, owner_id: str = "",
) -> tuple[int, int, int, str]:
    """Resolve (start_page, end_page, toc_offset, split_mode) for a chapter.

    Looks at the in-memory detection cache first, then the persisted chapter
    DB (survives server restarts).
    """
    info = chapter_cache_get(owner_id, ci.get("label", ""))
    sp = int(info.get("start_page", 0) or 0)
    ep = int(info.get("end_page", 0) or 0)
    offset = int(info.get("toc_offset", 0) or 0)
    mode = info.get("split_mode", "") or ""
    if sp <= 0 or ep <= 0:
        for saved in _load_chapters(fname, owner_id=owner_id):
            if saved.get("title") == ci.get("title"):
                sp = int(saved.get("start_page", 0) or 0)
                ep = int(saved.get("end_page", 0) or 0)
                offset = offset or int(saved.get("toc_offset", 0) or 0)
                mode = mode or (saved.get("split_mode", "") or "")
                break
    return sp, ep, offset, mode


@router.post("/process")
async def process_knowledge(
    req: ProcessRequest,
    user: User = Depends(get_current_user),
):
    """Process selected chapters with SSE progress streaming."""
    if not req.filepaths:
        raise HTTPException(400, "No files provided")

    owner_id = tenant_key(user.id)

    async def event_stream():
        _total_t0 = _time.time()
        _phase_t0 = _total_t0
        session_id = str(uuid.uuid4())[:12]

        def _sse(data: dict) -> str:
            return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

        yield _sse({"type": "status", "text": "正在解析文档...", "session_id": session_id})
        await asyncio.sleep(0.1)

        # ── Step 0: Group chapters by source file ──
        # Label format: "[filename] chapter_title" — parse filename from label.
        import re as _re
        file_chapters: dict[str, list[dict]] = {}
        for label in (req.selected_chapters or []):
            # Parse filename from label: "[电磁学 梁灿彬.pdf] 第一章 xxx"
            _m = _re.match(r'\[(.+?)\]\s+(.+)', label)
            _fname = safe_filename(_m.group(1)) if _m else ""
            _ctitle = _m.group(2) if _m else label

            # Resolve full path: cache → this owner's upload dir
            info = chapter_cache_get(user.id, label)
            fp = info.get("full_path", "")
            if not fp and _fname:
                fp = uploaded_path(user.id, _fname)
            if not fp and _fname:
                _candidate = upload_dir_for(user.id, create=False) / _fname
                if _candidate.exists():
                    fp = str(_candidate)
            if not fp:
                logger.error("Cannot resolve file for label=%s fname=%s", label, _fname)
                yield _sse({"type": "error", "msg": f"找不到文件: {_fname}"})
                return

            if fp not in file_chapters:
                file_chapters[fp] = []
            # Prefer cache title, fall back to parsed title from label
            title = info.get("title", "") or _ctitle
            marker = info.get("start_marker", "") or title
            file_chapters[fp].append({
                "label": label,
                "title": title,
                "start_marker": marker,
            })

        # ── Step 1: Full parse + split ──
        documents: list[Document] = []
        chapter_map: dict[str, str] = {}
        processed_files: set[str] = set()
        processed_chapters: dict[str, list[str]] = {}  # fname → [chapter_titles]
        total_files = len(file_chapters)

        # Chapters with page ranges are parsed page-by-page. Everything else
        # (digital PDF without TOC, DOCX, TXT, MD) is split by structure /
        # text markers; if that fails too, the whole document is imported.
        _full_doc_cache: dict[str, Document] = {}
        _plan_cache: dict[str, tuple[dict[str, str], list[dict]]] = {}
        _whole_done: set[str] = set()
        _all_chapters: list[tuple[str, dict]] = [
            (fp, ci) for fp, cis in file_chapters.items() for ci in cis
        ]
        total_chapters = len(_all_chapters)

        # Does any selected chapter of this file carry a valid page range?
        # If so, a whole-document fallback would duplicate already-imported
        # chapters, so it is disabled for that file.
        _file_has_pages: dict[str, bool] = {}
        for _fp, _cis in file_chapters.items():
            _fname = Path(_fp).name
            _file_has_pages[_fp] = False
            for _c in _cis:
                _sp0, _ep0, _o0, _m0 = _resolve_chapter_meta(
                    _c, _fname, owner_id=user.id,
                )
                if _sp0 > 0 and _ep0 >= _sp0:
                    _file_has_pages[_fp] = True
                    break

        for idx, (full_path, ci) in enumerate(_all_chapters):
            fname = Path(full_path).name
            processed_files.add(fname)
            processed_chapters.setdefault(fname, []).append(ci.get("title", ""))
            yield _sse({
                "type": "progress",
                "stage": f"解析: {fname} / {ci.get('title', '')}",
                "pct": int((idx / max(total_chapters, 1)) * 25),
            })
            await asyncio.sleep(0.1)

            # Resolve page range + split mode for THIS chapter
            _page_range: tuple[int, int] | None = None
            _sp, _ep, _toc_offset, _split_mode = _resolve_chapter_meta(
                ci, fname, owner_id=user.id,
            )
            if _sp > 0 and _ep > 0 and _ep >= _sp:
                if _toc_offset:
                    _sp += _toc_offset
                    _ep += _toc_offset
                    logger.info(
                        "[API KNOWLEDGE] %s | toc_offset=%d applied -> "
                        "page_range=(%d, %d)", fname, _toc_offset, _sp, _ep,
                    )
                _page_range = (_sp, _ep)
                _split_mode = "pages"
            elif not _split_mode:
                _split_mode = (
                    "whole" if ci.get("title") == WHOLE_DOCUMENT_TITLE else "marker"
                )

            # ── Path A: page range — parse/OCR exactly these pages ──
            if _page_range:
                full_doc = await asyncio.to_thread(
                    parse_document, full_path, page_range=_page_range,
                )
                if full_doc.content.strip():
                    _header = f"《{fname}》{ci['title']}\n\n"
                    _meta = {"chapter_title": ci["title"]}
                    _meta.update(_shift_page_metadata(full_doc.metadata, len(_header)))
                    documents.append(Document(
                        filename=fname, content=_header + full_doc.content,
                        elements=_content_elements(full_doc),
                        metadata=_meta,
                    ))
                    chapter_map[ci["label"]] = ci["title"]
                    continue
                logger.warning(
                    "[API KNOWLEDGE] %s | page range %s produced no text; "
                    "falling back to whole-document import", fname, _page_range,
                )

            # ── Path B/C: no usable pages — structure or whole document ──
            if full_path not in _full_doc_cache:
                yield _sse({
                    "type": "progress",
                    "stage": f"整本解析: {fname}",
                    "pct": int((idx / max(total_chapters, 1)) * 25),
                })
                _full_doc_cache[full_path] = await asyncio.to_thread(
                    parse_document_full, full_path,
                )
            full_doc = _full_doc_cache[full_path]

            if not full_doc.content.strip() and not _content_elements(full_doc):
                yield _sse({"type": "error", "msg": f"文档解析为空，无法导入: {fname}"})
                continue

            if full_path not in _plan_cache:
                _plan_cache[full_path] = _build_file_plan(
                    full_doc, file_chapters.get(full_path, []),
                )
            segments, missing = _plan_cache[full_path]

            # Already imported this whole file once — skip remaining chapters.
            if full_path in _whole_done:
                continue

            if missing:
                if _file_has_pages.get(full_path):
                    # Part of this file was already imported by page range.
                    # Importing the whole file now would duplicate it.
                    logger.warning(
                        "[API KNOWLEDGE] %s | chapter '%s' not located; "
                        "skipping (file already imported by page range)",
                        fname, ci.get("title", ""),
                    )
                    yield _sse({
                        "type": "progress",
                        "stage": f"{fname}: 章节「{ci.get('title', '')}」未定位，跳过",
                        "pct": int((idx / max(total_chapters, 1)) * 25),
                    })
                    continue

                # Cannot locate every selected chapter reliably → import the
                # entire document once, rather than risk truncated chapters.
                logger.info(
                    "[API KNOWLEDGE] %s | %d selected chapter(s) not located; "
                    "importing whole document", fname, len(missing),
                )
                yield _sse({
                    "type": "progress",
                    "stage": f"{fname}: 无法定位章节，改为整本导入",
                    "pct": int((idx / max(total_chapters, 1)) * 25),
                })
                _whole_done.add(full_path)
                _meta = {"chapter_title": WHOLE_DOCUMENT_TITLE}
                _meta.update(_copy_page_metadata(full_doc))
                documents.append(Document(
                    filename=fname, content=full_doc.content,
                    elements=_content_elements(full_doc),
                    metadata=_meta,
                ))
                chapter_map[ci["label"]] = WHOLE_DOCUMENT_TITLE
                continue

            text = _match_segment(segments, ci.get("title", ""), ci.get("start_marker", ""))
            if not text:
                continue
            _meta = {"chapter_title": ci["title"]}
            _meta.update(_page_metadata_for_text(full_doc, text))
            documents.append(Document(
                filename=fname, content=text,
                elements=_elements_for_text(full_doc, text),
                metadata=_meta,
            ))
            chapter_map[ci["label"]] = ci["title"]

        if not documents:
            yield _sse({
                "type": "error",
                "msg": "No chapters selected or all failed to parse",
            })
            return

        _p1 = _time.time() - _phase_t0
        logger.info("[PROC] Parse done: %d chapters, %.1fs", len(documents), _p1)
        _phase_t0 = _time.time()

        yield _sse({
            "type": "progress",
            "stage": f"已解析 {len(documents)} 个章节, 开始分块...",
            "pct": 30,
        })
        await asyncio.sleep(0.1)

        # ── Step 2: Chunk ──
        config = Configuration.from_env()
        all_chunks = []
        for idx, doc in enumerate(documents):
            chapter_title = doc.metadata.get("chapter_title", "")
            for label, title in chapter_map.items():
                if chapter_title:
                    break
                if title and title in doc.filename + doc.content[:50]:
                    chapter_title = title
                    break
            if not chapter_title:
                for label, title in chapter_map.items():
                    cache_info = chapter_cache_get(user.id, label)
                    cache_text = cache_info.get("text", "")
                    if cache_text and cache_text[:50] == doc.content[:50]:
                        chapter_title = title
                        break

            chunks = await asyncio.to_thread(
                chunk_doc_func, doc,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                chapter_title=chapter_title,
            )
            all_chunks.extend(chunks)
            if idx % 3 == 0 or idx == len(documents) - 1:
                yield _sse({
                    "type": "progress",
                    "stage": f"分块: {idx + 1}/{len(documents)}",
                    "pct": 35 + int((idx / max(len(documents), 1)) * 15),
                })
                await asyncio.sleep(0.1)

        _p2 = _time.time() - _phase_t0
        logger.info("[PROC] Chunk done: %d chunks, %.1fs", len(all_chunks), _p2)
        _phase_t0 = _time.time()

        yield _sse({
            "type": "progress",
            "stage": f"共 {len(all_chunks)} 个文本片段, 开始索引...",
            "pct": 55,
        })
        await asyncio.sleep(0.1)

        # Chunk ids are built from filename + chapter + index, so two users
        # importing the same book would otherwise share ids. Prefix them before
        # indexing so the KG's source_chunk_id points at the stored id.
        if owner_id:
            prefix = f"{owner_id}:"
            for _c in all_chunks:
                if _c.chunk_id and not _c.chunk_id.startswith(prefix):
                    _c.chunk_id = prefix + _c.chunk_id

        # ── Step 3: Index ──
        # Snapshot hashes BEFORE indexing — used by Step 4 to find truly new chunks
        _hashes_before = set(getattr(vs, '_content_hashes', set()))
        chunk_dicts = [
            {
                "chunk_id": c.chunk_id, "text": c.text,
                "doc_filename": c.doc_filename, "chapter_title": c.chapter_title,
                "chunk_index": c.chunk_index,
                "element_type": c.element_type,
                "metadata": c.metadata,
            }
            for c in all_chunks
        ]
        await asyncio.to_thread(vs.index_chunks, chunk_dicts, owner_id=owner_id)

        _p3 = _time.time() - _phase_t0
        logger.info("[PROC] Index done: %d total chunks in store, %.1fs",
                     getattr(vs, '_collection', None) and vs._collection.count() if hasattr(vs, '_collection') and vs._collection else len(all_chunks), _p3)
        _phase_t0 = _time.time()

        yield _sse({
            "type": "progress",
            "stage": "索引完成, 开始提取知识图谱...",
            "pct": 65,
        })
        await asyncio.sleep(0.1)

        # ── Step 4: Extract Knowledge Graph (incremental) ──
        # Only extract from NEW chunks (not previously indexed, before Step 3 ran).
        # Old concepts are preserved — no deletion needed.
        new_chunks = []
        for ch in all_chunks:
            if hasattr(vs, "_chunk_hash"):
                # Must use the same locator-aware hash as index_chunks(),
                # otherwise image/table/formula chunks look new on every
                # re-import and trigger redundant KG extraction.
                h = vs._chunk_hash(ch.text[:2000], {
                    "element_type": ch.element_type,
                    "doc_filename": ch.doc_filename,
                    "chapter_title": ch.chapter_title,
                    "image_path": (ch.metadata or {}).get("image_path", ""),
                    # Must match index_chunks(), which scopes hashes by owner.
                    "owner_id": owner_id,
                })
            else:
                h = vs._text_hash(ch.text[:2000]) if hasattr(vs, '_text_hash') else hash(ch.text[:500])
            if h not in _hashes_before:
                new_chunks.append(ch)
        skipped = len(all_chunks) - len(new_chunks)
        if skipped > 0:
            yield _sse({"type": "progress", "stage": f"跳过{skipped}个已有chunk, 提取{len(new_chunks)}个新chunk...", "pct": 66})
            await asyncio.sleep(0.1)

        if new_chunks:
            # `all_chunks` lets the extractor verify evidence quotes and link
            # concepts against the whole corpus, not just this import.
            result = await asyncio.to_thread(
                extract_full_document, new_chunks, config, kg,
                None, all_chunks, owner_id=owner_id,
            )
            logger.info("[PROC] Extraction result: %s", result)
            # Cross-chapter relation discovery is an explicit offline step:
            #   python scripts/kg_cross_chapter.py
            # It is not run here — it needs a full embedding pass over every
            # concept and an LLM judgment call per candidate pair.
        else:
            result = {"concepts_extracted": 0, "relations_extracted": 0}

        # Map concepts to chapters from the chunk metadata just indexed.
        # Runs even when no new concepts were extracted: the mapping is
        # derived state and may be missing for documents imported before
        # the table existed.
        mapped_docs = sorted({
            c.doc_filename for c in all_chunks if getattr(c, "doc_filename", "")
        })
        for fname in mapped_docs:
            try:
                rebuild_doc_concept_chapters(
                    kg, vs, fname, owner_id=owner_id,
                )
            except Exception as e:
                logger.warning("concept/chapter mapping failed for %s: %s", fname, e)
        stats = kg.stats(owner_id=owner_id)

        yield _sse({
            "type": "progress",
            "stage": f"提取完成: {stats['concepts']} 概念, {stats['relations']} 关系",
            "pct": 95,
        })
        await asyncio.sleep(0.1)

        all_concepts = kg.get_all_concepts(owner_id=owner_id)
        cats_display = {
            "definition": "定义", "theorem": "定理", "method": "方法",
            "example": "示例", "concept": "概念",
        }
        categories_summary = {}
        for cat, cat_cn in cats_display.items():
            cat_concepts = [c for c in all_concepts if c.category == cat]
            if cat_concepts:
                categories_summary[cat_cn] = [
                    {"name": c.name, "description": c.description[:80]}
                    for c in cat_concepts[:10]
                ]

        _p4 = _time.time() - _phase_t0
        logger.info("[PROC] KG extract done: %d concepts + %d relations, %.1fs",
                     result.get("concepts_extracted", 0),
                     result.get("relations_extracted", 0), _p4)
        elapsed = _time.time() - _total_t0
        yield _sse({
            "type": "complete",
            "session_id": session_id,
            "documents_processed": len(documents),
            "chunks_total": len(all_chunks),
            "concepts_extracted": result["concepts_extracted"],
            "relations_extracted": result["relations_extracted"],
            "stats": {
                "concepts": stats["concepts"],
                "relations": stats["relations"],
                "categories": stats.get("categories", {}),
            },
            "categories_summary": categories_summary,
            "elapsed": round(elapsed, 1),
        })

        # ── Flush processing stats ──
        try:
            from src.monitoring.usage_store import (
                ProcessingRecord,
                get_recorder_store,
            )
            store = get_recorder_store()
            for fname, chap_titles in processed_chapters.items():
                # Count chunks for this doc
                doc_chunks = sum(
                    1 for c in all_chunks
                    if getattr(c, 'doc_filename', '') == fname
                )
                store.insert_processing(ProcessingRecord(
                    doc_filename=fname,
                    chapter_title=", ".join(chap_titles[:3]),
                    operation="full",
                    pages=0,  # not tracked here (page range handled by parser)
                    chunks=doc_chunks,
                    llm_calls=0,   # captured by token_usage.db via harness hooks
                    total_tokens=0,
                    latency_ms=round(elapsed * 1000),
                ))
            logger.info(
                "[STATS] processing flushed: %d files, %d chapters, %d chunks, %.1fs "
                "(parse=%.1fs chunk=%.1fs index=%.1fs kg=%.1fs)",
                len(processed_chapters), len(documents),
                len(all_chunks), elapsed,
                _p1, _p2, _p3, _p4,
            )
        except Exception as e:
            logger.warning("Failed to flush processing stats: %s", e)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/chapters/{label:path}")
async def delete_chapter(
    label: str,
    user: User = Depends(get_current_user),
):
    """Remove a specific chapter's chunks from vector store and KG.

    Label format: "[filename] chapter_title" (as produced by chapter detection).
    This allows granular deletion without affecting other chapters from the same file.
    """
    import re
    m = re.match(r'\[(.+?)\]\s+(.+)', label)
    if not m:
        raise HTTPException(400, f"Invalid label format: {label}")

    doc_filename = safe_filename(m.group(1))
    chapter_title = m.group(2)
    if not doc_filename:
        raise HTTPException(400, f"Invalid label format: {label}")
    owner_id = tenant_key(user.id)

    # Remove from vector store (ChromaDB + FTS5)
    vs_removed = (
        vs.remove_by_chapter(doc_filename, chapter_title, owner_id=owner_id)
        if vs else 0
    )

    # Remove from KG (concepts for this specific chapter)
    kg_removed = (
        kg.remove_by_chapter(doc_filename, chapter_title, owner_id=owner_id)
        if kg else 0
    )

    # Clean up cached state
    chapter_cache_pop(user.id, label)

    logger.info(
        "[API KNOWLEDGE] deleted chapter '%s': %d chunks, %d concepts",
        label, vs_removed, kg_removed,
    )
    return {
        "status": "deleted",
        "label": label,
        "chunks_removed": vs_removed,
        "concepts_removed": kg_removed,
    }


@router.delete("/documents/{filename}")
async def delete_document_knowledge(
    filename: str,
    user: User = Depends(get_current_user),
):
    """Remove all chunks and KG data for a specific document.

    Used when re-detecting chapters — clears previous import state
    so the user starts fresh for this document only.
    """
    from urllib.parse import unquote
    filename = safe_filename(unquote(filename))
    if not filename:
        raise HTTPException(400, "Invalid filename")
    owner_id = tenant_key(user.id)

    # Remove from vector store (ChromaDB chunks + BM25 sparse index)
    vs_removed = "cleared" if vs else "skipped"
    if vs:
        vs.remove_document(filename, owner_id=owner_id)

    # Remove from KG
    kg_removed = kg.remove_by_doc(filename, owner_id=owner_id) if kg else 0

    # Drop cached chapter summaries — they describe chunks that no longer exist.
    summaries_removed = 0
    try:
        from ..knowledge.chapter_summaries import get_store
        summaries_removed = get_store().delete_doc(filename, owner_id=owner_id)
    except Exception as e:
        logger.warning("[API KNOWLEDGE] summary cache cleanup failed: %s", e)

    # Clean up cached chapters
    for label, info in list(chapter_cache_items(user.id)):
        if info.get("filename") == filename:
            chapter_cache_pop(user.id, label)

    logger.info(
        "[API KNOWLEDGE] deleted document '%s': vs=%s, kg=%d concepts, %d summaries",
        filename, vs_removed, kg_removed, summaries_removed,
    )
    return {
        "status": "deleted",
        "filename": filename,
        "vector_store": vs_removed,
        "concepts_removed": kg_removed,
        "summaries_removed": summaries_removed,
    }


@router.delete("/clear")
async def clear_knowledge(user: User = Depends(get_current_user)):
    """Clear this user's knowledge graph and vector store data.

    Owner-scoped on purpose: a single user must not be able to wipe the
    corpus of everyone else sharing the deployment.
    """
    owner_id = tenant_key(user.id)
    kg.clear(owner_id=owner_id)
    vs.clear(owner_id=owner_id)
    try:
        from ..knowledge.chapter_summaries import get_store
        get_store().clear(owner_id=owner_id)
    except Exception as e:
        logger.warning("[API KNOWLEDGE] summary cache clear failed: %s", e)
    chapter_cache_clear(user.id)
    return {"status": "cleared"}


@router.get("/stats")
async def get_stats(user: User = Depends(get_current_user)):
    """Get this user's knowledge graph statistics."""
    owner_id = tenant_key(user.id)
    stats = kg.stats(owner_id=owner_id)
    doc_names = kg.get_doc_names(owner_id=owner_id)
    return {
        "concepts": stats["concepts"],
        "relations": stats["relations"],
        "categories": stats.get("categories", {}),
        "documents": doc_names,
    }


@router.get("/documents")
async def list_documents(user: User = Depends(get_current_user)):
    """List this user's indexed document names from the knowledge graph."""
    return {"documents": kg.get_doc_names(owner_id=tenant_key(user.id))}


@router.get("/catalog")
async def list_doc_catalog(user: User = Depends(get_current_user)):
    """List every indexed document this user's QA retriever can search.

    Union of the vector store and the knowledge graph, which is what the
    retrieval layer actually filters on — the KG alone can miss documents
    whose extraction produced no concepts.
    """
    from src.tools.doc_scope import build_doc_catalog
    return {"documents": build_doc_catalog(owner_id=tenant_key(user.id))}
