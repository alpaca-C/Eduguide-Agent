"""Chapter detection & management — SSE streaming detection, save, load.

Multi-file chapter detection uses asyncio.gather + Semaphore for true
concurrency — N files are processed in parallel (default 3-way), each
pushing progress events to an asyncio.Queue consumed by the SSE stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time as _time
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from src.agents.chapterizer import drop_absent_chapters
from src.auth.dependencies import get_current_user
from src.auth.store import User
from src.config import Configuration
from src.documents.parser import WHOLE_DOCUMENT_TITLE, parse_document

from .schemas import ChapterDetectRequest, SaveChaptersRequest
from .deps import (
    chapter_agent, chapters_cache, uploaded_files,  # noqa: F401 — patch targets
    _save_chapters, _load_chapters, kg, vs, UPLOAD_DIR,  # noqa: F401
    chapter_cache_clear,
    chapter_cache_get,
    chapter_cache_items,
    chapter_cache_put,
    safe_filename,
    tenant_key,
    upload_dir_for,
    uploaded_path,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/chapters", tags=["chapters"])


def _title_key(title: str) -> str:
    """Punctuation-insensitive key for matching chapter titles across sources.

    ``_normalize_title`` rewrites "第一章 绪论" to "第一章：绪论", while PDF
    outlines and VLM output keep the raw form, so exact dict lookups fail.
    """
    return re.sub(
        r"[\s：:，,。.、·\-—_（）()【】\[\]“”\"']", "", title or "",
    ).lower()


def _add_page_range(ranges: dict[str, dict], info: dict) -> None:
    title = info.get("title", "")
    if not title:
        return
    ranges.setdefault(title, info)
    key = _title_key(title)
    if key:
        ranges.setdefault(key, info)


def _make_whole_chapter(fname: str, full_path: str, owner_id: str) -> dict:
    """Register a single whole-document "chapter" for a file whose structure
    could not be detected. Knowledge processing imports the entire document.

    split_mode:
      pages  — start_page/end_page are valid, parse/OCR only those pages
      marker — no pages, split the full text by chapter title markers
      whole  — no usable structure, import the entire document as one unit
    """
    label = f"[{fname}] {WHOLE_DOCUMENT_TITLE}"
    chapter_cache_put(owner_id, label, {
        "filename": fname,
        "title": WHOLE_DOCUMENT_TITLE,
        "text": "",
        "level": 1,
        "start_marker": "",
        "full_path": full_path,
        "start_page": 0,
        "end_page": 0,
        "toc_offset": 0,
        "split_mode": "whole",
    })
    return {
        "label": label,
        "title": WHOLE_DOCUMENT_TITLE,
        "filename": fname,
        "level": 1,
        "text_preview": "未检测到可用目录，将整本导入",
        "text_length": 0,
        "start_page": 0,
        "end_page": 0,
        "split_mode": "whole",
    }


def _drop_beyond_page_count(
    chapters: list, page_ranges: dict[str, dict], total_pages: int,
) -> list:
    """Drop TOC entries whose printed start page is past this file's last page.

    A single chapter file often reprints the whole book's TOC. VLM/outline
    page ranges make the phantom entries obvious: chapter 5 starts on page 120
    of a 30-page file. Conservative: if every chapter would be dropped, keep
    the original list (the page numbers are probably unreliable).
    """
    if not total_pages or len(chapters) <= 1:
        return chapters
    kept, dropped = [], []
    for ch in chapters:
        info = page_ranges.get(ch.title) or page_ranges.get(_title_key(ch.title))
        start_page = int(info.get("start_page", 0) or 0) if info else 0
        if start_page > total_pages:
            dropped.append(ch.title)
        else:
            kept.append(ch)
    if kept and dropped:
        logger.info(
            "[API CHAPTERIZE] dropped %d chapter(s) beyond page %d: %s",
            len(dropped), total_pages, "; ".join(dropped[:5]),
        )
        return kept
    return chapters


def _full_text_for_chapter_check(full_path: str) -> str:
    """Full document text used to verify title-only TOC entries.

    For PDFs, extract text with PyMuPDF without touching images/tables —
    chapter detection already parsed the preview and this check should be
    cheap. Scanned PDFs return "" (no text layer); the caller then keeps the
    detected chapters unchanged.
    """
    path = Path(full_path)
    if path.suffix.lower() == ".pdf":
        try:
            import fitz
            with fitz.open(str(path)) as pdf:
                return "\n".join(page.get_text("text") for page in pdf)
        except Exception as e:
            logger.debug("[API CHAPTERIZE] full-text check failed for %s: %s", path.name, e)
            return ""
    try:
        return parse_document(path).content
    except Exception as e:
        logger.debug("[API CHAPTERIZE] full-text check failed for %s: %s", path.name, e)
        return ""


async def _detect_one_file(
    fp: str,
    full_path: str,
    file_idx: int,
    file_total: int,
    semaphore: asyncio.Semaphore,
    queue: asyncio.Queue,
    owner_id: str,
) -> int:
    """Process one file: parse → detect → cache. Pushes SSE events to queue.

    Returns the number of chapters found (0 on failure).
    Runs under a semaphore to limit concurrent LLM calls.
    Always pushes a None sentinel when done (success or failure).
    """
    try:
        return await _detect_one_file_impl(
            fp, full_path, file_idx, file_total, semaphore, queue, owner_id,
        )
    except Exception as e:
        logger.error(
            "[API CHAPTERIZE] worker crashed for %s: %s",
            Path(full_path).name, e,
        )
        await queue.put({
            "type": "error", "file": fp,
            "msg": f"worker error: {e}",
        })
        await queue.put(None)  # sentinel
        return 0


async def _detect_one_file_impl(
    fp: str,
    full_path: str,
    file_idx: int,
    file_total: int,
    semaphore: asyncio.Semaphore,
    queue: asyncio.Queue,
    owner_id: str,
) -> int:
    async with semaphore:
        _t0 = _time.time()
        fname = Path(full_path).name

        # Step 1: Parse first 20 pages
        await queue.put({
            "type": "progress", "file": fname,
            "stage": "preview parse...",
            "file_idx": file_idx, "file_total": file_total,
        })
        preview_doc = await asyncio.to_thread(parse_document, full_path, max_pages=20)
        _t1 = _time.time()
        logger.info(
            "[API CHAPTERIZE] %s | preview parse (20p): %.1fs | chars=%d",
            fname, _t1 - _t0, len(preview_doc.content),
        )

        # Step 2: LLM-based chapter detection
        await queue.put({
            "type": "progress", "file": fname,
            "stage": "detecting...",
            "file_idx": file_idx, "file_total": file_total,
        })
        try:
            preview_chapters = await chapter_agent.detect_all(preview_doc, None)
        except Exception as e:
            # No usable TOC / no chapter headings → do not fail the upload.
            # Register one whole-document chapter so the user can still import.
            logger.warning(
                "[API CHAPTERIZE] %s | chapter detection failed (%s); "
                "falling back to whole-document import", fname, e,
            )
            await queue.put({
                "type": "progress", "file": fname,
                "stage": "未检测到目录，改为整本导入",
                "file_idx": file_idx, "file_total": file_total,
            })
            whole = _make_whole_chapter(fname, full_path, owner_id)
            await queue.put({
                "type": "file_done", "file": fname,
                "chapters_found": 1,
                "file_idx": file_idx, "file_total": file_total,
                "chapters": [whole],
            })
            await queue.put(None)
            return 1

        _t2 = _time.time()
        chapters_found = len(preview_chapters)
        logger.info(
            "[API CHAPTERIZE] %s | detect_all: %.1fs | chapters=%d",
            fname, _t2 - _t1, chapters_found,
        )

        # Step 3: Cache chapters (page ranges from the PDF outline or VLM)
        # PDF outline pages are physical → no offset needed. VLM reads the
        # printed TOC page numbers → apply toc_offset.
        outline_chapters = preview_doc.metadata.get("pdf_toc_chapters") or []
        page_ranges: dict[str, dict] = {}
        toc_offset = 0
        if outline_chapters:
            for _r in outline_chapters:
                _add_page_range(page_ranges, _r)
            logger.info(
                "[API CHAPTERIZE] %s | %d chapters from PDF outline "
                "(physical pages, toc_offset=0)",
                fname, len(outline_chapters),
            )
        else:
            _vlm_ranges = preview_doc.metadata.get("vlm_chapter_ranges") or []
            for _r in _vlm_ranges:
                _add_page_range(page_ranges, _r)

            # Compute TOC offset: the gap between printed page numbers (from TOC)
            # and actual PDF pages (after cover/copyright/preface/TOC).
            # VLM reports body_start = which PDF page (1-indexed) Ch1 content begins.
            # toc_offset = body_start - first_chapter_printed_page
            _vlm_body_start = preview_doc.metadata.get("vlm_body_start") or 0
            if _vlm_body_start > 0 and _vlm_ranges:
                _first_printed = _vlm_ranges[0].get("start_page", 0)
                if _first_printed > 0:
                    toc_offset = _vlm_body_start - _first_printed
                    logger.info(
                        "[API CHAPTERIZE] %s | toc_offset=%d (body_start=%d - first_printed=%d)",
                        fname, toc_offset, _vlm_body_start, _first_printed,
                    )

        # Step 3b: Drop TOC entries that are not actually in this file.
        # (a) page-range guard: TOC says chapter 5 starts on page 120, but the
        #     file has 30 pages → the body is not here.
        # (b) full-text guard: title-only chapters whose heading never appears
        #     outside the TOC (common for a one-chapter PDF/PPTX that reprints
        #     the whole book's contents).
        preview_chapters = _drop_beyond_page_count(
            preview_chapters, page_ranges, preview_doc.page_count,
        )
        if len(preview_chapters) > 1:
            _full_text = await asyncio.to_thread(
                _full_text_for_chapter_check, full_path,
            )
            preview_chapters, _dropped = drop_absent_chapters(
                preview_chapters, _full_text,
            )
            if _dropped:
                logger.info(
                    "[API CHAPTERIZE] %s | dropped %d chapter(s) absent "
                    "from file: %s",
                    fname, len(_dropped), "; ".join(_dropped[:5]),
                )
        chapters_found = len(preview_chapters)

        # Check which chapters already have chunks in vector store
        _imported_chapters = (
            vs.get_imported_chapter_titles(fname, owner_id=tenant_key(owner_id))
            if vs else set()
        )
        chapter_list = []
        for ch in preview_chapters:
            label = f"[{fname}] {ch.title}"
            _ch_title_norm = ch.title.replace("：", " ").replace(":", " ").strip()
            _range = (
                page_ranges.get(ch.title)
                or page_ranges.get(_ch_title_norm)
                or page_ranges.get(_title_key(ch.title))
            )
            _sp = _range.get("start_page", 0) if _range else 0
            _ep = _range.get("end_page", 0) if _range else 0
            _split_mode = "pages" if _sp > 0 and _ep >= _sp else "marker"
            chapter_list.append({
                "label": label,
                "title": ch.title,
                "filename": fname,
                "level": ch.level,
                "text_preview": ch.text[:200] if ch.text else "",
                "text_length": len(ch.text) if ch.text else 0,
                "start_page": _sp,
                "end_page": _ep,
                "split_mode": _split_mode,
                "imported": ch.title.replace("：", "").replace(":", "").replace(" ", "") in {
                    t.replace("：", "").replace(":", "").replace(" ", "")
                    for t in _imported_chapters
                },
            })
            chapter_cache_put(owner_id, label, {
                "filename": fname,
                "title": ch.title,
                "text": ch.text,
                "level": ch.level,
                "start_marker": ch.start_marker,
                "full_path": full_path,
                "start_page": _sp,
                "end_page": _ep,
                "toc_offset": toc_offset,
                "split_mode": _split_mode,
            })

        _t3 = _time.time()
        logger.info(
            "[API CHAPTERIZE] %s | TOTAL: %.1fs (parse=%.1fs detect=%.1fs cache=%.1fs)",
            fname, _t3 - _t0, _t1 - _t0, _t2 - _t1, _t3 - _t2,
        )

        # Push file_done with chapters list embedded
        await queue.put({
            "type": "file_done",
            "file": fname,
            "chapters_found": chapters_found,
            "file_idx": file_idx,
            "file_total": file_total,
            "chapters": chapter_list,
        })
        # Sentinel: signal consumer that this worker is done
        await queue.put(None)
        return chapters_found


@router.post("/detect")
async def detect_chapters_api(
    req: ChapterDetectRequest,
    user: User = Depends(get_current_user),
):
    """Detect chapters for multiple files concurrently via SSE progress streaming.

    Files are processed in parallel (limited by CHAPTER_DETECT_CONCURRENCY),
    each pushing progress events to an asyncio.Queue. A consumer coroutine
    streams events to the client in real time as workers complete.
    """
    chapter_cache_clear(user.id)
    if not req.filepaths:
        return {"chapters": [], "message": "No files uploaded"}

    # Resolve file paths inside this user's namespace only.
    resolved: list[tuple[str, str]] = []  # (fp, full_path)
    for fp in req.filepaths:
        name = safe_filename(fp)
        full_path = uploaded_path(user.id, name) if name else ""
        if full_path and Path(full_path).exists():
            resolved.append((name, full_path))
        else:
            logger.warning("[API CHAPTERIZE] file not found, skipping: %s", fp)

    if not resolved:
        return {"chapters": [], "message": "No valid files found"}

    total = len(resolved)

    async def event_stream():
        queue: asyncio.Queue = asyncio.Queue()
        config = Configuration.from_env()
        concurrency = getattr(config, "chapter_detect_concurrency", 3) or 3
        semaphore = asyncio.Semaphore(concurrency)

        logger.info(
            "[API CHAPTERIZE] starting %d files with concurrency=%d",
            total, concurrency,
        )

        # Launch concurrent workers
        tasks = [
            _detect_one_file(
                fp, full_path, idx + 1, total, semaphore, queue, user.id,
            )
            for idx, (fp, full_path) in enumerate(resolved)
        ]

        # Consumer: read events from queue and yield SSE, counting sentinels
        pending = len(tasks)
        gather_task = asyncio.ensure_future(
            asyncio.gather(*tasks, return_exceptions=True)
        )

        while pending > 0:
            # Wait for next event (with timeout to check if all tasks crashed)
            try:
                event = await asyncio.wait_for(queue.get(), timeout=30.0)
            except asyncio.TimeoutError:
                # No event for 30s — check if gather finished
                if gather_task.done():
                    break
                continue

            if event is None:  # Sentinel from a finished worker
                pending -= 1
                continue

            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

        # Collect results from gather
        results = await gather_task
        all_chapters_found = sum(
            r for r in results if isinstance(r, int) and r > 0
        )

        # Gather all cached chapters for the complete event
        all_chapters = []
        cached_for_owner = list(chapter_cache_items(user.id))
        for fp, full_path in resolved:
            fname = Path(full_path).name
            for label, info in cached_for_owner:
                if info.get("filename") == fname:
                    all_chapters.append({
                        "label": label,
                        "title": info.get("title", ""),
                        "filename": fname,
                        "level": info.get("level", 1),
                        "text_preview": info.get("text", "")[:200],
                        "text_length": len(info.get("text", "")),
                        "start_page": info.get("start_page", 0),
                        "end_page": info.get("end_page", 0),
                        "split_mode": info.get("split_mode", ""),
                    })

        # Fallback: no chapters at all → whole-document import per file
        if not all_chapters:
            for _fp, full_path in resolved:
                name = Path(full_path).name
                all_chapters.append(
                    _make_whole_chapter(name, full_path, user.id)
                )

        yield f"data: {json.dumps({'type': 'complete', 'chapters': all_chapters, 'total': len(all_chapters), 'files_processed': total, 'total_chapters_found': all_chapters_found})}\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/save")
async def save_chapters(
    req: SaveChaptersRequest,
    user: User = Depends(get_current_user),
):
    """Save detected chapters to persistent storage."""
    filename = safe_filename(req.filename or "")
    if not filename:
        raise HTTPException(400, "filename is required")

    # Enrich with page ranges from in-memory cache (frontend may drop them)
    enriched = []
    for ch in req.chapters:
        label = ch.get("label", "")
        cached = chapter_cache_get(user.id, label)
        enriched.append({
            **ch,
            "start_page": ch.get("start_page") or cached.get("start_page", 0),
            "end_page": ch.get("end_page") or cached.get("end_page", 0),
            "start_marker": ch.get("start_marker") or cached.get("start_marker", ch.get("title", "")),
            "toc_offset": ch.get("toc_offset") or cached.get("toc_offset", 0),
            "split_mode": ch.get("split_mode") or cached.get("split_mode", ""),
        })

    _save_chapters(filename, enriched, owner_id=user.id)
    return {"status": "ok"}


@router.get("/{filename}")
async def get_chapters(filename: str, user: User = Depends(get_current_user)):
    """Get cached chapters for a file. Also restores page ranges to memory
    so processing works after server restart without re-detection."""
    name = safe_filename(filename)
    if not name:
        raise HTTPException(400, "Invalid filename")

    chapters = _load_chapters(name, owner_id=user.id)
    _imported_chapters = (
        vs.get_imported_chapter_titles(name, owner_id=tenant_key(user.id))
        if vs else set()
    )
    full_path = uploaded_path(user.id, name) or str(
        upload_dir_for(user.id, create=False) / name
    )
    for ch in chapters:
        _t = ch.get("title", "").replace("：", "").replace(":", "").replace(" ", "")
        ch["imported"] = _t in {
            t.replace("：", "").replace(":", "").replace(" ", "")
            for t in _imported_chapters
        }
        # Restore to memory cache so knowledge processing has page ranges
        label = ch.get("label", f"[{name}] {ch.get('title', '')}")
        if not chapter_cache_get(user.id, label):
            chapter_cache_put(user.id, label, {
                "filename": name,
                "title": ch.get("title", ""),
                "text": ch.get("text_preview", ""),
                "level": ch.get("level", 1),
                "start_marker": ch.get("start_marker", ch.get("title", "")),
                "full_path": full_path,
                "start_page": ch.get("start_page", 0),
                "end_page": ch.get("end_page", 0),
                "toc_offset": ch.get("toc_offset", 0),
                "split_mode": ch.get("split_mode", ""),
            })
    return {"chapters": chapters}
