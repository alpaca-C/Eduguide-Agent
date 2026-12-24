# Document Parser — supports PDF, TXT, DOCX, PPTX, Markdown
# Scanned PDFs auto-fallback to MinerU OCR API

from __future__ import annotations

import hashlib
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from .elements import FormulaElement, ImageElement, TableElement, TextElement

logger = logging.getLogger(__name__)

# Title used when a document is imported as a single whole-book "chapter"
# because no usable table of contents could be detected.
WHOLE_DOCUMENT_TITLE = "全文"


@dataclass
class Document:
    """Parsed document with optional multi-modal elements.

    Backward-compatible: all existing code passes ``content=...``
    (a non-empty string), so ``__post_init__`` does nothing.

    New code can omit ``content`` and provide ``elements`` instead —
    text is auto-aggregated from TextElement instances.
    """
    filename: str
    content: str = ""
    elements: list = field(default_factory=list, repr=False)
    page_count: int = 0
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        """Aggregate text from TextElements when content not explicitly set."""
        if self.elements and not self.content:
            parts = [
                e.text for e in self.elements
                if isinstance(e, TextElement) and e.text
            ]
            if parts:
                self.content = "\n\n".join(parts)


def parse_document(
    filepath: str | Path,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
    skip_vlm: bool = False,
    force_ocr: bool = False,
) -> Document:
    """Parse a document file, autodetecting format by extension.

    Supports: .txt, .md, .pdf, .docx, .pptx

    Args:
        filepath: Path to the document file.
        max_pages: For PDFs, only parse the first N pages (None = all).
        page_range: For image PDFs, OCR only pages [start, end] (1-indexed).
                   Used by knowledge processing to OCR a single chapter.
        skip_vlm: Skip the VLM TOC scan. Used when chapter detection already
                  ran and no page ranges are needed (whole-document import).
        force_ocr: Skip embedded-text extraction and OCR every page. Used for
                  scanned PDFs whose cover alone has a text layer.
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix == ".txt":
        return _parse_txt(filepath)
    elif suffix == ".md":
        return _parse_txt(filepath)
    elif suffix == ".pdf":
        return _parse_pdf(
            filepath, max_pages=max_pages, page_range=page_range,
            skip_vlm=skip_vlm, force_ocr=force_ocr,
        )
    elif suffix == ".docx":
        return _parse_docx(filepath)
    elif suffix == ".pptx":
        return _parse_pptx(filepath, max_pages=max_pages)
    elif suffix == ".ppt":
        raise ValueError(
            "旧版 .ppt 格式不支持，请在 PowerPoint/WPS 中另存为 .pptx 后上传"
        )
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def parse_document_full(filepath: str | Path) -> Document:
    """Parse the whole document — used when no chapter page ranges exist.

    Digital PDFs already read every page by default. Scanned PDFs default to
    the first 20 pages, so the full page count is passed explicitly here.
    """
    filepath = Path(filepath)
    if filepath.suffix.lower() != ".pdf":
        return parse_document(filepath)

    total = _pdf_page_count(filepath)
    if total <= 0:
        return parse_document(filepath)
    if _pdf_has_text_layer(filepath):
        return parse_document(filepath, skip_vlm=True)

    logger.info("[parser] full parse of scanned PDF: OCR all %d pages", total)
    return parse_document(
        filepath, page_range=(1, total), skip_vlm=True, force_ocr=True,
    )


def _pdf_page_count(filepath: Path) -> int:
    try:
        import fitz
        with fitz.open(str(filepath)) as doc:
            return len(doc)
    except Exception as e:
        logger.debug("[parser] page count unavailable for %s: %s", filepath, e)
        return 0


def _pdf_has_text_layer(filepath: Path, probe_pages: int = 10) -> bool:
    """Sample the first pages to decide whether a PDF has an embedded text layer."""
    try:
        import fitz
        with fitz.open(str(filepath)) as doc:
            sampled = min(probe_pages, len(doc))
            if sampled <= 0:
                return False
            with_text = sum(
                1 for i in range(sampled) if doc[i].get_text("text").strip()
            )
            return with_text >= max(1, sampled // 2)
    except Exception as e:
        logger.debug("[parser] text-layer probe failed for %s: %s", filepath, e)
        return False


def _parse_txt(filepath: Path) -> Document:
    content = filepath.read_text(encoding="utf-8", errors="replace")
    lines = content.splitlines()
    return Document(
        filename=filepath.name,
        content=content,
        page_count=len(lines) // 40 or 1,
        metadata={"format": "text", "line_count": len(lines)},
    )


def _parse_pdf(
    filepath: Path,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
    skip_vlm: bool = False,
    force_ocr: bool = False,
) -> Document:
    """Parse PDF using pymupdf. Multi-phase fallback for scanned PDFs."""
    # Phase 0: read the PDF's own outline (bookmarks) when this is a preview/
    # detection parse. It is free and gives exact physical page ranges, so a
    # usable outline makes the VLM TOC scan unnecessary.
    outline_doc: Document | None = None
    if not page_range and not skip_vlm:
        outline_doc = _parse_pdf_toc(filepath)
    outline_chapters = (
        outline_doc.metadata.get("pdf_toc_chapters", []) if outline_doc else []
    )

    # Phase 1: try embedded text extraction (fast, works for digital PDFs).
    # force_ocr skips it — needed for scanned books whose cover carries a
    # text layer but whose body pages are images.
    if force_ocr:
        doc = Document(
            filename=filepath.name,
            content="",
            page_count=_pdf_page_count(filepath),
            metadata={"format": "pdf", "parser": "none"},
        )
    else:
        doc = _parse_pdf_pymupdf_raw(filepath, max_pages, page_range=page_range)
    if doc.content.strip():
        logger.info("[parser] Phase 1: digital PDF, embedded text %d chars, %d pages%s",
                     len(doc.content), doc.page_count,
                     f" (pages {page_range[0]}-{page_range[1]})" if page_range else "")
        # Extract embedded images and tables from digital PDF
        try:
            import time as _t
            _t0 = _t.time()
            images = _extract_pdf_images(filepath, max_pages=max_pages, page_range=page_range)
            if images:
                doc.elements.extend(images)
                logger.info("[parser] extracted %d images in %.1fs",
                            len(images), _t.time() - _t0)
            _t1 = _t.time()
            tables = _extract_pdf_tables(filepath, max_pages=max_pages, page_range=page_range)
            if tables:
                doc.elements.extend(tables)
                logger.info("[parser] extracted %d tables in %.1fs",
                            len(tables), _t.time() - _t1)
        except Exception as e:
            logger.warning("[parser] element extraction failed: %s", e)
        if outline_chapters:
            doc.metadata["pdf_toc_chapters"] = outline_chapters
            doc.metadata["pdf_toc_entries"] = outline_doc.metadata.get("pdf_toc_entries", 0)
            doc.metadata["pdf_toc_level"] = outline_doc.metadata.get("pdf_toc_level", 0)
            logger.info(
                "[parser] PDF outline %d chapters (with page ranges) + digital text %d chars; "
                "skipping VLM TOC scan", len(outline_chapters), len(doc.content),
            )
        # Run VLM TOC scan only for full-document parse (chapter detection needs page ranges).
        # Skip when page_range is specified (knowledge processing already has chapter info).
        elif not page_range and not skip_vlm:
            toc_doc = _parse_pdf_vlm(filepath, max_pages)
            if toc_doc and toc_doc.metadata.get("vlm_chapters"):
                doc.metadata["vlm_chapters"] = toc_doc.metadata.get("vlm_chapters", [])
                doc.metadata["vlm_chapter_ranges"] = toc_doc.metadata.get("vlm_chapter_ranges", [])
                doc.metadata["vlm_body_start"] = toc_doc.metadata.get("vlm_body_start", 0)
                logger.info("[parser] VLM %d chapters (with page ranges) + digital text %d chars",
                             len(toc_doc.metadata["vlm_chapters"]), len(doc.content))
        return doc

    # ---- Scanned PDF: no embedded text ----
    body_doc: Document | None = None

    if page_range:
        _ocr_pages = page_range
    elif max_pages:
        _ocr_pages = (1, min(max_pages, 20))
    else:
        _ocr_pages = (1, 20)

    # Phase 2a: MinerU cloud OCR (fast, best quality, GPU-accelerated).
    # Phase 2b: EasyOCR local (fallback, ~8s/page, no Paddle dependency).
    # Phase 2c: Tesseract local (last resort).

    # Try MinerU first
    logger.info("PDF has no embedded text layer, trying MinerU cloud OCR pages %d-%d",
                 _ocr_pages[0], _ocr_pages[1])
    mineru_text = _parse_pdf_ocr(filepath, page_range=_ocr_pages)
    if mineru_text and mineru_text.content.strip():
        body_doc = mineru_text
        logger.info("[parser] MinerU OCR succeeded: %d chars", len(mineru_text.content))
    else:
        # Fallback to EasyOCR
        logger.info("MinerU failed/empty, falling back to EasyOCR")
        body_doc = _parse_pdf_unstructured(filepath, _ocr_pages[0], _ocr_pages[1])

    # Phase 2d: VLM TOC scan → chapter title list (try regardless of OCR result).
    # A usable PDF outline already gives exact page ranges, so skip the scan.
    toc_doc = None
    if outline_chapters:
        _outline_meta = {
            "pdf_toc_chapters": outline_chapters,
            "pdf_toc_entries": outline_doc.metadata.get("pdf_toc_entries", 0),
            "pdf_toc_level": outline_doc.metadata.get("pdf_toc_level", 0),
        }
        if body_doc and body_doc.content.strip():
            body_doc.metadata.update(_outline_meta)
            logger.info(
                "[parser] PDF outline %d chapters (with page ranges) + OCR %d chars",
                len(outline_chapters), len(body_doc.content),
            )
            return body_doc
        outline_doc.metadata.update(_outline_meta)
        logger.info(
            "[parser] PDF outline %d chapters (with page ranges), no body text",
            len(outline_chapters),
        )
        return outline_doc
    # A page_range parse is a single-chapter import: chapter metadata is
    # already known, so a TOC scan would only burn tokens.
    if not skip_vlm and not page_range:
        logger.info("Scanning for table of contents with VLM (%s pages)",
                     str(max_pages) if max_pages else "all")
        toc_doc = _parse_pdf_vlm(filepath, max_pages)

    # Merge: VLM chapter list + page ranges → metadata, body text → content.
    if toc_doc and toc_doc.metadata.get("vlm_chapters"):
        vlm_list = toc_doc.metadata["vlm_chapters"]
        vlm_ranges = toc_doc.metadata.get("vlm_chapter_ranges", [])
        if body_doc and body_doc.content.strip():
            body_doc.metadata["vlm_chapters"] = vlm_list
            body_doc.metadata["vlm_chapter_ranges"] = vlm_ranges
            body_doc.metadata["vlm_body_start"] = toc_doc.metadata.get("vlm_body_start", 0)
            body_doc.metadata["parser"] = "local_ocr+vlm_toc"
            logger.info("[parser] VLM %d chapters (with%s page ranges) + OCR %d chars",
                         len(vlm_list),
                         "" if vlm_ranges else "out",
                         len(body_doc.content))
            return body_doc
        else:
            logger.info("[parser] VLM %d chapters (with%s page ranges), no body text",
                         len(vlm_list),
                         "" if vlm_ranges else "out")
            return toc_doc

    # VLM failed: body text only
    if body_doc and body_doc.content.strip():
        return body_doc

    # Phase 3: VLM + local OCR both failed → MinerU cloud (last resort)
    logger.info("Local OCR + VLM both failed, trying MinerU OCR (%s pages)",
                 str(max_pages) if max_pages else "all")
    ocr_doc = _parse_pdf_ocr(filepath, max_pages)
    if ocr_doc and ocr_doc.content.strip():
        return ocr_doc

    # All approaches failed
    logger.warning("All PDF parsing phases failed for %s", filepath.name)
    return doc


def _parse_pdf_vlm(filepath: Path, max_pages: int | None = None) -> Document | None:
    """Scan first N pages with VLM to find and read the table of contents.

    The VLM's ONLY job is to locate the TOC within the page images and list
    every chapter title it finds. Body text extraction is handled by local
    OCR (Phase 2). This separates concerns: VLM does what it's good at
    (visual pattern recognition), local OCR does what it's good at
    (bulk text extraction).

    Returns a Document whose content is a clean chapter title list,
    or None if no TOC/chapters found.
    """
    import base64
    import io as _io
    import time as _time

    try:
        import fitz
    except ImportError:
        return None

    try:
        doc = fitz.open(str(filepath))
        total = len(doc)
        limit = min(max_pages or total, total, 20)

        # Single call: 20 pages at 150 DPI ≈ 28K tokens, fits under 38K limit
        all_images = []
        for i in range(limit):
            page = doc[i]
            pix = page.get_pixmap(dpi=150)
            buf = _io.BytesIO(pix.tobytes("jpeg"))
            img_b64 = base64.b64encode(buf.read()).decode("utf-8")
            all_images.append(img_b64)

        doc.close()

        if not all_images:
            return None

        image_parts = [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img}"}}
            for img in all_images
        ]

        from src.config import Configuration
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage

        config = Configuration.from_env()
        vision_model = config.llm_vision_model or config.llm_model_id
        vision_url = config.llm_vision_base_url or config.llm_base_url
        vision_key = config.llm_vision_api_key or config.llm_api_key

        if not config.llm_vision_model:
            logger.warning(
                "[VLM] llm_vision_model not configured, falling back to %s",
                vision_model,
            )

        llm = ChatOpenAI(
            model=vision_model,
            api_key=vision_key,
            base_url=vision_url,
            temperature=0.0,
            max_tokens=2000,  # just chapter titles, not full text
        )

        # Prompt: find TOC, list chapter titles WITH page numbers.
        # The page numbers let us calculate chapter ranges so knowledge
        # processing can OCR only the selected chapter's pages.
        #
        # IMPORTANT: the VLM also identifies which image number (1-indexed,
        # cover = image 1) the first chapter's actual body content starts on.
        # This offset corrects for the gap between printed page numbers and
        # PDF pages (caused by cover, copyright, preface, TOC front matter).
        prompt = (
            f"这是《{filepath.name}》前{limit}页的扫描图片（图片1=封面/第1页，图片2=第2页……以此类推）。"
            "你的任务：\n\n"
            "1. 在图片中找到目录页，列出所有一级章节标题及起始页码。\n"
            "   目录页特征：通常有'目录'或'Contents'标题，"
            "下方列出各章节名及对应页码。\n"
            "   格式：章节标题 | 页码\n"
            "   例如：第一章 静电场的基本规律 | 1\n\n"
            "2. 判断第一个章节的**正文内容**从第几张图片开始。\n"
            "   （不是目录中列出的页码，而是图片编号。目录页不是正文，\n"
            "   封面/版权页/前言/目录 这些都算前置页。）\n"
            "   格式：BODY_START: 数字\n"
            "   例如：BODY_START: 9   （表示第9张图片是第一章正文的第一页）\n\n"
            "只输出以上内容，不要其他。如果找不到目录，输出'未找到'。"
        )

        _t0 = _time.time()
        msg = HumanMessage(content=[{"type": "text", "text": prompt}] + image_parts)
        resp = llm.invoke([msg])
        resp_text = resp.content if hasattr(resp, "content") else str(resp)

        logger.info(
            "[VLM] TOC scan: %d pages, %.1fs, %d chars: %s",
            limit, _time.time() - _t0, len(resp_text),
            resp_text[:300].replace("\n", " | "),
        )

        if not resp_text or "未找到" in resp_text or len(resp_text.strip()) < 10:
            logger.warning("[VLM] no TOC/chapters found in %d pages", limit)
            return None

        # Parse BODY_START offset from VLM response.
        # BODY_START tells us which PDF page (1-indexed) the first chapter's
        # actual body content begins on — after cover, copyright, preface, TOC.
        import re as _re
        body_start = 0
        bs_match = _re.search(r'BODY_START\s*:\s*(\d+)', resp_text, _re.IGNORECASE)
        if bs_match:
            body_start = int(bs_match.group(1))
            logger.info("[VLM] detected BODY_START = %d (PDF page where Ch1 body begins)", body_start)

        # Parse chapter titles and page numbers from VLM response.
        # Expected format per line: "第一章 静电场的基本规律 | 1"
        chapter_ranges: list[dict] = []
        for raw_line in resp_text.strip().splitlines():
            line = raw_line.strip().lstrip("-•·1234567890.、 ")
            if not line or len(line) < 4:
                continue
            # Split by last "|" or any page-number-like suffix
            parts = line.rsplit("|", 1)
            title = parts[0].strip() if parts else line
            page_str = parts[1].strip() if len(parts) > 1 else ""
            # Extract first number from page_str (handle "1-2", "1  ", etc.)
            page_match = _re.search(r'(\d+)', page_str)
            page_num = int(page_match.group(1)) if page_match else 0
            if title and page_num > 0:
                chapter_ranges.append({
                    "title": title,
                    "start_page": page_num,
                })

        if not chapter_ranges:
            # Fallback: no page numbers — just titles
            lines = []
            for raw_line in resp_text.strip().splitlines():
                title = raw_line.strip().lstrip("-•·1234567890.、 ")
                if title and len(title) >= 4:
                    lines.append(title)
            if not lines:
                return None
            chapter_ranges = [{"title": t, "start_page": 0} for t in lines]

        # Calculate end pages: Chapter N ends at (Chapter N+1 start - 1).
        # Last chapter ends at total page count.
        chapter_ranges.sort(key=lambda c: c["start_page"])
        for i, ch in enumerate(chapter_ranges):
            if i + 1 < len(chapter_ranges):
                ch["end_page"] = chapter_ranges[i + 1]["start_page"] - 1
            else:
                ch["end_page"] = total

        titles = [c["title"] for c in chapter_ranges]
        logger.info(
            "[VLM] parsed %d chapters with page ranges: %s",
            len(chapter_ranges),
            ", ".join(f"{c['title'][:12]}... p{c['start_page']}-{c['end_page']}"
                      for c in chapter_ranges[:5]),
        )

        # Format as JSON for chapterizer compatibility
        import json
        chapters_data = {
            "chapters": [
                {"title": c["title"], "start_marker": c["title"]}
                for c in chapter_ranges
            ]
        }
        content = json.dumps(chapters_data, ensure_ascii=False)
        return Document(
            filename=filepath.name,
            content=content,
            page_count=total,
            metadata={
                "format": "pdf",
                "parser": "vlm_toc",
                "pages_scanned": limit,
                "chapters_found": len(chapter_ranges),
                "vlm_chapters": titles,
                "vlm_chapter_ranges": chapter_ranges,
                "vlm_body_start": body_start,  # PDF page where Ch1 body begins (1-indexed)
            },
        )

    except Exception as e:
        logger.warning("VLM TOC scan failed: %s", e)
        return None


def _vlm_enhance_ocr(
    ocr_result: list,
    page_img,
    doc_name: str = "",
    page_num: int = 0,
    confidence_threshold: float = 0.5,
) -> list:
    """Enhance EasyOCR results by re-recognizing low-confidence regions with Qwen-VL.

    EasyOCR confidence drops on formulas, special symbols, and degraded CJK.
    This function crops those regions from the page image, sends them to a
    vision model (Qwen-VL) which handles formulas naturally, and replaces
    the low-confidence text with the VLM output.

    Returns the modified ocr_result list (same format).
    """
    from src.config import Configuration
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
    import base64, io as _io

    # Find low-confidence regions
    low_conf = [(i, r) for i, r in enumerate(ocr_result) if r[2] < confidence_threshold]
    if not low_conf:
        return ocr_result

    # Init VLM (lazy, once per function call)
    config = Configuration.from_env()
    vision_model = config.llm_vision_model or config.llm_model_id
    vision_url = config.llm_vision_base_url or config.llm_base_url
    vision_key = config.llm_vision_api_key or config.llm_api_key

    if not config.llm_vision_model:
        logger.debug("[vlm-enhance] no vision model configured, skipping")
        return ocr_result

    llm = ChatOpenAI(
        model=vision_model,
        api_key=vision_key,
        base_url=vision_url,
        temperature=0.0,
        max_tokens=2000,  # batch multi-region output needs more tokens
    )

    # Batch all low-confidence crops into a single VLM call
    import cv2
    crops_b64: list[str] = []
    crop_indices: list[int] = []
    for idx, (bbox, text, conf) in low_conf:
        try:
            x1, y1 = int(bbox[0][0]), int(bbox[0][1])
            x2, y2 = int(bbox[2][0]), int(bbox[2][1])
            h, w = page_img.shape[:2]
            x1, y1 = max(0, x1 - 5), max(0, y1 - 5)
            x2, y2 = min(w, x2 + 5), min(h, y2 + 5)
            crop = page_img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            _, buf = cv2.imencode(".png", crop)
            crops_b64.append(base64.b64encode(buf.tobytes()).decode("utf-8"))
            crop_indices.append(idx)
        except Exception:
            continue

    if not crops_b64:
        return ocr_result

    # Build multi-image prompt
    image_parts = []
    region_labels = []
    for i in range(len(crops_b64)):
        image_parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{crops_b64[i]}"},
        })
        region_labels.append(f"[{i}]")

    prompt = (
        f"这是同一页内{len(crops_b64)}个低质量OCR区域的裁图。\n"
        "请按编号逐个识别每个区域，输出格式：\n"
        "[0] 识别结果\n[1] 识别结果\n...\n"
        "如果包含数学公式，用LaTeX（行内$...$，块级$$...$$）。\n"
        "只输出编号和内容，不要加解释。"
    )

    msg = HumanMessage(content=[{"type": "text", "text": prompt}] + image_parts)
    # Assigned before the try: the failure path below reads it, and a VLM error
    # used to raise UnboundLocalError instead of just skipping the enhancement.
    enhanced_count = 0
    try:
        resp = llm.invoke([msg])
        vlm_output = resp.content.strip() if hasattr(resp, "content") else str(resp).strip()

        # Parse batched response: [N] text
        import re as _re
        parsed = {}
        pattern = _re.compile(r'\[(\d+)\]\s*(.*?)(?=\[\d+\]|\Z)', _re.DOTALL)
        for m in pattern.finditer(vlm_output):
            idx_str = m.group(1)
            text = m.group(2).strip()
            if idx_str.isdigit() and text:
                parsed[int(idx_str)] = text

        for batch_i, orig_idx in enumerate(crop_indices):
            vlm_text = parsed.get(batch_i, "").strip()
            if vlm_text:
                ocr_result[orig_idx] = (ocr_result[orig_idx][0], vlm_text, 0.7)
                enhanced_count += 1

    except Exception as e:
        logger.warning("[vlm-enhance] batch VLM failed: %s", e)

    if enhanced_count > 0:
        logger.info("[vlm-enhance] %s p%d: enhanced %d/%d low-confidence regions",
                     doc_name, page_num, enhanced_count, len(low_conf))

    return ocr_result


def _parse_pdf_unstructured(
    filepath: Path,
    start_page: int = 1,
    end_page: int = 20,
) -> Document:
    """Parse scanned PDF pages with OCR engine + VLM enhancement. 3-page concurrent."""
    try:
        import fitz
    except ImportError:
        logger.warning("[OCR] pymupdf not available")
        return Document(filepath.name, "", 0, {"parser": "ocr_error"})

    try:
        import numpy as np, cv2
    except ImportError:
        logger.warning("[OCR] numpy/cv2 not installed")
        return Document(filepath.name, "", 0, {"parser": "ocr_error"})

    try:
        from .ocr import get_ocr_engine
        ocr = get_ocr_engine()
        ocr.preload()

        import time as _time, concurrent.futures
        _t0 = _time.time()
        doc = fitz.open(str(filepath))
        total = len(doc)
        _start = max(0, start_page - 1)
        _end = min(end_page, total)
        page_count = _end - _start
        OCR_WORKERS = 3

        # Per-page state for deferred VLM enhancement
        _page_ocr_results: dict[int, list] = {}   # page_idx -> raw OCR result
        _page_images: dict[int, object] = {}       # page_idx -> rendered image
        _pages_with_low_conf: list[int] = []       # page indices needing VLM
        _saved_page_images: dict[int, str] = {}    # page_idx -> stored JPEG path

        _img_dir = _ensure_image_dir(filepath)

        def _process_page(i: int):
            """OCR one page and keep its rendered image for later visual QA."""
            try:
                pix = doc[i].get_pixmap(dpi=200)
                img = np.frombuffer(pix.tobytes("png"), dtype=np.uint8)
                img = cv2.imdecode(img, cv2.IMREAD_COLOR)

                # P0: preserve the page itself. OCR is lossy for figures,
                # tables and formulas; the pixels are the fallback evidence
                # that the QA path can send to a vision model on demand.
                page_path = _img_dir / f"page{i + 1}.jpg"
                try:
                    pix.save(str(page_path), jpg_quality=85)
                    _saved_page_images[i] = str(page_path)
                except Exception as e:
                    logger.debug("[OCR] page %d image save failed: %s", i + 1, e)

                result = ocr.recognize(img)

                # Engine decides which regions need VLM (confidence + formula heuristics)
                low_conf = [
                    (j, r) for j, r in enumerate(result)
                    if ocr.needs_vlm(r[1], r[2])
                ]
                if low_conf:
                    _page_ocr_results[i] = result
                    _page_images[i] = img
                    _pages_with_low_conf.append(i)

                text = "".join(r[1] for r in result)
                return (i, text.strip() if text.strip() else None)
            except Exception as e:
                logger.warning("[OCR] page %d failed: %s", i + 1, e)
                return (i, None)

        logger.info("[OCR] %d pages, %d workers (engine=%s)", page_count, OCR_WORKERS,
                     type(ocr).__name__)
        results: dict[int, str] = {}
        pages_done = 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=OCR_WORKERS) as ex:
            futures = {ex.submit(_process_page, i): i for i in range(_start, _end)}
            for future in concurrent.futures.as_completed(futures):
                i, text = future.result()
                pages_done += 1
                if text:
                    results[i] = text
                if pages_done % 5 == 0:
                    logger.info("[OCR] %d/%d pages in %.1fs",
                                 pages_done, page_count, _time.time() - _t0)

        # -- Phase 2: VLM enhancement (IO-bound, high concurrency) --
        _vlm_enabled = os.environ.get("VLM_ENHANCE", "1") != "0"
        if _pages_with_low_conf and _vlm_enabled:
            _vlm_t0 = _time.time()
            VLM_WORKERS = 8  # network IO, not CPU -- many concurrent calls OK

            def _enhance_one_page(i: int):
                try:
                    enhanced = _vlm_enhance_ocr(
                        _page_ocr_results[i], _page_images[i],
                        filepath.name, i + 1,
                        confidence_threshold=ocr.vlm_threshold,
                    )
                    return (i, "".join(r[1] for r in enhanced))
                except Exception as e:
                    logger.warning("[OCR] VLM enhance page %d failed: %s", i + 1, e)
                    return (i, results.get(i, ""))

            logger.info("[OCR] VLM enhancing %d pages with low-confidence regions "
                         "(%d concurrent workers)",
                         len(_pages_with_low_conf), VLM_WORKERS)
            with concurrent.futures.ThreadPoolExecutor(max_workers=VLM_WORKERS) as vlm_ex:
                vlm_futures = [
                    vlm_ex.submit(_enhance_one_page, i)
                    for i in _pages_with_low_conf
                ]
                for f in concurrent.futures.as_completed(vlm_futures):
                    i, enhanced_text = f.result()
                    if enhanced_text:
                        results[i] = enhanced_text

            logger.info("[OCR] VLM enhancement done in %.1fs (%d pages)",
                         _time.time() - _vlm_t0, len(_pages_with_low_conf))

        doc.close()
        elapsed = _time.time() - _t0
        text_pages = [i for i in sorted(results) if results[i]]
        all_text = [results[i] for i in text_pages]
        content = "\n\n".join(all_text)

        # Character spans let the chunker attach page numbers and page-image
        # paths to the text chunks it creates. Without them a retrieved
        # paragraph cannot be traced back to the scanned page it came from.
        page_spans: list[dict] = []
        cursor = 0
        for pos, i in enumerate(text_pages):
            page_text = results[i]
            start = cursor
            end = start + len(page_text)
            page_spans.append({
                "page": i + 1,
                "start": start,
                "end": end,
                "image_path": _saved_page_images.get(i, ""),
            })
            cursor = end + (2 if pos < len(text_pages) - 1 else 0)

        page_images = [
            {"page": i + 1, "path": path}
            for i, path in sorted(_saved_page_images.items())
        ]
        logger.info("[OCR] pages %d-%d: %d/%d pages, %.1fs, %d chars, %d page images",
                     start_page, end_page, pages_done, page_count, elapsed,
                     len(content), len(page_images))

        return Document(
            filename=filepath.name, content=content, page_count=total,
            metadata={
                "format": "pdf", "parser": "ocr",
                "ocr_engine": getattr(ocr, "__name__", type(ocr).__name__),
                "dpi": 200, "elapsed_s": round(elapsed, 1),
                "page_spans": page_spans,
                "page_images": page_images,
            },
        )

    except Exception as e:
        logger.error("[OCR] OCR failed: %s", e)
        return Document(filepath.name, "", 0, {"parser": "ocr_error"})

def _clean_page_lines(
    page_lines: list[str],
    all_pages: list[list[str]],
    header_threshold: float = 0.6,
) -> list[str]:
    """Clean extracted text lines from a single PDF page.

    1. Remove control characters / null bytes
    2. Fix hyphenation breaks (word- at end of line)
    3. Remove repeated headers/footers (same line on >60% of pages)
    4. Normalize whitespace
    """
    import re

    # ── Build header/footer signature ──
    # Lines that appear (near-identically) on most pages are headers/footers.
    if len(all_pages) >= 5:
        from collections import Counter
        line_freq: Counter = Counter()
        for pl in all_pages:
            # Deduplicate within a page (same line can repeat in body)
            seen_on_page = set()
            for ln in pl:
                key = ln[:40]  # first 40 chars as signature
                if key not in seen_on_page:
                    line_freq[key] += 1
                    seen_on_page.add(key)
        n_pages = len(all_pages)
        header_sigs: set[str] = {
            sig for sig, count in line_freq.items()
            if count >= n_pages * header_threshold and len(sig) >= 3
        }
    else:
        header_sigs = set()

    cleaned: list[str] = []
    i = 0
    while i < len(page_lines):
        ln = page_lines[i]

        # 1. Strip control chars (keep printable CJK + ASCII)
        ln = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]', '', ln)

        # 2. Skip header/footer lines
        if header_sigs and ln[:40] in header_sigs:
            i += 1
            continue

        # 3. Fix hyphenation: line ends with '-' and next line continues
        if ln.endswith('-') and i + 1 < len(page_lines):
            next_ln = page_lines[i + 1]
            # Only merge if next line starts with lowercase letter (English hyphen)
            if next_ln and next_ln[0].islower():
                ln = ln[:-1] + next_ln
                i += 1  # skip next line

        # 4. Skip lines that are just numbers (page numbers)
        if re.match(r'^\s*\d{1,4}\s*$', ln):
            i += 1
            continue

        if ln.strip():
            cleaned.append(ln)
        i += 1

    return cleaned


def _parse_pdf_pymupdf_raw(
    filepath: Path,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
) -> Document:
    """Extract embedded text via pymupdf (fast, no OCR)."""
    try:
        import fitz
    except ImportError:
        logger.warning("pymupdf not available, falling back to PyPDF2")
        return _parse_pdf_pypdf2(filepath, max_pages)

    doc = fitz.open(str(filepath))
    total = len(doc)
    # Determine page range to extract
    if page_range:
        start = max(1, page_range[0]) - 1  # 1-indexed → 0-indexed
        end = min(page_range[1], total)
    elif max_pages:
        start, end = 0, min(max_pages, total)
    else:
        start, end = 0, total
    raw_pages: list[list[str]] = []  # page → list of lines

    for page in doc[start:end]:
        text = page.get_text("text")
        if not text or not text.strip():
            continue
        # Split into lines, strip each
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if lines:
            raw_pages.append(lines)

    doc.close()

    if not raw_pages:
        return Document(
            filename=filepath.name, content="", page_count=total,
            metadata={"format": "pdf", "pages": total, "pages_parsed": 0, "parser": "pymupdf"},
        )

    # ── Cleaning pass ──
    cleaned_pages: list[str] = []
    for page_lines in raw_pages:
        cleaned_lines = _clean_page_lines(page_lines, raw_pages)
        if cleaned_lines:
            cleaned_pages.append("\n".join(cleaned_lines))

    content = "\n\n".join(cleaned_pages)
    return Document(
        filename=filepath.name,
        content=content,
        page_count=total,
        metadata={
            "format": "pdf", "pages": total,
            "pages_parsed": len(cleaned_pages), "parser": "pymupdf",
        },
    )


# ── Image extraction from digital PDFs ──────────────────────────────


def _safe_image_stem(filepath: Path) -> str:
    """Filesystem-safe folder name for a document's extracted images.

    Windows silently strips trailing spaces/dots when creating a directory,
    then fails to open the unnormalised path later. Uploaded files such as
    ``book .pdf`` would otherwise save no page images at all.
    """
    stem = filepath.stem.strip().rstrip(" .")
    for ch in '<>:"/\\|?*':
        stem = stem.replace(ch, "_")
    return stem or "document"


def _image_owner_namespace(filepath: Path) -> str:
    """Owner directory for a file uploaded through the API, else "".

    Uploads live in ``uploads/<owner_id>/<filename>``. Reusing that segment
    as an image namespace keeps two users' ``book.pdf`` figures apart without
    threading an owner argument through every parser.
    """
    uploads_root = Path(__file__).resolve().parent.parent.parent / "uploads"
    try:
        rel = filepath.resolve().relative_to(uploads_root.resolve())
    except (OSError, ValueError):
        return ""
    return rel.parts[0] if len(rel.parts) >= 2 else ""


def _ensure_image_dir(filepath: Path) -> Path:
    """Create and return the image storage directory for a document."""
    namespace = _image_owner_namespace(filepath)
    base = Path(__file__).resolve().parent.parent.parent / "storage" / "images"
    img_dir = base / namespace / _safe_image_stem(filepath) if namespace else (
        base / _safe_image_stem(filepath)
    )
    img_dir.mkdir(parents=True, exist_ok=True)
    return img_dir


def _find_caption_by_proximity(
    page_text_lines: list[tuple[str, tuple]], img_bbox: tuple,
) -> str:
    """Find the caption text closest to an image block on a page.

    Looks for text directly below the image (within 200px, horizontally
    overlapping). Returns the closest match, or empty string if none found.

    Args:
        page_text_lines: List of (text, bbox) tuples from text blocks.
        img_bbox: (x0, y0, x1, y1) of the image block.

    Returns:
        Caption text if found, empty string otherwise.
    """
    img_bottom = img_bbox[3]  # y1 of image
    candidates = []
    for text, line_bbox in page_text_lines:
        line_top = line_bbox[1]
        # Caption is directly below the image, typically within 200px
        gap = line_top - img_bottom
        if 0 <= gap <= 200:
            # Check horizontal overlap: caption should be roughly aligned
            if line_bbox[0] <= img_bbox[2] and line_bbox[2] >= img_bbox[0]:
                candidates.append((gap, text))
    if candidates:
        candidates.sort(key=lambda x: x[0])  # closest first
        return candidates[0][1]
    return ""


def _extract_pdf_images(
    filepath: Path,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
) -> list[ImageElement]:
    """Extract embedded images from a digital PDF.

    Uses pymupdf to locate image xrefs and ``get_text("dict")`` to find
    image bounding boxes and nearby captions. Saves images to
    ``storage/images/{doc_name}/``.

    Returns empty list for PDFs with no embedded images or on error.
    """
    try:
        import fitz
    except ImportError:
        return []

    doc = fitz.open(str(filepath))
    total = len(doc)
    if page_range:
        start = max(1, page_range[0]) - 1
        end = min(page_range[1], total)
    elif max_pages:
        start, end = 0, min(max_pages, total)
    else:
        start, end = 0, total

    img_dir = _ensure_image_dir(filepath)
    images: list[ImageElement] = []

    try:
        for page_idx in range(start, end):
            page = doc[page_idx]

            # Collect text lines with bboxes for caption matching
            blocks = page.get_text("dict")["blocks"]
            page_text_lines: list[tuple[str, tuple]] = []
            page_image_blocks: list[dict] = []

            for block in blocks:
                if block["type"] == 0:  # text block
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        text = "".join(s.get("text", "") for s in spans)
                        if text.strip():
                            page_text_lines.append((text.strip(), line["bbox"]))
                elif block["type"] == 1:  # image block
                    page_image_blocks.append(block)

            if not page_image_blocks:
                continue

            # Get all image xrefs on this page
            page_images = page.get_images(full=True)
            if not page_images:
                continue

            # Match image blocks to xrefs by order (both in document order)
            for img_idx, img_block in enumerate(page_image_blocks):
                if img_idx >= len(page_images):
                    break
                xref = page_images[img_idx][0]
                try:
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    ext = base_image["ext"]  # "png", "jpeg", etc.

                    img_filename = f"page{page_idx + 1}_img{img_idx}.{ext}"
                    img_path = img_dir / img_filename
                    img_path.write_bytes(image_bytes)

                    bbox = img_block["bbox"]
                    caption = _find_caption_by_proximity(page_text_lines, bbox)

                    images.append(ImageElement(
                        image_path=str(img_path),
                        caption=caption,
                        metadata={
                            "page": page_idx + 1,
                            "xref": xref,
                            "bbox": list(bbox),
                            "size_bytes": len(image_bytes),
                        },
                    ))
                except Exception as e:
                    logger.debug(
                        "[img-extract] xref=%d page=%d: %s", xref, page_idx + 1, e,
                    )
    finally:
        doc.close()

    return images


# ── Table extraction from digital PDFs ──────────────────────────────


def _table_to_markdown(rows: list[list[str]]) -> str:
    """Convert table rows (list of lists) to pipe-format markdown.

    Args:
        rows: First row is treated as header.

    Returns:
        Markdown pipe-table string.
    """
    if not rows:
        return ""
    # Clean cells: replace newlines and pipes
    cleaned = []
    for row in rows:
        cleaned.append([
            str(cell).replace("\n", " ").replace("|", "\\|").strip()
            for cell in row
        ])
    # Normalize column count (pad short rows)
    max_cols = max(len(r) for r in cleaned) if cleaned else 0
    if max_cols == 0:
        return ""
    for row in cleaned:
        while len(row) < max_cols:
            row.append("")

    header = cleaned[0]
    body = cleaned[1:] if len(cleaned) > 1 else []

    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("| " + " | ".join(["---"] * max_cols) + " |")
    for row in body:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _extract_pdf_tables(
    filepath: Path,
    max_pages: int | None = None,
    page_range: tuple[int, int] | None = None,
) -> list[TableElement]:
    """Extract tables from a digital PDF using pymupdf ``find_tables()``.

    Converts each table to markdown pipe-table format. Matches captions
    by text proximity above or below the table bbox.

    Returns empty list for PDFs with no tables or on error.
    """
    try:
        import fitz
    except ImportError:
        return []

    doc = fitz.open(str(filepath))
    total = len(doc)
    if page_range:
        start = max(1, page_range[0]) - 1
        end = min(page_range[1], total)
    elif max_pages:
        start, end = 0, min(max_pages, total)
    else:
        start, end = 0, total

    tables: list[TableElement] = []

    try:
        for page_idx in range(start, end):
            page = doc[page_idx]

            # Collect text lines for caption matching
            blocks = page.get_text("dict")["blocks"]
            page_text_lines: list[tuple[str, tuple]] = []
            for block in blocks:
                if block["type"] == 0:
                    for line in block.get("lines", []):
                        spans = line.get("spans", [])
                        text = "".join(s.get("text", "") for s in spans)
                        if text.strip():
                            page_text_lines.append((text.strip(), line["bbox"]))

            # Find tables on this page
            found = page.find_tables()
            if not found or not found.tables:
                continue

            for tab in found.tables:
                try:
                    rows = tab.extract()
                    if not rows or len(rows) < 2:  # need at least header + 1 row
                        continue

                    markdown = _table_to_markdown(rows)
                    if not markdown:
                        continue

                    bbox = tab.bbox
                    # Caption: look above AND below the table
                    caption = _find_caption_by_proximity(page_text_lines, bbox)
                    if not caption:
                        # Also try above the table (look for text just above)
                        above_bbox = (bbox[0], max(0, bbox[1] - 200), bbox[2], bbox[1])
                        caption = _find_caption_by_proximity(page_text_lines, above_bbox)

                    tables.append(TableElement(
                        markdown=markdown,
                        caption=caption,
                        metadata={
                            "page": page_idx + 1,
                            "bbox": list(bbox),
                            "rows": len(rows),
                            "cols": len(rows[0]) if rows else 0,
                        },
                    ))
                except Exception as e:
                    logger.debug(
                        "[table-extract] page=%d: %s", page_idx + 1, e,
                    )
    finally:
        doc.close()

    return tables


# PDF outline (bookmark) chapter selection. Titles that match a chapter/
# part/lesson prefix are strong evidence that a level is the chapter level;
# section numbering ("第X节", "1.1") is deliberately NOT matched so a finer
# outline level cannot win just because it has more entries.
_PDF_TOC_CHAPTER_RE = re.compile(
    r"^(?:第\s*[零〇一二三四五六七八九十百千\d]+\s*[章篇部课讲]"
    r"|(?:Chapter|Part|Lesson|Unit)\s+\d+)",
    re.IGNORECASE,
)

# Navigation entries that are not document body.
_PDF_TOC_SKIP_TITLES = {
    "封面", "封底", "书名页", "扉页", "版权", "版权页", "目录", "目录页",
    "contents", "content", "tableofcontents", "index", "索引",
    "cover", "titlepage", "copyright", "copyrightpage",
}
# Front matter only (no back matter such as 封底 / index): used to detect
# outlines whose page numbers are printed rather than physical.
_PDF_TOC_FRONT_MATTER = {
    "封面", "书名页", "扉页", "版权", "版权页", "目录", "目录页",
    "contents", "content", "tableofcontents",
    "cover", "titlepage", "copyright", "copyrightpage",
}

# Upper bound on chapters taken from one outline (outlines can be huge).
_PDF_TOC_MAX_CHAPTERS = 200


def _pdf_toc_title_key(title: str) -> str:
    return re.sub(r"\s+", "", title or "").lower()


def _toc_pattern_ratio(items: list[dict]) -> float:
    if not items:
        return 0.0
    hits = sum(1 for e in items if _PDF_TOC_CHAPTER_RE.match(e["title"]))
    return hits / len(items)


def _select_pdf_outline_chapters(
    toc: list[list], total_pages: int,
) -> tuple[list[dict], int]:
    """Pick one outline level as the chapter level and compute page ranges.

    pymupdf returns physical (1-based) page numbers, so no TOC offset is
    needed for these ranges.

    Level choice, in order:
      1. a level with chapter-like titles and a sane entry count (prefer the
         one with more entries — chapters outnumber parts);
      2. otherwise the shallowest level, i.e. the author's top structure.

    Returns ``(chapters, level)``; ``chapters`` is empty when the outline is
    missing, too coarse, or unreadable.
    """
    entries: list[dict] = []
    for level, title, page in toc:
        try:
            level, page = int(level), int(page)
        except (TypeError, ValueError):
            continue
        title = (title or "").strip()
        if not title or not (0 < page <= total_pages):
            continue
        if _pdf_toc_title_key(title) in _PDF_TOC_SKIP_TITLES:
            continue
        entries.append({"title": title, "level": level, "page": page})

    if len(entries) < 2:
        return [], 0

    # Outline pages are normally physical. A front-matter entry (cover /
    # contents) listed at or after the first body chapter means the bookmarks
    # were probably built from *printed* page numbers, which cannot be used
    # without an offset — leave those PDFs to the VLM path.
    headline_pages: list[int] = []
    for _level, _title, _page in toc:
        try:
            _page = int(_page)
        except (TypeError, ValueError):
            continue
        if _page > 0 and _pdf_toc_title_key((_title or "").strip()) in _PDF_TOC_FRONT_MATTER:
            headline_pages.append(_page)
    first_page = min(e["page"] for e in entries)
    if headline_pages and max(headline_pages) >= first_page:
        logger.info(
            "[parser] PDF outline looks like printed page numbers "
            "(front matter at %d >= first chapter at %d); ignoring outline",
            max(headline_pages), first_page,
        )
        return [], 0

    by_level: dict[int, list[dict]] = {}
    for e in entries:
        by_level.setdefault(e["level"], []).append(e)
    multi = {lvl: lst for lvl, lst in by_level.items() if len(lst) >= 2}
    if not multi:
        return [], 0

    patterned = {
        lvl: lst for lvl, lst in multi.items()
        if len(lst) <= _PDF_TOC_MAX_CHAPTERS and _toc_pattern_ratio(lst) >= 0.5
    }
    if patterned:
        level = max(patterned, key=lambda lvl: (len(patterned[lvl]), -lvl))
    else:
        level = min(multi)

    chosen = sorted(by_level[level], key=lambda e: e["page"])
    # Several entries can share a page (e.g. chapter heading + first section).
    deduped: list[dict] = []
    seen_pages: set[int] = set()
    for e in chosen:
        if e["page"] in seen_pages:
            continue
        seen_pages.add(e["page"])
        deduped.append(e)
    deduped = deduped[:_PDF_TOC_MAX_CHAPTERS]
    if len(deduped) < 2:
        return [], 0

    chapters: list[dict] = []
    for i, e in enumerate(deduped):
        end = deduped[i + 1]["page"] - 1 if i + 1 < len(deduped) else total_pages
        chapters.append({
            "title": e["title"],
            "level": 1,
            "outline_level": e["level"],
            "start_page": e["page"],
            "end_page": max(end, e["page"]),
        })
    return chapters, level


def _parse_pdf_toc(filepath: Path) -> Document | None:
    """Extract the PDF's built-in table of contents (outline) via pymupdf.

    Many textbooks embed chapter bookmarks. Reading them is instant, needs
    no OCR/VLM and yields physical page numbers, so it is the cheapest
    chapter source for both digital and scanned PDFs.

    Returns a Document with ``metadata["pdf_toc_chapters"]`` (title + page
    range per chapter), or None if the PDF has no usable outline.
    """
    try:
        import fitz
    except ImportError:
        return None

    try:
        with fitz.open(str(filepath)) as doc:
            toc = doc.get_toc(simple=True)  # list of [level, title, page]
            total_pages = len(doc)

        if not toc:
            return None

        chapters, level = _select_pdf_outline_chapters(toc, total_pages)
        if not chapters:
            logger.info(
                "[parser] PDF outline present (%d entries) but no usable chapter level",
                len(toc),
            )
            return None

        content = "【PDF 内置目录】\n\n" + "\n".join(
            f"{c['title']} (第{c['start_page']}-{c['end_page']}页)"
            for c in chapters
        )
        logger.info(
            "[parser] PDF outline: %d chapters from level %d (%d entries, %d pages)",
            len(chapters), level, len(toc), total_pages,
        )
        return Document(
            filename=filepath.name,
            content=content,
            page_count=total_pages,
            metadata={
                "format": "pdf",
                "parser": "pymupdf_toc",
                "pdf_toc_entries": len(toc),
                "pdf_toc_level": level,
                "pdf_toc_chapters": chapters,
            },
        )
    except Exception as e:
        logger.warning("[parser] PDF outline extraction failed: %s", e)
        return None


def _parse_pdf_pypdf2(filepath: Path, max_pages: int | None = None) -> Document:
    """Legacy PyPDF2 parser kept as fallback."""
    try:
        from PyPDF2 import PdfReader
    except ImportError:
        raise ImportError("PyPDF2 not installed. Run: pip install PyPDF2")
    
    reader = PdfReader(str(filepath))
    total = len(reader.pages)
    limit = min(max_pages, total) if max_pages else total
    pages: list[str] = []
    for page in reader.pages[:limit]:
        text = page.extract_text()
        if text:
            pages.append(text)
    
    content = "\n\n".join(pages)
    return Document(
        filename=filepath.name,
        content=content,
        page_count=total,
        metadata={"format": "pdf", "pages": total, "pages_parsed": len(pages), "parser": "pypdf2"},
    )


# ── DOCX structure detection ────────────────────────────────────────
# DOCX has no fixed page numbers: pages are computed by the word processor
# at render time from paper size, margins and fonts. The durable structure
# lives in paragraph styles / outline levels, with short bold lines set in a
# heading typeface (黑体 etc.) as a heuristic fallback.

_HEADING_FONT_NAMES = {
    "黑体", "simhei", "heiti", "微软雅黑", "microsoft yahei",
    "思源黑体", "source han sans", "noto sans cjk sc", "方正黑体",
}

_DOCX_NOISE_RE = re.compile(
    r"^(?:(?:图|表|式|公式|Fig\.?|Figure|Table|例|例题|习题|注|说明)\s*[\d一二三四五六七八九十（(]"
    r"|\d+(?:\.\d+)+)"                       # 正文中的 1.1 / 1.1.1 编号
)
_DOCX_SENTENCE_END_RE = re.compile(r"[。！？!?；;，,、：:]$")
_DOCX_CHAPTER_RE = re.compile(
    r"^(?:第\s*[零〇一二三四五六七八九十百千\d]+\s*[章篇部课讲]"
    r"|Chapter\s+\d+|Part\s+\d+)",
    re.IGNORECASE,
)
# Chapter markers strong enough to define the chapter level on their own
# (parts are excluded: chapters usually outnumber parts).
_DOCX_STRONG_CHAPTER_RE = re.compile(
    r"^(?:第\s*[零〇一二三四五六七八九十百千\d]+\s*[章课讲]"
    r"|Chapter\s+\d+)",
    re.IGNORECASE,
)

# Multi-level numbering used as headings: "8.1", "8.1.1", "8.1.1.1".
# Some teachers format headings only with numbering (no Heading style, no
# bold), so the dot depth is the most reliable chapter signal in such files.
_DOCX_NUMBERED_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){1,3})(.*)$")
# Body prose often starts with a section reference ("8.1 节介绍了…").
# Only section-reference words are rejected: titles may legitimately start
# with characters such as 对/在/从 ("8.13.1 对话系统的发展").
_DOCX_NUMBER_REFERENCE_RE = re.compile(r"^(?:节|章节|小节|部分|章)")
# Standalone level labels that sit between headings, not headings themselves.
_DOCX_LABEL_RE = re.compile(r"^(?:[一二三四五六七八九十]级)?知识单元$|^知识点$")


def _docx_numbered_heading(text: str) -> int | None:
    """Return the outline depth of a numbered heading, or None.

    ``"8.1 LA 词法分析"`` → 2, ``"8.1.1 词形态分析"`` → 3. A bare number
    (``"8.5"``) is not a heading: it has no title to show or split on.
    """
    if len(text) > 60 or "。" in text or _DOCX_SENTENCE_END_RE.search(text):
        return None
    m = _DOCX_NUMBERED_RE.match(text)
    if not m:
        return None
    number = m.group(1)
    rest = m.group(2).lstrip(" 　.．、")
    if not re.search(r"[A-Za-z一-鿿]", rest):
        return None
    if _DOCX_NUMBER_REFERENCE_RE.match(rest):
        return None
    return number.count(".") + 1


def _iter_styles(style):
    """Walk a style's based-on chain (style → base_style → ...)."""
    seen = set()
    while style is not None and id(style) not in seen:
        seen.add(id(style))
        yield style
        style = style.base_style


def _style_heading_level(style) -> int | None:
    """Resolve a paragraph style to an outline level (1-based)."""
    for st in _iter_styles(style):
        element = getattr(st, "element", None)
        ppr = getattr(element, "pPr", None) if element is not None else None
        if ppr is not None and ppr.outlineLvl is not None:
            lvl = int(ppr.outlineLvl.val) + 1
            if 1 <= lvl <= 9:
                return lvl
        name = (getattr(st, "name", "") or "").strip().lower()
        style_id = (getattr(st, "style_id", "") or "").strip().lower()
        m = (re.match(r"^(?:heading|标题)\s*([1-9])$", name)
             or re.match(r"^heading([1-9])$", style_id))
        if m:
            return int(m.group(1))
    return None


def _run_east_asia_font(run) -> str:
    """Read the East Asian font name from <w:rFonts w:eastAsia="...">."""
    try:
        rpr = run._element.rPr
        if rpr is None or rpr.rFonts is None:
            return ""
        from docx.oxml.ns import qn
        return (rpr.rFonts.get(qn("w:eastAsia")) or "").strip()
    except Exception:
        return ""


def _run_bold(run) -> bool | None:
    """Run-level bold, resolving inheritance through the style chain."""
    if run.bold is not None:
        return bool(run.bold)
    style = getattr(run, "style", None)
    if style is not None:
        for st in _iter_styles(style):
            font = getattr(st, "font", None)
            if font is not None and font.bold is not None:
                return bool(font.bold)
    return None


def _docx_paragraph_level(para) -> tuple[int | None, str]:
    """Return (level, source) for a paragraph's structural level."""
    ppr = para._p.pPr
    if ppr is not None and ppr.outlineLvl is not None:
        lvl = int(ppr.outlineLvl.val) + 1
        if 1 <= lvl <= 9:
            return lvl, "outline"
    lvl = _style_heading_level(para.style)
    if lvl:
        return lvl, "style"
    return None, ""


def _docx_paragraph_is_bold_heading(para, text: str) -> bool:
    """Heuristic: a short line that is entirely bold or uses a heading font."""
    if not text or len(text) > 60:
        return False
    if _DOCX_LABEL_RE.match(text):
        return False
    if _DOCX_SENTENCE_END_RE.search(text) or _DOCX_NOISE_RE.match(text):
        return False
    runs = [r for r in para.runs if r.text.strip()]
    if not runs:
        return False
    flags = [_run_bold(r) for r in runs]
    known = [f for f in flags if f is not None]
    all_bold = len(known) == len(runs) and all(known)
    if not all_bold and not any(f is False for f in flags):
        # Bold may be inherited from a paragraph style (custom heading style).
        for st in _iter_styles(para.style):
            font = getattr(st, "font", None)
            if font is not None and font.bold is True:
                all_bold = True
                break
    fonts = {_run_east_asia_font(r).lower() for r in runs}
    heading_font = any(f in _HEADING_FONT_NAMES for f in fonts if f)
    if not all_bold and not heading_font:
        return False
    # A paragraph with several full stops is body text, not a heading.
    return text.count("。") <= 1


def _select_docx_chapters(headings: list[dict]) -> list[dict]:
    """Pick the chapter level from styles, numbering, or bold formatting.

    Priority:
      1. explicit chapter markers (``第X章`` / ``Chapter N``);
      2. a coherent Heading-style top level (several unnumbered titles);
      3. multi-level numbering (``8.1`` …), normalized so the shallowest
         depth becomes the chapter level;
      4. whatever style level or bold heuristic is available.
    """
    if not headings:
        return []

    numbered = [h for h in headings if h["source"] == "number"]
    styled = [h for h in headings if h["source"] in ("style", "outline")]
    strong = [h for h in headings if _DOCX_STRONG_CHAPTER_RE.match(h["title"])]

    top: list[dict] = []
    if strong:
        top = strong
    else:
        style_top: list[dict] = []
        if styled:
            min_style = min(h["level"] for h in styled)
            style_top = [h for h in styled if h["level"] == min_style]

        # Styles may cover only part of the document (one styled heading
        # plus manually bolded ones), so merge styled and bold top-level
        # entries — but only when the styled titles are not numbered. A
        # numbered style entry means the styles are one-off formatting.
        unnumbered_style = [
            h for h in style_top if _docx_numbered_heading(h["title"]) is None
        ]
        if unnumbered_style:
            bold_top = [
                h for h in headings
                if h["source"] == "bold" and h["level"] == 1
            ]
            top = unnumbered_style + bold_top

        if not top and numbered:
            base = min(h["level"] for h in numbered)
            for h in numbered:
                h["level"] = h["level"] - base + 1
            top = [h for h in numbered if h["level"] == 1]

        if not top and style_top:
            top = style_top

        if not top and not styled:
            min_level = min(h["level"] for h in headings)
            top = [h for h in headings if h["level"] == min_level]

    # Too many bold lines usually means body emphasis leaked in — prefer
    # entries that look like real chapter titles.
    if len(top) > 60:
        patterned = [h for h in top if _DOCX_CHAPTER_RE.match(h["title"])]
        if len(patterned) >= 2:
            top = patterned

    seen, result = set(), []
    for h in sorted(top, key=lambda x: x["offset"]):
        key = (re.sub(r"\s+", "", h["title"]), h["offset"])
        if key in seen:
            continue
        seen.add(key)
        result.append(h)
    return result[:200]


# Figure captions in Chinese/English textbooks ("图 8-1 词法分析", "Figure 2.3").
# Used only to attach a nearby caption to an image; never treated as a heading.
_DOCX_CAPTION_RE = re.compile(
    r"^\s*(?:图|圖|Figure|Fig\.?|插图)\s*[0-9A-Za-z一二三四五六七八九十]",
    re.IGNORECASE,
)
_DOCX_CAPTION_HINT_RE = re.compile(r"(?:图|圖|Figure|Fig\.)", re.IGNORECASE)
_DOCX_SENTENCE_END_RE = re.compile(r"[。！？；.!?;，,：:]$")


def _docx_looks_like_caption(text: str) -> bool:
    if not text or len(text) > 120:
        return False
    if _DOCX_CAPTION_RE.match(text):
        return True
    # Short "xxx示意图" / "Figure overview" lines are captions too, but a
    # sentence ending in punctuation is body text.
    return (
        len(text) <= 80
        and bool(_DOCX_CAPTION_HINT_RE.search(text))
        and not _DOCX_SENTENCE_END_RE.search(text)
    )


def _docx_caption_for(paragraph_texts: list[str], index: int) -> str:
    """Return a short figure caption near the image at ``index``.

    Captions live either in the same paragraph as the inline image or in one
    of the next few paragraphs (subfigure labels like "(a)" are skipped).
    Body sentences are rejected by the length/punctuation heuristics.
    """
    candidates = [index, index + 1, index + 2, index + 3, index + 4, index - 1]
    for i in candidates:
        if not (0 <= i < len(paragraph_texts)):
            continue
        text = paragraph_texts[i].strip()
        if _docx_looks_like_caption(text):
            return text
    return ""


_DOCX_TABLE_CAPTION_RE = re.compile(
    r"^\s*(?:附\s*)?(?:续\s*)?(?:表|Table)\s*[0-9A-Za-z一二三四五六七八九十]",
    re.IGNORECASE,
)


def _docx_p_text(p_el, qn) -> str:
    """Plain text of a ``w:p`` element (all runs, including nested)."""
    return "".join(t.text or "" for t in p_el.iter(qn("w:t"))).strip()


def _docx_looks_like_table_caption(text: str) -> bool:
    return bool(text) and len(text) <= 120 and bool(
        _DOCX_TABLE_CAPTION_RE.match(text)
    )


def _docx_paragraph_context(
    doc,
    offset_by_paragraph: dict[int, int],
) -> tuple[list, list[str], list[int], dict[int, int]]:
    """Return body paragraphs with text and character offsets.

    ``offset_by_paragraph`` only covers top-level body paragraphs; paragraphs
    nested in tables inherit the offset of the last top-level paragraph so
    every element can still be assigned to a chapter.
    """
    from docx.oxml.ns import qn

    body_paragraphs = list(doc.element.body.iter(qn("w:p")))
    paragraph_texts: list[str] = []
    paragraph_offsets: list[int] = []
    index_by_id: dict[int, int] = {}
    cursor = 0
    for idx, p_el in enumerate(body_paragraphs):
        paragraph_texts.append(_docx_p_text(p_el, qn))
        cursor = offset_by_paragraph.get(id(p_el), cursor)
        paragraph_offsets.append(cursor)
        index_by_id[id(p_el)] = idx
    return body_paragraphs, paragraph_texts, paragraph_offsets, index_by_id


def _extract_docx_images(
    doc,
    filepath: Path,
    offset_by_paragraph: dict[int, int],
) -> list[ImageElement]:
    """Extract body images from a DOCX into ``storage/images/{stem}/``.

    Iterates the body XML (not just ``doc.paragraphs``) so images inside
    tables are included. The same image reused several times is saved once.
    Each element records the paragraph offset so the import pipeline can
    attach it to the right chapter.
    """
    from docx.oxml.ns import qn

    body_paragraphs, paragraph_texts, paragraph_offsets, _ = _docx_paragraph_context(
        doc, offset_by_paragraph,
    )
    if not body_paragraphs:
        return []

    has_images = any(p_el.find(".//" + qn("a:blip")) is not None
                     for p_el in body_paragraphs)
    if not has_images:
        return []

    img_dir = _ensure_image_dir(filepath)
    images: list[ImageElement] = []
    seen_hashes: set[str] = set()

    for idx, p_el in enumerate(body_paragraphs):
        for blip in p_el.findall(".//" + qn("a:blip")):
            rid = blip.get(qn("r:embed")) or blip.get(qn("r:link"))
            if not rid:
                continue
            part = doc.part.related_parts.get(rid)
            if part is None or not str(getattr(part, "content_type", "")).startswith("image/"):
                continue
            try:
                blob = part.blob
            except Exception as e:
                logger.debug("[docx-img] %s: %s", rid, e)
                continue
            if not blob:
                continue

            digest = hashlib.md5(blob).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)

            ext = str(part.partname).rsplit(".", 1)[-1].lower()
            ext = re.sub(r"[^a-z0-9]", "", ext) or "bin"
            img_path = img_dir / f"p{idx}_{digest[:8]}.{ext}"
            try:
                img_path.write_bytes(blob)
            except Exception as e:
                logger.warning("[docx-img] failed to write %s: %s", img_path, e)
                continue

            images.append(ImageElement(
                image_path=str(img_path),
                caption=_docx_caption_for(paragraph_texts, idx),
                metadata={
                    "source": "docx",
                    "paragraph_index": idx,
                    "offset": paragraph_offsets[idx],
                    "size_bytes": len(blob),
                },
            ))

    return images


# ── DOCX tables ─────────────────────────────────────────────────────


def _docx_cell_text(tc, qn) -> str:
    """Visible text of a ``w:tc``; nested tables are folded in as text."""
    texts = [_docx_p_text(p, qn) for p in tc.iter(qn("w:p"))]
    return " ".join(t for t in texts if t)


def _docx_cell_span(tc, qn) -> int:
    """Horizontal merge width, so markdown columns stay aligned."""
    tc_pr = tc.find(qn("w:tcPr"))
    if tc_pr is None:
        return 1
    span = tc_pr.find(qn("w:gridSpan"))
    if span is None:
        return 1
    try:
        return max(1, int(span.get(qn("w:val")) or 1))
    except (TypeError, ValueError):
        return 1


def _docx_table_caption_for(body_children: list, index: int, qn) -> str:
    """Caption paragraph directly above (Chinese) or below (English) a table."""
    for i in (index - 1, index - 2, index + 1, index - 3):
        if not (0 <= i < len(body_children)):
            continue
        child = body_children[i]
        if child.tag != qn("w:p"):
            continue
        text = _docx_p_text(child, qn)
        if _docx_looks_like_table_caption(text):
            return text
    return ""


def _extract_docx_tables(
    doc,
    offset_by_paragraph: dict[int, int],
) -> list[TableElement]:
    """Extract body tables as markdown ``TableElement``s.

    Each table records the offset of the paragraph before it so the chapter
    splitter can assign it to the right chapter. Nested tables are folded
    into their cell text; fully empty rows are dropped.
    """
    from docx.oxml.ns import qn

    body_children = list(doc.element.body.iterchildren())

    # Character offset of each top-level body child. Tables sit between
    # paragraphs and inherit the offset reached so far.
    cursor = 0
    offset_by_child: dict[int, int] = {}
    for child in body_children:
        if child.tag == qn("w:p"):
            cursor = offset_by_paragraph.get(id(child), cursor)
        offset_by_child[id(child)] = cursor

    tables: list[TableElement] = []
    table_index = 0
    for pos, child in enumerate(body_children):
        if child.tag != qn("w:tbl"):
            continue
        rows: list[list[str]] = []
        for tr in child.findall(qn("w:tr")):
            row: list[str] = []
            for tc in tr.findall(qn("w:tc")):
                row.append(_docx_cell_text(tc, qn))
                row.extend([""] * (_docx_cell_span(tc, qn) - 1))
            if any(cell.strip() for cell in row):
                rows.append(row)
        current_index = table_index
        table_index += 1
        if not rows:
            continue

        markdown = _table_to_markdown(rows)
        if not markdown:
            continue
        tables.append(TableElement(
            markdown=markdown,
            caption=_docx_table_caption_for(body_children, pos, qn),
            metadata={
                "source": "docx",
                "offset": offset_by_child.get(id(child), 0),
                "table_index": current_index,
                "rows": len(rows),
                "cols": max(len(r) for r in rows),
            },
        ))
    return tables


# ── DOCX formulas (OMML → LaTeX) ─────────────────────────────────────

_OMML_SYMBOLS = {
    "∑": r"\sum", "∏": r"\prod", "∐": r"\coprod", "∫": r"\int",
    "∬": r"\iint", "∭": r"\iiint", "∮": r"\oint", "⋃": r"\bigcup",
    "⋂": r"\bigcap", "⋁": r"\bigvee", "⋀": r"\bigwedge",
    "∞": r"\infty", "∂": r"\partial", "∇": r"\nabla",
    "±": r"\pm", "∓": r"\mp", "×": r"\times", "÷": r"\div",
    "⋅": r"\cdot", "·": r"\cdot", "≤": r"\leq", "≥": r"\geq",
    "≠": r"\neq", "≈": r"\approx", "≡": r"\equiv", "≅": r"\cong",
    "∝": r"\propto", "∼": r"\sim", "→": r"\to", "←": r"\leftarrow",
    "↔": r"\leftrightarrow", "⇒": r"\Rightarrow", "⇐": r"\Leftarrow",
    "⇔": r"\Leftrightarrow", "↑": r"\uparrow", "↓": r"\downarrow",
    "∈": r"\in", "∉": r"\notin", "∋": r"\ni", "⊂": r"\subset",
    "⊆": r"\subseteq", "⊃": r"\supset", "⊇": r"\supseteq",
    "∪": r"\cup", "∩": r"\cap", "∅": r"\emptyset",
    "∀": r"\forall", "∃": r"\exists", "¬": r"\neg",
    "∧": r"\wedge", "∨": r"\vee", "⊕": r"\oplus", "⊗": r"\otimes",
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta",
    "ε": r"\epsilon", "ζ": r"\zeta", "η": r"\eta", "θ": r"\theta",
    "ι": r"\iota", "κ": r"\kappa", "λ": r"\lambda", "μ": r"\mu",
    "ν": r"\nu", "ξ": r"\xi", "π": r"\pi", "ρ": r"\rho",
    "σ": r"\sigma", "τ": r"\tau", "υ": r"\upsilon", "φ": r"\phi",
    "χ": r"\chi", "ψ": r"\psi", "ω": r"\omega", "Γ": r"\Gamma",
    "Δ": r"\Delta", "Θ": r"\Theta", "Λ": r"\Lambda", "Ξ": r"\Xi",
    "Π": r"\Pi", "Σ": r"\Sigma", "Φ": r"\Phi", "Ψ": r"\Psi",
    "Ω": r"\Omega",
    # Full-width punctuation and typographic operators common in Chinese
    # textbooks; LaTeX only accepts the ASCII forms.
    "，": ",", "、": ",", "；": ";", "：": ":",
    "（": "(", "）": ")", "［": "[", "］": "]",
    "∕": "/", "⋯": r"\cdots", "…": r"\ldots",
    "−": "-", "∗": "*", "′": "'", "″": "''", "°": r"^\circ",
}

_OMML_NARY = {
    "∑": r"\sum", "∏": r"\prod", "∐": r"\coprod", "∫": r"\int",
    "∬": r"\iint", "∭": r"\iiint", "∮": r"\oint", "⋃": r"\bigcup",
    "⋂": r"\bigcap", "⋁": r"\bigvee", "⋀": r"\bigwedge",
}

_OMML_FUNCTIONS = {
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos",
    "arctan", "sinh", "cosh", "tanh", "log", "ln", "lg", "exp",
    "lim", "max", "min", "sup", "inf", "det", "gcd", "mod",
}

_OMML_DELIMS = {
    "": ".", "(": "(", ")": ")", "[": "[", "]": "]",
    "{": r"\{", "}": r"\}", "|": "|", "‖": r"\|",
    "⟨": r"\langle", "⟩": r"\rangle", "〈": r"\langle", "〉": r"\rangle",
    "/": "/", "\\": r"\backslash",
}

_OMML_ACCENTS = {
    "̂": r"\hat", "ˆ": r"\hat", "̄": r"\bar", "̅": r"\bar",
    "⃗": r"\vec", "→": r"\vec", "̇": r"\dot", "̈": r"\ddot",
    "̃": r"\tilde", "́": r"\acute", "̀": r"\grave",
    "̌": r"\check", "̆": r"\breve",
}


def _omml_has_cjk(text: str) -> bool:
    return any("\u3400" <= ch <= "\u9fff" or "\uf900" <= ch <= "\ufaff"
               for ch in text)


def _omml_escape_text(text: str) -> str:
    """Escape literal text for a ``\\text{...}`` group."""
    repl = {
        "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}",
        "$": r"\$", "%": r"\%", "&": r"\&", "#": r"\#",
        "_": r"\_", "^": r"\^{}", "~": r"\~{}",
    }
    return "".join(repl.get(ch, ch) for ch in text)


def _omml_escape_math(text: str) -> str:
    """Convert a Word run to LaTeX math, mapping Unicode symbols."""
    out: list[str] = []
    for ch in text:
        if ch == "⁡":  # invisible function application (exp, sin, ...)
            continue
        if ch == "⁢":  # invisible times
            out.append(r"\times ")
        elif ch in _OMML_SYMBOLS:
            out.append(_OMML_SYMBOLS[ch] + " ")
        elif ch in "{}%#&$":
            out.append("\\" + ch)
        elif ch == "\\":
            out.append(r"\backslash ")
        elif ch == "_":
            out.append(r"\_")
        elif ch == "^":
            out.append(r"\^{}")
        elif ch == "~":
            out.append(r"\sim ")
        elif ch.isspace():
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def _omml_to_latex(node) -> str:
    """Best-effort OMML → LaTeX for a ``m:oMath`` / ``m:oMathPara`` node.

    Covers fractions, scripts, radicals, delimiters, n-ary operators,
    functions, limits, matrices, equation arrays, bars, accents and
    braces — the constructs produced by Word's equation editor. Unknown
    nodes are serialized through their children rather than dropped.
    """
    from docx.oxml.ns import qn

    def local(el) -> str:
        return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""

    def prop(node_, pr_name: str, val_name: str) -> str | None:
        pr = node_.find(qn(f"m:{pr_name}Pr"))
        if pr is None:
            return None
        val = pr.find(qn(f"m:{val_name}"))
        if val is None:
            return None
        return val.get(qn("m:val"))

    def child_latex(el, name: str) -> str:
        child = el.find(qn(f"m:{name}"))
        return rec(child) if child is not None else ""

    def base_latex(text: str) -> str:
        text = text.strip()
        if len(text) <= 1 or re.fullmatch(r"\\[A-Za-z]+", text):
            return text
        if text.startswith(r"\text{") and text.endswith("}"):
            return text
        return "{" + text + "}"

    def run_latex(el) -> str:
        text = "".join(t.text or "" for t in el.iter(qn("m:t")))
        if not text:
            return ""
        rpr = el.find(qn("m:rPr"))
        normal = rpr is not None and rpr.find(qn("m:nor")) is not None
        if normal or _omml_has_cjk(text):
            return r"\text{" + _omml_escape_text(text) + "}"
        # Word sometimes stores function names as plain runs ("sin", "exp")
        # rather than m:func nodes; render them upright.
        stripped = text.replace("⁡", "").strip()
        if stripped in _OMML_FUNCTIONS:
            return "\\" + stripped
        return _omml_escape_math(text)

    def rec(el) -> str:
        tag = local(el)
        if tag == "r":
            return run_latex(el)
        if tag == "t":
            return _omml_escape_math(el.text or "")
        if tag.endswith("Pr"):
            return ""

        if tag == "f":
            return (
                r"\frac{" + child_latex(el, "num") + "}{"
                + child_latex(el, "den") + "}"
            )
        if tag in ("sSup", "sSub", "sSubSup"):
            base = base_latex(child_latex(el, "e"))
            out = base
            if tag in ("sSub", "sSubSup"):
                out += "_{" + child_latex(el, "sub") + "}"
            if tag in ("sSup", "sSubSup"):
                out += "^{" + child_latex(el, "sup") + "}"
            return out
        if tag == "sPre":
            return (
                "{}_{" + child_latex(el, "sub") + "}^{"
                + child_latex(el, "sup") + "}" + base_latex(child_latex(el, "e"))
            )
        if tag == "rad":
            body = child_latex(el, "e")
            deg = child_latex(el, "deg")
            return r"\sqrt[" + deg + "]{" + body + "}" if deg else (
                r"\sqrt{" + body + "}"
            )
        if tag == "d":
            # OMML defaults: parentheses around the group, "|" between
            # multiple arguments — p(c|x), not p(c,x).
            beg = prop(el, "d", "begChr")
            end = prop(el, "d", "endChr")
            sep = prop(el, "d", "sepChr")
            beg = _OMML_DELIMS.get(beg, beg) if beg is not None else "("
            end = _OMML_DELIMS.get(end, end) if end is not None else ")"
            sep = sep if sep is not None else "|"
            inner = (" " + sep + " ").join(
                rec(c) for c in el if local(c) == "e"
            )
            return r"\left" + beg + inner + r"\right" + end
        if tag == "nary":
            chr_ = prop(el, "nary", "chr") or "∫"
            cmd = _OMML_NARY.get(chr_, r"\mathop{" + _omml_escape_math(chr_) + "}")
            out = cmd
            sub = child_latex(el, "sub")
            sup = child_latex(el, "sup")
            if sub:
                out += "_{" + sub + "}"
            if sup:
                out += "^{" + sup + "}"
            body = child_latex(el, "e")
            if body:
                out += " " + body
            return out
        if tag == "limLow":
            base = child_latex(el, "e").strip()
            lim = child_latex(el, "lim")
            if base in ("lim", r"\lim"):
                return r"\lim_{" + lim + "}"
            return r"\underset{" + lim + "}{" + base + "}"
        if tag == "limUpp":
            base = child_latex(el, "e").strip()
            lim = child_latex(el, "lim")
            return r"\overset{" + lim + "}{" + base + "}"
        if tag == "func":
            name = child_latex(el, "fName").strip()
            arg = child_latex(el, "e")
            if not re.fullmatch(
                r"\\[A-Za-z]+(?:_\{[^{}]*\}|\^\{[^{}]*\})*", name
            ):
                name = r"\operatorname{" + name + "}" if name else ""
            if not name:
                return arg
            return name + r"\left(" + arg + r"\right)"
        if tag == "m":
            rows: list[str] = []
            for mr in el.findall(qn("m:mr")):
                cells = [rec(c) for c in mr if local(c) == "e"]
                rows.append(" & ".join(cells))
            return r"\begin{matrix}" + r" \\ ".join(rows) + r"\end{matrix}"
        if tag == "eqArr":
            rows = [rec(c) for c in el if local(c) == "e"]
            return r"\begin{aligned}" + r" \\ ".join(rows) + r"\end{aligned}"
        if tag == "bar":
            body = child_latex(el, "e")
            pos = prop(el, "bar", "pos") or "bot"
            cmd = r"\overline" if pos == "top" else r"\underline"
            return cmd + "{" + body + "}"
        if tag == "acc":
            chr_ = prop(el, "acc", "chr") or "̂"
            cmd = _OMML_ACCENTS.get(chr_, r"\hat")
            return cmd + "{" + child_latex(el, "e") + "}"
        if tag == "groupChr":
            chr_ = prop(el, "groupChr", "chr") or "⏟"
            cmd = {
                "⏟": r"\underbrace", "⏞": r"\overbrace",
                "⏜": r"\overparen", "⏝": r"\underparen",
            }.get(chr_, r"\underbrace")
            return cmd + "{" + child_latex(el, "e") + "}"
        if tag in ("box", "borderBox", "phant"):
            return child_latex(el, "e")

        return "".join(rec(c) for c in el)

    return rec(node)


def _extract_docx_formulas(
    doc,
    offset_by_paragraph: dict[int, int],
) -> list[FormulaElement]:
    """Extract Word equations (OMML) as LaTeX formula elements.

    Display equations (inside ``m:oMathPara``) are marked ``display=True``;
    inline equations keep their paragraph/offset for chapter assignment.
    """
    from docx.oxml.ns import qn

    body = doc.element.body
    # Keep the paragraph proxies alive: their ``id()`` is the lookup key, and
    # lxml may recycle proxies once no Python reference remains.
    body_paragraphs, _, paragraph_offsets, index_by_id = _docx_paragraph_context(
        doc, offset_by_paragraph,
    )
    _ = body_paragraphs  # noqa: F841 — lifetime anchor for the id() map

    formulas: list[FormulaElement] = []
    for node in body.iter(qn("m:oMath")):
        latex = _omml_to_latex(node).strip()
        if not latex:
            continue
        p_el = next(node.iterancestors(qn("w:p")), None)
        p_idx = index_by_id.get(id(p_el), -1) if p_el is not None else -1
        offset = paragraph_offsets[p_idx] if p_idx >= 0 else 0
        # Check the ancestor directly: collecting element ids first is unsafe
        # because lxml may recycle a proxy's id() for another node.
        display = next(node.iterancestors(qn("m:oMathPara")), None) is not None
        formulas.append(FormulaElement(
            latex=latex,
            display=display,
            metadata={
                "source": "docx",
                "paragraph_index": p_idx,
                "offset": offset,
            },
        ))
    return formulas


def _parse_docx(filepath: Path) -> Document:
    try:
        from docx import Document as DocxDocument
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")

    doc = DocxDocument(str(filepath))
    all_paragraphs = list(doc.paragraphs)
    paragraphs = [p for p in all_paragraphs if p.text.strip()]

    parts: list[str] = []
    raw_headings: list[dict] = []
    offset_by_paragraph: dict[int, int] = {}
    pos = 0
    for p in all_paragraphs:
        text = p.text.strip()
        # Equation-only paragraphs have no paragraph text but still need an
        # offset, otherwise their formulas collapse onto the previous
        # paragraph's position and land in the wrong chapter.
        offset = pos
        if not text:
            # An equation/image-only paragraph sits between the preceding
            # text and the "\n\n" separator before the next paragraph. Its
            # position is exactly the next chapter's start offset, so nudge
            # it back to keep it in the chapter it visually belongs to.
            offset_by_paragraph[id(p._p)] = max(0, offset - 1)
            continue
        offset_by_paragraph[id(p._p)] = offset
        parts.append(text)
        pos += len(text) + 2  # separator used by "\n\n".join below

        # Level labels ("一级知识单元" / "知识点") sometimes carry a Heading
        # style, but they are annotations between headings, not headings.
        if not _DOCX_LABEL_RE.match(text):
            # Numbering is checked first: in hand-formatted files the same
            # depth is used for every unit, while Heading styles are used
            # inconsistently (or not at all).
            num_level = _docx_numbered_heading(text)
            if num_level is not None:
                level, source = num_level, "number"
            else:
                level, source = _docx_paragraph_level(p)
                if level is None and _docx_paragraph_is_bold_heading(p, text):
                    level, source = 1, "bold"
            if level is not None and level <= 4 and len(text) <= 120:
                raw_headings.append({
                    "title": text,
                    "level": level,
                    "offset": offset,
                    "source": source,
                })

    content = "\n\n".join(parts)
    if content:
        # The loop adds a "\n\n" separator after every paragraph, but the
        # final paragraph has none. Trailing equation/image-only paragraphs
        # would otherwise get offsets past the end of the text and be lost
        # from the last chapter.
        last_offset = len(content) - 1
        for p_id, p_offset in offset_by_paragraph.items():
            if p_offset > last_offset:
                offset_by_paragraph[p_id] = last_offset
    image_count = len(doc.inline_shapes)

    # Tables and formulas are parsed before the emptiness check so a
    # table-only document is not mistaken for a scanned one.
    tables = _extract_docx_tables(doc, offset_by_paragraph)
    formulas = _extract_docx_formulas(doc, offset_by_paragraph)
    table_chars = sum(len(t.markdown) for t in tables)
    formula_chars = sum(len(f.latex) for f in formulas)
    extractable_chars = len(content.strip()) + table_chars + formula_chars

    # A DOCX built from scanned page images (or from text boxes only) has no
    # extractable content. Fail clearly instead of importing an empty document.
    if extractable_chars == 0:
        if image_count:
            raise ValueError(
                f"DOCX 中没有可提取的文字（含 {image_count} 张图片，可能整篇为扫描图片），"
                "无法切分章节；请转为 PDF 后上传"
            )
        raise ValueError(
            "DOCX 中没有可提取的文字、表格或公式（内容可能全在文本框，或文件为空）"
        )

    # Same failure mode with a text cover: a few words plus many page images.
    if extractable_chars < 100 and image_count >= 5:
        raise ValueError(
            f"DOCX 可提取内容过少（{extractable_chars} 字，含 {image_count} 张图片），"
            "正文可能整篇为扫描图片；请转为 PDF 后上传"
        )

    headings = _select_docx_chapters(raw_headings)
    if headings:
        logger.info(
            "[parser] DOCX structure: %d chapters via %s (raw candidates=%d)",
            len(headings), headings[0]["source"], len(raw_headings),
        )

    images = _extract_docx_images(doc, filepath, offset_by_paragraph)
    elements = sorted(
        images + tables + formulas,
        key=lambda el: el.metadata.get("offset", 0),
    )

    return Document(
        filename=filepath.name,
        content=content,
        elements=elements,
        page_count=len(paragraphs) // 30 or 1,
        metadata={
            "format": "docx",
            "paragraph_count": len(paragraphs),
            "image_count": image_count,
            "images_extracted": len(images),
            "table_count": len(tables),
            "tables_extracted": len(tables),
            "formula_count": len(formulas),
            "formulas_extracted": len(formulas),
            "docx_headings": headings,
            "docx_heading_source": headings[0]["source"] if headings else "",
        },
    )

def _parse_pdf_ocr(filepath: Path, max_pages: int | None = None, page_range: tuple[int, int] | None = None) -> Document:
    """Parse scanned/image-based PDF using MinerU cloud OCR.

    Calls MinerU API (requires MINERU_API_TOKEN in .env).
    Falls back gracefully if token is not configured or API fails.

    MinerU's ``content_list.json`` gives per-page text anchors. They are
    matched back into the markdown body so chunks from scanned PDFs carry
    ``page_start`` / ``page_image_path`` just like the local OCR path.
    """
    import fitz

    # Try MinerU cloud API first
    try:
        from src.tools.ocr import MinerUResult
        from src.tools.ocr import parse_pdf as mineru_parse
        ocr_result = mineru_parse(
            str(filepath), max_pages=max_pages, page_range=page_range,
            with_pages=True,
        )
        if isinstance(ocr_result, MinerUResult):
            text = ocr_result.text
            ocr_pages = ocr_result.pages
        else:
            # Backwards compatible with a monkeypatched/legacy parser.
            text = str(ocr_result or "")
            ocr_pages = []
        if text.strip():
            pdf_doc = fitz.open(str(filepath))
            total = len(pdf_doc)
            pdf_doc.close()
            logger.info("MinerU OCR: extracted %d chars", len(text))

            page_images = _render_pdf_page_images(
                filepath, page_range=page_range, max_pages=max_pages,
            )
            page_spans = _locate_page_spans(text, ocr_pages, page_images)

            metadata = {
                "format": "pdf",
                "pages": total,
                "parser": "mineru",
            }
            if page_spans:
                metadata["page_spans"] = page_spans
            if page_images:
                metadata["page_images"] = [
                    {"page": page, "path": path}
                    for page, path in sorted(page_images.items())
                ]
            return Document(
                filename=filepath.name,
                content=text,
                page_count=total,
                metadata=metadata,
            )
        logger.warning("MinerU returned empty text")
    except ImportError:
        logger.info("MinerU OCR tool not available")
    except Exception as e:
        logger.warning("MinerU OCR failed: %s", e)

    # All OCR failed
    pdf_doc = fitz.open(str(filepath))
    total = len(pdf_doc)
    pdf_doc.close()
    return Document(
        filename=filepath.name,
        content="",
        page_count=total,
        metadata={"format": "pdf", "pages": total, "parser": "none"},
    )


def _render_pdf_page_images(
    filepath: Path,
    page_range: tuple[int, int] | None = None,
    max_pages: int | None = None,
) -> dict[int, str]:
    """Render OCR'd pages to JPEGs for visual citations.

    Returns ``{1-based page number: stored path}``. Reuses a page image when
    it is newer than the PDF, so re-imports do not re-render everything.
    """
    import fitz

    saved: dict[int, str] = {}
    try:
        doc = fitz.open(str(filepath))
    except Exception as e:
        logger.warning("[MinerU] cannot open PDF for page images: %s", e)
        return saved

    try:
        total = len(doc)
        if page_range:
            start = max(1, int(page_range[0]))
            end = min(int(page_range[1]), total)
            indices = range(start - 1, end)
        elif max_pages:
            indices = range(0, min(int(max_pages), total))
        else:
            indices = range(0, total)

        img_dir = _ensure_image_dir(filepath)
        pdf_mtime = filepath.stat().st_mtime
        for idx in indices:
            path = img_dir / f"page{idx + 1}.jpg"
            try:
                if (
                    path.exists()
                    and path.stat().st_size > 0
                    and path.stat().st_mtime >= pdf_mtime
                ):
                    saved[idx + 1] = str(path)
                    continue
                doc[idx].get_pixmap(dpi=200).save(str(path), jpg_quality=85)
                saved[idx + 1] = str(path)
            except Exception as e:
                logger.debug("[MinerU] page %d image save failed: %s", idx + 1, e)
    finally:
        doc.close()
    return saved


def _locate_page_spans(
    text: str,
    ocr_pages: list[dict],
    page_images: dict[int, str],
) -> list[dict]:
    """Map MinerU page text anchors back to character offsets in ``text``.

    Anchors are searched in order from the previous match, which keeps page
    boundaries monotonic. Pages whose text cannot be found (for example a
    pure-image page) are skipped rather than given a guessed boundary.
    """
    if not text or not ocr_pages:
        return []

    located: list[tuple[int, int]] = []
    cursor = 0
    for entry in ocr_pages:
        try:
            page = int(entry.get("page", 0))
        except (TypeError, ValueError, AttributeError):
            continue
        page_text = str(entry.get("text", "") or "")
        if page <= 0 or not page_text.strip():
            continue
        pos = _find_text_anchor(text, page_text, cursor)
        if pos < 0:
            logger.debug("[MinerU] page %d text anchor not found", page)
            continue
        if located and pos <= located[-1][1]:
            continue
        located.append((page, pos))
        cursor = pos + 1

    spans: list[dict] = []
    for i, (page, start) in enumerate(located):
        end = located[i + 1][1] if i + 1 < len(located) else len(text)
        if end <= start:
            continue
        spans.append({
            "page": page,
            "start": start,
            "end": end,
            "image_path": page_images.get(page, ""),
        })
    return spans


def _find_text_anchor(text: str, page_text: str, start: int) -> int:
    """Find the earliest usable line of ``page_text`` in ``text``."""
    candidates: list[str] = [page_text.strip()]
    candidates.extend(
        line.strip() for line in page_text.splitlines() if len(line.strip()) >= 4
    )
    seen: set[str] = set()
    for cand in candidates:
        if not cand or cand in seen:
            continue
        seen.add(cand)
        for probe in (cand, cand[:80], cand[:40]):
            if len(probe) < 4:
                continue
            pos = text.find(probe, start)
            if pos >= 0:
                return pos
    return -1


# ── PPTX ────────────────────────────────────────────────────────────
#
# A slide is the natural "page" unit: text chunks carry the slide number as
# page_start/page_end, embedded pictures become ImageElement chunks, and
# tables become TableElement chunks. Speaker notes are folded into the slide
# text under a "[备注]" marker because they often carry the actual explanation.


def _iter_pptx_shapes(shapes):
    """Yield shapes in document order, flattening groups."""
    from pptx.enum.shapes import MSO_SHAPE_TYPE

    for shape in shapes:
        try:
            if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                yield from _iter_pptx_shapes(shape.shapes)
                continue
        except Exception:
            pass
        yield shape


def _pptx_slide_title(slide) -> str:
    """Title placeholder text, or "" when the slide has no title."""
    try:
        title = slide.shapes.title
        if title is not None and title.has_text_frame:
            return title.text_frame.text.strip()
    except Exception as e:
        logger.debug("[pptx] title unavailable: %s", e)
    return ""


def _pptx_notes_text(slide) -> str:
    """Speaker notes as plain text; empty when there is no notes page."""
    try:
        if not slide.has_notes_slide:
            return ""
        frame = slide.notes_slide.notes_text_frame
        return frame.text.strip() if frame is not None else ""
    except Exception as e:
        logger.debug("[pptx] notes unavailable: %s", e)
        return ""


def _pptx_table_markdown(table) -> tuple[str, int, int]:
    """Convert a python-pptx table to a pipe table + (rows, cols)."""
    rows: list[list[str]] = []
    for row in table.rows:
        cells = []
        for cell in row.cells:
            text = (cell.text or "").strip().replace("\n", " ")
            cells.append(text.replace("|", "\\|"))
        rows.append(cells)
    if not rows:
        return "", 0, 0
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    header = rows[0]
    body = rows[1:] or [[""] * width]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    lines.extend("| " + " | ".join(r) + " |" for r in body)
    return "\n".join(lines), len(rows), width


def _pptx_picture(shape) -> tuple[bytes, str] | None:
    """Image blob + extension for a picture shape, else None."""
    try:
        image = shape.image
        blob = image.blob
        if not blob:
            return None
        ext = re.sub(r"[^a-z0-9]", "", str(image.ext or "png").lower()) or "png"
        return blob, ext
    except Exception:
        return None


def _pptx_picture_alt(shape) -> str:
    """Meaningful alt text for a picture, or "".

    python-pptx fills ``descr`` with the embedded filename ("image.png") when
    the author wrote no alt text; that is a filename, not a caption, so it is
    filtered out and the slide title is used instead.
    """
    try:
        c_nv_pr = shape._element.nvPicPr.cNvPr
        alt = (c_nv_pr.get("descr") or "").strip()
    except Exception:
        return ""
    if not alt:
        return ""
    try:
        default_name = str(shape.image.filename or "")
    except Exception:
        default_name = ""
    if alt == default_name or re.fullmatch(
        r"image\.(?:png|jpe?g|gif|bmp|webp|emf|wmf|tiff?)", alt, re.IGNORECASE,
    ):
        return ""
    return alt


def _parse_pptx(filepath: Path, max_pages: int | None = None) -> Document:
    """Parse a .pptx deck into slide text + image/table elements.

    ``max_pages`` limits the preview parse used by chapter detection to the
    first N slides; the knowledge import calls parse_document_full() and gets
    every slide. Legacy binary .ppt is rejected in parse_document().
    """
    try:
        from pptx import Presentation
    except ImportError:
        raise ImportError(
            "python-pptx not installed. Run: pip install python-pptx"
        )

    prs = Presentation(str(filepath))
    slides = list(prs.slides)
    total_slides = len(slides)
    if max_pages is not None:
        slides = slides[:max_pages]

    parts: list[str] = []
    page_spans: list[dict] = []
    images: list[ImageElement] = []
    tables: list[TableElement] = []
    slide_titles: list[str] = []
    seen_hashes: set[str] = set()
    img_dir = None
    image_count = 0
    table_count = 0
    cursor = 0

    for slide_idx, slide in enumerate(slides, start=1):
        title = _pptx_slide_title(slide)
        if title:
            slide_titles.append(title)

        slide_start = cursor
        local_pos = 0
        pieces: list[str] = []

        for shape in _iter_pptx_shapes(slide.shapes):
            # Tables first: a GraphicFrame never has a text frame.
            if getattr(shape, "has_table", False):
                try:
                    markdown, n_rows, n_cols = _pptx_table_markdown(shape.table)
                except Exception as e:
                    logger.warning(
                        "[pptx] table parse failed on slide %d: %s", slide_idx, e,
                    )
                    continue
                if markdown:
                    tables.append(TableElement(
                        markdown=markdown,
                        caption=title,
                        metadata={
                            "source": "pptx",
                            "page": slide_idx,
                            "slide_index": slide_idx,
                            "rows": n_rows,
                            "cols": n_cols,
                            "table_index": table_count,
                            "offset": slide_start + local_pos,
                        },
                    ))
                    table_count += 1
                continue

            # Pictures (including picture placeholders) become image chunks.
            picture = _pptx_picture(shape)
            if picture is not None:
                blob, ext = picture
                image_count += 1
                digest = hashlib.md5(blob).hexdigest()
                if digest in seen_hashes:
                    continue
                seen_hashes.add(digest)
                if img_dir is None:
                    img_dir = _ensure_image_dir(filepath)
                img_path = img_dir / f"s{slide_idx}_{digest[:8]}.{ext}"
                try:
                    img_path.write_bytes(blob)
                except Exception as e:
                    logger.warning("[pptx] failed to write %s: %s", img_path, e)
                    continue
                images.append(ImageElement(
                    image_path=str(img_path),
                    caption=_pptx_picture_alt(shape) or title,
                    metadata={
                        "source": "pptx",
                        "page": slide_idx,
                        "slide_index": slide_idx,
                        "offset": slide_start + local_pos,
                        "size_bytes": len(blob),
                    },
                ))
                continue

            # Ordinary text: title placeholders, body placeholders, text boxes.
            if getattr(shape, "has_text_frame", False):
                text = (shape.text_frame.text or "").strip()
                if text:
                    pieces.append(text)
                    local_pos += len(text) + 1

        notes = _pptx_notes_text(slide)
        if notes:
            note_block = f"[备注] {notes}"
            pieces.append(note_block)
            local_pos += len(note_block) + 1

        slide_text = "\n".join(pieces)
        if slide_text:
            page_spans.append({
                "page": slide_idx,
                "start": slide_start,
                "end": slide_start + len(slide_text),
                "image_path": "",
            })
            parts.append(slide_text)
            cursor = slide_start + len(slide_text) + 2  # "\n\n" before next slide

    content = "\n\n".join(parts)
    elements = images + tables
    if not content.strip() and not elements:
        raise ValueError(
            "PPTX 中没有可提取的文字、表格或图片（可能整份都是截图，"
            "或内容只存在于 SmartArt/图表中）"
        )

    logger.info(
        "[parser] PPTX: %d/%d slides, %d chars, %d images, %d tables",
        len(slides), total_slides, len(content), len(images), len(tables),
    )
    return Document(
        filename=filepath.name,
        content=content,
        elements=elements,
        page_count=len(slides),
        metadata={
            "format": "pptx",
            "parser": "python-pptx",
            "slide_count": len(slides),
            "total_slides": total_slides,
            "image_count": image_count,
            "images_extracted": len(images),
            "table_count": table_count,
            "tables_extracted": len(tables),
            "slide_titles": slide_titles,
            "page_spans": page_spans,
        },
    )
