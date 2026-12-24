"""Policy for on-demand visual evidence from retrieved textbook pages.

Scanned PDFs are OCR'd into plain text. EasyOCR cannot reconstruct figures,
table layouts or formula structure, so the import pipeline keeps the rendered
page image and attaches its path to the text chunks. This module decides
*when* reading a page is worth the vision call, collects the citations from
retrieval metadata, and delegates the actual read to
``src.tools.visual_read``.
"""

from __future__ import annotations

import json
import logging
import os
import re

from src.tools.visual_read import image_url, safe_image_path, visual_read

logger = logging.getLogger(__name__)

# Keep the trigger narrow: "表" appears inside ordinary words like "表示",
# and "结构" is common in conceptual questions that need no image at all.
_VISUAL_QUESTION_RE = re.compile(
    r"(?:如|见|看|根据|结合)?\s*(?:图|图\s*\d|下图|上图|这张图|那张图|示意图|流程图|结构图|曲线|坐标)"
    r"|表格|表中|如表|下表|这个表|这张表"
    r"|公式|方程|推导|证明过程"
    r"|第\s*\d+\s*页|第[一二三四五六七八九十百]+\s*页"
    r"|图中|图里|图上|图示",
    re.IGNORECASE,
)

_VISUAL_ELEMENT_TYPES = {"image", "table", "formula"}


def looks_visual_question(question: str) -> bool:
    """Whether the wording explicitly points at a figure/table/formula/page."""
    return bool(_VISUAL_QUESTION_RE.search(question or ""))


def _page_images_from_metadata(meta: dict) -> list[dict]:
    """Extract page-image locators from one chunk's flat Chroma metadata."""
    images: list[dict] = []

    raw = meta.get("page_image_paths")
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            parsed = []
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, dict) and item.get("path"):
                    images.append({
                        "path": str(item["path"]),
                        "page": int(item.get("page") or 0),
                    })

    page_path = meta.get("page_image_path")
    if isinstance(page_path, str) and page_path:
        images.append({
            "path": page_path,
            "page": int(meta.get("page_start") or meta.get("page") or 0),
        })

    if meta.get("element_type") == "image" or meta.get("image_path"):
        image_path = meta.get("image_path")
        if isinstance(image_path, str) and image_path:
            images.append({
                "path": image_path,
                "page": int(meta.get("page") or 0),
            })

    return images


def collect_visual_citations(
    tool_results: list, max_images: int = 3,
) -> list[dict]:
    """Collect unique page/figure images from retrieval results, in rank order."""
    seen: set[str] = set()
    citations: list[dict] = []

    for result in tool_results or []:
        metadata = getattr(result, "metadata", None) or {}
        items = metadata.get("retrieved_items") or []
        for item in items:
            meta = dict(item.get("metadata") or {})
            item_type = item.get("element_type") or meta.get("element_type") or "text"
            meta.setdefault("element_type", item_type)

            for image in _page_images_from_metadata(meta):
                path = image["path"]
                safe = safe_image_path(path)
                if safe is None or str(safe) in seen:
                    continue
                seen.add(str(safe))
                citations.append({
                    "path": str(safe),
                    "url": image_url(str(safe)),
                    "page": image.get("page", 0),
                    "doc_filename": item.get("doc_filename", ""),
                    "caption": meta.get("caption", ""),
                    "element_type": item_type,
                })
                if len(citations) >= max_images:
                    return citations

    return citations


def _is_visual_hit(tool_results: list) -> bool:
    for result in tool_results or []:
        for item in (getattr(result, "metadata", None) or {}).get("retrieved_items") or []:
            meta = item.get("metadata") or {}
            item_type = item.get("element_type") or meta.get("element_type")
            if item_type in _VISUAL_ELEMENT_TYPES:
                return True
    return False


async def build_visual_evidence(
    question: str, tool_results: list, max_images: int = 3,
) -> tuple[str, list[dict]]:
    """Return (evidence text, citation images) for the retrieved pages.

    The images are returned even when the VLM is unavailable or fails, so the
    frontend can still show the cited page as visual support.
    """
    if os.environ.get("VISUAL_EVIDENCE", "1") == "0":
        return "", []
    if not (looks_visual_question(question) or _is_visual_hit(tool_results)):
        return "", []

    citations = collect_visual_citations(tool_results, max_images=max_images)
    if not citations:
        return "", []

    result = await visual_read(question, citations, max_images=max_images)
    text = (result.content or "").strip()
    if text:
        logger.info(
            "[visual] %d page image(s) → %d chars of visual evidence",
            len(citations), len(text),
        )
    return text, citations
