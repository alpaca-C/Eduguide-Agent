"""Read textbook page images with a vision model.

This is an internal tool: the QA policy (``visual_context``) decides *when*
to read images and which page citations to pass. This module only performs
the read. It is deliberately not exposed to the planner's tool whitelist:
reading a page is a result-dependent step after ``rag_search``, and the
current Executor picks only one tool per sub-question, so a model-selected
``visual_read`` would run before it knows the page numbers.
"""

from __future__ import annotations

import base64
import logging
import time
from pathlib import Path

from ..harness import BudgetExceeded, invoke_llm
from . import ToolResult

logger = logging.getLogger(__name__)

_MAX_IMAGE_BYTES = 8 * 1024 * 1024


def _storage_root() -> Path:
    return Path(__file__).resolve().parents[2] / "storage" / "images"


def _chat_upload_root() -> Path:
    return Path(__file__).resolve().parents[2] / "storage" / "chat_uploads"


def _safe_under_roots(path: str, roots: list[Path]) -> Path | None:
    if not path or path.startswith("data:"):
        return None
    try:
        resolved = Path(path).resolve()
        for root in roots:
            try:
                resolved.relative_to(root.resolve())
                return resolved if resolved.is_file() else None
            except ValueError:
                continue
    except OSError:
        return None
    return None


def safe_image_path(path: str) -> Path | None:
    """Only read images under storage/images or chat uploads — never arbitrary."""
    return _safe_under_roots(path, [_storage_root(), _chat_upload_root()])


def image_url(path: str) -> str:
    """Public URL for a stored image, or '' when it is not safely servable."""
    # Only textbook images are mounted under /storage/images. Chat attachments
    # are shown as filenames in the composer, not served as citations.
    safe = _safe_under_roots(path, [_storage_root()])
    if safe is None:
        return ""
    try:
        rel = safe.relative_to(_storage_root().resolve())
    except ValueError:
        return ""
    return f"/storage/images/{rel.as_posix()}"


def _encode_image(path: str) -> str | None:
    """Return a data URL, downscaling oversized images when Pillow is present."""
    safe = safe_image_path(path)
    if safe is None:
        return None
    try:
        data = safe.read_bytes()
    except OSError:
        return None
    mime = {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
    }.get(safe.suffix.lower(), "image/png")

    if len(data) > _MAX_IMAGE_BYTES:
        try:
            import io

            from PIL import Image

            image = Image.open(io.BytesIO(data)).convert("RGB")
            image.thumbnail((1600, 1600))
            buf = io.BytesIO()
            image.save(buf, format="JPEG", quality=85)
            data = buf.getvalue()
            mime = "image/jpeg"
        except Exception as e:
            logger.warning("[visual_read] image too large and resize failed: %s", e)
            return None

    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


async def visual_read(
    query: str,
    images: list[dict] | None = None,
    max_images: int = 3,
) -> ToolResult:
    """Ask a vision model to extract diagram/table/formula evidence.

    Args:
        query: The student question, used as context for the extraction.
        images: Citations from retrieval metadata. Each item may contain
                ``path``, ``page``, ``doc_filename``, ``caption`` and
                ``element_type``.
        max_images: Hard cap on images sent to the model.

    Returns:
        ``ToolResult.content`` holds extracted visual evidence (empty when
        there is nothing relevant or the model is unavailable).
        ``ToolResult.metadata["images"]`` holds the citations that were sent.
    """
    images = images or []
    used: list[dict] = []
    for image in images:
        if len(used) >= max_images:
            break
        path = (image or {}).get("path")
        if not isinstance(path, str):
            continue
        safe = safe_image_path(path)
        if safe is None:
            continue
        used.append({
            "path": str(safe),
            "url": image_url(str(safe)),
            "page": int(image.get("page") or 0),
            "doc_filename": image.get("doc_filename", ""),
            "caption": image.get("caption", ""),
            "element_type": image.get("element_type", ""),
        })

    if not used:
        return ToolResult(
            tool_name="visual_read",
            query=query,
            content="",
            metadata={"images": []},
        )

    started = time.perf_counter()
    text = await _describe_images(query, used)
    logger.info(
        "[visual_read] images=%d pages=%s evidence_chars=%d latency=%.2fs",
        len(used), [c.get("page") or 0 for c in used],
        len(text), time.perf_counter() - started,
    )
    return ToolResult(
        tool_name="visual_read",
        query=query,
        content=text,
        metadata={"images": used},
    )


def _vision_llm():
    from langchain_openai import ChatOpenAI

    from src.config import Configuration

    config = Configuration.from_env()
    model = config.llm_vision_model or config.llm_model_id
    if not config.llm_vision_model:
        logger.info(
            "[visual_read] llm_vision_model not configured; using %s",
            model,
        )
    return ChatOpenAI(
        model=model,
        api_key=config.llm_vision_api_key or config.llm_api_key,
        base_url=config.llm_vision_base_url or config.llm_base_url,
        temperature=0.0,
        max_tokens=1200,
        timeout=60,
    )


async def _describe_images(query: str, citations: list[dict]) -> str:
    try:
        from langchain_core.messages import HumanMessage

        llm = _vision_llm()

        labels = []
        image_parts = []
        for idx, citation in enumerate(citations, 1):
            data_url = _encode_image(citation["path"])
            if not data_url:
                continue
            page = citation.get("page") or "?"
            labels.append(f"第{idx}张 = 第{page}页")
            image_parts.append({
                "type": "image_url",
                "image_url": {"url": data_url},
            })

        if not image_parts:
            return ""

        prompt = (
            "你是教材答疑系统的视觉证据提取器。下面是检索命中的教材页图，"
            "可能包含示意图、表格或公式。\n"
            f"学生问题：{query}\n\n"
            "只提取与问题相关的视觉信息：\n"
            "- 示意图：说明图中元素、箭头/流程、坐标轴和关键标注；\n"
            "- 表格：按 Markdown 输出与问题相关的行列；\n"
            "- 公式：转写为 LaTeX。\n"
            "如果这些图与问题无关，只输出“无相关视觉信息”。"
            "不要编造图上没有的内容，也不要直接给最终答案。\n\n"
            + "\n".join(labels)
        )
        msg = HumanMessage(
            content=[{"type": "text", "text": prompt}] + image_parts,
        )
        response = await invoke_llm(
            llm, [msg], agent_name="VisualRead",
            model=getattr(llm, "model_name", "") or "",
        )
        text = response.content if hasattr(response, "content") else str(response)
        text = (text or "").strip()
        if not text or "无相关视觉信息" in text:
            return ""
        return text
    except BudgetExceeded as e:
        # Visual evidence is optional: skip it rather than failing the answer.
        logger.info("[visual_read] skipped, request budget exhausted: %s", e)
        return ""
    except Exception as e:
        logger.warning("[visual_read] page-image VLM failed: %s", e)
        return ""


async def describe_attached_images(
    query: str,
    paths: list[str],
    max_images: int = 3,
) -> tuple[str, list[dict]]:
    """Read user-uploaded images (session attachments) with the vision model.

    Returns ``(evidence_text, citations)``. Images outside the allowed storage
    roots are ignored.
    """
    citations: list[dict] = []
    for path in paths or []:
        if len(citations) >= max_images:
            break
        safe = safe_image_path(path)
        if safe is None:
            continue
        citations.append({
            "path": str(safe),
            "page": 0,
            "doc_filename": Path(path).name,
            "caption": Path(path).name,
            "element_type": "image",
        })
    if not citations:
        return "", []
    started = time.perf_counter()
    text = await _describe_user_images(query, citations)
    logger.info(
        "[visual_read] attachment_images=%d evidence_chars=%d latency=%.2fs",
        len(citations), len(text), time.perf_counter() - started,
    )
    return text, citations


async def _describe_user_images(query: str, citations: list[dict]) -> str:
    try:
        from langchain_core.messages import HumanMessage

        llm = _vision_llm()

        labels = []
        image_parts = []
        for idx, citation in enumerate(citations, 1):
            data_url = _encode_image(citation["path"])
            if not data_url:
                continue
            labels.append(f"第{idx}张 = {citation.get('doc_filename') or '用户图片'}")
            image_parts.append({
                "type": "image_url",
                "image_url": {"url": data_url},
            })

        if not image_parts:
            return ""

        prompt = (
            "你是教材答疑系统的图片识别助手。学生在本轮对话上传了图片，"
            "可能是题目截图、手写笔记、图表或课件截图。\n"
            f"学生问题：{query}\n\n"
            "只提取与问题相关的图片内容：\n"
            "- 文字/题目：转写关键文字，数学公式用 LaTeX；\n"
            "- 图表：说明结构、坐标轴、箭头和关键标注；\n"
            "- 表格：按 Markdown 输出与问题相关的行列。\n"
            "不要编造图中没有的内容，也不要直接给出最终答案。"
            "如果图片与问题无关，只输出“无相关视觉信息”。\n\n"
            + "\n".join(labels)
        )
        msg = HumanMessage(
            content=[{"type": "text", "text": prompt}] + image_parts,
        )
        response = await invoke_llm(
            llm, [msg], agent_name="AttachmentVision",
            model=getattr(llm, "model_name", "") or "",
        )
        text = response.content if hasattr(response, "content") else str(response)
        text = (text or "").strip()
        if not text or "无相关视觉信息" in text:
            return ""
        return text
    except BudgetExceeded as e:
        logger.info("[visual_read] skipped, request budget exhausted: %s", e)
        return ""
    except Exception as e:
        logger.warning("[visual_read] attachment VLM failed: %s", e)
        return ""
