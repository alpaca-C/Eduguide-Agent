"""Job orchestration: probe -> transcribe -> notes.

Both public functions are async generators that yield SSE payloads, so the
router can stay a thin ``StreamingResponse`` wrapper.
"""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import Configuration
from . import bilibili_mcp, store
from .mcp_client import MCPToolError, call_tool

logger = logging.getLogger(__name__)

MAX_DURATION_S = float(os.getenv("VIDEO_MAX_DURATION_SECONDS", "3600"))
DEFAULT_MODEL = os.getenv("VIDEO_ASR_MODEL", "base")
NOTES_MAX_CHARS = int(os.getenv("VIDEO_NOTES_MAX_CHARS", "40000"))

_locks: dict[str, asyncio.Lock] = {}


def _lock(job_id: str) -> asyncio.Lock:
    return _locks.setdefault(job_id, asyncio.Lock())


def fmt_ts(seconds: float) -> str:
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _transcribe_timeout(duration_s: float) -> float:
    # base runs at roughly 0.2x realtime on CPU; leave a wide margin because
    # the user's machine may be slower and small/medium models cost more.
    return max(900.0, duration_s * 6 + 600)


async def _transcribe_local(job: dict, model: str) -> AsyncIterator[dict]:
    job_id = job["id"]
    source = store.source_path(job)
    job.update(status="transcribing", error="", model=model)
    store.save_job(job)

    yield {"type": "progress", "stage": "probing", "text": "正在检查文件..."}
    info = await call_tool(
        "probe_media",
        {"path": str(source)},
        log_path=store.job_dir(job_id) / "mcp.log",
        timeout=120,
    )
    duration = float(info.get("duration_s") or 0)
    job["duration_s"] = duration
    job["has_video"] = bool(info.get("has_video"))
    job["size_bytes"] = int(info.get("size_bytes") or job.get("size_bytes") or 0)

    if duration > MAX_DURATION_S:
        limit_min = int(MAX_DURATION_S // 60)
        raise ValueError(f"视频时长 {fmt_ts(duration)} 超过上限 {limit_min} 分钟")
    if not info.get("has_audio"):
        raise ValueError("文件没有音轨，无法转写")
    store.save_job(job)

    if duration >= 120:
        estimate = max(1, round(duration / 60 * 0.25))
        text = f"正在转写（{model} 模型约需 {estimate} 分钟）..."
    else:
        text = f"正在转写（{model} 模型）..."
    yield {
        "type": "progress",
        "stage": "transcribing",
        "text": text,
        "duration_s": duration,
    }

    result = await call_tool(
        "transcribe_local",
        {"path": str(source), "model": model, "language": "auto"},
        log_path=store.job_dir(job_id) / "mcp.log",
        timeout=_transcribe_timeout(duration),
    )

    job.update(
        status="transcribed",
        language=result.get("language") or "",
        segments=result.get("segments") or [],
        text=result.get("text") or "",
        model=result.get("model") or model,
        data_source="whisper",
        error="",
    )
    store.save_job(job)
    yield {"type": "complete", "job": job}


async def _transcribe_bilibili(
    job: dict, owner_id: str = ""
) -> AsyncIterator[dict]:
    job.update(status="transcribing", error="", model="")
    store.save_job(job)

    yield {"type": "progress", "stage": "fetching", "text": "正在获取 B 站字幕..."}
    result = await bilibili_mcp.fetch_transcript(
        job["bvid"], job.get("page"), owner_id=owner_id
    )

    job.update(
        status="transcribed",
        language=result.get("language") or "",
        segments=result.get("segments") or [],
        text=result.get("text") or "",
        data_source=result.get("data_source") or "bilibili_subtitle",
        error="",
    )
    store.save_job(job)
    yield {"type": "complete", "job": job}


async def stream_transcribe(
    job_id: str,
    model: str = "",
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    job = store.load_job(
        job_id, owner_id=owner_id, include_legacy=include_legacy
    )
    lock = _lock(job_id)
    if lock.locked():
        yield {"type": "error", "msg": "该视频正在转写，请稍候"}
        return

    async with lock:
        model = model or DEFAULT_MODEL
        try:
            if job.get("origin") == "bilibili":
                # Credentials follow the job's tenant, not the caller: an admin
                # may act on a legacy job that belongs to the legacy tenant.
                events = _transcribe_bilibili(job, owner_id=job.get("owner_id") or "")
            else:
                events = _transcribe_local(job, model)
            async for event in events:
                yield event
        except asyncio.CancelledError:
            job.update(status="error", error="转写被中断")
            store.save_job(job)
            raise
        except (MCPToolError, ValueError, RuntimeError) as exc:
            logger.warning("Transcription failed for %s: %s", job_id, exc)
            job.update(status="error", error=str(exc))
            store.save_job(job)
            yield {"type": "error", "msg": str(exc)}
        except Exception as exc:  # noqa: BLE001 - surface anything to the UI
            logger.exception("Unexpected transcription error for %s", job_id)
            job.update(status="error", error=f"{type(exc).__name__}: {exc}")
            store.save_job(job)
            yield {"type": "error", "msg": f"{type(exc).__name__}: {exc}"}


async def switch_bilibili_page(
    job_id: str,
    page: int,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> dict:
    """Point a Bilibili job at another part (P) and drop the old transcript."""
    job = store.load_job(
        job_id, owner_id=owner_id, include_legacy=include_legacy
    )
    if job.get("origin") != "bilibili":
        raise ValueError("这个任务不是 B 站视频")
    info = await bilibili_mcp.fetch_video(
        job["bvid"], page, owner_id=job.get("owner_id") or ""
    )
    if info["duration_s"] > MAX_DURATION_S:
        limit_min = int(MAX_DURATION_S // 60)
        raise ValueError(
            f"这一集时长 {fmt_ts(info['duration_s'])} 超过上限 {limit_min} 分钟"
        )
    job.update(
        page=info["page"],
        page_title=info["page_title"],
        pages=info["pages"],
        duration_s=info["duration_s"],
        segments=[],
        text="",
        notes="",
        notes_status="none",
        language="",
        data_source="",
        status="uploaded",
        error="",
    )
    store.save_job(job)
    return job


NOTES_SYSTEM_PROMPT = """你是一位课程助教，负责把课堂录像的语音转写整理成结构化的学习笔记。
转写来自自动语音识别，可能有同音字和术语错误；请结合上下文纠正，但不要编造转写中没有的内容。"""

NOTES_USER_PROMPT = """课程标题：{title}
课程时长：{duration}

下面是带时间戳的语音转写：

{transcript}

请整理成 Markdown 学习笔记，包含以下部分：
1. **一句话概括**：本课主题和核心结论。
2. **课程脉络**：按内容分成若干节，每节给出标题和 `[起始时间]`，并写 2-4 句概述。
3. **核心知识点**：每条要点尽量保留定义、公式、例子；引用原文位置时使用 `[HH:MM:SS]` 格式。
4. **术语与易错点**：列出出现的专业术语，修正转写中的错误写法，并简要解释。
5. **复习问题**：给出 3-5 个能检验理解的问题（不要给答案）。

要求：
- 只用 Markdown，不要用 HTML。
- 时间戳必须来自转写，不要推测。
- 如果某部分信息不足，写“转写中未涉及”，不要补写。"""


def _build_notes_prompt(job: dict) -> str:
    segments = job.get("segments") or []
    lines = [f"[{fmt_ts(seg.get('start', 0))}] {seg.get('text', '')}" for seg in segments]
    transcript = "\n".join(lines)
    if len(transcript) > NOTES_MAX_CHARS:
        transcript = transcript[:NOTES_MAX_CHARS] + "\n...[转写过长，已截断]"
    return NOTES_USER_PROMPT.format(
        title=job.get("title") or "未命名课程",
        duration=fmt_ts(job.get("duration_s") or 0),
        transcript=transcript,
    )


def _chunk_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "".join(parts)
    return ""


async def stream_notes(
    job_id: str,
    *,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    job = store.load_job(
        job_id, owner_id=owner_id, include_legacy=include_legacy
    )
    if not job.get("segments"):
        yield {"type": "error", "msg": "请先完成转写"}
        return

    lock = _lock(f"{job_id}:notes")
    if lock.locked():
        yield {"type": "error", "msg": "笔记正在生成，请稍候"}
        return

    async with lock:
        job.update(notes_status="generating", notes="", error="")
        store.save_job(job)
        try:
            yield {"type": "progress", "stage": "generating", "text": "正在生成学习笔记..."}
            config = Configuration.from_env()
            llm = ChatOpenAI(
                model=config.llm_model_id,
                api_key=config.llm_api_key,
                base_url=config.llm_base_url,
                temperature=0.2,
                timeout=180,
                max_retries=1,
            )
            messages = [
                SystemMessage(content=NOTES_SYSTEM_PROMPT),
                HumanMessage(content=_build_notes_prompt(job)),
            ]
            collected: list[str] = []
            async for chunk in llm.astream(messages):
                piece = _chunk_text(chunk.content)
                if piece:
                    collected.append(piece)
                    yield {"type": "delta", "text": piece}

            notes = "".join(collected).strip()
            if not notes:
                raise RuntimeError("模型没有返回内容")
            job.update(notes=notes, notes_status="done", error="")
            store.save_job(job)
            yield {"type": "complete", "notes": notes}
        except asyncio.CancelledError:
            job.update(notes_status="none")
            store.save_job(job)
            raise
        except Exception as exc:  # noqa: BLE001
            logger.exception("Notes generation failed for %s", job_id)
            job.update(notes_status="error", error=f"生成笔记失败：{exc}")
            store.save_job(job)
            yield {"type": "error", "msg": f"生成笔记失败：{exc}"}
