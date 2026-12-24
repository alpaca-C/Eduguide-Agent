"""Document → study notes: summarize each chapter, then assemble one note.

The input is exactly what was imported into the vector store
(``ChromaDB.get_chunks_by_chapter``), so notes never disagree with the text
the QA layer searches.

Two phases, both streamed as SSE events:

1. **map**   — :class:`ChapterSummarizer` per chapter (its SQLite cache makes
   regeneration cheap, and its grounding check drops invented points).
2. **reduce** — one streaming LLM call that turns the per-chapter summaries
   into a study note, keeping chapter/page anchors.

Notes are standalone records (see :mod:`.store`): a document can back many
notes with different requirements.  The chapter summaries are shared by all
of them, so the expensive map phase is paid once per (document, model).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..agents.chapter_summarizer import ChapterSummarizer
from ..config import Configuration
from ..knowledge.chapter_summaries import chapter_digest, get_summary_map
from ..llm_usage import UsageTracker, format_tokens
from ..tenancy import tenant_key
from . import store

logger = logging.getLogger(__name__)

PROMPT_VERSION = "notes-v4"
MAP_CONCURRENCY = int(os.getenv("NOTES_MAP_CONCURRENCY", "3"))
REDUCE_MAX_CHARS = int(os.getenv("NOTES_REDUCE_MAX_CHARS", "30000"))
REDUCE_MAX_TOKENS = int(os.getenv("NOTES_REDUCE_MAX_TOKENS", "4000"))
REFINE_MAX_TOKENS = int(os.getenv("NOTES_REFINE_MAX_TOKENS", "6000"))
TITLE_MAX_CHARS = 60
MAX_TARGET_CHARS = 50000
OUTPUT_TOKEN_CAP = 8000
# The prompt asks for ±20%; anything past +30% gets one compression pass.
COMPRESS_TRIGGER_RATIO = 1.3

SYSTEM_PROMPT = """你是一位课程助教，负责把教材/讲义的章节要点整理成一份可以复习的学习笔记。
材料是分章概括出来的二手信息：只能整理、合并、去重，不能补充材料里没有的内容。
遇到需要具体数值、公式或例子但材料没给出的地方，写“原文未涉及”，不要推测。"""

USER_PROMPT = """文档：{title}
共 {chapter_count} 章。

各章要点：
{chapters}
{requirements}{target}
请整理成 Markdown 学习笔记。

参考结构（没有额外要求时可以自由增删）：
1. **一句话概括**：这本书/这份材料在讲什么，主线是什么。
2. **全书脉络**：按章列出，每章一行，格式 `- [第N章] 章节标题：一句话说明`。章号从下面的标题里取，不要自己编号。
3. **核心知识点**：按章分小节（### 章节标题），每节 3-6 条要点，保留定义、公式、结论；能定位页码的地方在句末标 `[p.12]`，只有章没有页码时用 `[第N章]`。
4. **复习问题**：5-8 个能检验理解的问题，不给答案。

要求：
- 只用 Markdown，不要 HTML。
- 相同内容只写一次；明显重复的章节合并说明。
- 材料里没有的不要写。"""

REQUIREMENTS_BLOCK = """
用户对这份笔记的要求（优先满足，可以据此调整上面的结构）：
{requirements}
"""

TARGET_BLOCK = """
全文总字数控制在 {target} 字左右（上下浮动 20%）。这是硬要求：
- 放不下时先删掉复习问题和例子，再合并重复要点；
- 不要为了凑齐结构而超字数。
"""

SMALL_TARGET_HINT = "篇幅很小，结构从简：只保留「一句话概括」和「核心知识点」，不要复习问题。\n"

COMPRESS_SYSTEM_PROMPT = """你是一位课程助教，负责把写长的学习笔记压缩到指定篇幅。
压缩时不能丢失核心知识点和出处标记，也不能加入草稿里没有的内容。"""

COMPRESS_PROMPT = """把下面的学习笔记压缩到不超过 {max} 字（尽量接近 {target} 字）。
- 保留章节标题和 [p.N] / [第N章] 这类出处标记；
- 每章只留 2-3 条最关键的要点，删掉重复内容、例子和复习问题；
- 只输出压缩后的完整 Markdown，不要解释，不要代码围栏。

笔记草稿：
{draft}"""

REFINE_SYSTEM_PROMPT = """你是一位课程助教，负责按用户的要求修改一份已经写好的学习笔记。
你只能使用现有笔记和给出的章节要点：可以重组、压缩、补充细节，但不能引入材料之外的事实。"""

REFINE_PROMPT = """文档：{title}
现有笔记：
{notes}

章节要点（补充细节时参考，可能为空）：
{chapters}
{target}
用户对这份笔记的新要求：
{instruction}

请直接输出修改后的完整 Markdown 笔记：
- 只改用户要求涉及的部分，其余内容保持原样；
- 不解释改了什么，不要代码围栏；
- 不新增材料里没有的内容，没有把握的地方写“原文未涉及”。"""


def _chapter_pages(chunks: list[dict]) -> tuple[int, int]:
    pages = [
        int(c.get("page_start") or 0)
        for c in chunks
        if int(c.get("page_start") or 0) > 0
    ]
    if not pages:
        return 0, 0
    ends = [int(c.get("page_end") or c.get("page_start") or 0) for c in chunks]
    return min(pages), max(ends)


def _ordered_titles(
    vs, doc_filename: str, grouped: dict[str, list[dict]], owner_id: str = ""
) -> list[str]:
    """Reading order from the vector store, with any stragglers appended."""
    ordered = [
        t
        for t in vs.get_document_outline(doc_filename, owner_id=owner_id)
        if t in grouped
    ]
    ordered.extend(t for t in grouped if t not in ordered)
    return ordered


def _digest(
    titles: list[str],
    grouped: dict[str, list[dict]],
    model: str,
    requirements: str = "",
    target_chars: int = 0,
) -> str:
    payload = "|".join(
        f"{title}:{chapter_digest(grouped[title], model)}" for title in titles
    )
    payload += f"||{PROMPT_VERSION}|{model}|{requirements.strip()}|{int(target_chars or 0)}"
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _summaries_block(
    titles: list[str],
    summaries: dict[str, dict],
    grouped: dict[str, list[dict]],
) -> tuple[str, bool]:
    """Render per-chapter summaries for the reduce prompt, bounded in size."""
    parts: list[str] = []
    used = 0
    truncated = False
    for title in titles:
        summary = summaries.get(title) or {}
        start, end = _chapter_pages(grouped.get(title) or [])
        pages = f"，p.{start}-{end}" if start else ""
        points = "\n".join(f"- {p}" for p in summary.get("key_points") or [])
        keywords = "、".join(summary.get("keywords") or [])
        block = (
            f"## {title}{pages}\n"
            f"概述：{summary.get('overview') or '（无）'}\n"
            f"要点：\n{points or '- （无）'}\n"
            f"关键词：{keywords or '（无）'}\n"
        )
        if used + len(block) > REDUCE_MAX_CHARS:
            truncated = True
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts), truncated


def _requirements_block(requirements: str) -> str:
    requirements = (requirements or "").strip()
    if not requirements:
        return ""
    return REQUIREMENTS_BLOCK.format(requirements=requirements)


def _target_block(target_chars: int) -> str:
    if not target_chars:
        return ""
    text = TARGET_BLOCK.format(target=target_chars)
    if target_chars <= 1500:
        text += SMALL_TARGET_HINT
    return text


def _selected_titles(
    vs,
    filename: str,
    grouped: dict[str, list[dict]],
    selected: list[str] | None,
    owner_id: str = "",
) -> list[str] | None:
    """Reading-order titles restricted to ``selected``.

    ``None`` means the caller asked for no restriction.  An empty list means
    the restriction matched nothing, which the caller must treat as an error.
    """
    ordered = _ordered_titles(vs, filename, grouped, owner_id=owner_id)
    if not selected:
        return ordered
    wanted = set(selected)
    return [t for t in ordered if t in wanted]


def _reduce_max_tokens(target_chars: int) -> int:
    if not target_chars:
        return REDUCE_MAX_TOKENS
    # Chinese output is roughly 3 characters per token for this model; leave
    # room for the model's own overshoot but stay under the API's cap.
    return max(REDUCE_MAX_TOKENS, min(OUTPUT_TOKEN_CAP, int(target_chars / 3) + 600))


def _llm(config: Configuration, max_tokens: int = REDUCE_MAX_TOKENS) -> ChatOpenAI:
    return ChatOpenAI(
        model=config.llm_model_id,
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        temperature=0.2,
        timeout=240,
        max_retries=1,
        max_tokens=max_tokens,
        # Usage accounting needs the provider to append a usage chunk.
        stream_usage=True,
    )


class _StreamMeter:
    """Keeps the single usage-bearing chunk of a streaming call.

    With ``stream_usage=True`` the provider appends one usage-only chunk at
    the end; feeding every chunk here and committing once after the loop
    avoids counting the call more than once.
    """

    def __init__(self) -> None:
        self._usage_chunk = None

    def feed(self, chunk) -> None:
        if getattr(chunk, "usage_metadata", None):
            self._usage_chunk = chunk

    def commit(self, usage: UsageTracker) -> None:
        if self._usage_chunk is not None:
            usage.add(self._usage_chunk)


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


def _title_from_markdown(notes: str, fallback: str) -> str:
    for line in (notes or "").splitlines():
        line = line.strip()
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title[:TITLE_MAX_CHARS]
    return fallback


def _cached_event(record: dict) -> dict:
    return {"type": "complete", "notes": record["notes"], "meta": record}


async def stream_document_notes(
    filename: str,
    *,
    vs,
    config: Configuration,
    requirements: str = "",
    title: str = "",
    target_chars: int = 0,
    chapters: list[str] | None = None,
    note_id: str | None = None,
    force: bool = False,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    """Generate notes for ``filename``.

    ``chapters`` restricts the map/reduce input to those chapter titles
    (empty/None = the whole document).  ``target_chars`` guides the output
    length (0 = no limit).  ``note_id`` given → regenerate that note in place;
    otherwise create a new note (unless an identical one already exists,
    which is returned instead).  ``owner_id`` scopes every read from the
    vector store and the note store; ``include_legacy`` additionally allows
    pre-isolation notes (admin reads).
    """
    usage = UsageTracker()
    scope = tenant_key(owner_id)
    requirements = (requirements or "").strip()
    target_chars = max(0, min(int(target_chars or 0), MAX_TARGET_CHARS))
    grouped = vs.get_chunks_by_chapter(filename, owner_id=scope) if vs else {}
    if not grouped:
        yield {"type": "error", "msg": "这个文档还没有导入知识库，先处理完再来生成笔记"}
        return

    titles = _selected_titles(vs, filename, grouped, chapters, owner_id=scope)
    if not titles:
        yield {"type": "error", "msg": "所选章节没有匹配到可用的内容，请重新选择"}
        return
    model = getattr(config, "llm_model_id", "") or ""
    digest = _digest(titles, grouped, model, requirements, target_chars)

    existing = (
        store.get(note_id, owner_id=owner_id, include_legacy=include_legacy)
        if note_id
        else None
    )
    if note_id and existing is None:
        yield {"type": "error", "msg": "这份笔记已经不存在了，请刷新后重试"}
        return
    if not force:
        if existing is not None:
            if existing.get("digest") == digest:
                yield {
                    "type": "progress",
                    "stage": "cached",
                    "text": "内容没有变化，沿用上次的结果",
                }
                yield _cached_event(existing)
                return
        else:
            duplicate = store.find(
                filename,
                digest,
                owner_id=owner_id,
                include_legacy=include_legacy,
            )
            if duplicate:
                yield {
                    "type": "progress",
                    "stage": "cached",
                    "text": "已经有一份相同要求的笔记了，直接打开它",
                }
                yield _cached_event(duplicate)
                return

    total = len(titles)
    yield {
        "type": "progress",
        "stage": "mapping",
        "text": f"正在逐章概括（共 {total} 章）...",
        "done": 0,
        "total": total,
    }

    summarizer = ChapterSummarizer(config)
    lock = asyncio.Semaphore(max(1, MAP_CONCURRENCY))
    summaries: dict[str, dict] = {}
    failures: list[str] = []

    async def summarize_one(title: str) -> None:
        async with lock:
            try:
                summaries[title] = await summarizer.summarize(
                    filename, title, grouped[title], usage=usage
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - one bad chapter is not fatal
                failures.append(title)
                logger.warning("Notes: chapter summary failed (%s): %s", title, exc)

    tasks = [asyncio.create_task(summarize_one(title)) for title in titles]
    try:
        for done, task in enumerate(asyncio.as_completed(tasks), start=1):
            await task
            yield {
                "type": "progress",
                "stage": "mapping",
                "text": (
                    f"正在逐章概括：{done}/{total}"
                    f" · {format_tokens(usage.total_tokens)} tokens"
                ),
                "done": done,
                "total": total,
            }
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        raise

    if not summaries:
        yield {"type": "error", "msg": "所有章节概括都失败了，请检查模型配置后重试"}
        return
    if len(summaries) < total:
        yield {
            "type": "progress",
            "stage": "mapping",
            "text": f"有 {len(failures)} 章概括失败，已跳过：{'、'.join(failures[:3])}",
        }

    chapters_block, truncated = _summaries_block(titles, summaries, grouped)
    if truncated:
        yield {
            "type": "progress",
            "stage": "mapping",
            "text": "章节要点超出长度上限，后面的章节只保留在目录里",
        }

    yield {
        "type": "progress",
        "stage": "reducing",
        "text": "正在整理成学习笔记...",
    }

    prompt = USER_PROMPT.format(
        title=filename,
        chapter_count=total,
        chapters=chapters_block,
        requirements=_requirements_block(requirements),
        target=_target_block(target_chars),
    )
    collected: list[str] = []
    meter = _StreamMeter()
    try:
        async for chunk in _llm(config, max_tokens=_reduce_max_tokens(target_chars)).astream(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)]
        ):
            meter.feed(chunk)
            piece = _chunk_text(chunk.content)
            if piece:
                collected.append(piece)
                yield {"type": "delta", "text": piece}
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Notes reduce failed for %s", filename)
        yield {"type": "error", "msg": f"生成笔记失败：{exc}"}
        return
    meter.commit(usage)

    notes = "".join(collected).strip()
    if not notes:
        yield {"type": "error", "msg": "模型没有返回内容，请稍后重试"}
        return

    # Models routinely overshoot a length target by ~80%; one bounded
    # compression pass makes the "总字数" control actually usable.
    if target_chars and len(notes) > int(target_chars * COMPRESS_TRIGGER_RATIO):
        yield {
            "type": "progress",
            "stage": "compressing",
            "text": f"初稿 {len(notes)} 字，正在压缩到约 {target_chars} 字...",
        }
        compressed: list[str] = []
        reset_sent = False
        failed = False
        compress_meter = _StreamMeter()
        try:
            async for chunk in _llm(
                config, max_tokens=_reduce_max_tokens(target_chars)
            ).astream(
                [
                    SystemMessage(content=COMPRESS_SYSTEM_PROMPT),
                    HumanMessage(
                        content=COMPRESS_PROMPT.format(
                            target=target_chars,
                            max=int(target_chars * 1.2),
                            draft=notes[:60000],
                        )
                    ),
                ]
            ):
                compress_meter.feed(chunk)
                piece = _chunk_text(chunk.content)
                if piece:
                    if not reset_sent:
                        yield {"type": "reset"}
                        reset_sent = True
                    compressed.append(piece)
                    yield {"type": "delta", "text": piece}
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the draft is still usable
            failed = True
            logger.warning("Notes compress failed for %s: %s", filename, exc)
        compress_meter.commit(usage)
        squeezed = "" if failed else "".join(compressed).strip()
        if squeezed:
            notes = squeezed
        else:
            yield {"type": "progress", "stage": "reducing", "text": "压缩失败，保留初稿"}

    final_title = (
        (title or "").strip()
        or _title_from_markdown(notes, "")
        or store.default_title(filename)
    )
    common = {
        "digest": digest,
        "model": model,
        "chapters": total,
        "chapter_titles": titles,
        "requirements": requirements,
        "target_chars": target_chars,
        "usage": usage.snapshot(),
    }
    if note_id:
        record = store.update(
            note_id,
            owner_id=owner_id,
            include_legacy=include_legacy,
            notes=notes,
            **common,
        )
        if record is None:
            yield {"type": "error", "msg": "这份笔记已经不存在了"}
            return
    else:
        record = store.create(
            filename,
            notes,
            title=final_title,
            owner_id=owner_id,
            **common,
        )
    yield {"type": "complete", "notes": notes, "meta": record}


async def stream_note_refine(
    note_id: str,
    instruction: str,
    *,
    vs,
    config: Configuration,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    """Rewrite an existing note according to a free-form user instruction."""
    scope = tenant_key(owner_id)
    note = store.get(
        note_id, owner_id=owner_id, include_legacy=include_legacy
    )
    if note is None:
        yield {"type": "error", "msg": "这份笔记已经不存在了"}
        return
    instruction = (instruction or "").strip()
    if not instruction:
        yield {"type": "error", "msg": "先写下想怎么改，再发送"}
        return
    usage = UsageTracker()

    source = note.get("source") or ""
    chapters_block = ""
    grouped = (
        vs.get_chunks_by_chapter(source, owner_id=scope) if (vs and source) else {}
    )
    if grouped:
        titles = _ordered_titles(vs, source, grouped, owner_id=scope)
        cached = get_summary_map(source, owner_id=scope)
        chapters_block, _ = _summaries_block(titles, cached, grouped)

    yield {
        "type": "progress",
        "stage": "refining",
        "text": "正在按你的要求改进笔记...",
    }

    prompt = REFINE_PROMPT.format(
        title=source or note.get("title") or "学习笔记",
        notes=note.get("notes") or "",
        chapters=chapters_block or "（无）",
        target=_target_block(int(note.get("target_chars") or 0)),
        instruction=instruction,
    )
    collected: list[str] = []
    meter = _StreamMeter()
    try:
        async for chunk in _llm(config, max_tokens=REFINE_MAX_TOKENS).astream(
            [
                SystemMessage(content=REFINE_SYSTEM_PROMPT),
                HumanMessage(content=prompt),
            ]
        ):
            meter.feed(chunk)
            piece = _chunk_text(chunk.content)
            if piece:
                collected.append(piece)
                yield {"type": "delta", "text": piece}
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.exception("Notes refine failed for %s", note_id)
        yield {"type": "error", "msg": f"改进笔记失败：{exc}"}
        return
    meter.commit(usage)

    notes = "".join(collected).strip()
    if not notes:
        yield {"type": "error", "msg": "模型没有返回内容，请稍后重试"}
        return

    record = store.update(
        note_id,
        owner_id=owner_id,
        include_legacy=include_legacy,
        notes=notes,
        model=config.llm_model_id,
        last_usage=usage.snapshot(),
    )
    yield {"type": "complete", "notes": notes, "meta": record}
