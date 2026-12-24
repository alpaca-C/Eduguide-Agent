"""Chapter overview tool — summarize one chapter or a whole book.

Answers "这一章讲了什么" / "每章概括一下" from the chunks already imported,
using ChapterSummarizer + its SQLite cache.  Unlike rag_search, which returns
top-k paragraphs, this tool reads every chunk of the requested chapter, so a
chapter-level question is answered from the whole chapter.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Optional

from . import ToolErrorType, ToolResult, register_tool

logger = logging.getLogger(__name__)

_vector_store = None
_knowledge_graph = None
_config = None
_summarizer = None

# One tool call may fan out into several LLM calls; keep the burst bounded.
MAX_CHAPTERS_PER_CALL = 15
MAX_CONCURRENT_SUMMARIES = 4
# Above this size a "整本书" question returns the outline plus whatever
# one-liners are already cached, instead of silently starting 13 LLM calls.
BOOK_SUMMARY_THRESHOLD = 6
MAX_DOCS_PER_CALL = 3

_CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
              "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}

_SECTION_NO_RE = re.compile(r"(?<![\d.])(\d{1,2}\.\d{1,2})(?![\d.])")
_CN_CHAPTER_RE = re.compile(r"第\s*([一二三四五六七八九十百零两\d]+)\s*[章篇]")
_EN_CHAPTER_RE = re.compile(r"(?:chapter|chap\.?|ch\.?)\s*(\d{1,3})\b", re.IGNORECASE)
_LEAD_NO_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3})*)")
_CN_TITLE_NO_RE = re.compile(r"^\s*第\s*([一二三四五六七八九十百零两\d]+)\s*[章篇]")
_HEADING_LINE_RE = re.compile(r"^\s*\d{1,3}(?:\.\d{1,3}){1,3}\s+\S.*$", re.MULTILINE)

_CHAPTER_REF_RE = re.compile(
    r"第\s*[一二三四五六七八九十百零两\d]+\s*[章篇]|本章|这章|这一章|该章|此章|"
    r"这一节|本节|每章|各章|逐章|章节|分章|\d{1,2}\.\d{1,2}|全书|整本书|这本书|书本|教材"
)
_OVERVIEW_RE = re.compile(
    r"概括|总结|概览|概述|讲了什么|讲什么|说了什么|说了啥|主要内容|主要|重点|要点|"
    r"知识点|大纲|脉络|梳理|框架|目录|包含哪些|有哪些|分几章|几章"
)
_ALL_CHAPTERS_RE = re.compile(r"每章|各章|逐章|每一章|每个章节|全部章节|所有章节|每\s*个?章")

# "NLP 包含哪些大点 / 有哪些大章 / 分为哪几章" — book-level structure
# questions.  These carry no explicit chapter reference ("大章" is not
# "第X章"), so the old _OVERVIEW_RE + _CHAPTER_REF_RE conjunction rejected
# them and the question fell through to rag_search, which only ever sees the
# top-k paragraphs of whichever chapter happens to rank highest.
_STRUCTURE_ASK_RE = re.compile(
    r"(包含|包括|涵盖|分为|分成|划分成|有)\s*"
    r"(哪些|什么|哪几|哪几个|几个|几)\s*"
    r"(大点|大章|大块|大节|板块|模块|部分|单元|章节|章)"
)
_STRUCTURE_NOUN_RE = re.compile(r"大点|大章|大块|大节|板块")
_KNOWLEDGE_MAP_RE = re.compile(r"知识体系|知识框架|知识地图|知识脉络")


# ── Initialization ──────────────────────────────────────────────────────

def init_chapter_overview(vs=None, kg=None, config=None) -> None:
    """Wire the tool to the vector store / knowledge graph (mirrors init_rag_tool)."""
    global _vector_store, _knowledge_graph, _config, _summarizer
    if vs is not None:
        _vector_store = vs
    if kg is not None:
        _knowledge_graph = kg
    if config is not None:
        _config = config
        _summarizer = None
    logger.info("chapter_overview: initialized (vs=%s, kg=%s)",
                _vector_store is not None, _knowledge_graph is not None)


def _get_summarizer():
    global _summarizer, _config
    if _summarizer is None:
        from ..agents.chapter_summarizer import ChapterSummarizer
        from ..config import Configuration
        if _config is None:
            _config = Configuration()
        _summarizer = ChapterSummarizer(_config)
    return _summarizer


# ── Query understanding ─────────────────────────────────────────────────

def _cn_to_int(text: str) -> int | None:
    if not text:
        return None
    if text.isdigit():
        return int(text)
    total, current = 0, 0
    for ch in text:
        if ch in _CN_DIGITS:
            current = _CN_DIGITS[ch]
        elif ch == "十":
            total += (current or 1) * 10
            current = 0
        elif ch == "百":
            total += (current or 1) * 100
            current = 0
    return total + current or None


def _leading_number(title: str) -> str:
    m = _LEAD_NO_RE.match(title or "")
    return m.group(1) if m else ""


def _chapter_number(title: str) -> int | None:
    m = _CN_TITLE_NO_RE.match(title or "")
    if m:
        return _cn_to_int(m.group(1))
    lead = _leading_number(title)
    if not lead:
        return None
    try:
        return int(lead.split(".")[0])
    except ValueError:
        return None


def _normalized_title_tail(title: str) -> str:
    from ..knowledge.textnorm import normalize_concept_name
    tail = _LEAD_NO_RE.sub("", title or "").strip()
    tail = _CN_TITLE_NO_RE.sub("", tail).strip()
    return normalize_concept_name(tail)


def _title_mentioned(title: str, query_norm: str) -> bool:
    """The chapter name is quoted in the query ("语言模型那一章").

    The whole tail rarely appears verbatim ("LM 语言模型" vs "语言模型"), so
    a CJK run of four or more characters counts too.  Four is the shortest
    length that is still specific in textbook prose.
    """
    import re as _re
    tail = _CN_TITLE_NO_RE.sub("", _LEAD_NO_RE.sub("", title or "")).strip()
    normalized = _normalized_title_tail(title)
    if len(normalized) >= 3 and normalized in query_norm:
        return True
    return any(
        seg in query_norm
        for seg in _re.findall(r"[一-鿿]{4,}", tail)
    )


def resolve_chapters(query: str, titles: list[str]) -> list[str]:
    """Chapter titles the query refers to, in document order.

    Recognises ``8.3``, ``第八章``, ``Chapter 3`` and a chapter title quoted
    verbatim ("词法分析那一章").  Unrecognised queries return [] — the caller
    decides between "whole book" and "no chapter".
    """
    from ..knowledge.textnorm import normalize_concept_name

    q = query or ""
    qnorm = normalize_concept_name(q)
    picked: set[str] = set()

    for no in _SECTION_NO_RE.findall(q):
        for t in titles:
            if _leading_number(t) == no:
                picked.add(t)

    chapter_nos: list[int] = []
    for m in _CN_CHAPTER_RE.finditer(q):
        n = _cn_to_int(m.group(1))
        if n:
            chapter_nos.append(n)
    for m in _EN_CHAPTER_RE.finditer(q):
        chapter_nos.append(int(m.group(1)))
    for n in chapter_nos:
        for t in titles:
            if _chapter_number(t) == n:
                picked.add(t)

    if len(qnorm) >= 4:
        for t in titles:
            if _title_mentioned(t, qnorm):
                picked.add(t)

    return [t for t in titles if t in picked]


def looks_like_chapter_question(query: str) -> bool:
    """True for chapter/book-level overview questions.

    Deliberately conservative: a concept question ("什么是自注意力机制")
    must still go to chunk retrieval, which returns the relevant paragraphs.
    """
    q = query or ""
    if not q.strip():
        return False
    if _ALL_CHAPTERS_RE.search(q) or _KNOWLEDGE_MAP_RE.search(q):
        return True
    if _STRUCTURE_ASK_RE.search(q):
        return True
    if _STRUCTURE_NOUN_RE.search(q) and _OVERVIEW_RE.search(q):
        return True
    if not _OVERVIEW_RE.search(q):
        return False
    return bool(_CHAPTER_REF_RE.search(q))


# ── Helpers ─────────────────────────────────────────────────────────────

def _shares_term(name: str, qnorm: str) -> bool:
    """True when the query names this document (``NLP`` / ``数据库``).

    A whole-file-name match is too strict: the user says "NLP 有哪些大章",
    not "NLP知识体系(1).docx".  So accept a Latin acronym or any 3-char CJK
    run from the file stem.  Three is the shortest run that stays specific
    for book titles ("数据库" yes, "系统" no).
    """
    from ..knowledge.textnorm import normalize_concept_name

    stem = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name or "")
    key = normalize_concept_name(stem)
    if len(key) >= 3 and key in qnorm:
        return True
    if any(tok in qnorm for tok in re.findall(r"[a-z]{2,}", key)):
        return True
    for seg in re.findall(r"[一-鿿]+", stem):
        for i in range(len(seg) - 2):
            if seg[i:i + 3] in qnorm:
                return True
    return False


def _pick_docs(query: str, filter_docs: Optional[set],
               owner_id: str = "") -> list[str]:
    vs = _vector_store
    if vs is None:
        return []
    try:
        names = (
            sorted(filter_docs) if filter_docs
            else list(vs.get_doc_names(owner_id=owner_id) or [])
        )
    except Exception as e:
        logger.warning("chapter_overview: cannot list documents: %s", e)
        return []
    if len(names) <= 1:
        return names

    from ..knowledge.textnorm import normalize_concept_name
    qnorm = normalize_concept_name(query)
    qualified = [name for name in names if _shares_term(name, qnorm)]
    return qualified or names[:MAX_DOCS_PER_CALL]


def _concepts_for_chunks(chunk_ids: list[str], owner_id: str = "") -> list[str]:
    kg = _knowledge_graph
    if kg is None or not chunk_ids:
        return []
    try:
        concepts = kg.get_all_concepts(owner_id=owner_id)
    except Exception as e:
        logger.warning("chapter_overview: concept lookup failed: %s", e)
        return []
    wanted = {re.sub(r"_v\d+$", "", cid) for cid in chunk_ids if cid}
    names: list[str] = []
    for c in concepts:
        cid = re.sub(r"_v\d+$", "", getattr(c, "source_chunk_id", "") or "")
        name = getattr(c, "name", "")
        if cid and cid in wanted and name and name not in names:
            names.append(name)
    return names[:15]


def _one_liner(summary: dict) -> str:
    text = (summary.get("overview") or "").strip()
    if not text:
        return ""
    first = re.split(r"(?<=[。！？!?])", text)[0].strip()
    if len(first) > 60:
        first = first[:60].rstrip("，,；;、") + "…"
    return first


def _headings_from_chunks(chunks: list[dict]) -> list[str]:
    headings: list[str] = []
    for c in chunks:
        for m in _HEADING_LINE_RE.finditer(c.get("text") or ""):
            line = m.group(0).strip()
            if len(line) <= 80 and line not in headings:
                headings.append(line)
    return headings[:12]


def _fallback_block(chapter_title: str, chunks: list[dict]) -> str:
    headings = _headings_from_chunks(chunks)
    lines = [f"### {chapter_title}"]
    # The failure detail goes to metadata, not to the model/user: it may
    # contain provider error text (keys, URLs) with no pedagogical value.
    lines.append("（自动概览暂不可用，以下为该章原文小节标题）")
    if headings:
        lines.extend(f"- {h}" for h in headings)
    else:
        sample = next((c.get("text", "").strip() for c in chunks if c.get("text")), "")
        lines.append(f"- {sample[:200]}")
    return "\n".join(lines)


def _format_summary(summary: dict) -> str:
    lines = [f"### {summary.get('chapter_title', '')}"]
    overview = summary.get("overview", "")
    if overview:
        lines.append(f"概述：{overview}")
    points = summary.get("key_points") or []
    if points:
        lines.append("要点：")
        lines.extend(f"- {p}" for p in points)
    keywords = summary.get("keywords") or []
    if keywords:
        lines.append(f"关键词：{'、'.join(keywords)}")
    if summary.get("truncated"):
        lines.append("（原文较长，概览基于本章前 8000 字）")
    return "\n".join(lines)


def _outline_line(index: int, title: str, summary: Optional[dict]) -> str:
    line = f"{index}. {title}"
    if summary:
        brief = _one_liner(summary)
        if brief:
            line += f" —— {brief}"
    return line


async def _summarize_chapter(doc: str, title: str, chunks: list[dict],
                             sem: asyncio.Semaphore,
                             owner_id: str = "") -> tuple[dict | None, str]:
    async with sem:
        try:
            concepts = _concepts_for_chunks(
                [c.get("chunk_id", "") for c in chunks], owner_id=owner_id,
            )
            summary = await _get_summarizer().summarize(
                doc, title, chunks, concepts=concepts, owner_id=owner_id,
            )
            return summary, ""
        except Exception as e:
            logger.warning("chapter_overview: summarize %s / %s failed: %s", doc, title, e)
            return None, str(e)


# ── Public tool ─────────────────────────────────────────────────────────

async def chapter_overview(query: str, filter_docs: Optional[set] = None,
                           owner_id: str = "") -> ToolResult:
    """Summarize the chapters an overview question refers to.

    Never raises: on missing data or LLM failure it degrades to the chapter's
    own headings so the user still gets a grounded answer.
    """
    if _vector_store is None:
        return ToolResult(
            tool_name="chapter_overview",
            query=query,
            content="（章节概览不可用：向量库未初始化）",
            error=ToolErrorType.NOT_CONFIGURED,
            error_detail="vector store not initialized",
        )

    docs = _pick_docs(query, filter_docs, owner_id=owner_id)
    if not docs:
        return ToolResult(
            tool_name="chapter_overview",
            query=query,
            content="（未找到可用的导入文档）",
            error=ToolErrorType.EMPTY_RESULT,
            error_detail="no documents imported",
        )

    sections: list[str] = []
    metadata: dict = {"docs": docs, "chapters": [], "cached": 0, "generated": 0}
    errors: list[str] = []
    budget_hit = False

    for doc in docs:
        try:
            by_chapter = _vector_store.get_chunks_by_chapter(
                doc, owner_id=owner_id,
            )
        except Exception as e:
            logger.warning("chapter_overview: chunks for %s failed: %s", doc, e)
            by_chapter = {}
        if not by_chapter:
            continue

        try:
            titles = _vector_store.get_document_outline(
                doc, owner_id=owner_id,
            ) or []
        except Exception:
            titles = []
        titles = [t for t in titles if t in by_chapter]
        if not titles:  # outline unavailable — fall back to store order
            titles = list(by_chapter)

        wanted = resolve_chapters(query, titles)
        summarize_all = (
            bool(_ALL_CHAPTERS_RE.search(query))
            or (len(wanted) == 0 and len(titles) <= BOOK_SUMMARY_THRESHOLD)
        )
        if summarize_all and not wanted:
            wanted = titles

        if not wanted:
            # Book-level question on a long book: outline + cached one-liners.
            from ..knowledge.chapter_summaries import get_summary_map
            cached_map = get_summary_map(doc, owner_id=owner_id)
            block = [f"=== 全书概览：《{doc}》（共 {len(titles)} 章） ==="]
            block.extend(_outline_line(i, t, cached_map.get(t))
                         for i, t in enumerate(titles, 1))
            block.append("（如需某几章的详细概览，请指定章节，例如“第 8.3 节讲了什么”）")
            sections.append("\n".join(block))
            metadata["chapters"].append({"doc": doc, "titles": titles, "mode": "outline"})
            continue

        selected = wanted[:MAX_CHAPTERS_PER_CALL]
        sem = asyncio.Semaphore(MAX_CONCURRENT_SUMMARIES)
        tasks = [
            _summarize_chapter(
                doc, title, by_chapter.get(title, []), sem, owner_id=owner_id,
            )
            for title in selected
        ]
        results = await asyncio.gather(*tasks)

        sections.append(f"=== 章节概览：《{doc}》 ===")
        for title, (summary, err) in zip(selected, results):
            if summary:
                sections.append(_format_summary(summary))
                metadata["cached" if summary.get("cached") else "generated"] += 1
            else:
                sections.append(_fallback_block(title, by_chapter.get(title, [])))
                errors.append(f"{title}: {err}")
                if "预算" in (err or ""):
                    budget_hit = True
        if len(wanted) > len(selected):
            sections.append(
                f"（本章共匹配 {len(wanted)} 个章节，本次只概括了前 {len(selected)} 个，可指定其余章节继续）"
            )
        metadata["chapters"].append({
            "doc": doc, "titles": selected, "mode": "summary",
        })

    if budget_hit:
        sections.append(
            "（本次请求的模型调用预算已用尽：未生成概览的章节只列出了小标题。"
            "已生成的章节已缓存，再次提问会从缓存补齐，不会重复消耗预算。）"
        )

    if not sections:
        return ToolResult(
            tool_name="chapter_overview",
            query=query,
            content="（这些文档没有可用的章节信息）",
            error=ToolErrorType.EMPTY_RESULT,
            error_detail="no chapter metadata",
        )

    content = "\n\n".join(sections)
    # Fallback blocks are still grounded content — do not mark the whole
    # result as an error, or DirectSolver's empty-guard would discard it.
    degraded = bool(errors) and metadata["generated"] == 0 and metadata["cached"] == 0
    return ToolResult(
        tool_name="chapter_overview",
        query=query,
        content=content,
        error=None,
        error_detail=errors[0] if degraded else "",
        metadata={**metadata, "degraded": degraded,
                  "errors": errors[:3]},
    )


register_tool(
    "chapter_overview",
    "按章节概括已导入教材的内容。用户问“这章讲了什么”“每章概括”“第X章要点”“这本书的主要内容”时使用；"
    "返回指定章节的概述、要点和关键词，或全书章节大纲。",
    chapter_overview,
)
