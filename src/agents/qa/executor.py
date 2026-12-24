# Executor — complex-path sub-question executor with function-calling Think.
#
# Each sub-question: function-calling Think → (Search?) → Synthesize.
# Sub-questions respect depends_on: results from earlier rounds feed later ones.

from __future__ import annotations

import asyncio
import logging

from langchain_core.messages import HumanMessage, SystemMessage

from ...config import Configuration
from ...prompts.qa.solver import SUB_SOLVER_SYNTHESIZE
from ...tools import ToolResult, get_tool_registry
from ...tools.doc_scope import format_doc_catalog
from ...tools.web_search import (
    WebSearchPermissionRequired,
    get_web_search_permission,
)
from ..base import AgentInput, AgentOutput, BaseAgent
from .visual_context import build_visual_evidence

logger = logging.getLogger(__name__)

# ── Function calling tool schemas ───────────────────────────────────
_EXECUTOR_FC_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "rag_skill",
            "description": "搜索本地上传的教材内容。用于概念查询、定理查找、知识点检索；"
                           "系统会自动选择检索深度。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索查询词"},
                    "books": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "只在这些教材中检索；必须是可检索教材列表中的文件名。"
                                       "留空表示全部教材。"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "搜索互联网获取最新信息。仅当本地教材无相关内容时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索查询词"}
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "chapter_overview",
            "description": "按章节概括教材：章/节讲什么、每章要点、全书结构。"
                           "问“第X章讲了什么”“每章概括”时使用，不要用 rag_skill。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "章节级问题原文"}
                },
                "required": ["query"]
            }
        }
    }
]

# Prompt for function-calling Think: the LLM decides to call a tool or
# answer directly from dependency conclusions.
_SUBSOLVER_THINK_SYSTEM = """你是一个子问题求解器。你需要解决原始问题中的一个子步骤。

**原始问题：** {original_question}
**当前子问题：** {sub_question}

**前置步骤已得出的结论：**
{dep_conclusions}

**可检索教材：**
{doc_catalog}

你可以调用 rag_skill 搜索本地教材、web_search 搜索互联网，或用 chapter_overview 按章节概括教材。
如果前置结论已经完整覆盖了此子问题，不要调用任何工具，直接在回复中给出结论。

判断规则：
- 前置结论已经完整覆盖此子问题 → 不调工具，直接回复 conclusion
- 前置结论部分覆盖但不完整 → 调用工具，query 针对缺失的部分
- 前置结论与此子问题无关或为空 → 调用工具
- 问整章/整本书的内容、要点、结构 → 用 chapter_overview
- 其余概念、定理、知识点问题优先 rag_skill，需要最新信息时使用 web_search
- 只涉及某一本或几本教材时，在 rag_skill 的 books 中填写对应文件名；不确定就留空
- 每条 conclusion 2-4 句话，包含具体公式/定义/数值"""


class Executor(BaseAgent):
    """Complex-path sub-question executor.

    Each sub-question: function-calling Think → (Search?) → Synthesize.
    Uses OpenAI function calling to decide whether and what to search.
    """

    def __init__(self, config: Configuration):
        super().__init__(config)
        self._tools = get_tool_registry()
        self._think_llm = self._make_llm(temperature=0.0, max_tokens=500)
        self._synthesize_llm = self._make_llm(temperature=0.0, max_tokens=600)

    async def run(self, input: AgentInput) -> AgentOutput:
        plan = input.metadata.get("plan", [])
        doc_filter = input.metadata.get("doc_filter")
        original_question = input.metadata.get("original_question", "")
        structured_prompt = input.metadata.get("structured_prompt")
        doc_catalog = input.metadata.get("doc_catalog")
        owner_id = input.metadata.get("owner_id", "")
        try:
            results = await self.execute(plan, doc_filter, original_question,
                                         structured_prompt=structured_prompt,
                                         doc_catalog=doc_catalog,
                                         owner_id=owner_id)
            return AgentOutput(success=True, metadata={"results": results})
        except WebSearchPermissionRequired:
            raise
        except Exception as e:
            return AgentOutput(success=False, error=str(e))

    # ── Public API ──────────────────────────────────────────────────

    async def execute(
        self, plan: list[dict], doc_filter: set[str] | None = None,
        original_question: str = "",
        structured_prompt=None,
        doc_catalog: list[str] | None = None,
        owner_id: str = "",
    ) -> list[dict]:
        """Execute sub-questions in dependency order.

        Each plan item: {
            "id": 1, "question": "...", "keywords": [...],
            "tool": "rag_skill", "depends_on": []
        }

        Returns: [
          {
            "id": 1, "question": "...", "dependencies": [],
            "needed_search": true/false, "tool_used": "rag_skill"/null,
            "keywords_used": [...], "search_results": [ToolResult, ...],
            "conclusion": "sub-question conclusion (2-5 sentences)"
          }, ...
        ]
        """
        from src.harness import _agent_name, budget_exhausted
        _agent_name.set("Executor")

        conclusions: dict[int, str] = {}  # sub_id → conclusion text
        results: list[dict] = []

        # ── Topological rounds: group by depends_on ──
        rounds = self._topological_rounds(plan)
        for round_idx, round_ids in enumerate(rounds):
            # Stop before starting a round we cannot pay for.  The final
            # merge is budget-exempt, so the user still gets an answer built
            # from the rounds that did complete.
            if budget_exhausted():
                logger.warning(
                    "Executor: budget exhausted — skipping rounds %d/%d (%d sub-questions)",
                    round_idx + 1, len(rounds), len(plan) - len(results),
                )
                break
            tasks = []
            for sub_id in round_ids:
                sub = next(s for s in plan if s["id"] == sub_id)
                tasks.append(self._execute_sub_question(
                    sub, conclusions, doc_filter, original_question,
                    structured_prompt, doc_catalog, owner_id=owner_id,
                ))
            round_results = await asyncio.gather(*tasks)
            for r in round_results:
                results.append(r)
                if r["conclusion"]:
                    conclusions[r["id"]] = r["conclusion"]

        return results

    # ── Per sub-question execution ─────────────────────────────────

    async def _execute_sub_question(
        self, sub: dict, conclusions: dict[int, str],
        doc_filter: set[str] | None, original_question: str,
        structured_prompt=None,
        doc_catalog: list[str] | None = None,
        owner_id: str = "",
    ) -> dict:
        """Execute one sub-question: Think → (Search?) → Synthesize."""
        sub_id = sub["id"]
        sub_question = sub.get("question", "")

        # Build dependency conclusions text
        dep_ids = sub.get("depends_on", [])
        dep_conclusions = "\n\n".join(
            f"[子问题{did}] {conclusions.get(did, '（未解决）')}"
            for did in dep_ids
        ) if dep_ids else ""

        gssc_block = self._build_gssc_block(structured_prompt)

        # ── THINK: function-calling decides search or direct answer ─
        decision = await self._think(
            sub_question, dep_conclusions, original_question, gssc_block,
            doc_catalog=doc_catalog,
        )

        # ── ACT ──────────────────────────────────────────────────
        search_results: list[ToolResult] = []
        if decision["needs_search"] and (
            decision["keywords"] or decision["tool"] == "chapter_overview"
        ):
            tool_name = decision["tool"]
            if tool_name not in self._tools:
                tool_name = "rag_skill"
            # Ask before touching the network. Deny is handled inside the
            # tool (it returns a "user declined" result instead of calling
            # Tavily); ask has to surface here because gather() below would
            # otherwise swallow the exception.
            if tool_name == "web_search" and get_web_search_permission() == "ask":
                raise WebSearchPermissionRequired(
                    decision["keywords"] or [sub_question]
                )
            # chapter_overview reads the whole chapter, not a keyword list:
            # one call for the sub-question, not one call per keyword.
            query_list = (
                [sub_question] if tool_name == "chapter_overview"
                else decision["keywords"][:5]
            )
            tool_func = self._tools[tool_name]["func"]
            # Only rag_* and chapter_overview take filter_docs. web_search
            # (query, max_results) takes neither, and passing them raised
            # TypeError inside the gather list-comp — i.e. outside the guard.
            books = decision.get("books") or []
            tasks = []
            for kw in query_list:
                kwargs: dict = {"query": kw}
                if tool_name.startswith("rag_") or tool_name == "chapter_overview":
                    kwargs["filter_docs"] = doc_filter
                    kwargs["owner_id"] = owner_id
                if tool_name == "rag_skill" and books:
                    kwargs["books"] = books
                tasks.append(tool_func(**kwargs))
            raw = await asyncio.gather(*tasks, return_exceptions=True)
            for r in raw:
                if isinstance(r, Exception):
                    search_results.append(ToolResult(
                        tool_name=tool_name, query="",
                        content=f"搜索出错: {r}",
                    ))
                else:
                    search_results.append(r)
        else:
            tool_name = decision["tool"] or ""

        effective_tool = tool_name if search_results else ""
        limited = next((r for r in search_results if r.metadata.get("retrieval_limit")), None)
        if limited:
            search_results = [r for r in search_results if not r.is_error and r.content.strip()]
        # Enrich search results with context from dependency conclusions
        _enriched = [
            r for r in search_results
            if hasattr(r, "content") and r.content and r.content.strip()
        ]
        if _enriched and dep_conclusions:
            enriched_text = self._enrich_query_with_context(_enriched, dep_conclusions)
            if enriched_text:
                _enriched[0] = ToolResult(
                    tool_name=_enriched[0].tool_name,
                    query=_enriched[0].query,
                    content=enriched_text,
                )
        search_results = _enriched if _enriched else search_results

        # ── SYNTHESIZE ───────────────────────────────────────────
        visual_text = ""
        visual_images: list[dict] = []
        if search_results:
            visual_text, visual_images = await build_visual_evidence(
                sub_question, search_results,
            )
            conclusion = await self._synthesize(
                sub_question, dep_conclusions, search_results,
                original_question, gssc_block,
                visual_text=visual_text,
            )
        elif limited:
            conclusion = limited.content
        elif decision["conclusion"]:
            conclusion = decision["conclusion"]
        else:
            conclusion = "（未找到相关信息，无法得出结论）"

        return {
            "id": sub_id,
            "question": sub_question,
            "dependencies": dep_ids,
            "needed_search": decision["needs_search"],
            "tool_used": effective_tool,
            "keywords_used": decision["keywords"],
            "search_results": search_results,
            **({"retrieval_limit": limited.error_detail} if limited and not search_results else {}),
            "images": visual_images,
            "conclusion": conclusion,
        }

    # ── THINK: function calling ──────────────────────────────────

    async def _think(
        self, sub_question: str, dep_conclusions: str,
        original_question: str, gssc_block: str = "",
        doc_catalog: list[str] | None = None,
    ) -> dict:
        """Decide whether to search or answer directly using function calling.

        Returns: {"needs_search": bool, "tool": str, "keywords": [...],
                  "books": [...], "conclusion": str}
        """
        system = _SUBSOLVER_THINK_SYSTEM.format(
            original_question=original_question,
            sub_question=sub_question,
            dep_conclusions=dep_conclusions or "（无，这是第一个子问题）",
            doc_catalog=format_doc_catalog(doc_catalog or []),
        )
        user = "请判断并选择操作。" if not gssc_block else gssc_block
        messages = [SystemMessage(content=system), HumanMessage(content=user)]

        try:
            llm_with_tools = self._think_llm.bind_tools(_EXECUTOR_FC_TOOLS)
            resp = await self._llm_retry(messages, llm=llm_with_tools, max_retries=0)

            tool_calls = getattr(resp, "tool_calls", None) or []
            if tool_calls:
                tc = tool_calls[0]
                args = tc.get("args", {}) or {}
                raw_books = args.get("books") or []
                if isinstance(raw_books, str):
                    raw_books = [raw_books]
                books = [
                    str(book).strip() for book in raw_books
                    if str(book).strip()
                ][:10]
                return {
                    "needs_search": True,
                    "tool": tc.get("name", "rag_skill"),
                    "keywords": [args.get("query", sub_question)],
                    "books": books,
                    "conclusion": "",
                }
            else:
                # LLM chose not to call a tool → direct answer
                conclusion = resp.content.strip() if hasattr(resp, "content") else ""
                if conclusion and len(conclusion) >= 10:
                    return {
                        "needs_search": False,
                        "tool": "",
                        "keywords": [],
                        "books": [],
                        "conclusion": conclusion,
                    }
        except Exception as e:
            logger.warning("Executor: think failed for '%s': %s", sub_question[:40], e)

        # Fallback: always search
        return {
            "needs_search": True, "tool": "rag_skill",
            "keywords": [sub_question], "books": [], "conclusion": "",
        }

    # ── SYNTHESIZE ───────────────────────────────────────────────

    async def _synthesize(
        self, sub_question: str, dep_conclusions: str,
        search_results: list[ToolResult], original_question: str,
        gssc_block: str = "",
        visual_text: str = "",
    ) -> str:
        """Produce a structured conclusion from search results + dep conclusions."""
        parts = []
        for r in search_results:
            if hasattr(r, "content") and r.content and r.content.strip():
                parts.append(r.content.strip()[:800])
        search_text = "\n\n---\n\n".join(parts) if parts else "（无有效搜索结果）"
        if visual_text:
            search_text += "\n\n=== 教材页面视觉证据 ===\n" + visual_text

        prompt = SUB_SOLVER_SYNTHESIZE.format(
            original_question=original_question,
            sub_question=sub_question,
            dep_conclusions=dep_conclusions or "（无）",
            search_results=search_text,
        )
        if gssc_block:
            prompt += "\n\n" + gssc_block

        try:
            resp = await self._llm_retry(
                [SystemMessage(content=prompt),
                 HumanMessage(content="请输出当前子问题的结论。")],
                llm=self._synthesize_llm,
                max_retries=0,
            )
            conclusion = resp.content.strip() if hasattr(resp, "content") else str(resp).strip()
            if conclusion and len(conclusion) >= 10:
                return conclusion
        except Exception as e:
            logger.warning("Executor: synthesize failed for '%s': %s", sub_question[:40], e)

        fallback = f"（综合失败）子问题: {sub_question}\n"
        for r in search_results[:2]:
            if hasattr(r, "content") and r.content:
                fallback += r.content.strip()[:300] + "\n"
        return fallback

    # ── Helpers ──────────────────────────────────────────────────

    @staticmethod
    def _topological_rounds(plan: list[dict]) -> list[list[int]]:
        """Group sub-question IDs into rounds respecting depends_on."""
        if not plan:
            return [[]]
        remaining = {s["id"]: set(s.get("depends_on", [])) for s in plan}
        rounds = []
        while remaining:
            ready = [sid for sid, deps in remaining.items()
                     if not deps or all(d not in remaining for d in deps)]
            if not ready:
                ready = list(remaining.keys())
            rounds.append(ready)
            for sid in ready:
                del remaining[sid]
        return rounds

    @staticmethod
    def _summarize_for_context(
        question: str, results: list, max_chars: int = 500,
    ) -> str:
        """Summarize search result content for injection into dependent steps."""
        if not results:
            return f"Q: {question}"
        parts = []
        header_template = f"Q: {question}"
        sep = "\n---\n"
        # Reserve space for header + separator
        budget = max_chars - len(header_template + sep)
        for r in results[:3]:
            content = getattr(r, "content", None)
            if content and content.strip():
                part = content.strip()[:max(0, budget)]
                budget -= len(part)
                parts.append(part)
                if budget <= 0:
                    break
        if not parts:
            return header_template
        return header_template + sep + "\n---\n".join(parts)

    @staticmethod
    def _enrich_query_with_context(
        results: list[ToolResult], dep_conclusions: str,
    ) -> str:
        """Prepend dependency conclusions to the first search result for context."""
        if not results:
            return ""
        summary = dep_conclusions[:500] if len(dep_conclusions) > 500 else dep_conclusions
        return f"（前置结论摘要）\n{summary}\n\n-----\n\n{results[0].content}"

    @staticmethod
    def _build_gssc_block(structured_prompt) -> str:
        """Extract GSSC sections for Solver context."""
        if structured_prompt is None:
            return ""
        ctx = structured_prompt.sections.get("context", "")
        state = structured_prompt.sections.get("state", "")
        parts = []
        if ctx and ctx != "（无）":
            parts.append(f"## 对话上下文\n{ctx}")
        if state and state != "（无）":
            parts.append(f"## 历史经验\n{state}")
        return "\n\n".join(parts) if parts else ""
