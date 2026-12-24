# DirectSolver — concurrent RAG → synthesize for moderate questions
#
# Rewriter has been moved upstream (orchestrator runs it before Router).
# DirectSolver now receives decomposition + normalized_queries and runs
# all RAG calls concurrently via asyncio.gather.

from __future__ import annotations

import asyncio
import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from ..base import BaseAgent, AgentInput, AgentOutput
from ...config import Configuration
from ...tools import get_tool_registry, ToolResult
from ...tools.web_search import (
    WebSearchPermissionRequired,
    get_web_search_permission,
)
from ...prompts.qa.router import SYSTEM_PROMPT
from ...prompts.qa.solver import SYNTHESIS_PROMPT

logger = logging.getLogger(__name__)


class DirectSolver(BaseAgent):
    """Handles moderate-difficulty questions: concurrent RAG → synthesize.

    Routes to Planner pipeline if initial search returns insufficient results.
    """

    def __init__(self, config: Configuration, gssc_pipeline=None):
        super().__init__(config)
        self._llm = self._make_llm()
        self._tools = get_tool_registry()
        self._gssc = gssc_pipeline

    async def run(self, input: AgentInput) -> AgentOutput:
        question = input.metadata.get("question", "")
        doc_filter = input.metadata.get("doc_filter")
        chat_history = input.metadata.get("chat_history")
        history_ctx = input.metadata.get("history_ctx", "")
        structured_prompt = input.metadata.get("structured_prompt")
        decomposition = input.metadata.get("decomposition", [])
        normalized_queries = input.metadata.get("normalized_queries", [])
        force_fullsearch = input.metadata.get("force_fullsearch", False)
        tool_hint = input.metadata.get("tool_hint", "")
        has_attachments = input.metadata.get("has_attachments", False)
        attachment_context = input.metadata.get("attachment_context", "")
        owner_id = input.metadata.get("owner_id", "")

        try:
            result = await self._answer(question, doc_filter, chat_history,
                                        history_ctx=history_ctx,
                                        structured_prompt=structured_prompt,
                                        decomposition=decomposition,
                                        normalized_queries=normalized_queries,
                                        force_fullsearch=force_fullsearch,
                                        tool_hint=tool_hint,
                                        has_attachments=has_attachments,
                                        attachment_context=attachment_context,
                                        owner_id=owner_id)
            return AgentOutput(success=True, metadata=result)
        except WebSearchPermissionRequired:
            # Must reach the SSE layer so the user can approve/deny.
            raise
        except Exception as e:
            return AgentOutput(success=False, error=str(e))

    async def _answer(
        self, question: str, doc_filter: set[str] | None,
        chat_history: list[dict] | None,
        history_ctx: str = "",
        structured_prompt=None,
        decomposition: list[str] | None = None,
        normalized_queries: list[str] | None = None,
        force_fullsearch: bool = False,
        tool_hint: str = "",
        has_attachments: bool = False,
        attachment_context: str = "",
        owner_id: str = "",
    ) -> dict:
        """Concurrent RAG → SYNTHESIZE. Rewriter has already run upstream."""
        from src.harness import _agent_name, budget_exempt
        _agent_name.set("DirectSolver")
        observations: list[ToolResult] = []
        tool_call_log: list[dict] = []

        # ── Determine search queries ──
        # Prefer fewer queries: Rewriter's normalized_queries if shorter,
        # otherwise Router's decomposition. Fall back to original question.
        queries: list[str] = []
        decomp_list = [d if isinstance(d, str) else str(d) for d in decomposition] if decomposition else []
        norm_list = list(normalized_queries) if normalized_queries else []
        if decomp_list and norm_list:
            queries = norm_list if len(norm_list) <= len(decomp_list) else decomp_list
        elif decomp_list:
            queries = decomp_list
        elif norm_list:
            queries = norm_list
        else:
            queries = [question]

        # ── Choose retrieval entry ─────────────────────────────────
        # All chunk retrieval goes through rag_skill. The strategy owns the
        # fast/full decision (including auto-escalation from feedback), so the
        # solver only passes the one thing it knows: whether this question
        # genuinely needs the thorough path.
        force_full = force_fullsearch or tool_hint == "rag_fullsearch"
        tool_key = "rag_skill"

        # Router can ask for the internet when the question is about current
        # information the textbooks cannot contain. The call itself is
        # permission-gated by the web_search tool.
        web_only = tool_hint == "web_search" and "web_search" in self._tools
        if web_only:
            tool_key = "web_search"
            queries = queries[:2] or [question]

        # Chapter-level overviews ("第八章讲了什么", "每章概括") cannot be
        # answered from top-k paragraphs: route them to the summarizer, which
        # reads every chunk of the chapter.  One call with the original
        # question — decomposition would only fragment it.  The lexical rule
        # is kept as a high-precision override in case the Router misses.
        if "chapter_overview" in self._tools:
            try:
                from ...tools.chapter_overview import looks_like_chapter_question
                if tool_hint == "chapter_overview" or looks_like_chapter_question(question):
                    tool_key = "chapter_overview"
                    queries = [question]
            except Exception as e:
                logger.debug("chapter overview routing skipped: %s", e)

        logger.info("DirectSolver: %d RAG calls for '%s' via %s (hint=%r, full=%s)",
                     len(queries), question[:50], tool_key, tool_hint, force_full)

        # ── ACT: execute all RAG calls via asyncio.gather ──────────
        if tool_key == "chapter_overview":
            tasks = [
                self._tools[tool_key]["func"](
                    query=q, filter_docs=doc_filter, owner_id=owner_id,
                )
                for q in queries
            ]
        elif tool_key == "web_search":
            tasks = [
                self._tools["web_search"]["func"](query=q)
                for q in queries
            ]
        else:
            tasks = [
                self._tools["rag_skill"]["func"](
                    query=q, filter_docs=doc_filter, force_full=force_full,
                    owner_id=owner_id,
                )
                for q in queries
            ]
        if tool_key == "web_search":
            # No return_exceptions: WebSearchPermissionRequired must reach
            # the SSE layer instead of becoming a plain error result.
            results = await asyncio.gather(*tasks)
        else:
            results = await asyncio.gather(*tasks, return_exceptions=True)
        if tool_key == "chapter_overview":
            failure_name = "chapter_overview"
        elif tool_key == "web_search":
            failure_name = "web_search"
        else:
            failure_name = "rag_fullsearch" if force_full else "rag_search"
        for q, result in zip(queries, results):
            if isinstance(result, Exception):
                logger.warning("DirectSolver %s failed for '%s': %s", failure_name, q, result)
                observations.append(ToolResult(
                    tool_name=failure_name, query=q,
                    content=f"搜索出错: {result}",
                ))
            else:
                observations.append(result)
                result_name = getattr(result, "tool_name", "") or failure_name
                tool_call_log.append({
                    "tool": result_name, "query": q,
                    "result_len": len(result.content) if hasattr(result, "content") else 0,
                })

        # ── EMPTY-RETRIEVAL GUARD ──────────────────────────────
        # Filter out empty / not-configured / error results
        valid_obs = [
            o for o in observations
            if o and not o.is_error and o.content.strip()
            and "未找到相关内容" not in o.content
            and "未初始化" not in o.content
        ]
        # Backpressure is not evidence that a book lacks the requested topic.
        if not valid_obs and not has_attachments:
            limited = next((o for o in observations if o and o.metadata.get("retrieval_limit")), None)
            if limited:
                return {
                    "reply": limited.content,
                    "tool_calls": tool_call_log,
                    "observations": observations,
                    "route": "retrieval_busy",
                }
        # ── Local materials missed → offer the internet ────────────
        # With permission "ask" this raises WebSearchPermissionRequired and
        # the user sees a confirmation. "deny" keeps everything local.
        if (
            not valid_obs
            and not has_attachments
            and not web_only
            and "web_search" in self._tools
            and get_web_search_permission() != "deny"
        ):
            logger.info("DirectSolver: no local hits — asking for web search")
            web_result = await self._tools["web_search"]["func"](query=question)
            if (
                web_result and not web_result.is_error
                and web_result.content.strip()
            ):
                observations.append(web_result)
                valid_obs.append(web_result)
                tool_call_log.append({
                    "tool": "web_search", "query": question,
                    "result_len": len(web_result.content),
                })

        if not valid_obs and not has_attachments:
            logger.info(
                "DirectSolver: all %d observations empty/invalid — refusing to synthesize",
                len(observations),
            )
            denied = get_web_search_permission() == "deny"
            reply = (
                "抱歉，教材中未找到与您问题相关的内容。建议：\n"
                "1. 确认相关教材已上传并处理\n"
                "2. 尝试用更具体的术语重新提问\n"
                "3. 检查是否选对了教材章节"
            )
            if denied:
                reply += "\n4. 本次未授权联网搜索，允许后我再试一次"
            return {
                "reply": reply,
                "tool_calls": tool_call_log,
                "observations": observations,
                "route": "empty_result",
            }

        # ── SYNTHESIZE ──────────────────────────────────────────
        # P1: only for visual questions (or visual chunks) do we pay for a
        # vision call. This runs before compression so its evidence can be
        # re-appended after compression rather than being budgeted away.
        from .visual_context import build_visual_evidence
        visual_text, visual_images = await build_visual_evidence(question, valid_obs)

        if valid_obs:
            obs_text = "\n\n".join(
                f"[{o.tool_name}] {o.content}" for o in valid_obs
            )
        else:
            # Attachments can answer the question even when the textbook
            # index has nothing for it. The evidence itself is in the
            # structured context block built upstream.
            logger.info("DirectSolver: no textbook hits — synthesizing from attachments")
            obs_text = "（教材检索未返回结果；请依据上下文中「本次会话附件资料」回答）"
        # GSSC compress: enforce token budget via configured Compressor
        LIMIT = 4000  # fallback chars when GSSC unavailable
        if self._gssc is not None:
            try:
                from src.context_builder.schema import StructuredPrompt
                from src.context_builder.compress import Compressor
                hard_limit = getattr(self._config, 'context_hard_limit', 2000)
                prompt = StructuredPrompt(sections={"evidence": obs_text, "task": question})
                compressed = Compressor(hard_limit=hard_limit).compress(prompt)
                if compressed.compressed:
                    obs_text = compressed.sections.get("evidence", obs_text)
                    logger.info("DirectSolver: GSSC compressed obs → %d chars", len(obs_text))
            except Exception as e:
                logger.warning("DirectSolver: GSSC compress failed: %s", e)
        elif len(obs_text) > LIMIT:
            obs_text = obs_text[:LIMIT] + "\n...（已截断）"

        if visual_text:
            obs_text += "\n\n=== 教材页面视觉证据 ===\n" + visual_text

        # Build context — prefer GSSC structured prompt, fall back to legacy history_ctx
        if structured_prompt is not None:
            # GSSC sections: use context (conversation) + state (episodic experience)
            ctx_section = structured_prompt.sections.get("context", "")
            state_section = structured_prompt.sections.get("state", "")
            parts = []
            if ctx_section and ctx_section != "（无）":
                parts.append(f"## 对话上下文\n{ctx_section}")
            if state_section and state_section != "（无）":
                parts.append(f"## 历史经验\n{state_section}")
            gssc_block = "\n\n".join(parts) if parts else ""
            history_block = gssc_block + "\n\n" if gssc_block else ""
        else:
            history_block = self._build_context(question, chat_history,
                                                history_ctx=history_ctx)

        # Include attachment evidence when synthesizing the reasoning answer.
        if attachment_context:
            history_block = (
                f"## 本次会话附件资料\n{attachment_context}\n\n" + history_block
            )

        try:
            # Final answer: exempt from the budget so an exhausted request
            # still gets a grounded reply instead of "回答生成失败".
            with budget_exempt():
                synth_resp = await self._llm_retry([
                    SystemMessage(content=SYSTEM_PROMPT + "\n\n" + SYNTHESIS_PROMPT.format(
                        observations=obs_text, question=question,
                    )),
                    HumanMessage(content=history_block + "请基于以上资料回答学生问题。如果资料不足以回答，请明确告知学生而不是编造内容。"),
                ])
            reply = synth_resp.content if hasattr(synth_resp, "content") else str(synth_resp)
        except Exception as e:
            logger.error("DirectSolver synthesis failed: %s", e)
            reply = f"抱歉，回答生成失败: {e}"

        # Detect if result is insufficient → escalate
        escalate = not reply.strip()

        return {
            "reply": reply,
            "tool_calls": tool_call_log,
            "observations": observations,
            "images": visual_images,
            "route": "escalate" if escalate else "done",
        }

    def _tool_descs(self, allowed: set[str]) -> str:
        return "\n".join(
            f"- **{name}**: {info['description']}"
            for name, info in self._tools.items() if name in allowed
        )

    def _build_context(self, question: str, chat_history: list[dict] | None,
                       history_ctx: str = "") -> str:
        ctx = f"**学生问题：** {question}\n\n"
        # Prefer pre-computed history_ctx (from MemoryManager) over raw chat_history
        if history_ctx:
            ctx += history_ctx + "\n\n"
        elif chat_history:
            ctx += "对话历史：\n"
            for msg in chat_history[-10:]:
                role = "学生" if msg.get("role") == "user" else "答疑老师"
                ctx += f"- {role}: {msg.get('content', '')[:300]}\n"
            ctx += "\n"
        return ctx

    def _parse_tool_calls_from_text(self, text: str, allowed: set[str]) -> list[dict]:
        tool_calls = []
        for tool_name in sorted(allowed):
            pattern = rf'{tool_name}\s*[：:]\s*["""]?\s*(.+?)\s*["""]?(?:\n|$)'
            for match in re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE):
                query = match.group(1).strip().strip(""'""')
                if query:
                    tool_calls.append({
                        "name": tool_name, "args": {"query": query},
                        "id": f"fallback_{tool_name}_{len(tool_calls)}",
                    })
        return tool_calls

    async def _execute_tools(self, tool_calls: list[dict], doc_filter: set[str] | None) -> list[ToolResult]:
        tasks = []
        for tc in tool_calls:
            name = tc.get("name", "")
            query = tc.get("args", {}).get("query", "")
            if name not in self._tools:
                continue
            if name == "rag_search":
                tasks.append(self._tools[name]["func"](query=query, filter_docs=doc_filter))
            else:
                tasks.append(self._tools[name]["func"](query=query))
        if not tasks:
            return []
        results = await asyncio.gather(*tasks, return_exceptions=True)
        out = []
        for r in results:
            if isinstance(r, Exception):
                out.append(ToolResult(tool_name="error", query="", content=f"工具执行出错: {r}"))
            else:
                out.append(r)
        return out
