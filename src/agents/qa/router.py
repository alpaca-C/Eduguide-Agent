# QuestionRouter — 问题分类 + 难度判断

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import HumanMessage, SystemMessage

from ...config import Configuration
from ...context_builder import PromptBuilder, RouterContext
from ...context_builder.schema import StructuredPrompt
from ...prompts.qa.router import ROUTER_PROMPT, SYSTEM_PROMPT
from ...tools.doc_scope import format_doc_catalog
from ..base import AgentInput, AgentOutput, BaseAgent

logger = logging.getLogger(__name__)

# Hints the Router may emit.  Anything else is dropped so a malformed or
# hallucinated tool name can never influence DirectSolver's tool choice.
_ALLOWED_TOOL_HINTS = {
    "rag_search", "rag_fullsearch", "chapter_overview", "web_search", "none", "",
}


class QuestionRouter(BaseAgent):
    """Analyzes question type (task structure, not difficulty).

    Output categories:
    - trivial:     greeting, chitchat, common sense → answer directly
    - reasoning:   conceptual — concurrent RAG + synthesize (DirectSolver)
    - calculating: multi-step computation with value dependencies (Planner→Solver)
    """

    def __init__(self, config: Configuration):
        super().__init__(config)
        self._llm = self._make_llm(max_tokens=200)  # classification task, ~50 tokens output

    async def run(self, input: AgentInput) -> AgentOutput:
        question = input.metadata.get("question", "")
        # Rewriter output — injected into Router prompt for better classification
        keywords = input.metadata.get("rewritten_keywords", [])
        keywords_str = ", ".join(keywords) if keywords else "（无）"
        doc_catalog = input.metadata.get("doc_catalog", [])
        catalog_str = format_doc_catalog(doc_catalog)
        # Accept StructuredPrompt (GSSC, preferred), RouterContext, or legacy string
        structured = input.metadata.get("structured_prompt")
        router_ctx = input.metadata.get("router_context")
        legacy_history = input.metadata.get("chat_history", "")

        try:
            prompt_args = {
                "question": question,
                "keywords": keywords_str,
                "doc_catalog": catalog_str,
            }
            if structured is not None and isinstance(structured, StructuredPrompt):
                messages = [
                    SystemMessage(content=ROUTER_PROMPT.format(**prompt_args)
                                  + "\n\n" + structured.to_prompt()),
                    HumanMessage(content="请分析以上问题的难度和类型。"),
                ]
            elif router_ctx is not None and isinstance(router_ctx, RouterContext):
                messages = PromptBuilder.build(
                    system=ROUTER_PROMPT.format(**prompt_args),
                    context=router_ctx,
                    user="请分析以上问题的难度和类型。",
                )
            else:
                # Legacy path: string concatenation
                prompt = ROUTER_PROMPT.format(**prompt_args)
                if legacy_history:
                    prompt += f"\n\n{legacy_history}"
                messages = [
                    SystemMessage(content=prompt),
                    HumanMessage(content="请分析以上问题的难度和类型。"),
                ]

            resp = await self._llm_retry(messages)
            text = resp.content if hasattr(resp, "content") else str(resp)
            data = self._parse_json(text)
            tool_hint = str(data.get("tool_hint", "") or "").strip().lower()
            if tool_hint not in _ALLOWED_TOOL_HINTS:
                logger.debug("Dropping unknown tool_hint: %r", tool_hint)
                tool_hint = ""
            target_docs = data.get("target_docs", [])
            if isinstance(target_docs, str):
                target_docs = [target_docs]
            if not isinstance(target_docs, list):
                target_docs = []
            target_docs = [
                str(name).strip() for name in target_docs
                if str(name).strip()
            ][:10]
            return AgentOutput(success=True, metadata={
                "difficulty": data.get("difficulty", "reasoning"),
                "reason": data.get("reason", ""),
                "target_docs": target_docs,
                "decomposition": data.get("decomposition", []),
                "tool_hint": tool_hint,
            })
        except Exception as e:
            logger.warning("QuestionRouter failed: %s, defaulting to reasoning", e)
            return AgentOutput(success=True, metadata={
                "difficulty": "reasoning",
                "reason": f"Router failed: {e}",
                "target_docs": [],
                "decomposition": [],
                "tool_hint": "",
            })

    async def direct_answer(self, question: str, history_ctx: str = "") -> str:
        """Answer a trivial question directly (1 LLM call, no tools)."""
        prompt = SYSTEM_PROMPT
        if history_ctx:
            prompt += f"\n\n{history_ctx}\n\n请结合以上对话历史回答学生当前的问题。"
        # This is the only call on the trivial path and it *is* the answer:
        # exempt it so a budget exhausted by earlier work cannot blank it.
        from src.harness import budget_exempt
        with budget_exempt():
            resp = await self._llm_retry([
                SystemMessage(content=prompt),
                HumanMessage(content=question),
            ])
        return resp.content if hasattr(resp, "content") else str(resp)

    @staticmethod
    def _parse_json(text: str) -> dict:
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
        return {}
