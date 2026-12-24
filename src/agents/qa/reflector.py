# Reflector — 综合所有 Solver 记录 + 判断充分性

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from ...config import Configuration
from ...context_builder.schema import StructuredPrompt
from ...llm_json import extract_json_object
from ...prompts.qa.reflector import REFLECT_ALL_PROMPT
from ...prompts.qa.router import SYSTEM_PROMPT
from ..base import AgentInput, AgentOutput, BaseAgent

logger = logging.getLogger(__name__)


class Reflector(BaseAgent):
    """Legacy: synthesizes a final answer and judges sufficiency.

    Not instantiated by QASystem anymore. Calculating returns the Solver
    conclusion directly, or calls Planner.solve() once for multiple
    sub-questions. Kept for direct unit tests and as a reference
    implementation of the verdict format.
    """

    def __init__(self, config: Configuration):
        super().__init__(config)
        self._llm = self._make_llm()

    # ── Public API ──────────────────────────────────────────────────

    async def run(self, input: AgentInput) -> AgentOutput:
        """BaseAgent entry point — delegates to review_all().

        The orchestrator calls review_all() directly (it needs the raw verdict
        dict, not a wrapped output), but BaseAgent.run is abstract. Without this
        override Reflector could not be instantiated at all, which took down
        QASystem.__init__ → ctx.supervisor = None → every /api/chat returning 503.
        """
        question = input.metadata.get("question", "")
        solver_records = input.metadata.get("solver_records", [])
        history_ctx = input.metadata.get("history_ctx", "")
        structured_prompt = input.metadata.get("structured_prompt")
        attachment_context = input.metadata.get("attachment_context", "")
        try:
            result = await self.review_all(
                question, solver_records,
                history_ctx=history_ctx,
                structured_prompt=structured_prompt,
                attachment_context=attachment_context,
            )
            return AgentOutput(success=True, metadata=result)
        except Exception as e:
            return AgentOutput(success=False, error=str(e))

    async def review_all(
        self, question: str, solver_records: list[dict],
        history_ctx: str = "",
        structured_prompt: StructuredPrompt | None = None,
        attachment_context: str = "",
    ) -> dict:
        """Synthesize final answer from all Solver records + judge sufficiency.

        This replaces the old Planner.solve() + Reflector.review() two-step
        for the complex path. One LLM call sees the entire reasoning chain
        and produces both the final answer and the verdict.

        Args:
            question: The original student question.
            solver_records: List of solver records, each containing:
                {id, question, dependencies, needed_search, tool_used,
                 keywords_used, search_results, conclusion}
            history_ctx: Formatted conversation history.
            structured_prompt: GSSC StructuredPrompt (optional).

        Returns:
            {final_answer, verdict, insufficiency_type, missing,
             suggested_queries, issues, failed_sub_ids}
        """
        # Build solver records text for prompt injection
        records_text = self._format_solver_records(solver_records)

        system_prompt = SYSTEM_PROMPT + "\n\n" + REFLECT_ALL_PROMPT.format(
            question=question, solver_records=records_text,
        )

        # Session attachment evidence: the Reflector writes the final answer,
        # so this is the one calculating-path agent that sees it. Planner and
        # Executor stay attachment-blind by design (they only search the
        # textbook corpus), which keeps the block out of every sub-question
        # call.
        if attachment_context:
            system_prompt += "\n\n## 本次会话附件资料\n" + attachment_context

        if structured_prompt is not None:
            messages = [
                SystemMessage(content=system_prompt + "\n\n" + structured_prompt.to_prompt()),
                HumanMessage(content="请综合所有子问题结论，生成最终答案并判断充分性。"),
            ]
        elif history_ctx:
            messages = [
                SystemMessage(content=system_prompt + f"\n\n{history_ctx}"),
                HumanMessage(content="请综合所有子问题结论，生成最终答案并判断充分性。"),
            ]
        else:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content="请综合所有子问题结论，生成最终答案并判断充分性。"),
            ]

        try:
            # Final answer: exempt from the budget. Solver records are already
            # paid for; failing here would waste them and return an error.
            from src.harness import budget_exempt
            with budget_exempt():
                resp = await self._llm_retry(messages)
            text = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:
            # A transient LLM failure here used to propagate all the way out of
            # QASystem.answer(), killing the whole request after the expensive
            # planning/retrieval already happened. Fall back to "sufficient" so
            # the caller answers with what the solvers already found.
            logger.warning("Reflector LLM call failed, falling back to SUFFICIENT: %s", e)
            fallback = self._parse_json("")
            fallback["reason"] = f"Review failed: {e}"
            return fallback
        data = self._parse_json(text)

        logger.info(
            "Reflector review_all: verdict=%s type=%s missing=%d queries=%d failed_subs=%s",
            data.get("verdict", "?"),
            data.get("insufficiency_type", ""),
            len(data.get("missing", [])),
            len(data.get("suggested_queries", [])),
            data.get("failed_sub_ids", []),
        )
        return data

    @staticmethod
    def _parse_json(text: str) -> dict:
        """Extract the verdict JSON from an LLM response.

        Returns the parsed object laid over a full default verdict, so callers
        can read any key unconditionally. Unparseable output falls back to
        SUFFICIENT: a lost verdict means "answer with what we have" rather than
        burning another Planner→Solver→Reflector round on the same failure.
        """
        defaults: dict = {
            "final_answer": "",
            "verdict": "SUFFICIENT",
            "insufficiency_type": "",
            "missing": [],
            "suggested_queries": [],
            "issues": [],
            "failed_sub_ids": [],
            "reason": "",
        }
        parsed = extract_json_object(text or "")
        if parsed is not None:
            defaults.update(parsed)
            return defaults
        defaults["reason"] = "JSON parse failed: no parsable JSON object in response"
        return defaults

    @staticmethod
    def _format_solver_records(solver_records: list[dict]) -> str:
        """Format solver records into a readable text block for the Reflector prompt."""
        if not solver_records:
            return "（无子问题求解记录）"

        parts = []
        for rec in solver_records:
            sid = rec.get("id", "?")
            question = rec.get("question", "")
            deps = rec.get("dependencies", [])
            needed = rec.get("needed_search", True)
            tool = rec.get("tool_used", "")
            keywords = rec.get("keywords_used", [])
            conclusion = rec.get("conclusion", "")

            header = f"### 子问题 {sid}: {question}"
            meta = []
            if deps:
                meta.append(f"依赖: {deps}")
            if needed:
                meta.append(f"工具: {tool}, 搜索词: {keywords}")
            else:
                meta.append("无需搜索，直接从依赖结论得出")
            meta.append(f"结论: {conclusion if conclusion else '（无结论）'}")

            parts.append(header + "\n" + "\n".join(meta))

        return "\n\n".join(parts)
