# ProblemSolveSkill — wraps the full QA pipeline as a Supervisor-callable skill.
#
# Internal: QASystem.answer() → Router → Planner → Executor → Solver.
# Supervisor only gives it SkillInput and receives SkillOutput.

from __future__ import annotations

import logging

from ..skill_base import Skill, SkillInput, SkillOutput
from ...tools.web_search import WebSearchPermissionRequired
from .schema import ProblemSolveParams

logger = logging.getLogger(__name__)


class ProblemSolveSkill(Skill):
    """全流程教材答疑——包装现有的 QASystem 为 Supervisor 可调用的 Skill。

    This is the default skill — Supervisor routes here when no toggle
    is active and no skill is explicitly specified. It delegates to
    the full QA pipeline (Router → Planner → Executor → Solver).
    """

    def __init__(self, qa_system):
        """Wrap an existing QASystem instance."""
        self._qa = qa_system

    @property
    def name(self) -> str:
        return "problem_solve"

    @property
    def description(self) -> str:
        return (
            "完整的教材答疑流程：问题分类 → 多步规划 → 并发检索 → 结果综合 → 反思审核。"
            "适合所有需要基于教材回答的问题，包括概念定义、公式推导、跨章节比较、综合应用等。"
        )

    @property
    def examples(self) -> list[str]:
        return [
            "什么是库仑定律",
            "高斯定理怎么从库仑定律推导",
            "电场强度和电势有什么区别",
            "麦克斯韦方程组包含哪四个方程",
        ]

    async def execute(self, input: SkillInput) -> SkillOutput:
        """Execute the full QA pipeline.

        Reads QA-specific fields from input.params via ProblemSolveParams schema.
        """
        params = ProblemSolveParams(
            doc_filter=input.params.get("doc_filter"),
            tutor_mode=input.params.get("tutor_mode", False),
            chat_history=input.params.get("chat_history", []),
            session_id=input.params.get("session_id", ""),
            user_id=input.params.get("user_id", ""),
            attachments=input.params.get("attachments", []),
            attachment_context=input.params.get("attachment_context", ""),
        )
        memory_ctx = input.memory_context

        try:
            result = await self._qa.answer(
                question=input.question,
                doc_filter=params.doc_filter,
                chat_history=params.chat_history,
                memory_context=memory_ctx,
                tutor_mode=params.tutor_mode,
                session_id=params.session_id,
                user_id=params.user_id,
                attachments=params.attachments,
                attachment_context=params.attachment_context,
            )
            return SkillOutput(
                reply=result.get("reply", ""),
                rounds=result.get("rounds", 0),
                tool_calls=result.get("tool_calls", []),
                route=result.get("route", "unknown"),
                success=True,
                images=result.get("images", []),
                books_used=result.get("books_used", []),
            )
        except WebSearchPermissionRequired:
            # Let the SSE layer ask the user for approval.
            raise
        except Exception as e:
            logger.error("ProblemSolveSkill failed: %s", e)
            return SkillOutput(
                reply=f"处理出错: {e}",
                success=False,
                error=str(e),
            )
