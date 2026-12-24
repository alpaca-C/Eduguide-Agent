# ExerciseTutorSkill — Socratic guided exercise tutor.
#
# activated by frontend toggle ("举一反三" mode).
# executes: rag_search → format Socratic prompt → LLM guided response.
# does NOT give direct answers.

from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage

from ..skill_base import Skill, SkillInput, SkillOutput
from ..factory import create_llm
from ...config import Configuration
from ...tools import get_tool_registry
from ...harness import invoke_llm
from ...harness import _agent_name as _harness_agent_ctx
from .schema import ExerciseTutorParams
from .prompt import EXERCISE_TUTOR_PROMPT

logger = logging.getLogger(__name__)


class ExerciseTutorSkill(Skill):
    """Socratic exercise tutor — guided discovery, not direct answers.

    Activated by frontend toggle ("举一反三" mode).
    Executes: rag_search → format Socratic prompt → LLM guided response.

    This skill is a "toggle" type — Supervisor hard-routes to it when
    tutor_mode is active, without consulting the LLM router.
    """

    def __init__(self, config: Configuration):
        self._config = config

    @property
    def name(self) -> str:
        return "exercise_tutor"

    @property
    def description(self) -> str:
        return (
            "苏格拉底式引导习题讲解。核心能力：①卡点定位——先确定学生卡在哪一步，"
            "不重复已会内容；②分步引导——从卡点开始每次只给一个方向性提示；"
            "③答案核对——学生有答案时不直接说对错，通过复述思路发现漏洞；"
            "④变式检验——讲解后出一道变式题确认理解。"
            "适用工具：rag_search。适用场景：前端勾选\"举一反三\"模式后触发的习题类问题。"
        )

    @property
    def trigger(self) -> str:
        return "toggle"

    @property
    def examples(self) -> list[str]:
        return [
            "这道物理题我把已知量列出来了但不知道下一步用哪个公式",
            "这道数学题完全没思路，不知道怎么下手",
            "帮我看看这道题的答案对吗",
        ]

    async def execute(self, input: SkillInput) -> SkillOutput:
        """Phase 1: rag_search → Phase 2: Socratic LLM response.

        Uses ExerciseTutorParams schema for type-safe parameter extraction.
        """
        question = input.question

        # ── Parse params via schema ──────────────────────────────────
        params = ExerciseTutorParams(
            doc_filter=input.params.get("doc_filter"),
            chat_history=input.params.get("chat_history", []),
            history_ctx=input.params.get("history_ctx", ""),
            attachment_context=input.params.get("attachment_context", ""),
        )

        # ── Phase 1: Retrieve relevant knowledge ──
        observations_text = ""
        tool_call_log: list[dict] = []
        _harness_agent_ctx.set("ExerciseTutor")
        tools = get_tool_registry()
        if "rag_search" in tools:
            try:
                result = await tools["rag_search"]["func"](
                    query=question, filter_docs=params.doc_filter,
                )
                if hasattr(result, "content") and result.content:
                    observations_text = result.content
                tool_call_log.append({
                    "tool": "rag_search", "query": question,
                    "result_len": len(observations_text),
                })
            except Exception as e:
                logger.warning("Exercise tutor search failed: %s", e)
                observations_text = "（暂时无法检索教材内容，请直接引导）"

        if params.attachment_context:
            observations_text = (
                params.attachment_context
                + "\n\n"
                + (observations_text or "（未找到相关教材内容）")
            )

        if not observations_text.strip():
            observations_text = "（未找到相关教材内容，请基于通用知识引导）"

        # ── Phase 2: Generate Socratic guided response ──
        prompt = EXERCISE_TUTOR_PROMPT.format(
            question=question,
            observations=observations_text,
            chat_history=params.history_ctx or "（新对话）",
        )

        try:
            llm = create_llm(self._config, temperature=0.3)
            messages = [
                SystemMessage(content=prompt),
                HumanMessage(content="请开始引导学生。"),
            ]
            resp = await invoke_llm(
                llm, messages,
                agent_name="ExerciseTutor",
                model=self._config.llm_model_id,
            )
            reply = resp.content if hasattr(resp, "content") else str(resp)
        except Exception as e:
            logger.error("Exercise tutor LLM failed: %s", e)
            return SkillOutput(
                reply=f"抱歉，生成引导式回答时出错: {e}",
                success=False, error=str(e),
            )

        return SkillOutput(
            reply=reply,
            rounds=1,
            tool_calls=tool_call_log,
            route="tutor",
            success=True,
        )
