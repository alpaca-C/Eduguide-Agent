# Gatherer — Stage 1 of GSSC: collect candidate fragments from all sources.
#
# Each Source.fetch() returns a list[Fragment]. The Gatherer runs all sources
# concurrently and flattens the results.

from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod

from .schema import Fragment

logger = logging.getLogger(__name__)


# ── Source interface ────────────────────────────────────────────────────────

class Source(ABC):
    """Abstract source of candidate fragments."""

    def __init__(self, priority: int = 1):
        self.priority = priority

    @abstractmethod
    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        """Collect fragments from this source. May be async (e.g. semantic search)."""
        ...


# ── Built-in sources ────────────────────────────────────────────────────────

class SystemPolicySource(Source):
    """Role & Policies — system instructions, always included (priority 2)."""

    def __init__(self):
        super().__init__(priority=2)

    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        # No per-round status fragment: GSSC is built once per request, so a
        # "current round" line would be stale for Planner/Reflector in later
        # rounds. Those agents get round/feedback through their own prompts.
        return [
            Fragment(
                source="system_policy",
                content=(
                    "你是一个教材答疑助手，基于学生上传的教材内容回答问题。"
                    "回答应该准确、有据可查，引用具体的教材章节。"
                    "对于复杂问题，先分解再逐步回答。"
                    "如果教材中没有相关内容，诚实告知并建议网络搜索。"
                ),
                priority=self.priority,
                metadata={"type": "role"},
            ),
        ]


class UserQuestionSource(Source):
    """The user's current question — always highest priority."""

    def __init__(self):
        super().__init__(priority=2)

    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        feedback = runtime.get("feedback", "")
        content = f"学生提问: {question}"
        if feedback:
            content += f"\n上一轮反馈（需补充）: {feedback}"
        return [Fragment(
            source="user_question",
            content=content,
            priority=self.priority,
            metadata={"question": question},
        )]


class ConversationSource(Source):
    """Recent conversation history from ShortTermMemory."""

    def __init__(self, memory_manager):
        super().__init__(priority=1)
        self._mm = memory_manager

    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        # Prefer the already-recalled MemoryContext (MemoryManager.recall()
        # ran in Supervisor) so one request does not re-read SQLite history.
        mem_ctx = runtime.get("memory_context")
        ctx = ""
        message_count = 0
        if mem_ctx is not None:
            ctx = getattr(mem_ctx, "history_context", "") or ""
            message_count = len(getattr(mem_ctx, "chat_history", []) or [])

        if not ctx.strip() and session_id:
            try:
                history = self._mm.short_term.get_history(session_id)
                ctx = self._mm.short_term.build_context(history)
                message_count = len(history)
            except Exception as e:
                logger.warning("ConversationSource failed: %s", e)
                return []

        if not ctx.strip():
            return []
        return [Fragment(
            source="conversation",
            content=ctx,
            priority=self.priority,
            metadata={"message_count": message_count, "timestamp": time.time()},
        )]


class EpisodicSource(Source):
    """Relevant past experiences from EpisodicMemory.

    Accepts MemoryContext via runtime to avoid redundant ChromaDB queries
    (MemoryManager.recall() already called episodic.recall()).
    """

    def __init__(self, memory_manager):
        super().__init__(priority=1)
        self._mm = memory_manager

    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        # Prefer episodes from runtime MemoryContext (avoids double ChromaDB query)
        mem_ctx = runtime.get("memory_context")
        if mem_ctx is not None and hasattr(mem_ctx, 'episodes'):
            episodes = mem_ctx.episodes or []
        else:
            try:
                episodes = self._mm.episodic.recall(question, top_k=3)
            except Exception as e:
                logger.warning("EpisodicSource failed: %s", e)
                return []

        fragments = []
        for ep in episodes:
            # Build a structured, agent-actionable State block
            parts = [f"历史经验: {ep.question}"]
            if ep.sub_questions:
                parts.append(f"子问题分解: {' | '.join(ep.sub_questions[:5])}")
            if ep.keywords:
                parts.append(f"搜索词: {', '.join(ep.keywords[:5])}")
            if ep.rounds:
                parts.append(f"消耗轮数: {ep.rounds}")
            if ep.insight:
                parts.append(f"教训: {ep.insight}")
            if ep.fix:
                parts.append(f"修复方向: {ep.fix}")
            fragments.append(Fragment(
                source="episodic",
                content="\n".join(parts),
                priority=self.priority,
                metadata={
                    "episode_id": ep.id,
                    "route": ep.route,
                    "insufficiency_type": ep.insufficiency_type,
                    "timestamp": ep.created_at,
                },
            ))
        return fragments


class ToolSource(Source):
    """Available tools and their descriptions."""

    def __init__(self, tool_registry: dict):
        super().__init__(priority=0)
        self._tools = tool_registry

    async def fetch(self, question: str, session_id: str, **runtime) -> list[Fragment]:
        visible = [
            (name, info) for name, info in self._tools.items()
            if info.get("llm_visible", True)
        ]
        if not visible:
            return []
        lines = ["可用工具:"]
        for name, info in visible:
            lines.append(f"- {name}: {info.get('description', '无描述')}")
        return [Fragment(
            source="tool",
            content="\n".join(lines),
            priority=0,
            metadata={"tool_count": len(visible)},
        )]


# ── Gatherer ────────────────────────────────────────────────────────────────

class Gatherer:
    """Stage 1: collect candidate fragments from all sources concurrently."""

    def __init__(self, memory_manager, tool_registry: dict | None = None):
        self._sources: list[Source] = []

        # Static sources — system role, user question, tools (always available)
        self._sources.append(SystemPolicySource())
        self._sources.append(UserQuestionSource())
        self._sources.append(ToolSource(tool_registry or {}))

        # Memory sources — conversation history + cross-session experience
        if memory_manager is not None:
            self._sources.append(ConversationSource(memory_manager))
            self._sources.append(EpisodicSource(memory_manager))

    async def gather(self, question: str, session_id: str = "", **runtime) -> list[Fragment]:
        """Run all sources concurrently, return all fragments."""
        tasks = [src.fetch(question, session_id, **runtime) for src in self._sources]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        fragments: list[Fragment] = []
        for i, r in enumerate(results):
            if isinstance(r, Exception):
                logger.warning("Gatherer: source '%s' failed: %s",
                               type(self._sources[i]).__name__, r)
            else:
                fragments.extend(r)

        logger.info("Gatherer: collected %d fragments from %d sources",
                     len(fragments), len(self._sources))
        return fragments
