# QA Orchestrator — 3-tier routing by task type (not difficulty)
#
# Rewriter + Router run concurrently. Router classifies by task structure:
#   reasoning   → DirectSolver (concurrent RAG + synthesize)
#   calculating → Planner→Solver (merge only when multiple sub-questions)
#
# Tier 0: trivial     → direct answer (1 LLM)
# Tier 1: reasoning   → DirectSolver (concurrent RAG + synthesize)
# Tier 2: calculating → Planner→Solver (merge only when multiple sub-questions)

from __future__ import annotations

import asyncio
import logging
import os

from ...config import Configuration
from ...context_builder import ContextRouter  # deprecated, kept for fallback
from ...context_builder.schema import StructuredPrompt
from ...harness import budget_exempt, budget_exhausted
from ...tools.doc_scope import build_doc_catalog, resolve_doc_scope
from .executor import Executor
from .planner import Planner
from .query_rewriter import QueryRewriter
from .router import QuestionRouter
from .solver import DirectSolver

logger = logging.getLogger(__name__)

MAX_HISTORY_CHARS = 4000  # Max chars of chat_history to inject into prompts
COMPRESS_THRESHOLD = 12   # Messages before compressing older ones into summary

# Comparison questions used to be forced onto rag_fullsearch (CE rerank) before
# even trying the fast dense path.  That made every "A 和 B 有什么区别" pay the
# Cross-Encoder on all sub-queries.  Default now is fast-first: full search is
# reserved for explicit requests / dissatisfaction feedback.
# Set RAG_FORCE_FULL_COMPARISON=1 to restore the old behaviour.
FORCE_FULL_ON_COMPARISON = os.getenv("RAG_FORCE_FULL_COMPARISON", "0") == "1"


class QASystem:
    """Orchestrates the 5-agent QA pipeline with 3-tier difficulty routing."""

    def __init__(self, config: Configuration, gssc_pipeline=None, rag_skill=None,
                 memory_manager=None):
        self._config = config
        self._router = QuestionRouter(config)
        self._solver = DirectSolver(config, gssc_pipeline=gssc_pipeline)
        self._planner = Planner(config)
        self._executor = Executor(config)
        self._rewriter = QueryRewriter(config)  # runs before Router for all questions
        self._gssc = gssc_pipeline        # GSSC Gather→Select→Structure→Compress
        self._ctx_router = ContextRouter()  # deprecated, fallback when GSSC unavailable
        if rag_skill is None:
            from ...tools.rag_retrieval import get_rag_strategy
            rag_skill = get_rag_strategy()
        self._rag_skill = rag_skill
        self._memory = memory_manager      # MemoryManager, for _record_episode()

    # ── Public API ─────────────────────────────────────────────────

    async def answer(
        self, question: str,
        doc_filter: set[str] | None = None,
        chat_history: list[dict] | None = None,
        memory_context: object = None,  # MemoryContext from MemoryManager.recall()
        tutor_mode: bool = False,       # ignored — routing done by Supervisor
        session_id: str = "",
        user_id: str = "",              # for episodic memory recording
        structured_prompt: StructuredPrompt | None = None,
        attachments: list | None = None,       # session-scoped working memory
        attachment_context: str = "",          # pre-built attachment evidence
    ) -> dict:
        """Main entry point. Returns {reply, rounds, tool_calls, route}.

        Flow: GSSC (once) → Rewriter (normalize) → Router (classify) → dispatch.

        ``structured_prompt`` may be supplied by the caller (e.g. Supervisor).
        When omitted, GSSC runs exactly once here and every agent this request
        receives the same object — no per-agent rebuilds.
        """
        self._user_id = user_id  # stored for _record_episode in sub-paths
        # Attachments are working memory only. While they are in play we do
        # not write an episode: a cross-session experience must never encode
        # content the user only attached for this conversation.
        self._suppress_episodes = bool(attachments)
        self._has_attachments = bool(attachments)

        # ── ⓪ GSSC context: build once, share with every agent ──────
        structured = structured_prompt
        if structured is None:
            structured = await self._build_structured(
                question, memory_context, session_id,
                difficulty="", current_round=1,
            )

        # Keep session attachment evidence out of the shared GSSC context.
        # Pass it separately to calculating's Planner and the final synthesis.

        # Build legacy history_ctx
        if memory_context is not None and hasattr(memory_context, 'history_context'):
            history_ctx = memory_context.history_context
        else:
            history_ctx = self._build_history_context(chat_history)

        # Catalog is request-scoped: one cheap listing, shared by the Router
        # prompt and the later scope resolver.
        doc_catalog = build_doc_catalog(owner_id=user_id)

        # ── ① Rewriter + Router: run concurrently (no dependency) ──
        # Router classifies without rewriter keywords — the question + GSSC
        # context + history is sufficient. Rewriter keywords still feed into
        # reasoning path's RAG search.
        rewriter_task = self._run_rewriter(
            question, history_ctx, memory_context, session_id,
            structured_prompt=structured,
        )
        router_task = self._route_question(
            question, history_ctx, memory_context, session_id,
            structured_prompt=structured, doc_catalog=doc_catalog,
        )
        normalized_queries, route_result = await asyncio.gather(
            rewriter_task, router_task,
        )
        difficulty = route_result.metadata.get("difficulty", "reasoning")

        # Resolve the book scope once, before any branch runs.  Explicit UI
        # selection wins; otherwise the Router's target_docs are validated
        # against the catalog; then exact book names in the question.  A
        # request with no signal still searches every indexed book.
        scope = resolve_doc_scope(
            question, doc_filter,
            route_result.metadata.get("target_docs", []),
            doc_catalog,
        )
        if scope.docs:
            doc_filter = scope.docs
            logger.info(
                "[QA] doc scope: %s (source=%s, rejected=%s)",
                sorted(scope.docs), scope.source, list(scope.rejected),
            )
        elif scope.rejected:
            logger.info("[QA] doc scope: all (ignored=%s)", list(scope.rejected))

        def _with_scope(result: dict) -> dict:
            """Attach the effective book scope to the answer payload.

            The API layer forwards this to the UI so "本次检索范围" reflects
            what the retrieval layer actually filtered on, not what the user
            typed.
            """
            if scope.docs:
                result.setdefault("books_used", sorted(scope.docs))
            return result

        # A question that comes with attachments is never a pure greeting:
        # direct_answer() does not see the attachment context.
        if attachments and difficulty == "trivial":
            logger.info("Attachments present → forcing reasoning path for '%s'", question[:40])
            difficulty = "reasoning"

        # ── Pre-flight: dissatisfaction detection ────────────────
        # Short follow-ups like "再详细一点" / "没听懂" are feedback on the
        # previous answer, not new questions. Escalate: mark query → fullsearch,
        # let Router re-classify the follow-up with history context.
        # No longer force calculating — reasoning-type questions should stay
        # in reasoning path with fullsearch, not go through Planner→Solver.
        history_for_detect = chat_history or []
        if not history_for_detect and memory_context is not None:
            history_for_detect = getattr(memory_context, 'chat_history', []) or []
        is_dissatisfied, prev_question = self._detect_dissatisfaction(
            question, history_for_detect,
        )
        if is_dissatisfied and prev_question:
            logger.info(
                "Dissatisfaction detected: '%s' → marking '%s' as unsatisfied (auto fullsearch)",
                question[:40], prev_question[:40],
            )
            if self._rag_skill:
                self._rag_skill.mark_unsatisfied(
                    prev_question, session_id, owner_id=user_id,
                )
            # Retroactively update previous episode — "成功" was premature.
            # Skipped with attachments: this turn must not touch cross-session
            # memory at all.
            if not attachments and self._memory and self._memory.episodic:
                prev_eps = self._memory.episodic.recall(
                    prev_question, top_k=1, user_id=user_id,
                )
                if prev_eps:
                    self._memory.episodic.update(
                        prev_eps[0].id,
                        insight=f"用户反馈不满意: {question}",
                        insufficiency_type="knowledge",
                    )
            # Router already classified the follow-up — it will see history
            # context and should classify as reasoning (not trivial).
            # The mark_unsatisfied above ensures fullsearch on re-search.

        # Trivial: direct answer
        if difficulty == "trivial":
            reply = await self._router.direct_answer(question, history_ctx=history_ctx)
            self._record_episode(question, "trivial", [], 0, True, session_id=session_id)
            return _with_scope(
                {"reply": reply, "rounds": 0, "tool_calls": [], "route": "trivial"}
            )

        # Router decomposition → reasoning execution plan / calculating seed
        decomposition = route_result.metadata.get("decomposition", [])

        # ── Query type detection: single-fact vs comparison ──────
        # Comparisons no longer force the full path by themselves: the fast
        # dense path (plus per-book quota) handles most of them, and full
        # search is entered only when the caller knows it is needed — explicit
        # "查全一点" requests or dissatisfaction follow-ups.
        # RAG_FORCE_FULL_COMPARISON=1 restores the previous always-full
        # behaviour.
        query_type = self._detect_query_type(question, decomposition)
        force_fullsearch = (
            FORCE_FULL_ON_COMPARISON
            and query_type == "comparison"
            and difficulty == "reasoning"
        )
        if query_type == "comparison" and difficulty == "reasoning":
            logger.info(
                "Query type: comparison → %s for '%s'",
                "forcing rag_fullsearch" if force_fullsearch else "fast search first "
                "(auto-escalates to full on dissatisfaction)",
                question[:50],
            )

        # Reasoning: concurrent RAG → synthesize
        if difficulty == "reasoning":
            return _with_scope(await self._handle_reasoning(
                question, doc_filter, chat_history,
                decomposition=decomposition,
                normalized_queries=normalized_queries,
                history_ctx=history_ctx,
                memory_context=memory_context,
                session_id=session_id,
                force_fullsearch=force_fullsearch,
                tool_hint=route_result.metadata.get("tool_hint", ""),
                structured_prompt=structured,
                has_attachments=bool(attachments),
                attachment_context=attachment_context,
                doc_catalog=doc_catalog,
            ))

        # Calculating: Planner → Solver (merge only for multiple steps)
        calc_reason = "dissatisfied" if is_dissatisfied else "router"
        logger.info("[QA] → calculating (reason=%s)", calc_reason)
        return _with_scope(await self._handle_calculating(
            question, doc_filter, chat_history,
            seed_decomposition=decomposition,
            history_ctx=history_ctx,
            memory_context=memory_context,
            session_id=session_id,
            structured_prompt=structured,
            attachment_context=attachment_context,
            doc_catalog=doc_catalog,
        ))

    # ── GSSC context builder helpers ───────────────────────────────

    async def _build_structured(
        self, question: str, memory_context=None, session_id: str = "",
        difficulty: str = "", current_round: int = 0,
        feedback: str = "", planner_output=None, search_results=None,
        current_answer: str = "",
    ) -> StructuredPrompt | None:
        """Build the request-level GSSC context.

        Called once per answer() and shared by Rewriter / Router / Solver /
        Planner / Executor. Returns None when GSSC is unavailable (agents then
        fall back to their legacy ContextRouter paths).
        """
        if self._gssc is None:
            return None
        try:
            return await self._gssc.run(
                question=question,
                session_id=session_id,
                difficulty=difficulty,
                current_round=current_round,
                feedback=feedback,
                planner_output=planner_output,
                search_results=search_results,
                current_answer=current_answer,
                memory_context=memory_context,
            )
        except Exception as e:
            logger.warning("GSSC pipeline failed, falling back to legacy: %s", e)
            return None

    async def _run_rewriter(
        self, question: str, history_ctx: str, memory_context=None, session_id: str = "",
        structured_prompt: StructuredPrompt | None = None,
    ) -> list[str]:
        """Run QueryRewriter before Router. Returns 3-5 normalized search keywords.

        ``structured_prompt`` is the request-level GSSC context built in
        answer() — shared by all agents instead of rebuilt per agent.
        """
        try:
            keywords = await self._rewriter.rewrite(
                question, history=history_ctx,
                structured_prompt=structured_prompt,
            )
            logger.info("Rewriter: '%s' → %d keywords: %s",
                         question[:50], len(keywords), keywords)
            return keywords
        except Exception as e:
            logger.warning("Rewriter failed, using original question: %s", e)
            return [question]

    async def _route_question(
        self, question: str, history_ctx: str, memory_context=None, session_id: str = "",
        structured_prompt: StructuredPrompt | None = None,
        doc_catalog: list[str] | None = None,
    ):
        """Classify difficulty using GSSC (preferred) or legacy ContextRouter."""
        if structured_prompt is not None:
            return await self._router.run(self._mk_input(
                question=question,
                chat_history=history_ctx,
                structured_prompt=structured_prompt,
                doc_catalog=doc_catalog or [],
            ))
        # Legacy fallback
        router_ctx = self._ctx_router.build_router(question, memory_context)
        return await self._router.run(self._mk_input(
            question=question,
            chat_history=history_ctx,
            router_context=router_ctx,
            doc_catalog=doc_catalog or [],
        ))

    # ── Dissatisfaction detection ──────────────────────────────────

    # Patterns that signal the user is NOT asking a new question but
    # expressing dissatisfaction with the previous answer.
    _DISSATISFACTION_PATTERNS: list[str] = [
        "再详细",  "详细一点",  "再细一点",  "更详细",  "具体一点",
        "没听懂",  "没明白",    "不太懂",    "不太明白", "不清楚",
        "再说一遍","重新讲",    "再解释",    "重新解释",
        "能详细",  "能具体",    "能再讲",    "能再说明",
        "太简略",  "太简单",    "不够详细",  "不够清楚",
        "能详细",  "能具体",    "能再讲",    "能再说明",
        "太简略",  "太简单",    "不够详细",  "不够清楚",
        "举个例子","举例说明",  "比如",      "具体说说",
        "还有吗",  "还有别的",  "继续说",    "继续",
        "展开",    "展开讲讲",  "深入",      "深入一点",
    ]

    @staticmethod
    def _detect_dissatisfaction(
        question: str,
        chat_history: list[dict] | None = None,
    ) -> tuple[bool, str]:
        """Detect if this question is a dissatisfaction signal on previous answer.

        Returns (is_dissatisfied, previous_user_question).
        Only returns True when there is a previous user question in chat_history
        to mark as unsatisfied — standalone "展开" with no history is just a
        normal new question.
        """
        q = question.strip()
        if not q or len(q) > 30:
            # Long questions are likely real new questions, not feedback signals
            return False, ""

        # Check if question matches any dissatisfaction pattern
        is_signal = any(p in q for p in QASystem._DISSATISFACTION_PATTERNS)
        if not is_signal:
            return False, ""

        # Must have prior conversation to be a follow-up
        if not chat_history:
            return False, ""

        # Extract the most recent user question from chat history
        prev_q = ""
        for msg in reversed(chat_history):
            if msg.get("role") == "user":
                prev_q = msg.get("content", "").strip()
                break

        if not prev_q or prev_q == q:
            return False, ""

        return True, prev_q

    # ── History context builder ────────────────────────────────────

    def _build_history_context(self, chat_history: list[dict] | None) -> str:
        """Convert chat_history to a compact context string.

        When history exceeds COMPRESS_THRESHOLD messages, older turns
        are summarized. Total output capped at MAX_HISTORY_CHARS.
        """
        if not chat_history:
            return ""

        total = len(chat_history)
        if total <= 6:
            # Short history: include all messages directly
            parts = []
            for msg in chat_history[-6:]:
                role = "学生" if msg.get("role") == "user" else "答疑老师"
                parts.append(f"- {role}: {msg.get('content', '')[:300]}")
            ctx = "【对话历史】\n" + "\n".join(parts)

        elif total <= COMPRESS_THRESHOLD:
            # Medium history: include last 10, truncate older
            parts = []
            for msg in chat_history[-10:]:
                role = "学生" if msg.get("role") == "user" else "答疑老师"
                parts.append(f"- {role}: {msg.get('content', '')[:200]}")
            ctx = f"【对话历史（最近 10 轮，共 {total} 轮）】\n" + "\n".join(parts)

        else:
            # Long history: compress older messages into summary
            recent = chat_history[-8:]
            older = chat_history[:-8]
            summary = self._summarize_sync(older)
            parts = [f"【历史摘要】{summary}"]
            for msg in recent:
                role = "学生" if msg.get("role") == "user" else "答疑老师"
                parts.append(f"- {role}: {msg.get('content', '')[:200]}")
            ctx = f"【对话历史（共 {total} 轮，早期已摘要）】\n" + "\n".join(parts)

        if len(ctx) > MAX_HISTORY_CHARS:
            ctx = ctx[:MAX_HISTORY_CHARS] + "\n...（历史已截断）"
        return ctx

    def _summarize_sync(self, messages: list[dict]) -> str:
        """Simple rule-based summary (no LLM call needed for basic compression).

        Extracts topics from user questions to give the model context about
        what was discussed earlier in the conversation.
        """
        questions = [m.get("content", "")[:100] for m in messages if m.get("role") == "user"]
        if not questions:
            return "（之前的对话）"
        topics = "；".join(q[:60] for q in questions[-5:])
        return f"之前讨论过：{topics}"

    # ── Query type detection ─────────────────────────────────────

    _COMPARISON_PATTERNS: list[str] = [
        "区别",  "对比",  "异同",   "比较",  "不同",
        "相同点", "优缺点", "差异",  "分别",  "各自",
        "哪个更", "哪种更", "哪一个", "有什么不同", "有什么异同",
        " vs ",   "VS ",   "versus", "相比之下", "相较",
        "区别和联系", "异同点", "相较而言",
    ]

    @staticmethod
    def _detect_query_type(question: str, decomposition: list | None = None) -> str:
        """Detect question type: 'single' (one concept) or 'comparison' (multiple concepts).

        Informational only: both types start on the fast dense path.  The type
        is logged so latency/quality investigations can tell comparisons apart,
        and ``RAG_FORCE_FULL_COMPARISON=1`` can still pin comparisons to full
        search for A/B experiments.

        Returns 'single' or 'comparison'.
        """
        q = question
        if any(p in q for p in QASystem._COMPARISON_PATTERNS):
            return "comparison"

        # Also check decomposition if available
        if decomposition:
            decomp_text = " ".join(str(d) for d in decomposition)
            if any(p in decomp_text for p in QASystem._COMPARISON_PATTERNS):
                return "comparison"

        return "single"

    # ── Reasoning path ─────────────────────────────────────────────

    async def _handle_reasoning(
        self, question: str, doc_filter: set[str] | None,
        chat_history: list[dict] | None,
        decomposition: list[str] | None = None,
        normalized_queries: list[str] | None = None,
        history_ctx: str = "",
        memory_context=None,
        session_id: str = "",
        force_fullsearch: bool = False,   # comparison queries → rag_fullsearch
        tool_hint: str = "",              # Router's retrieval-tool suggestion
        structured_prompt: StructuredPrompt | None = None,
        has_attachments: bool = False,    # allow synthesis w/o textbook hits
        attachment_context: str = "",     # session evidence, synthesis only
        doc_catalog: list[str] | None = None,
    ) -> dict:
        """Single-pass concurrent RAG → synthesize. Escalates on empty results."""
        tool_call_log: list[dict] = []

        result = await self._solver.run(self._mk_input(
            question=question, doc_filter=doc_filter,
            chat_history=chat_history, history_ctx=history_ctx,
            decomposition=decomposition or [],
            normalized_queries=normalized_queries or [],
            force_fullsearch=force_fullsearch,
            tool_hint=tool_hint,
            structured_prompt=structured_prompt,
            has_attachments=has_attachments,
            attachment_context=attachment_context,
            owner_id=getattr(self, "_user_id", ""),
        ))
        if not result.success:
            return {"reply": f"处理出错: {result.error}", "rounds": 1,
                    "tool_calls": tool_call_log, "route": "error"}

        meta = result.metadata
        tool_call_log.extend(meta.get("tool_calls", []))

        if meta.get("route") == "retrieval_busy":
            return {"reply": meta["reply"], "rounds": 1,
                    "tool_calls": tool_call_log, "route": "retrieval_busy"}

        if meta.get("route") == "done":
            self._record_episode(question, "reasoning", tool_call_log, 1,
                                 True, session_id=session_id,
                                 keywords_used=normalized_queries)
            return {"reply": meta["reply"], "rounds": 1,
                    "tool_calls": tool_call_log, "route": "reasoning",
                    "images": meta.get("images", [])}

        # Empty or insufficient results → escalate to calculating
        logger.info("[QA] -> calculating (reason=escalated empty results)")
        return await self._handle_calculating(question, doc_filter, chat_history,
                                          seed_decomposition=decomposition or [],
                                          history_ctx=history_ctx,
                                          memory_context=memory_context,
                                          session_id=session_id,
                                          structured_prompt=structured_prompt,
                                          attachment_context=attachment_context,
                                          doc_catalog=doc_catalog)

    # ── Complex path ──────────────────────────────────────────────

    async def _handle_calculating(
        self, question: str, doc_filter: set[str] | None,
        chat_history: list[dict] | None,
        seed_decomposition: list[str] | None = None,
        history_ctx: str = "",
        memory_context=None,
        session_id: str = "",
        structured_prompt: StructuredPrompt | None = None,
        attachment_context: str = "",
        doc_catalog: list[str] | None = None,
    ) -> dict:
        """Planner → Solver, with a single merge call only when needed.

        The old Planner→Solver→Reflector loop cost a third LLM call on every
        request. The math evaluation showed the Reflector's verdict almost
        never changed the answer; its real contribution was answer formatting.
        A single sub-question now returns the Solver's conclusion directly.
        Multiple sub-questions (or session attachments) get one Planner.solve()
        merge call, but no sufficiency verdict and no second round.
        """
        if not history_ctx:
            history_ctx = self._build_history_context(chat_history)
        tool_call_log: list[dict] = []
        visual_images: list[dict] = []

        async def _reasoning_fallback() -> dict:
            fallback = await self._handle_reasoning(
                question, doc_filter, chat_history,
                decomposition=seed_decomposition or [],
                history_ctx=history_ctx,
                memory_context=memory_context,
                session_id=session_id,
                structured_prompt=structured_prompt,
                has_attachments=getattr(self, "_has_attachments", False),
                attachment_context=attachment_context,
                doc_catalog=doc_catalog,
            )
            fallback["route"] = "calculating_fallback"
            return fallback

        if budget_exhausted():
            logger.warning("[QA] calculating: budget exhausted before planning")
            return await _reasoning_fallback()

        # ── PLAN ──────────────────────────────────────────────
        plan_kwargs = dict(
            question=question, feedback="",
            history_ctx=history_ctx,
            seed_decomposition=seed_decomposition,
            owner_id=getattr(self, "_user_id", ""),
            attachment_context=attachment_context,
        )
        if structured_prompt is not None:
            plan_kwargs["structured_prompt"] = structured_prompt
        else:
            plan_kwargs["planner_ctx"] = self._ctx_router.build_planner(
                question, memory_context,
                seed_decomposition=seed_decomposition,
                feedback="", current_round=1,
            )
        plan = await self._planner.plan(**plan_kwargs)
        if not plan:
            logger.warning("[QA] planner returned empty plan")
            return await _reasoning_fallback()

        logger.info("[QA] planner: %d sub-questions", len(plan))

        # ── SOLVE (每个子问题 Think→(Search?)→Synthesize) ────
        solver_records = await self._executor.execute(
            plan, doc_filter, original_question=question,
            structured_prompt=structured_prompt,
            doc_catalog=doc_catalog,
            owner_id=getattr(self, "_user_id", ""),
        )

        for rec in solver_records:
            for r in rec.get("search_results", []):
                if hasattr(r, "tool_name"):
                    tool_call_log.append({
                        "sub_id": rec.get("id"),
                        "tool": r.tool_name, "query": r.query,
                    })
            for image in rec.get("images") or []:
                if image not in visual_images:
                    visual_images.append(image)
        visual_images = visual_images[:3]

        # ── ANSWER ────────────────────────────────────────────
        # A single Solver conclusion can serve as the answer. Merge multiple
        # conclusions or give the final model the full attachment evidence.
        if not solver_records:
            logger.warning("[QA] calculating produced no solver records")
            return await _reasoning_fallback()

        if not attachment_context and all(rec.get("retrieval_limit") for rec in solver_records):
            return {"reply": solver_records[0]["conclusion"], "rounds": 1,
                    "tool_calls": tool_call_log, "route": "retrieval_busy"}

        if len(solver_records) == 1 and not attachment_context:
            reply = str(solver_records[0].get("conclusion") or "")
        else:
            observations = self._format_solver_records(solver_records)
            if attachment_context:
                observations += "\n\n## 本次会话附件资料\n" + attachment_context
            # Solver records are already paid for; failing the final merge
            # would waste them and return an error.
            with budget_exempt():
                reply = await self._planner.solve(
                    question, observations, history_ctx=history_ctx,
                    structured_prompt=structured_prompt,
                )

        if not reply:
            logger.warning("[QA] calculating produced an empty answer")
            return await _reasoning_fallback()

        self._record_episode(
            question, "calculating", tool_call_log, 1, True,
            session_id=session_id, verdict=None,
            plan=plan,
            keywords_used=self._extract_keywords(solver_records),
        )
        return {"reply": reply, "rounds": 1,
                "tool_calls": tool_call_log, "route": "calculating",
                "images": visual_images}

    # ── Episode recording ────────────────────────────────────────

    @staticmethod
    def _format_solver_records(solver_records: list[dict]) -> str:
        """Format solver records for the one-shot merge call."""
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

            meta = []
            if deps:
                meta.append(f"依赖: {deps}")
            if needed:
                meta.append(f"工具: {tool}, 搜索词: {keywords}")
            else:
                meta.append("无需搜索，直接从依赖结论得出")
            meta.append(f"结论: {conclusion if conclusion else '（无结论）'}")
            parts.append(f"### 子问题 {sid}: {question}\n" + "\n".join(meta))

        return "\n\n".join(parts)

    @staticmethod
    def _extract_keywords(solver_records: list[dict]) -> list[str]:
        """Extract search keywords from solver records for episode recording."""
        kws = []
        for rec in (solver_records or []):
            for r in rec.get("search_results", []):
                q = getattr(r, "query", "") or ""
                if q and q not in kws:
                    kws.append(q)
        return kws

    def _record_episode(self, question: str, route: str, tool_calls: list[dict],
                        rounds: int, success: bool, session_id: str = "",
                        verdict: dict | None = None, plan: list[dict] | None = None,
                        keywords_used: list[str] | None = None):
        """Record a structured episode from QA outcome.

        Success episodes capture what worked (sub_questions, keywords, route).
        Failure episodes capture what was missing + how to fix (insight, fix).
        """
        if getattr(self, "_suppress_episodes", False):
            logger.info("[QA] episode recording skipped (session attachments)")
            return
        if self._memory is None or self._memory.episodic is None:
            return
        try:
            # Extract sub-questions and keywords from plan/executor results
            sub_qs = []
            if plan:
                sub_qs = [s.get("question", "") for s in plan if s.get("question")]
            kws = list(keywords_used or [])

            ep_data: dict = {
                "question": question,
                "route": route,
                "sub_questions": sub_qs,
                "keywords": kws,
                "rounds": rounds,
            }

            if verdict is not None:
                # Failure — Reflector tells us what went wrong
                ins_type = verdict.get("insufficiency_type", "")
                missing = verdict.get("missing", [])
                queries = verdict.get("suggested_queries", [])
                issues = verdict.get("issues", [])

                ep_data["insufficiency_type"] = ins_type
                ep_data["insight"] = (
                    f"缺失: {'; '.join(missing)}" if missing else
                    f"问题: {'; '.join(issues)}" if issues else ""
                )
                ep_data["fix"] = " ".join(queries[:3]) if queries else ""
            else:
                # Success — capture what worked for future reference
                ep_data["insight"] = f"{route} 路径一次成功"
                ep_data["fix"] = ""  # no fix needed

            self._memory.episodic.record(ep_data, session_id=session_id,
                                         user_id=getattr(self, '_user_id', ''))
        except Exception as e:
            logger.warning("Failed to record episode: %s", e)

    @staticmethod
    def _mk_input(**metadata) -> object:
        from ..base import AgentInput
        return AgentInput(metadata=metadata)

# ===========================================================================
# Singleton & backward-compat
# ===========================================================================

_agent: QASystem | None = None


def get_agent(config: Configuration, gssc_pipeline=None, rag_skill=None,
              memory_manager=None) -> QASystem:
    """Get or create the QASystem singleton."""
    global _agent
    if _agent is None:
        _agent = QASystem(config, gssc_pipeline=gssc_pipeline, rag_skill=rag_skill,
                          memory_manager=memory_manager)
    return _agent


async def answer_question(
    question: str,
    relevant_chunks: list[str] | None = None,
    graph_context: str = "",
    config: Configuration | None = None,
    chat_history: list[dict] | None = None,
    doc_filter: set[str] | None = None,
) -> str:
    if config is None:
        raise ValueError("config is required")
    agent = get_agent(config)
    result = await agent.answer(question, doc_filter=doc_filter, chat_history=chat_history)
    return result["reply"]
