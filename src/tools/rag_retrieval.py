# RAG Retrieval Strategy — the single retrieval entry point for QA.
#
# NOT a Supervisor Skill (doesn't implement Skill ABC). This is a retrieval
# strategy controller registered as a TOOL so Executor can call it.
#
# Default:  rag_search      (Dense, no reranker)  — fast, 80% of queries
# Escalate: rag_fullsearch  (Dense + Sparse + Graph + Cross-Encoder)
#           triggered when Reflector feedback or user marks answer bad.
#
# The strategy tracks which queries got poor feedback and auto-escalates
# on re-search within the same session. Raw rag_search/rag_fullsearch are
# hidden from the LLM; callers use `rag_skill` and never choose a tier.

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from src.sqlite_utils import connect as sqlite_connect

from . import ToolResult, register_tool
from .doc_scope import build_doc_catalog, resolve_book_filter
from .rag_capacity import limited

logger = logging.getLogger(__name__)

_strategy_instance = None

# A user can report dissatisfaction in one request and re-ask in the next
# request, which may be served by a different uvicorn worker.  Owner-scoped
# escalation state therefore lives in SQLite; the in-process dict stays as an
# L1 cache (and preserves the legacy evaluator API, which never sets an owner).
_STATE_DB_ENV = "RAG_STATE_DB_PATH"


def _state_db_path() -> Path:
    configured = os.environ.get(_STATE_DB_ENV, "").strip()
    if configured:
        return Path(configured)
    return Path(__file__).resolve().parents[2] / "storage" / "rag_state.db"


def _state_conn():
    path = _state_db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite_connect(path)
    # IF NOT EXISTS is cheap; keeping it per-connection also makes the path
    # injectable (tests, per-deployment overrides) without stale module state.
    conn.execute(
        "CREATE TABLE IF NOT EXISTS rag_unsatisfied ("
        " owner_id TEXT NOT NULL,"
        " query TEXT NOT NULL,"
        " updated_at REAL NOT NULL,"
        " PRIMARY KEY (owner_id, query))"
    )
    conn.commit()
    return conn


def _load_owner_unsatisfied(owner_id: str) -> set[str]:
    try:
        conn = _state_conn()
        rows = conn.execute(
            "SELECT query FROM rag_unsatisfied WHERE owner_id = ?", (owner_id,),
        ).fetchall()
        conn.close()
        return {row[0] for row in rows}
    except Exception as e:
        logger.warning("RAG escalation state read failed: %s", e)
        return set()


class RAGRetrievalStrategy:
    """Central handler for RAG retrieval — chooses fast vs full based on state.

    Usage:
        strategy = RAGRetrievalStrategy()
        result = await strategy.search("高斯定理")

        # After bad feedback from Reflector:
        strategy.mark_unsatisfied("高斯定理")
        result = await strategy.search("高斯定理")  # → auto-escalates to full
    """

    def __init__(self):
        # Escalation is per user: one user's "没听懂" must not make another
        # user's identical query slower.  The unscoped set keeps the legacy
        # (single-tenant / evaluation) behaviour.
        self._unsatisfied: set[str] = set()
        self._owner_unsatisfied: dict[str, set[str]] = {}
        self._escalate_session: set[str] = set()

    # ── Public API ──────────────────────────────────────────────────────

    @limited("rag_skill", method=True)
    async def search(
        self, query: str, top_k: int = 5,
        filter_docs: set[str] | None = None,
        force_full: bool = False,
        owner_id: str = "",
    ) -> ToolResult:
        """Retrieve with auto-escalation.

        Default: rag_search (Dense, no reranker)
        Auto-escalate: rag_fullsearch when query was previously unsatisfied
        or the caller explicitly needs the thorough path.
        """
        from .rag_search import run_rag_sync

        should_full = force_full or await run_rag_sync(self._should_escalate, query, owner_id)

        if should_full:
            logger.info("RAGRetrievalStrategy: FULLSEARCH for '%s' (force=%s)",
                         query[:60], force_full)
            from .rag_search import rag_fullsearch
            result = await rag_fullsearch(
                query, top_k=top_k, filter_docs=filter_docs, owner_id=owner_id,
            )
        else:
            from .rag_search import rag_search
            result = await rag_search(
                query, top_k=top_k, filter_docs=filter_docs, owner_id=owner_id,
            )

        return result

    def search_sync(
        self, query: str, top_k: int = 5,
        filter_docs: set[str] | None = None,
        force_full: bool = False,
        owner_id: str = "",
    ) -> ToolResult:
        """Synchronous version of search() — for use with ThreadPoolExecutor.

        Identical logic but calls sync rag_search_sync / rag_fullsearch_sync
        so it can be offloaded to a thread pool for true CPU concurrency.
        """
        should_full = force_full or self._should_escalate(query, owner_id)

        if should_full:
            from .rag_search import rag_fullsearch_sync
            result = rag_fullsearch_sync(
                query, top_k=top_k, filter_docs=filter_docs, owner_id=owner_id,
            )
        else:
            from .rag_search import rag_search_sync
            result = rag_search_sync(
                query, top_k=top_k, filter_docs=filter_docs, owner_id=owner_id,
            )

        return result

    def mark_unsatisfied(self, query: str, session_id: str = "",
                         owner_id: str = ""):
        """Record that this query got poor feedback. Future searches auto-escalate."""
        normalized = query.strip().lower()
        self._bucket(owner_id).add(normalized)
        if owner_id:
            try:
                conn = _state_conn()
                conn.execute(
                    "INSERT OR REPLACE INTO rag_unsatisfied "
                    "(owner_id, query, updated_at) VALUES (?, ?, ?)",
                    (owner_id, normalized, time.time()),
                )
                conn.commit()
                conn.close()
            except Exception as e:
                logger.warning("RAG escalation state write failed: %s", e)
        if session_id:
            self._escalate_session.add(session_id)
        logger.info("RAGRetrievalStrategy: marked '%s' as unsatisfied", query[:60])

    def mark_satisfied(self, query: str, owner_id: str = ""):
        """Clear the escalation flag for a query."""
        normalized = query.strip().lower()
        self._bucket(owner_id).discard(normalized)
        if owner_id:
            try:
                conn = _state_conn()
                conn.execute(
                    "DELETE FROM rag_unsatisfied "
                    "WHERE owner_id = ? AND query = ?",
                    (owner_id, normalized),
                )
                conn.commit()
                conn.close()
            except Exception as e:
                logger.warning("RAG escalation state delete failed: %s", e)
        logger.info("RAGRetrievalStrategy: cleared '%s'", query[:60])

    def reset(self):
        """Clear all escalation state."""
        self._unsatisfied.clear()
        self._owner_unsatisfied.clear()
        self._escalate_session.clear()
        try:
            conn = _state_conn()
            conn.execute("DELETE FROM rag_unsatisfied")
            conn.commit()
            conn.close()
        except Exception as e:
            logger.warning("RAG escalation state reset failed: %s", e)

    # ── Internal ────────────────────────────────────────────────────────

    def _bucket(self, owner_id: str) -> set[str]:
        if not owner_id:
            return self._unsatisfied
        return self._owner_unsatisfied.setdefault(owner_id, set())

    def _should_escalate(self, query: str, owner_id: str = "") -> bool:
        """Check if this owner's query or similar ones should use full search."""
        q = query.strip().lower()
        if owner_id:
            bucket = self._bucket(owner_id) | _load_owner_unsatisfied(owner_id)
        else:
            bucket = self._bucket(owner_id).copy()
        if q in bucket:
            return True
        # Fuzzy match: if any unsatisfied query is a substring or vice versa
        for uq in bucket:
            if uq in q or q in uq:
                return True
        return False


def get_rag_strategy() -> RAGRetrievalStrategy:
    """Get or create the global RAGRetrievalStrategy singleton."""
    global _strategy_instance
    if _strategy_instance is None:
        _strategy_instance = RAGRetrievalStrategy()
    return _strategy_instance


# ── Tool registration (so Executor can call it) ─────────────────────────
#
# rag_search  and rag_fullsearch are separate low-level tools (src/tools/rag_search.py),
# hidden from the LLM. rag_skill is the smart dispatcher — the only retrieval
# tool the model sees. It auto-chooses between fast and full based on feedback
# history; `force_full` is an internal knob for callers that know the question
# is comparative.

def _resolve_tool_scope(books, filter_docs, owner_id: str = ""):
    """Turn an LLM-supplied ``books`` list into the hard ``filter_docs`` set.

    Validation needs the catalog, so it only runs when ``books`` is present.
    Ordinary callers that already pass ``filter_docs`` pay no catalog cost.
    """
    if not books:
        return filter_docs
    catalog = build_doc_catalog(owner_id=owner_id)
    scope, rejected = resolve_book_filter(books, filter_docs, catalog)
    if rejected:
        logger.warning(
            "rag_skill: ignoring books not in the indexed catalog or explicit scope: %s",
            list(rejected),
        )
    return scope


def _attach_scope_metadata(result: ToolResult, scope) -> ToolResult:
    """Record the effective book scope on the result for logs / SSE / tests."""
    if scope:
        result.metadata["books_used"] = sorted(scope)
    return result


@limited("rag_skill")
async def _rag_skill_search(query: str, top_k: int = 5,
                            filter_docs: set[str] | None = None,
                            force_full: bool = False,
                            books: list[str] | None = None,
                            owner_id: str = "") -> ToolResult:
    """Tool wrapper: delegates to RAGRetrievalStrategy.

    ``books`` is the LLM-facing name filter; ``filter_docs`` is the internal
    hard filter.  Both can be present — the result is their intersection, and
    an explicit ``filter_docs`` is never widened by a hallucinated book name.
    """
    from .rag_search import run_rag_sync

    scope = filter_docs
    if books:
        scope = await run_rag_sync(_resolve_tool_scope, books, filter_docs, owner_id=owner_id)
    strategy = get_rag_strategy()
    result = await strategy.search(query, top_k=top_k, filter_docs=scope,
                                   force_full=force_full, owner_id=owner_id)
    return _attach_scope_metadata(result, scope)


def _rag_skill_search_sync(query: str, top_k: int = 5,
                            filter_docs: set[str] | None = None,
                            force_full: bool = False,
                            books: list[str] | None = None,
                            owner_id: str = "") -> ToolResult:
    """Synchronous tool wrapper — for use with ThreadPoolExecutor."""
    scope = _resolve_tool_scope(books, filter_docs, owner_id=owner_id)
    strategy = get_rag_strategy()
    result = strategy.search_sync(query, top_k=top_k, filter_docs=scope,
                                  force_full=force_full, owner_id=owner_id)
    return _attach_scope_metadata(result, scope)


register_tool(
    name="rag_skill",
    description="智能文档检索：默认快速 Dense 检索，历史反馈不佳时自动升级到全量检索。"
                "可用 books 参数限定教材范围（书名来自可检索教材列表）。",
    func=_rag_skill_search,
)
