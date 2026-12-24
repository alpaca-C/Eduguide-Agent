# AppContext — centralized dependency injection container
#
# Replaces scattered module-level globals (_vector_store, _knowledge_graph,
# _agent, _store, etc.) with a single initialized dataclass.
#
# Usage:
#   from src.context import AppContext, init_context, get_context
#
#   # At app startup:
#   ctx = init_context()
#
#   # In routers / agents:
#   ctx = get_context()
#   agent = ReflectionAgent(ctx.config)
#   results = ctx.vector_store.search(query)

from __future__ import annotations

import os as _os
_os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
# PaddlePaddle 3.x ONEDNN bug workaround on Windows
_os.environ.setdefault("FLAGS_use_onednn", "0")

import logging
from dataclasses import dataclass, field
from typing import Optional

from .config import Configuration
from .knowledge.graph import KnowledgeGraph
from .memory.store import MemoryStore
from .memory.short_term import ShortTermMemory
from .memory.episodic import EpisodicMemory
from .memory.semantic import SemanticMemory
from .memory.manager import MemoryManager
from .memory.working_attachments import WorkingAttachmentStore
from .cache import ExactMatchCache
from .context_builder import GSSCPipeline
from .tools import get_tool_registry
from .tools.rag_retrieval import RAGRetrievalStrategy, get_rag_strategy
from .skills.problem_solve.skill import ProblemSolveSkill
from .skills.exercise_tutor.skill import ExerciseTutorSkill
from .skills import SkillRegistry
from .supervisor import Supervisor

logger = logging.getLogger(__name__)

# Module-level singleton — initialized once at app startup
_ctx: Optional[AppContext] = None


@dataclass
class AppContext:
    """Centralized container for all application-level dependencies.

    Each field represents a shared service that was previously a module-level
    global. This single container enables:
    - Clean test isolation (instantiate a fresh AppContext per test)
    - Clear ownership (one place to see all shared state)
    - Gradual migration to FastAPI Depends (get_context() is already a callable)
    """

    config: Configuration
    memory_store: MemoryStore
    knowledge_graph: KnowledgeGraph

    # Unified memory manager — short_term + episodic + semantic
    memory_manager: MemoryManager = field(default=None, repr=False)

    # Episodic memory (also accessible via memory_manager.episodic)
    episodic_memory: EpisodicMemory = field(default=None, repr=False)

    # Session-scoped attachments from the QA composer (working memory only)
    working_attachments: WorkingAttachmentStore = field(default=None, repr=False)

    # Standalone cache (not part of memory — performance acceleration only)
    exact_cache: ExactMatchCache = field(default=None, repr=False)

    # GSSC context builder pipeline (Gather → Select → Structure → Compress)
    gssc_pipeline: GSSCPipeline = field(default=None, repr=False)

    # RAG retrieval skill (manages fast/full tier switching)
    rag_skill: RAGRetrievalStrategy = field(default=None, repr=False)

    # Supervisor — LLM Agent, reads SkillRegistry metadata to select skills
    supervisor: Supervisor = field(default=None, repr=False)

    # These are initialized lazily to avoid heavy imports at module load time
    chapter_agent: object = field(default=None, repr=False)
    vector_store: object = field(default=None, repr=False)

    # In-memory caches shared across routers
    chapters_cache: dict = field(default_factory=dict)
    uploaded_files: dict = field(default_factory=dict)


def init_context(
    config: Configuration | None = None,
    memory_db_path: str = "",
) -> AppContext:
    """Initialize the application context (called once at startup).

    Args:
        config: Optional pre-built Configuration. If None, loads from env.
        memory_db_path: Optional path for the memory store database.

    Returns:
        The initialized AppContext (also stored as module-level singleton).
    """
    global _ctx

    if config is None:
        config = Configuration.from_env()

    store = MemoryStore(db_path=memory_db_path or config.memory_db_path or "")

    # Path-based imports to avoid circular dependencies at module load
    from .memory import set_memory_store
    set_memory_store(store)

    kg = KnowledgeGraph()

    # Lazy init — heavy objects created on first access via properties
    ctx = AppContext(
        config=config,
        memory_store=store,
        knowledge_graph=kg,
    )

    # Session-scoped chat attachments: files only, never indexed.
    ctx.working_attachments = WorkingAttachmentStore(
        max_bytes=config.chat_attachment_max_mb * 1024 * 1024,
        max_files=config.chat_attachment_max_files,
    )

    # Eager-init light objects — skip in CI to avoid network calls
    _in_ci = _os.environ.get("CI", "") or _os.environ.get("GITHUB_ACTIONS", "")
    if not _in_ci:
        try:
            from .agents.chapterizer import ChapterizerAgent
            ctx.chapter_agent = ChapterizerAgent(config)
        except Exception as e:
            logger.warning("ChapterizerAgent init failed: %s", e)
            ctx.chapter_agent = None
    else:
        logger.info("CI environment detected, skipping ChapterizerAgent init")
        ctx.chapter_agent = None

    from .agents.qa import DocumentVectorStore
    ctx.vector_store = DocumentVectorStore()

    # Wire RAG tool to vector store + knowledge graph (backward compat)
    # Also pass MemoryManager for unified recall path
    from .tools.rag_search import init_rag_tool
    init_rag_tool(vs=ctx.vector_store, kg=ctx.knowledge_graph)

    # Per-chapter summaries read the same chunks; the tool generates lazily
    # and caches to data/chapter_summaries.db.
    from .tools.chapter_overview import init_chapter_overview
    init_chapter_overview(vs=ctx.vector_store, kg=ctx.knowledge_graph, config=config)

    # Build standalone exact-match cache (not part of memory)
    ctx.exact_cache = ExactMatchCache(store)

    # Build EpisodicMemory — cross-session experience recording + semantic recall.
    # Pass retention + embedding config explicitly so behavior does not depend
    # on .env having been loaded before this module is imported.
    ctx.episodic_memory = EpisodicMemory(
        ttl_days=config.episode_ttl_days,
        purge_interval_hours=config.episode_purge_interval_hours,
        embedding_model_path=(
            config.embedding_model_path or config.bge_m3_model_path
        ),
        enable_chroma=config.episodic_enable_chroma,
    )

    # Build unified MemoryManager — short_term + episodic + semantic
    ctx.memory_manager = MemoryManager(
        short_term=ShortTermMemory(store),
        episodic=ctx.episodic_memory,
        semantic=SemanticMemory(ctx.vector_store, ctx.knowledge_graph),
    )
    logger.info("MemoryManager: short_term + episodic + semantic layers ready")

    # Build GSSC context pipeline
    ctx.gssc_pipeline = GSSCPipeline(
        memory_manager=ctx.memory_manager,
        tool_registry=get_tool_registry(),
        token_budget=config.context_token_budget,
        hard_limit=config.context_hard_limit,
        relevance_weight=config.context_relevance_weight,
        recency_weight=config.context_recency_weight,
        min_score=config.context_min_score,
    )
    logger.info("GSSCPipeline: Gather→Select→Structure→Compress ready")

    # The registry's rag_skill tool delegates to this singleton. Constructing a
    # second instance here would split escalation state between the orchestrator
    # (which marks queries unsatisfied) and the tool (which does the searching).
    ctx.rag_skill = get_rag_strategy()
    logger.info("RAGRetrievalStrategy: Dense (default) / Dense+Sparse+Graph+CE (full) ready")

    # Build QASystem → wrap in ProblemSolveSkill → build Supervisor
    # Skip in CI: tests mock their own QASystem instances
    if not _in_ci:
        try:
            from .agents.qa.orchestrator import QASystem
            qa_system = QASystem(config, gssc_pipeline=ctx.gssc_pipeline,
                                rag_skill=ctx.rag_skill,
                                memory_manager=ctx.memory_manager)
            problem_solve = ProblemSolveSkill(qa_system)
            exercise_tutor = ExerciseTutorSkill(config)
            # Build SkillRegistry — Supervisor reads metadata from here
            registry = SkillRegistry()
            registry.register(problem_solve)
            registry.register(exercise_tutor)
            ctx.supervisor = Supervisor(ctx.memory_manager, registry, config)
            logger.info("Supervisor: ready (%d skills: %s)",
                        len(registry), ", ".join(registry.list_names()))
        except Exception as e:
            logger.error("Supervisor init failed (QA will be unavailable): %s", e)
            ctx.supervisor = None
    else:
        logger.info("CI environment, skipping Supervisor init (tests mock it)")
        ctx.supervisor = None

    # Update RAG tool with MemoryManager (enables unified recall path)
    init_rag_tool(memory_manager=ctx.memory_manager)

    # Initialize harness hooks (logging, permissions, rate limits, budget)
    from .harness import init_hooks
    init_hooks(config)

    _ctx = ctx
    logger.info("AppContext initialized successfully")
    return ctx


def get_context() -> AppContext:
    """Get the current application context.

    Raises RuntimeError if init_context() hasn't been called yet.
    """
    if _ctx is None:
        raise RuntimeError(
            "AppContext not initialized. Call init_context() at application startup."
        )
    return _ctx


def reset_context():
    """Reset the context (for testing)."""
    global _ctx
    _ctx = None
