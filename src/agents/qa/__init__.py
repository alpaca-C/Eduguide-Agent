# QA Agent Module — 5 sub-agents + orchestrator
#
# Architecture:
#   QuestionRouter → DirectSolver (moderate) / Planner→Executor (complex)
#
# Sub-agents:
#   router.py      — QuestionRouter: difficulty classification
#   solver.py      — DirectSolver: think→act→synthesize for moderate questions
#   planner.py     — Planner: decompose + merge complex questions
#   executor.py    — Executor: concurrent tool execution
#   reflector.py   — Reflector: legacy review agent, not used by calculating
#
# Orchestrator:
#   orchestrator.py — 3-tier routing logic + QA entry point

from .orchestrator import QASystem, answer_question, get_agent
from .router import QuestionRouter
from .solver import DirectSolver
from .planner import Planner
from .executor import Executor
from .reflector import Reflector
from .query_rewriter import QueryRewriter
from .vector_store import DocumentVectorStore, CrossLingualEmbeddingFunction

# Import for registration side effects: QA agents resolve retrieval through the
# tool registry, so rag_search/rag_fullsearch/rag_skill must exist whenever
# this package is imported (not only when the app context happens to load).
from ...tools import rag_retrieval as _rag_retrieval  # noqa: F401
from ...tools import rag_search as _rag_search  # noqa: F401
