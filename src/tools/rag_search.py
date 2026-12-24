"""RAG search tool — two-tier retrieval.

Default (fast):     Dense top-10 → top-K (vector-store order, no reranker)
Full (fallback):    Dense + Sparse + Graph → Cross-Encoder rerank → top-K
                    (triggered when user marks answer unsatisfactory)

The fast path deliberately skips the Cross-Encoder: BGE-Reranker-v2-m3 is a
568M-parameter model, and paying for it on every ordinary lookup is not worth
the latency. Only the escalated full search reranks.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from typing import Optional

from . import ToolResult, ToolErrorType, register_tool
from ..knowledge.concept_index import ConceptIndex
from ..knowledge.retrieval import retrieve_graph_chunks

logger = logging.getLogger(__name__)

# Lazily set by the app
_vector_store: Optional[object] = None
_knowledge_graph: Optional[object] = None
_memory_manager: Optional[object] = None  # MemoryManager — preferred path

# RRF constant — larger k means more weight to low-ranked items
RRF_K = 60

# "What does this book cover" questions cannot be answered by top-k chunk
# retrieval: the answer is the document's structure, which lives in metadata
# (chapter titles), not in any one paragraph. For these, append the imported
# chapter outline to the retrieval output.
_STRUCTURE_QUERY_RE = re.compile(
    r"(包含|包括|涵盖)\s*(哪些|什么|哪几)"
    r"|有\s*(哪些|什么).{0,6}(大点|大章|大块|大节|板块|知识点|章节|单元|模块|部分|内容|主题|方向|领域)"
    r"|哪些.{0,6}(大点|大章|大块|大节|板块|知识点|章节|单元|模块|部分|内容|主题|方向|领域)"
    r"|(章节|单元|知识点|大纲|目录|提纲|知识体系|知识框架|整体结构|知识领域|主要内容|大点|大章|板块)"
    r"|(讲|说|介绍)了\s*(什么|哪些)"
)


def _summary_one_liner(summary: dict | None) -> str:
    """First sentence of a cached chapter overview, for the outline line."""
    text = ((summary or {}).get("overview") or "").strip()
    if not text:
        return ""
    first = re.split(r"(?<=[。！？!?])", text)[0].strip()
    if len(first) > 60:
        first = first[:60].rstrip("，,；;、") + "…"
    return first


def _document_outline_block(filter_docs: Optional[set] = None,
                            focus_docs: Optional[set] = None,
                            max_docs: int = 5,
                            owner_id: str = "") -> str:
    """Chapter outline of the documents in play, or '' when unavailable.

    ``focus_docs`` (the documents the retrieved chunks came from) narrows the
    outline when the user has not selected a document — otherwise a question
    about one book would list every imported book.
    """
    vs = _vector_store
    if vs is None or not hasattr(vs, "get_document_outline"):
        return ""
    try:
        if filter_docs:
            names = sorted(filter_docs)
        elif focus_docs:
            names = sorted(focus_docs)
        else:
            names = list(vs.get_doc_names(owner_id=owner_id) or [])
    except Exception as e:
        logger.warning("Outline: cannot list documents: %s", e)
        return ""

    sections: list[str] = []
    for name in names[:max_docs]:
        try:
            titles = vs.get_document_outline(name, owner_id=owner_id) or []
        except Exception as e:
            logger.warning("Outline: %s failed: %s", name, e)
            continue
        # One title means a whole-document import — no structure to show.
        if len(titles) < 2:
            continue
        # Cached one-liners make the outline answerable without regenerating;
        # chapters never summarized are listed by title only.
        try:
            from ..knowledge.chapter_summaries import get_summary_map
            cached = get_summary_map(name, owner_id=owner_id)
        except Exception:
            cached = {}
        sections.append(f"《{name}》共 {len(titles)} 个章节/单元：")
        for i, t in enumerate(titles, 1):
            brief = _summary_one_liner(cached.get(t))
            sections.append(f"{i}. {t}" + (f" —— {brief}" if brief else ""))

    if not sections:
        return ""
    return "\n".join(
        ["=== 文档结构（来自已导入章节，按原文顺序） ===", *sections]
    )

# Graph-as-candidate-source knobs.  Off by default: the mode has to clear the
# dense-only evaluation first (see DEVLOG).  GRAPH_RELATED_PER_CONCEPT=0 leaves
# only the relation-evidence mapping, which is the diagnostic configuration.
GRAPH_CANDIDATES = os.getenv("RAG_GRAPH_CANDIDATES", "0") != "0"
GRAPH_HOPS = int(os.getenv("GRAPH_HOPS", "2"))
GRAPH_DECAY = float(os.getenv("GRAPH_DECAY", "0.6"))
GRAPH_MAX_CHUNKS = int(os.getenv("GRAPH_MAX_CHUNKS", "12"))
GRAPH_RELATED_PER_CONCEPT = int(os.getenv("GRAPH_RELATED_PER_CONCEPT", "10"))

# ── Multi-document coverage ─────────────────────────────────────────
# A hard filter over several books still ranks one merged candidate pool, so
# the book whose chunks score highest can fill every top-k slot and the other
# books vanish.  When a multi-book scope is active we reserve slots per book
# and backfill books that never surfaced.
DOC_QUOTA_ENABLED = os.getenv("RAG_DOC_QUOTA", "1") != "0"
MIN_DOC_CHUNKS = max(1, int(os.getenv("RAG_MIN_DOC_CHUNKS", "1")))
MAX_DOC_QUOTA = max(2, int(os.getenv("RAG_MAX_DOCS_PER_QUERY", "8")))
MAX_CANDIDATE_POOL = 50

# ── Cross-Encoder reranker (lazy-loaded once, thread-safe) ──────────
_reranker_model = None
_reranker_tokenizer = None
_reranker_lock = None


def _get_reranker():
    """Lazy-load Cross-Encoder. Thread-safe (double-checked locking).

    CE_MODEL=bge-reranker-base  → BAAI/bge-reranker-base (278M)
    CE_MODEL not set            → local BGE-Reranker-v2-m3 (568M)
    """
    global _reranker_model, _reranker_tokenizer, _reranker_lock
    if _reranker_model is not None:
        return _reranker_model, _reranker_tokenizer

    import threading
    if _reranker_lock is None:
        _reranker_lock = threading.Lock()

    with _reranker_lock:
        if _reranker_model is not None:     # double-check inside lock
            return _reranker_model, _reranker_tokenizer

        try:
            import os as _os
            from pathlib import Path
            from transformers import AutoTokenizer
            use_onnx = _os.environ.get("CE_ONNX", "0") == "1"

            ce_model_name = _os.environ.get("CE_MODEL", "").strip()
            if ce_model_name:
                model_path = ce_model_name
            else:
                model_path = str(Path(__file__).resolve().parent.parent.parent
                               / 'models' / 'reranker' / 'models'
                               / 'BAAI--bge-reranker-v2-m3' / 'snapshots' / 'master')

            if use_onnx:
                from optimum.onnxruntime import ORTModelForSequenceClassification
                _reranker_model = ORTModelForSequenceClassification.from_pretrained(model_path, export=True)
                logger.info("Cross-Encoder loaded (ONNX): %s", model_path)
            else:
                from transformers import AutoModelForSequenceClassification
                _reranker_model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
                logger.info("Cross-Encoder loaded (PyTorch): %s", model_path)
            _reranker_tokenizer = AutoTokenizer.from_pretrained(model_path)

            # Warm up on the loading thread so lazy init doesn't trigger
            # on a different worker thread later (avoids "Tensor on device cpu
            # is not on the expected device meta!" cross-thread error).
            import torch
            with torch.no_grad():
                dummy = _reranker_tokenizer("warmup", return_tensors="pt")
                _reranker_model(**dummy, return_dict=True)
            logger.info("Cross-Encoder warmup done")
        except Exception as e:
            logger.warning("Cross-Encoder reranker unavailable: %s", e)
            return None, None
    return _reranker_model, _reranker_tokenizer


def _ce_rerank(query: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Cross-Encoder rerank: (query, text) pairs → scores → top-k.

    Always scores when there is more than one candidate, even when ``top_k``
    covers the whole pool: callers use the resulting order (and the ``ce_score``
    they carry) for downstream quota selection.  Skipping when everything
    "fits" silently turned the full path into an unranked fusion.
    """
    if len(candidates) <= 1:
        return candidates[:top_k]
    model, tok = _get_reranker()
    if model is None:
        return candidates[:top_k]
    try:
        import torch
        pairs = [(query, c.get("text", "")[:500]) for c in candidates]
        with torch.no_grad():
            inputs = tok(pairs, padding=True, truncation=True, max_length=512, return_tensors='pt')
            scores = model(**inputs, return_dict=True).logits.view(-1).tolist()
        for i, s in enumerate(scores):
            candidates[i]["ce_score"] = float(s)
        candidates.sort(key=lambda x: x.get("ce_score", 0), reverse=True)
    except Exception as e:
        logger.warning("Cross-Encoder rerank failed: %s", e)
    return candidates[:top_k]


def init_rag_tool(vs=None, kg=None, memory_manager=None):
    """Initialize with the app's DocumentVectorStore, KnowledgeGraph, and/or MemoryManager.

    When memory_manager is provided, rag_search() delegates to
    MemoryManager.semantic.search() for unified recall.
    Falls back to vs/kg globals for backward compatibility.
    """
    global _vector_store, _knowledge_graph, _memory_manager
    if vs is not None:
        _vector_store = vs
    if kg is not None:
        _knowledge_graph = kg
    if memory_manager is not None:
        _memory_manager = memory_manager


def get_doc_names(owner_id: str = "") -> list[str]:
    names = set()
    if _vector_store is not None:
        try:
            names.update(_vector_store.get_doc_names(owner_id=owner_id))
        except Exception as e:
            logger.debug("Failed to get doc names from vector store: %s", e)
    if _knowledge_graph is not None:
        try:
            names.update(_knowledge_graph.get_doc_names(owner_id=owner_id))
        except Exception as e:
            logger.debug("Failed to get doc names from knowledge graph: %s", e)
    return sorted(names)


# ── RRF Fusion ──────────────────────────────────────────────────────

def _text_key(item: dict) -> str:
    """Stable dedup key for a chunk, independent of source."""
    text = (item.get("text") or "")[:200]
    return hashlib.md5(text.encode("utf-8", errors="replace")).hexdigest()


def _rrf_fuse(results_by_source: list[tuple[str, list[dict]]], top_k: int) -> list[dict]:
    """Fuse ranked lists from multiple sources via RRF.

    Args:
        results_by_source: [("dense", [...ranked...]), ("sparse", [...]), ("graph", [...])]
        top_k: Number of results to return.

    Returns deduplicated, RRF-scored list sorted by score descending.
    """
    scores: dict[str, dict] = {}  # key → {item, score}

    for source, ranked_list in results_by_source:
        for rank, item in enumerate(ranked_list):
            key = _text_key(item)
            rrf_score = 1.0 / (RRF_K + rank + 1)
            if key not in scores:
                scores[key] = {**item, "rrf_score": rrf_score, "sources": [source]}
            else:
                scores[key]["rrf_score"] += rrf_score
                if source not in scores[key]["sources"]:
                    scores[key]["sources"].append(source)

    # Sort by RRF score descending
    sorted_items = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_items[:top_k]


def _rrf_fuse_weighted(
    results_by_source: list[tuple[str, list[dict], float]], top_k: int,
) -> list[dict]:
    """Weighted RRF fusion — each source has its own weight multiplier.

    Args:
        results_by_source: [("dense", [...], 2.0), ("sparse", [...], 0.5), ...]
            where the third element is the weight multiplier for that source.
    """
    scores: dict[str, dict] = {}

    for source, ranked_list, weight in results_by_source:
        for rank, item in enumerate(ranked_list):
            key = _text_key(item)
            rrf_score = weight / (RRF_K + rank + 1)
            if key not in scores:
                scores[key] = {**item, "rrf_score": rrf_score, "sources": [source]}
            else:
                scores[key]["rrf_score"] += rrf_score
                if source not in scores[key]["sources"]:
                    scores[key]["sources"].append(source)

    sorted_items = sorted(scores.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_items[:top_k]


# ── Tier 1: rag_search (fast — Dense only, no reranker) ────────────

async def rag_search(query: str, top_k: int = 5, filter_docs: Optional[set] = None,
                     owner_id: str = "") -> ToolResult:
    """Default retrieval: dense top-10 → top-K, in vector-store order.

    Fast path. Handles ~80% of queries. No sparse/graph/Cross-Encoder cost.
    """
    return rag_search_sync(query, top_k, filter_docs, owner_id=owner_id)


def rag_search_sync(query: str, top_k: int = 5, filter_docs: Optional[set] = None,
                    owner_id: str = "") -> ToolResult:
    """Synchronous version of rag_search — for use with ThreadPoolExecutor.

    Identical logic to rag_search() but runs as a plain function so it can be
    offloaded to a thread pool for true CPU concurrency (PyTorch releases the GIL).
    """
    if _memory_manager is not None:
        try:
            return _candidates_to_result(
                query, top_k, filter_docs, full=False, owner_id=owner_id,
            )
        except Exception as e:
            logger.warning("MemoryManager semantic search failed, falling back: %s", e)

    return _candidates_to_result(
        query, top_k, filter_docs, full=False, owner_id=owner_id,
    )


# ── Tier 2: rag_fullsearch (Dense + Sparse + Graph + Cross-Encoder) ─

async def rag_fullsearch(query: str, top_k: int = 5, filter_docs: Optional[set] = None,
                         owner_id: str = "") -> ToolResult:
    """Full retrieval: candidates → dedup → Cross-Encoder rerank → top-K.

    Triggered when user feedback indicates the default answer was unsatisfactory.
    Adds 0.5-1s for sparse + graph retrieval.
    """
    return rag_fullsearch_sync(query, top_k, filter_docs, owner_id=owner_id)


def rag_fullsearch_sync(query: str, top_k: int = 5, filter_docs: Optional[set] = None,
                        owner_id: str = "") -> ToolResult:
    """Synchronous version of rag_fullsearch — for use with ThreadPoolExecutor."""
    if _memory_manager is not None:
        try:
            return _candidates_to_result(
                query, top_k, filter_docs, full=True, owner_id=owner_id,
            )
        except Exception as e:
            logger.warning("MemoryManager fullsearch failed, falling back: %s", e)

    return _candidates_to_result(
        query, top_k, filter_docs, full=True, owner_id=owner_id,
    )


# ── KG Query Expansion ──────────────────────────────────────────────

# ── KG FAISS semantic search ──────────────────────────────────────────
_faiss_index = None
_faiss_concept_ids: list[str] = []
_faiss_text_hash: str = ""


def _ensure_kg_faiss(kg, embed_fn, owner_id: str = "") -> bool:
    """Build or load the concept index used for KG semantic search.

    Historical name: this used to be a faiss index.  faiss is not installed in
    this project's venv, so the old implementation raised ImportError and
    returned False on every call — the lookup then degraded to SQL LIKE.  It
    now delegates to the dependency-free numpy ConceptIndex.  Returns True if
    the index is ready, False if there are no concepts or encoding failed.
    """
    global _faiss_index, _faiss_concept_ids, _faiss_text_hash

    idx = ConceptIndex.get(kg, embed_fn, owner_id=owner_id)
    _faiss_index = idx
    _faiss_concept_ids = idx.concept_ids if idx is not None else []
    _faiss_text_hash = idx.text_hash if idx is not None else ""
    return idx is not None


def _search_kg_semantic(query: str, kg, embed_fn, top_k: int = 5,
                        owner_id: str = "") -> list:
    """FAISS semantic search for concepts → concept objects.

    Falls back to kg.search_concepts() (SQL LIKE) if FAISS unavailable.
    """
    if not _ensure_kg_faiss(kg, embed_fn, owner_id=owner_id):
        # Fallback to LIKE
        try:
            return kg.search_concepts(query, limit=top_k, owner_id=owner_id)
        except Exception:
            return []

    try:
        import numpy as np

        q_vec = np.array(embed_fn([query])).astype('float32')
        q_norm = np.linalg.norm(q_vec)
        if q_norm > 0:
            q_vec = q_vec / q_norm

        scores, indices = _faiss_index.search(q_vec, top_k)

        all_concepts = kg.get_all_concepts(owner_id=owner_id)
        concept_by_id = {c.id: c for c in all_concepts}

        MIN_SIM = 0.3
        results = []
        for idx, sim in zip(indices[0], scores[0]):
            if sim <= MIN_SIM or idx < 0 or idx >= len(_faiss_concept_ids):
                continue
            cid = _faiss_concept_ids[idx]
            concept = concept_by_id.get(cid)
            if concept is not None:
                # Keep the similarity so graph expansion can weight seeds by
                # how well they matched the query, not just by rank.
                concept.metadata["kg_sim"] = float(sim)
                results.append(concept)

        if results:
            logger.info("[KG FAISS] '%s' → %d concepts (top sim=%.3f)",
                       query[:50], len(results), float(scores[0][0]))
        return results
    except Exception as e:
        logger.warning("[KG FAISS] search failed: %s, falling back to LIKE", e)
        try:
            return kg.search_concepts(query, limit=top_k, owner_id=owner_id)
        except Exception:
            return []


# ── KG Query Expansion ───────────────────────────────────────────────


def _expand_query_from_kg(
    query: str, kg, top_k: int = 5, embed_fn=None, owner_id: str = "",
) -> tuple[str, list[dict]]:
    """Extract expansion terms and context from Knowledge Graph.

    Searches KG for matching concepts, collects concept names + neighbor
    names as expansion terms, and builds structured context for the LLM.
    The returned context items also carry the matched ConceptNode, which is
    what the graph-candidate arm uses as its seeds.

    Returns (expanded_query, graph_context_items).
    """
    if kg is None:
        return query, []
    embed_fn = embed_fn if embed_fn is not None else getattr(_vector_store, "_ef", None)
    if embed_fn is None:
        return query, []

    try:
        concepts = _search_kg_semantic(
            query, kg, embed_fn, top_k=top_k, owner_id=owner_id,
        )
    except Exception as e:
        logger.warning("KG search failed during query expansion: %s", e)
        return query, []

    if not concepts:
        return query, []

    terms: list[str] = []
    context_items: list[dict] = []

    for c in concepts:
        if c.name and c.name not in terms:
            terms.append(c.name)

        neighbors = kg.get_neighbors(c.id, owner_id=owner_id)
        if neighbors:
            c.metadata["neighbors"] = [
                {"name": n["concept_name"], "relation": n["relation_type"]}
                for n in neighbors[:5]
            ]
        context_items.append({"concept": c, "neighbors": neighbors})

        # Neighbor names as secondary expansion terms
        for n in neighbors[:3]:
            name = n.get("concept_name", "")
            if name and name not in terms:
                terms.append(name)

    # Cap expansion terms to avoid query explosion
    expansion = " ".join(terms[:10])
    expanded = f"{query} {expansion}"
    logger.info("[KG expand] %d concepts → %d terms → query len %d → %d",
                 len(concepts), len(terms[:10]), len(query), len(expanded))
    return expanded, context_items


# ── Helpers ──────────────────────────────────────────────────────────


def _collect_dense(vs, query: str, top_k: int, filter_docs,
                   candidates: list, seen_ids: set,
                   source: str = "dense", owner_id: str = ""):
    """Dense retrieval helper — search and dedup-append to candidates."""
    try:
        dense = vs._search_dense(
            query, top_k, filter_docs=filter_docs, owner_id=owner_id,
        ) or []
    except Exception as e:
        logger.warning("Dense search failed: %s", e)
        return
    if not dense and hasattr(vs, 'search'):
        try:
            dense = vs.search(
                query, top_k, filter_docs=filter_docs, owner_id=owner_id,
            ) or []
        except Exception:
            pass
    for r in dense:
        cid = r.get("chunk_id", "")
        if cid and cid not in seen_ids:
            seen_ids.add(cid)
            r["source"] = r.get("source", source)
            candidates.append(r)


def _collect_sparse(vs, query: str, top_k: int, filter_docs,
                    candidates: list, seen_ids: set,
                    precision_filter: bool = True, owner_id: str = ""):
    """Sparse (jieba BM25) retrieval helper — dedup-append to candidates.

    Args:
        precision_filter: apply the historical "≥ top_score × 0.5, max 3"
            high-confidence filter. Correct where sparse only supplements
            dense; wrong when BM25 *is* the ranking.
    """
    try:
        sparse = vs._search_sparse(
            query, top_k=top_k, filter_docs=filter_docs, owner_id=owner_id,
        ) or []
    except Exception as e:
        logger.warning("Sparse search failed: %s", e)
        return
    if precision_filter and sparse:
        top_score = sparse[0].get("score", 0)
        threshold = top_score * 0.5 if top_score > 0 else 0
        sparse = [r for r in sparse if r.get("score", 0) >= threshold][:3]
    for r in sparse:
        cid = r.get("chunk_id", "")
        if cid and cid not in seen_ids:
            seen_ids.add(cid)
            r["source"] = "sparse"
            candidates.append(r)


def _apply_concept_hints(candidates: list[dict], kg, query: str, embed_fn=None,
                         owner_id: str = ""):
    """Prepend concept prefix to chunk text before CE (eval-aligned).

    Searches KG for concepts matching the query, then prepends
    "相关知识点[概念名]: " to the text of chunks associated with
    those concepts. This lets CE consider concept relevance in scoring.
    """
    embed_fn = embed_fn if embed_fn is not None else getattr(_vector_store, "_ef", None)
    if embed_fn is None:
        return
    try:
        concepts = _search_kg_semantic(
            query, kg, embed_fn, top_k=3, owner_id=owner_id,
        )
    except Exception:
        return

    if not concepts:
        return

    # Build chunk_id → concept prefix map
    hints: dict[str, str] = {}
    for c in concepts:
        prefix = f"相关知识点[{c.name}]: "
        # source_chunk_id
        cid = c.source_chunk_id or f"kg:{c.id}"
        if cid and cid not in hints:
            hints[cid] = prefix
        # related_chunk_ids (e.g. "ch1,ch2,ch3")
        if c.related_chunk_ids:
            for rid in c.related_chunk_ids.split(","):
                rid = rid.strip()
                if rid and rid not in hints:
                    hints[rid] = prefix

    if not hints:
        return

    # Prepend prefix to matching candidate texts
    for item in candidates:
        cid = item.get("chunk_id", "")
        prefix = hints.get(cid, "")
        if prefix and not (item.get("text") or "").startswith(prefix):
            item["text"] = prefix + (item.get("text") or "")


# ── Core logic: collect → CE rerank → format ────────────────────────

def _collect_graph(vs, hits, filter_docs, candidates: list, seen_ids: set,
                   owner_id: str = "") -> dict:
    """Resolve graph hits to chunk records and append the new ones."""
    stats = {"hits": len(hits), "missing": 0, "filtered": 0, "added": 0}
    pending = [h for h in hits if h.chunk_id not in seen_ids]
    if not pending:
        return stats

    try:
        records = vs.get_chunks_by_ids(
            [h.chunk_id for h in pending], owner_id=owner_id,
        )
    except Exception as e:  # a failed lookup must not sink the whole search
        logger.warning("Graph candidate lookup failed: %s", e)
        stats["missing"] = len(pending)
        return stats

    for hit in pending:
        record = records.get(hit.chunk_id)
        if record is None:
            stats["missing"] += 1
            continue
        # Chroma may store a suffixed id; dedupe on the id it actually returned.
        returned_id = record["chunk_id"]
        if returned_id in seen_ids:
            continue
        if filter_docs and record.get("doc_filename", "") not in filter_docs:
            stats["filtered"] += 1
            continue
        seen_ids.add(returned_id)
        candidates.append({
            "chunk_id": returned_id,
            "text": record.get("text", ""),
            "doc_filename": record.get("doc_filename", ""),
            "chapter_title": record.get("chapter_title", ""),
            "element_type": record.get("element_type", "text"),
            "metadata": dict(record.get("metadata") or {}),
            "source": "graph",
            "graph_score": hit.score,
            "graph_via": hit.via,
            "graph_relation": hit.relation_type,
            "graph_seed": hit.seed_name,
        })
        stats["added"] += 1
    return stats


def _doc_quota(
    ranked: list[dict], top_k: int, docs, min_per_doc: int = 1,
) -> tuple[list[dict], dict]:
    """Select up to ``top_k`` items, reserving slots for every book.

    ``docs`` is the book scope; ``ranked`` is the full ranked candidate list.
    Books that contributed no candidate are simply absent from the result —
    the caller backfills them with a per-book lookup.

    Selection happens in two passes: first one slot per book (in global rank
    order), then the remaining slots by rank.  The output keeps rank order.
    """
    names = [doc for doc in sorted(docs or ()) if doc]
    if len(names) < 2 or top_k <= 0:
        return list(ranked[:top_k]), {}

    per_doc = max(1, min(min_per_doc, top_k // len(names)))
    counts = {doc: 0 for doc in names}
    chosen: list[tuple[int, dict]] = []
    used: set[int] = set()

    for idx, item in enumerate(ranked):
        if len(chosen) >= top_k:
            break
        doc = item.get("doc_filename", "")
        if doc in counts and counts[doc] < per_doc:
            chosen.append((idx, item))
            used.add(idx)
            counts[doc] += 1

    for idx, item in enumerate(ranked):
        if len(chosen) >= top_k:
            break
        if idx not in used:
            chosen.append((idx, item))
            used.add(idx)

    chosen.sort(key=lambda pair: pair[0])
    stats = {
        "per_doc_min": per_doc,
        "covered": sum(1 for doc in names if counts[doc] > 0),
        "requested_docs": len(names),
    }
    return [item for _, item in chosen], stats


def _backfill_doc(
    vs, query: str, doc: str, limit: int,
    seen_ids: set[str], full: bool,
    owner_id: str = "",
) -> list[dict]:
    """Retrieve chunks from one book that the global ranking missed."""
    if vs is None or limit <= 0:
        return []
    try:
        items = vs._search_dense(
            query, limit, filter_docs={doc}, owner_id=owner_id,
        ) or []
    except Exception as e:
        logger.warning("Doc backfill failed for %s: %s", doc, e)
        return []

    fresh = [
        item for item in items
        if item.get("chunk_id") and item.get("chunk_id") not in seen_ids
    ]
    if not fresh:
        return []
    if full:
        fresh = _ce_rerank(query, fresh, limit)
    return fresh[:limit]


def _merge_backfill(
    selected: list[dict], backfill: list[dict], top_k: int,
) -> list[dict]:
    """Append backfilled chunks, evicting only over-represented books.

    A full result never drops the only chunk of a book to make room; if every
    slot belongs to a book with a single representative, the backfill is
    skipped and the caller reports the book as uncovered.
    """
    merged = list(selected[:top_k])
    counts: dict[str, int] = {}
    for item in merged:
        doc = item.get("doc_filename", "")
        counts[doc] = counts.get(doc, 0) + 1

    for item in backfill:
        doc = item.get("doc_filename", "")
        if not doc:
            continue
        if len(merged) < top_k:
            merged.append(item)
            counts[doc] = counts.get(doc, 0) + 1
            continue

        victim = None
        for i in range(len(merged) - 1, -1, -1):
            victim_doc = merged[i].get("doc_filename", "")
            if counts.get(victim_doc, 0) > 1:
                victim = i
                break
        if victim is None:
            continue

        victim_doc = merged[victim].get("doc_filename", "")
        counts[victim_doc] -= 1
        merged.pop(victim)
        merged.append(item)
        counts[doc] = counts.get(doc, 0) + 1

    return merged


def assemble_full_candidates(
    query: str, top_k: int, filter_docs: Optional[set],
    *, vs=None, kg=None, embed_fn=None, use_graph: bool = False,
    dense_k: int = 10, sparse_k: int = 10, owner_id: str = "",
) -> tuple[list[dict], list[dict], dict]:
    """Collect dense + sparse + graph candidates.  Unranked.

    Shared by the runtime full path and the evaluation harness, so an
    evaluation win means a runtime win.  Cross-Encoder reranking stays with
    the caller (an eval strategy and the tool rank the same way).
    """
    vs = vs if vs is not None else _vector_store
    kg = kg if kg is not None else _knowledge_graph
    embed_fn = embed_fn if embed_fn is not None else getattr(vs, "_ef", None)

    candidates: list[dict] = []
    seen_ids: set[str] = set()
    graph_context: list[dict] = []
    expanded_query = query
    stats = {"dense": 0, "sparse": 0, "graph": 0, "graph_missing": 0, "graph_filtered": 0}

    # ── KG query expansion (also produces the graph seeds) ──
    if kg is not None:
        expanded_query, graph_context = _expand_query_from_kg(
            query, kg, top_k, embed_fn=embed_fn, owner_id=owner_id,
        )

    # ── Channel 1: Dense ──────────────────────────────────────────
    # Only the original query — semantic search already handles synonyms well,
    # so KG expansion feeds the sparse channel (keyword precision) instead.
    if vs is not None:
        before = len(candidates)
        _collect_dense(vs, query, top_k=dense_k, filter_docs=filter_docs,
                       candidates=candidates, seen_ids=seen_ids,
                       owner_id=owner_id)
        stats["dense"] = len(candidates) - before

    # ── Channel 2: Sparse ─────────────────────────────────────────
    if vs is not None:
        before = len(candidates)
        _collect_sparse(vs, expanded_query, top_k=sparse_k, filter_docs=filter_docs,
                        candidates=candidates, seen_ids=seen_ids,
                        owner_id=owner_id)
        stats["sparse"] = len(candidates) - before

    # ── Channel 3: Graph (evidence-anchored chunks) ───────────────
    if use_graph and kg is not None and vs is not None:
        seeds = [item["concept"] for item in graph_context if item.get("concept")]
        if seeds:
            try:
                hits = retrieve_graph_chunks(
                    seeds, kg,
                    hops=GRAPH_HOPS, decay=GRAPH_DECAY,
                    max_chunks=GRAPH_MAX_CHUNKS,
                    related_per_concept=GRAPH_RELATED_PER_CONCEPT,
                    owner_id=owner_id,
                )
            except Exception as e:
                logger.warning("Graph retrieval failed: %s", e)
                hits = []
            graph_stats = _collect_graph(
                vs, hits, filter_docs, candidates, seen_ids, owner_id=owner_id,
            )
            stats["graph"] = graph_stats["added"]
            stats["graph_missing"] = graph_stats["missing"]
            stats["graph_filtered"] = graph_stats["filtered"]

    # ── Concept hints: prepend concept prefix to chunk text ──────
    # Injected BEFORE CE so the reranker can use concept relevance in scoring.
    if kg is not None and candidates:
        _apply_concept_hints(
            candidates, kg, query, embed_fn=embed_fn, owner_id=owner_id,
        )

    return candidates, graph_context, stats


def _candidates_to_result(
    query: str, top_k: int, filter_docs: Optional[set], full: bool,
    owner_id: str = "",
) -> ToolResult:
    """Collect candidates, rank, format output.

    Fast path keeps dense retrieval order. Full path reranks the fused
    candidates with the Cross-Encoder.
    """
    vs = _vector_store
    kg = _knowledge_graph

    if vs is None and kg is None:
        return ToolResult(
            tool_name="rag_search", query=query,
            content="（本地搜索未初始化，请先上传并处理文档）",
            error=ToolErrorType.NOT_CONFIGURED,
        )

    graph_context: list[dict] = []
    stats: dict = {}

    # A multi-book scope needs a wider pool: the quota can only cover books
    # whose chunks are in the pool, and a narrow top-10 may contain one book.
    multi_doc = bool(filter_docs) and len(filter_docs) > 1
    pool_k = 10
    if multi_doc:
        pool_k = min(
            MAX_CANDIDATE_POOL,
            max(10, top_k * 2 * min(len(filter_docs), MAX_DOC_QUOTA)),
        )

    if full:
        candidates, graph_context, stats = assemble_full_candidates(
            query, top_k, filter_docs, vs=vs, kg=kg,
            use_graph=GRAPH_CANDIDATES,
            dense_k=pool_k, sparse_k=pool_k, owner_id=owner_id,
        )
    else:
        candidates = []
        seen_ids: set[str] = set()
        if vs is not None:
            _collect_dense(vs, query, top_k=pool_k, filter_docs=filter_docs,
                           candidates=candidates, seen_ids=seen_ids,
                           owner_id=owner_id)
        stats = {"dense": len(candidates)}

    # Structural questions ("这本书包含哪些大点") are answered by the chapter
    # list, not by the five most similar paragraphs.
    outline = ""
    if _STRUCTURE_QUERY_RE.search(query):
        focus = {c.get("doc_filename") for c in candidates if c.get("doc_filename")}
        outline = _document_outline_block(
            filter_docs, focus_docs=focus or None, owner_id=owner_id,
        )

    if not candidates and not outline:
        return ToolResult(
            tool_name="rag_search", query=query,
            content="（本地资料中未找到相关内容）",
            error=ToolErrorType.EMPTY_RESULT,
        )

    # ── Ranking ───────────────────────────────────────────────────
    # Fast: dense results already arrive best-first; trimming is enough.
    # Full: fused channels need a joint relevance pass.  Rerank the whole
    # pool and apply the multi-book quota afterwards — the reranker scores
    # every candidate anyway, so keeping the full sorted list is free.
    if not candidates:
        ranked_pool = []
    elif full:
        ranked_pool = _ce_rerank(query, candidates, len(candidates))
    else:
        ranked_pool = list(candidates)

    ranked = ranked_pool[:top_k]

    if full:
        ce_scored = sum(1 for item in ranked_pool if item.get("ce_score") is not None)
        logger.info(
            "[RAG full] '%s' candidates=%d (dense=%d sparse=%d graph=%d) "
            "ce_scored=%d ranked=%d",
            query, len(candidates),
            stats.get("dense", 0), stats.get("sparse", 0), stats.get("graph", 0),
            ce_scored, len(ranked),
        )

    # ── Multi-book coverage ───────────────────────────────────────
    quota_stats: dict = {}
    if DOC_QUOTA_ENABLED and multi_doc and ranked_pool:
        ranked, quota_stats = _doc_quota(
            ranked_pool, top_k, filter_docs, MIN_DOC_CHUNKS,
        )
        quota_stats["backfilled"] = []
        seen = {item.get("chunk_id") for item in ranked if item.get("chunk_id")}
        present = {item.get("doc_filename") for item in ranked}
        # Cap the fan-out: a user may select twenty books, and one extra
        # embedding query per missing book would dominate latency.
        for doc in sorted(filter_docs)[:MAX_DOC_QUOTA]:
            if doc in present:
                continue
            extra = _backfill_doc(
                vs, query, doc, MIN_DOC_CHUNKS, seen, full, owner_id=owner_id,
            )
            if not extra:
                continue
            ranked = _merge_backfill(ranked, extra, top_k)
            present = {item.get("doc_filename") for item in ranked}
            seen.update(
                item.get("chunk_id") for item in extra if item.get("chunk_id")
            )
            quota_stats["backfilled"].append(doc)
        quota_stats["per_doc"] = {
            doc: sum(1 for item in ranked
                     if item.get("doc_filename") == doc)
            for doc in sorted(filter_docs)
        }
        quota_stats["covered"] = sum(
            1 for count in quota_stats["per_doc"].values() if count
        )

    # ── Format output ─────────────────────────────────────────────
    tier_label = "Dense + Sparse + KG-expanded" if full else "Dense"
    if full and stats.get("graph"):
        tier_label += f" + Graph({stats['graph']})"
    if quota_stats:
        tier_label += (
            f" + 多书覆盖({quota_stats.get('covered', 0)}"
            f"/{quota_stats.get('requested_docs', 0)})"
        )
    if ranked:
        header = (
            f"=== 本地文档检索结果（{tier_label} + Cross-Encoder） ==="
            if full else f"=== 本地文档检索结果（{tier_label}） ==="
        )
    else:
        header = "=== 本地文档检索结果（无匹配片段，仅文档结构） ==="
    parts = [header]

    for i, item in enumerate(ranked):
        fn = item.get("doc_filename", "")
        ch = item.get("chapter_title", "")
        ce = item.get("ce_score")
        score_str = f" [CE: {ce:.3f}]" if ce is not None else ""
        source_parts = []
        if fn:
            source_parts.append(fn)
        if ch:
            source_parts.append(ch)
        source = f"  [来源: {' / '.join(source_parts)}]" if source_parts else ""
        parts.append(f"[片段 {i + 1}]{score_str} {item['text']}")
        if source:
            parts.append(source)

    if outline:
        parts.append("\n" + outline)

    if graph_context:
        parts.append("\n=== 知识图谱关联概念 ===")
        for item in graph_context:
            c = item.get("concept")
            if c:
                source_info = f" [来源: {c.doc_filename}]" if c.doc_filename else ""
                parts.append(f"- **{c.name}** ({c.category}){source_info}: {c.description[:150]}")
                neighbors = c.metadata.get("neighbors", [])
                if neighbors:
                    neighbor_str = ", ".join(f"{n['name']}({n['relation']})" for n in neighbors)
                    parts.append(f"  关联: {neighbor_str}")

    # Keep the locator metadata on the tool result. Solver/Executor use it to
    # decide whether a retrieved chunk has a page image worth sending to the
    # vision model; prompt text alone cannot carry that information.
    retrieved_items = [
        {
            "chunk_id": item.get("chunk_id", ""),
            "text": (item.get("text") or "")[:500],
            "doc_filename": item.get("doc_filename", ""),
            "chapter_title": item.get("chapter_title", ""),
            "element_type": item.get("element_type", "text"),
            "metadata": dict(item.get("metadata") or {}),
        }
        for item in ranked
    ]

    metadata = {
        "tier": "full" if full else "fast",
        "total_fused": len(ranked),
        "chunks_found": len(ranked),
        "concepts_found": len(graph_context),
        "candidate_sources": stats,
        "graph_reranked": sum(1 for item in ranked if item.get("source") == "graph"),
        "ce_reranked": bool(full and ranked),
        "outline_injected": bool(outline),
        "retrieved_items": retrieved_items,
    }
    if quota_stats:
        metadata["doc_quota"] = quota_stats

    return ToolResult(
        tool_name="rag_search" if not full else "rag_fullsearch",
        query=query,
        content="\n".join(parts),
        metadata=metadata,
    )


# ── ThreadPoolExecutor for concurrent RAG ─────────────────────────

import os as _os
from concurrent.futures import ThreadPoolExecutor

_rag_executor: ThreadPoolExecutor | None = None


def _get_rag_executor() -> ThreadPoolExecutor:
    """Lazy-singleton ThreadPoolExecutor for concurrent RAG (opt-in, see below).

    Workers default to min(4, cpu_count). Override with RAG_EXECUTOR_WORKERS.

    NOTE: Not enabled by default for CPU. PyTorch's default intra-op parallelism
    (multi-core per forward pass) outperforms concurrent single-threaded calls
    for large models like BGE-Reranker-v2-m3 (568M). ThreadPoolExecutor mode
    becomes beneficial with:
      - ONNX Runtime (CE_ONNX=1) — lighter per-inference footprint
      - GPU inference — true parallelism without memory bandwidth contention
      - Small embedding models where intra-op overhead exceeds benefit

    To opt in: set RAG_EXECUTOR_MODE=threadpool in .env.
    """
    global _rag_executor
    if _rag_executor is None:
        n_workers = int(_os.environ.get("RAG_EXECUTOR_WORKERS", "0"))
        if n_workers <= 0:
            cpu = _os.cpu_count() or 2
            n_workers = min(4, cpu)
        _rag_executor = ThreadPoolExecutor(max_workers=n_workers)
        logger.info("RAG ThreadPoolExecutor created with %d workers (inactive by default)", n_workers)
    return _rag_executor


async def run_rag_concurrent(
    calls: list[tuple[str, tuple, dict]],
) -> list:
    """Run multiple sync RAG calls concurrently via ThreadPoolExecutor.

    Args:
        calls: List of (func_name, args, kwargs) where func_name is
               "rag_search" or "rag_fullsearch".

    Returns:
        List of ToolResult (order matches input). Exceptions become ToolResult
        with error=INTERNAL.

    If only 1 call, runs directly in a thread (still offloads from event loop).
    """
    if not calls:
        return []

    from functools import partial

    # Map name → sync function
    from .rag_retrieval import _rag_skill_search_sync
    _sync_funcs = {
        "rag_search": rag_search_sync,
        "rag_fullsearch": rag_fullsearch_sync,
        "rag_skill": _rag_skill_search_sync,
    }

    loop = asyncio.get_running_loop()
    executor = _get_rag_executor()

    async def _run_one(name: str, args: tuple, kwargs: dict):
        func = _sync_funcs.get(name, rag_search_sync)
        try:
            # run_in_executor only takes positional args after func, so use
            # functools.partial to bind kwargs into a zero-arg callable.
            return await loop.run_in_executor(executor, partial(func, *args, **kwargs))
        except Exception as e:
            logger.warning("run_rag_concurrent: %s failed: %s", name, e)
            return ToolResult(
                tool_name=name, query=str(kwargs.get("query", "")),
                content=f"并发检索出错: {e}",
                error=ToolErrorType.INTERNAL, error_detail=str(e),
            )

    if len(calls) == 1:
        name, args, kwargs = calls[0]
        result = await _run_one(name, args, kwargs)
        return [result]

    return await asyncio.gather(*[
        _run_one(name, args, kwargs) for name, args, kwargs in calls
    ], return_exceptions=True)


# Register tools
# Raw retrieval channels are implementation details of RAGRetrievalStrategy.
# They stay callable from Python but are not offered to the LLM: exposing all
# three retrieval tools let the model pick a tier blindly and bypass
# auto-escalation.
register_tool(
    name="rag_search",
    description="快速文档检索：Dense语义搜索，不做重排序。",
    func=rag_search,
    llm_visible=False,
)
register_tool(
    name="rag_fullsearch",
    description="全量文档检索：KG概念扩展+Dense+Sparse+Cross-Encoder。",
    func=rag_fullsearch,
    llm_visible=False,
)
