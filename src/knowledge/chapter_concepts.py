"""Concept -> chapter mapping derived from imported chunk metadata.

The knowledge graph stores a concept's evidence chunk (``source_chunk_id``)
and every chunk that mentions it (``related_chunk_ids``), but no chapter.
Chunk ids embed a chapter slug that is not always parseable (non-numeric
chapter titles are hashed), so the chapter is read from the vector store's
``chapter_title`` metadata instead of from the id.

A concept can occur in several chapters: it is *defined* in the chapter of
its source chunk and *mentioned* in the chapters of its related chunks.
Both are persisted in ``concept_chapters`` so quiz generation can build a
per-chapter knowledge-point inventory without rescanning the corpus.
"""

from __future__ import annotations

import logging
import re

from .graph import KnowledgeGraph

logger = logging.getLogger(__name__)

# Chunk ids are versioned (``..._v2``) when a document is re-imported; the
# vector store carries the current version, the graph may still hold an older
# one.  Compare on the unversioned form.
_VERSION_SUFFIX = re.compile(r"_v\d+$")
_COMBO = re.compile(r",\s*")


def _base_chunk_id(chunk_id: str) -> str:
    return _VERSION_SUFFIX.sub("", (chunk_id or "").strip())


def _is_real_chunk_id(chunk_id: str) -> bool:
    """``kg:`` ids are graph placeholders, not chunks in the vector store."""
    return bool(chunk_id) and not chunk_id.startswith("kg:")


def _chapter_order(vs, doc_filename: str, owner_id: str = "") -> list[str]:
    getter = getattr(vs, "get_document_outline", None)
    if getter is None:
        return []
    try:
        return list(getter(doc_filename, owner_id=owner_id) or [])
    except Exception as e:  # pragma: no cover - defensive, backend specific
        logger.warning("chapter order lookup failed for %s: %s", doc_filename, e)
        return []


def _chunk_chapter_index(
    vs, doc_filename: str, owner_id: str = "",
) -> tuple[dict[str, str], dict[str, int], list[str]]:
    """Return chunk -> chapter, chunk -> in-chapter position, chapter order.

    ``get_chunks_by_chapter`` already returns each chapter in reading order,
    so the list index is a stable position without re-parsing chunk ids.
    """
    grouped = vs.get_chunks_by_chapter(doc_filename, owner_id=owner_id)
    chunk_to_chapter: dict[str, str] = {}
    chunk_position: dict[str, int] = {}
    seen_order: list[str] = []
    for title, chunks in grouped.items():
        if title not in seen_order:
            seen_order.append(title)
        for pos, chunk in enumerate(chunks):
            cid = _base_chunk_id(chunk.get("chunk_id", ""))
            if cid:
                chunk_to_chapter[cid] = title
                chunk_position[cid] = pos

    ordered = [
        t for t in _chapter_order(vs, doc_filename, owner_id=owner_id)
        if t in grouped
    ]
    ordered += [t for t in seen_order if t not in ordered]
    return chunk_to_chapter, chunk_position, ordered


def build_concept_chapter_rows(
    kg: KnowledgeGraph, vs, doc_filename: str, owner_id: str = "",
) -> list[dict]:
    """Build mapping rows for one document without writing them.

    Each row is ``{chapter_title, concept_id, role, chunk_ids}``.  Concepts
    with no chunk that resolves to a chapter are skipped rather than guessed.
    """
    if not doc_filename:
        return []

    chunk_to_chapter, chunk_positions, chapter_order = _chunk_chapter_index(
        vs, doc_filename, owner_id=owner_id,
    )
    if not chunk_to_chapter:
        return []

    if hasattr(kg, "get_concepts_for_chunks"):
        concepts = kg.get_concepts_for_chunks(
            doc_filename, set(chunk_to_chapter), owner_id=owner_id,
        )
    else:  # pragma: no cover - compatibility with lightweight fakes
        concepts = kg.get_concepts_by_doc(doc_filename, owner_id=owner_id)
    order_rank = {title: i for i, title in enumerate(chapter_order)}
    rows: list[dict] = []

    for concept in concepts:
        source = _base_chunk_id(concept.source_chunk_id)
        related = [
            _base_chunk_id(cid)
            for cid in _COMBO.split(concept.related_chunk_ids or "")
            if cid.strip()
        ]
        related = [cid for cid in related if _is_real_chunk_id(cid)]
        if not _is_real_chunk_id(source):
            source = ""

        # chapter -> chunk ids that justify the concept there
        hits: dict[str, list[str]] = {}
        for cid in [source] + related:
            if not cid:
                continue
            title = chunk_to_chapter.get(cid)
            if not title:
                continue
            bucket = hits.setdefault(title, [])
            if cid not in bucket:
                bucket.append(cid)

        if not hits:
            continue

        # Primary chapter is the one owning the evidence chunk.  If that id
        # is stale, fall back to the first chapter (in reading order) where
        # the concept actually occurs so the concept is still discoverable.
        # A concept owned by another document is only mentioned here: its
        # source chunk lives in the other book, so every row is "mention".
        same_doc = not concept.doc_filename or concept.doc_filename == doc_filename
        primary = chunk_to_chapter.get(source) if same_doc else None
        if primary not in hits:
            primary = min(
                hits,
                key=lambda t: (order_rank.get(t, 10 ** 9), t),
            ) if same_doc else None

        for title, chunk_ids in sorted(
            hits.items(), key=lambda kv: (order_rank.get(kv[0], 10 ** 9), kv[0]),
        ):
            positions = [
                chunk_positions[cid] for cid in chunk_ids if cid in chunk_positions
            ]
            rows.append({
                "chapter_title": title,
                "concept_id": concept.id,
                "role": "primary" if title == primary else "mention",
                "chunk_ids": ",".join(chunk_ids),
                "position": min(positions) if positions else 0,
            })
    return rows


def rebuild_doc_concept_chapters(
    kg: KnowledgeGraph, vs, doc_filename: str, owner_id: str = "",
) -> int:
    """Replace this document's mapping; returns the number of rows written."""
    rows = build_concept_chapter_rows(kg, vs, doc_filename, owner_id=owner_id)
    written = kg.replace_concept_chapters(
        doc_filename, rows, owner_id=owner_id,
    )
    logger.info(
        "KG: mapped %d concept/chapter rows for '%s'", written, doc_filename,
    )
    return written


def ensure_doc_concept_chapters(
    kg: KnowledgeGraph, vs, doc_filename: str, owner_id: str = "",
) -> list[dict]:
    """Return an up-to-date concept/chapter mapping for a document.

    Rebuilds instead of trusting existing rows: an offline re-extraction
    (``scripts/re_extract_kg.py``) or an edited corpus can change concepts
    and related chunks without going through the import endpoint.  The scan
    is metadata-only and costs far less than the generation call that uses
    the result.
    """
    if not doc_filename:
        return []
    rebuild_doc_concept_chapters(kg, vs, doc_filename, owner_id=owner_id)
    return kg.get_concept_chapters(doc_filename, owner_id=owner_id)
