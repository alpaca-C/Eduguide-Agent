"""Turn knowledge-graph concepts into chunk candidates for retrieval.

The graph already stores, for every typed relation, the chunk whose sentence
asserts that relation (`evidence_chunk_id`, verified verbatim at build time).
That is information dense retrieval cannot reconstruct: the chunk that *states*
how two concepts relate, not merely one that mentions them.

Given seed concepts matched from the query, this module walks typed edges out
to `hops` levels and maps every concept it touches back to concrete chunks:

    concept.source_chunk_id     weight 1.0   where the concept is defined
    relation.evidence_chunk_id  weight 0.8   where the relation is asserted
    concept.related_chunk_ids   weight 0.5   other places it appears

Each score is scaled by the seed's query similarity and by `decay ** hop`, so
one-hop, evidence-bearing chunks outrank distant ones.  Pure function over the
KG — no vector store, no Chroma, no model.  Callers fetch the chunk text.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

SOURCE_WEIGHT = 1.0
EVIDENCE_WEIGHT = 0.8
RELATED_WEIGHT = 0.5
MIN_SCORE = 0.1


@dataclass(frozen=True)
class GraphHit:
    """A chunk reached through the graph, with the path that reached it."""

    chunk_id: str
    score: float
    seed_name: str
    via: str                        # "source" | "evidence" | "related"
    relation_type: str = ""         # set when via == "evidence"


def split_chunk_ids(raw: str) -> list[str]:
    """Parse the comma-separated related_chunk_ids column, preserving order."""
    if not raw:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in raw.split(","):
        cid = part.strip()
        if cid and cid not in seen:
            seen.add(cid)
            out.append(cid)
    return out


def _usable(chunk_id: str) -> bool:
    # Concepts written by older extraction runs carry "kg:<id>" placeholders
    # for concepts with no chunk anchor; those are not retrievable.
    return bool(chunk_id) and not chunk_id.startswith("kg:")


def retrieve_graph_chunks(
    seeds: list,
    kg,
    *,
    hops: int = 2,
    decay: float = 0.6,
    max_chunks: int = 12,
    related_per_concept: int = 10,
    frontier_cap: int = 50,
    owner_id: str = "",
) -> list[GraphHit]:
    """Walk the graph from `seeds` and return the best chunk candidates.

    `seeds` are ConceptNode objects matched against the query; their
    `metadata["kg_sim"]` holds the cosine similarity that ranked them.  Seeds
    without a similarity are ignored (the SQL-LIKE fallback produces none).

    Returns hits sorted by score, at most `max_chunks`.
    """
    if not seeds or kg is None or hops <= 0:
        return []

    best: dict[str, GraphHit] = {}

    def record(chunk_id, score, seed_name, via, relation_type=""):
        if not _usable(chunk_id) or score < MIN_SCORE:
            return
        previous = best.get(chunk_id)
        if previous is None or score > previous.score:
            best[chunk_id] = GraphHit(
                chunk_id=chunk_id, score=float(score), seed_name=seed_name,
                via=via, relation_type=relation_type,
            )

    frontier: list[tuple[str, str, float]] = []
    for seed in seeds:
        sim = float((getattr(seed, "metadata", None) or {}).get("kg_sim", 0.0) or 0.0)
        if sim <= 0:
            continue
        name = seed.name or ""
        record(seed.source_chunk_id, sim * SOURCE_WEIGHT, name, "source")
        for cid in split_chunk_ids(seed.related_chunk_ids)[:related_per_concept]:
            record(cid, sim * RELATED_WEIGHT, name, "related")
        frontier.append((seed.id, name, sim))

    seen: set[str] = {cid for cid, _, _ in frontier}

    for _hop in range(1, hops + 1):
        if not frontier:
            break

        neighbors = kg.get_neighbors_batch(
            [cid for cid, _, _ in frontier], owner_id=owner_id,
        )
        next_candidates: list[tuple[float, str, str]] = []

        for concept_id, seed_name, weight in frontier:
            for edge in neighbors.get(concept_id, []):
                hop_weight = weight * decay
                record(edge.get("evidence_chunk_id"), hop_weight * EVIDENCE_WEIGHT,
                       seed_name, "evidence", edge.get("relation_type", ""))
                record(edge.get("source_chunk_id"), hop_weight * SOURCE_WEIGHT,
                       seed_name, "source")
                for cid in split_chunk_ids(edge.get("related_chunk_ids"))[:related_per_concept]:
                    record(cid, hop_weight * RELATED_WEIGHT, seed_name, "related")

                neighbor_id = edge.get("concept_id", "")
                if neighbor_id and neighbor_id not in seen:
                    next_candidates.append((hop_weight, neighbor_id, seed_name))

        # Keep the strongest frontier when the graph fans out: expanding by
        # insertion order would make the cap depend on DB row order.
        next_candidates.sort(key=lambda item: -item[0])
        frontier = []
        for hop_weight, concept_id, seed_name in next_candidates:
            if concept_id in seen:
                continue
            seen.add(concept_id)
            frontier.append((concept_id, seed_name, hop_weight))
            if len(frontier) >= frontier_cap:
                break

    hits = sorted(best.values(), key=lambda h: -h.score)[:max_chunks]
    logger.info(
        "[graph-retrieval] %d seeds -> %d chunks (%d evidence) from %d concepts",
        len(seeds), len(hits),
        sum(1 for h in hits if h.via == "evidence"), len(seen),
    )
    return hits
