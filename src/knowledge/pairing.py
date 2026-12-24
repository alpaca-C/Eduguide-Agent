# Cross-chapter relation discovery.
#
# The window batching used during extraction sees at most 20 chunks at a time,
# so relations that span distant chapters can never be produced there.  This
# module finds them in a separate, explicit pass:
#
#   embedding top-k neighbours  ->  LLM judges type  ->  quote must exist in corpus
#
# Nothing is written unless the evidence quote can be located verbatim in a
# real chunk, so the worst failure mode is a missing edge, never a fabricated
# one.

from __future__ import annotations

import json
import logging
import re
import uuid
from typing import TYPE_CHECKING, Iterable

from .textnorm import (
    chunk_position,
    normalize_cjk,
    normalize_concept_name,
    verify_quote,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .graph import ConceptNode, RelationEdge

logger = logging.getLogger(__name__)

# The only relation types the graph accepts.  Anything else is dropped.
RELATION_TYPES = (
    "prerequisite_of",
    "part_of",
    "instance_of",
    "used_in",
    "defined_by",
)

RELATION_HINTS = {
    "prerequisite_of": "前者是理解后者的前置知识",
    "part_of": "前者是后者的组成部分",
    "instance_of": "前者是后者的一个实例/特例",
    "used_in": "前者被用于后者（方法、工具用于场景）",
    "defined_by": "前者由后者定义，或以后者为定义依据",
}

JUDGE_SYSTEM_PROMPT = """你是知识图谱关系判定器。给你若干概念对，逐对判断原文是否明确支持下列五类关系之一：

- prerequisite_of：A 是理解 B 的前置知识（先学 A 才能学 B）
- part_of：A 是 B 的组成部分
- instance_of：A 是 B 的一个实例或特例
- used_in：A（方法/工具）被用于 B（场景/任务）
- defined_by：A 由 B 定义，或 A 的定义依赖 B

硬性要求：
1. 只依据给出的原文片段判断，不得使用你自己的学科常识。原文没写就是没有。
2. q 必须是原文里逐字出现的一整句或一个短语（8~60 字），不得改写、不得拼接。
3. 判断不了就整对跳过，不要猜。
4. 方向有意义：A→B 与 B→A 是不同的断言，按原文决定方向。

只输出 JSON，不要解释：
{"rs":[{"i":1,"y":"part_of","q":"逐字原文","d":"不超过30字的理由"}]}
没有成立的对就输出 {"rs":[]}。"""


def _concept_text(c: "ConceptNode") -> str:
    return f"{c.name}: {c.description}".strip()


def _snippet(text: str, limit: int = 260) -> str:
    text = re.sub(r"\s+", " ", (text or "").strip())
    return text[:limit]


def _order_key(c: "ConceptNode") -> tuple:
    """Sortable position of a concept's source chunk (doc, chapter, index)."""
    chapter_no, idx = chunk_position(c.source_chunk_id or "", 0)
    return (c.doc_filename or "", chapter_no, idx)


def _near(a: "ConceptNode", b: "ConceptNode", window: int = 20) -> bool:
    """True if both concepts sit inside one extraction window.

    Uses the derived position rather than the chapter label, because chapter
    detection is unreliable for at least one imported book (89 chunks all
    labelled chapter 1).
    """
    ka, kb = _order_key(a), _order_key(b)
    if ka[0] != kb[0]:
        return False
    if ka[1] != kb[1]:
        return False
    return abs(ka[2] - kb[2]) < window


def build_candidate_pairs(
    concepts: Iterable["ConceptNode"],
    embed_fn,
    *,
    top_k: int = 5,
    min_sim: float = 0.80,
    max_pairs: int | None = None,
    exclude_ids: set[tuple[str, str]] | None = None,
    window: int = 20,
) -> list[tuple["ConceptNode", "ConceptNode", float]]:
    """Return (a, b, similarity) candidate pairs, highest similarity first.

    Pure numpy: no faiss.  For a few thousand concepts the full similarity
    matrix is a few MB.
    """
    import numpy as np

    items = [c for c in concepts if c.name]
    if len(items) < 2:
        return []

    vecs = np.asarray(embed_fn([_concept_text(c) for c in items]), dtype="float32")
    if vecs.ndim != 2 or vecs.shape[0] != len(items):
        raise ValueError("embed_fn must return one vector per concept")
    vecs = vecs / np.clip(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-8, None)
    sims = vecs @ vecs.T
    np.fill_diagonal(sims, -1.0)

    # Retrieve a wider pool than top_k: a concept's nearest neighbours are
    # usually other concepts from its own extraction window, and `_near`
    # discards those.  Truncating first would starve every cross-chapter
    # pair ranked below the window-mates.
    k = min(max(top_k * 5, top_k + 20), len(items) - 1)
    if k <= 0:
        return []
    nearest = np.argpartition(-sims, k - 1, axis=1)[:, :k]

    excluded = exclude_ids or set()
    seen: set[tuple[int, int]] = set()
    candidates: list[tuple[float, int, int]] = []

    for i in range(len(items)):
        for j in nearest[i]:
            j = int(j)
            sim = float(sims[i, j])
            if sim < min_sim:
                continue
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in seen:
                continue
            seen.add((a, b))

            ca, cb = items[a], items[b]
            if normalize_concept_name(ca.name) == normalize_concept_name(cb.name):
                continue
            if _near(ca, cb, window):
                continue
            if (ca.id, cb.id) in excluded or (cb.id, ca.id) in excluded:
                continue
            candidates.append((sim, a, b))

    candidates.sort(key=lambda x: -x[0])
    # Cap per concept only after filtering — this is the top_k that the
    # caller asked for, applied to genuinely usable neighbours.
    capped: list[tuple[float, int, int]] = []
    per_concept: dict[int, int] = {}
    for item in candidates:
        _sim, a, b = item
        if per_concept.get(a, 0) >= top_k and per_concept.get(b, 0) >= top_k:
            continue
        per_concept[a] = per_concept.get(a, 0) + 1
        per_concept[b] = per_concept.get(b, 0) + 1
        capped.append(item)
    candidates = capped
    if max_pairs:
        candidates = candidates[:max_pairs]

    pairs = [(items[a], items[b], sim) for sim, a, b in candidates]
    logger.info(
        "[pairing] %d concepts -> %d candidate pairs (top_k=%d, min_sim=%.2f)",
        len(items), len(pairs), top_k, min_sim,
    )
    return pairs


def _parse_json(raw: str) -> dict:
    raw = (raw or "").strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", raw).strip()
    start, end = raw.find("{"), raw.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError:
        return {}


def _invoke(llm, prompt: str) -> str:
    resp = llm.invoke(prompt)
    return getattr(resp, "content", resp) or ""


def _locate_quote(
    quote: str,
    candidate_chunks: list[str],
    chunk_texts: dict[str, str],
) -> str | None:
    """Find the chunk that contains the quote, preferring the given candidates."""
    if len(normalize_cjk(quote)) < 8:
        return None
    for cid in candidate_chunks:
        if verify_quote(quote, chunk_texts.get(cid, "")):
            return cid
    for cid, text in chunk_texts.items():
        if verify_quote(quote, text):
            return cid
    return None


def _chunks_for(concept: "ConceptNode") -> list[str]:
    ids = []
    if concept.source_chunk_id:
        ids.append(concept.source_chunk_id)
    ids.extend(x for x in (concept.related_chunk_ids or "").split(",") if x)
    return ids


def judge_pairs_with_llm(
    pairs: list[tuple["ConceptNode", "ConceptNode", float]],
    llm,
    chunk_texts: dict[str, str],
    *,
    batch_size: int = 25,
) -> tuple[list["RelationEdge"], dict]:
    """Judge candidate pairs; return verified edges plus drop counters."""
    from .graph import RelationEdge

    stats = {
        "pairs": len(pairs),
        "accepted": 0,
        "dropped_type": 0,
        "dropped_evidence": 0,
        "dropped_duplicate": 0,
        "llm_calls": 0,
    }
    edges: list[RelationEdge] = []
    seen: set[tuple[str, str, str]] = set()

    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        lines = []
        for n, (a, b, sim) in enumerate(batch, 1):
            ctx_a = _snippet(chunk_texts.get(a.source_chunk_id, ""))
            ctx_b = _snippet(chunk_texts.get(b.source_chunk_id, ""))
            lines.append(
                f"[{n}] A={a.name} | B={b.name} | 相似度={sim:.2f}\n"
                f"    A 的说明：{a.description or '（无）'}\n"
                f"    A 所在原文：{ctx_a or '（缺失）'}\n"
                f"    B 的说明：{b.description or '（无）'}\n"
                f"    B 所在原文：{ctx_b or '（缺失）'}"
            )
        prompt = (
            JUDGE_SYSTEM_PROMPT
            + "\n\n候选对：\n\n"
            + "\n\n".join(lines)
        )
        stats["llm_calls"] += 1
        try:
            data = _parse_json(_invoke(llm, prompt))
        except Exception as e:  # noqa: BLE001 - a failed batch must not kill the run
            logger.warning("[pairing] batch %d failed: %s", start // batch_size + 1, e)
            continue

        for item in data.get("rs", []) or []:
            try:
                idx = int(item.get("i", 0))
            except (TypeError, ValueError):
                continue
            if not (1 <= idx <= len(batch)):
                continue
            a, b, _sim = batch[idx - 1]

            rel_type = str(item.get("y", "")).strip()
            if rel_type not in RELATION_TYPES:
                stats["dropped_type"] += 1
                continue
            quote = str(item.get("q", "")).strip()
            matched = _locate_quote(quote, _chunks_for(a) + _chunks_for(b), chunk_texts)
            if not matched:
                stats["dropped_evidence"] += 1
                continue

            key = (a.id, b.id, rel_type)
            if key in seen:
                stats["dropped_duplicate"] += 1
                continue
            seen.add(key)

            edges.append(RelationEdge(
                id=str(uuid.uuid4())[:12],
                source_id=a.id,
                target_id=b.id,
                relation_type=rel_type,
                description=str(item.get("d", ""))[:120],
                evidence_chunk_id=matched,
                evidence_quote=quote,
            ))
            stats["accepted"] += 1

    logger.info("[pairing] judged %d pairs -> %d edges %s",
                stats["pairs"], stats["accepted"], stats)
    return edges, stats
