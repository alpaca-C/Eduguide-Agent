# Knowledge Extractor Agent -- parallel window extraction with evidence validation
#
# Design notes (why this looks the way it does):
#   * Batches are sliding windows over a document's chunk order, NOT chapters.
#     Chapter detection is unreliable (one imported book has 89 chunks all
#     labelled "第一章"), and a chapter-aligned batch can never emit a relation
#     that spans chapters.
#   * Every concept and every relation must carry a verbatim quote from the
#     input.  The quote is checked against the real chunk text before anything
#     is written, so an ungrounded assertion is dropped rather than stored.
#   * "Which chunks mention this concept" is computed by scanning the corpus,
#     never asked of the LLM.

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Optional

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from ..config import Configuration
from ..documents.chunker import TextChunk
from ..knowledge.graph import KnowledgeGraph, ConceptNode, RelationEdge
from ..knowledge.pairing import RELATION_TYPES
from ..knowledge.textnorm import (
    MIN_QUOTE_LEN,
    chunk_position,
    classify_front_matter,
    normalize_cjk,
    normalize_concept_name,
)

logger = logging.getLogger(__name__)

MAX_RETRIES = 3
RETRY_BASE_DELAY = 2.0  # seconds
DEFAULT_CONCURRENCY = 3   # max parallel LLM calls for extraction
DEFAULT_WINDOW = 20       # chunks per window
DEFAULT_CHUNK_MAX_CHARS = 1200  # chunks are ~800 chars; 300 chopped definitions

BATCH_SYSTEM_PROMPT = """你是一位知识图谱构建专家。下面是一本书中连续的若干文本片段，编号从 [片段 0] 开始。
请只提取原文明确写出的概念与关系，不做任何学科常识补全。

## 概念
- 只提取对理解本学科有用的概念：术语、定义、定理、方法、算法、模型、机制。
- 跳过：人名、出版社、ISBN、前言/目录、页眉页脚、习题编号、纯符号与公式编号。
- n：概念名，用原文术语，≤20 字。
- d：你自己的概括，≤60 字。
- c：definition | theorem | method | concept 之一。
- q：**必填**。该概念所在片段里逐字出现的一句原文，10~60 字，不得改写、不得拼接。
- f：q 所在的片段编号（[片段 N] 的 N）。

## 关系
只允许下面五类，方向按原文：
- prerequisite_of：A 是理解 B 的前置知识（先学 A 才能学 B）
- part_of：A 是 B 的组成部分
- instance_of：A 是 B 的一个实例/特例
- used_in：A（方法/工具）被用于 B（场景/任务）
- defined_by：A 由 B 定义，或 A 的定义依赖 B

s / t 必须是原文中出现过的概念名；y 只能是上面五个字符串之一。
q：**必填**。原文中逐字出现的**一整句连续原文**，10~60 字，能支撑这个关系。
不得改写字词，不得把两处原文用省略号或逗号拼接——拼出来的句子会被校验丢弃。
没有明确原文依据就不要写，不要用常识补关系。

## 输出
只输出 JSON，不要任何解释：
{"cs":[{"n":"","d":"","c":"definition","f":0,"q":""}],
 "rs":[{"s":"","t":"","y":"part_of","q":""}]}
没有内容就输出 {"cs":[],"rs":[]}。"""


async def _llm_invoke_with_retry(llm, batch_prompt: str, combined_text: str,
                           n_sections: int, max_concepts: int) -> Optional[str]:
    """Async: Call LLM with exponential backoff retry. Returns content string or None."""
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = await llm.ainvoke([
                SystemMessage(content=batch_prompt),
                HumanMessage(content=f"以下是 {n_sections} 个文本片段，请提取概念和关系（最多{max_concepts}个概念）：\n\n{combined_text}"),
            ])
            return response.content if hasattr(response, "content") else str(response)
        except Exception as e:
            last_error = e
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            if attempt < MAX_RETRIES - 1:
                logger.warning(
                    "Batch LLM attempt %d/%d failed: %s. Retrying in %.1fs...",
                    attempt + 1, MAX_RETRIES, e, delay,
                )
                await asyncio.sleep(delay)
            else:
                logger.error(
                    "Batch LLM failed after %d attempts: %s",
                    MAX_RETRIES, last_error,
                )
    return None


def _build_window_batches(
    chunks: list,
    window_size: int = DEFAULT_WINDOW,
    stride: int | None = None,
) -> list[list]:
    """Sliding windows over one document's chunk order.

    Windows overlap so that an assertion whose two halves sit on either side
    of a boundary is still visible in at least one batch.  Chapter titles are
    deliberately ignored.
    """
    if not chunks:
        return []
    window_size = max(1, window_size)
    if stride is None:
        stride = max(1, int(round(window_size * 0.6)))
    stride = max(1, min(stride, window_size))

    # Callers pass Chroma insertion order, which need not be reading order.
    # Sort on the derived position so windows are contiguous in the document.
    def _pos(c):
        chapter_no, idx = chunk_position(
            getattr(c, "chunk_id", ""), getattr(c, "chunk_index", 0)
        )
        return (getattr(c, "doc_filename", ""), chapter_no, idx)

    ordered = sorted(chunks, key=_pos)

    # Never mix documents in one window.
    doc_groups: list[list] = []
    current: list = []
    for ch in ordered:
        if current and ch.doc_filename != current[-1].doc_filename:
            doc_groups.append(current)
            current = []
        current.append(ch)
    if current:
        doc_groups.append(current)

    batches: list[list] = []
    for group in doc_groups:
        n = len(group)
        if n <= window_size:
            batches.append(group)
            continue
        start = 0
        while start < n:
            batches.append(group[start:start + window_size])
            if start + window_size >= n:
                break
            start += stride
    return batches


def _parse_json_response(content: str) -> dict | None:
    """Parse JSON from LLM response. Returns dict or None."""
    try:
        start = content.find("{")
        if start < 0:
            return None
        depth = 0
        end = start
        for i in range(start, len(content)):
            if content[i] == "{":
                depth += 1
            elif content[i] == "}":
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        json_str = content[start:end]
        return json.loads(json_str)
    except (json.JSONDecodeError, TypeError):
        return None


def _build_batch_input(batch: list, chunk_max_chars: int) -> tuple[str, str, str]:
    """Build the combined text for one batch. Returns (combined_text, source_file, source_chapter)."""
    source_chunk = batch[0]
    source_file = source_chunk.doc_filename
    source_chapter = source_chunk.chapter_title

    sections = []
    for i, ch in enumerate(batch):
        if not ch.text.strip():
            continue
        header = f"[片段 {i} | {source_file}"
        if source_chapter:
            header += f" | {source_chapter}"
        sections.append(f"{header}] {ch.text[:chunk_max_chars]}")

    combined_text = "\n\n---\n\n".join(sections) if sections else ""
    return combined_text, source_file, source_chapter


async def _process_one_batch(
    llm: ChatOpenAI,
    batch_prompt: str,
    batch: list,
    chunk_max_chars: int,
    max_concepts: int,
    batch_num: int,
    total_batches: int,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    """Process a single batch: call LLM → parse JSON. Runs under semaphore for concurrency control."""
    combined_text, source_file, source_chapter = _build_batch_input(batch, chunk_max_chars)
    if not combined_text:
        return None

    async with semaphore:
        logger.info("Batch %d/%d [%s%s] starting...",
                     batch_num, total_batches, source_file,
                     f" / {source_chapter}" if source_chapter else "")
        content = await _llm_invoke_with_retry(
            llm, batch_prompt, combined_text,
            len([ch for ch in batch if ch.text.strip()]), max_concepts,
        )

    if content is None:
        logger.warning("Batch %d/%d failed after retries", batch_num, total_batches)
        return None

    data = _parse_json_response(content)
    if data is None:
        logger.warning("Batch %d/%d JSON parse failed", batch_num, total_batches)
        return None

    # Attach source attribution — also store batch for fragment lookup
    data["_source_file"] = source_file
    data["_source_chunk_id"] = batch[0].chunk_id  # fallback
    data["_batch_chunks"] = batch
    concepts = data.get("cs", data.get("concepts", []))
    relations = data.get("rs", data.get("relations", []))
    logger.info("Batch %d/%d [%s%s]: %d concepts, %d relations",
                 batch_num, total_batches, source_file,
                 f" / {source_chapter}" if source_chapter else "",
                 len(concepts), len(relations))
    return data


def _match_quote(
    quote: str,
    prefer_ids: list[str],
    chunk_norms: dict[str, str],
) -> str | None:
    """Return the chunk id whose text contains `quote` verbatim (whitespace-insensitive).

    `prefer_ids` are tried first (the chunks the LLM was looking at), then the
    whole corpus.  Quotes shorter than MIN_QUOTE_LEN are rejected: they match
    almost everywhere and prove nothing.
    """
    q = normalize_cjk(quote)
    if len(q) < MIN_QUOTE_LEN:
        return None
    for cid in prefer_ids:
        if q in chunk_norms.get(cid, ""):
            return cid
    for cid, norm_text in chunk_norms.items():
        if q in norm_text:
            return cid
    return None


def _backfill_chunk_links(
    kg: KnowledgeGraph,
    corpus: list[TextChunk],
    only_docs: set[str] | None = None,
    owner_id: str = "",
) -> int:
    """Point every concept at all corpus chunks that literally contain its name.

    Deterministic, no LLM.  Additive: existing links are preserved.
    """
    norm_chunks = [(c.chunk_id, normalize_cjk(c.text)) for c in corpus]
    updated = 0

    for concept in kg.get_all_concepts(owner_id=owner_id):
        if only_docs is not None and concept.doc_filename not in only_docs:
            continue
        key = normalize_cjk(concept.name)
        if len(key) < 2:
            continue
        matched = [cid for cid, text in norm_chunks if key in text]
        if not matched:
            continue

        ordered: list[str] = []
        for cid in ([concept.source_chunk_id] if concept.source_chunk_id else []) \
                + concept.related_chunk_ids.split(",") + matched:
            cid = (cid or "").strip()
            if cid and cid not in ordered:
                ordered.append(cid)
        if not ordered:
            continue

        new_source, new_related = ordered[0], ",".join(ordered[1:])
        if new_source != concept.source_chunk_id or new_related != concept.related_chunk_ids:
            kg._update_concept_chunks(
                concept.id, source_chunk_id=new_source, related_chunk_ids=new_related,
            )
            updated += 1

    return updated


async def extract_full_document_async(
    chunks: list[TextChunk],
    config: Configuration,
    kg: KnowledgeGraph,
    batch_size: int | None = None,
    concurrency: int | None = None,
    all_chunks: list[TextChunk] | None = None,
    owner_id: str = "",
) -> dict:
    """Extract a knowledge graph from `chunks`.

    `all_chunks` is the full corpus used for evidence lookup and chunk-link
    backfill.  When omitted, `chunks` is used, which is correct for a full
    rebuild and slightly weaker for an incremental import.
    """
    stats = {
        "concepts_extracted": 0,
        "relations_extracted": 0,
        "front_matter_skipped": 0,
        "concepts_dropped_no_name": 0,
        "concepts_dropped_no_evidence": 0,
        "concepts_merged_existing": 0,
        "relations_dropped_type": 0,
        "relations_dropped_evidence": 0,
        "relations_dropped_endpoint": 0,
        "relations_dropped_self_loop": 0,
        "relations_dropped_duplicate": 0,
        "batches": 0,
    }
    if not chunks:
        return stats

    # ---- Front matter never becomes a concept ----
    front_matter = classify_front_matter(chunks)
    usable = [c for c in chunks if c.chunk_id not in front_matter]
    stats["front_matter_skipped"] = len(chunks) - len(usable)
    if not usable:
        logger.warning("[extractor] every chunk was classified as front matter")
        return stats

    window = batch_size or min(config.extract_batch_size, DEFAULT_WINDOW)
    window = max(1, min(window, 40))
    chunk_max_chars = max(config.extract_chunk_max_chars, DEFAULT_CHUNK_MAX_CHARS)
    max_concepts = config.extract_max_concepts_per_batch
    if concurrency is None:
        concurrency = getattr(config, "extract_concurrency", DEFAULT_CONCURRENCY)

    batch_prompt = BATCH_SYSTEM_PROMPT + f"\n\n本批次最多提取 {max_concepts} 个概念。\n"

    llm = ChatOpenAI(
        model=config.llm_model_id,
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        temperature=0.0,
        max_completion_tokens=config.llm_max_tokens,
        model_kwargs={"max_tokens": config.llm_max_tokens},
    )

    batches = _build_window_batches(usable, window_size=window)
    total_batches = len(batches)
    stats["batches"] = total_batches
    logger.info("[extractor] %d chunks, %d windows (size=%d), max_concepts=%d",
                len(usable), total_batches, window, max_concepts)

    # ---- Normalized corpus for evidence lookup (computed once) ----
    corpus: list[TextChunk] = list(all_chunks) if all_chunks is not None else list(chunks)
    known = {c.chunk_id for c in corpus}
    corpus.extend(c for c in chunks if c.chunk_id not in known)
    chunk_norms = {c.chunk_id: normalize_cjk(c.text) for c in corpus}

    # ---- Phase 1: Parallel LLM calls ----
    import time as _time
    _t1 = _time.time()
    semaphore = asyncio.Semaphore(concurrency)
    tasks = [
        _process_one_batch(llm, batch_prompt, batch, chunk_max_chars, max_concepts,
                           i + 1, total_batches, semaphore)
        for i, batch in enumerate(batches)
    ]
    results = await asyncio.gather(*tasks, return_exceptions=True)
    logger.info("[extractor] Phase 1 LLM: %d batches in %.1fs (concurrency=%d)",
                total_batches, _time.time() - _t1, concurrency)

    # ---- Phase 2: Sequential merge (evidence check, dedup, resolve) ----
    concept_map: dict[str, str] = {}      # name_norm -> concept_id
    pending_relations: list[dict] = []
    seen_relations: set[tuple[str, str, str]] = set()

    for result in results:
        if not isinstance(result, dict):
            if isinstance(result, BaseException):
                logger.warning("[extractor] batch failed: %s", result)
            continue

        source_file = result.get("_source_file", "")
        batch_chunks = result.get("_batch_chunks", [])
        batch_ids = [ch.chunk_id for ch in batch_chunks]

        for c in result.get("cs", result.get("concepts", [])) or []:
            name = str(c.get("n") or c.get("name", "")).strip()
            name_norm = normalize_concept_name(name)
            if not name_norm:
                stats["concepts_dropped_no_name"] += 1
                continue

            category = str(c.get("c") or c.get("category", "concept")).strip() or "concept"
            description = str(c.get("d") or c.get("description", "")).strip()

            # Fragment hint → preferred chunks for the quote
            prefer: list[str] = []
            try:
                frag = int(c.get("f"))
                if 0 <= frag < len(batch_chunks):
                    prefer.append(batch_chunks[frag].chunk_id)
            except (TypeError, ValueError):
                pass
            prefer.extend(batch_ids)

            evidence_id = _match_quote(str(c.get("q", "")), prefer, chunk_norms)
            if not evidence_id:
                stats["concepts_dropped_no_evidence"] += 1
                continue

            if name_norm in concept_map:
                continue

            existing = kg.get_concept_by_norm(name_norm, owner_id=owner_id)
            if existing is not None:
                concept_map[name_norm] = existing.id
                stats["concepts_merged_existing"] += 1
                kg.set_description_if_empty(existing.id, description)
                continue

            node = ConceptNode(
                id=str(uuid.uuid4())[:12],
                name=name,
                description=description,
                category=category,
                source_chunk_id=evidence_id,
                doc_filename=source_file,
                owner_id=owner_id,
            )
            kg.add_concept(node, owner_id=owner_id)
            concept_map[name_norm] = node.id
            stats["concepts_extracted"] += 1

        for r in result.get("rs", result.get("relations", [])) or []:
            pending_relations.append({
                "source": str(r.get("s") or r.get("source", "")).strip(),
                "target": str(r.get("t") or r.get("target", "")).strip(),
                "relation_type": str(r.get("y") or r.get("relation_type", "")).strip(),
                "description": str(r.get("d") or r.get("description", "")).strip(),
                "quote": str(r.get("q") or "").strip(),
                "batch_ids": batch_ids,
            })

    # ---- Resolve relations ----
    def _resolve(name: str) -> str | None:
        norm = normalize_concept_name(name)
        if not norm:
            return None
        if norm in concept_map:
            return concept_map[norm]
        node = kg.get_concept_by_norm(norm, owner_id=owner_id)
        if node is not None:
            concept_map[norm] = node.id
            return node.id
        return None

    resolved: list[RelationEdge] = []
    for r in pending_relations:
        rel_type = r["relation_type"]
        if rel_type not in RELATION_TYPES:
            stats["relations_dropped_type"] += 1
            continue

        src_id = _resolve(r["source"])
        tgt_id = _resolve(r["target"])
        if not src_id or not tgt_id:
            stats["relations_dropped_endpoint"] += 1
            continue
        if src_id == tgt_id:
            stats["relations_dropped_self_loop"] += 1
            continue

        evidence_id = _match_quote(r["quote"], r["batch_ids"], chunk_norms)
        if not evidence_id:
            stats["relations_dropped_evidence"] += 1
            continue

        key = (src_id, tgt_id, rel_type)
        if key in seen_relations or (tgt_id, src_id, rel_type) in seen_relations:
            stats["relations_dropped_duplicate"] += 1
            continue
        seen_relations.add(key)

        resolved.append(RelationEdge(
            id=str(uuid.uuid4())[:12],
            source_id=src_id,
            target_id=tgt_id,
            relation_type=rel_type,
            description=r["description"],
            evidence_chunk_id=evidence_id,
            evidence_quote=r["quote"],
            owner_id=owner_id,
        ))

    if resolved:
        kg.add_relations_batch(resolved, owner_id=owner_id)
    stats["relations_extracted"] = len(resolved)

    # ---- Post-processing: deterministic chunk links over the full corpus ----
    _pp_t0 = _time.time()
    only_docs = None if all_chunks is not None else {c.doc_filename for c in chunks}
    updated = _backfill_chunk_links(
        kg, corpus, only_docs=only_docs, owner_id=owner_id,
    )
    if updated:
        logger.info("[extractor] backfill: %d concepts relinked (%.1fs)",
                    updated, _time.time() - _pp_t0)

    logger.info(
        "Extraction complete: %d new concepts, %d relations, %d batches | "
        "dropped: concepts(no_name=%d, no_evidence=%d), "
        "relations(type=%d, evidence=%d, endpoint=%d, self_loop=%d, dup=%d), "
        "front_matter=%d, merged=%d",
        stats["concepts_extracted"], stats["relations_extracted"], total_batches,
        stats["concepts_dropped_no_name"], stats["concepts_dropped_no_evidence"],
        stats["relations_dropped_type"], stats["relations_dropped_evidence"],
        stats["relations_dropped_endpoint"], stats["relations_dropped_self_loop"],
        stats["relations_dropped_duplicate"], stats["front_matter_skipped"],
        stats["concepts_merged_existing"],
    )
    return stats


def extract_full_document(
    chunks: list[TextChunk],
    config: Configuration,
    kg: KnowledgeGraph,
    batch_size: int | None = None,
    all_chunks: list[TextChunk] | None = None,
    owner_id: str = "",
) -> dict:
    """Synchronous wrapper — calls the async version via asyncio.run."""
    return asyncio.run(
        extract_full_document_async(
            chunks, config, kg, batch_size, all_chunks=all_chunks,
            owner_id=owner_id,
        )
    )
