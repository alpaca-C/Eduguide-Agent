#!/usr/bin/env python
"""Small GraphRAG-Bench pilot for the project's dense+sparse+KG retriever.

The official GraphRAG-Bench (Xiao et al.) ships 20 CS textbooks and five
question types.  This script does *not* reproduce the full leaderboard; it
builds an isolated pilot from a few textbooks so the project's own retrieval
arms can be compared end-to-end without touching the user's main index.

Stages
------
prepare   Select textbooks/questions, chunk the corpus into a pilot directory.
index     Index chunks into an isolated Chroma collection and optionally build
          a knowledge graph with the project's extractor.
generate  Run vanilla (dense+sparse+CE) and graph (dense+sparse+KG+CE) arms,
          saving predictions in the official RATIONALE/ANSWER format.
evaluate  Score predictions with the official answer/rationale/AR rules
          (using the configured LLM as judge, not GPT-4o).

Example
-------
python scripts/run_graphrag_bench_pilot.py prepare \
    --textbooks 14,7 --out data/graphrag_bench/pilot --net-questions 15
python scripts/run_graphrag_bench_pilot.py index \
    --pilot data/graphrag_bench/pilot --build-kg
python scripts/run_graphrag_bench_pilot.py generate \
    --pilot data/graphrag_bench/pilot --arms vanilla,graph
python scripts/run_graphrag_bench_pilot.py evaluate \
    --pilot data/graphrag_bench/pilot
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Local model by default; avoids a HuggingFace download on the first run.
os.environ.setdefault("EMBEDDING_MODEL_PATH", str(PROJECT_ROOT / "models" / "qwen3-embedding"))
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("graphrag_pilot")

QUESTION_TYPES = ("FB", "MC", "MS", "OE", "TF")
TOPIC_ALIASES = {
    "database": "database",
    "database systems": "database",
    "computer network": "networks",
    "computer networks": "networks",
}


# ═══════════════════════════════════════════════════════════════════════
# Prepare: textbook → chunks, questions → JSONL
# ═══════════════════════════════════════════════════════════════════════

def _section_title(item: dict) -> str:
    parts = []
    for key in ("chapter", "section", "subsection", "subsubsection"):
        value = str(item.get(key, "") or "").strip()
        if value and value not in parts:
            parts.append(value)
    return " > ".join(parts)[:300]


def _read_textbook(book_id: int) -> list[dict]:
    path = PROJECT_ROOT / "data" / "graphrag_bench" / "textbooks" / f"textbook{book_id}" / "structured.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Download the GraphRAG-Bench dataset first "
            "(see data/graphrag_bench/README.md)."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _chunk_textbook(book_id: int, chunk_size: int, overlap: int) -> list[dict]:
    from src.documents.chunker import chunk_document
    from src.documents.parser import Document

    sections = _read_textbook(book_id)
    out: list[dict] = []
    chunk_idx = 0
    for sec_idx, item in enumerate(sections):
        content = str(item.get("content", "") or "").strip()
        if len(content) < 80:
            continue
        doc = Document(filename=f"textbook{book_id}", content=content)
        title = _section_title(item)
        for ch in chunk_document(doc, chunk_size=chunk_size, chunk_overlap=overlap,
                                 chapter_title=title):
            text = (ch.text or "").strip()
            if len(text) < 40:
                continue
            out.append({
                "chunk_id": f"tb{book_id}_s{sec_idx}_c{chunk_idx}",
                "text": text,
                "doc_filename": f"textbook{book_id}",
                "chapter_title": title,
                "chunk_index": chunk_idx,
                "element_type": "text",
            })
            chunk_idx += 1
    return out


def _question_overlap(question: str, text: str) -> int:
    stop = {
        "what", "which", "following", "about", "does", "have", "with", "from",
        "that", "this", "when", "where", "true", "false", "statements", "select",
        "apply", "would", "could", "should", "there", "their", "between", "into",
    }
    toks = [w for w in re.findall(r"[a-z]{4,}", question.lower()) if w not in stop]
    if not toks:
        return 0
    low = text.lower()
    return sum(low.count(tok) for tok in toks)


def _select_questions(net_questions: int, textbook_ids: list[int]) -> list[dict]:
    """All database questions + a keyword-matched sample of network questions."""
    network_text = ""
    if any(bid in (7, 8) for bid in textbook_ids):
        raw = []
        for bid in (7, 8):
            if bid in textbook_ids:
                raw.extend(str(x.get("content", "")) for x in _read_textbook(bid))
        network_text = " ".join(raw)

    selected: list[dict] = []
    network_pool: list[tuple[int, dict, int]] = []
    for qtype in QUESTION_TYPES:
        path = PROJECT_ROOT / "data" / "graphrag_bench" / "questions" / f"{qtype}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
            if not line.strip():
                continue
            item = json.loads(line)
            topic = TOPIC_ALIASES.get(str(item.get("Level-1 Topic", "")).strip().lower())
            record = {**item, "_type": qtype, "_original_index": idx}
            if topic == "database" and 14 in textbook_ids:
                selected.append(record)
            elif topic == "networks" and network_text:
                score = _question_overlap(item.get("Question", ""), network_text)
                if score > 0:
                    network_pool.append((score, record, idx))

    network_pool.sort(key=lambda x: -x[0])
    # The benchmark repeats some questions across source textbooks.  Keep one
    # copy and backfill from the next-highest-overlap candidates.
    seen_questions = {str(r.get("Question", "")).strip().lower() for r in selected}
    picked = 0
    for _, record, _ in network_pool:
        key = str(record.get("Question", "")).strip().lower()
        if key in seen_questions:
            continue
        seen_questions.add(key)
        selected.append(record)
        picked += 1
        if picked >= max(0, net_questions):
            break
    # Stable order by type then original index, so the evaluator can align.
    selected.sort(key=lambda r: (r["_type"], r["_original_index"]))
    return selected


def cmd_prepare(args: argparse.Namespace) -> int:
    pilot = Path(args.pilot).resolve()
    pilot.mkdir(parents=True, exist_ok=True)
    textbook_ids = [int(x) for x in args.textbooks.split(",") if x.strip()]

    chunks: list[dict] = []
    for bid in textbook_ids:
        book_chunks = _chunk_textbook(bid, args.chunk_size, args.chunk_overlap)
        logger.info("textbook%d: %d chunks", bid, len(book_chunks))
        chunks.extend(book_chunks)

    questions = _select_questions(args.net_questions, textbook_ids)
    (pilot / "corpus.jsonl").write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
        encoding="utf-8",
    )
    (pilot / "questions.jsonl").write_text(
        "\n".join(json.dumps(q, ensure_ascii=False) for q in questions) + "\n",
        encoding="utf-8",
    )
    meta = {
        "textbooks": textbook_ids,
        "chunks": len(chunks),
        "questions": len(questions),
        "by_type": {t: sum(1 for q in questions if q["_type"] == t) for t in QUESTION_TYPES},
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.chunk_overlap,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (pilot / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Index: isolated Chroma + optional KG
# ═══════════════════════════════════════════════════════════════════════

class _PilotVectorStore:
    """Build the real DocumentVectorStore but keep its BM25 cache local."""

    @staticmethod
    def create(storage_dir: Path):
        from src.agents.qa.vector_store import DocumentVectorStore

        class PilotStore(DocumentVectorStore):
            def _bm25_cache_path(self):
                return storage_dir / "bm25_cache.db"

        return PilotStore(storage_dir=str(storage_dir))


def _load_chunks(pilot: Path) -> list[dict]:
    path = pilot / "corpus.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _point_concept_index(index_dir: Path) -> None:
    """Keep the shared ConceptIndex cache inside the pilot directory."""
    import src.knowledge.concept_index as concept_index
    concept_index._INDEX_PATH = index_dir / "kg_concepts.npy"
    concept_index._HASH_PATH = index_dir / "kg_concepts.npy.hash"


def cmd_index(args: argparse.Namespace) -> int:
    pilot = Path(args.pilot).resolve()
    index_dir = pilot / "index"
    index_dir.mkdir(parents=True, exist_ok=True)
    chunks = _load_chunks(pilot)
    if args.max_chunks:
        chunks = chunks[: args.max_chunks]
    logger.info("Indexing %d chunks into %s", len(chunks), index_dir)

    store = _PilotVectorStore.create(index_dir)
    batch = 64
    for i in range(0, len(chunks), batch):
        store.index_chunks(chunks[i:i + batch])
        logger.info("indexed %d/%d", min(i + batch, len(chunks)), len(chunks))

    stats = {"chunks": len(chunks), "chroma": store._collection.count()}

    if args.build_kg:
        from src.config import Configuration
        from src.documents.chunker import TextChunk
        from src.knowledge.graph import KnowledgeGraph
        from src.agents.extractor import extract_full_document_async

        # Keep the concept-index cache inside the pilot directory.  The
        # module-level paths are shared by the whole process, so point them
        # here before any retrieval call can persist/load them.
        _point_concept_index(index_dir)

        kg = KnowledgeGraph(str(index_dir / "knowledge.db"))
        kg.clear()
        text_chunks = [
            TextChunk(
                chunk_id=c["chunk_id"], text=c["text"],
                doc_filename=c["doc_filename"], chunk_index=c["chunk_index"],
                chapter_title=c.get("chapter_title", ""), element_type="text",
            )
            for c in chunks
        ]
        config = Configuration.from_env()
        config.extract_concurrency = args.kg_concurrency
        logger.info("Extracting KG from %d chunks (concurrency=%d)", len(text_chunks), args.kg_concurrency)
        kstats = asyncio.run(extract_full_document_async(
            text_chunks, config, kg,
            batch_size=args.kg_batch_size,
            concurrency=args.kg_concurrency,
        ))
        stats["kg"] = kstats
        stats["concepts"] = len(kg.get_all_concepts())
        logger.info("KG done: %s; concepts=%d", kstats, stats["concepts"])

    (pilot / "index_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Generate: retrieval arms → RATIONALE/ANSWER predictions
# ═══════════════════════════════════════════════════════════════════════

def _format_choices(item: dict) -> str:
    choices = item.get("Choices") or {}
    if not choices:
        return ""
    return "\n".join(f"{k}. {v}" for k, v in choices.items())


def _answer_instruction(item: dict) -> str:
    qtype = item["_type"]
    if qtype == "MC":
        return "ANSWER: one option letter (e.g. A)"
    if qtype == "MS":
        return "ANSWER: all correct option letters, e.g. ABD"
    if qtype == "TF":
        return "ANSWER: True or False"
    if qtype == "FB":
        return "ANSWER: the missing term/phrase only"
    return "ANSWER: a concise answer"


def _build_prompt(item: dict, contexts: list[dict]) -> list[dict]:
    parts = []
    total = 0
    for n, ctx in enumerate(contexts, 1):
        text = (ctx.get("text") or "").strip()
        if not text:
            continue
        block = f"[{n}] {ctx.get('doc_filename','')} / {ctx.get('chapter_title','')}\n{text[:1400]}"
        if total + len(block) > 7000:
            break
        parts.append(block)
        total += len(block)
    context_text = "\n\n".join(parts) if parts else "（无检索结果）"
    choices = _format_choices(item)
    user = (
        "Use only the textbook excerpts below. If they do not contain the answer, "
        "say that the context is insufficient instead of using outside knowledge.\n\n"
        f"=== Context ===\n{context_text}\n\n"
        f"=== Question ===\n{item['Question']}\n"
    )
    if choices:
        user += f"\n=== Choices ===\n{choices}\n"
    user += (
        "\nOutput exactly two lines and nothing else:\n"
        "RATIONALE: <brief reasoning grounded in the excerpts>\n"
        f"{_answer_instruction(item)}\n"
    )
    return [
        {"role": "system", "content": "You are a strict textbook QA evaluator answering from provided evidence only."},
        {"role": "user", "content": user},
    ]


async def _generate_one(llm, item: dict, contexts: list[dict]) -> str:
    from src.harness import invoke_llm

    messages = _build_prompt(item, contexts)
    response = await invoke_llm(
        llm, messages, agent_name="GraphRAGPilot",
        model=os.getenv("LLM_MODEL_ID", ""),
    )
    return response.content if hasattr(response, "content") else str(response)


def _retrieve(arm: str, query: str, vs, kg, top_k: int) -> tuple[list[dict], dict]:
    from src.tools.rag_search import assemble_full_candidates, _ce_rerank

    kwargs = dict(vs=vs, kg=kg if arm == "graph" else None,
                  use_graph=(arm == "graph"),
                  dense_k=max(12, top_k * 2), sparse_k=max(12, top_k * 2))
    candidates, graph_context, stats = assemble_full_candidates(query, top_k, None, **kwargs)
    ranked = _ce_rerank(query, candidates, top_k)
    return ranked, {
        **stats,
        "kg_seeds": len(graph_context),
        "pool": len(candidates),
        "top_sources": {src: sum(1 for c in ranked if c.get("source") == src)
                        for src in ("dense", "sparse", "graph")},
    }


async def _generate_arm(arm: str, questions: list[dict], store, kg, args,
                        pilot: Path, llm) -> None:
    out_dir = pilot / "predictions" / arm
    trace_dir = pilot / "retrieval" / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir.mkdir(parents=True, exist_ok=True)
    by_type: dict[str, dict[str, Any]] = {t: {} for t in QUESTION_TYPES}

    for n, item in enumerate(questions, 1):
        qtype, oi = item["_type"], item["_original_index"]
        key = str(oi)
        pred_path = out_dir / f"GraphRAG-Bench_{qtype}.json"
        if pred_path.exists() and not args.force:
            existing = json.loads(pred_path.read_text(encoding="utf-8"))
            if key in existing:
                by_type[qtype] = existing
                continue
        t0 = time.time()
        contexts, ret_stats = _retrieve(arm, item["Question"], store, kg, args.top_k)
        t1 = time.time()
        try:
            prediction = await _generate_one(llm, item, contexts)
        except Exception as exc:
            logger.error("generation failed for %s/%s: %s", qtype, key, exc)
            prediction = "RATIONALE: generation failed\nANSWER: "
        t2 = time.time()
        by_type[qtype][key] = {"prediction": prediction}
        trace = {
            "type": qtype, "original_index": oi,
            "question": item["Question"],
            "retrieval_s": round(t1 - t0, 3),
            "generation_s": round(t2 - t1, 3),
            "retrieval_stats": ret_stats,
            "top_k": [
                {"chunk_id": c.get("chunk_id"), "source": c.get("source"),
                 "ce_score": c.get("ce_score"), "doc": c.get("doc_filename"),
                 "chapter": c.get("chapter_title")}
                for c in contexts
            ],
        }
        (trace_dir / f"{qtype}_{key}.json").write_text(
            json.dumps(trace, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        logger.info("[%s] %d/%d %s/%s (retrieve %.2fs, gen %.2fs)",
                    arm, n, len(questions), qtype, key, t1 - t0, t2 - t1)

    for qtype, data in by_type.items():
        (out_dir / f"GraphRAG-Bench_{qtype}.json").write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )


def cmd_generate(args: argparse.Namespace) -> int:
    from langchain_openai import ChatOpenAI
    from src.config import Configuration
    from src.knowledge.graph import KnowledgeGraph

    pilot = Path(args.pilot).resolve()
    index_dir = pilot / "index"
    _point_concept_index(index_dir)
    store = _PilotVectorStore.create(index_dir)
    kg = KnowledgeGraph(str(index_dir / "knowledge.db"))
    if args.arms_graph_check and not kg.get_all_concepts():
        logger.warning("KG is empty; graph arm will behave like vanilla. Run `index --build-kg` first.")

    questions = [
        json.loads(line) for line in (pilot / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit:
        questions = questions[: args.limit]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in arms:
        if arm not in ("vanilla", "graph"):
            raise ValueError(f"unknown arm: {arm}")

    config = Configuration.from_env()
    llm = ChatOpenAI(
        model=config.llm_model_id, api_key=config.llm_api_key,
        base_url=config.llm_base_url, temperature=0.0,
        max_tokens=args.max_tokens,
    )
    for arm in arms:
        asyncio.run(_generate_arm(arm, questions, store, kg, args, pilot, llm))
    return 0


# ═══════════════════════════════════════════════════════════════════════
# Evaluate: official answer/rationale/AR rules
# ═══════════════════════════════════════════════════════════════════════

def _extract_feature(text: str) -> tuple[str, str]:
    text = text or ""
    if "Please answer the following" in text:
        text = text.split("Please answer the following")[0].strip()
    parts = re.split(r"ANSWER\s*:", text, maxsplit=1, flags=re.IGNORECASE)
    if len(parts) < 2:
        return "", ""
    answer = parts[1].strip().split("\n")[0].strip()
    rationale_part = parts[0].strip()
    rat = re.split(r"RATIONALE\s*:", rationale_part, maxsplit=1, flags=re.IGNORECASE)
    rationale = rat[1].strip() if len(rat) > 1 else rationale_part
    return rationale, answer


def _norm_answer(value: str) -> str:
    value = (value or "").replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", value.strip()).lower().strip(" .。;；:：")


def _exact_answer_score(qtype: str, pred: str, gold: str) -> float:
    p = _norm_answer(pred)
    g = _norm_answer(gold)
    if qtype == "MC":
        # Keep the first standalone option letter; tolerate "A.", "(A)", "A) ...".
        m = re.search(r"\b([a-d])\b", p)
        if m:
            p = m.group(1)
        m = re.search(r"\b([a-d])\b", g)
        if m:
            g = m.group(1)
        return 1.0 if p == g else 0.0
    if qtype == "TF":
        if p.startswith("true") or p in ("t", "yes", "正确"):
            p = "true"
        elif p.startswith("false") or p in ("f", "no", "错误"):
            p = "false"
        if g.startswith("true") or g in ("t", "yes", "正确"):
            g = "true"
        elif g.startswith("false") or g in ("f", "no", "错误"):
            g = "false"
        return 1.0 if p == g else 0.0
    return 1.0 if p == g else 0.0


def _ms_score(pred: str, gold: str) -> float:
    p = set(re.findall(r"[A-Z]", (pred or "").upper()))
    g = set(re.findall(r"[A-Z]", (gold or "").upper()))
    if not g:
        return 0.0
    if p == g:
        return 1.0
    if p and p.issubset(g):
        return 0.5
    return 0.0


def _ar_score(answer: float, rationale: float) -> float:
    if answer == 1 and rationale == 1:
        return 1.0
    if answer == 1 and rationale == 0.5:
        return 0.5
    if answer == 0 and rationale == 0.5:
        return 0.25
    if (answer == 0 and rationale == 1) or (answer == 1 and rationale == 0):
        return 0.5
    return 0.0


async def _judge(llm, prompt: str, sem: asyncio.Semaphore) -> float:
    async with sem:
        try:
            resp = await llm.ainvoke(prompt)
            text = resp.content if hasattr(resp, "content") else str(resp)
            match = re.search(r"(0(?:\.\d+)?|1(?:\.0+)?)", text)
            return max(0.0, min(1.0, float(match.group(1)))) if match else 0.0
        except Exception as exc:
            logger.warning("judge failed: %s", exc)
            return 0.0


async def _score_one(llm, item: dict, pred: str, sem: asyncio.Semaphore) -> dict:
    qtype = item["_type"]
    rationale, answer = _extract_feature(pred)
    if qtype in ("MC", "TF"):
        answer_score = _exact_answer_score(qtype, answer, str(item["Answer"]))
    elif qtype == "MS":
        answer_score = _ms_score(answer, str(item["Answer"]))
    else:
        answer_score = await _judge(
            llm,
            "You are a strict evaluator. Compare the following two answers for correctness and completeness:\n\n"
            f"Predicted Answer: {answer}\nGold Answer: {item['Answer']}\n\n"
            "Please evaluate the predicted answer in comparison to the gold answer. "
            "Respond with a score between 0 and 1:\n"
            "- 1: The predicted answer fully aligns with the gold answer.\n"
            "- 0.5: The predicted answer is partially correct but lacks completeness or includes incorrect information.\n"
            "- 0: The predicted answer is incorrect or completely misaligned with the gold answer.\n\n"
            "only provide the score without any explanation.",
            sem,
        )
    rationale_score = await _judge(
        llm,
        "You are a strict evaluator. Compare the following two rationales for correctness and completeness:\n\n"
        f"Predicted Rationale: {rationale}\nGold Rationale: {item['Rationale']}\n\n"
        "Please evaluate the predicted rationale in comparison to the gold rationale. "
        "Respond with a score between 0 and 1:\n"
        "- 1: The predicted rationale fully aligns with the gold rationale.\n"
        "- 0.5: The predicted rationale is partially correct but lacks completeness or includes incorrect information.\n"
        "- 0: The predicted rationale is incorrect or completely misaligned with the gold rationale.\n\n"
        "only provide the score without any explanation.",
        sem,
    )
    return {
        "type": qtype, "topic": item.get("Level-1 Topic", ""),
        "answer": answer, "gold_answer": item["Answer"],
        "answer_score": answer_score, "rationale_score": rationale_score,
        "ar_score": _ar_score(answer_score, rationale_score),
        "prediction": pred,
    }


def _aggregate(rows: list[dict]) -> dict:
    def mean(key: str, subset: Iterable[dict]) -> float:
        vals = [r[key] for r in subset]
        return sum(vals) / len(vals) if vals else 0.0

    out = {"total": {"count": len(rows)}}
    for key in ("answer_score", "rationale_score", "ar_score"):
        out["total"][key] = mean(key, rows)
    out["by_type"] = {}
    for t in QUESTION_TYPES:
        subset = [r for r in rows if r["type"] == t]
        if subset:
            out["by_type"][t] = {
                "count": len(subset),
                **{k: mean(k, subset) for k in ("answer_score", "rationale_score", "ar_score")},
            }
    out["by_topic"] = {}
    for topic in sorted({r["topic"] for r in rows}):
        subset = [r for r in rows if r["topic"] == topic]
        out["by_topic"][topic] = {
            "count": len(subset),
            **{k: mean(k, subset) for k in ("answer_score", "rationale_score", "ar_score")},
        }
    return out


async def _evaluate_arm(llm, questions: list[dict], pred_dir: Path, sem: asyncio.Semaphore) -> dict:
    rows: list[dict] = []
    for item in questions:
        qtype, oi = item["_type"], str(item["_original_index"])
        path = pred_dir / f"GraphRAG-Bench_{qtype}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if oi not in data:
            continue
        rows.append(await _score_one(llm, item, data[oi].get("prediction", ""), sem))
    return {"metrics": _aggregate(rows), "rows": rows}


def cmd_evaluate(args: argparse.Namespace) -> int:
    from langchain_openai import ChatOpenAI
    from src.config import Configuration

    pilot = Path(args.pilot).resolve()
    questions = [
        json.loads(line) for line in (pilot / "questions.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    config = Configuration.from_env()
    llm = ChatOpenAI(
        model=config.llm_model_id, api_key=config.llm_api_key,
        base_url=config.llm_base_url, temperature=0.0, max_tokens=8,
    )
    sem = asyncio.Semaphore(args.judge_concurrency)
    results = {}

    async def run_all():
        for arm_dir in sorted((pilot / "predictions").iterdir()):
            if not arm_dir.is_dir():
                continue
            logger.info("evaluating %s", arm_dir.name)
            results[arm_dir.name] = await _evaluate_arm(llm, questions, arm_dir, sem)

    asyncio.run(run_all())

    out_path = pilot / "results.json"
    out_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# GraphRAG-Bench pilot", "", "| arm | n | answer | rationale | AR |", "|---|---:|---:|---:|---:|"]
    for arm, data in results.items():
        m = data["metrics"]["total"]
        lines.append(f"| {arm} | {m['count']} | {m['answer_score']:.3f} | "
                     f"{m['rationale_score']:.3f} | {m['ar_score']:.3f} |")
    (pilot / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="select textbooks/questions and chunk corpus")
    p.add_argument("--pilot", default="data/graphrag_bench/pilot")
    p.add_argument("--textbooks", default="14,7")
    p.add_argument("--net-questions", type=int, default=15)
    p.add_argument("--chunk-size", type=int, default=900)
    p.add_argument("--chunk-overlap", type=int, default=120)
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("index", help="index corpus and optionally extract KG")
    p.add_argument("--pilot", default="data/graphrag_bench/pilot")
    p.add_argument("--max-chunks", type=int, default=0)
    p.add_argument("--build-kg", action="store_true")
    p.add_argument("--kg-batch-size", type=int, default=20)
    p.add_argument("--kg-concurrency", type=int, default=3)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("generate", help="run retrieval arms and generate predictions")
    p.add_argument("--pilot", default="data/graphrag_bench/pilot")
    p.add_argument("--arms", default="vanilla,graph")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=600)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--force", action="store_true")
    p.add_argument("--arms-graph-check", action="store_true", default=True)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("evaluate", help="score predictions with answer/rationale/AR rules")
    p.add_argument("--pilot", default="data/graphrag_bench/pilot")
    p.add_argument("--judge-concurrency", type=int, default=4)
    p.set_defaults(func=cmd_evaluate)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
