"""Run a paired open-book comparison through the production QA branches."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
from contextvars import ContextVar
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CASES = ROOT / "tests/fixtures/open_book_qa_cases.json"
ACTIVE_NODE: ContextVar[int | None] = ContextVar("open_book_node", default=None)


async def run_case(case, arm, config, pipeline, trace_by_request, timeout):
    from src.agents.qa.orchestrator import QASystem
    from src.harness import _request_counters, get_hook_manager
    from src.tools.web_search import web_search_permission

    qa = QASystem(config, gssc_pipeline=pipeline)
    original_route = qa._route_question
    original_plan = qa._planner.plan
    original_step = qa._executor._execute_sub_question
    trace = {"router": {}, "plan": [], "steps": [], "tools": []}

    async def route(*args, **kwargs):
        result = await original_route(*args, **kwargs)
        trace["router"] = dict(result.metadata)
        result.metadata["difficulty"] = arm
        return result

    async def plan(*args, **kwargs):
        trace["plan"] = await original_plan(*args, **kwargs)
        return trace["plan"]

    async def step(sub, conclusions, *args, **kwargs):
        token = ACTIVE_NODE.set(sub["id"])
        try:
            result = await original_step(sub, conclusions, *args, **kwargs)
        finally:
            ACTIVE_NODE.reset(token)
        trace["steps"].append({
            "id": sub["id"], "question": sub["question"],
            "inputs": {str(dep): conclusions.get(dep) for dep in sub.get("depends_on", [])},
            "conclusion": result["conclusion"],
        })
        return result

    qa._route_question = route
    qa._planner.plan = plan
    qa._executor._execute_sub_question = step

    request_id = f"{case['id']}-{arm}"
    trace_by_request[request_id] = trace
    get_hook_manager().begin_request(request_id)
    started = perf_counter()
    docs = {cid.rsplit("_Ch", 1)[0] for ids in case["evidence"].values() for cid in ids}
    result = {}
    error = ""
    try:
        with web_search_permission("deny"):
            async with asyncio.timeout(timeout):
                result = await qa.answer(case["question"], doc_filter=docs)
    except Exception as exc:
        error = type(exc).__name__
    counts = _request_counters.get()
    trace["steps"].sort(key=lambda node: node["id"])
    retrieved = {cid for tool in trace["tools"] for cid in tool["chunk_ids"]}
    return {
        "case": case["id"], "arm": arm, "route": result.get("route"),
        "answer": result.get("reply", ""), "error": error,
        "llm_calls": counts.llm_calls, "tool_calls": counts.tool_calls,
        "tokens": counts.prompt_tokens + counts.completion_tokens,
        "seconds": round(perf_counter() - started, 2),
        "evidence_hits": {label: sorted(retrieved.intersection(ids))
                          for label, ids in case["evidence"].items()},
        "trace": trace,
    }


async def run(args, workdir, config):
    from src.agents.qa.vector_store import DocumentVectorStore
    from src.context_builder.pipeline import GSSCPipeline
    from src.harness import get_hook_manager, init_hooks
    from src.knowledge import chapter_summaries, concept_index
    from src.knowledge.graph import KnowledgeGraph
    from src.tools import get_tool_registry
    from src.tools.chapter_overview import init_chapter_overview
    from src.tools.rag_search import init_rag_tool

    # Keep mutable stores in the trial directory, including paths not derived
    # from the Chroma directory in the production code.
    DocumentVectorStore._bm25_cache_path = staticmethod(lambda: workdir / "bm25_cache.db")
    chapter_summaries.DEFAULT_DB_PATH = workdir / "chapter_summaries.db"
    concept_index._DATA_DIR = workdir
    concept_index._INDEX_PATH = workdir / "kg_concepts.npy"
    concept_index._HASH_PATH = workdir / "kg_concepts.npy.hash"
    index = DocumentVectorStore(storage_dir=str(workdir))
    graph = KnowledgeGraph(str(workdir / "knowledge.db"))
    init_rag_tool(vs=index, kg=graph)
    init_chapter_overview(vs=index, kg=graph, config=config)
    init_hooks(config)
    pipeline = GSSCPipeline(
        tool_registry=get_tool_registry(), token_budget=config.context_token_budget,
        hard_limit=config.context_hard_limit, relevance_weight=config.context_relevance_weight,
        recency_weight=config.context_recency_weight, min_score=config.context_min_score,
    )
    cases = [case for case in json.loads(args.cases.read_text(encoding="utf-8"))
             if not args.case or case["id"] in args.case]
    if not cases:
        raise SystemExit("No selected cases")
    known = index.get_all_chunk_ids()
    missing = {cid for case in cases for ids in case["evidence"].values() for cid in ids} - known
    if missing:
        raise SystemExit(f"Evidence IDs missing from snapshot: {sorted(missing)}")

    trace_by_request = {}

    async def record_tool(ctx, result):
        trace = trace_by_request.get(ctx.request_id)
        if trace is None:
            return
        items = (getattr(result, "metadata", None) or {}).get("retrieved_items", [])
        trace["tools"].append({
            "node": ACTIVE_NODE.get(), "agent": ctx.agent_name, "tool": ctx.tool_name,
            "query": ctx.tool_args.get("query", getattr(result, "query", "")),
            "chunk_ids": [item["chunk_id"] for item in items if item.get("chunk_id")],
        })

    get_hook_manager().on_after_tool(record_tool)
    # Warm the shared dense model once, outside both arms' measurements.
    print(f"Warming index ({len(known)} chunks)", flush=True)
    if not await asyncio.to_thread(index.search, "凸优化 梯度下降", 1):
        raise SystemExit("Dense warm-up returned no evidence")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for i, case in enumerate(cases):
            arms = ("reasoning", "calculating") if i % 2 == 0 else ("calculating", "reasoning")
            for arm in arms:
                row = await run_case(case, arm, config, pipeline, trace_by_request, args.timeout)
                row["model"] = config.llm_model_id
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{case['id']} / {arm}: {row['route'] or row['error']}, "
                      f"{row['llm_calls']} LLM, {row['seconds']}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--case", action="append", help="Run only this case ID. Repeat to select more.")
    parser.add_argument("--output", type=Path, required=True, help="New JSONL file for paired traces.")
    parser.add_argument("--timeout", type=float, default=120, help="Seconds per arm and case.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new file")
    load_dotenv(ROOT / ".env")
    os.environ.setdefault("EMBEDDING_MODEL_PATH", str(ROOT / "models/qwen3-embedding"))
    os.environ.update(
        CHROMA_SERVER_URL="", MONITORING_ENABLED="false",
        LANGCHAIN_TRACING="false", LANGCHAIN_TRACING_V2="false", LANGSMITH_TRACING="false",
    )
    from src.config import Configuration

    config = Configuration.from_env()
    if not config.llm_api_key or config.llm_api_key == "sk-placeholder":
        parser.error("Configure the project model before running this evaluation")
    logging.basicConfig(level=logging.WARNING)
    print(f"Preparing an isolated index snapshot for {config.llm_model_id}", flush=True)
    with TemporaryDirectory(prefix="open-book-qa-", ignore_cleanup_errors=True) as temp:
        workdir = Path(temp)
        shutil.copytree(ROOT / "data/chroma", workdir / "chroma", ignore=shutil.ignore_patterns("*.lock"))
        for name in ("knowledge.db", "chapter_summaries.db"):
            shutil.copy2(ROOT / "data" / name, workdir / name)
        asyncio.run(run(args, workdir, config))


if __name__ == "__main__":
    main()
