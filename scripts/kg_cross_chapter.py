"""Discover cross-chapter relations that window extraction cannot see.

Run this once after a full import finishes:

    python scripts/kg_cross_chapter.py --dry-run   # count candidates, write nothing
    python scripts/kg_cross_chapter.py             # judge + write

Pipeline:
    1. embedding top-k neighbours over all concepts (numpy cosine, no faiss)
    2. LLM judges each candidate pair against the five allowed relation types
    3. the evidence quote must exist verbatim in some chunk, else the edge is dropped

It is deliberately NOT part of the import path — it costs one embedding pass
and one LLM call per 25 candidate pairs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("kg_cross_chapter")


def main() -> int:
    ap = argparse.ArgumentParser(description="LLM-verified cross-chapter relation discovery")
    ap.add_argument("--dry-run", action="store_true", help="judge but do not write")
    ap.add_argument("--min-sim", type=float, default=0.80, help="embedding similarity floor")
    ap.add_argument("--top-k", type=int, default=5, help="neighbours per concept")
    ap.add_argument("--max-pairs", type=int, default=None, help="hard cap on candidate pairs")
    ap.add_argument("--model", default="", help="override LLM model id")
    args = ap.parse_args()

    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")

    from src.context import init_context, get_context
    from src.config import Configuration

    config = Configuration()
    init_context(config)
    ctx = get_context()
    kg = ctx.knowledge_graph
    vs = ctx.vector_store

    logger.info("KG: %s", kg.stats())

    data = vs._collection.get(include=["documents"])
    chunk_texts = {cid: (doc or "") for cid, doc in zip(data["ids"], data["documents"])}
    logger.info("Loaded %d chunks for evidence lookup", len(chunk_texts))

    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=args.model or config.llm_model_id,
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        temperature=0.0,
        max_tokens=2000,
    )

    stats = kg.link_cross_chapter(
        embedding_fn=vs._ef,
        llm=llm,
        chunk_texts=chunk_texts,
        similarity_threshold=args.min_sim,
        top_k=args.top_k,
        max_pairs=args.max_pairs,
        persist=not args.dry_run,
    )

    logger.info("=" * 60)
    logger.info("Cross-chapter stats: %s", stats)
    if args.dry_run:
        logger.info("DRY RUN — nothing written")
    else:
        logger.info("KG now: %s", kg.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
