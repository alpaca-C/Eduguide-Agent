#!/usr/bin/env python
"""Math evaluation CLI: production calculating vs 5-round ReAct vs one-shot direct.

``plan_solve`` is an alias for the production Plan→Solve pipeline, kept so
older pilot commands still run.


Examples
--------
Smoke test on a local sample (no dataset download):

    python scripts/eval_math.py \
      --data tests/fixtures/math_eval_sample.jsonl --dataset-name sample \
      --systems calculating,react,direct --limit 3 --concurrency 1

Closed-book benchmark:

    python scripts/eval_math.py \
      --data data/eval/math/gsm8k_test.jsonl --dataset-name gsm8k \
      --systems calculating,react,direct --limit 200 --concurrency 4

Open-book (uses the indexed textbook corpus; initialize/build it first):

    python scripts/eval_math.py --data ... --retrieval open --concurrency 1

The CLI never downloads datasets. See docs/math-eval.md for conversion recipes.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

from src.config import Configuration  # noqa: E402
from src.evaluation.math_eval import format_summary, load_items, run_eval  # noqa: E402
from src.harness import init_hooks  # noqa: E402

logger = logging.getLogger("eval_math")

DEFAULT_SYSTEMS = "calculating,react,direct"


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Evaluate the calculating path against ReAct/direct baselines.",
    )
    p.add_argument("--data", required=True,
                   help="Local .json/.jsonl dataset (see docs/math-eval.md).")
    p.add_argument("--dataset-name", default="",
                   help="Benchmark name for extraction, e.g. gsm8k/math/aime/cmath.")
    p.add_argument("--systems", default=DEFAULT_SYSTEMS,
                   help=f"Comma-separated arms (default: {DEFAULT_SYSTEMS}).")
    p.add_argument("--limit", type=int, default=None, help="Max items after offset.")
    p.add_argument("--offset", type=int, default=0, help="Skip first N items.")
    p.add_argument("--retrieval", choices=("closed", "open"), default="closed",
                   help="closed = no retrieval (default); open = indexed textbooks.")
    p.add_argument("--calculating-closed-mode", choices=("adapted", "strict"),
                   default="adapted",
                   help="closed-book calculating: adapted (no-search Executor, "
                        "default) or strict (production Think prompt, will usually "
                        "search an empty corpus).")
    p.add_argument("--react-tools", choices=("calculator", "none"), default="calculator",
                   help="Tools available to the ReAct baseline (default: calculator).")
    p.add_argument("--react-steps", type=int, default=5,
                   help="ReAct assistant turns (default: 5).")
    p.add_argument("--timeout", type=float, default=240.0,
                   help="Per-item timeout in seconds (default: 240).")
    p.add_argument("--concurrency", type=int, default=1,
                   help="Items in flight (default: 1; calculating is stateful).")
    p.add_argument("--output", default="",
                   help="JSONL path (default: data/eval/math_results/<timestamp>.jsonl).")
    p.add_argument("--model", default="", help="Override LLM_MODEL_ID.")
    p.add_argument("--base-url", default="", help="Override LLM_BASE_URL.")
    p.add_argument("--temperature", type=float, default=None,
                   help="Override LLM_TEMPERATURE (default: keep .env, usually 0).")
    p.add_argument("--budget", action="store_true",
                   help="Keep the product per-request LLM budget. Default: unlimited "
                        "so a correct answer is not cut off by a 30-call ceiling.")
    p.add_argument("--log-level", default="INFO",
                   choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    return p.parse_args()


def _build_config(args: argparse.Namespace) -> Configuration:
    overrides = {}
    if args.model:
        overrides["llm_model_id"] = args.model
    if args.base_url:
        overrides["llm_base_url"] = args.base_url
    if args.temperature is not None:
        overrides["llm_temperature"] = args.temperature
    if not args.budget:
        overrides["max_llm_calls_per_request"] = 0
        overrides["max_tokens_per_request"] = 0
    return Configuration(**overrides)


def _default_output() -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return PROJECT_ROOT / "data" / "eval" / "math_results" / f"{stamp}.jsonl"


async def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    load_dotenv(PROJECT_ROOT / ".env")
    config = _build_config(args)

    systems = [s.strip() for s in args.systems.split(",") if s.strip()]
    unknown = set(systems) - {"calculating", "plan_solve", "react", "direct"}
    if unknown:
        logger.error("unknown systems: %s", sorted(unknown))
        return 2

    items = load_items(
        args.data,
        dataset=args.dataset_name,
        limit=args.limit,
        offset=args.offset,
    )
    if not items:
        logger.error("no items loaded from %s", args.data)
        return 2

    # The harness must be initialized before any arm starts a request scope.
    init_hooks(config)

    open_context = None
    if args.retrieval == "open":
        # Building Chroma/embeddings is expensive and shared by all arms.
        from src.context import init_context
        open_context = init_context(config)

    output = Path(args.output) if args.output else _default_output()
    logger.info(
        "Running %d items × %s | retrieval=%s | closed_mode=%s | "
        "react_tools=%s | model=%s",
        len(items), systems, args.retrieval, args.calculating_closed_mode,
        args.react_tools, config.llm_model_id,
    )

    summary = await run_eval(
        items=items,
        systems=systems,
        config=config,
        output=output,
        retrieval=args.retrieval,
        closed_book_mode=args.calculating_closed_mode,
        react_tools=args.react_tools,
        react_steps=args.react_steps,
        timeout_s=args.timeout,
        concurrency=args.concurrency,
        open_context=open_context,
    )
    print(format_summary(summary))
    print(f"\nJSONL:   {output}")
    print(f"Summary: {output.with_suffix('.summary.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
