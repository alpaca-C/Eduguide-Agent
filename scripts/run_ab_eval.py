#!/usr/bin/env python
"""A/B Eval: Multi-agent (reasoning) vs Single-agent (one-shot RAG).

Both paths run in-process via init_context(). No HTTP server needed.
"""
import asyncio, json, logging, re, time, sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv
load_dotenv(PROJECT_ROOT / ".env")

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger("ab_eval")

# ── Init context ONCE ──────────────────────────────────────────────
from src.config import Configuration
config = Configuration.from_env()
from src.context import init_context, get_context
init_context(config)
ctx = get_context()

# ── Get QASystem agent ─────────────────────────────────────────────
from src.agents.qa.orchestrator import get_agent
qa_agent = get_agent(config, gssc_pipeline=ctx.gssc_pipeline,
                     rag_skill=ctx.rag_skill, memory_manager=ctx.memory_manager)

# ── Shared LLM for single-agent + judge ────────────────────────────
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

LLM_KWARGS = dict(
    model=config.llm_model_id, api_key=config.llm_api_key,
    base_url=config.llm_base_url, temperature=0.0,
)

JUDGE_PROMPT = """你是一个严格的评测裁判。两个AI助手基于相同的教材资料回答了同一个问题。请分别评分。

## 用户问题
{question}

## 检索到的资料
{contexts}

## 回答A（多Agent协作: Rewriter改写+Router分类+DirectSolver并发搜索+综合）
{answer_a}

## 回答B（单Agent: 原问题直接搜索+一步LLM综合）
{answer_b}

## 评分标准

Faithfulness (0-5): 回答是否只基于资料？有没有编造教材中没有的内容？
- 5: 完全基于资料
- 3: 大部分基于资料，少量推理但未超出范围
- 1: 明显编造了资料中没有的事实

Completeness (0-5): 回答是否覆盖了问题的所有关键点？
- 5: 覆盖所有关键点
- 3: 覆盖主要关键点，少量遗漏
- 1: 关键点大量遗漏

输出JSON（只输出JSON，不要其他）:
{{"faithfulness_a": N, "faithfulness_b": N, "completeness_a": N, "completeness_b": N, "reason": "简要说明差异原因"}}"""


# ── Group B: Single-agent ──────────────────────────────────────────

async def run_single_agent(question: str) -> dict:
    """One rag_search + one LLM synthesize. No rewriter, no router."""
    from src.tools.rag_search import rag_search as rs

    result = await rs(question, top_k=5)
    contexts = result.content if result and not result.is_error else "（无结果）"

    llm = ChatOpenAI(max_tokens=1500, **LLM_KWARGS)
    system = (
        "你是一个教材答疑助手。请基于以下检索到的教材内容回答问题。\n"
        "如果资料不足以回答，必须说'教材中未找到相关内容'，不要编造。\n\n"
        "=== 检索结果 ===\n" + contexts[:4000]
    )
    resp = await llm.ainvoke([
        SystemMessage(content=system),
        HumanMessage(content=question),
    ])
    answer = resp.content if hasattr(resp, "content") else str(resp)
    return {"answer": answer, "contexts": contexts}


# ── Group A: Multi-agent (reasoning path) ──────────────────────────

async def run_multi_agent(question: str) -> dict:
    """Existing QASystem reasoning path."""
    result = await qa_agent.answer(
        question, session_id="ab_eval_a", user_id="ab_eval",
    )
    return {
        "answer": result["reply"],
        "route": result.get("route", ""),
        "rounds": result.get("rounds", 0),
    }


# ── LLM Judge ──────────────────────────────────────────────────────

async def judge(question: str, result_a: dict, result_b: dict) -> dict:
    llm = ChatOpenAI(max_tokens=300, **LLM_KWARGS)
    contexts = result_b.get("contexts", "")[:3000]
    prompt = JUDGE_PROMPT.format(
        question=question, contexts=contexts or "（无）",
        answer_a=result_a["answer"][:2000],
        answer_b=result_b["answer"][:2000],
    )
    resp = await llm.ainvoke([HumanMessage(content=prompt)])
    text = resp.content if hasattr(resp, "content") else str(resp)
    try:
        m = re.search(r'\{.*\}', text, re.DOTALL)
        if m:
            return json.loads(m.group(0))
    except json.JSONDecodeError:
        pass
    return {"error": "parse", "raw": text[:200]}


# ── Main ──────────────────────────────────────────────────────────

async def main():
    questions_path = PROJECT_ROOT / "data" / "eval" / "ab_questions.json"
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    logger.info("Loaded %d questions", len(questions))

    results = []
    for i, q in enumerate(questions):
        qid, question = q["id"], q["question"]
        logger.info("[%d/%d] %s: %s", i + 1, len(questions), qid, question[:60])

        t0 = time.time()
        # Sequential: A first, then B, then judge — avoids CE model contention
        result_a = await run_multi_agent(question)
        result_b = await run_single_agent(question)
        elapsed = time.time() - t0

        scores = await judge(question, result_a, result_b)
        results.append({
            "id": qid, "question": question,
            "answer_a": result_a["answer"][:1500],
            "answer_b": result_b["answer"][:1500],
            "scores": scores, "elapsed_s": round(elapsed, 1),
        })

        fa = scores.get("faithfulness_a", "?")
        fb = scores.get("faithfulness_b", "?")
        ca = scores.get("completeness_a", "?")
        cb = scores.get("completeness_b", "?")
        logger.info("  F: A=%s B=%s | C: A=%s B=%s | %s",
                     fa, fb, ca, cb, scores.get("reason", ""))

    # Summary
    fas = [r["scores"].get("faithfulness_a", 0) for r in results if "faithfulness_a" in r["scores"]]
    fbs = [r["scores"].get("faithfulness_b", 0) for r in results if "faithfulness_b" in r["scores"]]
    cas = [r["scores"].get("completeness_a", 0) for r in results if "completeness_a" in r["scores"]]
    cbs = [r["scores"].get("completeness_b", 0) for r in results if "completeness_b" in r["scores"]]

    def avg(lst): return sum(lst) / len(lst) if lst else 0

    print("\n" + "=" * 65)
    print("A/B Eval: Multi-agent vs Single-agent (14 questions)")
    print("=" * 65)
    print(f"{'Metric':<20} {'Multi-Agent':>12} {'Single-Agent':>12} {'Delta':>10}")
    print("-" * 65)
    print(f"{'Faithfulness':<20} {avg(fas):>12.2f} {avg(fbs):>12.2f} {avg(fas) - avg(fbs):>+10.2f}")
    print(f"{'Completeness':<20} {avg(cas):>12.2f} {avg(cbs):>12.2f} {avg(cas) - avg(cbs):>+10.2f}")
    print("-" * 65)

    out = PROJECT_ROOT / "data" / "eval" / "ab_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nResults: {out}")

if __name__ == "__main__":
    asyncio.run(main())
