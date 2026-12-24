"""Three answer systems for the math evaluation.

Arms
----
``calculating``
    The production QASystem, forced onto the calculating branch
    (Planner → Executor, with a merge call only for multiple sub-questions).
    The Router and Rewriter are bypassed by eval-only instance patches;
    production routing is untouched.

``react``
    A single-agent ReAct loop with at most five assistant turns. The default
    tool is a safe calculator; ``--react-tools none`` removes it. In open-book
    mode a ``retrieve`` tool is added using the same RAG strategy as production.

``direct``
    One LLM call, no tools, no retrieval. A lower bound that makes the value of
    orchestration/tool use explicit.

Retrieval
---------
Closed-book is the default and is enforced two ways: the calculating arm's
retrieval tools are replaced with an empty-result stub, and the whole call runs
under ``web_search_permission("deny")``. Open-book mode initializes the real
AppContext and uses the indexed textbook corpus.

All arms run inside a harness request scope, so LLM/tool counts and tokens come
from the same instrumentation used by the product.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ...agents.base import AgentInput, AgentOutput, BaseAgent
from ...agents.qa.orchestrator import QASystem
from ...config import Configuration
from ...harness import _request_counters, get_hook_manager
from ...llm_json import json_loads_lenient
from ...tools import ToolErrorType, ToolResult
from ...tools.web_search import web_search_permission
from .calculator import calculator_tool

logger = logging.getLogger(__name__)

ToolCallable = Callable[..., Any]


# ── Shared result / instrumentation ─────────────────────────────────


@dataclass
class ArmResult:
    answer: str = ""
    raw_answer: str = ""
    success: bool = True
    error: str = ""
    rounds: int = 0
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    latency_ms: float = 0.0
    trace: list[dict] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


@dataclass
class _Snapshot:
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: int = 0
    budget_exceeded: bool = False


def _snapshot() -> _Snapshot:
    c = _request_counters.get()
    return _Snapshot(
        llm_calls=c.llm_calls,
        prompt_tokens=c.prompt_tokens,
        completion_tokens=c.completion_tokens,
        tool_calls=c.tool_calls,
        budget_exceeded=c.budget_exceeded,
    )


async def _measure(
    request_id: str,
    fn: Callable[[], Awaitable[Any]],
) -> tuple[Any, _Snapshot, float, str]:
    """Run ``fn`` under a fresh request scope and return counters + latency."""
    manager = get_hook_manager()
    manager.begin_request(request_id or uuid.uuid4().hex[:8])
    started = time.perf_counter()
    payload: Any = None
    error = ""
    try:
        payload = await fn()
    except Exception as exc:  # noqa: BLE001 - the eval row records the failure
        error = f"{type(exc).__name__}: {exc}"
        logger.exception("math eval arm failed")
    latency_ms = (time.perf_counter() - started) * 1000.0
    return payload, _snapshot(), latency_ms, error


class _NullRagSkill:
    """No-op stand-in for closed-book runs."""

    def mark_unsatisfied(self, *args, **kwargs):
        return None


async def _empty_tool(query: str = "", **kwargs) -> ToolResult:
    return ToolResult(
        tool_name="closed_book",
        query=str(query),
        content="",
        error=ToolErrorType.EMPTY_RESULT,
        error_detail="retrieval disabled for closed-book math evaluation",
    )


def _closed_book_tools() -> dict:
    names = ("rag_skill", "rag_search", "rag_fullsearch", "chapter_overview", "web_search")
    return {
        name: {
            "name": name,
            "description": "disabled in closed-book math evaluation",
            "func": _empty_tool,
            "llm_visible": False,
        }
        for name in names
    }


# ── Calculating arm ─────────────────────────────────────────────────


_CLOSED_BOOK_THINK = """你是一个数学子问题求解器。当前是闭卷评测：没有教材可检索。

**原始问题：** {original_question}
**当前子问题：** {sub_question}
**前置结论：**
{dep_conclusions}

请直接根据题目条件推理，输出 2-5 句结论，包含必要的公式/数值/计算过程。
不要调用检索工具，也不要因为“没有教材”而拒绝回答。

**输出格式（必须遵守）：**
- 先写推理/计算过程。
- 最后一行必须是：最终答案：\\boxed{{...}}
- 答案行只放最终答案；不要把单位、解释、验证过程或干扰项写在答案行里。
- 如果有多个答案，用逗号分隔；如果答案是方程，写完整解。
结论："""


_OPEN_CONTEXT: Any = None


def _ensure_open_context(config: Configuration):
    global _OPEN_CONTEXT
    if _OPEN_CONTEXT is None:
        from ...context import init_context
        from ...harness import init_hooks
        init_hooks(config)
        _OPEN_CONTEXT = init_context(config)
    return _OPEN_CONTEXT


def _compact_records(records: list[dict]) -> list[dict]:
    """Trace-friendly projection of Executor records (drop ToolResult objects)."""
    out = []
    for rec in records or []:
        out.append({
            "id": rec.get("id"),
            "question": rec.get("question", ""),
            "dependencies": rec.get("dependencies", []),
            "needed_search": rec.get("needed_search"),
            "tool_used": rec.get("tool_used", ""),
            "keywords_used": rec.get("keywords_used", []),
            "n_results": len(rec.get("search_results") or []),
            "conclusion": rec.get("conclusion", ""),
        })
    return out


class CalculatingArm:
    """Production QA pipeline forced onto the calculating branch."""

    name = "calculating"

    def __init__(
        self,
        config: Configuration,
        *,
        retrieval: str = "closed",
        closed_book_mode: str = "adapted",
        open_context: Any = None,
    ):
        self._config = config
        self._retrieval = retrieval
        self._closed_book_mode = closed_book_mode
        self._open_context = open_context
        self._qa: QASystem | None = None
        self._trace: list[dict] = []

    # ── Setup ───────────────────────────────────────────────────────

    def _build_qa(self) -> QASystem:
        if self._retrieval == "open":
            ctx = self._open_context or _ensure_open_context(self._config)
            qa = QASystem(
                self._config,
                gssc_pipeline=ctx.gssc_pipeline,
                rag_skill=ctx.rag_skill,
                memory_manager=ctx.memory_manager,
            )
        else:
            qa = QASystem(
                self._config,
                gssc_pipeline=None,
                rag_skill=_NullRagSkill(),
                memory_manager=None,
            )
            qa._rag_skill = None
            tools = _closed_book_tools()
            qa._executor._tools = dict(tools)
            qa._solver._tools = dict(tools)
            if self._closed_book_mode == "adapted":
                self._install_closed_book_think(qa)

        # Eval-only route override: keep production classification untouched.
        async def _forced_route(*args, **kwargs):
            return AgentOutput(success=True, metadata={
                "difficulty": "calculating",
                "reason": "forced by math evaluation harness",
                "target_docs": [],
                "decomposition": [],
                "tool_hint": "",
            })

        async def _no_rewrite(*args, **kwargs):
            return []

        qa._route_question = _forced_route  # type: ignore[method-assign]
        qa._run_rewriter = _no_rewrite       # type: ignore[method-assign]
        # Eval runs must not write cross-session episodes into the shared DB.
        qa._record_episode = lambda *args, **kwargs: None  # type: ignore[method-assign]

        self._instrument(qa)
        return qa

    @staticmethod
    def _install_closed_book_think(qa: QASystem) -> None:
        """Make the Executor use its no-search branch in a closed-book run.

        The production Think prompt starts with "first sub-question → call
        rag_skill", which is correct for a RAG product but guarantees an empty
        observation when no corpus exists. This eval-only Think wrapper keeps
        the Planner/Executor structure and the Executor's no-search branch,
        while letting the sub-solver actually solve the problem.
        """
        executor = qa._executor

        async def think(sub_question, dep_conclusions, original_question,
                        gssc_block="", doc_catalog=None):
            system = _CLOSED_BOOK_THINK.format(
                original_question=original_question,
                sub_question=sub_question,
                dep_conclusions=dep_conclusions or "（无，这是第一个子问题）",
            )
            if gssc_block:
                system += "\n\n" + gssc_block
            messages = [
                SystemMessage(content=system),
                HumanMessage(content="请直接给出当前子问题的结论。"),
            ]
            try:
                resp = await executor._llm_retry(
                    messages, llm=executor._think_llm, max_retries=0,
                )
                conclusion = (
                    resp.content.strip() if hasattr(resp, "content")
                    else str(resp).strip()
                )
            except Exception as exc:  # noqa: BLE001 - fall through to executor guard
                logger.warning("closed-book think failed: %s", exc)
                conclusion = ""
            return {
                "needs_search": False,
                "tool": "",
                "keywords": [],
                "books": [],
                "conclusion": conclusion,
            }

        executor._think = think  # type: ignore[method-assign]

    def _instrument(self, qa: QASystem) -> None:
        """Record plan / execute / reflect steps for the JSONL trace.

        Append through ``self._trace`` (not a captured list) so a prebuilt QA
        instance still records into the latest run when tests reuse it.
        """
        round_no = 0

        original_plan = qa._planner.plan

        async def plan(*args, **kwargs):
            nonlocal round_no
            round_no += 1
            result = await original_plan(*args, **kwargs)
            self._trace.append({"step": "plan", "round": round_no, "plan": result})
            return result

        original_execute = qa._executor.execute

        async def execute(*args, **kwargs):
            result = await original_execute(*args, **kwargs)
            self._trace.append({
                "step": "execute",
                "round": round_no,
                "records": _compact_records(result),
            })
            return result

        qa._planner.plan = plan              # type: ignore[method-assign]
        qa._executor.execute = execute       # type: ignore[method-assign]

    # ── Run ─────────────────────────────────────────────────────────

    async def answer(self, question: str) -> ArmResult:
        self._trace = []
        qa = self._build_qa()

        async def run():
            with web_search_permission("deny"):
                return await qa.answer(
                    question,
                    doc_filter=None,
                    session_id=f"math-eval-{uuid.uuid4().hex[:8]}",
                    user_id="math-eval",
                )

        real_id = f"calc-{uuid.uuid4().hex[:8]}"
        payload, snap, latency, error = await _measure(real_id, run)

        result = ArmResult(
            success=not error,
            error=error,
            llm_calls=snap.llm_calls,
            prompt_tokens=snap.prompt_tokens,
            completion_tokens=snap.completion_tokens,
            tool_calls=snap.tool_calls,
            latency_ms=latency,
            trace=self._trace,
            metadata={
                "retrieval": self._retrieval,
                "closed_book_mode": self._closed_book_mode,
                "budget_exceeded": snap.budget_exceeded,
            },
        )
        if isinstance(payload, dict):
            result.answer = str(payload.get("reply", "") or "")
            result.raw_answer = result.answer
            result.rounds = int(payload.get("rounds", 0) or 0)
            result.tool_calls = max(result.tool_calls, len(payload.get("tool_calls") or []))
            result.metadata.update({
                "route": payload.get("route", ""),
                "tool_calls": payload.get("tool_calls") or [],
            })
        return result


# ── ReAct arm ───────────────────────────────────────────────────────


class _LLMCaller(BaseAgent):
    """BaseAgent shell so the ReAct loop reuses the product's retry + hooks."""

    async def run(self, input: AgentInput) -> AgentOutput:  # pragma: no cover
        return AgentOutput(success=True)


_REACT_SYSTEM = """你是一个严谨的数学解题助手。请逐步推理并给出最终答案。

你可以使用以下工具：
{tools}

**输出格式（每一轮只输出一个 JSON 对象，可以在 JSON 前写 Thought）：**
- 调用工具：{{"action": "tool", "tool": "<工具名>", "input": "<参数>"}}
- 给出最终答案：{{"action": "final", "answer": "<最终答案>"}}

规则：
1. 最多 {max_steps} 轮；请在最后一轮之前给出 final。
2. 调用工具后，你会收到 Observation；不要编造 Observation。
3. 最终答案只写数值/表达式/选项，不要写解释；如果是方程，写完整解。
4. 工具结果与你自己的计算冲突时，以工具结果为准并检查输入。
5. 不要输出 JSON 之外的额外代码块。"""

_REACT_USER = """题目：
{question}

请开始。"""


def _last_json_object(text: str) -> dict | None:
    """Return the last balanced JSON object in ``text``, if any."""
    starts = [m.start() for m in re.finditer(r"\{", text or "")]
    for start in reversed(starts):
        depth = 0
        in_string = False
        escape = False
        for i in range(start, len(text)):
            ch = text[i]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    chunk = text[start:i + 1]
                    try:
                        obj = json_loads_lenient(chunk)
                    except json.JSONDecodeError:
                        break
                    if isinstance(obj, dict):
                        return obj
                    break
    return None


def _parse_action(text: str) -> dict | None:
    obj = _last_json_object(text)
    if obj:
        action = str(obj.get("action") or obj.get("type") or "").strip().lower()
        if action in {"final", "finish", "answer"} or "final_answer" in obj:
            answer = obj.get("answer", obj.get("final_answer", ""))
            return {"action": "final", "answer": str(answer).strip()}
        if action in {"tool", "calculator", "calc", "retrieve"}:
            tool = str(obj.get("tool") or ("calculator" if action in {"calculator", "calc"} else "retrieve"))
            value = obj.get("input", obj.get("expression", obj.get("query", "")))
            return {"action": "tool", "tool": tool, "input": str(value).strip()}
    # Lenient fallback: a visible final marker without JSON.
    m = re.search(r"(?:最终答案|答案)\s*[:：]\s*(.+)", text or "")
    if m:
        return {"action": "final", "answer": m.group(1).strip()}
    return None


class ReactArm:
    """Single-agent ReAct loop, at most ``max_steps`` assistant turns."""

    name = "react"

    def __init__(
        self,
        config: Configuration,
        *,
        max_steps: int = 5,
        tools: str = "calculator",
        retrieval: str = "closed",
        open_context: Any = None,
        llm: Any = None,
        tool_overrides: dict[str, ToolCallable] | None = None,
    ):
        self._config = config
        self._max_steps = max(1, int(max_steps))
        self._retrieval = retrieval
        self._open_context = open_context
        self._caller = _LLMCaller(config)
        self._llm = llm or self._caller._make_llm(max_tokens=1500)
        self._tools: dict[str, ToolCallable] = dict(tool_overrides or {})

        if not tool_overrides:
            if tools == "calculator":
                self._tools["calculator"] = calculator_tool
            if retrieval == "open":
                self._tools["retrieve"] = self._retrieve

    async def _retrieve(self, query: str) -> str:
        ctx = self._open_context or _ensure_open_context(self._config)
        result = await ctx.rag_skill.search(query, top_k=5)
        if getattr(result, "is_error", False):
            return f"检索失败：{getattr(result, 'content', '')}"
        return (getattr(result, "content", "") or "（未找到相关内容）")[:4000]

    def _tool_description(self) -> str:
        if not self._tools:
            return "（本题不提供工具，请直接推理并给出 final）"
        lines = []
        for name, func in self._tools.items():
            doc = (inspect.getdoc(func) or "").strip().splitlines()
            lines.append(f"- {name}: {doc[0] if doc else '工具'}")
        return "\n".join(lines)

    async def _call_tool(self, name: str, value: str) -> str:
        func = self._tools.get(name)
        if func is None:
            return f"ERROR: 未知工具 {name}"
        try:
            out = func(value)
            if inspect.isawaitable(out):
                out = await out
            return str(out)
        except Exception as exc:  # noqa: BLE001 - observations, not crashes
            return f"ERROR: {type(exc).__name__}: {exc}"

    async def answer(self, question: str) -> ArmResult:
        system = _REACT_SYSTEM.format(
            tools=self._tool_description(),
            max_steps=self._max_steps,
        )
        messages: list = [
            SystemMessage(content=system),
            HumanMessage(content=_REACT_USER.format(question=question)),
        ]
        trace: list[dict] = []
        last_text = ""
        tool_calls = 0
        turns = 0

        async def run():
            nonlocal last_text, tool_calls, turns
            from ...harness import _agent_name
            _agent_name.set("MathReact")
            for step in range(1, self._max_steps + 1):
                if step == self._max_steps:
                    messages.append(HumanMessage(
                        content="这是最后一轮：必须输出 "
                                '{"action": "final", "answer": "..."}。'
                    ))
                resp = await self._caller._llm_retry(messages, llm=self._llm, max_retries=1)
                text = resp.content if hasattr(resp, "content") else str(resp)
                last_text = str(text or "")
                turns += 1
                trace.append({"step": step, "assistant": last_text})

                action = _parse_action(last_text)
                if action and action["action"] == "final":
                    return action["answer"]
                if action and action["action"] == "tool":
                    tool_calls += 1
                    observation = await self._call_tool(action["tool"], action["input"])
                    trace.append({
                        "step": step,
                        "tool": action["tool"],
                        "input": action["input"],
                        "observation": observation,
                    })
                    messages.append(AIMessage(content=last_text))
                    messages.append(HumanMessage(content=f"Observation: {observation}"))
                    continue

                # No valid action: ask for the required format, keeping the turn.
                messages.append(AIMessage(content=last_text))
                messages.append(HumanMessage(
                    content='请只输出一个 JSON：{"action":"tool",...} 或 '
                            '{"action":"final","answer":"..."}。'
                ))
            return last_text

        request_id = f"react-{uuid.uuid4().hex[:8]}"
        payload, snap, latency, error = await _measure(
            request_id,
            lambda: _with_web_denied(run),
        )
        return ArmResult(
            answer=str(payload or ""),
            raw_answer=str(payload or ""),
            success=not error,
            error=error,
            rounds=turns,
            llm_calls=snap.llm_calls,
            prompt_tokens=snap.prompt_tokens,
            completion_tokens=snap.completion_tokens,
            tool_calls=max(tool_calls, snap.tool_calls),
            latency_ms=latency,
            trace=trace,
            metadata={"retrieval": self._retrieval, "max_steps": self._max_steps},
        )


async def _with_web_denied(fn: Callable[[], Awaitable[Any]]) -> Any:
    with web_search_permission("deny"):
        return await fn()


# ── Direct arm ──────────────────────────────────────────────────────


_DIRECT_SYSTEM = """你是一个数学解题助手。请逐步推理，并在最后一行用
“答案：<最终答案>”的格式给出结果。最终答案只写数值/表达式/选项。"""


class DirectArm:
    """One LLM call — no planning, tools, or retrieval."""

    name = "direct"

    def __init__(self, config: Configuration, *, llm: Any = None):
        self._caller = _LLMCaller(config)
        self._llm = llm or self._caller._make_llm(max_tokens=1500)

    async def answer(self, question: str) -> ArmResult:
        messages = [
            SystemMessage(content=_DIRECT_SYSTEM),
            HumanMessage(content=question),
        ]
        trace: list[dict] = []

        async def run():
            from ...harness import _agent_name
            _agent_name.set("MathDirect")
            resp = await self._caller._llm_retry(messages, llm=self._llm, max_retries=1)
            text = resp.content if hasattr(resp, "content") else str(resp)
            trace.append({"step": 1, "assistant": str(text or "")})
            return str(text or "")

        payload, snap, latency, error = await _measure(
            f"direct-{uuid.uuid4().hex[:8]}",
            lambda: _with_web_denied(run),
        )
        return ArmResult(
            answer=str(payload or ""),
            raw_answer=str(payload or ""),
            success=not error,
            error=error,
            rounds=1 if not error else 0,
            llm_calls=snap.llm_calls,
            prompt_tokens=snap.prompt_tokens,
            completion_tokens=snap.completion_tokens,
            tool_calls=snap.tool_calls,
            latency_ms=latency,
            trace=trace,
            metadata={"retrieval": "closed"},
        )


# ── Factory ─────────────────────────────────────────────────────────


def build_arm(
    system: str,
    config: Configuration,
    *,
    retrieval: str = "closed",
    closed_book_mode: str = "adapted",
    react_tools: str = "calculator",
    react_steps: int = 5,
    open_context: Any = None,
):
    if system in ("calculating", "plan_solve"):
        # ``plan_solve`` is kept as an alias for the pre-rewrite ablation;
        # production calculating now uses the same Plan→Solve pipeline.
        return CalculatingArm(
            config,
            retrieval=retrieval,
            closed_book_mode=closed_book_mode,
            open_context=open_context,
        )
    if system == "react":
        return ReactArm(
            config,
            max_steps=react_steps,
            tools=react_tools,
            retrieval=retrieval,
            open_context=open_context,
        )
    if system == "direct":
        return DirectArm(config)
    raise ValueError(f"unknown system: {system}")
