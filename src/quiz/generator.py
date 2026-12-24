"""Document → question set, streamed as SSE.

The unit of work is a chapter, not a call per question: one chapter prompt
asks for its allocated share of questions and gets back a JSON array.  This
keeps the number of LLM calls at N chapters + N verification calls (instead
of one call per question) while still letting the frontend show each
accepted question as soon as its chapter finishes.

Pipeline per chapter:

    excerpt (sampled head/middle/tail, never only the first 8k)
      └─ LLM → JSON array
           └─ quality.validate_question  (schema + grounding + page anchor)
           └─ quality.near_duplicate     (within the whole set)
           └─ optional verify pass       (model re-answers; mismatch → 待确认)

The page anchor comes from the chunk that shares the most 4-grams with the
question, so ``source.pages`` points at real imported text rather than a
page number the model made up.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from collections.abc import AsyncIterator

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..config import Configuration
from ..harness import BudgetExceeded, invoke_llm
from ..knowledge.chapter_concepts import ensure_doc_concept_chapters
from ..knowledge.chapter_summaries import chapter_digest, get_summary_map
from ..knowledge.textnorm import normalize_cjk
from ..llm_usage import UsageTracker
from ..llm_usage import format_tokens as _fmt_tokens
from ..tenancy import tenant_key
from . import quality, store

logger = logging.getLogger(__name__)

PROMPT_VERSION = "quiz-v3"
MAP_CONCURRENCY = int(os.getenv("QUIZ_MAP_CONCURRENCY", "3"))
CHAPTER_MAX_CHARS = int(os.getenv("QUIZ_CHAPTER_MAX_CHARS", "9000"))
# Output budgets are derived from the number of questions in *this* call.
# A 20-question chapter and a 1-question gap-fill should not share one cap.
QUIZ_GENERATION_TOKENS_PER_QUESTION = int(
    os.getenv("QUIZ_GENERATION_TOKENS_PER_QUESTION", "500")
)
QUIZ_GENERATION_TOKEN_BASE = int(os.getenv("QUIZ_GENERATION_TOKEN_BASE", "800"))
QUIZ_GENERATION_TOKEN_MIN = int(os.getenv("QUIZ_GENERATION_TOKEN_MIN", "2000"))
QUIZ_GENERATION_TOKEN_MAX = int(os.getenv("QUIZ_GENERATION_TOKEN_MAX", "32000"))
QUIZ_VERIFY_TOKENS_PER_QUESTION = int(
    os.getenv("QUIZ_VERIFY_TOKENS_PER_QUESTION", "250")
)
QUIZ_VERIFY_TOKEN_BASE = int(os.getenv("QUIZ_VERIFY_TOKEN_BASE", "400"))
QUIZ_VERIFY_TOKEN_MIN = int(os.getenv("QUIZ_VERIFY_TOKEN_MIN", "800"))
QUIZ_VERIFY_TOKEN_MAX = int(os.getenv("QUIZ_VERIFY_TOKEN_MAX", "12000"))
# Run budget covers generation + optional gap-fill + verification.  Once it
# is reached the optional passes are skipped and the accepted questions are
# returned, rather than failing the whole request.
QUIZ_RUN_TOKENS_PER_QUESTION = int(
    os.getenv("QUIZ_RUN_TOKENS_PER_QUESTION", "1200")
)
QUIZ_RUN_TOKEN_BASE = int(os.getenv("QUIZ_RUN_TOKEN_BASE", "4000"))
QUIZ_RUN_TOKEN_MAX = int(os.getenv("QUIZ_RUN_TOKEN_MAX", "120000"))
MAX_COUNT = 50
DEFAULT_TYPES = ["single", "judge", "fill"]
MAX_PER_KNOWLEDGE_POINT = 2
# The chapter's full concept pool stays available; only a target subset goes
# into one prompt.  Scale the target with the chapter's question allocation
# so a 10-question quiz is not asked to chase 142 knowledge points.
KP_TARGET_FACTOR = int(os.getenv("QUIZ_KP_TARGET_FACTOR", "3"))
KP_TARGET_MIN = int(os.getenv("QUIZ_KP_TARGET_MIN", "8"))
KP_TARGET_MAX = int(os.getenv("QUIZ_KP_TARGET_MAX", "40"))
# Bounded gap-fill: ask once more for a couple of uncovered points.
GAP_FILL_MAX = int(os.getenv("QUIZ_GAP_FILL_MAX", "2"))
VERIFY = os.getenv("QUIZ_VERIFY", "1").lower() not in ("0", "false", "off", "no")

TYPE_NAMES = {
    "single": "单选题",
    "multi": "多选题",
    "judge": "判断题",
    "fill": "填空题",
    "short": "简答题",
}

DIFFICULTY_TEXT = {
    "mixed": "混合（简单约 30%、中等约 50%、困难约 20%）",
    "easy": "简单",
    "medium": "中等",
    "hard": "困难",
}

QUIZ_SYSTEM_PROMPT = """你是一位严谨的课程助教，负责根据教材原文出题。
你只能使用给出的原文，不能引入原文之外的常识、数字或结论。
题目要检验理解（概念、关系、条件、计算），不要考原文措辞或页码。
如果原文不足以支撑一道题，就少出题，不要编。
输出要紧凑：题干不超过 150 字，选择题每个选项不超过 50 字，
解析不超过 150 字；不要输出解题过程或与题目无关的说明。"""

QUIZ_USER_PROMPT = """文档：{source}
章节：{chapter}
{summary}{knowledge_points}
原文（节选，可能不连续）：
{excerpt}

请出 {count} 道题。
题型：只能从 {types} 中选，可以混合。
难度：{difficulty}
{requirements}
要求：
1. 每题都必须能在这段原文中找到依据，不要考原文没提过的内容。
2. 题干要自足，不出现“上文中”“第 X 段”这类指代。
3. 单选题给 4 个选项，恰好 1 个正确；多选题给 4 个选项，2-3 个正确；
   判断题的 options 固定为 ["正确", "错误"]。
4. 单选题、多选题、判断题的 answer 用选项下标（从 0 开始）表示；
   填空题的 answer 写可接受的答案文本（可给同义写法）；
   简答题的 answer 写要点列表。
5. 正确答案的位置要分散，不要总放在第一个。
6. 不要与这些已有题目重复：{avoid}
7. 如果上方给出了知识点清单，每题必须从中选一个主知识点，同时填写
   knowledge_point_id（照抄清单方括号里的 id）和 knowledge_point（照抄名称）；
   如果一道题确实同时考查了清单里的其他知识点，把它们填进
   knowledge_point_ids（包含主知识点 id，去重，最多 4 个）；
   没有同时考查其他点就只填主知识点。优先覆盖还没出过题的知识点，
   不要把题都集中在同一个知识点上。
8. 控制篇幅：题干不超过 150 字；选择题每个选项不超过 50 字；
   解析不超过 150 字；简答题答案不超过 200 字。不要输出额外说明。

只输出 JSON 数组，不要解释，不要代码围栏。每个元素的字段：
{{"type": "single|multi|judge|fill|short",
  "difficulty": "easy|medium|hard",
  "stem": "题干",
  "options": ["选项一", "选项二", "选项三", "选项四"],
  "answer": [0],
  "explanation": "依据原文的简短解析",
  "knowledge_point": "主知识点名称",
  "knowledge_point_id": "主知识点 id（没有清单时留空）",
  "knowledge_point_ids": ["主知识点 id", "同时考查的其他知识点 id"]}}"""

SUMMARY_BLOCK = """
本章知识点提示（来自已有概括，只能用来选题，不能当作原文）：
{points}
"""

KNOWLEDGE_POINT_BLOCK = """
本章知识点清单（按知识图谱整理，出题时优先覆盖）：
{points}
"""

REQUIREMENTS_BLOCK = """
用户对这次出题的要求（优先满足）：
{requirements}
"""

JSON_RETRY_PROMPT = (
    "上面的输出不是合法的题目 JSON 数组。请重新输出这个 JSON 数组，"
    "每个元素包含 type、difficulty、stem、options、answer、explanation、"
    "knowledge_point 字段。题干、选项和解析保持简短，只输出 JSON，"
    "不要解释，不要代码围栏。"
)

VERIFY_SYSTEM_PROMPT = """你是一位校对员，负责只依据给出的原文独立作答。
不要依赖记忆或常识；原文没有明确支持的题，不要猜。"""

VERIFY_PROMPT = """原文（节选）：
{excerpt}

题目：
{items}

请独立回答每道题，输出 JSON 对象：
{{"answers": [{{"n": 1, "answer": [0], "confident": true, "basis": "支撑答案的原文短句"}}]}}
- n 是题号；
- answer 是选项下标（从 0 开始）；判断题的 options 顺序是 ["正确", "错误"]；
- confident 表示原文是否明确支持你的判断；
- basis 照抄原文中支撑答案的短句（≤30 字），没有就留空；
- 只输出 JSON，不要解释。"""


# ── Small helpers ──────────────────────────────────────────────────────

def _ordered_titles(
    vs, filename: str, grouped: dict[str, list[dict]], owner_id: str = ""
) -> list[str]:
    ordered = [
        t
        for t in vs.get_document_outline(filename, owner_id=owner_id)
        if t in grouped
    ]
    ordered.extend(t for t in grouped if t not in ordered)
    return ordered


def _selected_titles(
    vs,
    filename: str,
    grouped: dict[str, list[dict]],
    selected: list[str] | None,
    owner_id: str = "",
) -> list[str]:
    ordered = _ordered_titles(vs, filename, grouped, owner_id=owner_id)
    if not selected:
        return ordered
    wanted = set(selected)
    return [t for t in ordered if t in wanted]


def _chapter_chars(chunks: list[dict]) -> int:
    return sum(len(chunk.get("text") or "") for chunk in chunks)


def _allocation(titles: list[str], grouped: dict[str, list[dict]], count: int) -> list[int]:
    """Split ``count`` over chapters by text volume, at least 1 each when possible."""
    weights = [max(1, _chapter_chars(grouped[t])) for t in titles]
    total = sum(weights)
    if count >= len(titles):
        alloc = [max(1, round(count * w / total)) for w in weights]
    else:
        largest = set(
            sorted(range(len(titles)), key=lambda i: weights[i], reverse=True)[:count]
        )
        alloc = [1 if i in largest else 0 for i in range(len(titles))]

    floor = 1 if count >= len(titles) else 0
    while sum(alloc) > count:
        candidates = [i for i, n in enumerate(alloc) if n > floor]
        if not candidates:
            break
        idx = max(candidates, key=lambda i: alloc[i])
        alloc[idx] -= 1
    i = 0
    while sum(alloc) < count and alloc:
        alloc[i % len(alloc)] += 1
        i += 1
    return alloc


def _chapter_excerpt(chunks: list[dict], limit: int = CHAPTER_MAX_CHARS) -> str:
    """Head + middle + tail sample.

    Sending only the first N characters makes every question come from the
    opening pages; sampling three windows keeps the chapter covered.
    """
    text = "\n\n".join((chunk.get("text") or "").strip() for chunk in chunks).strip()
    if len(text) <= limit:
        return text
    third = max(1, limit // 3)
    head = text[:third]
    mid_start = max(0, len(text) // 2 - third // 2)
    middle = text[mid_start:mid_start + third]
    tail = text[-(limit - 2 * third):]
    return f"{head}\n……\n{middle}\n……\n{tail}"


def _bounded(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def _generation_max_tokens(count: int) -> int:
    """Output cap for one generation call, scaled by its question count."""
    count = max(1, int(count or 1))
    return _bounded(
        QUIZ_GENERATION_TOKEN_BASE + QUIZ_GENERATION_TOKENS_PER_QUESTION * count,
        QUIZ_GENERATION_TOKEN_MIN,
        QUIZ_GENERATION_TOKEN_MAX,
    )


def _verify_max_tokens(count: int) -> int:
    """Output cap for one verification call, scaled by question count."""
    count = max(1, int(count or 1))
    return _bounded(
        QUIZ_VERIFY_TOKEN_BASE + QUIZ_VERIFY_TOKENS_PER_QUESTION * count,
        QUIZ_VERIFY_TOKEN_MIN,
        QUIZ_VERIFY_TOKEN_MAX,
    )


def _run_token_budget(count: int) -> int:
    """Total tokens this quiz may spend before optional passes are skipped."""
    count = max(1, int(count or 1))
    return _bounded(
        QUIZ_RUN_TOKEN_BASE + QUIZ_RUN_TOKENS_PER_QUESTION * count,
        QUIZ_RUN_TOKEN_BASE,
        QUIZ_RUN_TOKEN_MAX,
    )


def _budget_exceeded(usage: UsageTracker, budget: int) -> bool:
    return budget > 0 and usage.total_tokens >= budget


def _summary_block(summary: dict) -> str:
    points = [str(p).strip() for p in (summary or {}).get("key_points") or [] if str(p).strip()]
    if not points:
        return ""
    return SUMMARY_BLOCK.format(points="\n".join(f"- {p}" for p in points[:10]))


def _knowledge_point_block(inventory: list[dict] | None) -> str:
    if not inventory:
        return ""
    lines = []
    for kp in inventory:
        name = str(kp.get("name") or "").strip()
        if not name:
            continue
        description = str(kp.get("description") or "").strip().replace("\n", " ")
        if len(description) > 100:
            description = description[:100] + "…"
        suffix = f"：{description}" if description else ""
        lines.append(f"- [{kp['concept_id']}] {name}{suffix}")
    if not lines:
        return ""
    return KNOWLEDGE_POINT_BLOCK.format(points="\n".join(lines))


def _inventory_by_chapter(rows: list[dict], titles: list[str]) -> dict[str, list[dict]]:
    """Per-chapter KP lists, defined-in-this-chapter points first."""
    wanted = set(titles)
    grouped: dict[str, list[dict]] = {title: [] for title in titles}
    for row in rows or []:
        title = row.get("chapter_title")
        if title not in wanted:
            continue
        grouped[title].append(row)

    inventory: dict[str, list[dict]] = {}
    for title in titles:
        rows_for_chapter = grouped.get(title) or []
        primary = [r for r in rows_for_chapter if r.get("role") == "primary"]
        mention = [r for r in rows_for_chapter if r.get("role") != "primary"]
        seen: set[str] = set()
        items: list[dict] = []
        for row in primary + mention:
            concept_id = str(row.get("concept_id") or "").strip()
            if not concept_id or concept_id in seen:
                continue
            seen.add(concept_id)
            items.append({
                "concept_id": concept_id,
                "name": str(row.get("name") or "").strip(),
                "description": str(row.get("description") or "").strip(),
                "role": row.get("role") or "mention",
                "position": int(row.get("position") or 0),
                "degree": 0,
            })
        inventory[title] = items
    return inventory


def _attach_degrees(kg, inventory: dict[str, list[dict]]) -> None:
    """Add graph degree to each knowledge point, used only for ranking."""
    concept_ids = [
        kp["concept_id"] for kps in inventory.values() for kp in kps
    ]
    getter = getattr(kg, "get_concept_degrees", None)
    if getter is None or not concept_ids:
        return
    try:
        degrees = getter(concept_ids)
    except Exception as exc:  # noqa: BLE001 - ranking enhancement only
        logger.warning("KG degree lookup failed: %s", exc)
        return
    for kps in inventory.values():
        for kp in kps:
            kp["degree"] = int(degrees.get(kp["concept_id"], 0))


def _target_limit(allocation: int) -> int:
    """How many knowledge points to put in front of the model for a chapter."""
    scaled = max(1, allocation) * max(1, KP_TARGET_FACTOR)
    return max(KP_TARGET_MIN, min(KP_TARGET_MAX, scaled))


def _select_targets(chapter_kps: list[dict], allocation: int) -> list[dict]:
    """Pick this chapter's prompt targets from its full knowledge-point pool.

    Definition points first, then graph centrality, then reading position.
    A chapter that already fits the budget is sent whole.
    """
    if not chapter_kps:
        return []
    limit = _target_limit(allocation)
    if len(chapter_kps) <= limit:
        return list(chapter_kps)
    ranked = sorted(
        chapter_kps,
        key=lambda kp: (
            0 if kp.get("role") == "primary" else 1,
            -int(kp.get("degree") or 0),
            int(kp.get("position") or 0),
            str(kp.get("name") or ""),
        ),
    )
    return ranked[:limit]


def _kp_fingerprint(inventory: dict[str, list[dict]]) -> str:
    """Digest of the ranking-relevant inventory state.

    Targets are chosen by role/degree/position, so a relation or chunk-order
    change must invalidate the cached quiz even when the concept ids stay the
    same.
    """
    parts = []
    for title, kps in inventory.items():
        ranked = ",".join(
            f"{kp['concept_id']}:{kp.get('degree', 0)}:{kp.get('position', 0)}"
            for kp in kps
        )
        parts.append(f"{title}:{ranked}")
    payload = "|".join(parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16] if payload else ""


def _requirements_block(requirements: str) -> str:
    requirements = (requirements or "").strip()
    if not requirements:
        return ""
    return REQUIREMENTS_BLOCK.format(requirements=requirements)


def _avoid_block(stems: list[str]) -> str:
    if not stems:
        return "（无）"
    return "；".join(stems[:12])


def _normalize_types(types: list[str] | None) -> list[str]:
    wanted: list[str] = []
    for qtype in types or DEFAULT_TYPES:
        qtype = str(qtype).strip().lower()
        if qtype in quality.ALLOWED_TYPES and qtype not in wanted:
            wanted.append(qtype)
    return wanted or list(DEFAULT_TYPES)


def _normalize_difficulty(difficulty: str | None) -> str:
    difficulty = (difficulty or "mixed").strip().lower()
    return difficulty if difficulty in DIFFICULTY_TEXT else "mixed"


def _digest(
    titles: list[str],
    grouped: dict[str, list[dict]],
    model: str,
    *,
    types: list[str],
    difficulty: str,
    requirements: str,
    count: int,
    kp_fingerprint: str = "",
) -> str:
    payload = "|".join(
        f"{title}:{chapter_digest(grouped[title], model)}" for title in titles
    )
    payload += (
        f"||{PROMPT_VERSION}|{model}|{','.join(types)}|{difficulty}|"
        f"{requirements.strip()}|{count}|{int(VERIFY)}|{kp_fingerprint}"
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()


def _llm(config: Configuration, max_tokens: int) -> ChatOpenAI:
    return ChatOpenAI(
        model=config.llm_model_id,
        api_key=config.llm_api_key,
        base_url=config.llm_base_url,
        temperature=0.4,
        timeout=240,
        max_retries=1,
        max_tokens=max_tokens,
    )


def _content_text(response) -> str:
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") == "text":
                parts.append(part.get("text") or "")
        return "".join(parts)
    return ""


async def _request_questions(
    config: Configuration,
    messages: list,
    usage: UsageTracker | None = None,
    *,
    max_tokens: int,
) -> list[dict]:
    """One generation call plus one retry when the JSON is unusable."""
    response = await invoke_llm(
        _llm(config, max_tokens=max_tokens),
        messages,
        agent_name="Quiz",
        model=config.llm_model_id,
    )
    if usage is not None:
        usage.add(response)
    raw = _content_text(response)
    try:
        return quality.parse_question_list(raw)
    except ValueError as exc:
        logger.warning("Quiz output was not valid JSON (%s); retrying", exc)
    retry = await invoke_llm(
        _llm(config, max_tokens=max_tokens),
        [
            *messages,
            AIMessage(content=raw[:3000]),
            HumanMessage(content=JSON_RETRY_PROMPT),
        ],
        agent_name="Quiz",
        model=config.llm_model_id,
    )
    if usage is not None:
        usage.add(retry)
    return quality.parse_question_list(_content_text(retry))


def _prompt(
    source: str,
    chapter: str,
    excerpt: str,
    count: int,
    types: list[str],
    difficulty: str,
    requirements: str,
    summary: dict,
    avoid: list[str],
    inventory: list[dict] | None = None,
) -> str:
    return QUIZ_USER_PROMPT.format(
        source=source,
        chapter=chapter,
        summary=_summary_block(summary),
        knowledge_points=_knowledge_point_block(inventory),
        excerpt=excerpt,
        count=count,
        types="、".join(TYPE_NAMES[t] for t in types),
        difficulty=DIFFICULTY_TEXT.get(difficulty, DIFFICULTY_TEXT["mixed"]),
        requirements=_requirements_block(requirements),
        avoid=_avoid_block(avoid),
    )


async def _generate_for_chapter(
    config: Configuration,
    *,
    source: str,
    chapter: str,
    excerpt: str,
    count: int,
    types: list[str],
    difficulty: str,
    requirements: str,
    summary: dict,
    avoid: list[str],
    inventory: list[dict] | None = None,
    usage: UsageTracker | None = None,
) -> list[dict]:
    messages = [
        SystemMessage(content=QUIZ_SYSTEM_PROMPT),
        HumanMessage(
            content=_prompt(
                source, chapter, excerpt, count, types, difficulty,
                requirements, summary, avoid, inventory,
            )
        ),
    ]
    return await _request_questions(
        config, messages, usage, max_tokens=_generation_max_tokens(count)
    )


# ── Validation / verification ──────────────────────────────────────────

def _accept(
    chapter: str,
    raws: list[dict],
    chunks: list[dict],
    chapter_text_norm: str,
    stems: list[str],
    kp_counts: dict[str, int],
    allowed_kps: dict[str, dict] | None = None,
) -> list[dict]:
    accepted: list[dict] = []
    for raw in raws:
        question = quality.validate_question(
            raw,
            chunks,
            chapter_title=chapter,
            chapter_text_norm=chapter_text_norm,
            allowed_kps=allowed_kps,
        )
        if question is None:
            continue
        if quality.near_duplicate(question["stem"], stems):
            continue
        # In inventory mode the concept id is the stable key; two paraphrases
        # of the same KP must share one cap.  Without an inventory, keep the
        # old free-text key so behaviour is unchanged.
        key = question.get("knowledge_point_id") or quality.normalize_key(
            question.get("knowledge_point") or ""
        )
        if key and kp_counts.get(key, 0) >= MAX_PER_KNOWLEDGE_POINT:
            continue
        accepted.append(question)
        stems.append(question["stem"])
        if key:
            kp_counts[key] = kp_counts.get(key, 0) + 1
    return accepted


def _verify_items(questions: list[dict]) -> str:
    lines: list[str] = []
    for i, question in enumerate(questions, start=1):
        lines.append(f"{i}. {question['stem']}")
        for j, option in enumerate(question["options"]):
            lines.append(f"   {j}. {option}")
    return "\n".join(lines)


def _verify_result() -> dict:
    return {"check": "skipped", "detail": {}}


async def _verify(
    config: Configuration,
    excerpt: str,
    questions: list[dict],
    usage: UsageTracker | None = None,
) -> list[dict]:
    """Independent re-answer pass.

    Returns one ``{"check", "detail"}`` per question, where ``check`` is
    ``ok`` / ``suspect`` / ``skipped`` and ``detail`` carries the verifier's
    own choice, its confidence and the source sentence it relied on.  That
    makes a "待确认" badge explainable instead of a bare warning.
    """
    results = [_verify_result() for _ in questions]
    if not questions:
        return results
    messages = [
        SystemMessage(content=VERIFY_SYSTEM_PROMPT),
        HumanMessage(
            content=VERIFY_PROMPT.format(
                excerpt=excerpt, items=_verify_items(questions)
            )
        ),
    ]
    try:
        response = await invoke_llm(
            _llm(config, max_tokens=_verify_max_tokens(len(questions))),
            messages,
            agent_name="Quiz",
            model=config.llm_model_id,
        )
        if usage is not None:
            usage.add(response, verify=True)
        data = quality.parse_json_object(_content_text(response))
    except asyncio.CancelledError:
        raise
    except BudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001 - verification is best-effort
        logger.warning("Quiz verification failed: %s", exc)
        return results

    answers = data.get("answers")
    if not isinstance(answers, list):
        return results
    by_number: dict[int, dict] = {}
    for item in answers:
        if not isinstance(item, dict):
            continue
        try:
            number = int(item.get("n"))
        except (TypeError, ValueError):
            continue
        by_number[number] = item

    for i, question in enumerate(questions, start=1):
        item = by_number.get(i)
        if item is None:
            continue
        got = quality.option_indices(item.get("answer"), len(question["options"]))
        results[i - 1] = {
            "check": "ok" if set(got) == set(question["answer"]) else "suspect",
            "detail": {
                "answer": got,
                "confident": bool(item.get("confident")),
                "basis": str(item.get("basis") or "").strip()[:120],
            },
        }
    return results


def _trim(
    assembled: dict[str, list[dict]], titles: list[str], count: int
) -> None:
    total = sum(len(assembled[t]) for t in titles)
    while total > count:
        candidates = [t for t in titles if len(assembled[t]) > 1]
        if not candidates:
            break
        title = max(candidates, key=lambda t: len(assembled[t]))
        assembled[title].pop()
        total -= 1


def _coverage(
    inventory: dict[str, list[dict]],
    targets: dict[str, list[dict]],
    questions: list[dict],
) -> dict:
    """Coverage of the final set against both targets and the full pool.

    ``knowledge_points_total`` is the number of *targets* this run aimed at;
    ``chapter_knowledge_points_total`` is the full mapped pool, which can be
    much larger.  Mixing the two would make a 10-question quiz on a
    142-concept chapter look like a failure.
    """
    if not any(targets.values()):
        return {}
    by_chapter: dict[str, dict] = {}
    target_total = covered_count = chapter_total = 0
    for title, kps in targets.items():
        if not kps:
            continue
        ids = {kp["concept_id"] for kp in kps}
        covered = set()
        for q in questions:
            if (q.get("source") or {}).get("chapter") != title:
                continue
            for concept_id in q.get("knowledge_point_ids") or []:
                if concept_id in ids:
                    covered.add(concept_id)
        missing = [
            kp["name"] for kp in kps if kp["concept_id"] not in covered
        ]
        full_count = len(inventory.get(title) or [])
        target_total += len(ids)
        covered_count += len(covered)
        chapter_total += full_count
        by_chapter[title] = {
            "total": len(ids),
            "chapter_total": full_count,
            "covered": len(covered),
            "missing": missing[:20],
        }
    return {
        "knowledge_points_total": target_total,
        "knowledge_points_covered": covered_count,
        "chapter_knowledge_points_total": chapter_total,
        "by_chapter": by_chapter,
    }


def _finalize(
    assembled: dict[str, list[dict]], titles: list[str]
) -> list[dict]:
    ordered: list[dict] = []
    for title in titles:
        ordered.extend(assembled[title])
    for i, question in enumerate(ordered, start=1):
        question["id"] = f"q{i:02d}"
    return ordered


def _cached_event(record: dict) -> dict:
    return {"type": "complete", "quiz": record}


# ── Public streams ─────────────────────────────────────────────────────

async def stream_quiz(
    source: str,
    *,
    vs,
    config: Configuration,
    kg=None,
    chapters: list[str] | None = None,
    count: int = 10,
    types: list[str] | None = None,
    difficulty: str = "mixed",
    requirements: str = "",
    title: str = "",
    quiz_id: str | None = None,
    force: bool = False,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    """Generate a quiz for ``source`` and stream progress/questions/complete.

    ``owner_id`` scopes every vector-store/knowledge read as well as the quiz
    records; ``include_legacy`` additionally allows pre-isolation quizzes
    (admin reads).
    """
    usage = UsageTracker()
    scope = tenant_key(owner_id)
    # Wall-clock starts with the request, so it includes digest work and
    # prompt building rather than only the model calls.
    requirements = (requirements or "").strip()
    count = max(1, min(int(count or 10), MAX_COUNT))
    run_budget = _run_token_budget(count)
    degraded: list[str] = []
    types = _normalize_types(types)
    difficulty = _normalize_difficulty(difficulty)

    grouped = vs.get_chunks_by_chapter(source, owner_id=scope) if vs else {}
    if not grouped:
        yield {"type": "error", "msg": "这个文档还没有导入知识库，先处理完再来出题"}
        return
    titles = _selected_titles(vs, source, grouped, chapters, owner_id=scope)
    if not titles:
        yield {"type": "error", "msg": "所选章节没有匹配到可用的内容，请重新选择"}
        return

    # Knowledge-point inventory comes from the persisted concept/chapter
    # mapping.  A missing graph or an unmapped (old) import degrades to the
    # previous free-text behaviour instead of failing generation.
    inventory: dict[str, list[dict]] = {}
    if kg is not None:
        try:
            rows = ensure_doc_concept_chapters(kg, vs, source, owner_id=scope)
            inventory = _inventory_by_chapter(rows, titles)
            _attach_degrees(kg, inventory)
        except Exception as exc:  # noqa: BLE001 - mapping is an enhancement
            logger.warning("Quiz KP inventory unavailable for %s: %s", source, exc)

    model = getattr(config, "llm_model_id", "") or ""
    digest = _digest(
        titles,
        grouped,
        model,
        types=types,
        difficulty=difficulty,
        requirements=requirements,
        count=count,
        kp_fingerprint=_kp_fingerprint(inventory),
    )

    existing = (
        store.get(quiz_id, owner_id=owner_id, include_legacy=include_legacy)
        if quiz_id
        else None
    )
    if quiz_id and existing is None:
        yield {"type": "error", "msg": "这套题已经不存在了，请刷新后重试"}
        return
    if not force:
        if existing is not None and existing.get("digest") == digest:
            yield {"type": "progress", "stage": "cached", "text": "内容没有变化，沿用上次的结果"}
            yield _cached_event(existing)
            return
        if existing is None:
            duplicate = store.find(
                source,
                digest,
                owner_id=owner_id,
                include_legacy=include_legacy,
            )
            if duplicate:
                yield {"type": "progress", "stage": "cached", "text": "已经有一套相同要求的题了，直接打开它"}
                yield _cached_event(duplicate)
                return

    allocation = _allocation(titles, grouped, count)
    targets = {
        title: _select_targets(inventory.get(title) or [], allocation[i])
        for i, title in enumerate(titles)
    }
    planned = sum(allocation)
    yield {
        "type": "progress",
        "stage": "planning",
        "text": f"正在规划：{len(titles)} 章，计划 {planned} 题...",
        "done": 0,
        "total": len(titles),
    }

    summaries = get_summary_map(source, owner_id=scope)
    excerpts = {t: _chapter_excerpt(grouped[t]) for t in titles}
    norms = {
        t: normalize_cjk("\n".join(c.get("text") or "" for c in grouped[t]))
        for t in titles
    }
    lock = asyncio.Semaphore(max(1, MAP_CONCURRENCY))
    stems: list[str] = []
    kp_counts: dict[str, int] = {}
    assembled: dict[str, list[dict]] = {t: [] for t in titles}
    failures: list[str] = []

    async def generate_one(chapter: str) -> tuple[str, list[dict], str]:
        async with lock:
            try:
                raws = await _generate_for_chapter(
                    config,
                    source=source,
                    chapter=chapter,
                    excerpt=excerpts[chapter],
                    count=max(1, allocation[titles.index(chapter)]),
                    types=types,
                    difficulty=difficulty,
                    requirements=requirements,
                    summary=summaries.get(chapter) or {},
                    avoid=list(stems),
                    inventory=inventory.get(chapter) or None,
                    usage=usage,
                )
                return chapter, raws, ""
            except asyncio.CancelledError:
                raise
            except BudgetExceeded as exc:
                logger.warning("Quiz generation budget exhausted for %s/%s: %s", source, chapter, exc)
                return chapter, [], "__budget__"
            except Exception as exc:  # noqa: BLE001 - one chapter is not fatal
                logger.warning("Quiz generation failed for %s/%s: %s", source, chapter, exc)
                return chapter, [], str(exc)

    tasks = [asyncio.create_task(generate_one(t)) for t in titles]
    try:
        for done, future in enumerate(asyncio.as_completed(tasks), start=1):
            chapter, raws, error = await future
            if error == "__budget__":
                degraded.append("章节生成")
            elif error:
                failures.append(chapter)
            chapter_kps = targets.get(chapter) or []
            allowed_kps = {kp["concept_id"]: kp for kp in chapter_kps}
            accepted = _accept(
                chapter, raws, grouped[chapter], norms[chapter], stems,
                kp_counts, allowed_kps or None,
            )

            # One bounded top-up when a chapter produced nothing usable.
            if not accepted and not error:
                if _budget_exceeded(usage, run_budget):
                    degraded.append("补题")
                else:
                    try:
                        raws = await _generate_for_chapter(
                            config,
                            source=source,
                            chapter=chapter,
                            excerpt=excerpts[chapter],
                            count=2,
                            types=types,
                            difficulty=difficulty,
                            requirements=requirements,
                            summary=summaries.get(chapter) or {},
                            avoid=list(stems),
                            inventory=chapter_kps or None,
                            usage=usage,
                        )
                    except asyncio.CancelledError:
                        raise
                    except BudgetExceeded:
                        degraded.append("补题")
                        raws = []
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Quiz top-up failed for %s/%s: %s", source, chapter, exc)
                        raws = []
                    accepted = _accept(
                        chapter, raws, grouped[chapter], norms[chapter], stems,
                        kp_counts, allowed_kps or None,
                    )

            # Coverage audit + one bounded gap-fill call.  Only ask when the
            # chapter is still short of its allocation, so the global count
            # budget is respected.
            covered_ids = {
                q.get("knowledge_point_id") for q in accepted
                if q.get("knowledge_point_id")
            }
            missing = [kp for kp in chapter_kps if kp["concept_id"] not in covered_ids]
            chapter_alloc = allocation[titles.index(chapter)]
            if missing and not error and len(accepted) < chapter_alloc:
                if _budget_exceeded(usage, run_budget):
                    degraded.append("补题")
                else:
                    gap_count = min(
                        len(missing),
                        chapter_alloc - len(accepted),
                        max(1, GAP_FILL_MAX),
                    )
                    try:
                        raw_gap = await _generate_for_chapter(
                            config,
                            source=source,
                            chapter=chapter,
                            excerpt=excerpts[chapter],
                            count=gap_count,
                            types=types,
                            difficulty=difficulty,
                            requirements=requirements,
                            summary=summaries.get(chapter) or {},
                            avoid=list(stems),
                            # Focus only on the uncovered points for this call.
                            inventory=missing,
                            usage=usage,
                        )
                    except asyncio.CancelledError:
                        raise
                    except BudgetExceeded:
                        degraded.append("补题")
                        raw_gap = []
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Quiz gap-fill failed for %s/%s: %s", source, chapter, exc)
                        raw_gap = []
                    accepted.extend(_accept(
                        chapter, raw_gap, grouped[chapter], norms[chapter], stems,
                        kp_counts, allowed_kps or None,
                    ))

            objective = [
                q for q in accepted if q["type"] in ("single", "multi", "judge")
            ]
            if VERIFY and objective:
                if _budget_exceeded(usage, run_budget):
                    degraded.append("复核")
                else:
                    try:
                        results = await _verify(
                            config, excerpts[chapter], objective, usage
                        )
                    except BudgetExceeded:
                        degraded.append("复核")
                        results = [_verify_result() for _ in objective]
                    for question, result in zip(objective, results):
                        question["check"] = result["check"]
                        question["check_detail"] = result["detail"]

            for i, question in enumerate(accepted):
                question["id"] = f"t{done}_{i}"
                yield {"type": "question", "question": question}
            assembled[chapter] = accepted
            yield {
                "type": "progress",
                "stage": "generating",
                "text": (
                    f"正在出题：{done}/{len(titles)} 章 · "
                    f"已出 {sum(len(v) for v in assembled.values())} 题 · "
                    f"{_fmt_tokens(usage.total_tokens)} tokens"
                ),
                "done": done,
                "total": len(titles),
            }
    except asyncio.CancelledError:
        for task in tasks:
            task.cancel()
        raise

    if failures:
        yield {
            "type": "progress",
            "stage": "generating",
            "text": f"有 {len(failures)} 章出题失败，已跳过：{'、'.join(failures[:3])}",
        }

    _trim(assembled, titles, count)
    questions = _finalize(assembled, titles)
    coverage = _coverage(inventory, targets, questions)
    if not questions:
        yield {"type": "error", "msg": "没有生成可用题目，请检查模型配置或换个章节后重试"}
        return

    degraded_reasons = sorted(set(degraded))
    if degraded_reasons:
        yield {
            "type": "progress",
            "stage": "budget",
            "text": (
                f"本次生成已达到 token 预算（{_fmt_tokens(run_budget)}），"
                f"已跳过：{'、'.join(degraded_reasons)}；返回已生成的 {len(questions)} 题"
            ),
        }

    if len(questions) < count:
        yield {
            "type": "progress",
            "stage": "generating",
            "text": f"实际生成 {len(questions)} 题（目标 {count} 题），部分题目未通过校验",
        }

    final_title = (title or "").strip()
    usage_snapshot = usage.snapshot()
    usage_snapshot["budget_tokens"] = run_budget
    if degraded_reasons:
        usage_snapshot["degraded"] = degraded_reasons
    if quiz_id:
        final_title = final_title or existing.get("title") or store.default_title(source)
        record = store.update(
            quiz_id,
            owner_id=owner_id,
            include_legacy=include_legacy,
            questions=questions,
            title=final_title,
            requirements=requirements,
            chapters=titles,
            types=types,
            difficulty=difficulty,
            count=count,
            digest=digest,
            model=model,
            prompt_version=PROMPT_VERSION,
            usage=usage_snapshot,
            coverage=coverage,
        )
        if record is None:
            yield {"type": "error", "msg": "这套题已经不存在了"}
            return
    else:
        record = store.create(
            source,
            questions,
            title=final_title or store.default_title(source),
            requirements=requirements,
            chapters=titles,
            types=types,
            difficulty=difficulty,
            count=count,
            digest=digest,
            model=model,
            prompt_version=PROMPT_VERSION,
            usage=usage_snapshot,
            coverage=coverage,
            owner_id=owner_id,
        )
    yield {"type": "complete", "quiz": record}


async def stream_replace_question(
    quiz_id: str,
    question_id: str,
    *,
    vs,
    config: Configuration,
    kg=None,
    owner_id: str = "",
    include_legacy: bool = False,
) -> AsyncIterator[dict]:
    """Replace one question with a freshly generated peer from the same chapter."""
    scope = tenant_key(owner_id)
    quiz = store.get(
        quiz_id, owner_id=owner_id, include_legacy=include_legacy
    )
    if quiz is None:
        yield {"type": "error", "msg": "这套题已经不存在了"}
        return
    questions = quiz.get("questions") or []
    index = next(
        (i for i, q in enumerate(questions) if q.get("id") == question_id),
        None,
    )
    if index is None:
        yield {"type": "error", "msg": "这道题已经不存在了，请刷新后重试"}
        return
    old = questions[index]

    source = quiz.get("source") or ""
    grouped = (
        vs.get_chunks_by_chapter(source, owner_id=scope)
        if (vs and source)
        else {}
    )
    chapter = (old.get("source") or {}).get("chapter") or ""
    if chapter not in grouped:
        chapter = next((t for t in quiz.get("chapters") or [] if t in grouped), "")
    if not chapter:
        yield {"type": "error", "msg": "原文已经变化，无法换题，请重新生成整套题"}
        return

    yield {"type": "progress", "stage": "replacing", "text": "正在换一题..."}
    usage = UsageTracker()
    run_budget = _run_token_budget(2)
    degraded = False
    excerpt = _chapter_excerpt(grouped[chapter])
    inventory: list[dict] = []
    if kg is not None:
        try:
            rows = ensure_doc_concept_chapters(kg, vs, source, owner_id=scope)
            pool = _inventory_by_chapter(rows, [chapter]).get(chapter) or []
            _attach_degrees(kg, {chapter: pool})
            inventory = _select_targets(pool, 2)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Quiz KP inventory unavailable for %s: %s", source, exc)
    allowed_kps = {kp["concept_id"]: kp for kp in inventory}
    stems = [q.get("stem") or "" for q in questions if q.get("id") != question_id]
    kp_counts: dict[str, int] = {}
    for q in questions:
        if q.get("id") == question_id:
            continue
        key = q.get("knowledge_point_id") or quality.normalize_key(
            q.get("knowledge_point") or ""
        )
        if key:
            kp_counts[key] = kp_counts.get(key, 0) + 1

    try:
        raws = await _generate_for_chapter(
            config,
            source=source,
            chapter=chapter,
            excerpt=excerpt,
            count=2,
            types=quiz.get("types") or DEFAULT_TYPES,
            difficulty=quiz.get("difficulty") or "mixed",
            requirements=quiz.get("requirements") or "",
            summary=(
                get_summary_map(source, owner_id=scope).get(chapter) or {}
            ),
            avoid=stems,
            inventory=inventory or None,
            usage=usage,
        )
    except asyncio.CancelledError:
        raise
    except BudgetExceeded:
        yield {"type": "error", "msg": "本次生成已达到 token 预算，请稍后再试"}
        return
    except Exception as exc:  # noqa: BLE001
        logger.warning("Quiz replacement failed for %s/%s: %s", quiz_id, question_id, exc)
        yield {"type": "error", "msg": f"换题失败：{exc}"}
        return

    accepted = _accept(
        chapter,
        raws,
        grouped[chapter],
        normalize_cjk("\n".join(c.get("text") or "" for c in grouped[chapter])),
        stems,
        kp_counts,
        allowed_kps or None,
    )
    if not accepted:
        yield {"type": "error", "msg": "没有找到合适的替换题目，请再试一次"}
        return
    replacement = accepted[0]
    replacement["id"] = question_id
    if VERIFY and replacement["type"] in ("single", "multi", "judge"):
        if _budget_exceeded(usage, run_budget):
            degraded = True
            replacement["check"] = "skipped"
            replacement["check_detail"] = {}
        else:
            try:
                result = (await _verify(config, excerpt, [replacement], usage))[0]
            except BudgetExceeded:
                degraded = True
                result = _verify_result()
            replacement["check"] = result["check"]
            replacement["check_detail"] = result["detail"]

    questions[index] = replacement
    usage_snapshot = usage.snapshot()
    usage_snapshot["budget_tokens"] = run_budget
    if degraded:
        usage_snapshot["degraded"] = ["复核"]
    record = store.update(
        quiz_id,
        owner_id=owner_id,
        include_legacy=include_legacy,
        questions=questions,
        last_usage=usage_snapshot,
    )
    if record is None:
        yield {"type": "error", "msg": "这套题已经不存在了"}
        return
    yield {"type": "question", "question": replacement, "replacement": True}
    yield {"type": "complete", "quiz": record, "usage": usage_snapshot}
