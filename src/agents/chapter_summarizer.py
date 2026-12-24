# ChapterSummarizer — per-chapter overview for a document.
#
# Input is the chapter's own chunks (already imported into the vector store),
# so the summary is grounded in what the user actually has.  Results are
# cached in ChapterSummaryStore and invalidated by a chunk-set digest.

from __future__ import annotations

import json
import logging
import re

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from ..config import Configuration
from ..knowledge.chapter_summaries import (
    ChapterSummaryStore,
    chapter_digest,
    get_store,
)
from ..knowledge.textnorm import normalize_cjk
from ..llm_usage import UsageTracker
from ..prompts._loader import _load_sections
from .base import AgentInput, AgentOutput, BaseAgent

logger = logging.getLogger(__name__)

_sections = _load_sections("chapter_summary.md")

# Chunks of one chapter rarely exceed this; truncation is reported in the
# prompt so the model does not speculate about the missing tail.
MAX_INPUT_CHARS = 8000
MAX_HEADINGS = 20
MAX_KEY_POINTS = 10
MAX_KEYWORDS = 12
MAX_OVERVIEW_CHARS = 800

# A malformed answer is usually a truncated one (the 900-token cap lands in
# the middle of an array); asking again with a larger cap recovers most of
# them, and one retried chapter is much cheaper than losing it from the notes.
JSON_RETRY_MAX_TOKENS = 1600
JSON_RETRY_PROMPT = (
    "上面的输出不是合法 JSON。请重新输出这个 JSON 对象，字段为 "
    "overview（字符串）、key_points（字符串数组）、keywords（字符串数组），"
    "只输出 JSON，不要解释，不要代码围栏。"
)

_SECTION_HEADING_RE = re.compile(r"^\s*(\d{1,3}(?:\.\d{1,3}){1,3})\s+\S", re.MULTILINE)
_LATIN_TERM_RE = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")


def _chapter_text(chunks: list[dict]) -> tuple[str, bool]:
    """Join chunk texts in order; return (text, truncated)."""
    text = "\n\n".join((c.get("text") or "").strip() for c in chunks if c.get("text"))
    if len(text) > MAX_INPUT_CHARS:
        return text[:MAX_INPUT_CHARS], True
    return text, False


def _section_headings(text: str) -> list[str]:
    seen: list[str] = []
    for m in _SECTION_HEADING_RE.finditer(text or ""):
        line = m.group(0).strip()
        if line not in seen:
            seen.append(line)
        if len(seen) >= MAX_HEADINGS:
            break
    return seen


def _point_supported(point: str, chapter_norm: str, chapter_lower: str) -> bool:
    """Cheap grounding check: some 4-gram (or Latin term) must occur in text.

    Paraphrases usually share at least one distinctive term with the source;
    a completely invented sentence shares none and is dropped.
    """
    normalized = normalize_cjk(point)
    for i in range(max(0, len(normalized) - 3)):
        if normalized[i:i + 4] in chapter_norm:
            return True
    return any(t.lower() in chapter_lower for t in _LATIN_TERM_RE.findall(point))


def _parse_json(text: str) -> dict:
    cleaned = (text or "").strip()
    cleaned = re.sub(r"^```(?:json)?|```$", "", cleaned, flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except (TypeError, ValueError):
        # raw_decode stops at the end of the first complete object, so a
        # trailing "希望有帮助！}" cannot turn a good answer into a failure.
        start = cleaned.find("{")
        if start < 0:
            raise ValueError("no JSON object in model output") from None
        data, _ = json.JSONDecoder().raw_decode(cleaned, start)
    return data if isinstance(data, dict) else {}


class ChapterSummarizer(BaseAgent):
    """Generate (and cache) one overview per chapter."""

    def __init__(self, config: Configuration, store: ChapterSummaryStore | None = None):
        super().__init__(config)
        self._store = store or get_store()
        self._llm = self._make_llm(temperature=0.2, max_tokens=900)

    async def run(self, input: AgentInput) -> AgentOutput:
        meta = input.metadata or {}
        try:
            summary = await self.summarize(
                meta.get("doc_filename", ""),
                meta.get("chapter_title", ""),
                meta.get("chunks", []),
                concepts=meta.get("concepts"),
                use_cache=meta.get("use_cache", True),
                owner_id=meta.get("owner_id", ""),
            )
            return AgentOutput(success=True, metadata=summary)
        except Exception as e:
            logger.warning("ChapterSummarizer failed: %s", e)
            return AgentOutput(success=False, error=str(e))

    async def summarize(
        self,
        doc_filename: str,
        chapter_title: str,
        chunks: list[dict],
        concepts: list[str] | None = None,
        use_cache: bool = True,
        usage: UsageTracker | None = None,
        owner_id: str = "",
    ) -> dict:
        model = getattr(self._config, "llm_model_id", "") or ""
        digest = chapter_digest(chunks, model)

        if use_cache:
            cached = self._store.get(
                doc_filename, chapter_title, owner_id=owner_id,
            )
            if cached and cached.get("digest") == digest:
                return {**cached, "cached": True}

        text, truncated = _chapter_text(chunks)
        if not text.strip():
            raise ValueError("chapter has no text")

        result = await self._generate(
            chapter_title, text, truncated, concepts or [], usage
        )

        summary = {
            "overview": result["overview"],
            "key_points": result["key_points"],
            "keywords": result["keywords"],
            "concepts": list(concepts or [])[:12],
            "headings": _section_headings(text),
            "chunk_ids": [c.get("chunk_id", "") for c in chunks if c.get("chunk_id")],
            "truncated": truncated,
        }
        self._store.put(
            doc_filename, chapter_title, summary, digest, model,
            owner_id=owner_id,
        )

        return {
            "doc_filename": doc_filename,
            "chapter_title": chapter_title,
            **summary,
            "digest": digest,
            "model": model,
            "cached": False,
        }

    async def _complete_json(
        self, messages: list, usage: UsageTracker | None = None
    ) -> dict:
        """Ask for the chapter JSON, retrying once if the answer is unparseable.

        The retry quotes the bad output back so the model can correct itself
        instead of repeating the same truncation.
        """
        resp = await self._llm_retry(messages, llm=self._llm)
        if usage is not None:
            usage.add(resp)
        raw = resp.content if hasattr(resp, "content") else str(resp)
        try:
            return _parse_json(raw)
        except ValueError as exc:
            logger.warning("Chapter summary returned invalid JSON (%s); retrying", exc)

        retry_llm = self._make_llm(temperature=0.2, max_tokens=JSON_RETRY_MAX_TOKENS)
        resp = await self._llm_retry(
            [
                *messages,
                AIMessage(content=str(raw)[:4000]),
                HumanMessage(content=JSON_RETRY_PROMPT),
            ],
            llm=retry_llm,
        )
        if usage is not None:
            usage.add(resp)
        raw = resp.content if hasattr(resp, "content") else str(resp)
        return _parse_json(raw)

    async def _generate(self, chapter_title: str, text: str,
                        truncated: bool, concepts: list[str],
                        usage: UsageTracker | None = None) -> dict:
        headings = _section_headings(text)
        prompt = _sections["SUMMARY_PROMPT"].format(
            chapter_title=chapter_title,
            headings="\n".join(headings) if headings else "（无）",
            concept_names="、".join(concepts[:12]) if concepts else "（无）",
            chapter_text=text + ("\n\n[原文已截断]" if truncated else ""),
        )
        data = await self._complete_json(
            [
                SystemMessage(content=_sections["SYSTEM_PROMPT"]),
                HumanMessage(content=prompt),
            ],
            usage,
        )

        overview = str(data.get("overview") or "").strip()[:MAX_OVERVIEW_CHARS]
        key_points = [str(p).strip() for p in (data.get("key_points") or []) if str(p).strip()]
        keywords = [str(k).strip() for k in (data.get("keywords") or []) if str(k).strip()]

        # Grounding: keep what the chapter text can support, drop inventions.
        chapter_norm = normalize_cjk(text)
        chapter_lower = chapter_norm.lower()
        key_points = [
            p for p in key_points
            if _point_supported(p, chapter_norm, chapter_lower)
        ][:MAX_KEY_POINTS]
        grounded_keywords = [k for k in keywords if normalize_cjk(k) in chapter_norm]
        keywords = (grounded_keywords or keywords)[:MAX_KEYWORDS]

        if not overview:
            overview = "；".join(key_points[:2]) or chapter_title

        return {"overview": overview, "key_points": key_points, "keywords": keywords}
