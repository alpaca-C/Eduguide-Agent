"""Per-chapter summaries: cache invalidation, chapter resolution, tool output."""

from __future__ import annotations

import pytest

from src.knowledge.chapter_summaries import ChapterSummaryStore, chapter_digest
from src.tools import chapter_overview as co
from src.tools import rag_search as rs

TITLES = [
    "8.1 LA 词法分析(Lexical Analysis)",
    "8.2 LA 词汇语义分析",
    "8.3 LM 语言模型(Language Model)",
]


# ── Digest / store ──────────────────────────────────────────────────────

def _chunks(*texts):
    return [
        {"chunk_id": f"doc_Ch8001_{i}", "text": t}
        for i, t in enumerate(texts)
    ]


def test_digest_is_stable_and_order_independent():
    a = _chunks("词法分析", "语言模型")
    b = list(reversed(a))

    assert chapter_digest(a, "m1") == chapter_digest(b, "m1")


def test_digest_changes_with_text_or_model():
    base = _chunks("词法分析")

    assert chapter_digest(base, "m1") != chapter_digest(_chunks("语言模型"), "m1")
    assert chapter_digest(base, "m1") != chapter_digest(base, "m2")


def test_store_roundtrip_and_delete(tmp_path):
    store = ChapterSummaryStore(tmp_path / "summaries.db")
    store.put("nlp.docx", TITLES[0], {"overview": "讲了分词。"}, "d1", "m1")
    store.put("nlp.docx", TITLES[1], {"overview": "讲了词义。"}, "d2", "m1")

    assert store.get("nlp.docx", TITLES[0])["overview"] == "讲了分词。"
    assert len(store.list_for_doc("nlp.docx")) == 2

    assert store.delete_doc("nlp.docx") == 2
    assert store.list_for_doc("nlp.docx") == []
    assert store.delete_doc("missing.docx") == 0


# ── Summarizer ──────────────────────────────────────────────────────────

class _FakeLLM:
    def __init__(self, content):
        self.content = content
        self.calls = 0

    async def ainvoke(self, messages):
        self.calls += 1
        return type("_Resp", (), {"content": self.content})()


def _summarizer(tmp_path, content):
    from src.agents.chapter_summarizer import ChapterSummarizer
    from src.config import Configuration

    s = ChapterSummarizer(
        Configuration(llm_model_id="test-model", llm_api_key="test"),
        store=ChapterSummaryStore(tmp_path / "s.db"),
    )
    s._llm = _FakeLLM(content)
    return s


async def test_summarizer_filters_unsupported_points_and_keywords(tmp_path):
    s = _summarizer(tmp_path, """```json
{"overview": "本章介绍语言模型。",
 "key_points": ["n 元语法是统计语言模型的基础", "量子计算的退相干机制"],
 "keywords": ["语言模型", "量子纠缠"]}
```""")
    chunks = [{"chunk_id": "doc_Ch8001_0",
               "text": "8.3 LM 语言模型\n本章介绍 n 元语法与神经网络语言模型。"}]

    summary = await s.summarize("nlp.docx", "8.3 LM 语言模型", chunks)

    assert summary["overview"] == "本章介绍语言模型。"
    assert summary["key_points"] == ["n 元语法是统计语言模型的基础"]
    assert summary["keywords"] == ["语言模型"]
    assert summary["cached"] is False


async def test_summarizer_uses_cache_until_chunks_change(tmp_path):
    s = _summarizer(tmp_path, '{"overview": "概述。", "key_points": [], "keywords": []}')
    chunks = [{"chunk_id": "doc_Ch8001_0", "text": "词法分析正文。"}]

    first = await s.summarize("nlp.docx", "8.1 词法分析", chunks)
    second = await s.summarize("nlp.docx", "8.1 词法分析", chunks)
    await s.summarize("nlp.docx", "8.1 词法分析",
                      [{"chunk_id": "doc_Ch8001_0", "text": "改过的正文。"}])

    assert first["cached"] is False
    assert second["cached"] is True
    assert s._llm.calls == 2  # cache hit did not call the model


def test_parse_json_ignores_trailing_prose():
    from src.agents.chapter_summarizer import _parse_json

    assert _parse_json('{"overview": "x"}\n\n希望有帮助！}') == {"overview": "x"}


async def test_summarizer_retries_malformed_json(tmp_path):
    """A truncated answer must be retried, not dropped from the notes."""
    from src.agents.chapter_summarizer import _parse_json

    with pytest.raises(ValueError):
        _parse_json('{"overview": "被截断", "key_points": ["词法分析')

    s = _summarizer(tmp_path, '{"overview": "被截断", "key_points": ["词法分析')
    retry = _FakeLLM(
        '{"overview": "本章讲词法分析。",'
        ' "key_points": ["词法分析先做分词"], "keywords": ["词法分析"]}'
    )
    s._make_llm = lambda **kwargs: retry
    chunks = [{"chunk_id": "doc_Ch8001_0", "text": "8.1 词法分析\n词法分析先做分词与词性标注。"}]

    summary = await s.summarize("nlp.docx", "8.1 词法分析", chunks)

    assert summary["overview"] == "本章讲词法分析。"
    assert summary["key_points"] == ["词法分析先做分词"]
    assert s._llm.calls == 1
    assert retry.calls == 1


# ── Query understanding ─────────────────────────────────────────────────

@pytest.mark.parametrize("query,expected", [
    ("8.3 讲了什么", [TITLES[2]]),
    ("第八章主要讲什么", TITLES),
    ("语言模型那一章讲了什么", [TITLES[2]]),
    ("词法分析这章的重点", [TITLES[0]]),
    ("这一章的重点是什么", []),
])
def test_resolve_chapters(query, expected):
    assert co.resolve_chapters(query, TITLES) == expected


@pytest.mark.parametrize("query,expected", [
    ("第八章讲了什么", True),
    ("每章概括一下", True),
    ("这本书主要讲了什么", True),
    ("8.3有哪些重点", True),
    # Book-level structure questions have no "第X章" token; they must reach
    # the chapter tool, otherwise rag_search only sees the top chapter's
    # paragraphs (see DEVLOG 2026-10-27 routing fix).
    ("NLP包含哪些大点", True),
    ("NLP有哪些大章", True),
    ("什么是自注意力机制", False),
    ("3NF和BCNF有什么区别", False),
])
def test_looks_like_chapter_question(query, expected):
    assert co.looks_like_chapter_question(query) is expected


# ── Tool ────────────────────────────────────────────────────────────────

class _FakeVS:
    def __init__(self, by_chapter):
        self._by_chapter = by_chapter

    def get_doc_names(self, owner_id=""):
        return ["nlp.docx"]

    def get_document_outline(self, name, owner_id=""):
        return list(self._by_chapter)

    def get_chunks_by_chapter(self, name, owner_id=""):
        return self._by_chapter


class _FakeSummarizer:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    async def summarize(self, doc, title, chunks, concepts=None, use_cache=True,
                        owner_id=""):
        self.calls.append(title)
        if self.fail:
            raise RuntimeError("LLM unavailable")
        return {
            "doc_filename": doc,
            "chapter_title": title,
            "overview": f"{title} 的概述。",
            "key_points": ["要点一"],
            "keywords": ["关键词"],
            "cached": False,
        }


@pytest.fixture
def fake_tool(monkeypatch):
    by_chapter = {
        t: [{"chunk_id": f"nlp_Ch8001_{i}", "text": "8.3.1 N元语法\n这是正文。"}]
        for i, t in enumerate(TITLES)
    }
    monkeypatch.setattr(co, "_vector_store", _FakeVS(by_chapter))
    monkeypatch.setattr(co, "_knowledge_graph", None)
    return by_chapter


async def test_explicit_chapter_returns_summary(fake_tool, monkeypatch):
    fake = _FakeSummarizer()
    monkeypatch.setattr(co, "_get_summarizer", lambda: fake)

    result = await co.chapter_overview("8.3 讲了什么")

    assert "概述：" in result.content
    assert TITLES[2] in result.content
    assert result.error is None
    assert fake.calls == [TITLES[2]]
    assert result.metadata["generated"] == 1


async def test_short_book_summarizes_every_chapter(fake_tool, monkeypatch):
    fake = _FakeSummarizer()
    monkeypatch.setattr(co, "_get_summarizer", lambda: fake)

    result = await co.chapter_overview("这本书主要讲了什么")

    assert len(fake.calls) == len(TITLES)
    assert result.content.count("概述：") == len(TITLES)


async def test_long_book_returns_outline_without_llm(monkeypatch):
    import src.knowledge.chapter_summaries as cs

    monkeypatch.setattr(cs, "get_summary_map", lambda doc, owner_id="": {})
    titles = [f"{i}.1 单元{i}" for i in range(1, 9)]
    monkeypatch.setattr(co, "_vector_store", _FakeVS({
        t: [{"chunk_id": f"doc_Ch{i}_0", "text": "正文"}]
        for i, t in enumerate(titles)
    }))
    monkeypatch.setattr(co, "_knowledge_graph", None)
    fake = _FakeSummarizer()
    monkeypatch.setattr(co, "_get_summarizer", lambda: fake)

    result = await co.chapter_overview("这本书主要讲了什么")

    assert "全书概览" in result.content
    assert all(t in result.content for t in titles)
    assert fake.calls == []
    assert result.metadata["chapters"][0]["mode"] == "outline"


async def test_llm_failure_falls_back_to_headings(fake_tool, monkeypatch):
    monkeypatch.setattr(co, "_get_summarizer", lambda: _FakeSummarizer(fail=True))

    result = await co.chapter_overview("8.3 讲了什么")

    assert "自动概览暂不可用" in result.content
    assert "8.3.1 N元语法" in result.content
    # Degraded output must stay usable — solver drops results with .error.
    assert result.error is None
    assert result.metadata["degraded"] is True


# ── Outline decoration in rag_search ────────────────────────────────────

def test_rag_outline_appends_cached_one_liner(monkeypatch):
    class _VS:
        def get_doc_names(self, owner_id=""):
            return ["nlp.docx"]

        def get_document_outline(self, name, owner_id=""):
            return TITLES

        def _search_dense(self, query, top_k, filter_docs=None, owner_id=""):
            return []

    import src.knowledge.chapter_summaries as cs

    monkeypatch.setattr(rs, "_vector_store", _VS())
    monkeypatch.setattr(rs, "_knowledge_graph", None)
    monkeypatch.setattr(cs, "get_summary_map", lambda doc, owner_id="": {
        TITLES[2]: {"overview": "本章介绍语言模型与 n 元语法。后续内容……"},
    })

    result = rs._candidates_to_result("NLP包含哪些大点", top_k=5, filter_docs=None, full=False)

    assert "8.3 LM 语言模型" in result.content
    assert "—— 本章介绍语言模型与 n 元语法。" in result.content
    # Chapters without a cached summary stay a plain title.
    assert "—— " not in result.content.split(TITLES[0], 1)[1].split("\n", 1)[0]
