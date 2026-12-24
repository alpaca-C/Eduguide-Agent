"""Document-note generation plumbing that does not need a real model."""

from __future__ import annotations

import pytest

from src.config import Configuration
from src.llm_usage import UsageTracker
from src.notes import document as doc_notes
from src.notes import store


@pytest.fixture(autouse=True)
def isolated_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "NOTES_DIR", tmp_path)
    yield tmp_path


class _FakeVS:
    def __init__(self, grouped):
        self._grouped = grouped

    def get_chunks_by_chapter(self, filename, owner_id=""):
        return self._grouped

    def get_document_outline(self, filename, owner_id=""):
        return list(self._grouped)


STREAM_USAGE = {"input_tokens": 50, "output_tokens": 20, "total_tokens": 70}


class _FakeStreamLLM:
    def __init__(self, pieces):
        self.pieces = pieces
        self.messages = None

    async def astream(self, messages):
        self.messages = messages
        for piece in self.pieces:
            yield type("_Chunk", (), {"content": piece, "usage_metadata": None})()
        # stream_usage=True makes the provider append a usage-only chunk.
        yield type("_Chunk", (), {"content": "", "usage_metadata": STREAM_USAGE})()


def _config():
    return Configuration(llm_model_id="test-model", llm_api_key="test")


def test_digest_changes_with_requirements():
    chunks = {"第1章": [{"chunk_id": "a_Ch1_0", "text": "正文"}]}

    base = doc_notes._digest(["第1章"], chunks, "m")
    with_req = doc_notes._digest(["第1章"], chunks, "m", "只看考点")

    assert base != with_req
    assert with_req == doc_notes._digest(["第1章"], chunks, "m", " 只看考点 ")


def test_digest_changes_with_target_chars():
    chunks = {"第1章": [{"chunk_id": "a_Ch1_0", "text": "正文"}]}

    assert doc_notes._digest(["第1章"], chunks, "m") != doc_notes._digest(
        ["第1章"], chunks, "m", "", 3000
    )


def test_selected_titles_keep_reading_order_and_report_no_match():
    grouped = {
        "第1章": [{"chunk_id": "a_0", "text": "x"}],
        "第2章": [{"chunk_id": "a_1", "text": "x"}],
        "第3章": [{"chunk_id": "a_2", "text": "x"}],
    }
    vs = _FakeVS(grouped)

    assert doc_notes._selected_titles(vs, "d", grouped, None) == ["第1章", "第2章", "第3章"]
    assert doc_notes._selected_titles(vs, "d", grouped, []) == ["第1章", "第2章", "第3章"]
    assert doc_notes._selected_titles(vs, "d", grouped, ["第3章", "第1章"]) == ["第1章", "第3章"]
    assert doc_notes._selected_titles(vs, "d", grouped, ["不存在"]) == []


def test_reduce_token_cap_follows_target():
    assert doc_notes._reduce_max_tokens(0) == doc_notes.REDUCE_MAX_TOKENS
    assert doc_notes._reduce_max_tokens(600) == doc_notes.REDUCE_MAX_TOKENS
    assert doc_notes._reduce_max_tokens(30000) == doc_notes.OUTPUT_TOKEN_CAP


def test_title_prefers_first_heading():
    assert doc_notes._title_from_markdown("# NLP 复习提纲\n正文", "备用") == "NLP 复习提纲"
    assert doc_notes._title_from_markdown("没有标题", "备用") == "备用"


def test_stream_meter_counts_one_call_even_with_many_usage_chunks():
    usage = UsageTracker()
    meter = doc_notes._StreamMeter()
    for total in (10, 20, 30):
        meter.feed(type("_C", (), {"usage_metadata": {"total_tokens": total}})())
    meter.commit(usage)

    assert usage.calls == 1
    assert usage.total_tokens == 30


def test_requirements_block_is_optional():
    assert doc_notes._requirements_block("  ") == ""
    assert "只看考点" in doc_notes._requirements_block("只看考点")


class _FakeLLMFactory:
    """Returns a different fake LLM per call (reduce, then compression)."""

    def __init__(self, streams):
        self.streams = list(streams)
        self.calls = 0

    def __call__(self, *args, **kwargs):
        pieces = self.streams[min(self.calls, len(self.streams) - 1)]
        self.calls += 1
        return _FakeStreamLLM(pieces)


class _FakeSummarizer:
    def __init__(self, *args, **kwargs):
        pass

    async def summarize(self, doc_filename, chapter_title, chunks, **kwargs):
        return {
            "doc_filename": doc_filename,
            "chapter_title": chapter_title,
            "overview": f"{chapter_title} 的概述",
            "key_points": ["要点"],
            "keywords": ["关键词"],
        }


def _fake_models(monkeypatch, pieces):
    monkeypatch.setattr(doc_notes, "ChapterSummarizer", _FakeSummarizer)
    fake = _FakeStreamLLM(pieces)
    monkeypatch.setattr(doc_notes, "_llm", lambda *a, **k: fake)
    return fake


async def test_generate_creates_a_new_note(monkeypatch):
    source = "nlp.docx"
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    _fake_models(monkeypatch, ["# 生成的标题\n", "正文内容"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            source, vs=_FakeVS(grouped), config=_config(), requirements="只要考点"
        )
    ]

    assert events[-1]["type"] == "complete"
    meta = events[-1]["meta"]
    assert meta["source"] == source
    assert meta["title"] == "生成的标题"
    assert meta["requirements"] == "只要考点"
    assert store.get(meta["id"])["notes"] == "# 生成的标题\n正文内容"


async def test_generate_records_stream_usage_and_time(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    _fake_models(monkeypatch, ["# 生成的标题\n正文"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config()
        )
    ]

    usage = events[-1]["meta"]["usage"]
    assert usage["calls"] == 1
    assert usage["total_tokens"] == 70
    assert usage["input_tokens"] == 50
    assert usage["elapsed_ms"] >= 0


async def test_summarize_usage_is_included(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}

    class _UsageSummarizer(_FakeSummarizer):
        async def summarize(self, doc_filename, chapter_title, chunks, usage=None, **kwargs):
            assert usage is not None
            usage.add(type("_R", (), {"usage_metadata": {"input_tokens": 100, "output_tokens": 40}}))
            return {"overview": "概述", "key_points": ["要点"], "keywords": ["关键词"]}

    monkeypatch.setattr(doc_notes, "ChapterSummarizer", _UsageSummarizer)
    fake = _FakeStreamLLM(["# 笔记"])
    monkeypatch.setattr(doc_notes, "_llm", lambda *a, **k: fake)

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config()
        )
    ]

    usage = events[-1]["meta"]["usage"]
    assert usage["calls"] == 2
    assert usage["total_tokens"] == 210


async def test_generate_uses_only_selected_chapters(monkeypatch):
    grouped = {
        "第1章": [{"chunk_id": "nlp_Ch1_0", "text": "第一章正文"}],
        "第2章": [{"chunk_id": "nlp_Ch2_0", "text": "第二章正文"}],
        "第3章": [{"chunk_id": "nlp_Ch3_0", "text": "第三章正文"}],
    }
    fake = _fake_models(monkeypatch, ["# 只有第二章"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config(), chapters=["第2章"]
        )
    ]

    meta = events[-1]["meta"]
    assert meta["chapters"] == 1
    assert meta["chapter_titles"] == ["第2章"]
    prompt = fake.messages[-1].content
    assert "## 第2章" in prompt
    assert "第1章" not in prompt


async def test_target_chars_reaches_prompt_and_note(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    fake = _fake_models(monkeypatch, ["# 短笔记"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config(), target_chars=1200
        )
    ]

    assert events[-1]["meta"]["target_chars"] == 1200
    assert "1200 字" in fake.messages[-1].content


async def test_overlong_draft_is_compressed_to_target(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    monkeypatch.setattr(doc_notes, "ChapterSummarizer", _FakeSummarizer)
    factory = _FakeLLMFactory([["长" * 300], ["短笔记"]])
    monkeypatch.setattr(doc_notes, "_llm", factory)

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config(), target_chars=100
        )
    ]

    assert "reset" in [e["type"] for e in events]
    assert events[-1]["notes"] == "短笔记"
    assert factory.calls == 2


async def test_note_within_target_is_not_compressed(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    monkeypatch.setattr(doc_notes, "ChapterSummarizer", _FakeSummarizer)
    factory = _FakeLLMFactory([["短笔记"]])
    monkeypatch.setattr(doc_notes, "_llm", factory)

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config(), target_chars=100
        )
    ]

    assert "reset" not in [e["type"] for e in events]
    assert events[-1]["notes"] == "短笔记"
    assert factory.calls == 1


async def test_unknown_chapter_selection_is_an_error(monkeypatch):
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    _fake_models(monkeypatch, ["# 不会走到这里"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            "nlp.docx", vs=_FakeVS(grouped), config=_config(), chapters=["不存在"]
        )
    ]

    assert events[0]["type"] == "error"


async def test_regenerate_updates_the_same_note(monkeypatch):
    source = "nlp.docx"
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    note = store.create(source, "# 旧", title="旧标题", requirements="旧要求")
    _fake_models(monkeypatch, ["# 新正文"])

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            source,
            vs=_FakeVS(grouped),
            config=_config(),
            requirements="新要求",
            note_id=note["id"],
            force=True,
        )
    ]

    assert events[-1]["type"] == "complete"
    saved = store.get(note["id"])
    assert saved["notes"] == "# 新正文"
    assert saved["requirements"] == "新要求"
    assert saved["title"] == "旧标题"
    assert len(store.list_notes(source)) == 1


async def test_identical_note_is_reused_instead_of_duplicated():
    source = "nlp.docx"
    grouped = {"第1章": [{"chunk_id": "nlp_Ch1_0", "text": "正文"}]}
    vs = _FakeVS(grouped)
    digest = doc_notes._digest(["第1章"], grouped, "test-model", "只看考点")
    existing = store.create(source, "# 已有一份", requirements="只看考点", digest=digest)

    events = [
        event
        async for event in doc_notes.stream_document_notes(
            source, vs=vs, config=_config(), requirements="只看考点"
        )
    ]

    assert events[0]["stage"] == "cached"
    assert events[-1]["type"] == "complete"
    assert events[-1]["meta"]["id"] == existing["id"]
    assert len(store.list_notes(source)) == 1


async def test_refine_rewrites_existing_note(monkeypatch):
    note = store.create(
        "nlp.docx",
        "# 旧笔记\n原有内容",
        title="NLP 笔记",
        requirements="详细一些",
    )
    fake = _FakeStreamLLM(["# 新笔记\n", "压缩后的内容"])
    monkeypatch.setattr(doc_notes, "_llm", lambda *a, **k: fake)

    events = [
        event
        async for event in doc_notes.stream_note_refine(
            note["id"], "压缩到一页", vs=None, config=_config()
        )
    ]

    assert events[0]["stage"] == "refining"
    assert "".join(e["text"] for e in events if e["type"] == "delta") == "# 新笔记\n压缩后的内容"
    saved = store.get(note["id"])
    assert saved["notes"] == "# 新笔记\n压缩后的内容"
    assert saved["title"] == "NLP 笔记"
    assert saved["requirements"] == "详细一些"
    assert saved["last_usage"]["calls"] == 1
    assert saved["last_usage"]["total_tokens"] == 70

    prompt = fake.messages[-1].content
    assert "压缩到一页" in prompt
    assert "原有内容" in prompt


async def test_refine_rejects_empty_instruction():
    note = store.create("nlp.docx", "# 笔记")

    events = [e async for e in doc_notes.stream_note_refine(
        note["id"], "  ", vs=None, config=_config()
    )]

    assert events[0]["type"] == "error"
    assert store.get(note["id"])["notes"] == "# 笔记"


async def test_refine_missing_note_errors():
    events = [e async for e in doc_notes.stream_note_refine(
        "0123456789ab", "改一下", vs=None, config=_config()
    )]

    assert events[0]["type"] == "error"


async def test_generation_and_storage_are_owner_scoped(monkeypatch):
    source = "book.pdf"
    grouped = {"第1章": [{"chunk_id": "book_Ch1_0", "text": "正文"}]}
    _fake_models(monkeypatch, ["# 标题\n正文"])
    seen: list[str] = []

    class OwnerVS(_FakeVS):
        def get_chunks_by_chapter(self, filename, owner_id=""):
            seen.append(owner_id)
            return grouped if owner_id == "alice" else {}

    events = [
        e
        async for e in doc_notes.stream_document_notes(
            source, vs=OwnerVS(grouped), config=_config(), owner_id="alice"
        )
    ]

    assert seen == ["alice"]
    meta = events[-1]["meta"]
    assert meta["owner_id"] == "alice"
    assert store.get(meta["id"], owner_id="alice") is not None
    assert store.get(meta["id"], owner_id="bob") is None

    # Bob's view of the same filename has no chunks, so generation fails
    # instead of silently reading Alice's document.
    bob_events = [
        e
        async for e in doc_notes.stream_document_notes(
            source, vs=OwnerVS(grouped), config=_config(), owner_id="bob"
        )
    ]
    assert bob_events[0]["type"] == "error"
    assert seen[-1] == "bob"
