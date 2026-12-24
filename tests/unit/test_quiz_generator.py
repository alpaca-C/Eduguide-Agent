"""Quiz generation plumbing with a fake model and a fake vector store."""

from __future__ import annotations

import json

import pytest

from src.config import Configuration
from src.llm_usage import token_counts
from src.quiz import generator as gen
from src.quiz import store

DB_TEXT = (
    "数据库系统由数据库、数据库管理系统和应用系统组成。"
    "数据库管理系统负责数据的定义、操纵和控制。"
    "关系模型用二维表表示数据。"
)
OS_TEXT = "操作系统负责管理计算机的硬件和软件资源。进程是操作系统进行资源分配的基本单位。"

GROUPED = {
    "第1章": [
        {
            "chunk_id": "nlp_Ch1_0",
            "chapter_title": "第1章",
            "text": DB_TEXT,
            "page_start": 12,
            "page_end": 14,
        }
    ],
    "第2章": [
        {
            "chunk_id": "nlp_Ch2_0",
            "chapter_title": "第2章",
            "text": OS_TEXT,
            "page_start": 30,
            "page_end": 31,
        }
    ],
}


@pytest.fixture(autouse=True)
def isolated_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "QUIZZES_DIR", tmp_path)
    monkeypatch.setattr(gen, "VERIFY", False)
    monkeypatch.setattr(gen, "get_summary_map", lambda source, owner_id="": {})
    yield tmp_path


class _FakeVS:
    def __init__(self, grouped=None):
        self._grouped = GROUPED if grouped is None else grouped

    def get_chunks_by_chapter(self, filename, owner_id=""):
        return self._grouped

    def get_document_outline(self, filename, owner_id=""):
        return list(self._grouped)

    def has_document(self, filename, owner_id=""):
        return bool(self._grouped)


class _FakeResponse:
    def __init__(self, content):
        self.content = content
        self.usage_metadata = {
            "input_tokens": 100,
            "output_tokens": 50,
            "total_tokens": 150,
        }


class _FakeLLM:
    def __init__(self, factory):
        self.factory = factory

    async def ainvoke(self, messages):
        return _FakeResponse(self.factory.response())


class _LLMFactory:
    """Serves the next scripted response; repeats the last one."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = 0
        self.messages = []
        self.kwargs = []

    def response(self):
        index = min(self.calls, len(self.responses) - 1)
        self.calls += 1
        return self.responses[index]

    def __call__(self, *args, **kwargs):
        self.kwargs.append(kwargs)
        return _FakeLLM(self)


def _config():
    return Configuration(llm_model_id="test-model", llm_api_key="test")


def _single(stem, options, answer, explanation="依据原文。", kp="知识点"):
    return {
        "type": "single",
        "difficulty": "easy",
        "stem": stem,
        "options": options,
        "answer": answer,
        "explanation": explanation,
        "knowledge_point": kp,
    }


DB_Q = _single(
    "数据库系统由哪些部分组成？",
    ["数据库、数据库管理系统和应用系统", "只有数据库", "只有应用系统", "只有操作系统"],
    [0],
    kp="数据库系统组成",
)
DB_Q2 = _single(
    "数据库管理系统负责哪些工作？",
    ["数据的定义、操纵和控制", "打印文档", "编译程序", "渲染网页"],
    [0],
    kp="数据库管理系统",
)
DB_Q3 = _single(
    "关系模型用什么表示数据？",
    ["二维表", "链表", "树", "图"],
    [0],
    kp="关系模型",
)
OS_Q = _single(
    "操作系统负责管理什么？",
    ["计算机的硬件和软件资源", "只管理内存", "只管理文件", "只管理用户"],
    [0],
    kp="操作系统职责",
)


def _json(*questions):
    return json.dumps(list(questions), ensure_ascii=False)


def _fake_llm(monkeypatch, *responses):
    factory = _LLMFactory(responses)
    monkeypatch.setattr(gen, "_llm", factory)
    return factory


async def _run(**kwargs):
    return [
        event
        async for event in gen.stream_quiz(
            kwargs.pop("source", "nlp.docx"),
            vs=kwargs.pop("vs", _FakeVS()),
            config=_config(),
            **kwargs,
        )
    ]


class TestGeneration:
    async def test_creates_a_quiz_with_one_question_per_chapter(self, monkeypatch):
        factory = _fake_llm(monkeypatch, _json(DB_Q, OS_Q))

        events = await _run(count=2)

        assert events[-1]["type"] == "complete"
        quiz = events[-1]["quiz"]
        assert quiz["source"] == "nlp.docx"
        assert quiz["chapters"] == ["第1章", "第2章"]
        assert len(quiz["questions"]) == 2
        assert [q["id"] for q in quiz["questions"]] == ["q01", "q02"]
        assert store.get(quiz["id"])["questions"][0]["source"]["pages"] == [12, 14]
        assert factory.calls == 2
        question_events = [e for e in events if e["type"] == "question"]
        assert len(question_events) == 2

    async def test_usage_tracks_calls_tokens_and_time(self, monkeypatch):
        _fake_llm(monkeypatch, _json(DB_Q, OS_Q))

        events = await _run(count=2, chapters=["第1章", "第2章"])

        usage = events[-1]["quiz"]["usage"]
        assert usage["calls"] == 2
        assert usage["verify_calls"] == 0
        assert usage["total_tokens"] == 300
        assert usage["input_tokens"] == 200
        assert usage["output_tokens"] == 100
        assert usage["elapsed_ms"] >= 0

    async def test_only_selected_chapters_are_used(self, monkeypatch):
        _fake_llm(monkeypatch, _json(DB_Q, OS_Q))

        events = await _run(count=1, chapters=["第2章"])

        quiz = events[-1]["quiz"]
        assert quiz["chapters"] == ["第2章"]
        assert len(quiz["questions"]) == 1
        assert quiz["questions"][0]["source"]["chapter"] == "第2章"

    async def test_identical_request_reuses_the_cached_quiz(self, monkeypatch):
        factory = _fake_llm(monkeypatch, _json(DB_Q, OS_Q))

        first = await _run(count=2, chapters=["第1章"])
        calls = factory.calls
        second = await _run(count=2, chapters=["第1章"])

        assert second[0]["stage"] == "cached"
        assert second[-1]["quiz"]["id"] == first[-1]["quiz"]["id"]
        assert factory.calls == calls

    async def test_duplicate_stems_are_dropped(self, monkeypatch):
        copy = dict(DB_Q)
        copy["stem"] = "数据库系统由哪些部分组成"
        _fake_llm(monkeypatch, _json(DB_Q, copy))

        events = await _run(count=2, chapters=["第1章"])

        assert len(events[-1]["quiz"]["questions"]) == 1

    async def test_over_count_is_trimmed(self, monkeypatch):
        _fake_llm(monkeypatch, _json(DB_Q, DB_Q2, DB_Q3))

        events = await _run(count=2, chapters=["第1章"])

        assert len(events[-1]["quiz"]["questions"]) == 2

    async def test_invalid_json_is_retried(self, monkeypatch):
        factory = _fake_llm(monkeypatch, "这不是 JSON", _json(DB_Q))

        events = await _run(count=1, chapters=["第1章"])

        assert factory.calls == 2
        assert len(events[-1]["quiz"]["questions"]) == 1

    async def test_error_when_nothing_is_valid(self, monkeypatch):
        factory = _fake_llm(
            monkeypatch,
            _json(_single("量子纠缠的定义是什么？", ["甲", "乙", "丙", "丁"], [0])),
        )

        events = await _run(count=1, chapters=["第1章"])

        # Two calls: the chapter and its top-up; both fail validation.
        assert factory.calls == 2
        assert events[-1]["type"] == "error"

    async def test_verify_marks_mismatches(self, monkeypatch):
        monkeypatch.setattr(gen, "VERIFY", True)

        async def fake_verify(config, excerpt, questions, usage=None):
            return [
                {
                    "check": "suspect",
                    "detail": {"answer": [1], "confident": False, "basis": "原文是另一句"},
                }
                for _ in questions
            ]

        monkeypatch.setattr(gen, "_verify", fake_verify)
        _fake_llm(monkeypatch, _json(DB_Q))

        events = await _run(count=1, chapters=["第1章"])

        question = events[-1]["quiz"]["questions"][0]
        assert question["check"] == "suspect"
        assert question["check_detail"] == {
            "answer": [1],
            "confident": False,
            "basis": "原文是另一句",
        }

    async def test_unknown_chapter_is_an_error(self, monkeypatch):
        _fake_llm(monkeypatch, _json(DB_Q))

        events = await _run(count=1, chapters=["不存在"])

        assert events[0]["type"] == "error"

    async def test_empty_store_is_an_error(self, monkeypatch):
        _fake_llm(monkeypatch, _json(DB_Q))

        events = await _run(count=1, vs=_FakeVS({}))

        assert events[0]["type"] == "error"


class TestVerify:
    QUESTION = {
        "type": "single",
        "stem": "数据库系统由哪些部分组成？",
        "options": [
            "数据库、数据库管理系统和应用系统",
            "只有数据库",
            "只有应用系统",
            "只有操作系统",
        ],
        "answer": [0],
    }

    async def test_reports_choice_confidence_and_basis(self, monkeypatch):
        _fake_llm(
            monkeypatch,
            json.dumps(
                {
                    "answers": [
                        {"n": 1, "answer": [1], "confident": False, "basis": "原文没有这句"}
                    ]
                },
                ensure_ascii=False,
            ),
        )

        results = await gen._verify(_config(), DB_TEXT, [self.QUESTION])

        assert results == [
            {
                "check": "suspect",
                "detail": {"answer": [1], "confident": False, "basis": "原文没有这句"},
            }
        ]

    async def test_agreeing_answer_is_ok(self, monkeypatch):
        _fake_llm(monkeypatch, json.dumps({"answers": [{"n": 1, "answer": [0]}]}))

        results = await gen._verify(_config(), DB_TEXT, [self.QUESTION])

        assert results[0]["check"] == "ok"
        assert results[0]["detail"] == {"answer": [0], "confident": False, "basis": ""}

    async def test_unparseable_output_is_skipped(self, monkeypatch):
        _fake_llm(monkeypatch, "这不是 JSON")

        results = await gen._verify(_config(), DB_TEXT, [self.QUESTION])

        assert results == [{"check": "skipped", "detail": {}}]


class TestReplacement:
    async def test_replaces_one_question_in_place(self, monkeypatch):
        old_questions = [
            {**DB_Q, "id": "q01", "options": DB_Q["options"], "answer": [0]},
            {**DB_Q2, "id": "q02", "options": DB_Q2["options"], "answer": [0]},
        ]
        quiz = store.create(
            "nlp.docx",
            old_questions,
            chapters=["第1章"],
            types=["single"],
            difficulty="easy",
            count=2,
        )
        new_q = _single(
            "数据库系统包含应用系统吗？",
            ["包含", "不包含", "只在旧版本包含", "无法判断"],
            [0],
            kp="数据库系统组成",
        )
        _fake_llm(monkeypatch, _json(new_q))

        events = [
            event
            async for event in gen.stream_replace_question(
                quiz["id"], "q01", vs=_FakeVS(), config=_config()
            )
        ]

        assert events[-1]["type"] == "complete"
        saved = store.get(quiz["id"])
        assert saved["questions"][0]["id"] == "q01"
        assert saved["questions"][0]["stem"] == "数据库系统包含应用系统吗？"
        assert saved["questions"][1]["id"] == "q02"
        assert saved["last_usage"]["calls"] == 1
        assert events[-1]["usage"]["total_tokens"] == 150

    async def test_missing_question_is_an_error(self, monkeypatch):
        quiz = store.create("nlp.docx", [{**DB_Q, "id": "q01"}], chapters=["第1章"])
        _fake_llm(monkeypatch, _json(DB_Q2))

        events = [
            event
            async for event in gen.stream_replace_question(
                quiz["id"], "q99", vs=_FakeVS(), config=_config()
            )
        ]

        assert events[0]["type"] == "error"


class TestHelpers:
    def test_allocation_gives_every_chapter_one(self):
        grouped = {"a": GROUPED["第1章"], "b": GROUPED["第2章"], "c": GROUPED["第1章"]}
        alloc = gen._allocation(["a", "b", "c"], grouped, 5)
        assert sum(alloc) == 5
        assert all(n >= 1 for n in alloc)

    def test_allocation_when_count_is_smaller_than_chapters(self):
        grouped = {"a": [{"text": "x" * 100}], "b": [{"text": "y" * 10}], "c": [{"text": "z" * 50}]}
        alloc = gen._allocation(["a", "b", "c"], grouped, 2)
        assert sum(alloc) == 2
        assert alloc[1] == 0

    def test_excerpt_samples_head_and_tail(self):
        text = "头" * 50 + "中" * 50 + "尾" * 50
        excerpt = gen._chapter_excerpt([{"text": text}], limit=30)
        assert excerpt.startswith("头")
        assert excerpt.endswith("尾")

    def test_normalize_types_drops_unknown_values(self):
        assert gen._normalize_types(["single", "bad", "JUDGE"]) == ["single", "judge"]
        assert gen._normalize_types([]) == gen.DEFAULT_TYPES

    def test_tokens_reads_openai_style_metadata(self):
        response = type(
            "_R",
            (),
            {"response_metadata": {"token_usage": {"prompt_tokens": 12, "completion_tokens": 8}}},
        )()
        assert token_counts(response) == (12, 8, 20)

    def test_tokens_without_metadata_is_zero(self):
        assert token_counts(object()) == (0, 0, 0)


class _FakeKG:
    """Only the read side quiz generation needs."""

    ROWS = [
        {
            "chapter_title": "第1章",
            "concept_id": "kp-db",
            "role": "primary",
            "name": "数据库系统组成",
            "description": "由数据库、DBMS 和应用系统组成。",
        },
        {
            "chapter_title": "第1章",
            "concept_id": "kp-dbms",
            "role": "primary",
            "name": "数据库管理系统",
            "description": "负责定义、操纵和控制数据。",
        },
    ]

    def get_concept_chapters(self, doc_filename, chapter_title=None,
                             owner_id=""):
        if chapter_title is None:
            return list(self.ROWS)
        return [r for r in self.ROWS if r["chapter_title"] == chapter_title]

    def get_concepts_by_doc(self, doc_filename, owner_id=""):
        return [
            type("_C", (), {
                "id": row["concept_id"],
                "source_chunk_id": "nlp_Ch1_0",
                "related_chunk_ids": "",
                "doc_filename": "nlp.docx",
            })()
            for row in self.ROWS
        ]

    def replace_concept_chapters(self, doc_filename, rows, owner_id=""):
        return len(rows)


def _kp_question(base, kp_id, kp_name):
    return {**base, "knowledge_point_id": kp_id, "knowledge_point": kp_name}


class TestKnowledgePointMode:
    async def test_unknown_point_is_dropped_and_valid_one_kept(self, monkeypatch):
        valid = _kp_question(DB_Q, "kp-db", "数据库系统组成")
        invented = _kp_question(DB_Q2, "kp-invented", "量子纠缠")
        factory = _fake_llm(monkeypatch, _json(invented, valid))

        events = await _run(count=1, chapters=["第1章"], kg=_FakeKG())

        quiz = events[-1]["quiz"]
        assert len(quiz["questions"]) == 1
        assert quiz["questions"][0]["knowledge_point_id"] == "kp-db"
        assert quiz["questions"][0]["knowledge_point"] == "数据库系统组成"
        assert factory.calls == 1

    async def test_uncovered_point_triggers_one_gap_fill(self, monkeypatch):
        first = _kp_question(DB_Q, "kp-db", "数据库系统组成")
        second = _kp_question(DB_Q2, "kp-dbms", "数据库管理系统")
        factory = _fake_llm(monkeypatch, _json(first), _json(second))

        events = await _run(count=2, chapters=["第1章"], kg=_FakeKG())

        quiz = events[-1]["quiz"]
        assert len(quiz["questions"]) == 2
        assert {q["knowledge_point_id"] for q in quiz["questions"]} == {
            "kp-db",
            "kp-dbms",
        }
        assert quiz["coverage"]["knowledge_points_total"] == 2
        assert quiz["coverage"]["knowledge_points_covered"] == 2
        assert factory.calls == 2


def _kp(concept_id, role, degree=0, position=0):
    return {
        "concept_id": concept_id,
        "name": concept_id,
        "description": "",
        "role": role,
        "degree": degree,
        "position": position,
    }


class TestTokenBudget:
    def test_generation_cap_scales_with_question_count(self, monkeypatch):
        monkeypatch.setattr(gen, "QUIZ_GENERATION_TOKEN_BASE", 800)
        monkeypatch.setattr(gen, "QUIZ_GENERATION_TOKENS_PER_QUESTION", 500)
        monkeypatch.setattr(gen, "QUIZ_GENERATION_TOKEN_MIN", 2000)
        monkeypatch.setattr(gen, "QUIZ_GENERATION_TOKEN_MAX", 32000)

        assert gen._generation_max_tokens(1) == 2000
        assert gen._generation_max_tokens(20) == 10800
        assert gen._generation_max_tokens(1000) == 32000

    def test_verify_and_run_caps_use_question_count(self, monkeypatch):
        monkeypatch.setattr(gen, "QUIZ_VERIFY_TOKEN_BASE", 400)
        monkeypatch.setattr(gen, "QUIZ_VERIFY_TOKENS_PER_QUESTION", 250)
        monkeypatch.setattr(gen, "QUIZ_VERIFY_TOKEN_MIN", 800)
        monkeypatch.setattr(gen, "QUIZ_VERIFY_TOKEN_MAX", 12000)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKEN_BASE", 4000)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKENS_PER_QUESTION", 1200)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKEN_MAX", 120000)

        assert gen._verify_max_tokens(15) == 4150
        assert gen._verify_max_tokens(1000) == 12000
        assert gen._run_token_budget(20) == 28000

    async def test_generation_cap_is_passed_to_the_llm(self, monkeypatch):
        factory = _fake_llm(monkeypatch, _json(DB_Q))

        await _run(count=1, chapters=["第1章"])

        assert factory.kwargs[0]["max_tokens"] == gen._generation_max_tokens(1)

    def test_prompt_soft_limits_are_present(self):
        prompt = gen._prompt(
            "nlp.docx",
            "第1章",
            DB_TEXT,
            2,
            ["single"],
            "easy",
            "",
            {},
            [],
            None,
        )

        assert "题干不超过 150 字" in gen.QUIZ_SYSTEM_PROMPT
        assert "控制篇幅" in prompt

    async def test_over_budget_skips_gap_fill_and_verify(self, monkeypatch):
        first = _kp_question(DB_Q, "kp-db", "数据库系统组成")
        factory = _fake_llm(monkeypatch, _json(first))
        monkeypatch.setattr(gen, "VERIFY", True)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKEN_BASE", 1)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKENS_PER_QUESTION", 0)
        monkeypatch.setattr(gen, "QUIZ_RUN_TOKEN_MAX", 1)
        verify_calls = 0

        async def fake_verify(*args, **kwargs):
            nonlocal verify_calls
            verify_calls += 1
            return []

        monkeypatch.setattr(gen, "_verify", fake_verify)

        events = await _run(
            count=2, chapters=["第1章"], kg=_FakeKG()
        )

        quiz = events[-1]["quiz"]
        assert len(quiz["questions"]) == 1
        assert factory.calls == 1
        assert verify_calls == 0
        assert quiz["usage"]["budget_tokens"] == 1
        assert set(quiz["usage"]["degraded"]) == {"补题", "复核"}
        assert any(e.get("stage") == "budget" for e in events)


class TestTargetsAndCoverage:
    def test_small_chapter_is_sent_whole(self):
        kps = [_kp(f"c{i}", "primary") for i in range(5)]
        assert gen._select_targets(kps, 1) == kps

    def test_target_selection_prefers_definition_then_centrality(self):
        kps = [
            *[_kp(f"p{i}", "primary", degree=i, position=i) for i in range(6)],
            *[_kp(f"m{i}", "mention", degree=100 + i, position=i) for i in range(6)],
        ]

        selected = gen._select_targets(kps, 1)

        assert len(selected) == gen.KP_TARGET_MIN
        ids = [kp["concept_id"] for kp in selected]
        assert all(f"p{i}" in ids for i in range(6))
        assert ids[-2:] == ["m5", "m4"]

    def test_coverage_reports_targets_and_full_pool_separately(self):
        full = [_kp(cid, "primary") for cid in "abcde"]
        targets = full[:2]
        questions = [
            {
                "source": {"chapter": "第1章"},
                "knowledge_point_ids": ["a", "c"],
            },
            {
                "source": {"chapter": "第1章"},
                "knowledge_point_ids": ["b"],
            },
        ]

        coverage = gen._coverage(
            {"第1章": full}, {"第1章": targets}, questions
        )

        assert coverage["knowledge_points_total"] == 2
        assert coverage["knowledge_points_covered"] == 2
        assert coverage["chapter_knowledge_points_total"] == 5
        assert coverage["by_chapter"]["第1章"] == {
            "total": 2,
            "chapter_total": 5,
            "covered": 2,
            "missing": [],
        }


async def test_quiz_storage_is_owner_scoped(monkeypatch):
    _fake_llm(monkeypatch, _json(DB_Q, OS_Q))

    events = await _run(count=2, owner_id="alice")

    quiz = events[-1]["quiz"]
    assert quiz["owner_id"] == "alice"
    assert store.get(quiz["id"], owner_id="alice") is not None
    assert store.get(quiz["id"], owner_id="bob") is None
