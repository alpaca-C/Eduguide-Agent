"""Deterministic question parsing and validation (no model)."""

from __future__ import annotations

import pytest

from src.quiz import quality

CHUNKS = [
    {
        "chunk_id": "nlp_Ch1_0",
        "chapter_title": "第1章",
        "text": (
            "数据库系统由数据库、数据库管理系统和应用系统组成。"
            "数据库管理系统负责数据的定义、操纵和控制。"
            "关系模型用二维表表示数据，表中的每一行称为元组。"
        ),
        "page_start": 12,
        "page_end": 14,
    }
]


def _single(**overrides):
    raw = {
        "type": "single",
        "difficulty": "easy",
        "stem": "数据库系统由哪些部分组成？",
        "options": [
            "数据库、数据库管理系统和应用系统",
            "只有数据库",
            "只有应用系统",
            "只有操作系统",
        ],
        "answer": [0],
        "explanation": "原文第一句给出了三个组成部分。",
        "knowledge_point": "数据库系统组成",
    }
    raw.update(overrides)
    return raw


class TestParsing:
    def test_plain_array(self):
        assert quality.parse_question_list('[{"stem": "题"}]') == [{"stem": "题"}]

    def test_code_fence_and_trailing_prose(self):
        text = '```json\n[{"stem": "题"}]\n```\n希望有帮助！'
        assert quality.parse_question_list(text) == [{"stem": "题"}]

    def test_object_wrapper(self):
        text = '{"questions": [{"stem": "题"}]}'
        assert quality.parse_question_list(text) == [{"stem": "题"}]

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            quality.parse_question_list("[]")

    def test_object_parser(self):
        assert quality.parse_json_object('{"answers": []}') == {"answers": []}


class TestValidateSingle:
    def test_grounded_question_is_accepted_and_anchored(self):
        question = quality.validate_question(
            _single(), CHUNKS, chapter_title="第1章"
        )

        assert question is not None
        assert question["type"] == "single"
        assert question["answer"] == [0]
        assert question["source"]["chapter"] == "第1章"
        assert question["source"]["pages"] == [12, 14]
        assert question["source"]["chunk_ids"] == ["nlp_Ch1_0"]

    def test_letter_answer_is_mapped(self):
        question = quality.validate_question(
            _single(answer=["B"]), CHUNKS, chapter_title="第1章"
        )
        assert question["answer"] == [1]

    def test_one_based_numeric_answer_is_shifted(self):
        raw = _single(
            options=["只有数据库", "只有应用系统", "只有操作系统", "数据库系统由三部分组成"],
            answer=[4],
        )
        question = quality.validate_question(raw, CHUNKS, chapter_title="第1章")
        assert question["answer"] == [3]

    def test_letter_out_of_range_is_not_shifted(self):
        raw = _single(
            options=["只有数据库", "只有应用系统", "只有操作系统", "另一项"],
            answer=["E"],
        )
        assert quality.validate_question(raw, CHUNKS, chapter_title="第1章") is None

    def test_wrong_answer_count_is_rejected(self):
        assert quality.validate_question(
            _single(answer=[0, 1]), CHUNKS, chapter_title="第1章"
        ) is None

    def test_duplicate_options_are_rejected(self):
        raw = _single(options=["同一项", "同一项", "第三项", "第四项"])
        assert quality.validate_question(raw, CHUNKS, chapter_title="第1章") is None

    def test_ungrounded_question_is_rejected(self):
        raw = _single(
            stem="量子纠缠的定义是什么？",
            options=["一种量子态", "一种力", "一种粒子", "一种场"],
            answer=[0],
            explanation="原文没有这句话。",
            knowledge_point="量子纠缠",
        )
        assert quality.validate_question(raw, CHUNKS, chapter_title="第1章") is None


class TestValidateOtherTypes:
    def test_judge_accepts_chinese_answer(self):
        raw = {
            "type": "judge",
            "stem": "关系模型用二维表表示数据。",
            "answer": "正确",
            "explanation": "原文最后一句。",
        }
        question = quality.validate_question(raw, CHUNKS, chapter_title="第1章")
        assert question["options"] == ["正确", "错误"]
        assert question["answer"] == [0]

    def test_fill_keeps_answer_texts(self):
        raw = {
            "type": "fill",
            "stem": "关系模型用____表示数据。",
            "answer": ["二维表"],
            "explanation": "原文最后一句。",
        }
        question = quality.validate_question(raw, CHUNKS, chapter_title="第1章")
        assert question["options"] == []
        assert question["answer"] == ["二维表"]

    def test_short_requires_an_answer(self):
        raw = {"type": "short", "stem": "关系模型用什么表示数据？", "answer": []}
        assert quality.validate_question(raw, CHUNKS, chapter_title="第1章") is None

    def test_unknown_type_is_rejected(self):
        assert quality.validate_question(
            {"type": "essay", "stem": "数据库系统的组成是什么？", "answer": "x"},
            CHUNKS,
            chapter_title="第1章",
        ) is None


class TestManualEdit:
    BASE = {
        "type": "single",
        "stem": "旧题干",
        "options": ["甲", "乙", "丙"],
        "answer": [0],
        "check": "ok",
        "check_detail": {"answer": [0]},
    }

    def test_edit_keeps_type_and_resets_check(self):
        edited = quality.apply_question_fields(
            self.BASE, stem="新题干", answer=["B"]
        )
        assert edited["type"] == "single"
        assert edited["stem"] == "新题干"
        assert edited["answer"] == [1]
        assert edited["check"] == "skipped"
        assert edited["check_detail"] == {}

    def test_single_answer_count_is_enforced(self):
        with pytest.raises(ValueError, match="单选题"):
            quality.apply_question_fields(self.BASE, answer=[0, 1])

    def test_duplicate_options_are_rejected(self):
        with pytest.raises(ValueError, match="互不相同"):
            quality.apply_question_fields(
                {"type": "multi", "answer": [0, 1]}, options=["甲", "甲", "丙"]
            )

    def test_judge_options_are_fixed(self):
        edited = quality.apply_question_fields(
            {"type": "judge", "answer": [0]}, answer=["错误"]
        )
        assert edited["options"] == ["正确", "错误"]
        assert edited["answer"] == [1]

    def test_fill_needs_an_answer(self):
        with pytest.raises(ValueError, match="至少需要一个答案"):
            quality.apply_question_fields({"type": "fill", "answer": ["x"]}, answer=["  "])

    def test_empty_stem_is_rejected(self):
        with pytest.raises(ValueError, match="题干"):
            quality.apply_question_fields(self.BASE, stem="  ")

    def test_unknown_difficulty_is_rejected(self):
        with pytest.raises(ValueError, match="难度"):
            quality.apply_question_fields(self.BASE, difficulty="insane")

    def test_short_type_drops_options(self):
        edited = quality.apply_question_fields(
            {"type": "short", "answer": ["要点"]}, options=["甲", "乙", "丙"]
        )
        assert edited["options"] == []


class TestNextQuestionId:
    def test_first_free_id(self):
        assert quality.next_question_id([{"id": "q01"}, {"id": "q03"}]) == "q02"

    def test_empty_set(self):
        assert quality.next_question_id([]) == "q01"

    def test_temporary_stream_ids_are_ignored(self):
        assert quality.next_question_id([{"id": "t1_0"}]) == "q01"


def test_near_duplicate():
    stems = ["数据库系统由哪些部分组成？"]
    assert quality.near_duplicate("数据库系统由哪些部分组成", stems) is True
    assert quality.near_duplicate("关系模型使用什么结构？", stems) is False


class TestKnowledgePointMembership:
    ALLOWED = {
        "kp-db": {"name": "数据库系统组成", "description": ""},
        "kp-rm": {"name": "关系模型", "description": ""},
    }

    def test_valid_id_is_kept_and_name_is_canonical(self):
        question = quality.validate_question(
            _single(knowledge_point_id="kp-db", knowledge_point="数据库系统的组成"),
            CHUNKS,
            chapter_title="第1章",
            allowed_kps=self.ALLOWED,
        )
        assert question is not None
        assert question["knowledge_point_id"] == "kp-db"
        assert question["knowledge_point"] == "数据库系统组成"

    def test_name_fallback_resolves_missing_id(self):
        question = quality.validate_question(
            _single(knowledge_point="关系模型"),
            CHUNKS,
            chapter_title="第1章",
            allowed_kps=self.ALLOWED,
        )
        assert question is not None
        assert question["knowledge_point_id"] == "kp-rm"

    def test_point_outside_the_inventory_is_rejected(self):
        assert quality.validate_question(
            _single(
                knowledge_point_id="kp-other",
                knowledge_point="量子纠缠",
            ),
            CHUNKS,
            chapter_title="第1章",
            allowed_kps=self.ALLOWED,
        ) is None

    def test_no_inventory_keeps_free_text_behaviour(self):
        question = quality.validate_question(
            _single(knowledge_point="自由知识点"),
            CHUNKS,
            chapter_title="第1章",
        )
        assert question is not None
        assert question["knowledge_point"] == "自由知识点"
        assert question["knowledge_point_id"] == ""

    def test_secondary_ids_are_filtered_against_the_inventory(self):
        question = quality.validate_question(
            _single(
                knowledge_point_id="kp-db",
                knowledge_point="数据库系统组成",
                knowledge_point_ids=["kp-db", "kp-rm", "kp-invented"],
            ),
            CHUNKS,
            chapter_title="第1章",
            allowed_kps=self.ALLOWED,
        )
        assert question is not None
        assert question["knowledge_point_id"] == "kp-db"
        assert question["knowledge_point_ids"] == ["kp-db", "kp-rm"]

    def test_primary_id_is_first_even_if_list_order_differs(self):
        question = quality.validate_question(
            _single(
                knowledge_point_id="kp-rm",
                knowledge_point="关系模型",
                knowledge_point_ids=["kp-db", "kp-rm"],
            ),
            CHUNKS,
            chapter_title="第1章",
            allowed_kps=self.ALLOWED,
        )
        assert question is not None
        assert question["knowledge_point_ids"] == ["kp-rm", "kp-db"]
