# Unit tests for annotation hygiene in the custom eval loader.

from __future__ import annotations

from src.evaluation.datasets import filter_qrels_to_corpus, normalize_chunk_id


def test_normalize_chunk_id_strips_version_suffix():
    assert normalize_chunk_id("Ch1_14_v2") == "Ch1_14"
    assert normalize_chunk_id("Ch1_14") == "Ch1_14"
    assert normalize_chunk_id("") == ""
    # Only a trailing version suffix is removed.
    assert normalize_chunk_id("Ch1_v2_14") == "Ch1_v2_14"


def test_dead_labels_are_dropped_and_counted():
    corpus_ids = {"a", "b"}
    queries = {"q1": "what"}
    qrels = {"q1": {"a": 1, "gone": 1}}

    kept_queries, kept_qrels, report = filter_qrels_to_corpus(
        corpus_ids, queries, qrels,
    )

    assert kept_qrels == {"q1": {"a": 1}}
    assert report["labels_total"] == 2
    assert report["labels_kept"] == 1
    assert report["labels_dropped"] == 1
    assert report["questions_remaining"] == 1
    assert kept_queries == queries


def test_question_with_no_live_label_is_dropped_by_default():
    corpus_ids = {"a"}
    queries = {"q1": "live", "q2": "dead"}
    qrels = {"q1": {"a": 1}, "q2": {"gone": 1}}

    kept_queries, kept_qrels, report = filter_qrels_to_corpus(
        corpus_ids, queries, qrels,
    )

    assert set(kept_queries) == {"q1"}
    assert set(kept_qrels) == {"q1"}
    assert report["questions_dropped_zero_label"] == 1
    assert report["questions_remaining"] == 1


def test_keep_zero_label_switch_preserves_the_question():
    corpus_ids = {"a"}
    queries = {"q1": "dead"}
    qrels = {"q1": {"gone": 1}}

    kept_queries, kept_qrels, report = filter_qrels_to_corpus(
        corpus_ids, queries, qrels, drop_zero_label=False,
    )

    assert kept_queries == {"q1": "dead"}
    assert kept_qrels == {"q1": {}}
    assert report["questions_dropped_zero_label"] == 0
    assert report["questions_remaining"] == 1


def test_versioned_label_is_rewritten_to_stored_id():
    corpus_ids = {"Ch1_5_v2"}
    queries = {"q1": "what"}
    qrels = {"q1": {"Ch1_5": 2}}

    _, kept_qrels, report = filter_qrels_to_corpus(corpus_ids, queries, qrels)

    assert kept_qrels == {"q1": {"Ch1_5_v2": 2}}
    assert report["ids_rewritten"] == 1
    assert report["labels_dropped"] == 0


def test_exact_id_wins_and_duplicate_labels_keep_max_grade():
    corpus_ids = {"Ch1_5", "Ch1_5_v2"}
    queries = {"q1": "what"}
    # Both annotations resolve to different live ids here, so both survive.
    qrels = {"q1": {"Ch1_5": 1, "Ch1_5_v2": 3}}

    _, kept_qrels, _ = filter_qrels_to_corpus(corpus_ids, queries, qrels)
    assert kept_qrels["q1"] == {"Ch1_5": 1, "Ch1_5_v2": 3}


def test_collapsing_two_labels_keeps_the_higher_grade():
    corpus_ids = {"Ch1_5_v2"}
    queries = {"q1": "what"}
    qrels = {"q1": {"Ch1_5": 1, "Ch1_5_v2": 3}}

    _, kept_qrels, report = filter_qrels_to_corpus(corpus_ids, queries, qrels)

    assert kept_qrels == {"q1": {"Ch1_5_v2": 3}}
    assert report["labels_kept"] == 1
    assert report["labels_dropped"] == 1
    assert report["ids_rewritten"] == 1


def test_report_counts_corpus_size():
    report = filter_qrels_to_corpus({"a", "b", "c"}, {}, {})[2]
    assert report["corpus_size"] == 3
    assert report["questions_total"] == 0
