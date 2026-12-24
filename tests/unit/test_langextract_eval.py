"""Ranking metrics on frozen document IDs, independent of model providers."""

import math

import pytest

from scripts.eval_langextract_kg import expand_short_quote, metrics
from src.documents.chunker import TextChunk


def test_first_hit_and_fraction_of_relevant_chunks_are_different():
    scores = metrics(["a", "b"], ["x", "a", "y", "z", "w", "b"])
    assert scores["Hit@1"] == scores["MRR@1"] == 0
    assert scores["Hit@5"] == 1
    assert scores["Recall@5"] == 0.5
    assert scores["Recall@10"] == 1
    assert scores["MRR@5"] == scores["MRR@10"] == 0.5
    assert scores["nDCG@5"] == pytest.approx((1/math.log2(3)) / (1+1/math.log2(3)))


def test_empty_ranking_counts_as_a_miss():
    assert set(metrics(["a"], []).values()) == {0.0}


def test_duplicate_ranked_ids_fail_instead_of_inflating_recall():
    with pytest.raises(AssertionError):
        metrics(["a"], ["a", "a"])


def test_enrichment_only_uses_exact_names_in_aligned_chunk():
    sentence = "关系中的每一行叫做元组。"
    chunks = [TextChunk("a", sentence + "另一句。", "a.pdf", 0),
              TextChunk("b", "另一段文字。", "a.pdf", 1)]
    good = dict(n="元组", q="元组", f=0)
    assert expand_short_quote(good, chunks, 8)
    assert good["q"] == sentence
    for bad in (dict(n="元组", q="元组", f=1), dict(n="记录", q="元组", f=0),
                dict(n="元组", q="元组", f=-1), dict(n="元组", q="元组")):
        assert not expand_short_quote(bad, chunks, 8)
        assert bad["q"] == "元组"
