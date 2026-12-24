from copy import deepcopy
from itertools import product

import pytest

from benchmarks.retrieval import LEVELS, SHARES, matrix, sequence
from benchmarks.retrieval_report import collect, compare, read_cell, summarize, validate_calls


def test_matrix_and_hot_questions():
    order = list(matrix(2401, 2))
    assert order == list(matrix(2401, 2))
    assert sorted(order) == list(product(range(2), LEVELS, SHARES))
    assert [r[1:] for r in order[:25]] != [r[1:] for r in order[25:]]
    for rep in (0, 1):
        last = set()
        for share in SHARES:
            hot, queries = sequence(2401, rep, share)
            assert len(queries) == 60
            assert set(queries) <= set(range(71))
            current = {i for i, q in enumerate(queries) if q == hot}
            assert last <= current
            assert len(current) == 60 * share // 100
            assert len(set(queries) - {hot}) == 60 - len(current)
            last = current


def test_failed_probe_and_pooled_times():
    def row(ms):
        return dict(case="dense", latency_ms=ms, hit=True, error=None, spans=dict(encode=[4], retrieve=[5], chroma=[1]))

    probe = dict(case="health", lag_ms=1, latency_ms=3000, error="TimeoutError")
    a = ({"wall": 1, "cpu": 100, "rss": 20, "rps": 2}, [row(10), row(20), probe], [15])
    b = ({"wall": 3, "cpu": 200, "rss": 10, "rps": 1 / 3}, [row(100)], [30])
    data = summarize([a, b])
    assert data["success_rps"] == 0.75
    assert data["p95_ms"] == 92
    assert data["health_p95_ms"] is None
    assert data["probe_failed"] == 1
    assert data["cpu_pct"] == 175
    assert data["encode_share_pct"] == 80
    assert data["encodes"] == 3


def test_reject_incomplete_and_changed_workload(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="incomplete"):
        collect(tmp_path)
    (tmp_path / "summary.json").write_text("{}")
    (tmp_path / "requests.jsonl").write_text('{"id":"dense-0","case":"dense","query":3}')
    with pytest.raises(ValueError, match="sequence"):
        read_cell(tmp_path, [4])


def test_replay_checks_configuration_and_top_five():
    config = dict.fromkeys(
        "model_digest corpus_vectors dataset workload seed steps torch_threads device dtype packages logical_cores platform python".split(),
        1,
    )
    row = dict(
        concurrency=5,
        hot_pct=20,
        success_rps=1,
        p50_ms=50,
        p99_ms=120,
        cpu_pct=100,
        rss_mib=800,
        p95_ms=100,
        health_p95_ms=80,
        loop_p95_ms=10,
        encodes=120,
        failed=0,
        probe_failed=0,
    )
    key = ("run1-c05-hot020", "dense-0")
    before = ({"manifest": config, "grid": [row]}, {key: (1, [1, 2, 3, 4, 5], None)})
    after = deepcopy(before)
    assert compare(before, after)[0]["invalid_or_changed_top5"] == 0
    after[1][key][1].reverse()
    after[0]["grid"][0]["p95_ms"] = 80
    delta = compare(before, after)[0]
    assert delta["invalid_or_changed_top5"] == 1
    assert delta["change_pct_p95_ms"] == -20
    after[0]["manifest"]["corpus_vectors"] = 2
    with pytest.raises(ValueError, match="corpus_vectors"):
        compare(before, after)


@pytest.mark.parametrize("version", ["V1", "V2-async"])
def test_only_preheated_question_may_skip_encoding(version):
    row = dict(id="dense-1", query=42, spans={"chroma": [1]})
    validate_calls(row, version, 42)
    with pytest.raises(ValueError, match="V0"):
        validate_calls(row, "V0", 42)
    with pytest.raises(ValueError, match=version):
        validate_calls(row, version, 10)
    row["spans"]["encode"] = [1]
    validate_calls(row, version, 10)
    with pytest.raises(ValueError, match=version):
        validate_calls(row, version, 42)
    row["spans"].clear()
    with pytest.raises(ValueError, match=version):
        validate_calls(row, version, 42)


def test_report_separates_denied_requests_and_query_latency():
    rows = [
        dict(case="dense", error=reason, latency_ms=ms, spans={}, queue_ms=6, hit=True)
        for reason, ms in [
            (None, 12),
            ("queue_full", 3),
            ("queue_timeout", 5004),
            ("execution_timeout", 60005),
            ("ReadError", 10),
        ]
    ]
    data = summarize([({"wall": 60, "cpu": 2, "rss": 10, "rps": 1 / 60}, rows, [])])
    assert data["queries"] == 5 and data["failed"] == 4
    assert data["queue_full"] == data["queue_timeout"] == data["execution_timeout"] == data["other_errors"] == 1
    assert data["p95_ms"] == 12 and data["wait_p95_ms"] == 6
    assert data["reject_p95_ms"] == 3 and data["queue_timeout_p95_ms"] == 5004


def test_async_comparison_rejects_cache_change():
    before = ({"manifest": dict(version="V1", query_cache_size=0)}, {})
    after = ({"manifest": dict(version="V2-async", query_cache_size=1024)}, {})
    with pytest.raises(ValueError, match="cache capacity"):
        compare(before, after)
