"""Bench harness tests. No model, database or running backend needed."""

import asyncio
import json
from time import perf_counter

import httpx
import pytest

from benchmarks.__main__ import args_parser, settings
from benchmarks.client import Driver, InvalidResponse, consume_sse, drive
from benchmarks.instrument import TraceMiddleware, span
from benchmarks.report import attach_traces, comparison, distribution, save_report, save_step, summarize
from benchmarks.scenarios import GROUPS, select
from benchmarks.server import environment


def options(*args):
    return settings(args_parser().parse_args(args))


def test_selection_preserves_weights_and_validation():
    assert select("qa,health,qa") == ["qa", "health", "qa"]
    assert set(select("read,documents,practice,chat,rag")) == set(GROUPS["all"])
    assert options("--rates", "1,3", "--duration", "20")["concurrency"] == []


@pytest.mark.parametrize(
    "args",
    [
        ["--concurrency", "0"],
        ["--rates", "nan"],
        ["--scenario", "typo"],
        ["--requests", "1"],
        ["--timeout", "-2"],
        ["--concurrency", "1,1"],
        ["--p95-ms", "0"],
        ["--max-error-rate", "2"],
        ["--warmup", "-1"],
        ["--live", "--requests", "50"],
        ["--live", "--fail-every", "1"],
    ],
)
def test_reject_invalid_load(args):
    with pytest.raises(ValueError):
        options(*args)


def test_isolation(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "must-not-inherit")
    monkeypatch.setenv("CHROMA_SERVER_URL", "must-not-inherit")
    monkeypatch.setenv("BENCH_LLM_API_KEY", "must-not-inherit")
    env = environment(options(), "password")
    assert "must-not-inherit" not in env.values()
    assert env["HF_HUB_OFFLINE"] == "1"
    monkeypatch.delenv("BENCH_LLM_API_KEY")
    with pytest.raises(ValueError):
        environment(options("--live"), "password")


def test_percentiles_and_denominators():
    assert distribution([]) == {}
    assert distribution([100, 0])["p95"] == 95
    rows = [
        {"error": None, "latency_ms": 11, "status": 200, "lag_ms": 0},
        {"error": "http_503", "latency_ms": 200, "status": 503, "lag_ms": 1},
        {"error": "dropped", "lag_ms": 12},
    ]
    result = summarize(rows, 2)
    assert result["error_rate"] == pytest.approx(2 / 3)
    assert result["latency_ms"]["p99"] == 11
    assert result["sent"] == 2 and result["success_rps"] == 0.5
    assert result["statuses"] == {"200": 1, "503": 1}


def stream(events):
    return httpx.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join("data: " + json.dumps(d) + "\n\n" for d in events),
    )


START = {"type": "reply_start"}
CHUNK = {"type": "reply_chunk", "text": "可见答案"}
DONE = {"type": "done", "rounds": 1, "tool_calls": 3}


@pytest.mark.asyncio
async def test_sse_only_nonempty_answer_marks_latency():
    row = {}
    response = stream([{"type": "status"}, START, {"type": "reply_chunk", "text": " "}, CHUNK, DONE])
    await consume_sse(response, row, perf_counter())
    assert row["first_event_ms"] <= row["first_answer_ms"]
    assert row["tools"] == 3 and "可见答案" not in json.dumps(row, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "events",
    [
        [START, CHUNK],
        [START, DONE],
        [CHUNK, DONE],
        [START, CHUNK, DONE, DONE],
        [{"type": "error"}],
        [{"type": "confirm_web_search"}],
        [START, {"type": "reply_chunk", "text": "处理出错: error"}, DONE],
    ],
)
async def test_sse_rejects_false_success(events):
    with pytest.raises(InvalidResponse):
        await consume_sse(stream(events), {}, perf_counter())


@pytest.mark.asyncio
async def test_closed_loop_never_exceeds_limit():
    class Slow:
        async def one(self, seq, case, due):
            await asyncio.sleep(0.001)
            return {"id": seq, "case": case}

    rows, _, peak = await drive(Slow(), ["health", "qa"], 3, None, {"requests": 13})
    assert peak == 3
    assert sorted(row["id"] for row in rows) == list(range(1, 14))


@pytest.mark.asyncio
async def test_open_loop_reports_shedding_not_queueing():
    release = asyncio.Event()

    class Slow:
        async def one(self, seq, case, due):
            await release.wait()
            return {"error": None}

    asyncio.get_running_loop().call_later(0.25, release.set)
    rows, _, peak = await drive(Slow(), ["qa"], None, 100, {"duration": 0.1, "max_inflight": 1})
    assert peak == 1 and len(rows) == 10
    assert sum(r["error"] == "dropped" for r in rows) == 9


@pytest.mark.asyncio
async def test_http_timeout_and_wrong_payload():
    async def handler(request):
        if request.url.path.endswith("sessions"):
            await asyncio.sleep(0.1)
        return httpx.Response(200, json={"status": "degraded"})

    async with httpx.AsyncClient(base_url="http://bench", transport=httpx.MockTransport(handler)) as client:
        driver = Driver(client, "q", {"timeout": 0.01, "paragraphs": 1})
        assert (await driver.one(1, "health", perf_counter()))["error"] == "unexpected_result"
        assert (await driver.one(2, "sessions", perf_counter()))["error"] == "timeout"


@pytest.mark.asyncio
async def test_concurrent_traces_correlate_by_id(tmp_path):
    async def app(scope, receive, send):
        with span(scope["path"]):
            await asyncio.sleep(0)

    path = tmp_path / "traces"
    with path.open("w") as trace:
        wrapped = TraceMiddleware(app, trace, b"key")

        def run(i):
            return wrapped(
                {
                    "type": "http",
                    "path": str(i),
                    "headers": [
                        (b"x-bench-id", str(i).encode()),
                        (b"x-bench-case", b"health"),
                        (b"x-bench-key", b"key"),
                        (b"x-bench-seq", b"1"),
                    ],
                },
                None,
                None,
            )

        await asyncio.gather(run(1), run(2))
    rows = [{"id": str(i), "case": "health", "error": None} for i in (1, 2, 3)]
    attach_traces(rows, path, False)
    assert set(rows[0]["spans"]) == {"1", "server"}
    assert set(rows[1]["spans"]) == {"2", "server"}
    assert rows[2]["error"] == "missing_trace"


def test_report_threshold_and_comparison(tmp_path):
    config = options("--scenario", "health", "--p95-ms", "5")
    rows = [{"id": "r1", "case": "health", "latency_ms": 12, "lag_ms": 0, "error": None}]
    series = [{"target_cpu_pct": 10, "target_rss_mib": 15}]
    run = save_step(tmp_path / "c1", "c1", rows, 1, 1, series, ["health"], config)
    assert run["violations"] == ["health/p95"]
    report = {"commit": "test", "platform": "test", "options": config, "runs": [run]}
    save_report(tmp_path, report)
    baseline = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    run["cases"]["health"]["latency_ms"]["p95"] = 6
    assert "-50.0%" in comparison(baseline, report)[-1]
    report["options"]["delay_ms"] += 1
    with pytest.raises(ValueError):
        comparison(baseline, report)
