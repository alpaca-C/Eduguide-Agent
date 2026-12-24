"""HTTP scenarios, stream validation and bounded open/closed load generators."""

from __future__ import annotations

import asyncio
import json
import math
from time import perf_counter

import httpx
import psutil

from .scenarios import BOOK, CHATS, READS, document


def elapsed(since):
    return round((perf_counter() - since) * 1000, 3)


class InvalidResponse(Exception):
    pass


async def consume_sse(response, row, start):
    if "text/event-stream" not in response.headers.get("content-type", ""):
        raise InvalidResponse("not_sse")
    prefix = ""
    started = done = False
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        event = json.loads(line[5:])
        kind = event["type"]
        row.setdefault("first_event_ms", elapsed(start))
        if done:
            raise InvalidResponse("after_done")
        if kind == "reply_start" and not started:
            started = True
        elif kind == "reply_chunk" and started:
            text = event["text"]
            if text.strip():
                row.setdefault("first_answer_ms", elapsed(start))
            prefix = (prefix + text)[:80]
            row["answer_chars"] = row.get("answer_chars", 0) + len(text)
        elif kind == "done" and started:
            done = True
            row.update(rounds=int(event["rounds"]), tools=int(event["tool_calls"]))
        elif kind in ("error", "confirm_web_search", "doc_scope_required"):
            raise InvalidResponse(kind)
        elif kind != "status":
            raise InvalidResponse("invalid_sse_order")
    if not done:
        raise InvalidResponse("incomplete_sse")
    if "first_answer_ms" not in row:
        raise InvalidResponse("empty_answer")
    if prefix.lstrip().startswith(("处理出错", "抱歉，回答生成失败", "（综合失败）")):
        raise InvalidResponse("answer_error")


class Driver:
    def __init__(self, client, quiz, options):
        self.client, self.quiz, self.options = client, quiz, options
        self.payload = document(options["paragraphs"]).encode()

    async def issue(self, row, seq, warmup):
        case = row["case"]
        headers = {"x-bench-id": row["id"], "x-bench-case": case, "x-bench-seq": str(seq)}
        serial = -seq if warmup else seq
        method, args = "GET", {}
        if case in CHATS:
            method, path = "POST", "/api/chat"
            args["json"] = {"question": CHATS[case][0], "web_search_permission": "deny"}
        elif case in READS:
            path = READS[case][0]
        elif case == "upload":
            method, path = "POST", "/api/files/upload"
            args["files"] = {"files": (f"upload-{serial}.txt", self.payload, "text/plain")}
        elif case == "grade":
            method, path = "POST", "/api/practice/attempts"
            args["json"] = {"quiz_id": self.quiz, "answers": [{"question_id": "q1", "answer": [seq % 2]}]}
        elif case in ("dense", "hybrid"):
            path = "/_bench/search"
            args["params"] = {"full": case == "hybrid", "q": seq}
        else:
            method, path = "POST", "/_bench/document"
            args["params"] = {"write": case == "index", "serial": serial}

        start = perf_counter()
        async with self.client.stream(method, path, headers=headers, **args) as response:
            row.update(status=response.status_code, headers_ms=elapsed(start))
            if response.status_code != 200:
                raise InvalidResponse(f"http_{response.status_code}")
            if case in CHATS:
                await consume_sse(response, row, start)
                return
            data = json.loads(await response.aread())
            if case in READS:
                field = data[READS[case][1]]
                valid = field == "ok" if case == "health" else isinstance(field, list)
                if case == "catalog":
                    valid = valid and BOOK in field
            elif case == "grade":
                expected = "wrong" if seq % 2 else "correct"
                valid = data["summary"].get(expected) == 1
            elif case == "upload":
                valid = data["uploaded"] == [f"upload-{serial}.txt"]
            elif case in ("dense", "hybrid"):
                row["hits"] = data["hits"]
                valid = data["hits"] > 0 and data["tier"] == ("fast" if case == "dense" else "full")
            else:
                row["chunks"] = data["chunks"]
                valid = data["chunks"] > 0
            if not valid:
                raise InvalidResponse("unexpected_result")

    async def one(self, seq, case, due, warmup=False):
        row = {"id": ("warm" if warmup else "r") + str(seq), "case": case, "error": None}
        start = perf_counter()
        row["lag_ms"] = round((start - due) * 1000, 3)
        try:
            await asyncio.wait_for(self.issue(row, seq, warmup), self.options["timeout"])
        except InvalidResponse as exc:
            row["error"] = str(exc)
        except (TimeoutError, httpx.TimeoutException):
            row["error"] = "timeout"
        except httpx.HTTPError as exc:
            row["error"] = type(exc).__name__
        except (ValueError, TypeError, KeyError, IndexError, AttributeError):
            row["error"] = "malformed_payload"
        row.update(latency_ms=elapsed(start), scheduled_ms=elapsed(due))
        return row


async def drive(driver, cases, concurrency, rate, options):
    """At a fixed rate, shed work at the cap instead of queuing unlimited tasks."""
    rows = []
    active = peak = 0
    start = perf_counter()

    async def run(seq, case, due):
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        try:
            row = await driver.one(seq, case, due)
            row["offset_ms"] = round((due - start) * 1000, 3)
            rows.append(row)
        finally:
            active -= 1

    if rate is None:
        queue = iter(range(options["requests"]))

        async def worker():
            for i in queue:
                await run(i + 1, cases[i % len(cases)], perf_counter())

        await asyncio.gather(*(worker() for _ in range(concurrency)))
    else:
        pending = set()
        for i in range(math.ceil(options["duration"] * rate)):
            due = start + i / rate
            await asyncio.sleep(max(0, due - perf_counter()))
            case = cases[i % len(cases)]
            for task in tuple(pending):
                if task.done():
                    pending.remove(task)
                    task.result()
            if len(pending) >= options["max_inflight"] or perf_counter() >= start + options["duration"]:
                rows.append(
                    {
                        "id": f"r{i + 1}",
                        "case": case,
                        "error": "dropped",
                        "offset_ms": round((due - start) * 1000, 3),
                        "lag_ms": elapsed(due),
                    }
                )
            else:
                pending.add(asyncio.create_task(run(i + 1, case, due)))
        await asyncio.gather(*pending)
        await asyncio.sleep(max(0, start + options["duration"] - perf_counter()))
    return rows, perf_counter() - start, peak


async def monitor(pid, stop, series, interval=0.25):
    processes = {"target": psutil.Process(pid), "driver": psutil.Process()}
    start = perf_counter()
    for proc in processes.values():
        proc.cpu_percent()
    while True:
        try:
            await asyncio.wait_for(stop.wait(), interval)
        except TimeoutError:
            pass
        row = {"offset_ms": elapsed(start)}
        for label, proc in processes.items():
            row[label + "_cpu_pct"] = proc.cpu_percent()
            row[label + "_rss_mib"] = round(proc.memory_info().rss / 2**20, 2)
            row[label + "_threads"] = proc.num_threads()
        series.append(row)
        if stop.is_set():
            return
