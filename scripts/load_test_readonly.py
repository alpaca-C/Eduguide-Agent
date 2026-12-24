"""Open-loop load test for cheap read-only API endpoints.

Unlike ``concurrency_smoke.py`` (closed-loop, fixed request count), this
script schedules requests at a constant arrival rate so a slow response does
not reduce the offered load.  That is what makes tail percentiles (p90/p99)
meaningful instead of hiding queueing behind a self-throttling client.

By default it starts the real multi-worker app (``src/main.py``), probes the
endpoints, warms up once, then runs every rate in ``--rates`` for
``--duration`` seconds.  Keep-alive is enabled through ``httpx.AsyncClient``,
so the numbers include server processing but not a fresh TCP handshake per
request.

The client is created with ``trust_env=False`` and the probes use an opener
with an empty ``ProxyHandler``.  Without that, httpx/urllib pick up the
machine's system proxy (Windows registry or ``HTTP_PROXY``) even for
``127.0.0.1``; the proxy then opens a new upstream connection per request and
sends ``Connection: close``, which makes every "keep-alive" sample pay a
handshake and adds a hop that is not part of the app under test.

The app runs against a fresh, isolated Chroma directory.  Several workers
racing to create the same collection at import time lose the race and die,
so the script first boots one worker to create it, stops that worker, then
starts the real multi-worker cluster.

The client is deliberately bounded: the connection pool is sized to
``max(32, min(rate, 128))`` and a semaphore of the same size caps outstanding
requests.  Without the cap, a transient slow patch opens hundreds of sockets
and httpcore's ``_assign_requests_to_connections`` (which scans every queued
request against every connection) pins the event loop, so the load generator
wedges and every later sample is a client-side artifact while the server is
still healthy.

Treat the numbers as comparable within one session, not across days: the
generator and the app share a machine, so host stalls show up on every
endpoint at once, including ``/api/health``.

Usage::

    python scripts/load_test_readonly.py
    python scripts/load_test_readonly.py --rates 50,100,200 --duration 30
    python scripts/load_test_readonly.py --base-url http://127.0.0.1:7860
    python scripts/load_test_readonly.py --keep --json-out data/load_test/latest.json

The script exits non-zero if the app cannot start, no endpoint answers 200,
or the error rate at any rate exceeds ``--max-error-rate``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import shutil
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".tmp_loadtest"

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

ENDPOINTS = [
    "/api/health",
    "/api/knowledge/documents",
    "/api/knowledge/catalog",
    "/api/knowledge/stats",
    "/api/sessions",
    "/api/notes/documents",
    "/api/files/list",
    "/api/practice/mistakes",
]


@dataclass
class Sample:
    endpoint: str
    latency_ms: float
    status: int | str
    offset_ms: float = 0.0


@dataclass
class RateResult:
    rate: int
    requested: int
    completed: int
    ok: int
    errors: int
    wall_s: float
    max_in_flight: int
    max_schedule_lag_ms: float
    max_start_lag_ms: float = 0.0
    samples: list[Sample] = field(default_factory=list)

    @property
    def throughput(self) -> float:
        return self.completed / self.wall_s if self.wall_s else 0.0

    @property
    def error_rate(self) -> float:
        return self.errors / self.completed if self.completed else 1.0

    @property
    def status_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for sample in self.samples:
            key = str(sample.status)
            counts[key] = counts.get(key, 0) + 1
        return counts


def percentile(values: list[float], p: float) -> float:
    """Linear-interpolated percentile on a sorted list."""
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    k = (len(values) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return values[lo]
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(samples: list[Sample], endpoint: str = "") -> dict:
    chosen = [s for s in samples if not endpoint or s.endpoint == endpoint]
    latencies = sorted(s.latency_ms for s in chosen)
    if not latencies:
        return {"n": 0}
    return {
        "n": len(latencies),
        "p50": round(percentile(latencies, 50), 1),
        "p90": round(percentile(latencies, 90), 1),
        "p95": round(percentile(latencies, 95), 1),
        "p99": round(percentile(latencies, 99), 1),
        "max": round(latencies[-1], 1),
        "mean": round(statistics.mean(latencies), 1),
    }


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_ready(base: str, proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            with _OPENER.open(base + "/api/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _probe(base: str, path: str) -> tuple[object, float]:
    start = time.perf_counter()
    try:
        with _OPENER.open(base + path, timeout=10) as r:
            r.read()
            code = r.status
    except urllib.error.HTTPError as exc:
        exc.read()
        code = exc.code
    except Exception as exc:  # noqa: BLE001 - report, don't crash the probe
        code = type(exc).__name__
    return code, (time.perf_counter() - start) * 1000


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    else:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


async def _one_request(
    client: httpx.AsyncClient,
    url: str,
    endpoint: str,
    result: RateResult,
    in_flight: dict[str, int],
    scheduled_at: float,
    run_started_at: float,
    slots: asyncio.Semaphore,
) -> None:
    start = time.perf_counter()
    result.max_start_lag_ms = max(
        result.max_start_lag_ms, (start - scheduled_at) * 1000,
    )
    offset_ms = (start - run_started_at) * 1000
    in_flight["now"] += 1
    in_flight["max"] = max(in_flight["max"], in_flight["now"])
    try:
        response = await client.get(url)
        latency_ms = (time.perf_counter() - start) * 1000
        result.samples.append(
            Sample(endpoint, latency_ms, response.status_code, offset_ms)
        )
    except Exception as exc:  # noqa: BLE001 - count every failure, never abort the run
        latency_ms = (time.perf_counter() - start) * 1000
        result.samples.append(
            Sample(endpoint, latency_ms, type(exc).__name__, offset_ms)
        )
    finally:
        in_flight["now"] -= 1
        slots.release()


async def run_rate(
    base: str,
    rate: int,
    duration: float,
    endpoints: list[str],
    *,
    timeout_s: float = 30.0,
) -> RateResult:
    total = int(rate * duration)
    result = RateResult(
        rate=rate,
        requested=total,
        completed=0,
        ok=0,
        errors=0,
        wall_s=0.0,
        max_in_flight=0,
        max_schedule_lag_ms=0.0,
    )
    in_flight = {"now": 0, "max": 0}
    # Keep the pool close to the concurrency this rate actually needs.  A
    # huge pool lets a transient slow patch open hundreds of connections, and
    # httpcore scans every connection for every queued request
    # (_assign_requests_to_connections); with a few hundred of each that scan
    # pins the event loop and the client never recovers.
    max_connections = max(32, min(rate, 128))
    limits = httpx.Limits(
        max_connections=max_connections,
        max_keepalive_connections=max(16, max_connections // 2),
        keepalive_expiry=10.0,
    )
    # Backpressure: cap outstanding requests at the pool size so a slow patch
    # backpressures the scheduler instead of piling up pool waiters.
    slots = asyncio.Semaphore(max_connections)
    tasks: list[asyncio.Task] = []
    started_at = time.perf_counter()
    next_at = started_at
    interval = 1.0 / rate

    async with httpx.AsyncClient(
        timeout=timeout_s, limits=limits, follow_redirects=False,
        trust_env=False,
    ) as client:
        for index in range(total):
            now = time.perf_counter()
            next_at += interval
            sleep_for = next_at - now
            if sleep_for > 0:
                await asyncio.sleep(sleep_for)
            else:
                result.max_schedule_lag_ms = max(
                    result.max_schedule_lag_ms, -sleep_for * 1000,
                )
            endpoint = endpoints[index % len(endpoints)]
            await slots.acquire()
            tasks.append(
                asyncio.create_task(
                    _one_request(
                        client, base + endpoint, endpoint, result, in_flight,
                        next_at, started_at, slots,
                    )
                )
            )

        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    result.wall_s = time.perf_counter() - started_at
    result.completed = len(result.samples)
    result.ok = sum(1 for s in result.samples if s.status == 200)
    result.errors = result.completed - result.ok
    result.max_in_flight = in_flight["max"]
    return result


def print_result(result: RateResult, endpoints: list[str]) -> None:
    overall = summarize(result.samples)
    print(
        f"\n== {result.rate} req/s offered for {result.wall_s:.1f}s =="
    )
    print(
        f"requests: {result.requested} scheduled, {result.completed} completed | "
        f"ok {result.ok} | errors {result.errors} ({result.error_rate:.2%})"
    )
    print(
        f"throughput: {result.throughput:.1f} req/s | "
        f"in-flight max {result.max_in_flight} | "
        f"max schedule lag {result.max_schedule_lag_ms:.1f}ms | "
        f"max start lag {result.max_start_lag_ms:.1f}ms"
    )
    print(f"statuses: {result.status_counts}")
    if overall["n"]:
        print(
            f"latency ms: p50 {overall['p50']}  p90 {overall['p90']}  "
            f"p95 {overall['p95']}  p99 {overall['p99']}  "
            f"max {overall['max']}  mean {overall['mean']}"
        )
    print("per endpoint:")
    for endpoint in endpoints:
        stats = summarize(result.samples, endpoint)
        if not stats["n"]:
            continue
        print(
            f"  {endpoint:<32} n={stats['n']:<5} "
            f"p50={stats['p50']:<8} p90={stats['p90']:<8} p99={stats['p99']:<8} "
            f"max={stats['max']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--port", type=int, default=7892)
    parser.add_argument("--chroma-port", type=int, default=8153)
    parser.add_argument("--base-url", default="",
                        help="Use an already-running app instead of starting one")
    parser.add_argument("--rates", default="50,100,200",
                        help="Comma-separated offered arrivals per second")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="Measurement seconds per rate")
    parser.add_argument("--warmup", type=float, default=5.0,
                        help="Warm-up seconds at the lowest rate")
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="Seconds to wait for /api/health")
    parser.add_argument("--request-timeout", type=float, default=30.0)
    parser.add_argument("--max-error-rate", type=float, default=0.01)
    parser.add_argument("--keep", action="store_true",
                        help="Keep .tmp_loadtest/ (logs + isolated chroma)")
    parser.add_argument("--discard-app-log", action="store_true",
                        help="Send app stdout/stderr to os.devnull instead of a file")
    parser.add_argument("--json-out", default="",
                        help="Write raw samples and summaries as JSON")
    args = parser.parse_args()

    rates = [int(x) for x in args.rates.split(",") if x.strip()]
    if not rates:
        print("--rates is empty")
        return 1

    proc: subprocess.Popen | None = None
    log = None
    try:
        if args.base_url:
            base = args.base_url.rstrip("/")
        else:
            shutil.rmtree(WORK, ignore_errors=True)
            WORK.mkdir(parents=True)
            log_path = WORK / "app.log"
            env = {
                **os.environ,
                "AUTH_ENABLED": "false",
                "MONITORING_ENABLED": "false",
                "CHROMA_PERSIST_DIR": str(WORK / "chroma"),
                "PYTHONIOENCODING": "utf-8",
            }
            log = (
                open(os.devnull, "w", encoding="utf-8")
                if args.discard_app_log
                else open(log_path, "w", encoding="utf-8")
            )
            base = f"http://127.0.0.1:{args.port}"
            # On a fresh Chroma server several workers race to create the
            # collection; the losers fail their import and the worker count is
            # short.  Seed the collection with one worker first, then start
            # the multi-worker cluster.
            if args.workers > 1:
                seed_port = _free_port()
                seed_base = f"http://127.0.0.1:{seed_port}"
                print("== seeding chroma with one worker ==")
                seed = subprocess.Popen(
                    [
                        sys.executable, "src/main.py",
                        "--host", "127.0.0.1", "--port", str(seed_port),
                        "--workers", "1",
                    ],
                    cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                )
                if _wait_ready(seed_base, seed, args.timeout):
                    print("seed ready")
                else:
                    print("seed did not become ready (continuing)")
                _terminate_tree(seed)
                time.sleep(1.0)
            for attempt in range(1, 4):
                proc = subprocess.Popen(
                    [
                        sys.executable, "src/main.py",
                        "--host", "127.0.0.1", "--port", str(args.port),
                        "--workers", str(args.workers),
                        "--chroma-port", str(args.chroma_port),
                    ],
                    cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
                )
                if _wait_ready(base, proc, args.timeout):
                    break
                if proc.poll() is None:
                    _terminate_tree(proc)
                proc = None
                print(f"app did not become ready (attempt {attempt}/3)")
                time.sleep(2.0)
            else:
                print(f"app did not become ready; see {log_path}")
                return 1
            time.sleep(2.0)  # let every worker finish importing

        print("== probe ==")
        usable: list[str] = []
        for path in ENDPOINTS:
            code, ms = _probe(base, path)
            print(f"{str(code):>3} {ms:8.1f}ms {path}")
            if code == 200:
                usable.append(path)
        if not usable:
            print("no endpoint returned 200")
            return 1

        if args.warmup > 0:
            # Warm up at the highest offered rate.  Each worker lazily builds
            # its own caches on first touch (SQLite migrations, directory
            # scans, Chroma handles), so a low-rate warm-up can leave some
            # worker/endpoint pairs cold and pollute the first measured block.
            warm_rate = max(1, max(rates))
            print(f"\n== warmup: {warm_rate} req/s for {args.warmup:.0f}s ==")
            asyncio.run(run_rate(
                base, warm_rate, args.warmup, usable,
                timeout_s=args.request_timeout,
            ))

        results: list[RateResult] = []
        failed = False
        for rate in rates:
            result = asyncio.run(run_rate(
                base, rate, args.duration, usable,
                timeout_s=args.request_timeout,
            ))
            results.append(result)
            print_result(result, usable)
            if result.error_rate > args.max_error_rate:
                failed = True

        if args.json_out:
            out = Path(args.json_out)
            out.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "generated_at": datetime.now().isoformat(timespec="seconds"),
                "base_url": base,
                "workers": args.workers,
                "duration_s": args.duration,
                "warmup_s": args.warmup,
                "endpoints": usable,
                "results": [
                    {
                        "rate": r.rate,
                        "requested": r.requested,
                        "completed": r.completed,
                        "ok": r.ok,
                        "errors": r.errors,
                        "error_rate": round(r.error_rate, 6),
                        "throughput": round(r.throughput, 3),
                        "wall_s": round(r.wall_s, 3),
                        "max_in_flight": r.max_in_flight,
                        "max_schedule_lag_ms": round(r.max_schedule_lag_ms, 3),
                        "max_start_lag_ms": round(r.max_start_lag_ms, 3),
                        "status_counts": r.status_counts,
                        "overall": summarize(r.samples),
                        "per_endpoint": {
                            e: summarize(r.samples, e) for e in usable
                        },
                        "samples": [
                            {
                                "endpoint": s.endpoint,
                                "latency_ms": round(s.latency_ms, 1),
                                "status": s.status,
                                "offset_ms": round(s.offset_ms, 1),
                            }
                            for s in r.samples
                        ],
                    }
                    for r in results
                ],
            }
            out.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            print(f"\nwrote {out}")

        return 1 if failed else 0
    finally:
        if proc is not None:
            _terminate_tree(proc)
        if log is not None:
            log.close()
        if not args.keep and not args.base_url:
            shutil.rmtree(WORK, ignore_errors=True)
        elif args.keep and not args.base_url:
            print(f"kept logs and state under {WORK}")


if __name__ == "__main__":
    sys.exit(main())
