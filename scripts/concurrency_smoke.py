"""Multi-worker concurrency smoke test.

Starts the real app with N uvicorn workers (via ``src/main.py``), probes a
set of cheap read-only endpoints, then fires a fixed-size concurrent load and
reports status codes plus latency percentiles.  Exits non-zero if the app
fails to start or any request fails.

Usage::

    python scripts/concurrency_smoke.py
    python scripts/concurrency_smoke.py --workers 4 --requests 1200 --concurrency 32
    python scripts/concurrency_smoke.py --keep     # leave logs under .tmp_concurrency/

On Windows multi-worker mode runs each worker as a separate process behind a
local TCP proxy (see ``src/main.py``); on other platforms uvicorn's own
``--workers`` is used.  Either way every request is a fresh connection, so
round-robin distribution is exercised.
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / ".tmp_concurrency"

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


def _wait_ready(base: str, proc: subprocess.Popen, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            with urllib.request.urlopen(base + "/api/health", timeout=1) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _request(url: str) -> tuple[object, float]:
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            r.read()
            code = r.status
    except urllib.error.HTTPError as exc:
        exc.read()
        code = exc.code
    except Exception as exc:  # noqa: BLE001 - report, don't crash the load
        code = type(exc).__name__
    return code, (time.perf_counter() - start) * 1000


def _terminate_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # TerminateProcess skips finally blocks, and uvicorn workers/chroma are
        # grandchildren; taskkill /T is the reliable way to take down the tree.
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--requests", type=int, default=720,
                        help="total requests (rounded up to a multiple of --concurrency)")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--port", type=int, default=7891)
    parser.add_argument("--chroma-port", type=int, default=8152)
    parser.add_argument("--timeout", type=float, default=180.0,
                        help="seconds to wait for the app to answer /api/health")
    parser.add_argument("--keep", action="store_true",
                        help="keep .tmp_concurrency/ (logs + isolated chroma)")
    args = parser.parse_args()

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
    log = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable, "src/main.py",
            "--host", "127.0.0.1", "--port", str(args.port),
            "--workers", str(args.workers),
            "--chroma-port", str(args.chroma_port),
        ],
        cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{args.port}"
    failed = False
    try:
        if not _wait_ready(base, proc, args.timeout):
            print(f"app did not become ready; see {log_path}")
            return 1
        time.sleep(2.0)  # let every worker finish importing

        print("== probe ==")
        usable: list[str] = []
        for path in ENDPOINTS:
            code, ms = _request(base + path)
            print(f"{str(code):>3} {ms:8.1f}ms {path}")
            if code == 200:
                usable.append(path)
        if not usable:
            print("no endpoint returned 200")
            return 1

        per_thread = max(1, (args.requests + args.concurrency - 1) // args.concurrency)
        total = per_thread * args.concurrency
        print(f"\n== load: {total} requests, {args.concurrency} concurrent ==")

        barrier = threading.Barrier(args.concurrency)
        latencies: list[float] = []
        codes: dict[object, int] = {}
        lock = threading.Lock()
        order = iter(range(total))

        def worker() -> None:
            local: list[float] = []
            mine: dict[object, int] = {}
            barrier.wait()
            for _ in range(per_thread):
                with lock:
                    index = next(order)
                code, ms = _request(base + usable[index % len(usable)])
                local.append(ms)
                mine[code] = mine.get(code, 0) + 1
            with lock:
                latencies.extend(local)
                for key, count in mine.items():
                    codes[key] = codes.get(key, 0) + count

        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(lambda _: worker(), range(args.concurrency)))
        wall = time.perf_counter() - start

        latencies.sort()

        def pct(p: float) -> float:
            return latencies[min(len(latencies) - 1, int(len(latencies) * p / 100))]

        ok = codes.get(200, 0)
        failed = ok != total
        print(f"codes: {codes}")
        print(f"wall: {wall:.2f}s  throughput: {total / wall:.1f} req/s")
        print(
            f"latency ms: min {latencies[0]:.1f}  p50 {pct(50):.1f}  "
            f"p95 {pct(95):.1f}  p99 {pct(99):.1f}  max {latencies[-1]:.1f}  "
            f"mean {statistics.mean(latencies):.1f}"
        )

        log.flush()
        text = log_path.read_text(encoding="utf-8", errors="replace")
        startups = text.count("Application startup complete")
        tracebacks = text.count("Traceback (most recent call last)")
        winerror = "WinError 10022" in text
        print(f"\nworker startups: {startups}/{args.workers}")
        print(f"tracebacks: {tracebacks}  WinError 10022: {winerror}")
        if startups < args.workers or tracebacks or winerror:
            failed = True
        return 1 if failed else 0
    finally:
        _terminate_tree(proc)
        log.close()
        if not args.keep:
            shutil.rmtree(WORK, ignore_errors=True)
        else:
            print(f"kept logs and state under {WORK}")


if __name__ == "__main__":
    sys.exit(main())
