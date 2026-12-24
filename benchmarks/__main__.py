"""Run isolated load steps or compare two matching runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from .client import Driver, drive, monitor
from .report import attach_traces, comparison, save_report, save_step
from .scenarios import CHATS, GROUPS, select
from .server import ROOT, server


def args_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--scenario", default="all", help="Group or comma-separated cases; repeat a case to weight it")
    p.add_argument("--list", action="store_true", help="Print available workloads and exit")
    load = p.add_mutually_exclusive_group()
    load.add_argument("--concurrency", help="Concurrent clients per step, e.g. 1,4,16 (default 2)")
    load.add_argument("--rates", help="Offered requests/second per step, e.g. 5,20,50")
    p.add_argument("--requests", type=int, default=26, help="Total requests per closed-loop step")
    p.add_argument("--duration", type=float, default=15, help="Seconds per open-loop step")
    p.add_argument("--max-inflight", type=int, default=32, help="Open-loop cap; excess arrivals are dropped")
    p.add_argument("--warmup", type=int, default=1, help="Unmeasured requests per distinct case per step")
    p.add_argument("--timeout", type=float, default=30, help="Total deadline per request in seconds")
    p.add_argument("--startup-timeout", type=float, default=180)
    p.add_argument("--chunks", type=int, default=64, help="Number of seed chunks")
    p.add_argument("--paragraphs", type=int, default=48, help="Paragraphs per synthetic upload or document")
    p.add_argument("--pdf-pages", type=int, default=0, help="Use a generated text PDF for parse/index (0 uses TXT)")
    p.add_argument("--reply-chars", type=int, default=27, help="Mock answer length in characters, including SSE pacing")
    p.add_argument("--delay-ms", type=float, default=40, help="Simulated wait per model call")
    p.add_argument("--fail-every", type=int, default=0, help="Inject model errors every Nth arrival, 0 disables")
    p.add_argument("--live", action="store_true", help="Use paid provider configured through BENCH_LLM_*")
    p.add_argument("--embedding", type=Path, help="Local embedding model directory instead of synthetic vectors")
    p.add_argument("--reranker", type=Path, help="Local cross-encoder directory; disabled by default")
    p.add_argument("--max-error-rate", type=float, default=0, help="Per-case upper bound, 0 to 1")
    p.add_argument("--p95-ms", type=float, help="Optional per-case maximum P95")
    p.add_argument("--output", type=Path, help="New output directory (must not already exist)")
    p.add_argument("--baseline", type=Path, help="Compare this run with a prior output directory")
    p.add_argument(
        "--compare", type=Path, nargs=2, metavar=("BEFORE", "AFTER"), help="Only compare saved runs, no traffic"
    )
    return p


def settings(args):
    options = {k: v for k, v in vars(args).items() if k not in ("compare", "baseline", "output", "list")}
    cases = select(args.scenario)
    if args.pdf_pages < 0 or args.reply_chars < 1:
        raise ValueError("Expected non-negative page count and positive reply length")
    if args.pdf_pages and not set(cases).intersection({"parse", "index"}):
        raise ValueError("--pdf-pages only applies to parse and index")
    rates = [float(x) for x in args.rates.split(",")] if args.rates is not None else []
    levels = [int(x) for x in (args.concurrency or "2").split(",")] if not rates else []
    steps = rates or levels
    if len(set(steps)) != len(steps) or not all(math.isfinite(n) and n > 0 for n in steps):
        raise ValueError("Load levels must be positive, unique and finite")
    for name in ("requests", "duration", "max_inflight", "timeout", "startup_timeout", "paragraphs", "chunks"):
        if not math.isfinite(options[name]) or options[name] <= 0:
            raise ValueError(name + " must be positive and finite")
    if args.chunks < 4 or min(args.fail_every, args.warmup, args.delay_ms) < 0 or not math.isfinite(args.delay_ms):
        raise ValueError("Need >= 4 chunks and non-negative warmup, delay and fault interval")
    if not 0 <= args.max_error_rate <= 1 or (args.p95_ms is not None and not 0 < args.p95_ms < math.inf):
        raise ValueError("Invalid error or latency threshold")
    total = sum(math.ceil(r * args.duration) for r in rates) if rates else args.requests * len(levels)
    if (min(math.ceil(r * args.duration) for r in rates) if rates else args.requests) < len(cases):
        raise ValueError("Increase requests or duration to cover the full scenario mix")
    if args.live:
        if not set(cases).intersection(CHATS):
            raise ValueError("--live requires a chat scenario")
        if args.fail_every or total + len(steps) * args.warmup * len(set(cases)) > 50:
            raise ValueError("Live mode allows at most 50 requests including warmup, without fault injection")
    for name in ("embedding", "reranker"):
        path = options[name]
        if path is not None:
            if not path.is_dir():
                raise ValueError(f"Local {name} directory not found")
            options[name] = str(path.resolve())
    options.update(concurrency=levels, rates=rates, cases=cases)
    return options


def revision():
    try:

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()

        return git("rev-parse", "--short", "HEAD") + (
            "+dirty" if git("status", "--porcelain", "--", "src", "benchmarks") else ""
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


async def execute(options, root, baseline):
    # New process per step: never reuse sessions, indexes, warm caches or uploaded files across levels.
    cases = options["cases"]
    public = dict(options)
    for name in ("embedding", "reranker"):
        if public[name]:
            public[name] = Path(public[name]).name
    public["model"] = os.environ.get("BENCH_LLM_MODEL_ID") if options["live"] else "fixture"
    report = {
        "commit": revision(),
        "platform": f"{platform.system()} / Python {platform.python_version()}",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "options": public,
        "runs": [],
    }
    if baseline:
        comparison({**baseline, "runs": []}, report)
    root.mkdir(parents=True, exist_ok=False)
    print(f"Output: {root.resolve()}", flush=True)
    for level in options["rates"] or options["concurrency"]:
        rate = level if options["rates"] else None
        step = f"rps-{level}" if rate else f"clients-{level}"
        print(f"{step}: starting isolated backend", flush=True)
        async with server(options) as (client, pid, quiz, trace):
            driver = Driver(client, quiz, options)
            for seq, case in enumerate(list(dict.fromkeys(cases)) * options["warmup"], 1):
                row = await driver.one(seq, case, perf_counter(), warmup=True)
                if row["error"]:
                    raise RuntimeError(f"Warmup {case} failed: {row['error']}")
            stop, series = asyncio.Event(), []
            monitor_task = asyncio.create_task(monitor(pid, stop, series))
            await asyncio.sleep(0)
            try:
                rows, wall, peak = await drive(driver, cases, level, rate, options)
            finally:
                stop.set()
                await monitor_task
            # The last ASGI response can arrive just before its trace is flushed.
            await asyncio.sleep(0.05)
            attach_traces(rows, trace, options["live"])
        run = save_step(root / step, step, rows, wall, peak, series, cases, options)
        report["runs"].append(run)
        save_report(root, report)
        m = run["overall"]
        print(
            f"{step}: {m['success']}/{m['offered']} OK, {m['success_rps']} successful req/s, "
            f"P95 {m['latency_ms'].get('p95', 'n/a')} ms, errors={m['errors']}",
            flush=True,
        )
    if baseline:
        save_report(root, report, baseline)
    return int(any(r["violations"] for r in report["runs"]))


def read_report(path):
    return json.loads((path / "summary.json").read_text(encoding="utf-8"))


def main(argv=None):
    parser = args_parser()
    args = parser.parse_args(argv)
    if args.list:
        for key, values in GROUPS.items():
            print(key, ", ".join(values))
        return 0
    try:
        if args.compare:
            print("\n".join(comparison(*map(read_report, args.compare))))
            return 0
        options = settings(args)
        root = args.output or ROOT / "data" / "benchmarks" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        baseline = read_report(args.baseline) if args.baseline else None
        return asyncio.run(execute(options, root, baseline))
    except (ValueError, RuntimeError, OSError, KeyError, httpx.HTTPError) as exc:
        print(f"Benchmark failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
