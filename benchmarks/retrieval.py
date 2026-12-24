"""Reproducible cache and event-loop baseline for the frozen textbook dataset."""

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import random
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import httpx

from .__main__ import revision
from .client import monitor
from .report import attach_traces, distribution, write_csv
from .server import ROOT, server

LEVELS = (1, 5, 10, 20, 50)
SHARES = (0, 20, 50, 80, 100)
SIZE = 60
HEALTH_HZ = 3


def sequence(seed, repeat, hot_share):
    # Identical question order across levels. A rotating, primed hot question
    # replaces a nested subset of the 60 otherwise unique questions.
    pool = list(range(71))
    rng = random.Random(seed + repeat)
    rng.shuffle(pool)
    hot = pool.pop()
    pool = pool[:SIZE]
    for i in rng.sample(range(SIZE), SIZE * hot_share // 100):
        pool[i] = hot
    return hot, pool


def matrix(seed, rounds):
    rng = random.Random(seed)
    cells = [(c, share) for c in LEVELS for share in SHARES]
    for i in range(rounds):
        rng.shuffle(cells)
        for c, share in cells:
            yield i, c, share


async def request(client, i, query, due, active, warm=False):
    case = "health" if query is None else "dense"
    rid = f"{case}-{i}"
    path = "/api/health" if query is None else f"/_bench/dense/{query}"
    headers = {"x-bench-case": case, "x-bench-id": ("warm-" if warm else "") + rid, "x-bench-seq": str(i)}
    start = perf_counter()
    row = {"case": case, "id": rid, "query": query, "error": None, "lag_ms": round((start - due) * 1000, 3)}
    if query is None:
        headers["connection"] = "close"
    active[case] += 1
    active["peak"] = max(active["peak"], active["dense"])
    try:
        # Allow the server to report both queue and execution deadlines first.
        async with asyncio.timeout(75):
            response = await client.get(path, headers=headers)
            row["status"] = response.status_code
            response.raise_for_status()
            data = response.json()
            if query is None:
                if data.get("status") != "ok":
                    row["error"] = "health"
            else:
                row.update(order=data["order"], hit=data["hit"], queue_ms=data.get("queue_ms"))
                if len(set(row["order"])) != 5:
                    row["error"] = "invalid_hits"
    except httpx.HTTPStatusError as exc:
        row["error"] = type(exc).__name__
        if query is not None and exc.response.status_code in (429, 504):
            try:
                detail = exc.response.json().get("detail")
                if detail in ("queue_full", "queue_timeout", "execution_timeout"):
                    row["error"] = detail
            except (ValueError, AttributeError):
                pass
    except (TimeoutError, httpx.HTTPError, ValueError, KeyError) as exc:
        row["error"] = type(exc).__name__
    finally:
        active[case] -= 1
    finish = perf_counter()
    row.update(latency_ms=round((finish - start) * 1000, 3), scheduled_ms=round((finish - due) * 1000, 3))
    return row


async def measure(client, pid, trace_path, directory, level, queries, idle=0):
    directory.mkdir()
    active = {"health": 0, "dense": 0, "peak": 0}
    events, samples, checks = [], [], []
    stop = asyncio.Event()
    offset = trace_path.stat().st_size
    (await client.post("/_bench/begin")).raise_for_status()
    watcher = asyncio.create_task(monitor(pid, stop, samples))
    start = perf_counter()
    queue = iter(enumerate(queries))

    async def worker():
        for i, q in queue:
            events.append(await request(client, i, q, perf_counter(), active))

    async def probe():
        i = 0
        # Schedule independently of search completions. Keep 128 spare sockets
        # so long stalls are visible, not hidden by a serial health client.
        while not stop.is_set():
            due = start + i / HEALTH_HZ
            if active["health"] >= 128:
                raise RuntimeError("Probe backlog exceeds 128")
            checks.append(asyncio.create_task(request(client, i, None, due, active)))
            i += 1
            try:
                await asyncio.wait_for(stop.wait(), max(0, start + i / HEALTH_HZ - perf_counter()))
            except TimeoutError:
                pass

    probe_task = asyncio.create_task(probe())
    if idle:
        await asyncio.sleep(idle)
    else:
        await asyncio.gather(*(worker() for _ in range(level)))
    wall = perf_counter() - start
    stop.set()
    await probe_task
    await watcher
    events.extend(await asyncio.gather(*checks))
    lag = (await client.post("/_bench/end", headers={"connection": "close"})).raise_for_status().json()["lag"]
    # Collect only this cell's trace bytes. IDs restart within each cell.
    with trace_path.open("rb") as source:
        source.seek(offset)
        traces = directory / "traces.tmp"
        traces.write_bytes(source.read())
    attach_traces(events, traces, False)
    traces.unlink()
    if any(r["error"] for r in events):
        dump(directory / "errors.json", [r for r in events if r["error"]])
    events.sort(key=lambda r: (r["case"], int(r["id"].split("-")[1])))
    write_csv(directory / "resources.csv", samples)
    (directory / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in events), encoding="utf-8")
    dump(directory / "loop.json", lag)
    dense = [r for r in events if r["case"] == "dense" and not r["error"]]
    health = [r for r in events if r["case"] == "health" and not r["error"]]
    stages = {
        k: distribution(t for r in dense for t in r["spans"].get(k, []))
        for k in ("encode", "embedding", "chroma", "dense", "retrieve", "server")
    }
    # Aggregate process CPU time instead of giving a short last interval equal weight.
    elapsed = cpu = 0
    for s in samples:
        cpu += s["target_cpu_pct"] * (s["offset_ms"] - elapsed)
        elapsed = s["offset_ms"]
    result = dict(
        wall=wall,
        concurrency=level,
        peak=active["peak"],
        n=len(dense),
        probes=len(health),
        failed=len(queries) - len(dense),
        failed_probes=len(checks) - len(health),
        rps=round(len(dense) / wall, 4),
        stages=stages,
        latency=distribution(r["latency_ms"] for r in dense),
        health=distribution(r["latency_ms"] for r in health),
        schedule=distribution(r["lag_ms"] for r in health),
        loop=distribution(lag),
        cpu=round(cpu / elapsed, 2),
        rss=max(s["target_rss_mib"] for s in samples),
        hits=sum(r["hit"] for r in dense),
    )
    dump(directory / "summary.json", result)
    return result


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


async def main(args):
    base = args.output.resolve()
    data = ROOT / "data/eval"
    model = ROOT / "models/qwen3-embedding"
    steps = list(matrix(args.seed, args.rounds))
    config = dict(
        embedding=str(model),
        reranker=None,
        retrieval_snapshot=str(data),
        query_cache_size=0 if args.version == "V0" else 1024,
        offload=args.version in ("V2-async", "V3-bounded"),
        bounded=args.version == "V3-bounded",
        queue_size=args.queue_size,
        queue_timeout=args.queue_timeout,
        live=False,
        timeout=75,
        startup_timeout=240,
        concurrency=list(LEVELS),
        max_inflight=180,
    )
    manifest = dict(
        commit=revision(),
        version=args.version,
        seed=args.seed,
        rounds=args.rounds,
        model=model.name,
        model_digest=sha(model / "model.safetensors"),
        dataset={name: sha(data / name) for name in ("chunks_db.txt", "eval_rapidocr.json")},
        started=datetime.now(timezone.utc).isoformat(),
        python=platform.python_version(),
        platform=platform.platform(),
        logical_cores=os.cpu_count(),
        steps=steps,
        packages={
            k: importlib.metadata.version(k)
            for k in ("torch", "chromadb", "sentence-transformers", "httpx", "psutil", "transformers")
        },
        workload={"size": SIZE, "health_hz": HEALTH_HZ, "timer_ms": 20, "top_k": 5},
    )
    base.mkdir(parents=True)
    dump(base / "manifest.json", manifest)
    print("Starting", base, flush=True)
    async with server(config) as (client, pid, _, trace):
        setup = (await client.get("/_bench/setup")).raise_for_status().json()
        if setup["query_cache_size"] != config["query_cache_size"]:
            raise RuntimeError("Unexpected query cache capacity")
        manifest.update(setup)
        if setup["offload"] != config["offload"]:
            raise RuntimeError("Unexpected retrieval execution mode")
        dump(base / "manifest.json", manifest)
        print(setup, flush=True)
        await measure(client, pid, trace, base / "idle", 0, [], idle=15)
        active = {"health": 0, "dense": 0, "peak": 0}
        for q in range(4):
            row = await request(client, q, q, perf_counter(), active, True)
            if row["error"]:
                raise RuntimeError(str(row))
        for j, (i, c, share) in enumerate(steps, 1):
            hot, queries = sequence(args.seed, i, share)
            label = f"run{i + 1}-c{c:02d}-hot{share:03d}"
            (await client.post("/_bench/reset-cache")).raise_for_status()
            prime = await request(client, j, hot, perf_counter(), active, True)
            if prime["error"]:
                raise RuntimeError(str(prime))
            result = await measure(client, pid, trace, base / label, c, queries)
            if config["bounded"] and result["failed"]:
                recovery = await request(client, j, queries[0], perf_counter(), active, True)
                dump(base / label / "recovery.json", recovery)
            enc = result["stages"]["encode"].get("n", 0)
            print(
                f"{j}/{len(steps)} {label} RPS {result['rps']:.2f}, P95 {result['latency'].get('p95', 0):.1f}ms, "
                f"health {result['health'].get('p95', 0):.1f}ms, encode {enc}, errors={result['failed']}/{result['failed_probes']}",
                flush=True,
            )
            expected = sum(args.version == "V0" or q != hot for q in queries)
            if not result["failed"] and (enc != expected or result["stages"]["chroma"].get("n") != len(queries)):
                raise RuntimeError("Unexpected query cache activity or Chroma call count")
        await measure(client, pid, trace, base / "idle-after", 0, [], idle=15)
    manifest["finished"] = datetime.now(timezone.utc).isoformat()
    dump(base / "manifest.json", manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2401)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--version", choices=("V0", "V1", "V2-async", "V3-bounded"), default="V0")
    parser.add_argument("--queue-size", type=int, help="Override V3 waiting slots, including zero")
    parser.add_argument("--queue-timeout", type=float, help="Override V3 queue wait in seconds (max 10)")
    args = parser.parse_args()
    if (args.queue_size is not None or args.queue_timeout is not None) and args.version != "V3-bounded":
        parser.error("Queue options require --version V3-bounded")
    if args.queue_size is not None and args.queue_size < 0:
        parser.error("Queue size must be non-negative")
    if args.queue_timeout is not None and not 0.001 <= args.queue_timeout <= 10:
        parser.error("Queue timeout must be between 0.001 and 10 s to fit the benchmark client timeout")
    if args.rounds < 1:
        parser.error("rounds must be positive")
    asyncio.run(main(args))
