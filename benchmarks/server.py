"""Launch a local disposable copy, without inheriting app credentials or databases."""

import asyncio
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

import httpx
import psutil

ROOT = Path(__file__).resolve().parents[1]


def environment(options, secret):
    allowed = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "HOME",
        "USERPROFILE",
        "TEMP",
        "TMP",
        "TMPDIR",
        "APPDATA",
        "LOCALAPPDATA",
        "PROGRAMDATA",
        "LANG",
        "LD_LIBRARY_PATH",
        "CUDA_VISIBLE_DEVICES",
        "SYSTEMDRIVE",
        "PATHEXT",
        "COMSPEC",
    }
    env = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    env.update(
        BENCH_SECRET=secret,
        AUTH_ENABLED="true",
        LLM_API_KEY="offline",
        LLM_BASE_URL="http://127.0.0.1:1",
        LLM_MODEL_ID="offline",
        EPISODIC_ENABLE_CHROMA="false",
        MONITORING_ENABLED="false",
        HF_HUB_OFFLINE="1",
        ANONYMIZED_TELEMETRY="False",
        PYTHONUTF8="1",
        PYTHONNOUSERSITE="1",
        NO_PROXY="127.0.0.1,localhost",
    )
    if "query_cache_size" in options:
        env["QUERY_EMBEDDING_CACHE_SIZE"] = str(options["query_cache_size"])
    if options.get("offload"):
        env["RAG_EXECUTOR_WORKERS"] = "1"
    if options.get("bounded"):
        for option, key in (("queue_size", "RAG_QUEUE_SIZE"), ("queue_timeout", "RAG_QUEUE_TIMEOUT_S")):
            if options.get(option) is not None:
                env[key] = str(options[option])
    if options["live"]:
        for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL_ID"):
            value = os.environ.get("BENCH_" + name)
            if not value:
                raise ValueError(f"--live requires BENCH_{name}")
            env[name] = value
    for option, key in [("embedding", "EMBEDDING_MODEL_PATH"), ("reranker", "CE_MODEL")]:
        if options[option]:
            env[key] = options[option]
    return env


@asynccontextmanager
async def server(options):
    secret = secrets.token_urlsafe(24)
    env = environment(options, secret)
    with tempfile.TemporaryDirectory(prefix="eduguide-bench-") as directory:
        root = Path(directory)
        for pkg in ("src", "benchmarks"):
            shutil.copytree(
                ROOT / pkg, root / pkg, ignore=shutil.ignore_patterns("__pycache__", ".env*", "*.db", "*.log")
            )
        (root / ".benchmark-sandbox").write_text(json.dumps(options), encoding="utf-8")
        with (root / "log").open("wb") as log:
            proc = subprocess.Popen(
                [sys.executable, "-m", "benchmarks.target"],
                cwd=root,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                deadline = perf_counter() + options["startup_timeout"]
                while not (root / "port").exists():
                    if proc.poll() is not None:
                        tail = (root / "log").read_text(encoding="utf-8", errors="replace")[-1600:]
                        raise RuntimeError("Target failed to start: " + tail.replace(env["LLM_API_KEY"], "***"))
                    if perf_counter() > deadline:
                        raise TimeoutError("Target startup timed out")
                    await asyncio.sleep(0.15)
                port, worker = (root / "port").read_text(encoding="ascii").split()
                limit = max([*options["concurrency"], options["max_inflight"]])
                async with httpx.AsyncClient(
                    base_url=f"http://127.0.0.1:{port}",
                    trust_env=False,
                    headers={"X-Bench-Key": secret},
                    timeout=options["timeout"],
                    limits=httpx.Limits(max_connections=limit, max_keepalive_connections=limit),
                ) as client:
                    while True:
                        try:
                            setup = (await client.get("/_bench/setup")).raise_for_status().json()
                            break
                        except httpx.ConnectError:
                            if proc.poll() is not None or perf_counter() > deadline:
                                raise
                            await asyncio.sleep(0.1)
                    login = await client.post("/api/auth/login", json={"username": "benchmark", "password": secret})
                    if login.status_code != 200:
                        raise RuntimeError(f"Benchmark account login failed (HTTP {login.status_code})")
                    # Windows venv python.exe can be a tiny redirector process.
                    yield client, int(worker), setup["quiz"], root / "trace.jsonl"
            finally:
                if proc.poll() is None:
                    children = psutil.Process(proc.pid).children(recursive=True)
                    for child in children:
                        try:
                            child.terminate()
                        except psutil.NoSuchProcess:
                            pass
                    proc.terminate()
                    try:
                        proc.wait(timeout=6)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    _, alive = psutil.wait_procs(children, timeout=3)
                    for child in alive:
                        child.kill()
                    psutil.wait_procs(alive, timeout=3)
