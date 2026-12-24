# Document QA System -- FastAPI + Frontend

from __future__ import annotations

import os as _os
# PaddleOCR + PaddlePaddle 2.6 compatibility with protobuf >= 4.x
_os.environ.setdefault("PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION", "python")
_os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import asyncio
import itertools
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
load_dotenv(PROJECT_ROOT / ".env")

from src.config import Configuration


def _port_open(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def _chroma_binary() -> str:
    candidate = Path(sys.executable).with_name(
        "chroma.exe" if os.name == "nt" else "chroma"
    )
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("chroma")
    if found:
        return found
    raise RuntimeError(
        "需要 Chroma 服务模式，但找不到 chroma 可执行文件。"
        "请运行 `pip install chromadb` 或设置 CHROMA_SERVER_URL。"
    )


def _ensure_chroma_server(port: int):
    """Start a local Chroma server for multi-worker mode.

    Chroma's embedded PersistentClient is single-process: several uvicorn
    workers opening the same directory concurrently corrupt/lose data.  The
    server owns the files; workers connect over HTTP.
    """
    configured = os.environ.get("CHROMA_SERVER_URL", "").strip()
    if configured:
        return None
    if _port_open("127.0.0.1", port):
        os.environ["CHROMA_SERVER_URL"] = f"http://127.0.0.1:{port}"
        print(f"[chroma] using existing server on 127.0.0.1:{port}")
        return None

    chroma_dir = Path(
        os.environ.get("CHROMA_PERSIST_DIR", "").strip()
        or (PROJECT_ROOT / "data" / "chroma")
    )
    chroma_dir.mkdir(parents=True, exist_ok=True)
    log_dir = PROJECT_ROOT / "storage" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "chroma-server.log"
    log_file = open(log_path, "a", encoding="utf-8")
    env = {**os.environ, "ANONYMIZED_TELEMETRY": "False"}
    proc = subprocess.Popen(
        [
            _chroma_binary(), "run",
            "--path", str(chroma_dir),
            "--host", "127.0.0.1",
            "--port", str(port),
        ],
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
    )
    print(f"[chroma] starting server on 127.0.0.1:{port} (log: {log_path})")
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(
                f"Chroma 服务启动失败（退出码 {proc.returncode}），"
                f"请查看 {log_path}"
            )
        if _port_open("127.0.0.1", port):
            os.environ["CHROMA_SERVER_URL"] = f"http://127.0.0.1:{port}"
            return proc
        time.sleep(0.25)
    proc.terminate()
    raise RuntimeError(f"Chroma 服务在 60 秒内未就绪，请查看 {log_path}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ports(ports: list[int], timeout: float = 90.0) -> None:
    deadline = time.monotonic() + timeout
    for port in ports:
        while time.monotonic() < deadline:
            if _port_open("127.0.0.1", port):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"worker on 127.0.0.1:{port} did not start")


async def _pipe(reader, writer) -> None:
    try:
        while True:
            data = await reader.read(65536)
            if not data:
                break
            writer.write(data)
            await writer.drain()
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError):
        pass
    finally:
        try:
            writer.close()
        except Exception:
            pass


async def _serve_cluster(host: str, port: int, backends: list[tuple[str, int]]):
    counter = itertools.count()

    async def handle(client_reader, client_writer):
        backend = backends[next(counter) % len(backends)]
        try:
            backend_reader, backend_writer = await asyncio.open_connection(*backend)
        except OSError:
            client_writer.close()
            return
        await asyncio.gather(
            _pipe(client_reader, backend_writer),
            _pipe(backend_reader, client_writer),
        )

    server = await asyncio.start_server(handle, host, port)
    addrs = ", ".join(str(sock.getsockname()) for sock in server.sockets or [])
    print(f"[cluster] listening on {addrs} -> {backends}")
    async with server:
        await server.serve_forever()


def _run_windows_workers(host: str, port: int, workers: int) -> None:
    """Run N single-process uvicorn servers behind a tiny TCP proxy.

    uvicorn's own ``--workers`` passes one shared listening socket to every
    child.  On Windows a second ``sock.listen()`` on that socket returns
    WSAEINVAL (WinError 10022) often enough to make the flag unreliable.
    Separate processes on private ports, plus a byte-level proxy, give real
    multi-process serving without that race.  SSE is unaffected because the
    proxy only forwards bytes.
    """
    ports = [_free_port() for _ in range(workers)]
    env = {**os.environ, "PYTHONPATH": str(PROJECT_ROOT)}
    children: list[subprocess.Popen] = []
    try:
        for internal in ports:
            children.append(subprocess.Popen(
                [
                    sys.executable, "-m", "uvicorn", "src.api:app",
                    "--host", "127.0.0.1", "--port", str(internal),
                    "--log-level", "info",
                ],
                cwd=str(PROJECT_ROOT), env=env,
            ))
        _wait_ports(ports)
        print(f"[cluster] {workers} workers ready on {ports}")
        asyncio.run(_serve_cluster(host, port, [
            ("127.0.0.1", p) for p in ports
        ]))
    except KeyboardInterrupt:
        pass
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


def main():
    parser = argparse.ArgumentParser(description="Document QA System - FastAPI Backend")
    parser.add_argument("--host", default="127.0.0.1", help="Host to bind")
    parser.add_argument("--port", type=int, default=7860, help="Port to bind")
    parser.add_argument("--workers", type=int, default=1,
                        help="uvicorn worker processes (requires a Chroma server)")
    parser.add_argument("--chroma-port", type=int, default=8001,
                        help="local Chroma server port used when --workers > 1")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    args = parser.parse_args()

    config = Configuration.from_env()
    if not config.llm_api_key or "placeholder" in config.llm_api_key:
        print("未配置 LLM_API_KEY：请复制 .env.example 为 .env，并填入可用的 API Key。")
        sys.exit(1)
    if args.workers > 1 and args.reload:
        print("--reload and --workers > 1 cannot be combined")
        sys.exit(2)

    chroma_proc = None
    if args.workers > 1:
        chroma_proc = _ensure_chroma_server(args.chroma_port)

    import uvicorn
    try:
        if args.workers > 1 and os.name == "nt":
            _run_windows_workers(args.host, args.port, args.workers)
        else:
            uvicorn.run(
                "src.api:app",
                host=args.host,
                port=args.port,
                workers=args.workers,
                reload=args.reload,
                log_level="info",
            )
    finally:
        if chroma_proc is not None:
            chroma_proc.terminate()
            try:
                chroma_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                chroma_proc.kill()


if __name__ == "__main__":
    main()
