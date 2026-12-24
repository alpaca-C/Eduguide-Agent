#!/usr/bin/env python
"""Transparent proxy that records raw MCP JSON-RPC traffic.

MCP over stdio is just newline-delimited JSON-RPC 2.0.  This proxy sits between
a client and a server, forwards every message untouched, and writes one JSON
line per message to a log file.  Useful for seeing what the SDK actually sends
without instrumenting the client.

Usage::

    python scripts/mcp_trace_proxy.py --log trace.jsonl -- npx -y some-server

The log has one entry per message::

    {"n": 1, "dir": "client->server", "raw": "...", "json": {...}}

``json`` is present when the line parses; ``raw`` is always kept so malformed
or non-JSON output is visible too.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path


def resolve(command: str, args: list[str]) -> list[str]:
    """Return an argv that Windows can actually spawn (``npx`` is a .CMD)."""
    exe = shutil.which(command) or command
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        return [os.environ.get("COMSPEC", "cmd.exe"), "/c", exe, *args]
    return [exe, *args]


def main() -> int:
    argv = sys.argv[1:]
    if "--" not in argv:
        print(
            "usage: mcp_trace_proxy.py --log FILE -- COMMAND [ARGS...]",
            file=sys.stderr,
        )
        return 2
    sep = argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    opts = parser.parse_args(argv[:sep])

    command = argv[sep + 1 :]
    if not command:
        print("missing server command after --", file=sys.stderr)
        return 2

    log_path = Path(opts.log).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_file = open(log_path, "w", encoding="utf-8")
    lock = threading.Lock()
    state = {"n": 0}

    def record(direction: str, raw: bytes) -> None:
        text = raw.decode("utf-8", "replace").rstrip("\r\n")
        if not text:
            return
        with lock:
            state["n"] += 1
            entry: dict = {"n": state["n"], "dir": direction, "raw": text}
            try:
                entry["json"] = json.loads(text)
            except json.JSONDecodeError:
                pass
            log_file.write(json.dumps(entry, ensure_ascii=False) + "\n")
            log_file.flush()

    proc = subprocess.Popen(
        resolve(command[0], command[1:]),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,  # the client's errlog stays the server's stderr
    )

    def pump_client_to_server() -> None:
        assert proc.stdin is not None
        for raw in iter(sys.stdin.buffer.readline, b""):
            record("client->server", raw)
            try:
                proc.stdin.write(raw)
                proc.stdin.flush()
            except (BrokenPipeError, OSError):
                break
        try:
            proc.stdin.close()
        except OSError:
            pass

    threading.Thread(target=pump_client_to_server, daemon=True).start()

    assert proc.stdout is not None
    for raw in iter(proc.stdout.readline, b""):
        record("server->client", raw)
        sys.stdout.buffer.write(raw)
        sys.stdout.buffer.flush()

    code = proc.wait()
    log_file.close()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
