#!/usr/bin/env python
"""Minimal MCP stdio client for probing video-transcript servers (P0 spike).

This script is deliberately standalone: it starts a server as a child process,
performs the MCP handshake, prints the tool catalogue, and optionally calls a
single tool.  Keeping it generic lets us compare servers before writing any
production code.

Examples::

    .venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber --list
    .venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber --call check_dependencies
    .venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber \
        --call transcribe_video --args-json "{\"video_url\": \"https://www.bilibili.com/video/BV...\"}"

Add ``--command`` / ``--arg`` to try a server that is not in the presets.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# MCP servers routinely return emoji/Chinese; the default Windows console
# encoding (GBK) would crash while printing a successful result.
for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = PROJECT_ROOT / "storage" / "mcp_spike"

# Pinned on purpose: a spike that silently picks up a new major version tells
# us nothing about the version we would actually ship.
SERVER_PRESETS = {
    "transcriber": ("npx", ["-y", "video-transcriber-mcp@2.0.0"]),
    "bilibili": ("npx", ["-y", "@xzxzzx/bilibili-mcp@1.14.5"]),
}


def find_ffmpeg_dir() -> str | None:
    """Return a directory containing ffmpeg.exe, if one can be found."""
    found = shutil.which("ffmpeg")
    if found:
        return str(Path(found).parent)

    # winget installs into a versioned package directory that is not on PATH
    # until the shell is restarted.
    local = Path(os.environ.get("LOCALAPPDATA", ""))
    pattern = "Microsoft/WinGet/Packages/Gyan.FFmpeg*/**/bin/ffmpeg.exe"
    for candidate in local.glob(pattern):
        return str(candidate.parent)
    return None


def resolve_command(command: str, args: list[str]) -> tuple[str, list[str]]:
    """Make ``npx``/``npm`` runnable on Windows.

    ``npx`` is a ``.CMD`` shim; ``CreateProcess`` cannot execute it directly, so
    it has to go through ``cmd /c`` (quoted).  On POSIX this is a no-op.
    """
    exe = shutil.which(command) or command
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        return os.environ.get("COMSPEC", "cmd.exe"), ["/c", exe, *args]
    return exe, args


def build_env(
    ffmpeg_dir: str | None, extra_env: list[str] | None = None
) -> dict[str, str]:
    env = os.environ.copy()
    # The server shells out to yt-dlp/whisper-cli; neither is guaranteed to be
    # on the parent's PATH (pip puts yt-dlp in .venv/Scripts).
    prepend = [str(Path(sys.executable).parent)]
    if ffmpeg_dir:
        prepend.append(ffmpeg_dir)
        env.setdefault("FFMPEG_PATH", str(Path(ffmpeg_dir) / "ffmpeg.exe"))
    env["PATH"] = os.pathsep.join(prepend + [env.get("PATH", "")])

    for item in extra_env or []:
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"Invalid --env value (expected KEY=VALUE): {item!r}")
        env[key.strip()] = value
    return env


def tool_schema(tool) -> dict:
    """Read the input schema across MCP SDK versions.

    ``mcp`` 2.x exposes ``input_schema`` on the model while the wire format and
    older SDKs use ``inputSchema``.  The spike should work with either.
    """
    return getattr(tool, "input_schema", None) or getattr(tool, "inputSchema", None) or {}


def summarize_tool(tool) -> dict:
    schema = tool_schema(tool)
    return {
        "name": tool.name,
        "description": (tool.description or "").strip(),
        "required": schema.get("required", []),
        "properties": {
            key: {
                "type": value.get("type"),
                "description": (value.get("description") or "").strip(),
                "default": value.get("default"),
                "enum": value.get("enum"),
            }
            for key, value in (schema.get("properties") or {}).items()
        },
    }


def result_payload(result) -> dict:
    payload = {"isError": bool(getattr(result, "isError", False))}
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if structured is not None:
        payload["structuredContent"] = structured
    payload["content"] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if text is not None:
            payload["content"].append({"type": "text", "text": text})
            continue
        payload["content"].append(
            {"type": getattr(item, "type", "unknown"), "raw": repr(item)}
        )
    return payload


async def run(args: argparse.Namespace) -> int:
    if args.server and args.server not in SERVER_PRESETS:
        print(f"Unknown preset: {args.server}", file=sys.stderr)
        return 1

    if args.server:
        command, command_args = SERVER_PRESETS[args.server]
    else:
        command, command_args = args.command, args.arg or []

    if not command:
        print("Provide --server or --command.", file=sys.stderr)
        return 1

    ffmpeg_dir = args.ffmpeg_dir or find_ffmpeg_dir()
    if ffmpeg_dir:
        print(f"[spike] ffmpeg: {ffmpeg_dir}")
    else:
        print("[spike] WARNING: ffmpeg not found; ASR servers may fail")

    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = workdir / f"{args.server or 'custom'}-{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    exe, full_args = resolve_command(command, command_args)
    env = build_env(ffmpeg_dir, args.env)
    params = StdioServerParameters(command=exe, args=full_args, env=env, cwd=workdir)

    print(f"[spike] command: {exe} {' '.join(full_args)}")
    print(f"[spike] workdir: {run_dir}")

    report: dict = {
        "started_at": stamp,
        "preset": args.server,
        "command": [exe, *full_args],
        "workdir": str(run_dir),
    }
    log_path = run_dir / "server.stderr.log"

    with open(log_path, "w", encoding="utf-8") as errlog:
        async with stdio_client(params, errlog=errlog) as (read, write):
            async with ClientSession(read, write) as session:
                init_started = time.perf_counter()
                init = await session.initialize()
                report["initialize_ms"] = round(
                    (time.perf_counter() - init_started) * 1000, 1
                )
                report["initialize"] = init.model_dump(
                    by_alias=True, exclude_none=True
                )

                tools_started = time.perf_counter()
                catalogue = await session.list_tools()
                report["list_tools_ms"] = round(
                    (time.perf_counter() - tools_started) * 1000, 1
                )
                report["tools"] = [summarize_tool(t) for t in catalogue.tools]

                print(
                    f"[spike] server={report['initialize'].get('serverInfo', {})}"
                )
                print(f"[spike] tools ({len(catalogue.tools)}):")
                for tool in catalogue.tools:
                    required = ", ".join(tool_schema(tool).get("required", []))
                    print(f"  - {tool.name}({required})")

                if args.call:
                    arguments = {}
                    if args.args_json:
                        arguments = json.loads(args.args_json)
                    print(
                        f"[spike] call {args.call} args={json.dumps(arguments, ensure_ascii=False)}"
                    )
                    call_started = time.perf_counter()
                    result = await session.call_tool(
                        args.call,
                        arguments=arguments,
                        read_timeout_seconds=args.timeout,
                    )
                    elapsed = round(time.perf_counter() - call_started, 2)
                    payload = result_payload(result)
                    report["call"] = {
                        "tool": args.call,
                        "arguments": arguments,
                        "latency_s": elapsed,
                        "result": payload,
                    }
                    print(f"[spike] call finished in {elapsed}s")
                    print(json.dumps(payload, ensure_ascii=False, indent=2))

    report_path = run_dir / "report.json"
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[spike] report: {report_path}")
    print(f"[spike] server log: {log_path}")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", choices=sorted(SERVER_PRESETS))
    parser.add_argument("--command", help="Override the preset command")
    parser.add_argument(
        "--arg", action="append", help="Argument for --command (repeatable)"
    )
    parser.add_argument("--list", action="store_true", help="List tools (default)")
    parser.add_argument("--call", help="Tool name to call")
    parser.add_argument("--args-json", help="JSON object passed to --call")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--workdir", default=str(DEFAULT_WORKDIR))
    parser.add_argument("--ffmpeg-dir", help="Directory containing ffmpeg.exe")
    parser.add_argument(
        "--env",
        action="append",
        help="Extra environment variable for the server (repeatable, KEY=VALUE)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(run(parse_args())))
