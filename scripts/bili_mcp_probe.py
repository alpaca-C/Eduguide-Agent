#!/usr/bin/env python
"""Call bilibili-mcp tools using credentials saved by the web login.

Unlike ``spike_mcp_client.py`` this never takes cookie values on the command
line: it reads ``storage/secrets/bilibili.json`` and passes them to the MCP
server through its environment.

Examples::

    python scripts/bili_mcp_probe.py --list
    python scripts/bili_mcp_probe.py --call check_bilibili_credentials
    python scripts/bili_mcp_probe.py --call get_video_info \
        --args-json '{"bvid_or_url": "BV1xx411c7mD"}'
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mcp import ClientSession, StdioServerParameters  # noqa: E402
from mcp.client.stdio import stdio_client  # noqa: E402
from src.video.bilibili_auth import mcp_env  # noqa: E402

for stream in (sys.stdout, sys.stderr):
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")


def resolve_command(command: str, args: list[str]) -> tuple[str, list[str]]:
    exe = shutil.which(command) or command
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        return os.environ.get("COMSPEC", "cmd.exe"), ["/c", exe, *args]
    return exe, args


def payload(result) -> dict:
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if structured is not None:
        return {"isError": bool(getattr(result, "isError", False)), "data": structured}
    texts = [
        getattr(item, "text", "")
        for item in (getattr(result, "content", None) or [])
        if getattr(item, "text", None)
    ]
    return {
        "isError": bool(getattr(result, "isError", False)),
        "text": "\n".join(texts),
    }


async def run(args: argparse.Namespace) -> int:
    env = os.environ.copy()
    env.update(mcp_env())
    if not mcp_env():
        print("[probe] no credentials; run the web login first", file=sys.stderr)

    exe, full_args = resolve_command(
        "npx", ["-y", "@xzxzzx/bilibili-mcp@1.14.5"]
    )
    params = StdioServerParameters(
        command=exe, args=full_args, env=env, cwd=str(PROJECT_ROOT)
    )

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            init = await session.initialize()
            print(f"[probe] server={init.server_info.model_dump()}")

            catalogue = await session.list_tools()
            if args.schema:
                for tool in catalogue.tools:
                    if tool.name == args.schema:
                        print(json.dumps(tool.input_schema, ensure_ascii=False, indent=2))
                        return 0
                print(f"[probe] unknown tool: {args.schema}", file=sys.stderr)
                return 2
            if args.list or not args.call:
                for tool in catalogue.tools:
                    print(f"  - {tool.name}")
                if not args.call:
                    return 0

            arguments = json.loads(args.args_json) if args.args_json else {}
            result = await session.call_tool(
                args.call, arguments=arguments, read_timeout_seconds=args.timeout
            )
            print(json.dumps(payload(result), ensure_ascii=False, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--schema", help="print the input schema of one tool and exit")
    parser.add_argument("--call")
    parser.add_argument("--args-json")
    parser.add_argument("--timeout", type=float, default=120.0)
    return asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
