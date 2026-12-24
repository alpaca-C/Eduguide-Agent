"""Client for the third-party ``@xzxzzx/bilibili-mcp`` server.

We borrow that server for everything that needs a Bilibili account (video
metadata, subtitles), and keep our own local-whisper server for local files.
The two produce the same ``segments[{start, end, text}]`` shape.

Response text is data, never instructions: this module only parses JSON and
subtitle lines, it never interprets the content.

The MCP server reads credentials from the environment, so the cookies never
appear in argv, in this module's logs, or in a job file.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .bilibili_auth import mcp_env

MCP_PACKAGE = os.getenv("BILIBILI_MCP_PACKAGE", "@xzxzzx/bilibili-mcp@1.14.5")
METADATA_TIMEOUT = 60.0
TRANSCRIPT_TIMEOUT = 180.0

_BV_RE = re.compile(r"(BV[0-9A-Za-z]{10})")
_PAGE_RE = re.compile(r"[?&]p=(\d+)")
# "[00:01:23 --> 00:01:26] text" — the hour part is optional.
_LINE_RE = re.compile(
    r"^\[(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\s*-->\s*(?:(\d{1,2}):)?(\d{1,2}):(\d{2})\]\s*(.*)$"
)

# Tried in order; the first language the server accepts wins.
_LANGUAGE_ATTEMPTS = (None, "en", "ai-zh")


class BilibiliError(RuntimeError):
    """A Bilibili MCP call failed in a way the user should see."""


def parse_target(value: str) -> tuple[str, int | None]:
    """Extract ``(bvid, page)`` from a Bilibili URL or a bare BV id."""
    match = _BV_RE.search(value or "")
    if not match:
        raise BilibiliError("没有找到 BV 号，请粘贴 B 站视频链接或 BV 号")
    page_match = _PAGE_RE.search(value or "")
    return match.group(1), int(page_match.group(1)) if page_match else None


def _server_params(owner_id: str = "") -> StdioServerParameters:
    credentials = mcp_env(owner_id)
    if not credentials:
        raise BilibiliError("还没有登录 B 站，请先点「B站登录」扫码")
    env = os.environ.copy()
    env.update(credentials)

    exe = shutil.which("npx") or "npx"
    args = ["-y", MCP_PACKAGE]
    # On Windows npx is npx.CMD, which CreateProcess cannot start directly.
    if os.name == "nt" and exe.lower().endswith((".cmd", ".bat")):
        exe, args = os.environ.get("COMSPEC", "cmd.exe"), ["/c", exe, *args]
    return StdioServerParameters(
        command=exe,
        args=args,
        env=env,
        cwd=str(Path(__file__).resolve().parents[2]),
    )


def _payload(result) -> dict:
    structured = getattr(result, "structured_content", None) or getattr(
        result, "structuredContent", None
    )
    if isinstance(structured, dict):
        if set(structured) == {"result"}:
            structured = structured["result"]
        if isinstance(structured, dict):
            return structured

    texts = [
        getattr(item, "text", "")
        for item in (getattr(result, "content", None) or [])
        if getattr(item, "text", None)
    ]
    raw = "\n".join(texts).strip()
    if not raw:
        raise BilibiliError("B 站 MCP 没有返回内容")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise BilibiliError(f"B 站 MCP 返回了无法解析的内容：{raw[:200]}") from exc
    if not isinstance(parsed, dict):
        raise BilibiliError(f"B 站 MCP 返回了意外的结构：{type(parsed).__name__}")
    return parsed


async def _call(
    tool: str, arguments: dict, timeout: float, owner_id: str = ""
) -> dict:
    log_handle = open(os.devnull, "w")
    try:
        async with stdio_client(
            _server_params(owner_id), errlog=log_handle
        ) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(
                    tool, arguments=arguments, read_timeout_seconds=timeout
                )
    finally:
        log_handle.close()

    if getattr(result, "isError", False):
        text = "\n".join(
            getattr(item, "text", "")
            for item in (getattr(result, "content", None) or [])
            if getattr(item, "text", None)
        ).strip()
        raise BilibiliError(text or f"{tool} 调用失败")

    payload = _payload(result)
    # Validation failures come back as a normal result with error=true.
    if payload.get("error"):
        message = payload.get("message_zh") or payload.get("message") or "B 站接口返回错误"
        raise BilibiliError(message)
    return payload


async def fetch_video(
    target: str, page: int | None = None, *, owner_id: str = ""
) -> dict:
    """Resolve a link to ``{bvid, title, page, page_title, pages, duration, ...}``."""
    bvid, url_page = parse_target(target)
    metadata = await _call(
        "get_video_metadata",
        {"bvid_or_url": bvid},
        METADATA_TIMEOUT,
        owner_id,
    )

    pages = metadata.get("pages") or []
    selected = int(page or url_page or 1)
    if pages and not any(int(p.get("page", 0)) == selected for p in pages):
        raise BilibiliError(f"这个视频没有 P{selected}")

    page_info = next(
        (p for p in pages if int(p.get("page", 0)) == selected), None
    )
    duration = float(
        (page_info or {}).get("duration") or metadata.get("duration") or 0
    )
    page_title = (page_info or {}).get("title") or ""

    return {
        "bvid": bvid,
        "title": metadata.get("title") or bvid,
        "uploader": metadata.get("author") or "",
        "page": selected,
        "page_title": page_title,
        "pages": [
            {
                "page": int(p.get("page", 0)),
                "title": p.get("title") or f"P{p.get('page')}",
                "duration": float(p.get("duration") or 0),
            }
            for p in pages
        ],
        "duration_s": duration,
        "source_url": f"https://www.bilibili.com/video/{bvid}/",
    }


def parse_transcript(text: str) -> list[dict]:
    """Turn the MCP's timestamped subtitle text into normalized segments."""
    segments: list[dict] = []
    for line in (text or "").splitlines():
        match = _LINE_RE.match(line.strip())
        if not match:
            continue
        sh, sm, ss, eh, em, es, body = match.groups()
        start = int(sh or 0) * 3600 + int(sm) * 60 + int(ss)
        end = int(eh or 0) * 3600 + int(em) * 60 + int(es)
        body = body.strip()
        if not body:
            continue
        segments.append({"start": float(start), "end": float(end), "text": body})
    return segments


async def fetch_transcript(
    bvid: str, page: int | None = None, *, owner_id: str = ""
) -> dict:
    """Return ``{segments, text, language, data_source}`` for one part."""
    arguments = {
        "bvid_or_url": bvid,
        "page": int(page or 1),
        "include_timestamps": True,
    }
    first_error: Exception | None = None
    for language in _LANGUAGE_ATTEMPTS:
        attempt = dict(arguments)
        if language:
            attempt["language"] = language
        try:
            data = await _call(
                "get_video_transcript",
                attempt,
                TRANSCRIPT_TIMEOUT,
                owner_id,
            )
        except BilibiliError as exc:
            first_error = first_error or exc
            continue

        segments = parse_transcript(data.get("transcript") or "")
        if not segments:
            first_error = first_error or BilibiliError(
                "这个视频没有可用的字幕（连 AI 字幕也没有）"
            )
            continue
        joiner = "" if str(data.get("language", "")).startswith(("zh", "ai-zh", "ja", "ko")) else " "
        return {
            "segments": segments,
            "text": joiner.join(seg["text"] for seg in segments),
            "language": data.get("language") or "",
            "data_source": data.get("data_source") or "",
            "title": data.get("title") or "",
        }

    raise first_error or BilibiliError("获取字幕失败")


def _main() -> int:  # pragma: no cover - manual debugging helper
    import asyncio

    if len(sys.argv) < 2:
        print("usage: python -m src.video.bilibili_mcp <url-or-bvid> [page]")
        return 2
    page = int(sys.argv[2]) if len(sys.argv) > 2 else None

    async def run() -> int:
        video = await fetch_video(sys.argv[1], page)
        print(json.dumps(video, ensure_ascii=False, indent=2))
        transcript = await fetch_transcript(video["bvid"], video["page"])
        print(f"{len(transcript['segments'])} segments, language={transcript['language']}")
        return 0

    return asyncio.run(run())


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main())
