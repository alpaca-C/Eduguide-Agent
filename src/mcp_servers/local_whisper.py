#!/usr/bin/env python
"""Local video/audio transcription MCP server (stdio).

Why this exists: the public ``video-transcriber-mcp`` only reads whisper-cli's
``.txt`` output and throws away the per-segment offsets, so the notes pipeline
cannot point back into the video.  This server keeps them.

Tools
-----
``probe_media(path)``
    Duration / stream summary, used to enforce the 1-hour limit before paying
    for a transcription.
``transcribe_local(path, model="base", language="auto")``
    ffmpeg -> 16 kHz mono WAV -> ``whisper-cli -oj`` -> ``segments[]`` with
    start/end in seconds.

Protocol rules (stdio transport):
- stdout carries JSON-RPC only; every log line goes to stderr.
- One call per process is fine; the caller owns the process lifetime.

Run::

    python -m src.mcp_servers.local_whisper

Environment
-----------
``WHISPER_CPP_BINARY``  full path to whisper-cli (or whisper-cli.exe)
``WHISPER_MODEL_DIR``   directory holding ``ggml-<model>.bin``
``FFMPEG_PATH``         ffmpeg binary; ffprobe is taken from the same dir
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from mcp.server.mcpserver import MCPServer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VIDEO_EXTS = {
    ".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm",
    ".m4v", ".mpg", ".mpeg", ".3gp", ".ogv",
}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".wma"}
MEDIA_EXTS = VIDEO_EXTS | AUDIO_EXTS
MODELS = ("tiny", "base", "small", "medium", "large")


def log(message: str) -> None:
    """stderr only: stdout is the protocol channel."""
    print(f"[local-whisper] {message}", file=sys.stderr, flush=True)


def _find_exe(name: str, env_var: str, extra_dirs: list[Path]) -> Path | None:
    raw = os.environ.get(env_var)
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_file():
            return candidate
        log(f"{env_var}={raw} does not exist")
    found = shutil.which(name)
    if found:
        return Path(found)
    for directory in extra_dirs:
        for candidate_name in (name, f"{name}.exe"):
            candidate = directory / candidate_name
            if candidate.is_file():
                return candidate
    return None


def find_ffmpeg() -> Path | None:
    extra: list[Path] = []
    local_appdata = Path(os.environ.get("LOCALAPPDATA", ""))
    # winget installs under a versioned package dir that is not on PATH until
    # the shell restarts.
    for candidate in local_appdata.glob(
        "Microsoft/WinGet/Packages/Gyan.FFmpeg*/**/bin/ffmpeg.exe"
    ):
        extra.append(candidate.parent)
    return _find_exe("ffmpeg", "FFMPEG_PATH", extra)


def find_ffprobe() -> Path | None:
    ffmpeg = find_ffmpeg()
    if ffmpeg:
        sibling = ffmpeg.with_name("ffprobe.exe" if os.name == "nt" else "ffprobe")
        if sibling.is_file():
            return sibling
    return _find_exe("ffprobe", "FFPROBE_PATH", [])


def find_whisper_cli() -> Path | None:
    return _find_exe(
        "whisper-cli",
        "WHISPER_CPP_BINARY",
        [PROJECT_ROOT / "models" / "whisper"],
    )


def model_dir() -> Path:
    raw = os.environ.get("WHISPER_MODEL_DIR")
    if raw:
        return Path(raw).expanduser()
    # Reuse the models the third-party server already downloaded.
    return Path.home() / ".cache" / "video-transcriber-mcp" / "models"


def model_file(model: str) -> Path:
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; expected one of {', '.join(MODELS)}")
    path = model_dir() / f"ggml-{model}.bin"
    if not path.is_file():
        raise ValueError(f"Whisper model not found: {path}")
    return path


def validate_media(path: str) -> Path:
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()
    if not candidate.is_file():
        raise ValueError(f"Media file not found: {candidate}")
    suffix = candidate.suffix.lower()
    if suffix not in MEDIA_EXTS:
        supported = ", ".join(sorted(MEDIA_EXTS))
        raise ValueError(f"Unsupported file format: {suffix}. Supported: {supported}")
    return candidate


async def _run(cmd: list[str], timeout: float | None = None) -> tuple[int, str, str]:
    log("run: " + " ".join(cmd))
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.communicate()
        raise TimeoutError(f"Command timed out after {timeout}s: {cmd[0]}")
    return (
        proc.returncode or 0,
        stdout_b.decode("utf-8", "replace"),
        stderr_b.decode("utf-8", "replace"),
    )


async def probe(path: Path) -> dict:
    ffprobe = find_ffprobe()
    if not ffprobe:
        raise RuntimeError("ffprobe not found; install ffmpeg or set FFMPEG_PATH")
    code, stdout, stderr = await _run([
        str(ffprobe),
        "-v", "error",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ], timeout=60)
    if code != 0:
        raise RuntimeError(f"ffprobe failed: {stderr.strip()[-500:] or 'unknown error'}")
    data = json.loads(stdout or "{}")
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    duration_raw = fmt.get("duration")
    try:
        duration = float(duration_raw)
    except (TypeError, ValueError):
        duration = 0.0
    return {
        "path": str(path),
        "format": fmt.get("format_name", path.suffix.lstrip(".")),
        "duration_s": round(duration, 3),
        "size_bytes": path.stat().st_size,
        "has_video": any(s.get("codec_type") == "video" for s in streams),
        "has_audio": any(s.get("codec_type") == "audio" for s in streams),
    }


def _join_text(segments: list[dict], language: str) -> str:
    separator = "" if (language or "").lower().startswith(("zh", "ja", "ko")) else " "
    return separator.join(s["text"] for s in segments if s["text"]).strip()


server = MCPServer(
    "local-whisper",
    version="0.1.0",
    instructions="Local video/audio transcription with per-segment timestamps.",
)


@server.tool()
async def probe_media(path: str) -> dict:
    """Inspect a local video/audio file: duration, streams and size.

    Use this before transcribing to reject files over the allowed length or
    files without an audio track.
    """
    media = validate_media(path)
    return await probe(media)


@server.tool()
async def transcribe_local(
    path: str,
    model: str = "base",
    language: str = "auto",
) -> dict:
    """Transcribe a local video or audio file with whisper.cpp.

    Returns ``segments`` with start/end offsets in seconds, the merged ``text``,
    the detected language and the media duration.
    """
    media = validate_media(path)
    model_path = model_file(model)
    whisper = find_whisper_cli()
    if not whisper:
        raise RuntimeError(
            "whisper-cli not found; set WHISPER_CPP_BINARY or place it in models/whisper"
        )
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found; install it or set FFMPEG_PATH")

    info = await probe(media)
    if not info["has_audio"]:
        raise ValueError("The file has no audio track")

    with tempfile.TemporaryDirectory(prefix="local-whisper-") as tmp:
        tmp_dir = Path(tmp)
        wav_path = tmp_dir / "audio16k.wav"
        code, _, stderr = await _run([
            str(ffmpeg),
            "-hide_banner", "-loglevel", "error",
            "-i", str(media),
            "-vn",
            "-ar", "16000",
            "-ac", "1",
            "-c:a", "pcm_s16le",
            "-y", str(wav_path),
        ], timeout=600)
        if code != 0 or not wav_path.is_file():
            raise RuntimeError(f"ffmpeg failed: {stderr.strip()[-500:] or 'unknown error'}")

        prefix = tmp_dir / "transcript"
        threads = max(1, min(8, os.cpu_count() or 4))
        code, _, stderr = await _run([
            str(whisper),
            "-m", str(model_path),
            "-f", str(wav_path),
            "-l", language or "auto",
            "-oj",
            "-of", str(prefix),
            "-np",
            "-t", str(threads),
        ])
        json_path = Path(f"{prefix}.json")
        if code != 0 or not json_path.is_file():
            raise RuntimeError(f"whisper-cli failed: {stderr.strip()[-800:] or 'unknown error'}")

        payload = json.loads(json_path.read_text(encoding="utf-8"))
        detected = ((payload.get("result") or {}).get("language")) or language
        raw_segments = payload.get("transcription") or []
        segments = []
        for item in raw_segments:
            offsets = item.get("offsets") or {}
            text = (item.get("text") or "").strip()
            if not text:
                continue
            segments.append({
                "start": round(float(offsets.get("from", 0)) / 1000.0, 3),
                "end": round(float(offsets.get("to", 0)) / 1000.0, 3),
                "text": text,
            })

    return {
        "language": detected,
        "duration_s": info["duration_s"],
        "segments": segments,
        "text": _join_text(segments, detected),
        "model": model,
        "media": {
            "path": str(media),
            "format": info["format"],
            "has_video": info["has_video"],
            "size_bytes": info["size_bytes"],
        },
    }


def main() -> None:
    # whisper-cli speaks UTF-8; the Windows console default (GBK) would mangle
    # any path we echo back in an error message.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    log(f"ffmpeg={find_ffmpeg()} ffprobe={find_ffprobe()} whisper={find_whisper_cli()} models={model_dir()}")
    server.run("stdio")


if __name__ == "__main__":
    main()
