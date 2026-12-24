"""Tiny helpers shared by the JSON record stores (notes, quizzes).

Both stores are one-file-per-record directories with the same I/O contract:
read a dict or fail soft, and replace the file atomically.  Keeping that in
one place avoids the two copies drifting.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict | None:
    """The record at ``path``, or None when missing/corrupt/not an object."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def write_json_atomic(record: dict, target: Path) -> None:
    """Write ``record`` through a temp file and replace the target.

    Windows can briefly refuse the rename when a virus scanner or indexer
    still holds the freshly written temp file open; retrying avoids a
    spurious 500 on back-to-back edits.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))
