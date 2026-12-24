"""ChromaDB client factory.

Two deployment modes:

* **Single process** (default, tests, local scripts): ``PersistentClient``.
  Chroma's local engine is not safe when several processes open the same
  directory concurrently — writers and long-lived readers disagree about the
  HNSW contents, and concurrent metadata writes can drop collections.
* **Multi-worker** (uvicorn ``--workers > 1``): set ``CHROMA_SERVER_URL``.
  ``src.main`` starts a local Chroma server when workers are requested, and
  every worker talks to it over HTTP.  The server owns the files and handles
  concurrent reads/writes correctly.

Keep this the only place that constructs a Chroma client so both the document
store and episodic memory follow the same rule.
"""

from __future__ import annotations

import logging
import os
from urllib.parse import urlparse

import chromadb
from chromadb.config import Settings

logger = logging.getLogger(__name__)


def server_url() -> str:
    return os.environ.get("CHROMA_SERVER_URL", "").strip()


def make_client(persist_dir: str):
    """Return a Chroma client for the configured mode."""
    url = server_url()
    if not url:
        return chromadb.PersistentClient(
            path=persist_dir, settings=Settings(anonymized_telemetry=False),
        )

    if "://" not in url:
        url = f"http://{url}"
    parsed = urlparse(url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8000)
    logger.info("ChromaDB: using server at %s:%s", host, port)
    return chromadb.HttpClient(
        host=host,
        port=port,
        ssl=parsed.scheme == "https",
        settings=Settings(anonymized_telemetry=False),
    )
