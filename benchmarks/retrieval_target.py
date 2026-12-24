"""Seed only document vectors. Questions always go through the application's embedding path."""

import asyncio
import contextvars
import hashlib
import json
import re
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path
from threading import get_ident
from time import perf_counter

from fastapi import FastAPI, HTTPException

from .instrument import timed


def build(app, deps, owner, dataset, offload, bounded):
    import numpy as np
    import torch

    from src.tools import rag_search as rag

    pool = rag._get_rag_executor()
    if not bounded:
        # Recreate legacy dispatch only in the benchmark child process.
        @asynccontextmanager
        async def unbounded():
            yield

        async def legacy(func, /, *args, **kwargs):
            if not offload:
                return func(*args, **kwargs)
            return await asyncio.get_running_loop().run_in_executor(
                pool, contextvars.copy_context().run, partial(func, *args, **kwargs)
            )

        pool.slot = unbounded
        rag.run_rag_sync = legacy

    dataset = Path(dataset)
    parts = re.split(r"(?m)^([^\n]+\.pdf_Ch\d+_\d+)\n", (dataset / "chunks_db.txt").read_text("utf-8"))
    ids, texts = parts[1::2], [t.strip() for t in parts[2::2]]
    questions = json.loads((dataset / "eval_rapidocr.json").read_text(encoding="utf-8"))
    if len(set(ids)) != len(ids) or len(ids) != 261 or len({q["question"] for q in questions}) != 71:
        raise ValueError("Unexpected textbook snapshot")
    if not all(q["relevant_chunks"] and set(q["relevant_chunks"]) <= set(ids) for q in questions):
        raise ValueError("Unresolved relevance labels")
    prefix = owner + ":"
    names = {cid: i for i, cid in enumerate(ids)}
    metadata = []
    vectors = []
    digest = hashlib.sha256()
    for cid, text in zip(ids, texts):
        book, chapter, n = cid.rsplit("_", 2)
        metadata.append(
            dict(
                owner_id=owner,
                doc_filename=book,
                chapter_title="第" + chapter[2:] + "章",
                chunk_index=int(n),
                element_type="text",
            )
        )
        key = hashlib.sha256(text.encode()).hexdigest()
        vec = np.load(dataset / "lx_kg" / "vectors" / (key + ".npy"), allow_pickle=False)
        if vec.shape != (1024,) or not np.isclose(np.linalg.norm(vec), 1, atol=0.001):
            raise ValueError("Invalid Qwen document embedding")
        vectors.append(vec)
        digest.update(vec.tobytes())
    store = deps.vs
    store._collection.add(
        ids=[prefix + cid for cid in ids], documents=texts, metadatas=metadata, embeddings=np.stack(vectors)
    )
    store._load_existing_chunks()
    store._ef._ensure_model()
    timed(store._ef._model, "encode", "encode")
    timed(type(store._collection), "query", "chroma")
    target = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    loop_samples = []
    heartbeat = None

    async def observe():
        while True:
            start = perf_counter()
            await asyncio.sleep(0.02)
            loop_samples.append(round(max(0, (perf_counter() - start) * 1000 - 20), 3))

    @target.get("/_bench/setup")
    async def setup():
        worker_id = await rag.run_rag_sync(get_ident)
        return {
            "quiz": "",
            "query_cache_size": store._query_cache.capacity,
            "offload": worker_id != get_ident(),
            "rag_workers": 1 if offload else 0,
            "limits": {
                "queue_size": pool.queue_size,
                "queue_timeout_s": pool.queue_timeout,
                "execution_timeout_s": pool.execution_timeout,
            }
            if bounded
            else None,
            "torch_threads": torch.get_num_threads(),
            "corpus_vectors": digest.hexdigest(),
            "device": str(store._ef._model.device),
            "dtype": str(next(store._ef._model.parameters()).dtype),
        }

    @target.post("/_bench/reset-cache")
    async def reset_cache():
        store._query_cache.clear()
        return {"ok": True}

    @target.post("/_bench/begin")
    async def begin():
        nonlocal heartbeat
        if heartbeat is not None:
            raise HTTPException(409)
        loop_samples.clear()
        heartbeat = asyncio.create_task(observe())
        await asyncio.sleep(0)
        return {"ok": True}

    @target.post("/_bench/end")
    async def end():
        nonlocal heartbeat
        if heartbeat is None:
            raise HTTPException(409)
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        heartbeat = None
        return {"lag": loop_samples}

    @target.get("/_bench/dense/{index}")
    async def dense(index: int):
        query = questions[index]
        result = await deps.rag_skill.search(
            query["question"], filter_docs={metadata[0]["doc_filename"]}, force_full=False, owner_id=owner
        )
        meta = result.metadata
        if reason := meta.get("retrieval_limit"):
            raise HTTPException(429 if reason == "queue_full" else 504, detail=reason)
        order = [item["chunk_id"].removeprefix(prefix) for item in meta.get("retrieved_items", [])]
        if meta.get("tier") != "fast" or len(order) != 5 or len(set(order)) != 5:
            raise HTTPException(500, "Unexpected retrieval path or invalid result count")
        return {
            "order": [names[cid] for cid in order],
            "hit": bool(set(order).intersection(query["relevant_chunks"])),
            "queue_ms": meta.get("queue_ms") if bounded else None,
        }

    target.mount("/", app)
    return target
