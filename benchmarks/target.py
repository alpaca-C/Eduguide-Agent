"""Private single-worker HTTP target. Only start inside a disposable source copy."""

import json
import logging
import os
import socket
import threading
from dataclasses import asdict
from pathlib import Path

from .scenarios import BOOK, TOPICS, document


def input_fixture(options):
    if not options["pdf_pages"]:
        fixture = Path(BOOK)
        fixture.write_text(document(options["paragraphs"]), encoding="utf-8")
        return fixture
    import fitz

    fixture = Path("transactions.pdf")
    with fitz.open() as pdf:
        for n in range(options["pdf_pages"]):
            page = pdf.new_page()
            for i in range(25):
                page.insert_text(
                    (48, 60 + i * 26), f"Transaction {n + 1}.{i + 1}   Recover committed changes from the redo log."
                )
        pdf.save(fixture)
    return fixture


def build(options, password):
    from fastapi import FastAPI, HTTPException

    from src.api import app, deps
    from src.auth.store import bootstrap_admin, get_auth_store
    from src.documents.chunker import chunk_document
    from src.documents.parser import parse_document
    from src.knowledge.graph import ConceptNode
    from src.quiz import store

    from .instrument import install, span

    install(options)
    user = bootstrap_admin(get_auth_store(), username="benchmark", password=password)
    owner = user.id
    if options.get("retrieval_snapshot"):
        from .retrieval_target import build as build_retrieval

        return build_retrieval(app, deps, owner, options["retrieval_snapshot"], options["offload"], options["bounded"])
    fixture = input_fixture(options)
    pdf_lock = threading.Lock()
    chunks = [
        {
            "chunk_id": f"seed-{i}",
            "text": f"样例 {i}：{topic}。{definition}。",
            "chapter_title": "事务恢复",
            "chunk_index": i,
            "doc_filename": BOOK,
        }
        for i in range(options["chunks"])
        for topic, definition in [TOPICS[i % len(TOPICS)]]
    ]
    for start in range(0, len(chunks), 256):
        deps.vs.index_chunks(chunks[start : start + 256], owner_id=owner)
    for i, (name, description) in enumerate(TOPICS):
        deps.kg.add_concept(
            ConceptNode(
                id=f"concept-{i}",
                name=name,
                description=description,
                doc_filename=BOOK,
                source_chunk_id=f"{owner}:seed-{i}",
            ),
            owner_id=owner,
        )
    quiz = store.create(
        BOOK,
        [
            {
                "id": "q1",
                "type": "single",
                "stem": "事务提交后依靠什么恢复？",
                "options": ["重做日志", "删除日志"],
                "answer": [0],
            }
        ],
        owner_id=owner,
    )

    target = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @target.get("/_bench/setup")
    async def setup():
        return {"quiz": quiz["id"]}

    @target.get("/_bench/search")
    async def search(full: bool, q: int):
        result = await deps.rag_skill.search(
            TOPICS[q % len(TOPICS)][0], force_full=full, filter_docs={BOOK}, owner_id=owner
        )
        return {"hits": result.metadata.get("chunks_found", 0), "tier": result.metadata.get("tier")}

    @target.post("/_bench/document")
    def ingest(write: bool, serial: int):
        if options["pdf_pages"]:
            # PyMuPDF calls must not run concurrently in threads in this process.
            with span("pdf_queue"):
                pdf_lock.acquire()
            try:
                with span("parse"):
                    parsed = parse_document(fixture, skip_vlm=True)
            finally:
                pdf_lock.release()
        else:
            with span("parse"):
                parsed = parse_document(fixture)
        with span("chunk"):
            pieces = chunk_document(parsed, chapter_title="事务恢复")
        if not pieces:
            raise HTTPException(500, "empty document")
        if write:
            # Plain text is deduplicated by owner + text, regardless of filename.
            name = f"import-{serial}{fixture.suffix}"
            rows = [
                dict(
                    asdict(piece), text=f"{serial}/{i} {piece.text}", doc_filename=name, chunk_id=f"import-{serial}-{i}"
                )
                for i, piece in enumerate(pieces)
            ]
            deps.vs.index_chunks(rows, owner_id=owner)
            if not deps.vs.has_document(name, owner_id=owner):
                raise HTTPException(500, "index not visible")
        return {"chunks": len(pieces)}

    target.mount("/", app)
    return target


def main():
    # Refuse to initialize AppContext directly in a developer's working tree.
    marker = Path(".benchmark-sandbox")
    if not marker.is_file() or Path(__file__).resolve().parents[1] != Path.cwd():
        raise SystemExit("Run python -m benchmarks instead")
    import uvicorn

    from .instrument import TraceMiddleware

    options = json.loads(marker.read_text(encoding="utf-8"))
    password = os.environ.pop("BENCH_SECRET")
    app = build(options, password)
    logging.disable(logging.INFO)
    with socket.socket() as sock, open("trace.jsonl", "w", encoding="utf-8") as output:
        sock.bind(("127.0.0.1", 0))
        config = uvicorn.Config(
            TraceMiddleware(app, output, password.encode()),
            log_level="warning",
            access_log=False,
            lifespan="off",
            timeout_graceful_shutdown=3,
        )
        Path("port.tmp").write_text(f"{sock.getsockname()[1]} {os.getpid()}", encoding="ascii")
        Path("port.tmp").replace("port")
        uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
