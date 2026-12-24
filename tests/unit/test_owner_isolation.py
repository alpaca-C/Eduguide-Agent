# Tenant isolation: two users may own the same filename/content without
# seeing or deleting each other's data.

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest

from src.knowledge.graph import ConceptNode, KnowledgeGraph
from src.agents.qa.vector_store import DocumentVectorStore


# ═══════════════════════════════════════════════════════════════════
# API-side helpers: upload dirs, chapter cache, chapter DB
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def deps_isolation(tmp_path, monkeypatch):
    import src.api.deps as deps

    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(deps, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(deps, "CHAPTERS_DB", tmp_path / "memory.db")
    monkeypatch.setattr(deps, "uploaded_files", {})
    monkeypatch.setattr(deps, "chapters_cache", {})
    return deps


def test_safe_filename_blocks_traversal():
    from src.api.deps import safe_filename

    assert safe_filename("book.pdf") == "book.pdf"
    assert safe_filename("电磁学.pdf") == "电磁学.pdf"
    assert safe_filename("../secret.pdf") == ""
    assert safe_filename("..\\secret.pdf") == ""
    assert safe_filename("/etc/passwd") == ""
    assert safe_filename("") == ""


def test_same_filename_uploads_are_isolated(deps_isolation):
    deps = deps_isolation

    for owner, content in (("user_a", "A content"), ("user_b", "B content")):
        directory = deps.upload_dir_for(owner)
        path = directory / "book.pdf"
        path.write_text(content, encoding="utf-8")
        deps.register_upload(owner, "book.pdf", path)

    assert deps.list_uploaded("user_a") == ["book.pdf"]
    assert deps.list_uploaded("user_b") == ["book.pdf"]
    assert Path(deps.uploaded_path("user_a", "book.pdf")).read_text() == "A content"
    assert Path(deps.uploaded_path("user_b", "book.pdf")).read_text() == "B content"

    # Deleting A's file leaves B's copy untouched.
    deps.remove_uploaded("user_a", "book.pdf")
    (deps.upload_dir_for("user_a") / "book.pdf").unlink()

    assert deps.uploaded_path("user_a", "book.pdf") == ""
    assert Path(deps.uploaded_path("user_b", "book.pdf")).read_text() == "B content"

    # A cannot resolve B's file, and traversal never resolves.
    assert deps.uploaded_path("user_a", "../user_b/book.pdf") == ""


def test_chapter_cache_is_owner_scoped(deps_isolation):
    deps = deps_isolation

    deps.chapter_cache_put("user_a", "[book.pdf] Ch1", {"title": "Ch1"})
    deps.chapter_cache_put("user_b", "[book.pdf] Ch1", {"title": "Ch1-B"})

    assert deps.chapter_cache_get("user_a", "[book.pdf] Ch1")["title"] == "Ch1"
    assert deps.chapter_cache_get("user_b", "[book.pdf] Ch1")["title"] == "Ch1-B"

    deps.chapter_cache_clear("user_a")
    assert deps.chapter_cache_get("user_a", "[book.pdf] Ch1") == {}
    assert deps.chapter_cache_get("user_b", "[book.pdf] Ch1")["title"] == "Ch1-B"


def test_chapter_rows_are_owner_scoped(deps_isolation):
    deps = deps_isolation

    deps._save_chapters("book.pdf", [{"title": "A-Chapter"}], owner_id="user_a")
    deps._save_chapters("book.pdf", [{"title": "B-Chapter"}], owner_id="user_b")

    assert deps._load_chapters("book.pdf", owner_id="user_a") == [
        {"title": "A-Chapter"}
    ]
    assert deps._load_chapters("book.pdf", owner_id="user_b") == [
        {"title": "B-Chapter"}
    ]
    assert deps._load_chapters("book.pdf", owner_id="user_c") == []


def test_extracted_images_are_namespaced_by_owner(tmp_path, monkeypatch):
    """Two users' same-named books must not share storage/images/<stem>/."""
    import src.documents.parser as parser

    fake_module = tmp_path / "src" / "documents" / "parser.py"
    fake_module.parent.mkdir(parents=True)
    fake_module.write_text("", encoding="utf-8")
    monkeypatch.setattr(parser, "__file__", str(fake_module))

    alice_book = tmp_path / "uploads" / "alice" / "book.pdf"
    bob_book = tmp_path / "uploads" / "bob" / "book.pdf"
    legacy_book = tmp_path / "uploads" / "book.pdf"
    for path in (alice_book, bob_book, legacy_book):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"%PDF-1.4")

    alice_dir = parser._ensure_image_dir(alice_book)
    bob_dir = parser._ensure_image_dir(bob_book)
    legacy_dir = parser._ensure_image_dir(legacy_book)

    assert alice_dir == tmp_path / "storage" / "images" / "alice" / "book"
    assert bob_dir == tmp_path / "storage" / "images" / "bob" / "book"
    # Files outside uploads/<owner>/ keep the old layout.
    assert legacy_dir == tmp_path / "storage" / "images" / "book"


def test_legacy_owner_and_dev_owner_share_namespace(deps_isolation):
    """Pre-isolation data (owner "") stays visible to the dev user."""
    deps = deps_isolation

    deps._save_chapters("legacy.pdf", [{"title": "旧章节"}])
    assert deps._load_chapters("legacy.pdf", owner_id="local") == [
        {"title": "旧章节"}
    ]
    assert deps._load_chapters("legacy.pdf", owner_id="real_user") == []


def test_chapter_cache_survives_process_local_cache_reset(deps_isolation):
    """A detect request in worker A must be visible to worker B.

    ``chapters_cache`` is only the L1; clearing it simulates a new worker.
    """
    deps = deps_isolation

    deps.chapter_cache_put("user_a", "[book.pdf] Ch1", {"title": "Ch1"})
    deps.chapters_cache.clear()

    assert deps.chapter_cache_get("user_a", "[book.pdf] Ch1")["title"] == "Ch1"
    assert [label for label, _ in deps.chapter_cache_items("user_a")] == [
        "[book.pdf] Ch1"
    ]

    # Clearing one owner removes only their rows.
    deps.chapter_cache_put("user_b", "[book.pdf] Ch1", {"title": "B"})
    deps.chapter_cache_clear("user_a")
    deps.chapters_cache.clear()
    assert deps.chapter_cache_get("user_a", "[book.pdf] Ch1") == {}
    assert deps.chapter_cache_get("user_b", "[book.pdf] Ch1")["title"] == "B"


def test_rag_escalation_is_shared_between_workers(tmp_path, monkeypatch):
    """mark_unsatisfied in worker A must escalate a search in worker B."""
    monkeypatch.setenv("RAG_STATE_DB_PATH", str(tmp_path / "rag_state.db"))

    from src.tools.rag_retrieval import RAGRetrievalStrategy

    worker_a = RAGRetrievalStrategy()
    worker_a.mark_unsatisfied("高斯定理", owner_id="user_a")

    worker_b = RAGRetrievalStrategy()
    assert worker_b._should_escalate("高斯定理", owner_id="user_a") is True
    # Another user is unaffected.
    assert worker_b._should_escalate("高斯定理", owner_id="user_b") is False

    worker_b.mark_satisfied("高斯定理", owner_id="user_a")
    worker_c = RAGRetrievalStrategy()
    assert worker_c._should_escalate("高斯定理", owner_id="user_a") is False


# ═══════════════════════════════════════════════════════════════════
# Knowledge graph
# ═══════════════════════════════════════════════════════════════════

@pytest.fixture
def kg():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        yield KnowledgeGraph(db_path=str(Path(tmpdir) / "kg.db"))


def test_kg_concepts_are_owner_scoped(kg: KnowledgeGraph):
    kg.add_concept(ConceptNode(
        id="a1", name="库仑定律", description="A 的笔记", doc_filename="book.pdf",
    ), owner_id="user_a")
    kg.add_concept(ConceptNode(
        id="b1", name="库仑定律", description="B 的笔记", doc_filename="book.pdf",
    ), owner_id="user_b")

    assert kg.stats(owner_id="user_a")["concepts"] == 1
    assert kg.stats(owner_id="user_b")["concepts"] == 1
    assert [c.id for c in kg.search_concepts("库仑", owner_id="user_a")] == ["a1"]
    assert kg.get_doc_names(owner_id="user_a") == ["book.pdf"]

    # Deleting A's document leaves B's concepts intact.
    kg.remove_by_doc("book.pdf", owner_id="user_a")
    assert kg.get_doc_names(owner_id="user_a") == []
    assert kg.get_doc_names(owner_id="user_b") == ["book.pdf"]


def test_kg_clear_is_owner_scoped(kg: KnowledgeGraph):
    kg.add_concept(ConceptNode(
        id="a1", name="A", description="a", doc_filename="a.pdf",
    ), owner_id="user_a")
    kg.add_concept(ConceptNode(
        id="b1", name="B", description="b", doc_filename="b.pdf",
    ), owner_id="user_b")

    kg.clear(owner_id="user_a")
    assert kg.stats(owner_id="user_a")["concepts"] == 0
    assert kg.stats(owner_id="user_b")["concepts"] == 1


# ═══════════════════════════════════════════════════════════════════
# Vector store
# ═══════════════════════════════════════════════════════════════════

class FakeCollection:
    """Minimal Chroma stand-in with owner-aware where filtering."""

    def __init__(self):
        self.records: dict[str, dict] = {}
        self.documents: dict[str, str] = {}

    def count(self):
        return len(self.records)

    def get(self, include=None, where=None):
        ids = [cid for cid, meta in self.records.items()
               if _match(meta, where)]
        return {
            "ids": ids,
            "documents": [self.documents[cid] for cid in ids],
            "metadatas": [self.records[cid] for cid in ids],
        }

    def add(self, ids, documents, metadatas, embeddings):
        for cid, text, meta in zip(ids, documents, metadatas):
            self.records[cid] = dict(meta)
            self.documents[cid] = text

    def delete(self, ids=None, where=None):
        if ids:
            for cid in ids:
                self.records.pop(cid, None)
                self.documents.pop(cid, None)
            return
        for cid, meta in list(self.records.items()):
            if _match(meta, where):
                self.records.pop(cid, None)
                self.documents.pop(cid, None)


def _match(meta: dict, where: dict | None) -> bool:
    if not where:
        return True
    if "$and" in where:
        return all(_match(meta, clause) for clause in where["$and"])
    for key, expected in where.items():
        if isinstance(expected, dict) and "$in" in expected:
            if meta.get(key) not in expected["$in"]:
                return False
        elif meta.get(key) != expected:
            return False
    return True


def _make_store() -> DocumentVectorStore:
    store = object.__new__(DocumentVectorStore)
    store._collection = FakeCollection()
    store._all_texts = []
    store._all_metas = []
    store._content_hashes = set()
    store._chunk_id_map = None
    store._ef = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    store._invalidate_bm25 = lambda: None
    return store


def _chunk(text: str = "同一段正文") -> dict:
    return {
        "text": text,
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "chunk_index": 0,
        "element_type": "text",
        "metadata": {},
    }


def test_identical_chunks_from_two_owners_are_both_indexed():
    store = _make_store()

    store.index_chunks([_chunk()], owner_id="user_a")
    store.index_chunks([_chunk()], owner_id="user_b")

    assert store._collection.count() == 2
    assert store.get_doc_names(owner_id="user_a") == ["book.pdf"]
    assert store.get_doc_names(owner_id="user_b") == ["book.pdf"]


def test_remove_document_only_removes_that_owner():
    store = _make_store()
    store.index_chunks([_chunk()], owner_id="user_a")
    store.index_chunks([_chunk()], owner_id="user_b")

    store.remove_document("book.pdf", owner_id="user_a")

    assert store.get_doc_names(owner_id="user_a") == []
    assert store.get_doc_names(owner_id="user_b") == ["book.pdf"]


def test_clear_is_owner_scoped():
    store = _make_store()
    store.index_chunks([_chunk("A")], owner_id="user_a")
    store.index_chunks([_chunk("B")], owner_id="user_b")

    store.clear(owner_id="user_a")

    assert store.get_doc_names(owner_id="user_a") == []
    assert store.get_doc_names(owner_id="user_b") == ["book.pdf"]


def test_chunk_ids_are_namespaced_per_owner():
    """The chunker derives ids from the filename, so owners must be prefixed."""
    store = _make_store()
    chunk = {**_chunk("同一段正文"), "chunk_id": "book.pdf_Ch1_0"}

    store.index_chunks([chunk], owner_id="user_a")
    store.index_chunks([chunk], owner_id="user_b")

    assert set(store._collection.records) == {
        "user_a:book.pdf_Ch1_0",
        "user_b:book.pdf_Ch1_0",
    }
    assert store._collection.count() == 2


def test_mirror_refreshes_after_external_write(tmp_path):
    """A writer in another process bumps the shared version counter."""
    from src.sqlite_utils import connect as sqlite_connect

    store = _make_store()
    store._state_db = str(tmp_path / "state.db")
    store._cache_version = store._read_version()  # creates the table, value 0

    # Another worker adds a chunk and bumps the version.
    store._collection.add(
        ids=["user_b:book.pdf_Ch1_0"],
        documents=["B 的正文"],
        metadatas=[{
            "doc_filename": "book.pdf", "chapter_title": "第一章",
            "owner_id": "user_b", "element_type": "text", "chunk_index": 0,
        }],
        embeddings=[[0.1, 0.2, 0.3]],
    )
    conn = sqlite_connect(store._state_db)
    conn.execute(
        "INSERT INTO state(key, value) VALUES('version', 1) "
        "ON CONFLICT(key) DO UPDATE SET value = 1"
    )
    conn.commit()
    conn.close()

    # The local mirror started empty; it must pick up the other worker's row.
    assert store.get_doc_names(owner_id="user_b") == ["book.pdf"]
    assert store._collection.count() == 1
