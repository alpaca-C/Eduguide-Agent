# Image chunks must keep their storage path in Chroma metadata.

from __future__ import annotations

from src.agents.qa.vector_store import DocumentVectorStore


class FakeCollection:
    def __init__(self):
        self.records: dict[str, dict] = {}

    def count(self):
        return len(self.records)

    def get(self, include=None):
        return {"ids": list(self.records)}

    def add(self, ids, documents, metadatas, embeddings):
        for cid, meta in zip(ids, metadatas):
            self.records[cid] = dict(meta)


def make_store() -> DocumentVectorStore:
    store = object.__new__(DocumentVectorStore)
    store._collection = FakeCollection()
    store._all_texts = []
    store._all_metas = []
    store._content_hashes = set()
    store._chunk_id_map = None
    store._ef = lambda texts: [[0.1, 0.2, 0.3] for _ in texts]
    store._invalidate_bm25 = lambda: None
    return store


def test_source_range_survives_indexing():
    store = make_store()
    store.index_chunks([{
        "chunk_id": "notes_0", "text": "第一节", "doc_filename": "notes.txt",
        "metadata": {"char_start": 0, "char_end": 3},
    }])
    meta = store._collection.records["notes_0"]
    assert (meta["char_start"], meta["char_end"]) == (0, 3)


def test_image_chunk_metadata_is_persisted_and_flattened():
    store = make_store()

    store.index_chunks([{
        "chunk_id": "book.docx_Ch1_9",
        "text": "[图片] 图 1-1 系统架构图",
        "doc_filename": "book.docx",
        "chapter_title": "第一章",
        "chunk_index": 9,
        "element_type": "image",
        "metadata": {
            "image_path": "storage/images/book/p1_abcd.png",
            "page": 3,
            "caption": "图 1-1 系统架构图",
            "offset": 1024,
            "paragraph_index": 12,
            "bbox": [0, 0, 10, 10],  # nested list — Chroma cannot store it
        },
    }])

    meta = store._collection.records["book.docx_Ch1_9"]
    assert meta["element_type"] == "image"
    assert meta["image_path"] == "storage/images/book/p1_abcd.png"
    assert meta["page"] == 3
    assert meta["caption"] == "图 1-1 系统架构图"
    assert meta["offset"] == 1024
    assert meta["paragraph_index"] == 12
    assert "bbox" not in meta


def _image_chunk(chunk_id: str, image_path: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": "[图片] 图片 (第3页)",
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "chunk_index": 3,
        "element_type": "image",
        "metadata": {"image_path": image_path, "page": 3},
    }


def test_identical_image_text_from_different_files_is_not_deduped():
    store = make_store()

    store.index_chunks([
        _image_chunk("book.pdf_Ch1_3", "storage/images/book/page3_img0.png"),
        _image_chunk("book.pdf_Ch1_4", "storage/images/book/page3_img1.png"),
    ])

    assert len(store._collection.records) == 2


def test_reimporting_the_same_image_is_deduped():
    store = make_store()
    chunk = _image_chunk("book.pdf_Ch1_3", "storage/images/book/page3_img0.png")

    store.index_chunks([chunk])
    store.index_chunks([{**chunk, "chunk_id": "book.pdf_Ch1_3_v1"}])

    assert len(store._collection.records) == 1


def _table_chunk(chunk_id: str, chapter: str) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": "[表格] 表 1-1 参数\n| 参数 | 值 |\n| --- | --- |\n| 学习率 | 0.01 |",
        "doc_filename": "book.docx",
        "chapter_title": chapter,
        "chunk_index": 4,
        "element_type": "table",
        "metadata": {
            "caption": "表 1-1 参数",
            "rows": 2,
            "cols": 2,
            "table_index": 0,
            "offset": 1024,
        },
    }


def test_table_and_formula_metadata_is_persisted():
    store = make_store()

    store.index_chunks([
        _table_chunk("book.docx_Ch1_4", "第一章"),
        {
            "chunk_id": "book.docx_Ch1_5",
            "text": "$$x^{2}$$",
            "doc_filename": "book.docx",
            "chapter_title": "第一章",
            "chunk_index": 5,
            "element_type": "formula",
            "metadata": {"display": True, "offset": 1100},
        },
    ])

    table_meta = store._collection.records["book.docx_Ch1_4"]
    assert table_meta["caption"] == "表 1-1 参数"
    assert table_meta["rows"] == 2
    assert table_meta["cols"] == 2
    assert table_meta["table_index"] == 0
    assert table_meta["offset"] == 1024

    formula_meta = store._collection.records["book.docx_Ch1_5"]
    assert formula_meta["display"] is True
    assert formula_meta["element_type"] == "formula"


def test_same_table_in_different_chapters_is_not_deduped():
    store = make_store()

    store.index_chunks([
        _table_chunk("book.docx_Ch1_4", "第一章"),
        _table_chunk("book.docx_Ch2_4", "第二章"),
    ])

    assert len(store._collection.records) == 2


def test_reimporting_the_same_table_is_deduped():
    store = make_store()
    chunk = _table_chunk("book.docx_Ch1_4", "第一章")

    store.index_chunks([chunk])
    store.index_chunks([{**chunk, "chunk_id": "book.docx_Ch1_4_v1"}])

    assert len(store._collection.records) == 1


def test_scanned_page_locator_is_persisted_on_text_chunks():
    store = make_store()

    store.index_chunks([{
        "chunk_id": "book.pdf_Ch1_2",
        "text": "扫描页正文",
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "chunk_index": 2,
        "element_type": "text",
        "metadata": {
            "page_start": 7,
            "page_end": 8,
            "page_image_path": "storage/images/book/page7.jpg",
            "page_image_paths": (
                '[{"page": 7, "path": "storage/images/book/page7.jpg"}, '
                '{"page": 8, "path": "storage/images/book/page8.jpg"}]'
            ),
        },
    }])

    meta = store._collection.records["book.pdf_Ch1_2"]
    assert meta["page_start"] == 7
    assert meta["page_end"] == 8
    assert meta["page_image_path"] == "storage/images/book/page7.jpg"
    assert "page_image_paths" in meta


def test_text_chunk_metadata_is_unchanged():
    store = make_store()

    store.index_chunks([{
        "chunk_id": "book.pdf_Ch1_0",
        "text": "普通正文",
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "chunk_index": 0,
        "element_type": "text",
        "metadata": {},
    }])

    meta = store._collection.records["book.pdf_Ch1_0"]
    assert meta == {
        "doc_filename": "book.pdf",
        "chapter_title": "第一章",
        "chunk_index": 0,
        "element_type": "text",
        "owner_id": "",
    }
