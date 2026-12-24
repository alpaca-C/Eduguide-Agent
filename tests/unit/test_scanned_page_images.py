# Scanned-PDF page images survive import and reach the chunk metadata.

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from src.documents.chunker import chunk_document
from src.documents.parser import (
    Document,
    _parse_pdf_unstructured,
    _safe_image_stem,
)


def test_image_folder_strips_windows_trailing_space():
    # Windows creates the folder without the trailing space, then Pixmap.save
    # with the original stem fails "No such file or directory".
    assert _safe_image_stem(Path("数据库系统概论（第5版） .pdf")) == "数据库系统概论（第5版）"
    assert _safe_image_stem(Path("a?b*.pdf")) == "a_b_"
    assert _safe_image_stem(Path(" .pdf")) == "document"


def _page_doc() -> Document:
    first = "第一页内容。"
    second = "第二页内容。"
    content = first + "\n\n" + second
    return Document(
        filename="book.pdf",
        content=content,
        metadata={"page_spans": [
            {
                "page": 3,
                "start": 0,
                "end": len(first),
                "image_path": "storage/images/book/page3.jpg",
            },
            {
                "page": 4,
                "start": len(first) + 2,
                "end": len(content),
                "image_path": "storage/images/book/page4.jpg",
            },
        ]},
    )


def test_text_chunk_carries_page_and_image_locator():
    chunks = chunk_document(_page_doc(), chunk_size=800)

    assert len(chunks) == 1
    meta = chunks[0].metadata
    assert meta["page_start"] == 3
    assert meta["page_end"] == 4
    assert meta["page_image_path"] == "storage/images/book/page3.jpg"
    assert json.loads(meta["page_image_paths"]) == [
        {"page": 3, "path": "storage/images/book/page3.jpg"},
        {"page": 4, "path": "storage/images/book/page4.jpg"},
    ]


def test_chunks_split_across_pages_keep_their_own_page():
    first = "第一页内容。" * 20
    second = "第二页内容。" * 20
    content = first + "\n\n" + second
    doc = Document(
        filename="book.pdf",
        content=content,
        metadata={"page_spans": [
            {"page": 7, "start": 0, "end": len(first),
             "image_path": "storage/images/book/page7.jpg"},
            {"page": 8, "start": len(first) + 2, "end": len(content),
             "image_path": "storage/images/book/page8.jpg"},
        ]},
    )

    chunks = chunk_document(doc, chunk_size=100)
    page_starts = {c.metadata.get("page_start") for c in chunks}
    assert 7 in page_starts
    assert 8 in page_starts


def test_scanned_parser_saves_page_images_and_spans(tmp_path, monkeypatch):
    saved = []

    class FakePixmap:
        def __init__(self, index):
            self.index = index

        def tobytes(self, output="png"):
            return f"page{self.index}".encode()

        def save(self, filename, jpg_quality=95):
            saved.append(str(filename))
            with open(filename, "wb") as f:
                f.write(b"jpeg")

    class FakePage:
        def __init__(self, index):
            self.index = index

        def get_pixmap(self, dpi=200):
            return FakePixmap(self.index)

    class FakeDoc:
        def __len__(self):
            return 2

        def __getitem__(self, index):
            return FakePage(index)

        def close(self):
            pass

    class FakeOCR:
        vlm_threshold = 0.5

        def preload(self):
            pass

        def recognize(self, image):
            index = int(bytes(image).decode().removeprefix("page"))
            return [
                ([[0, 0], [1, 0], [1, 1], [0, 1]], f"第{index + 1}页文字", 0.99),
            ]

        def needs_vlm(self, text, confidence):
            return False

    import fitz
    import src.documents.ocr as ocr_module
    import src.documents.parser as parser_module

    monkeypatch.setattr(fitz, "open", lambda path: FakeDoc())
    monkeypatch.setattr(parser_module, "_ensure_image_dir", lambda path: tmp_path)
    monkeypatch.setattr(ocr_module, "get_ocr_engine", lambda: FakeOCR())
    # Both the raster input and OCR results are synthetic. Keep the optional
    # OpenCV dependency out of this test of page mapping and file retention.
    decoder = SimpleNamespace(IMREAD_COLOR=1, imdecode=lambda buf, flags: bytes(buf))
    monkeypatch.setitem(sys.modules, "cv2", decoder)

    parsed = _parse_pdf_unstructured(tmp_path / "book.pdf", 1, 2)

    assert len(saved) == 2
    assert parsed.content == "第1页文字\n\n第2页文字"
    assert parsed.metadata["page_images"] == [
        {"page": 1, "path": str(tmp_path / "page1.jpg")},
        {"page": 2, "path": str(tmp_path / "page2.jpg")},
    ]
    spans = parsed.metadata["page_spans"]
    assert [s["page"] for s in spans] == [1, 2]
    assert spans[0]["start"] == 0
    assert spans[0]["end"] == len("第1页文字")
    assert spans[1]["start"] == len("第1页文字") + 2
