# MinerU scanned OCR must expose per-page anchors so the parser can attach
# page numbers and page-image citations to the markdown body.

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from src.documents import parser as parser_module
from src.tools import ocr as ocr_module
from src.tools.ocr import MinerUResult


class FakeResponse:
    def __init__(self, content: bytes):
        self.content = content

    def raise_for_status(self):
        pass


def _result_zip(md: str, content_list: list[dict]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("book.md", md)
        zf.writestr("book_content_list.json", json.dumps(content_list, ensure_ascii=False))
    return buf.getvalue()


def test_download_and_extract_maps_content_list_pages(monkeypatch):
    md = "第一页内容。\n\n第二页内容。"
    content_list = [
        {"type": "text", "text": "第一页内容。", "page_idx": 0},
        {"type": "text", "text": "第二页内容。", "page_idx": 1},
    ]
    monkeypatch.setattr(
        ocr_module.requests, "get", lambda *a, **k: FakeResponse(_result_zip(md, content_list)),
    )

    result = ocr_module._download_and_extract(
        "https://example.test/result.zip", with_pages=True, page_offset=4,
    )

    assert isinstance(result, MinerUResult)
    assert result.text == md
    assert result.pages == [
        {"page": 5, "text": "第一页内容。"},
        {"page": 6, "text": "第二页内容。"},
    ]
    assert result.page_count == 6


def test_download_and_extract_without_content_list_still_returns_text(monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("book.md", "正文")
    monkeypatch.setattr(
        ocr_module.requests, "get", lambda *a, **k: FakeResponse(buf.getvalue()),
    )

    result = ocr_module._download_and_extract(
        "https://example.test/result.zip", with_pages=True,
    )

    assert isinstance(result, MinerUResult)
    assert result.text == "正文"
    assert result.pages == []


def test_locate_page_spans_keeps_monotonic_offsets():
    first = "第一页内容。"
    second = "第二页内容。"
    text = first + "\n\n" + second

    spans = parser_module._locate_page_spans(
        text,
        [
            {"page": 3, "text": first},
            {"page": 7, "text": second},
        ],
        {3: "page3.jpg", 7: "page7.jpg"},
    )

    assert [s["page"] for s in spans] == [3, 7]
    assert spans[0]["start"] == text.index(first)
    assert spans[0]["end"] == text.index(second)
    assert spans[1]["start"] == text.index(second)
    assert spans[1]["end"] == len(text)
    assert spans[0]["image_path"] == "page3.jpg"
    assert spans[1]["image_path"] == "page7.jpg"


def test_locate_page_spans_skips_unfindable_pages():
    text = "第一页内容。\n\n第二页内容。"

    spans = parser_module._locate_page_spans(
        text,
        [
            {"page": 3, "text": "第一页内容。"},
            {"page": 4, "text": "这一页在正文里找不到"},
            {"page": 5, "text": "第二页内容。"},
        ],
        {},
    )

    assert [s["page"] for s in spans] == [3, 5]
    assert spans[0]["end"] == text.index("第二页内容。")


def test_mineru_parser_attaches_page_spans_and_images(monkeypatch):
    first = "第一页内容。"
    second = "第二页内容。"
    text = first + "\n\n" + second

    def fake_parse_pdf(filepath, max_pages=None, page_range=None, with_pages=False):
        assert with_pages is True
        assert page_range == (2, 3)
        return MinerUResult(
            text=text,
            pages=[
                {"page": 2, "text": first},
                {"page": 3, "text": second},
            ],
            page_count=2,
        )

    class FakeDoc:
        def __len__(self):
            return 5

        def close(self):
            pass

    import fitz
    monkeypatch.setattr(ocr_module, "parse_pdf", fake_parse_pdf)
    monkeypatch.setattr(fitz, "open", lambda path: FakeDoc())
    monkeypatch.setattr(
        parser_module, "_render_pdf_page_images",
        lambda filepath, page_range=None, max_pages=None: {
            2: "storage/images/book/page2.jpg",
            3: "storage/images/book/page3.jpg",
        },
    )

    parsed = parser_module._parse_pdf_ocr(Path("book.pdf"), page_range=(2, 3))

    assert parsed.content == text
    assert parsed.page_count == 5
    assert parsed.metadata["parser"] == "mineru"
    assert parsed.metadata["page_images"] == [
        {"page": 2, "path": "storage/images/book/page2.jpg"},
        {"page": 3, "path": "storage/images/book/page3.jpg"},
    ]
    spans = parsed.metadata["page_spans"]
    assert [s["page"] for s in spans] == [2, 3]
    assert spans[0]["start"] == 0
    assert spans[0]["end"] == len(first) + 2
    assert spans[0]["image_path"] == "storage/images/book/page2.jpg"
    assert spans[1]["start"] == len(first) + 2
    assert spans[1]["end"] == len(text)
