# Unit tests for PDF outline (bookmark TOC) chapter detection.
#
# The outline is the cheapest chapter source: no OCR, no VLM, and pages are
# physical (1-based), so page ranges can be used without a toc_offset.

from __future__ import annotations

import base64

import fitz
import pytest
from docx import Document as DocxDocument

from src.agents.chapterizer import ChapterizerAgent
from src.api.router_chapters import _add_page_range, _title_key
from src.config import Configuration
from src.documents.parser import _parse_pdf_toc, parse_document


def _make_pdf(tmp_path, toc: list[list] | None, pages: int = 40):
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_text((72, 72), f"page {i + 1} body text", fontsize=10)
    if toc:
        doc.set_toc(toc)
    path = tmp_path / "book.pdf"
    doc.save(path)
    doc.close()
    return path


def _outline_doc(tmp_path, toc, pages: int = 40):
    return parse_document(_make_pdf(tmp_path, toc, pages), max_pages=20)


class TestOutlineSelection:
    def test_chapter_level_wins_over_part_level(self, tmp_path):
        toc = [
            [1, "第一部分 力学", 3],
            [1, "第二部分 电磁学", 15],
            [2, "第1章 质点运动", 3],
            [2, "第2章 牛顿定律", 9],
            [2, "第3章 静电场", 15],
            [2, "第4章 恒定电流", 22],
        ]
        chapters = _outline_doc(tmp_path, toc).metadata["pdf_toc_chapters"]

        assert [c["title"] for c in chapters] == [
            "第1章 质点运动",
            "第2章 牛顿定律",
            "第3章 静电场",
            "第4章 恒定电流",
        ]
        assert (chapters[0]["start_page"], chapters[0]["end_page"]) == (3, 8)
        assert (chapters[2]["start_page"], chapters[2]["end_page"]) == (15, 21)
        # Last chapter runs to the end of the document.
        assert chapters[-1]["end_page"] == 40

    def test_navigation_entries_are_dropped(self, tmp_path):
        toc = [
            [1, "封面", 1],
            [1, "目录", 2],
            [1, "第1章 绪论", 3],
            [1, "第2章 静电场", 10],
            [1, "第3章 导体", 20],
        ]
        chapters = _outline_doc(tmp_path, toc).metadata["pdf_toc_chapters"]

        assert [c["title"] for c in chapters] == [
            "第1章 绪论", "第2章 静电场", "第3章 导体",
        ]
        assert chapters[0]["start_page"] == 3

    def test_section_level_does_not_beat_chapter_level(self, tmp_path):
        toc = [[1, "第1章 绪论", 3], [1, "第2章 静电场", 15]]
        toc += [[2, f"第{i}节 小节标题", 3 + i] for i in range(1, 8)]
        chapters = _outline_doc(tmp_path, toc).metadata["pdf_toc_chapters"]

        assert [c["title"] for c in chapters] == ["第1章 绪论", "第2章 静电场"]

    def test_plain_titles_fall_back_to_shallowest_level(self, tmp_path):
        toc = [
            [1, "绪论", 3],
            [1, "静电场", 12],
            [2, "电荷", 13],
            [2, "电场强度", 16],
        ]
        chapters = _outline_doc(tmp_path, toc).metadata["pdf_toc_chapters"]

        assert [c["title"] for c in chapters] == ["绪论", "静电场"]

    def test_pdf_without_outline_returns_none(self, tmp_path):
        assert _parse_pdf_toc(_make_pdf(tmp_path, None)) is None

    def test_single_entry_outline_is_rejected(self, tmp_path):
        assert _parse_pdf_toc(_make_pdf(tmp_path, [[1, "第1章 只有一章", 3]])) is None


class TestOutlineParsing:
    def test_outline_skips_vlm_scan(self, tmp_path, monkeypatch):
        import src.documents.parser as parser_mod

        calls: list[tuple] = []
        monkeypatch.setattr(
            parser_mod, "_parse_pdf_vlm",
            lambda *a, **k: calls.append((a, k)) or None,
        )
        toc = [[1, "第1章 绪论", 3], [1, "第2章 静电场", 15]]
        doc = parse_document(_make_pdf(tmp_path, toc), max_pages=20)

        assert calls == [], "outline must suppress the VLM TOC scan"
        assert len(doc.metadata["pdf_toc_chapters"]) == 2

    @pytest.mark.asyncio
    async def test_chapterizer_uses_outline_without_llm(self, tmp_path, monkeypatch):
        async def _boom(*args, **kwargs):
            raise AssertionError("LLM detection must not run for a PDF outline")

        monkeypatch.setattr(ChapterizerAgent, "_llm_detect", _boom)

        toc = [[1, "第1章 绪论", 3], [1, "第2章 静电场", 15]]
        doc = parse_document(_make_pdf(tmp_path, toc), max_pages=20)
        chapters = await ChapterizerAgent(Configuration()).detect_all(doc)

        assert [c.title for c in chapters] == ["第1章：绪论", "第2章：静电场"]
        assert chapters[0].start_marker == "第1章 绪论"
        assert "第3-14页" in chapters[0].text

    def test_router_matches_normalized_title_to_raw_outline_title(self):
        ranges: dict[str, dict] = {}
        _add_page_range(
            ranges, {"title": "第一章 绪论", "start_page": 3, "end_page": 9},
        )

        # The detected title is "第一章：绪论" (normalized), the outline keeps
        # the raw spacing — the punctuation-insensitive key bridges them.
        assert ranges[_title_key("第一章：绪论")]["start_page"] == 3


class TestImageOnlyDocx:
    _PNG_1PX = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGA"
        "hKmMIQAAAABJRU5ErkJggg=="
    )

    def test_docx_of_scanned_images_fails_loudly(self, tmp_path):
        png = tmp_path / "scan.png"
        png.write_bytes(self._PNG_1PX)

        doc = DocxDocument()
        doc.add_picture(str(png))
        path = tmp_path / "scanned.docx"
        doc.save(path)

        with pytest.raises(ValueError, match="图片"):
            parse_document(path)
