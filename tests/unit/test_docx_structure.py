# Unit tests for DOCX structure detection and whole-document fallback planning.
#
# DOCX has no fixed page numbers, so chapter splitting relies on Heading
# styles / outline levels first, then short bold lines in a heading typeface.

from __future__ import annotations

import pytest
from docx import Document as DocxDocument
from docx.oxml.ns import qn

from src.agents.chapterizer import ChapterizerAgent
from src.api.router_knowledge import _build_file_plan, _match_segment
from src.config import Configuration
from src.documents.parser import (
    WHOLE_DOCUMENT_TITLE,
    Document,
    parse_document,
)


def _add_bold_heiti_heading(doc, text: str):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run._element.get_or_add_rPr()
    fonts = run._element.rPr.get_or_add_rFonts()
    fonts.set(qn("w:eastAsia"), "黑体")
    fonts.set(qn("w:ascii"), "黑体")
    return p


def _make_sample_docx(tmp_path):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("本章介绍课程的研究对象和基本方法。这是正文内容。")

    _add_bold_heiti_heading(doc, "第二章 静电场")
    doc.add_paragraph("静电场是电磁学的基础内容。本节定义电场强度。")

    # Body paragraph with a single bold term — must NOT become a heading.
    p = doc.add_paragraph("正文中的 ")
    p.add_run("关键术语").bold = True
    p.add_run(" 不应被当成标题，因为这里是完整句子而且篇幅较长。")

    # Bold figure caption — must NOT become a heading.
    cap = doc.add_paragraph()
    cap.add_run("图 1-1 电场线分布").bold = True

    _add_bold_heiti_heading(doc, "第三章 导体")
    doc.add_paragraph("导体内部电场为零。")

    path = tmp_path / "sample.docx"
    doc.save(path)
    return path


class TestDocxHeadings:
    def test_heading_styles_and_bold_font_are_detected(self, tmp_path):
        doc = parse_document(_make_sample_docx(tmp_path))
        headings = doc.metadata["docx_headings"]

        assert [h["title"] for h in headings] == [
            "第一章 绪论",
            "第二章 静电场",
            "第三章 导体",
        ]
        assert [h["source"] for h in headings] == ["style", "bold", "bold"]

    def test_bold_body_text_and_captions_are_rejected(self, tmp_path):
        doc = parse_document(_make_sample_docx(tmp_path))
        titles = [h["title"] for h in doc.metadata["docx_headings"]]

        assert "关键术语" not in titles
        assert not any(t.startswith("图 1-1") for t in titles)

    def test_offsets_match_content_positions(self, tmp_path):
        doc = parse_document(_make_sample_docx(tmp_path))
        for h in doc.metadata["docx_headings"]:
            assert doc.content[h["offset"]:].startswith(h["title"])

    @pytest.mark.asyncio
    async def test_chapterizer_splits_by_docx_structure(self, tmp_path):
        doc = parse_document(_make_sample_docx(tmp_path))
        chapters = await ChapterizerAgent(Configuration()).detect_all(doc)

        assert len(chapters) == 3
        assert "本章介绍课程" in chapters[0].text
        assert "静电场是电磁学" in chapters[1].text
        assert "导体内部电场为零" in chapters[2].text

    def test_file_plan_matches_all_selected_chapters(self, tmp_path):
        doc = parse_document(_make_sample_docx(tmp_path))
        chapters = [
            {"title": h["title"], "start_marker": h["title"]}
            for h in doc.metadata["docx_headings"]
        ]
        segments, missing = _build_file_plan(doc, chapters)

        assert missing == []
        text = _match_segment(segments, "第二章 静电场")
        assert text and "静电场是电磁学" in text


class TestWholeDocumentFallback:
    def test_document_without_structure_is_imported_whole(self):
        doc = Document(filename="notes.txt", content="没有任何标题的纯文本内容。" * 20)
        chapter = {"title": WHOLE_DOCUMENT_TITLE, "start_marker": ""}

        segments, missing = _build_file_plan(doc, [chapter])

        assert segments == {}
        assert missing == [chapter], "whole chapter must be flagged for full import"

    def test_plain_text_parses_through_whole_import_helper(self, tmp_path):
        from src.documents.parser import parse_document_full

        path = tmp_path / "notes.txt"
        path.write_text("第一段。\n\n第二段。", encoding="utf-8")

        doc = parse_document_full(path)
        assert "第一段" in doc.content and "第二段" in doc.content
