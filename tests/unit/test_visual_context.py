# On-demand visual evidence: citations come from retrieval metadata, and the
# vision model is only invoked for questions that actually point at visuals.

from __future__ import annotations

import json

import pytest

from src.agents.qa import visual_context
from src.tools import ToolResult
from src.tools import visual_read as visual_read_tool


def _result_with_page(path, page=4) -> ToolResult:
    return ToolResult(
        tool_name="rag_search",
        query="注意力机制图",
        content="片段内容",
        metadata={"retrieved_items": [{
            "chunk_id": "book.pdf_Ch1_0",
            "text": "注意力机制",
            "doc_filename": "book.pdf",
            "chapter_title": "第一章",
            "element_type": "text",
            "metadata": {
                "page_start": page,
                "page_end": page,
                "page_image_path": str(path),
                "page_image_paths": json.dumps(
                    [{"page": page, "path": str(path)}], ensure_ascii=False,
                ),
            },
        }]},
    )


def test_visual_question_detection():
    assert visual_context.looks_visual_question("图 3-2 的流程是什么？")
    assert visual_context.looks_visual_question("这个表格说明了什么")
    assert visual_context.looks_visual_question("第 12 页的公式怎么推导")
    assert not visual_context.looks_visual_question("什么是注意力机制")


def test_collects_citations_and_builds_url(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_tool, "_storage_root", lambda: tmp_path)
    image = tmp_path / "page4.jpg"
    image.write_bytes(b"jpeg")

    citations = visual_context.collect_visual_citations(
        [_result_with_page(image)], max_images=3,
    )

    assert len(citations) == 1
    assert citations[0]["page"] == 4
    assert citations[0]["url"] == "/storage/images/page4.jpg"
    assert citations[0]["doc_filename"] == "book.pdf"


def test_citations_are_deduped_and_capped(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_tool, "_storage_root", lambda: tmp_path)
    images = []
    for i in range(5):
        path = tmp_path / f"page{i}.jpg"
        path.write_bytes(b"jpeg")
        images.append(path)

    citations = visual_context.collect_visual_citations(
        [_result_with_page(images[0]), _result_with_page(images[0]),
         _result_with_page(images[1])],
        max_images=2,
    )

    assert [c["path"] for c in citations] == [str(images[0]), str(images[1])]


@pytest.mark.asyncio
async def test_non_visual_question_skips_vlm(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_tool, "_storage_root", lambda: tmp_path)
    image = tmp_path / "page4.jpg"
    image.write_bytes(b"jpeg")
    called = False

    async def fake_read(question, images, max_images=3):
        nonlocal called
        called = True
        return ToolResult(tool_name="visual_read", query=question, content="should not run")

    monkeypatch.setattr(visual_context, "visual_read", fake_read)

    text, images = await visual_context.build_visual_evidence(
        "什么是注意力机制", [_result_with_page(image)],
    )

    assert text == ""
    assert images == []
    assert called is False


@pytest.mark.asyncio
async def test_visual_question_runs_vlm_and_returns_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_tool, "_storage_root", lambda: tmp_path)
    image = tmp_path / "page4.jpg"
    image.write_bytes(b"jpeg")
    seen = {}

    async def fake_read(question, images, max_images=3):
        seen["question"] = question
        seen["citations"] = images
        return ToolResult(
            tool_name="visual_read", query=question,
            content="图中箭头从输入指向注意力层。",
        )

    monkeypatch.setattr(visual_context, "visual_read", fake_read)

    text, images = await visual_context.build_visual_evidence(
        "图 3-2 的流程是什么？", [_result_with_page(image)],
    )

    assert text == "图中箭头从输入指向注意力层。"
    assert len(images) == 1
    assert images[0]["page"] == 4
    assert seen["citations"][0]["path"] == str(image)
