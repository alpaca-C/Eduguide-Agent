# PPTX import: text per slide, embedded pictures, tables, speaker notes.

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image
from pptx import Presentation
from pptx.util import Inches

from src.documents.attachments import extract_document_chunks
from src.documents.parser import parse_document


def _png(color=(255, 0, 0, 255)) -> bytes:
    buf = BytesIO()
    Image.new("RGBA", (2, 2), color).save(buf, "PNG")
    return buf.getvalue()


_PNG = _png()
_PNG_2 = _png((0, 128, 255, 255))


@pytest.fixture
def image_root(tmp_path, monkeypatch):
    """Keep extracted images out of the repository's storage/ directory."""
    import src.documents.parser as parser

    root = tmp_path / "images"

    def fake_ensure(filepath):
        d = root / filepath.stem
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(parser, "_ensure_image_dir", fake_ensure)
    return root


def _deck(path: Path) -> Presentation:
    prs = Presentation()

    slide = prs.slides.add_slide(prs.slide_layouts[1])  # Title and Content
    slide.shapes.title.text = "第一章 绪论"
    slide.placeholders[1].text = "这是第一页的正文，介绍研究对象。"
    slide.shapes.add_picture(BytesIO(_PNG), Inches(1), Inches(1))
    slide.notes_slide.notes_text_frame.text = "重点：定义与范围"

    slide2 = prs.slides.add_slide(prs.slide_layouts[5])  # Title Only
    slide2.shapes.title.text = "第二章 方法"
    table = slide2.shapes.add_table(
        2, 2, Inches(1), Inches(1), Inches(4), Inches(2),
    ).table
    table.cell(0, 0).text = "步骤"
    table.cell(0, 1).text = "说明"
    table.cell(1, 0).text = "收集"
    table.cell(1, 1).text = "整理资料"

    prs.save(path)
    return prs


def test_pptx_text_images_tables_and_notes(tmp_path, image_root):
    path = tmp_path / "课件.pptx"
    _deck(path)

    parsed = parse_document(path)

    assert parsed.metadata["format"] == "pptx"
    assert parsed.metadata["slide_count"] == 2
    assert parsed.page_count == 2

    assert "第一章 绪论" in parsed.content
    assert "这是第一页的正文" in parsed.content
    assert "[备注] 重点：定义与范围" in parsed.content
    assert "第二章 方法" in parsed.content

    # One page span per slide, in character order.
    spans = parsed.metadata["page_spans"]
    assert [s["page"] for s in spans] == [1, 2]
    assert spans[0]["start"] == 0
    assert spans[1]["start"] > spans[0]["end"]

    images = [e for e in parsed.elements if e.element_type == "image"]
    assert len(images) == 1
    image = images[0]
    assert image.metadata["source"] == "pptx"
    assert image.metadata["page"] == 1
    assert image.caption == "第一章 绪论"
    saved = image_root / "课件" / Path(image.image_path).name
    assert saved.exists()

    tables = [e for e in parsed.elements if e.element_type == "table"]
    assert len(tables) == 1
    assert tables[0].metadata["page"] == 2
    assert "步骤" in tables[0].markdown
    assert "整理资料" in tables[0].markdown
    assert parsed.metadata["images_extracted"] == 1
    assert parsed.metadata["tables_extracted"] == 1


def test_pptx_max_pages_limits_preview(tmp_path, image_root):
    path = tmp_path / "preview.pptx"
    _deck(path)

    parsed = parse_document(path, max_pages=1)

    assert parsed.metadata["slide_count"] == 1
    assert parsed.metadata["total_slides"] == 2
    assert "第一章 绪论" in parsed.content
    assert "第二章 方法" not in parsed.content


def test_pptx_reused_image_is_extracted_once(tmp_path, image_root):
    prs = Presentation()
    for i in range(2):
        slide = prs.slides.add_slide(prs.slide_layouts[5])
        slide.shapes.title.text = f"第{i + 1}页"
        slide.shapes.add_picture(BytesIO(_PNG), Inches(1), Inches(1))
    path = tmp_path / "dedup.pptx"
    prs.save(path)

    parsed = parse_document(path)
    images = [e for e in parsed.elements if e.element_type == "image"]
    assert len(images) == 1
    assert parsed.metadata["image_count"] == 2
    assert parsed.metadata["images_extracted"] == 1


def test_pptx_table_only_deck_still_imports(tmp_path):
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])  # Blank
    table = slide.shapes.add_table(
        2, 2, Inches(1), Inches(1), Inches(4), Inches(2),
    ).table
    table.cell(0, 0).text = "A"
    table.cell(1, 1).text = "B"
    path = tmp_path / "table_only.pptx"
    prs.save(path)

    parsed = parse_document(path)
    assert parsed.content == ""
    assert len(parsed.elements) == 1


def test_empty_pptx_raises(tmp_path):
    path = tmp_path / "empty.pptx"
    Presentation().save(path)

    with pytest.raises(ValueError, match="没有可提取"):
        parse_document(path)


def test_legacy_ppt_has_a_clear_error(tmp_path):
    path = tmp_path / "legacy.ppt"
    path.write_bytes(b"not a real ppt")

    with pytest.raises(ValueError, match="另存为 .pptx"):
        parse_document(path)


def test_pptx_attachment_chunks_keep_slide_numbers(tmp_path):
    path = tmp_path / "chat.pptx"
    _deck(path)

    chunks, status = extract_document_chunks(path)

    assert status == "ok"
    assert {c["page"] for c in chunks} == {1, 2}
    assert any("第一章 绪论" in c["text"] for c in chunks)
    assert any("整理资料" in c["text"] for c in chunks)
