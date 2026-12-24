# DOCX image extraction: figures are saved per book and carry chapter offsets.

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pytest
from docx import Document as DocxDocument
from PIL import Image

from src.api.router_knowledge import _elements_for_text
from src.documents.parser import parse_document


def _png(color=(0, 0, 0, 0)) -> bytes:
    """A valid tiny PNG; distinct colors produce distinct image parts."""
    buf = BytesIO()
    Image.new("RGBA", (2, 2), color).save(buf, "PNG")
    return buf.getvalue()


_PNG = _png((255, 0, 0, 255))
_PNG_2 = _png((0, 128, 255, 255))


@pytest.fixture
def image_root(tmp_path, monkeypatch):
    """Keep test images out of the repository's storage/ directory."""
    import src.documents.parser as parser

    root = tmp_path / "images"

    def fake_ensure(filepath):
        d = root / filepath.stem
        d.mkdir(parents=True, exist_ok=True)
        return d

    monkeypatch.setattr(parser, "_ensure_image_dir", fake_ensure)
    return root


def _add_picture(paragraph, data: bytes = _PNG):
    paragraph.add_run().add_picture(BytesIO(data))


def test_docx_image_saved_with_caption_and_offset(tmp_path, image_root):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论")
    doc.add_paragraph("这是正文内容，介绍本章的研究对象。")
    _add_picture(doc.add_paragraph())
    doc.add_paragraph("图 1-1 系统架构图")
    doc.add_paragraph("第二章 方法")
    doc.add_paragraph("第二章的正文。")

    path = tmp_path / "book.docx"
    doc.save(path)

    parsed = parse_document(path)

    assert len(parsed.elements) == 1
    image = parsed.elements[0]
    assert image.element_type == "image"
    assert image.caption == "图 1-1 系统架构图"
    assert image.metadata["source"] == "docx"
    assert isinstance(image.metadata["offset"], int)

    saved = image_root / "book" / Path(image.image_path).name
    assert saved.exists(), "image must live under storage/images/{book}/"
    assert parsed.metadata["images_extracted"] == 1


def test_docx_reused_image_is_extracted_once(tmp_path, image_root):
    doc = DocxDocument()
    doc.add_paragraph("正文。")
    p = doc.add_paragraph()
    run = p.add_run()
    run.add_picture(BytesIO(_PNG))
    run.add_picture(BytesIO(_PNG))

    path = tmp_path / "dedup.docx"
    doc.save(path)

    parsed = parse_document(path)
    assert len(parsed.elements) == 1


def test_docx_images_are_assigned_to_their_chapter(tmp_path, image_root):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论", style="Heading 1")
    doc.add_paragraph("第一章正文。")
    _add_picture(doc.add_paragraph())
    doc.add_paragraph("图 1-1 第一章示意图")
    doc.add_paragraph("第二章 方法", style="Heading 1")
    doc.add_paragraph("第二章正文。")
    _add_picture(doc.add_paragraph(), _PNG_2)
    doc.add_paragraph("图 2-1 第二章示意图")

    path = tmp_path / "chapters.docx"
    doc.save(path)
    parsed = parse_document(path)

    from src.api.router_knowledge import _build_segments
    segments = _build_segments(parsed, [
        {"title": "第一章 绪论", "start_marker": "第一章 绪论"},
        {"title": "第二章 方法", "start_marker": "第二章 方法"},
    ])

    first = _elements_for_text(parsed, segments["第一章绪论"])
    second = _elements_for_text(parsed, segments["第二章方法"])

    assert [im.caption for im in first] == ["图 1-1 第一章示意图"]
    assert [im.caption for im in second] == ["图 2-1 第二章示意图"]


def test_docx_without_images_creates_no_image_dir(tmp_path, image_root):
    doc = DocxDocument()
    doc.add_paragraph("第一章 绪论")
    doc.add_paragraph("没有图片的普通正文。")

    path = tmp_path / "text_only.docx"
    doc.save(path)

    parsed = parse_document(path)
    assert parsed.elements == []
    assert not image_root.exists()
