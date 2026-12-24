"""Unit tests for session-attachment text extraction and context building."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import pytest

import src.documents.attachments as attachments_mod
from src.documents.attachments import (
    build_attachment_context,
    extract_document_chunks,
    extract_document_text,
    select_relevant_excerpts,
)

# 1×1 transparent PNG — enough for PyMuPDF to register an embedded image.
_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAE"
    "hQGAhKmMIQAAAABJRU5ErkJggg=="
)


def _make_pdf(tmp_path: Path, pages: list) -> Path:
    """Build a PDF where each entry is a text string or a page spec dict."""
    fitz = pytest.importorskip("fitz")
    path = tmp_path / "slides.pdf"
    doc = fitz.open()
    for spec in pages:
        if isinstance(spec, str):
            spec = {"text": spec}
        page = doc.new_page()
        text = spec.get("text") or ""
        # insert_text does not wrap; keep every line short.
        lines = [text[i:i + 50] for i in range(0, len(text), 50)][:12]
        for i, line in enumerate(lines):
            page.insert_text((72, 72 + i * 12), line)
        if spec.get("image"):
            page.insert_image(fitz.Rect(72, 300, 120, 348), stream=_TINY_PNG)
    doc.save(str(path))
    doc.close()
    return path


def _pdf_attachment(tmp_path: Path, att_id: str = "att-pdf", **extra) -> dict:
    p = _make_pdf(tmp_path, extra.pop("pages"))
    att = {
        "id": att_id,
        "session_id": "sess",
        "filename": "slides.pdf",
        "kind": "document",
        "path": str(p),
        "size": p.stat().st_size,
        "text": "",
        "status": "pending",
    }
    att.update(extra)
    return att


def _filler(tag: str) -> str:
    return tag + " " + "lorem ipsum dolor sit amet consectetur adipiscing elit " * 5

# ── Extraction ─────────────────────────────────────────────────────────

class TestExtractDocumentText:
    def test_txt(self, tmp_path):
        p = tmp_path / "a.txt"
        p.write_text("牛顿第二定律 F = ma", encoding="utf-8")
        text, status = extract_document_text(p)
        assert status == "ok"
        assert "牛顿第二定律" in text

    def test_md(self, tmp_path):
        p = tmp_path / "a.md"
        p.write_text("# 标题\n\n正文内容", encoding="utf-8")
        text, status = extract_document_text(p)
        assert status == "ok"
        assert "正文内容" in text

    def test_empty_txt(self, tmp_path):
        p = tmp_path / "empty.txt"
        p.write_text("   \n\n", encoding="utf-8")
        assert extract_document_text(p) == ("", "empty")

    def test_missing_file(self, tmp_path):
        assert extract_document_text(tmp_path / "nope.txt") == ("", "error")

    def test_unsupported_extension(self, tmp_path):
        p = tmp_path / "a.bin"
        p.write_bytes(b"\x00")
        assert extract_document_text(p) == ("", "error")

    def test_pdf_with_text_layer(self, tmp_path):
        fitz = pytest.importorskip("fitz")
        p = tmp_path / "digital.pdf"
        doc = fitz.open()
        page = doc.new_page()
        page.insert_text((72, 72), "Coulomb law F = k q1 q2 / r^2")
        doc.save(str(p))
        doc.close()

        text, status = extract_document_text(p)
        assert status == "ok"
        assert "Coulomb" in text

    def test_scanned_pdf_without_text_layer(self, tmp_path):
        fitz = pytest.importorskip("fitz")
        p = tmp_path / "scanned.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()

        text, status = extract_document_text(p)
        assert text == ""
        assert status == "scanned_pdf"


# ── Excerpt selection ──────────────────────────────────────────────────

class TestSelectRelevantExcerpts:
    def test_short_text_returned_whole(self):
        assert select_relevant_excerpts("短文本", "问题", 100) == "短文本"

    def test_empty_text(self):
        assert select_relevant_excerpts("", "问题", 100) == ""

    def test_picks_question_relevant_segment(self):
        filler = "无关内容。" * 200
        relevant = "库仑定律描述两个点电荷之间的相互作用力，公式为 F = kq1q2/r2。"
        text = f"{filler}\n\n{relevant}\n\n{filler}"
        out = select_relevant_excerpts(text, "库仑定律的公式是什么", 400)
        assert "库仑定律" in out
        assert "无关内容" not in out
        assert len(out) <= 450

    def test_no_overlap_samples_the_whole_document(self):
        text = "\n\n".join(f"第{i}段：" + "甲乙丙丁" * 40 for i in range(10))
        out = select_relevant_excerpts(text, "完全无关的提问", 200)
        assert "第0段" in out
        # The old fallback sent only the head; a later segment must also show.
        assert any(f"第{i}段" in out for i in range(1, 10))
        assert "均匀选取" in out


# ── Context block ──────────────────────────────────────────────────────

def _txt_attachment(tmp_path: Path, name: str, content: str) -> dict:
    p = tmp_path / name
    p.write_text(content, encoding="utf-8")
    return {
        "id": "att-" + name,
        "session_id": "sess",
        "filename": name,
        "kind": "document",
        "path": str(p),
        "size": p.stat().st_size,
        "text": "",
        "status": "pending",
    }


def _config(max_chars: int = 6000, top_k: int = 6):
    return SimpleNamespace(
        chat_attachment_context_chars=max_chars,
        chat_attachment_chunk_chars=800,
        chat_attachment_top_k=top_k,
        chat_attachment_visual_max_pages=3,
    )


class TestBuildAttachmentContext:
    @pytest.mark.asyncio
    async def test_empty_attachments(self):
        assert await build_attachment_context("问题", []) == ""

    @pytest.mark.asyncio
    async def test_document_is_included_with_marker(self, tmp_path):
        att = _txt_attachment(tmp_path, "notes.txt", "库仑定律：F = kq1q2/r²。")
        block = await build_attachment_context("库仑定律", [att], config=_config())
        assert "本次会话附件资料" in block
        assert "禁止写入跨会话记忆" in block
        assert "notes.txt" in block
        assert "F = kq1q2" in block

    @pytest.mark.asyncio
    async def test_scanned_pdf_directs_to_file_manager(self, tmp_path):
        fitz = pytest.importorskip("fitz")
        p = tmp_path / "scan.pdf"
        doc = fitz.open()
        doc.new_page()
        doc.save(str(p))
        doc.close()
        att = {
            "id": "att-scan", "session_id": "sess", "filename": "scan.pdf",
            "kind": "document", "path": str(p), "size": p.stat().st_size,
            "text": "", "status": "pending",
        }
        block = await build_attachment_context("第3页讲了什么", [att], config=_config())
        assert "没有可读取的文字层" in block
        assert "文件管理" in block

    @pytest.mark.asyncio
    async def test_caches_extracted_text_back_to_store(self, tmp_path):
        att = _txt_attachment(tmp_path, "notes.txt", "缓存测试内容")
        calls = []

        class FakeStore:
            def update_text(self, owner_id, attachment_id, text, status):
                calls.append((attachment_id, text, status))

        await build_attachment_context("问题", [att], config=_config(), store=FakeStore())
        assert calls and calls[0][0] == "att-notes.txt"
        assert "缓存测试内容" in calls[0][1]
        assert calls[0][2] == "ok"

    @pytest.mark.asyncio
    async def test_respects_max_chars(self, tmp_path):
        att = _txt_attachment(tmp_path, "long.txt", "库仑定律。" * 3000)
        block = await build_attachment_context("库仑定律", [att], max_chars=500)
        assert len(block) <= 900


# ── PDF page chunks ────────────────────────────────────────────────────

class TestPdfPageChunks:
    def test_pages_keep_page_numbers(self, tmp_path):
        p = _make_pdf(tmp_path, [
            "introduction to vectors",
            "boundary conditions derivation",
            "worked example of boundary conditions",
        ])
        chunks, status = extract_document_chunks(p)
        assert status == "ok"
        assert [c["page"] for c in chunks] == [1, 2, 3]
        assert "worked example" in chunks[2]["text"]
        assert chunks[2]["idx"] == 2

    def test_image_only_page_stays_addressable(self, tmp_path):
        p = _make_pdf(tmp_path, [{"text": "text page"}, {"image": True}])
        chunks, status = extract_document_chunks(p)
        assert status == "ok"
        image_chunk = next(c for c in chunks if c["page"] == 2)
        assert image_chunk["has_image"] is True
        assert image_chunk["text"] == ""

    def test_image_only_pdf_reports_scanned(self, tmp_path):
        p = _make_pdf(tmp_path, [{"image": True}])
        chunks, status = extract_document_chunks(p)
        assert status == "scanned_pdf"
        assert any(c["has_image"] for c in chunks)

    def test_blank_page_without_image_is_skipped(self, tmp_path):
        p = _make_pdf(tmp_path, [{"text": "only page"}, {}])
        chunks, _ = extract_document_chunks(p)
        assert [c["page"] for c in chunks] == [1]


# ── Session-local retrieval across turns ───────────────────────────────

class TestFollowUpRetrieval:
    @pytest.mark.asyncio
    async def test_history_finds_the_page_a_follow_up_refers_to(self, tmp_path):
        pages = [_filler(f"slide {i + 1}") for i in range(20)]
        pages[13] = _filler("slide 14 boundary worked example")
        att = _pdf_attachment(tmp_path, pages=pages)

        alone = await build_attachment_context(
            "还有什么补充吗", [att], config=_config(4000),
        )
        assert "[第 14 页]" not in alone

        with_history = await build_attachment_context(
            "还有什么补充吗", [att], config=_config(4000),
            history_questions=["What does the boundary worked example show?"],
        )
        assert "[第 14 页]" in with_history
        assert "boundary worked example" in with_history
        assert "禁止写入跨会话记忆" in with_history

    @pytest.mark.asyncio
    async def test_pdf_cites_page_numbers(self, tmp_path):
        att = _pdf_attachment(tmp_path, pages=[
            "slide one", "slide two about boundary conditions",
        ])
        block = await build_attachment_context(
            "boundary conditions", [att], config=_config(),
        )
        assert "[第 1 页]" in block
        assert "[第 2 页]" in block

    @pytest.mark.asyncio
    async def test_sessions_do_not_share_chunks(self, tmp_path):
        att = _pdf_attachment(tmp_path, att_id="att-a", pages=["boundary example"])
        store = _FakeChunkStore()
        await build_attachment_context("boundary", [att], config=_config(), store=store)
        assert store.get_chunks("", "att-a")
        assert store.get_chunks("", "att-b") == []


# ── Visual evidence reuse ──────────────────────────────────────────────

class TestVisualEvidence:
    @pytest.mark.asyncio
    async def test_visual_question_renders_pages_and_calls_vlm(
        self, tmp_path, monkeypatch,
    ):
        att = _pdf_attachment(tmp_path, att_id="att-visual", pages=[
            {"text": "overview of electrostatics"},
            {"text": "boundary conditions derivation with chart figure", "image": True},
            {"text": "worked example of boundary conditions", "image": True},
        ])
        seen = {}

        async def fake_visual_read(query, images=None, max_images=3):
            seen["query"] = query
            seen["images"] = images
            return SimpleNamespace(content="图：边界条件的示例示意图")

        import src.tools.visual_read as visual_mod
        monkeypatch.setattr(visual_mod, "visual_read", fake_visual_read)

        block = await build_attachment_context(
            "这页有图表吗 boundary chart", [att],
            config=_config(), want_visual=True,
        )

        assert "附件页面视觉证据" in block
        assert "边界条件的示例示意图" in block
        assert seen["query"] == "这页有图表吗 boundary chart"
        assert seen["images"] and seen["images"][0]["page"] == 2
        assert list((tmp_path / "pages").glob("att-visual-p*.png"))

    @pytest.mark.asyncio
    async def test_visual_section_skipped_for_text_only_question(
        self, tmp_path, monkeypatch,
    ):
        att = _pdf_attachment(tmp_path, pages=[{"text": "boundary example", "image": True}])
        called = []

        async def fake_visual_read(query, images=None, max_images=3):
            called.append(images)
            return SimpleNamespace(content="x")

        import src.tools.visual_read as visual_mod
        monkeypatch.setattr(visual_mod, "visual_read", fake_visual_read)

        block = await build_attachment_context(
            "boundary example", [att], config=_config(),
        )
        assert "附件页面视觉证据" not in block
        assert called == []


# ── Chunk cache ────────────────────────────────────────────────────────

class _FakeChunkStore:
    def __init__(self):
        self._chunks = {}
        self.texts = {}

    def get_chunks(self, owner_id, attachment_id):
        return self._chunks.get(attachment_id, [])

    def replace_chunks(self, owner_id, attachment_id, session_id, chunks):
        self._chunks[attachment_id] = chunks

    def update_text(self, owner_id, attachment_id, text, status):
        self.texts[attachment_id] = (text, status)


class TestChunkCache:
    @pytest.mark.asyncio
    async def test_pdf_chunks_are_reused_on_the_next_turn(self, tmp_path, monkeypatch):
        att = _pdf_attachment(tmp_path, pages=["boundary example slide"])
        store = _FakeChunkStore()

        first = await build_attachment_context(
            "boundary", [att], config=_config(), store=store,
        )
        assert "boundary example" in first
        assert store.get_chunks("", "att-pdf")
        assert store.texts["att-pdf"][1] == "ok"

        def boom(*args, **kwargs):
            raise AssertionError("PDF re-extracted despite cached chunks")

        monkeypatch.setattr(attachments_mod, "extract_document_chunks", boom)
        second = await build_attachment_context(
            "boundary", [att], config=_config(), store=store,
        )
        assert "boundary example" in second
        assert "[第 1 页]" in second

    @pytest.mark.asyncio
    async def test_legacy_text_cache_does_not_hide_page_numbers(self, tmp_path):
        att = _pdf_attachment(
            tmp_path, pages=["boundary example slide"],
            text="legacy cached text", status="ok",
        )
        block = await build_attachment_context("boundary", [att], config=_config())
        assert "[第 1 页]" in block
        assert "legacy cached text" not in block
