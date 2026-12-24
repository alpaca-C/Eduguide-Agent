# The visual_read tool only reads images under storage/images and returns
# evidence plus the citations it actually sent to the model.

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.harness import BudgetExceeded
from src.tools import visual_read as visual_read_module
from src.tools.visual_read import describe_attached_images, visual_read


@pytest.mark.asyncio
async def test_visual_read_caps_and_filters_images(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    outside = tmp_path.parent / "outside.jpg"
    outside.write_bytes(b"jpeg")
    images = []
    for i in range(5):
        path = tmp_path / f"page{i + 1}.jpg"
        path.write_bytes(b"jpeg")
        images.append({"path": str(path), "page": i + 1})

    seen = {}

    async def fake_describe(query, citations):
        seen["query"] = query
        seen["citations"] = citations
        return "第1页图中箭头从输入指向输出。"

    monkeypatch.setattr(visual_read_module, "_describe_images", fake_describe)

    result = await visual_read(
        "图 3-2 的流程是什么？",
        [{"path": str(outside), "page": 99}, *images],
        max_images=2,
    )

    assert result.content == "第1页图中箭头从输入指向输出。"
    assert len(result.metadata["images"]) == 2
    assert [i["page"] for i in result.metadata["images"]] == [1, 2]
    assert all(i["url"].startswith("/storage/images/") for i in result.metadata["images"])
    assert seen["query"] == "图 3-2 的流程是什么？"
    assert len(seen["citations"]) == 2


@pytest.mark.asyncio
async def test_visual_read_without_valid_images_skips_vlm(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    called = False

    async def fake_describe(query, citations):
        nonlocal called
        called = True
        return "should not run"

    monkeypatch.setattr(visual_read_module, "_describe_images", fake_describe)

    result = await visual_read("看图", [{"path": str(tmp_path.parent / "nope.jpg")}])

    assert result.content == ""
    assert result.metadata["images"] == []
    assert called is False


@pytest.mark.asyncio
async def test_visual_read_keeps_citations_when_vlm_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    path = tmp_path / "page4.jpg"
    path.write_bytes(b"jpeg")

    async def fake_describe(query, citations):
        return ""

    monkeypatch.setattr(visual_read_module, "_describe_images", fake_describe)

    result = await visual_read("第4页的图", [{"path": str(path), "page": 4}])

    assert result.content == ""
    assert len(result.metadata["images"]) == 1
    assert result.metadata["images"][0]["page"] == 4


class _FakeVisionLLM:
    model_name = "vision-test"


@pytest.mark.asyncio
async def test_page_vlm_call_uses_harness_agent_name(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    path = tmp_path / "page1.png"
    path.write_bytes(b"png")
    calls = {}

    async def fake_invoke(llm, messages, *, agent_name="unknown", model=""):
        calls.update(agent=agent_name, model=model, messages=messages)
        return SimpleNamespace(content="图中是一条曲线")

    monkeypatch.setattr(visual_read_module, "_vision_llm", lambda: _FakeVisionLLM())
    monkeypatch.setattr(visual_read_module, "invoke_llm", fake_invoke)

    result = await visual_read("看图", [{"path": str(path), "page": 1}])

    assert result.content == "图中是一条曲线"
    assert calls["agent"] == "VisualRead"
    assert calls["model"] == "vision-test"
    # text prompt + one image part
    assert len(calls["messages"][0].content) == 2


@pytest.mark.asyncio
async def test_attachment_vlm_call_uses_its_own_agent_name(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_chat_upload_root", lambda: tmp_path)
    path = tmp_path / "homework.png"
    path.write_bytes(b"png")
    calls = {}

    async def fake_invoke(llm, messages, *, agent_name="unknown", model=""):
        calls.update(agent=agent_name, model=model)
        return SimpleNamespace(content="题目：求加速度")

    monkeypatch.setattr(visual_read_module, "_vision_llm", lambda: _FakeVisionLLM())
    monkeypatch.setattr(visual_read_module, "invoke_llm", fake_invoke)

    text, citations = await describe_attached_images("这道题怎么做", [str(path)])

    assert text == "题目：求加速度"
    assert len(citations) == 1
    assert calls["agent"] == "AttachmentVision"


@pytest.mark.asyncio
async def test_visual_tokens_count_toward_request_budget(tmp_path, monkeypatch):
    from src.harness import _request_counters, get_hook_manager, init_hooks

    init_hooks()
    get_hook_manager().begin_request("test-visual")

    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    path = tmp_path / "page3.png"
    path.write_bytes(b"png")

    class FakeLLM:
        model_name = "vision-test"

        async def ainvoke(self, messages):
            return SimpleNamespace(
                content="图中有坐标轴",
                response_metadata={
                    "token_usage": {"prompt_tokens": 1500, "completion_tokens": 50},
                },
            )

    monkeypatch.setattr(visual_read_module, "_vision_llm", lambda: FakeLLM())

    result = await visual_read("看图", [{"path": str(path), "page": 3}])

    counters = _request_counters.get()
    assert result.content == "图中有坐标轴"
    assert counters.llm_calls == 1
    assert counters.prompt_tokens == 1500
    assert counters.completion_tokens == 50


@pytest.mark.asyncio
async def test_budget_exhausted_skips_vlm_but_keeps_citations(tmp_path, monkeypatch):
    monkeypatch.setattr(visual_read_module, "_storage_root", lambda: tmp_path)
    path = tmp_path / "page2.png"
    path.write_bytes(b"png")

    async def fake_invoke(*args, **kwargs):
        raise BudgetExceeded("tokens", 90000, 80000)

    monkeypatch.setattr(visual_read_module, "_vision_llm", lambda: _FakeVisionLLM())
    monkeypatch.setattr(visual_read_module, "invoke_llm", fake_invoke)

    result = await visual_read("第2页的图", [{"path": str(path), "page": 2}])

    assert result.content == ""
    assert len(result.metadata["images"]) == 1
    assert result.metadata["images"][0]["page"] == 2
