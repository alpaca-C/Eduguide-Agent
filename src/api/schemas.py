"""Shared Pydantic request/response models for all API routers."""

from __future__ import annotations

from pydantic import BaseModel


class ChapterDetectRequest(BaseModel):
    filepaths: list[str]


class ProcessRequest(BaseModel):
    filepaths: list[str]
    selected_chapters: list[str] = []


class SaveChaptersRequest(BaseModel):
    filename: str
    chapters: list[dict] = []


class ChatRequest(BaseModel):
    question: str
    session_id: str = ""
    user_id: str = ""          # 用户标识，用于跨对话情景记忆召回
    doc_filter: list[str] = []
    tutor_mode: bool = False   # 是否启用"举一反三"引导式习题讲解
    attachment_ids: list[str] = []  # 本会话附件的 id 列表（为空则使用会话内全部附件）
    # 联网搜索授权：ask = 需要时先询问用户；allow/deny = 用户已选择
    web_search_permission: str = "ask"
    # 用户在“检索范围”澄清面板中选择“全部教材”后重发时置 true，
    # 避免再次弹窗。
    skip_doc_clarification: bool = False
