"""QA Chat endpoint — SSE streaming answer via Supervisor.

Also hosts the session-attachment endpoints used by the chat composer.
Attachments are working memory: they live for one session, are injected into
the current request's prompt, and are never indexed or written to episodic
memory.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse

from src.agents.qa.visual_context import looks_visual_question
from src.auth.dependencies import get_current_user
from src.auth.store import User
from src.documents.attachments import build_attachment_context
from src.memory.working_attachments import (
    ALLOWED_EXTENSIONS,
    AttachmentError,
    AttachmentLimitExceeded,
    AttachmentTooLarge,
)
from src.skills.skill_base import SkillInput
from src.tools.doc_scope import build_doc_catalog, doc_clarification_candidates
from src.tools.web_search import (
    WebSearchPermissionRequired,
    web_search_permission,
)

# ``store`` is unused here but tests patch it as router_chat.store.
from .deps import config, store, supervisor, working_attachments  # noqa: F401
from .schemas import ChatRequest

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

_READ_CHUNK = 1024 * 1024


# ── Attachment endpoints ────────────────────────────────────────────────

def _max_attachment_bytes() -> int:
    try:
        return int(config.chat_attachment_max_mb) * 1024 * 1024
    except (TypeError, ValueError, AttributeError):
        return 10 * 1024 * 1024


def _max_attachment_files() -> int:
    try:
        return int(config.chat_attachment_max_files)
    except (TypeError, ValueError, AttributeError):
        return 5


@router.post("/api/chat/attachments")
async def upload_chat_attachments(
    files: list[UploadFile] = File(...),
    session_id: str = Form(""),
    user: User = Depends(get_current_user),
):
    """Upload images/documents for the current QA session.

    Rejects files above ``CHAT_ATTACHMENT_MAX_MB`` with 413 and tells the
    caller to use the document manager instead.
    """
    if not files:
        raise HTTPException(400, "No files uploaded")

    sid = session_id.strip() or uuid.uuid4().hex[:12]
    max_files = _max_attachment_files()
    max_bytes = _max_attachment_bytes()

    try:
        existing = working_attachments.count(user.id, sid)
    except Exception as e:
        logger.warning("Attachment store unavailable: %s", e)
        raise HTTPException(503, "附件存储不可用")

    if existing + len(files) > max_files:
        raise HTTPException(
            400,
            f"每个会话最多 {max_files} 个附件，请先删除旧附件",
        )

    # Read + validate everything before writing, so a rejected file does not
    # leave a half-saved batch behind.
    prepared: list[tuple[str, bytes]] = []
    for f in files:
        name = Path(f.filename or "").name
        suffix = Path(name).suffix.lower()
        if not name or suffix not in ALLOWED_EXTENSIONS:
            raise HTTPException(400, f"不支持的附件格式: {suffix or name}")
        buf = bytearray()
        while True:
            chunk = await f.read(_READ_CHUNK)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise HTTPException(
                    413,
                    f"「{name}」超过 {max_bytes // (1024 * 1024)} MB，"
                    "请前往「文件管理」模块上传大文件",
                )
        if not buf:
            raise HTTPException(400, f"「{name}」是空文件")
        prepared.append((name, bytes(buf)))

    created = []
    try:
        for name, data in prepared:
            created.append(working_attachments.create(user.id, sid, name, data))
    except AttachmentTooLarge as e:
        _rollback(user.id, sid, created)
        raise HTTPException(
            413,
            f"{e}，请前往「文件管理」模块上传大文件",
        )
    except AttachmentLimitExceeded as e:
        _rollback(user.id, sid, created)
        raise HTTPException(400, str(e))
    except AttachmentError as e:
        _rollback(user.id, sid, created)
        raise HTTPException(400, str(e))
    except Exception as e:
        _rollback(user.id, sid, created)
        logger.error("Attachment save failed: %s", e)
        raise HTTPException(500, "附件保存失败")

    return {
        "session_id": sid,
        "attachments": [a.to_dict() for a in created],
        "max_mb": max_bytes // (1024 * 1024),
    }


@router.get("/api/chat/attachments")
async def list_chat_attachments(
    session_id: str = "",
    user: User = Depends(get_current_user),
):
    """List attachments currently attached to a session (owner only)."""
    if not session_id.strip():
        return {"session_id": "", "attachments": []}
    try:
        rows = working_attachments.list(user.id, session_id.strip())
    except AttachmentError as e:
        raise HTTPException(400, str(e))
    except Exception as e:
        logger.warning("Attachment list failed: %s", e)
        return {"session_id": session_id, "attachments": []}
    return {
        "session_id": session_id,
        "attachments": [a.to_dict() for a in rows],
    }


@router.delete("/api/chat/attachments/{attachment_id}")
async def delete_chat_attachment(
    attachment_id: str,
    session_id: str = "",
    user: User = Depends(get_current_user),
):
    """Remove one attachment from the session (also deletes its file)."""
    sid = session_id.strip()
    if not sid:
        raise HTTPException(400, "session_id is required")
    try:
        deleted = working_attachments.delete(user.id, sid, attachment_id)
    except AttachmentError as e:
        raise HTTPException(400, str(e))
    if not deleted:
        raise HTTPException(404, "Attachment not found")
    return {"deleted": attachment_id, "session_id": sid}


def _rollback(owner_id: str, session_id: str, created: list):
    for att in created:
        try:
            working_attachments.delete(owner_id, session_id, att.id)
        except Exception as e:
            logger.warning("Attachment rollback failed for %s: %s", att.id, e)


def _recent_user_questions(session_id: str, limit: int = 2,
                           owner_id: str = "") -> list[str]:
    """Recent user questions for attachment chunk ranking.

    Follow-ups like "这里面的示例" carry no useful terms on their own; the
    previous question(s) let the session-local index find the right slide.
    """
    try:
        memory = getattr(supervisor, "_memory", None)
        short_term = getattr(memory, "short_term", None)
        getter = getattr(short_term, "get_history", None)
        if not callable(getter):
            return []
        try:
            history = getter(session_id, owner_id=owner_id)
        except TypeError:  # older/lightweight stores without the owner kwarg
            history = getter(session_id)
        if not isinstance(history, list):
            return []
        questions: list[str] = []
        for msg in history:
            if not isinstance(msg, dict) or msg.get("role") != "user":
                continue
            content = str(msg.get("content") or "")
            content = content.split("\n\n📎 附件：")[0].strip()
            if content:
                questions.append(content)
        return questions[-limit:]
    except Exception as e:
        logger.warning("Failed to load attachment history: %s", e)
        return []


# ── Chat endpoint ───────────────────────────────────────────────────────

@router.post("/api/chat")
async def chat(req: ChatRequest, user: User = Depends(get_current_user)):
    """Answer a question with SSE streaming (scoped to the signed-in user)."""
    # Resolve session first so attachments can be looked up.
    session_id = req.session_id
    if not session_id:
        session_id = str(uuid.uuid4())[:12]

    # Bind the session to this user before touching its data. A session id
    # that belongs to somebody else is indistinguishable from a missing one.
    try:
        supervisor._memory.short_term.ensure_session(
            session_id, user.id, req.question.strip()[:40],
        )
    except PermissionError:
        raise HTTPException(404, "Session not found")
    except Exception as e:
        logger.warning("Failed to bind session %s to user %s: %s",
                       session_id, user.id, e)
        raise HTTPException(503, "会话存储不可用")

    question = req.question.strip()
    attachment_rows = []
    try:
        attachment_rows = working_attachments.get(
            user.id, session_id, req.attachment_ids or None,
        )
    except Exception as e:
        logger.warning("Failed to load session attachments: %s", e)

    if not question and not attachment_rows:
        raise HTTPException(400, "Question is empty")
    question_for_answer = question or "请分析我上传的附件"
    history_questions = _recent_user_questions(session_id, owner_id=user.id)
    want_visual = looks_visual_question(question_for_answer)

    filter_docs = set(req.doc_filter) if req.doc_filter else set()

    # A vague reference ("这两本书") with no explicit selection is the one case
    # where guessing is worse than asking.  The check is lexical and only
    # runs when the user has not already picked a scope.
    clarify_candidates: list[str] = []
    if not req.skip_doc_clarification and not filter_docs:
        clarify_candidates = doc_clarification_candidates(
            question_for_answer, filter_docs, build_doc_catalog(owner_id=user.id),
        )

    if supervisor is None:
        raise HTTPException(503, "QA service not initialized")

    logger.info(
        "[CHAT] session=%s question=%s... user=%s attachments=%d",
        session_id, question_for_answer[:60], user.id, len(attachment_rows),
    )

    # Save user message (filenames only — attachment contents never enter
    # short-term session messages, and never enter episodic memory).
    stored_question = question_for_answer
    if attachment_rows:
        names = "、".join(a.filename for a in attachment_rows)
        stored_question = f"{stored_question}\n\n📎 附件：{names}"
    # Don't persist the turn before a clarification round: the user will
    # re-send it with a scope, and that send is the one to save.
    if not clarify_candidates:
        try:
            supervisor._memory.short_term.add_message(session_id, "user", stored_question)
            supervisor._memory.short_term.save_session(
                session_id, question_for_answer[:40], "[]", "", owner_id=user.id,
            )
        except Exception as e:
            logger.warning("Failed to save initial session message: %s", e)

    # Build SkillInput — API layer injects QA-specific params
    skill_input = SkillInput(
        question=question_for_answer,
        params={
            "user_id": user.id,
            "doc_filter": filter_docs if filter_docs else None,
            "tutor_mode": req.tutor_mode,
            "attachments": [a.to_dict() for a in attachment_rows],
            "attachment_context": "",
        },
    )

    def _sse(data: dict) -> str:
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"

    async def event_stream():
        from src.harness import _agent_name, get_hook_manager, set_request_id
        rid = set_request_id()
        get_hook_manager().begin_request(rid)
        _agent_name.set("Supervisor")

        if clarify_candidates:
            logger.info(
                "[CHAT] doc scope clarification for '%s' (%d candidates)",
                question_for_answer[:40], len(clarify_candidates),
            )
            try:
                get_hook_manager().finish_request(
                    session_id=session_id, question=question_for_answer,
                    route="doc_scope_confirm", rounds=0,
                )
            except Exception as e:
                logger.warning("Failed to flush request stats: %s", e)
            yield _sse({
                "type": "doc_scope_required",
                "session_id": session_id,
                "question": question_for_answer,
                "candidates": clarify_candidates,
                "allow_multiple": True,
                "text": "这个问题涉及多本教材，请选择要检索的范围。",
            })
            return

        yield _sse({"type": "status", "text": "正在分析问题...", "session_id": session_id})
        await asyncio.sleep(0.1)

        # Attachment text is read lazily so the SSE stream starts immediately.
        if attachment_rows:
            status_text = "正在读取附件..."
            if want_visual and any(
                (a.path or "").lower().endswith(".pdf") for a in attachment_rows
            ):
                status_text = "正在读取附件并查看图表..."
            yield _sse({"type": "status", "text": status_text, "session_id": session_id})
            try:
                context = await build_attachment_context(
                    question_for_answer, attachment_rows,
                    config=config, store=working_attachments,
                    history_questions=history_questions,
                    want_visual=want_visual,
                )
                skill_input.params["attachment_context"] = context
                logger.info(
                    "[ATTACHMENT] session=%s files=%d visual=%s context_chars=%d",
                    session_id, len(attachment_rows), want_visual, len(context),
                )
            except Exception as e:
                logger.warning("Attachment context build failed: %s", e)

        reply = ""
        rounds = 0
        tool_calls_count = 0
        route = ""
        images: list[dict] = []
        books_used: list[str] = []

        permission = req.web_search_permission
        if permission not in {"ask", "allow", "deny"}:
            permission = "ask"

        try:
            with web_search_permission(permission):
                result = await supervisor.run(skill_input, session_id=session_id)
            reply = result.reply
            rounds = result.rounds
            tool_calls_count = result.tool_calls
            route = result.route
            images = getattr(result, "images", []) or []
            books_used = getattr(result, "books_used", []) or []
            if tool_calls_count:
                yield _sse({
                    "type": "status",
                    "text": f"已检索 {tool_calls_count} 次，正在生成回答...",
                    "session_id": session_id,
                })
                await asyncio.sleep(0.1)
        except WebSearchPermissionRequired as e:
            # The answer is paused, not failed: the frontend asks the user,
            # then re-sends the same question with allow/deny.
            logger.info(
                "[CHAT] web search confirmation requested for '%s' (%d queries)",
                question_for_answer[:40], len(e.queries),
            )
            # Roll back the optimistic user message so the approved retry
            # doesn't leave the question twice in the session history.
            try:
                supervisor._memory.short_term.delete_last_message(
                    session_id, "user",
                )
            except Exception as rollback_err:
                logger.warning("Failed to roll back user message: %s", rollback_err)
            try:
                get_hook_manager().finish_request(
                    session_id=session_id, question=question_for_answer,
                    route="web_search_confirm", rounds=0,
                )
            except Exception as hook_err:
                logger.warning("Failed to flush request stats: %s", hook_err)
            yield _sse({
                "type": "confirm_web_search",
                "session_id": session_id,
                "question": question_for_answer,
                "queries": e.queries,
                "text": "这个问题需要联网搜索，是否允许？",
            })
            return
        except Exception as e:
            logger.error("Supervisor failed: %s", e)
            reply = f"处理出错: {e}"

        # Flush request stats
        try:
            get_hook_manager().finish_request(
                session_id=session_id, question=question_for_answer,
                route=route, rounds=rounds,
            )
        except Exception as e:
            logger.warning("Failed to flush request stats: %s", e)

        # Stream reply
        yield _sse({"type": "reply_start", "session_id": session_id})
        chunk_size = 8
        for i in range(0, len(reply), chunk_size):
            yield _sse({"type": "reply_chunk", "text": reply[i:i + chunk_size]})
            await asyncio.sleep(0.02)

        yield _sse({
            "type": "done",
            "session_id": session_id,
            "rounds": rounds,
            "tool_calls": tool_calls_count,
            "images": images,
            "books_used": books_used,
        })

    return StreamingResponse(event_stream(), media_type="text/event-stream")
