"""Session management — list, get, delete chat sessions."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException

from src.auth.dependencies import get_current_user
from src.auth.store import User

from .deps import store, memory_manager, working_attachments

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("")
async def list_sessions(user: User = Depends(get_current_user)):
    """List this user's saved sessions."""
    sessions = memory_manager.short_term.list_sessions(owner_id=user.id)
    return {"sessions": sessions}


@router.get("/{session_id}")
async def get_session(session_id: str, user: User = Depends(get_current_user)):
    """Get session details and chat history (owner only)."""
    data = memory_manager.short_term.get_session(session_id, owner_id=user.id)
    if not data:
        # 404 rather than 403: do not reveal that someone else's id exists.
        raise HTTPException(404, "Session not found")
    chat_history = memory_manager.short_term.get_history(session_id)
    return {
        "session_id": session_id,
        "topic": data.get("topic", ""),
        "report": data.get("report", ""),
        "messages": [
            {"role": m["role"], "content": m["content"]}
            for m in chat_history
        ],
    }


@router.delete("/{session_id}")
async def delete_session(session_id: str, user: User = Depends(get_current_user)):
    """Delete one of this user's sessions and its working attachments."""
    deleted = memory_manager.short_term.delete_session(session_id, owner_id=user.id)
    if not deleted:
        raise HTTPException(404, "Session not found")
    try:
        removed = working_attachments.delete_session(user.id, session_id)
        logger.info("[SESSION] user=%s deleted %s (%d attachments)",
                    user.id, session_id, removed)
    except Exception as e:
        logger.warning("Failed to delete session attachments: %s", e)
    return {"deleted": session_id}
