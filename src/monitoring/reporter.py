# Optional FastAPI router to expose token usage stats via API

from __future__ import annotations

from fastapi import APIRouter, Depends

from ..auth.dependencies import require_admin
from ..auth.store import User
from . import get_stats, get_recent

router = APIRouter(prefix="/api/monitoring", tags=["monitoring"])


@router.get("/tokens/stats")
async def token_stats(
    since_hours: float = 0.0, _admin: User = Depends(require_admin)
):
    """Get aggregated token usage statistics (admin only).

    Args:
        since_hours: Only include calls from the last N hours. 0 = all time.
    """
    import time
    since_ts = time.time() - since_hours * 3600 if since_hours > 0 else 0.0
    return get_stats(since_ts)


@router.get("/tokens/recent")
async def token_recent(limit: int = 50, _admin: User = Depends(require_admin)):
    """Get most recent token usage records (admin only)."""
    return {"records": get_recent(limit)}
