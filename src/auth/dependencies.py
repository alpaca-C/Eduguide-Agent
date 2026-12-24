"""FastAPI dependencies for the authenticated user / tenant id."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request

from .middleware import DEV_USER
from .store import User, auth_enabled


def get_current_user(request: Request) -> User:
    """Return the user resolved by :class:`AuthMiddleware`.

    Routes should depend on this instead of accepting a ``user_id`` from the
    request body. That body field is user-controlled and is not an identity.
    """
    user = getattr(request.state, "user", None)
    if user is not None:
        return user
    if not auth_enabled():
        return DEV_USER
    raise HTTPException(401, "未登录或登录已过期")


def require_admin(user: User = Depends(get_current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(403, "需要管理员权限")
    return user


def get_owner_id(user: User = Depends(get_current_user)) -> str:
    """Tenant/owner id used by every storage layer."""
    return user.id
