"""ASGI auth middleware.

Why pure ASGI instead of ``BaseHTTPMiddleware``: streaming responses (chat,
chapter detection, knowledge ingestion) produce their bodies after the
middleware returns. A pure ASGI middleware keeps the request state available
for the whole response, without relying on contextvars that may be reset too
early.
"""

from __future__ import annotations

import logging
import os
from http.cookies import SimpleCookie

from starlette.responses import JSONResponse

from .store import User, auth_enabled, get_auth_store

logger = logging.getLogger(__name__)

COOKIE_NAME = os.environ.get("AUTH_COOKIE_NAME", "ra_session")

# Endpoints that must work before a session exists. Everything else under
# /api/ requires a valid cookie.
_PUBLIC_PATHS = {
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/logout",
    "/api/auth/me",
    "/api/health",
}

DEV_USER = User(id="local", username="local", role="admin")


def read_cookie(scope, name: str = COOKIE_NAME) -> str:
    """Read one cookie directly from the ASGI scope (no Request needed)."""
    for key, value in scope.get("headers", []):
        if key.lower() != b"cookie":
            continue
        try:
            jar = SimpleCookie()
            jar.load(value.decode("latin-1"))
            morsel = jar.get(name)
            if morsel is not None:
                return morsel.value
        except Exception:
            return ""
    return ""


def _resolve_user(scope) -> User | None:
    if not auth_enabled():
        return DEV_USER
    token = read_cookie(scope)
    if not token:
        return None
    try:
        return get_auth_store().resolve_session(token)
    except Exception as exc:  # DB unavailable must not look like "logged in"
        logger.error("[AUTH] session lookup failed: %s", exc)
        return None


def _needs_auth(path: str) -> bool:
    # Textbook figures carry document content and are owner-scoped, so they
    # need the same cookie as the APIs that cite them.
    if not path.startswith("/api/") and not path.startswith("/storage/images/"):
        return False
    if path in _PUBLIC_PATHS:
        return False
    return True


class AuthMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET")
        path = scope.get("path", "")
        user = _resolve_user(scope)

        state = scope.setdefault("state", {})
        state["user"] = user

        # CORS preflight never carries cookies; let CORSMiddleware answer it.
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        if _needs_auth(path) and user is None:
            response = JSONResponse(
                {"detail": "未登录或登录已过期"},
                status_code=401,
                headers={"WWW-Authenticate": "Cookie"},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
