"""Authentication endpoints — register, login, logout, current user."""

from __future__ import annotations

import logging
import os

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user, require_admin
from src.auth.middleware import COOKIE_NAME
from src.auth.store import (
    AuthError,
    InvalidCredentials,
    RegistrationClosed,
    User,
    UsernameTaken,
    get_auth_store,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/auth", tags=["auth"])


def _allow_registration() -> bool:
    return os.environ.get("AUTH_ALLOW_REGISTRATION", "false").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _ttl_seconds() -> int:
    try:
        days = int(os.environ.get("AUTH_SESSION_TTL_DAYS", "7"))
    except ValueError:
        days = 7
    return max(1, days) * 86_400


def _cookie_secure() -> bool:
    return os.environ.get("AUTH_COOKIE_SECURE", "false").strip().lower() in {
        "1", "true", "yes", "on",
    }


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=_ttl_seconds(),
        httponly=True,
        samesite="lax",
        secure=_cookie_secure(),
        path="/",
    )


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class CreateUserPayload(Credentials):
    role: str = Field(default="user", pattern="^(user|admin)$")


@router.post("/register")
def register(payload: Credentials, response: Response):
    store = get_auth_store()
    try:
        user = store.register(
            payload.username,
            payload.password,
            allow_registration=_allow_registration(),
        )
    except RegistrationClosed as exc:
        raise HTTPException(403, str(exc))
    except (AuthError, UsernameTaken) as exc:
        raise HTTPException(400, str(exc))

    token = store.create_session(user.id, ttl_seconds=_ttl_seconds())
    _set_session_cookie(response, token)
    logger.info("[AUTH] register+login user=%s", user.username)
    return {"user": user.to_dict()}


@router.post("/login")
def login(payload: Credentials, response: Response):
    store = get_auth_store()
    try:
        user = store.authenticate(payload.username, payload.password)
    except InvalidCredentials as exc:
        raise HTTPException(401, str(exc))

    token = store.create_session(user.id, ttl_seconds=_ttl_seconds())
    _set_session_cookie(response, token)
    logger.info("[AUTH] login user=%s", user.username)
    return {"user": user.to_dict()}


@router.post("/logout")
def logout(request: Request, response: Response):
    # Revoke server-side as well: clearing the cookie alone would leave a
    # stolen copy of the token valid until it expires.
    token = request.cookies.get(COOKIE_NAME, "")
    if token:
        try:
            get_auth_store().revoke_session(token)
        except Exception as exc:
            logger.warning("[AUTH] revoke on logout failed: %s", exc)
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"status": "ok"}


@router.get("/me")
def me(user: User = Depends(get_current_user)):
    return {"user": user.to_dict()}


@router.post("/users")
def create_user(
    payload: CreateUserPayload,
    _admin: User = Depends(require_admin),
):
    """Admin-only account creation when public registration is closed."""
    store = get_auth_store()
    try:
        user = store.register(
            payload.username,
            payload.password,
            allow_registration=True,
            role=payload.role,
        )
    except (AuthError, UsernameTaken) as exc:
        raise HTTPException(400, str(exc))
    return {"user": user.to_dict()}
