"""Bilibili endpoints — QR login, status, and video import."""

from __future__ import annotations

import logging

import httpx
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field

from src.auth.dependencies import get_current_user
from src.auth.store import User

from ..video import bilibili_auth, bilibili_mcp, service, store

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/bilibili", tags=["bilibili"])


class ImportPayload(BaseModel):
    url: str = Field(min_length=1, max_length=2048)
    page: int | None = Field(default=None, ge=1)


class PagePayload(BaseModel):
    page: int = Field(ge=1)


@router.post("/qrcode")
async def create_qrcode(user: User = Depends(get_current_user)):
    """Start the QR login flow; returns a PNG data URI."""
    try:
        return await bilibili_auth.create_qrcode()
    except bilibili_auth.BilibiliAuthError as exc:
        raise HTTPException(502, str(exc))
    except httpx.HTTPError as exc:
        logger.warning("Bilibili QR generation failed: %s", type(exc).__name__)
        raise HTTPException(502, "无法连接 B 站，请检查网络后重试")


@router.get("/qrcode/poll")
async def poll_qrcode(
    qrcode_key: str = Query(..., min_length=1, max_length=256),
    user: User = Depends(get_current_user),
):
    """Poll the scan status. Cookies never leave the server."""
    try:
        return await bilibili_auth.poll_qrcode(qrcode_key, owner_id=user.id)
    except bilibili_auth.BilibiliAuthError as exc:
        raise HTTPException(502, str(exc))
    except httpx.HTTPError as exc:
        logger.warning("Bilibili QR poll failed: %s", type(exc).__name__)
        raise HTTPException(502, "无法连接 B 站，请检查网络后重试")


@router.get("/status")
async def login_status(user: User = Depends(get_current_user)):
    return bilibili_auth.status(owner_id=user.id)


@router.post("/logout")
async def logout(user: User = Depends(get_current_user)):
    bilibili_auth.clear_credentials(owner_id=user.id)
    return {"logged_in": False}


@router.post("/import")
async def import_video(
    payload: ImportPayload, user: User = Depends(get_current_user)
):
    """Create a job from a Bilibili link (metadata only; subtitles come later)."""
    try:
        info = await bilibili_mcp.fetch_video(
            payload.url.strip(), payload.page, owner_id=user.id
        )
    except bilibili_mcp.BilibiliError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # noqa: BLE001 - MCP transport/timeout failures
        logger.warning("Bilibili import failed: %s", type(exc).__name__)
        raise HTTPException(502, "调用 B 站接口失败，请稍后重试")

    if info["duration_s"] > service.MAX_DURATION_S:
        limit_min = int(service.MAX_DURATION_S // 60)
        raise HTTPException(
            400,
            f"这一集时长 {service.fmt_ts(info['duration_s'])} 超过上限 {limit_min} 分钟",
        )

    job = store.create_bilibili_job(
        title=info["title"],
        bvid=info["bvid"],
        page=info["page"],
        page_title=info["page_title"],
        pages=info["pages"],
        duration_s=info["duration_s"],
        source_url=info["source_url"],
        uploader=info["uploader"],
        owner_id=user.id,
    )
    return {**job, "media_url": ""}


@router.post("/videos/{job_id}/page")
async def switch_page(
    job_id: str,
    payload: PagePayload,
    user: User = Depends(get_current_user),
):
    """Switch a Bilibili job to another part (P)."""
    try:
        store.load_job(
            job_id, owner_id=user.id, include_legacy=user.is_admin
        )
        job = await service.switch_bilibili_page(
            job_id,
            payload.page,
            owner_id=user.id,
            include_legacy=user.is_admin,
        )
    except KeyError:
        raise HTTPException(404, "视频不存在")
    except bilibili_mcp.BilibiliError as exc:
        raise HTTPException(400, str(exc))
    except ValueError as exc:
        raise HTTPException(400, str(exc))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Bilibili page switch failed: %s", type(exc).__name__)
        raise HTTPException(502, "调用 B 站接口失败，请稍后重试")
    return {**job, "media_url": ""}
