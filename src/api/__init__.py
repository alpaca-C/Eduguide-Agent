"""Document QA System — FastAPI application factory.

Routers are split by domain:
  router_health    — GET  /api/health
  router_files     — POST /api/files/upload  | GET /api/files/list  | DELETE /api/files/{name}
  router_chapters  — POST /api/chapters/detect | POST /api/chapters/save | GET /api/chapters/{name}
  router_knowledge — POST /api/knowledge/process | DELETE /api/knowledge/clear | GET /api/knowledge/stats | GET /api/knowledge/documents
  router_chat      — POST /api/chat
  router_sessions  — GET  /api/sessions | GET /api/sessions/{id} | DELETE /api/sessions/{id}
  router_videos    — POST /api/videos/upload | GET /api/videos | POST /api/videos/{id}/transcribe
  router_bilibili  — POST /api/bilibili/qrcode | GET /api/bilibili/qrcode/poll | GET /api/bilibili/status
                     | POST /api/bilibili/import | POST /api/bilibili/videos/{id}/page
  router_notes     — GET /api/notes/documents | GET|POST|DELETE /api/notes/document
  router_quiz      — GET|POST /api/quizzes | GET|DELETE /api/quizzes/{id}
  router_practice  — POST /api/practice/attempts | GET /api/practice/mistakes
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.auth.dependencies import get_current_user
from src.auth.middleware import AuthMiddleware
from src.auth.store import User, auth_enabled, bootstrap_admin, get_auth_store

# ── Logging ────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── App factory ────────────────────────────────────────────────────────
# Vue uses /docs for the document library, including on browser refresh.
app = FastAPI(title="EduGuide", version="2.0", docs_url="/api-docs")

# Auth is the inner middleware; CORS must wrap it so 401 responses still get
# CORS headers (otherwise the browser reports a CORS error instead of 401).
app.add_middleware(AuthMiddleware)
_origins = [
    origin.strip()
    for origin in os.environ.get(
        "CORS_ALLOW_ORIGINS",
        "http://localhost:7860,http://127.0.0.1:7860,"
        "http://localhost:5173,http://127.0.0.1:5173",
    ).split(",")
    if origin.strip() and origin.strip() != "*"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _bootstrap_auth() -> None:
    if not auth_enabled():
        logger.warning(
            "AUTH_ENABLED=false — every request runs as the local admin. "
            "Use this only for tests/local scripts."
        )
        return
    try:
        bootstrap_admin(
            get_auth_store(),
            username=os.environ.get("AUTH_BOOTSTRAP_USERNAME", ""),
            password=os.environ.get("AUTH_BOOTSTRAP_PASSWORD", ""),
        )
    except Exception as exc:  # never block startup on a bad bootstrap value
        logger.error("Auth bootstrap failed: %s", exc)

# ── Register routers ───────────────────────────────────────────────────
from .router_auth import router as auth_router
from .router_health import router as health_router
from .router_files import router as files_router
from .router_chapters import router as chapters_router
from .router_knowledge import router as knowledge_router
from .router_chat import router as chat_router
from .router_sessions import router as sessions_router
from .router_videos import router as videos_router
from .router_bilibili import router as bilibili_router
from .router_notes import router as notes_router
from .router_quiz import router as quiz_router
from .router_practice import router as practice_router

app.include_router(auth_router)
app.include_router(health_router)
app.include_router(files_router)
app.include_router(chapters_router)
app.include_router(knowledge_router)
app.include_router(chat_router)
app.include_router(sessions_router)
app.include_router(videos_router)
app.include_router(bilibili_router)
app.include_router(notes_router)
app.include_router(quiz_router)
app.include_router(practice_router)

# ── Optional: Monitoring router ─────────────────────────────────────────
try:
    from src.monitoring.reporter import router as monitoring_router
    app.include_router(monitoring_router)
except Exception as e:
    logger.debug("Monitoring router not available, skipping: %s", e)

# ── Static files (frontend) ─────────────────────────────────────────────
from starlette.staticfiles import StaticFiles as _StaticFiles
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
dist_dir = PROJECT_ROOT / "frontend" / "dist"
frontend_dir = PROJECT_ROOT / "frontend"
_static_dir = dist_dir if dist_dir.exists() else frontend_dir

# Extracted figures and scanned page images must be served before the SPA
# catch-all mount below, otherwise "/" swallows /storage/images/*.
_storage_images = PROJECT_ROOT / "storage" / "images"
if _storage_images.exists():

    @app.get("/storage/images/{image_path:path}")
    async def serve_storage_image(
        image_path: str,
        user: User = Depends(get_current_user),
    ):
        """Serve textbook figures, but only from this user's namespace.

        The static mount used to expose every user's extracted figures to
        anyone who guessed a path. New imports live under
        ``storage/images/<owner_id>/<book>/``; legacy unscoped images stay
        reachable only in dev mode (``AUTH_ENABLED=false``).
        """
        root = _storage_images.resolve()
        target = (root / image_path).resolve()
        try:
            target.relative_to(root)
        except ValueError:
            raise HTTPException(404, "Image not found")

        parts = Path(image_path).parts
        if auth_enabled() and (not parts or parts[0] != user.id):
            raise HTTPException(404, "Image not found")
        if not target.is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(target)

    app.mount(
        "/storage/images",
        _StaticFiles(directory=str(_storage_images)),
        name="storage-images",
    )

if _static_dir.exists():
    # History-mode navigation needs the app shell on direct visits. Keep the
    # list explicit so missing assets and unknown API paths still return 404.
    @app.get("/qa", include_in_schema=False)
    @app.get("/docs", include_in_schema=False)
    @app.get("/videos", include_in_schema=False)
    @app.get("/quiz", include_in_schema=False)
    @app.get("/practice", include_in_schema=False)
    async def frontend_page():
        return FileResponse(_static_dir / "index.html", headers={"Cache-Control": "no-cache"})

    app.mount(
        "/",
        _StaticFiles(directory=str(_static_dir), html=True),
        name="frontend",
    )
