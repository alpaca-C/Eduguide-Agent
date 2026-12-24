# WorkingAttachmentStore — session-scoped attachments from the QA composer.
#
# This is *working memory*: files uploaded next to a question stay available
# for the rest of that session, but are deliberately kept out of
#   - the ChromaDB semantic index / knowledge graph (cross-session knowledge)
#   - EpisodicMemory (cross-session experience)
#   - other sessions
#
# Delete a session → its rows and files are removed here too.

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "storage" / "chat_attachments.db"
DEFAULT_ROOT_DIR = PROJECT_ROOT / "storage" / "chat_uploads"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}
DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md", ".docx", ".pptx"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | DOCUMENT_EXTENSIONS

_SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_OWNER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class AttachmentError(ValueError):
    """Base error for attachment validation/storage failures."""


class UnsupportedAttachmentType(AttachmentError):
    pass


class AttachmentTooLarge(AttachmentError):
    pass


class AttachmentLimitExceeded(AttachmentError):
    pass


@dataclass
class AttachmentChunk:
    """One retrievable slice of a session attachment.

    PDFs are chunked per page (one slide per page for PPT exports); other
    documents are split by paragraph. ``has_image`` marks PDF pages that
    contain embedded bitmaps, so visual questions can prioritise them.
    """

    idx: int
    page: int = 0
    heading: str = ""
    text: str = ""
    has_image: bool = False

    def to_dict(self) -> dict:
        return {
            "idx": self.idx,
            "page": self.page,
            "heading": self.heading,
            "text": self.text,
            "has_image": self.has_image,
        }


@dataclass
class Attachment:
    """One file attached to a chat session."""

    id: str
    session_id: str
    filename: str
    kind: str                    # "image" | "document"
    path: str
    size: int
    text: str = ""               # cached extracted text (documents only)
    status: str = "pending"      # pending | ok | empty | scanned_pdf | error
    created_at: float = 0.0
    owner_id: str = ""
    metadata: dict = field(default_factory=dict)

    def to_dict(self, include_text: bool = False) -> dict:
        data = {
            "id": self.id,
            "session_id": self.session_id,
            "filename": self.filename,
            "kind": self.kind,
            "size": self.size,
            "status": self.status,
            "created_at": self.created_at,
            "owner_id": self.owner_id,
        }
        if include_text:
            data["path"] = self.path
            data["text"] = self.text
        return data


def kind_for_suffix(suffix: str) -> str:
    suffix = suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return "image"
    if suffix in DOCUMENT_EXTENSIONS:
        return "document"
    raise UnsupportedAttachmentType(f"Unsupported attachment format: {suffix}")


class WorkingAttachmentStore:
    """SQLite-backed metadata + files under storage/chat_uploads/{session}/."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        root_dir: str | Path | None = None,
        max_bytes: int = 10 * 1024 * 1024,
        max_files: int = 5,
    ):
        self._db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._root_dir = Path(root_dir) if root_dir else DEFAULT_ROOT_DIR
        self._max_bytes = max_bytes
        self._max_files = max_files
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._root_dir.mkdir(parents=True, exist_ok=True)
        self._init_db()

    # ── Setup ───────────────────────────────────────────────────────────

    def _init_db(self):
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS session_attachments (
                       id TEXT PRIMARY KEY,
                       session_id TEXT NOT NULL,
                       owner_id TEXT NOT NULL DEFAULT '',
                       filename TEXT NOT NULL,
                       kind TEXT NOT NULL,
                       path TEXT NOT NULL,
                       size INTEGER NOT NULL,
                       text TEXT DEFAULT '',
                       status TEXT DEFAULT 'pending',
                       created_at REAL NOT NULL
                   )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS session_attachment_chunks (
                       attachment_id TEXT NOT NULL,
                       session_id TEXT NOT NULL,
                       owner_id TEXT NOT NULL DEFAULT '',
                       idx INTEGER NOT NULL,
                       page INTEGER DEFAULT 0,
                       heading TEXT DEFAULT '',
                       text TEXT NOT NULL,
                       has_image INTEGER DEFAULT 0,
                       PRIMARY KEY (attachment_id, idx)
                   )"""
            )
            # Migration for databases created before tenant isolation — must
            # run before the owner indexes are created.
            for table in ("session_attachments", "session_attachment_chunks"):
                cols = {
                    row[1] for row in conn.execute(f"PRAGMA table_info({table})")
                }
                if "owner_id" not in cols:
                    conn.execute(
                        f"ALTER TABLE {table} "
                        "ADD COLUMN owner_id TEXT NOT NULL DEFAULT ''"
                    )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_attachments_session "
                "ON session_attachments(session_id, created_at)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_session_attachments_owner "
                "ON session_attachments(owner_id, session_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_attachment_chunks_session "
                "ON session_attachment_chunks(owner_id, session_id)"
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        from src.sqlite_utils import connect as sqlite_connect

        return sqlite_connect(self._db_path)

    @staticmethod
    def _check_session_id(session_id: str) -> str:
        if not _SESSION_RE.match(session_id or ""):
            raise AttachmentError("Invalid session id")
        return session_id

    @staticmethod
    def _check_owner_id(owner_id: str) -> str:
        if not _OWNER_RE.match(owner_id or ""):
            raise AttachmentError("Invalid owner id")
        return owner_id

    def _session_dir(self, owner_id: str, session_id: str) -> Path:
        owner = self._check_owner_id(owner_id)
        return self._root_dir / owner / self._check_session_id(session_id)

    # ── Write ───────────────────────────────────────────────────────────

    def create(
        self, owner_id: str, session_id: str, filename: str, data: bytes,
    ) -> Attachment:
        """Persist one uploaded file for a session owned by ``owner_id``.

        Raises AttachmentTooLarge / UnsupportedAttachmentType / AttachmentError.
        """
        owner = self._check_owner_id(owner_id)
        sid = self._check_session_id(session_id)
        display_name = Path(filename or "").name.replace("\x00", "").strip()
        if not display_name:
            raise AttachmentError("Missing filename")
        suffix = Path(display_name).suffix.lower()
        kind = kind_for_suffix(suffix)

        if len(data) > self._max_bytes:
            raise AttachmentTooLarge(
                f"{display_name} 超过 {self._max_bytes // (1024 * 1024)} MB"
            )

        with self._connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM session_attachments "
                "WHERE owner_id = ? AND session_id = ?",
                (owner, sid),
            ).fetchone()[0]
        if count >= self._max_files:
            raise AttachmentLimitExceeded(
                f"每个会话最多 {self._max_files} 个附件，请先删除旧附件"
            )

        attachment_id = uuid.uuid4().hex[:12]
        session_dir = self._session_dir(owner, sid)
        session_dir.mkdir(parents=True, exist_ok=True)
        dest = session_dir / f"{attachment_id}{suffix}"
        dest.write_bytes(data)

        att = Attachment(
            id=attachment_id,
            session_id=sid,
            filename=display_name,
            kind=kind,
            path=str(dest),
            size=len(data),
            created_at=time.time(),
            owner_id=owner,
        )
        try:
            with self._connect() as conn:
                conn.execute(
                    """INSERT INTO session_attachments
                       (id, session_id, owner_id, filename, kind, path, size,
                        text, status, created_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, '', 'pending', ?)""",
                    (att.id, att.session_id, att.owner_id, att.filename,
                     att.kind, att.path, att.size, att.created_at),
                )
                conn.commit()
        except Exception:
            dest.unlink(missing_ok=True)
            raise
        logger.info(
            "[ATTACHMENT] %s (%s, %d KB) → session=%s",
            att.filename, att.kind, att.size // 1024, sid,
        )
        return att

    def update_text(
        self, owner_id: str, attachment_id: str, text: str, status: str = "ok",
    ):
        owner = self._check_owner_id(owner_id)
        with self._connect() as conn:
            conn.execute(
                "UPDATE session_attachments SET text = ?, status = ? "
                "WHERE id = ? AND owner_id = ?",
                (text or "", status, attachment_id, owner),
            )
            conn.commit()

    def replace_chunks(
        self, owner_id: str, attachment_id: str, session_id: str, chunks: list,
    ):
        """Replace the cached retrieval chunks for one attachment."""
        owner = self._check_owner_id(owner_id)
        sid = self._check_session_id(session_id)
        rows = []
        for i, chunk in enumerate(chunks or []):
            if isinstance(chunk, dict):
                idx = chunk.get("idx", i)
                page = chunk.get("page", 0)
                heading = chunk.get("heading", "")
                text = chunk.get("text", "")
                has_image = bool(chunk.get("has_image", False))
            else:
                idx = getattr(chunk, "idx", i)
                page = getattr(chunk, "page", 0)
                heading = getattr(chunk, "heading", "")
                text = getattr(chunk, "text", "")
                has_image = bool(getattr(chunk, "has_image", False))
            rows.append((attachment_id, sid, owner, int(idx), int(page),
                         heading or "", text or "", int(has_image)))
        with self._connect() as conn:
            # Writes are only allowed for an attachment that belongs to this
            # owner/session; otherwise the call is a no-op.
            owned = conn.execute(
                "SELECT 1 FROM session_attachments "
                "WHERE id = ? AND session_id = ? AND owner_id = ?",
                (attachment_id, sid, owner),
            ).fetchone()
            if not owned:
                return
            conn.execute(
                "DELETE FROM session_attachment_chunks "
                "WHERE attachment_id = ? AND owner_id = ?",
                (attachment_id, owner),
            )
            conn.executemany(
                """INSERT INTO session_attachment_chunks
                   (attachment_id, session_id, owner_id, idx, page, heading,
                    text, has_image)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            conn.commit()

    def get_chunks(self, owner_id: str, attachment_id: str) -> list[AttachmentChunk]:
        owner = self._check_owner_id(owner_id)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT idx, page, heading, text, has_image
                   FROM session_attachment_chunks
                   WHERE attachment_id = ? AND owner_id = ?
                   ORDER BY idx""",
                (attachment_id, owner),
            ).fetchall()
        return [
            AttachmentChunk(
                idx=int(r[0]), page=int(r[1] or 0), heading=r[2] or "",
                text=r[3] or "", has_image=bool(r[4]),
            )
            for r in rows
        ]

    # ── Read ────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_attachment(row) -> Attachment:
        return Attachment(
            id=row[0], session_id=row[1], filename=row[2], kind=row[3],
            path=row[4], size=row[5], text=row[6] or "", status=row[7] or "pending",
            created_at=row[8] or 0.0, owner_id=row[9] or "",
        )

    def list(self, owner_id: str, session_id: str) -> list[Attachment]:
        owner = self._check_owner_id(owner_id)
        sid = self._check_session_id(session_id)
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, session_id, filename, kind, path, size, text,
                          status, created_at, owner_id
                   FROM session_attachments
                   WHERE owner_id = ? AND session_id = ?
                   ORDER BY created_at, id""",
                (owner, sid),
            ).fetchall()
        return [self._row_to_attachment(r) for r in rows]

    def get(
        self, owner_id: str, session_id: str,
        attachment_ids: list[str] | None = None,
    ) -> list[Attachment]:
        """Return attachments for a session, optionally narrowed to given ids."""
        rows = self.list(owner_id, session_id)
        if not attachment_ids:
            return rows
        wanted = set(attachment_ids)
        return [a for a in rows if a.id in wanted]

    def count(self, owner_id: str, session_id: str) -> int:
        owner = self._check_owner_id(owner_id)
        sid = self._check_session_id(session_id)
        with self._connect() as conn:
            return conn.execute(
                "SELECT COUNT(*) FROM session_attachments "
                "WHERE owner_id = ? AND session_id = ?",
                (owner, sid),
            ).fetchone()[0]

    # ── Delete ──────────────────────────────────────────────────────────

    def delete(self, owner_id: str, session_id: str, attachment_id: str) -> bool:
        owner = self._check_owner_id(owner_id)
        sid = self._check_session_id(session_id)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT path FROM session_attachments "
                "WHERE id = ? AND session_id = ? AND owner_id = ?",
                (attachment_id, sid, owner),
            ).fetchone()
            if not row:
                return False
            conn.execute(
                "DELETE FROM session_attachments "
                "WHERE id = ? AND session_id = ? AND owner_id = ?",
                (attachment_id, sid, owner),
            )
            conn.execute(
                "DELETE FROM session_attachment_chunks "
                "WHERE attachment_id = ? AND owner_id = ?",
                (attachment_id, owner),
            )
            conn.commit()
        self._unlink(row[0])
        self._cleanup_page_images(attachment_id, row[0])
        return True

    def delete_session(self, owner_id: str, session_id: str) -> int:
        """Remove every attachment row + file for one session of one owner."""
        try:
            owner = self._check_owner_id(owner_id)
            sid = self._check_session_id(session_id)
        except AttachmentError:
            return 0
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT path FROM session_attachments "
                "WHERE owner_id = ? AND session_id = ?",
                (owner, sid),
            ).fetchall()
            conn.execute(
                "DELETE FROM session_attachments "
                "WHERE owner_id = ? AND session_id = ?",
                (owner, sid),
            )
            conn.execute(
                "DELETE FROM session_attachment_chunks "
                "WHERE owner_id = ? AND session_id = ?",
                (owner, sid),
            )
            conn.commit()
        for (path,) in rows:
            self._unlink(path)
        shutil.rmtree(self._session_dir(owner, sid), ignore_errors=True)
        return len(rows)

    @staticmethod
    def _unlink(path: str):
        try:
            Path(path).unlink(missing_ok=True)
        except OSError as e:
            logger.warning("[ATTACHMENT] failed to remove %s: %s", path, e)

    @staticmethod
    def _cleanup_page_images(attachment_id: str, path: str):
        """Remove rendered page images cached for one attachment."""
        try:
            pages_dir = Path(path).parent / "pages"
            if not pages_dir.is_dir():
                return
            for img in pages_dir.glob(f"{attachment_id}-p*.png"):
                img.unlink(missing_ok=True)
            if not any(pages_dir.iterdir()):
                pages_dir.rmdir()
        except OSError as e:
            logger.warning("[ATTACHMENT] failed to clean page images: %s", e)
