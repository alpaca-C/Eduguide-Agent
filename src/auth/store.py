"""Auth storage — users and server-side login sessions (SQLite).

Design notes:
- Passwords use PBKDF2-HMAC-SHA256 with a per-user random salt. No extra
  dependency, and the iteration count is stored in the hash so it can be
  raised later without invalidating existing users.
- Login sessions are opaque random tokens. Only the SHA-256 of the token is
  stored, so a leaked database cannot be replayed as a cookie. This also
  gives us real logout/revocation, unlike a stateless JWT.
- The first registered user becomes the admin; further registration is
  closed unless ``AUTH_ALLOW_REGISTRATION=true`` or an admin creates users.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "storage" / "auth.db"

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
OWNER_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_PBKDF2_ITERATIONS = 260_000
_MIN_PASSWORD = 8
_MAX_PASSWORD = 128


class AuthError(ValueError):
    """Base class for expected auth failures."""


class RegistrationClosed(AuthError):
    pass


class UsernameTaken(AuthError):
    pass


class InvalidCredentials(AuthError):
    pass


@dataclass(frozen=True)
class User:
    id: str
    username: str
    role: str = "user"

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self) -> dict:
        return {"id": self.id, "username": self.username, "role": self.role}


def auth_enabled() -> bool:
    """Global switch. Tests/scripts may disable it; production defaults on."""
    return os.environ.get("AUTH_ENABLED", "true").strip().lower() not in {
        "0", "false", "no", "off",
    }


def _hash_password(password: str, *, iterations: int = _PBKDF2_ITERATIONS) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations,
    )
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def _verify_password(password: str, encoded: str) -> bool:
    try:
        algo, iterations, salt_hex, digest_hex = encoded.split("$", 3)
        if algo != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
        )
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AuthStore:
    """SQLite-backed user + session store.

    Every operation opens a short-lived connection with WAL and a busy
    timeout, so concurrent chat requests do not hit ``database is locked``.
    """

    def __init__(self, db_path: str | Path = ""):
        self._db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @property
    def db_path(self) -> str:
        return str(self._db_path)

    @contextmanager
    def _db(self):
        from src.sqlite_utils import connect as sqlite_connect

        conn = sqlite_connect(self._db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._db() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS users (
                       id TEXT PRIMARY KEY,
                       username TEXT NOT NULL UNIQUE,
                       password_hash TEXT NOT NULL,
                       role TEXT NOT NULL DEFAULT 'user',
                       created_at REAL NOT NULL
                   )"""
            )
            conn.execute(
                """CREATE TABLE IF NOT EXISTS auth_sessions (
                       token_hash TEXT PRIMARY KEY,
                       user_id TEXT NOT NULL,
                       created_at REAL NOT NULL,
                       expires_at REAL NOT NULL,
                       FOREIGN KEY (user_id) REFERENCES users(id)
                   )"""
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_sessions_user "
                "ON auth_sessions(user_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_auth_sessions_expiry "
                "ON auth_sessions(expires_at)"
            )

    # ── Users ──────────────────────────────────────────────────────────

    def count_users(self) -> int:
        with self._db() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM users").fetchone()[0])

    def register(
        self,
        username: str,
        password: str,
        *,
        allow_registration: bool = False,
        role: str = "user",
    ) -> User:
        name = (username or "").strip()
        if not USERNAME_RE.match(name):
            raise AuthError("用户名需为 3-32 位字母、数字、下划线、点或短横线")
        if not (_MIN_PASSWORD <= len(password or "") <= _MAX_PASSWORD):
            raise AuthError(f"密码长度需为 {_MIN_PASSWORD}-{_MAX_PASSWORD} 位")

        with self._db() as conn:
            existing = conn.execute(
                "SELECT COUNT(*) FROM users"
            ).fetchone()[0]
            if existing and not allow_registration:
                raise RegistrationClosed("注册已关闭")

            user_id = secrets.token_hex(6)
            final_role = "admin" if existing == 0 else role
            try:
                conn.execute(
                    """INSERT INTO users
                       (id, username, password_hash, role, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (
                        user_id, name, _hash_password(password),
                        final_role, time.time(),
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise UsernameTaken("用户名已存在") from exc

        logger.info("[AUTH] registered user=%s role=%s", name, final_role)
        return User(id=user_id, username=name, role=final_role)

    def authenticate(self, username: str, password: str) -> User:
        name = (username or "").strip()
        with self._db() as conn:
            row = conn.execute(
                "SELECT id, username, password_hash, role FROM users "
                "WHERE username = ?",
                (name,),
            ).fetchone()
        if row is None or not _verify_password(password or "", row["password_hash"]):
            raise InvalidCredentials("用户名或密码错误")
        return User(id=row["id"], username=row["username"], role=row["role"])

    def get_user(self, user_id: str) -> User | None:
        with self._db() as conn:
            row = conn.execute(
                "SELECT id, username, role FROM users WHERE id = ?",
                (user_id,),
            ).fetchone()
        if row is None:
            return None
        return User(id=row["id"], username=row["username"], role=row["role"])

    def list_users(self) -> list[User]:
        with self._db() as conn:
            rows = conn.execute(
                "SELECT id, username, role FROM users ORDER BY created_at"
            ).fetchall()
        return [User(id=r["id"], username=r["username"], role=r["role"]) for r in rows]

    # ── Login sessions ─────────────────────────────────────────────────

    def create_session(self, user_id: str, *, ttl_seconds: int) -> str:
        token = secrets.token_urlsafe(32)
        now = time.time()
        with self._db() as conn:
            conn.execute(
                """INSERT INTO auth_sessions
                   (token_hash, user_id, created_at, expires_at)
                   VALUES (?, ?, ?, ?)""",
                (_token_hash(token), user_id, now, now + max(60, ttl_seconds)),
            )
            # Opportunistic cleanup keeps the table small without a cron.
            conn.execute("DELETE FROM auth_sessions WHERE expires_at < ?", (now,))
        return token

    def resolve_session(self, token: str) -> User | None:
        if not token:
            return None
        now = time.time()
        with self._db() as conn:
            row = conn.execute(
                """SELECT u.id, u.username, u.role, s.expires_at
                   FROM auth_sessions s JOIN users u ON u.id = s.user_id
                   WHERE s.token_hash = ?""",
                (_token_hash(token),),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now:
                conn.execute(
                    "DELETE FROM auth_sessions WHERE token_hash = ?",
                    (_token_hash(token),),
                )
                return None
        return User(id=row["id"], username=row["username"], role=row["role"])

    def revoke_session(self, token: str) -> None:
        if not token:
            return
        with self._db() as conn:
            conn.execute(
                "DELETE FROM auth_sessions WHERE token_hash = ?",
                (_token_hash(token),),
            )

    def revoke_user_sessions(self, user_id: str) -> int:
        with self._db() as conn:
            cur = conn.execute(
                "DELETE FROM auth_sessions WHERE user_id = ?", (user_id,)
            )
        return int(cur.rowcount or 0)


_store: AuthStore | None = None


def get_auth_store() -> AuthStore:
    """Process-wide store. Path override is useful for tests/deployments."""
    global _store
    if _store is None:
        _store = AuthStore(os.environ.get("AUTH_DB_PATH", ""))
    return _store


def reset_auth_store() -> None:
    """Testing helper — drop the singleton so a new path can be used."""
    global _store
    _store = None


def bootstrap_admin(
    store: AuthStore | None = None,
    *,
    username: str = "",
    password: str = "",
) -> User | None:
    """Create the initial admin from env if the user table is empty.

    Deployment-friendly: set ``AUTH_BOOTSTRAP_USERNAME`` and
    ``AUTH_BOOTSTRAP_PASSWORD`` once, then remove them after first boot.
    """
    store = store or get_auth_store()
    if store.count_users() > 0 or not username or not password:
        return None
    user = store.register(username, password, allow_registration=True)
    # register() makes the first user admin automatically; make it explicit.
    logger.info("[AUTH] bootstrapped admin user=%s", user.username)
    return user
