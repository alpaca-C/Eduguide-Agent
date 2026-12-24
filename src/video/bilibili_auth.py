"""Bilibili QR login and local credential storage.

Bilibili's password login requires captcha/risk-control and is not usable from
a third-party process, so the only supported flow is the official QR code:
generate -> user scans in the Bilibili app -> poll -> cookies.

The cookies are equivalent to an account session.  Each user's credentials
are written to ``storage/secrets/bilibili/<owner-hash>.json`` (gitignored,
mode 0600) and are never returned to the browser or written to logs.  The
legacy single-user file ``storage/secrets/bilibili.json`` is used for the
dev/legacy tenant (``owner_id=""`` / ``"local"``).
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import qrcode

from ..tenancy import tenant_key

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SECRETS_DIR = PROJECT_ROOT / "storage" / "secrets"
CREDENTIAL_FILE = SECRETS_DIR / "bilibili.json"

QR_TTL_SECONDS = 180
COOKIE_TTL_SECONDS = 30 * 24 * 60 * 60
COOKIE_NAMES = ("SESSDATA", "bili_jct", "DedeUserID")

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
)
HEADERS = {
    "User-Agent": USER_AGENT,
    "Referer": "https://www.bilibili.com/",
    "Accept": "application/json",
}

_QR_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,256}$")

# Poll statuses returned by Bilibili's passport API.
_POLL_WAITING = 86101
_POLL_SCANNED = 86090
_POLL_EXPIRED = 86038


class BilibiliAuthError(RuntimeError):
    """Login flow failed; the message is safe to show to the user."""


# ── Credential storage ────────────────────────────────────────────────


def _credential_path(owner_id: str = "") -> Path:
    """Per-owner credential file (hashed name; ids never hit the filesystem)."""
    scope = tenant_key(owner_id)
    if not scope:
        return CREDENTIAL_FILE
    digest = hashlib.sha256(scope.encode("utf-8")).hexdigest()[:32]
    return SECRETS_DIR / "bilibili" / f"{digest}.json"


def load_credentials(owner_id: str = "") -> dict | None:
    """Return the owner's stored credentials, or None when missing/expired."""
    path = _credential_path(owner_id)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not all(data.get(name) for name in ("sessdata", "bili_jct", "dedeuserid")):
        return None
    if float(data.get("expires_at") or 0) <= time.time():
        clear_credentials(owner_id)
        return None
    return data


def save_credentials(credentials: dict, owner_id: str = "") -> None:
    """Persist credentials without ever logging their values."""
    target = _credential_path(owner_id)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(credentials, ensure_ascii=False, indent=2)
    tmp = target.with_suffix(".tmp")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
        os.replace(tmp, target)
        try:
            os.chmod(target, 0o600)
        except OSError:
            # Windows ACLs do not map to POSIX modes; best effort only.
            pass
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def clear_credentials(owner_id: str = "") -> None:
    _credential_path(owner_id).unlink(missing_ok=True)


def status(owner_id: str = "") -> dict:
    credentials = load_credentials(owner_id)
    if not credentials:
        return {"logged_in": False}
    return {
        "logged_in": True,
        "uname": credentials.get("uname") or "",
        "mid": credentials.get("mid"),
        "expires_at": credentials.get("expires_at"),
    }


def mcp_env(owner_id: str = "") -> dict[str, str]:
    """Environment variables the bilibili MCP reads, or an empty dict."""
    credentials = load_credentials(owner_id)
    if not credentials:
        return {}
    return {
        "BILIBILI_SESSDATA": credentials["sessdata"],
        "BILIBILI_BILI_JCT": credentials["bili_jct"],
        "BILIBILI_DEDEUSERID": str(credentials["dedeuserid"]),
    }


# ── QR login ──────────────────────────────────────────────────────────


def _client() -> httpx.AsyncClient:
    # redirect="error" equivalent: a redirect means the response shape is not
    # what we validated for, so we refuse to follow it.
    return httpx.AsyncClient(
        timeout=15.0,
        headers=HEADERS,
        follow_redirects=False,
    )


def _validate_qr_url(url: str) -> None:
    parsed = urlparse(url)
    if (
        parsed.scheme != "https"
        or parsed.hostname != "account.bilibili.com"
        or parsed.port
        or parsed.username
        or parsed.password
        or parsed.fragment
        or parsed.path != "/h5/account-h5/auth/scan-web"
    ):
        raise BilibiliAuthError("B 站返回了异常的登录地址，请重试")


async def create_qrcode() -> dict:
    """Generate a login QR code and return it as a PNG data URI."""
    async with _client() as client:
        response = await client.get(
            "https://passport.bilibili.com/x/passport-login/web/qrcode/generate"
        )
    if response.status_code != 200:
        raise BilibiliAuthError(f"生成二维码失败（HTTP {response.status_code}）")
    try:
        body = response.json()
        data = body.get("data") or {}
    except ValueError as exc:
        raise BilibiliAuthError("B 站返回了无法解析的响应") from exc
    if body.get("code") != 0:
        raise BilibiliAuthError("生成二维码失败，请稍后重试")

    key = data.get("qrcode_key")
    url = data.get("url")
    if not isinstance(key, str) or not _QR_KEY_RE.fullmatch(key):
        raise BilibiliAuthError("B 站返回了无效的二维码标识")
    if not isinstance(url, str) or not url:
        raise BilibiliAuthError("B 站返回了无效的登录地址")
    _validate_qr_url(url)

    image = qrcode.make(url, border=2)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")

    return {
        "qrcode_key": key,
        "image": f"data:image/png;base64,{encoded}",
        "expires_in": QR_TTL_SECONDS,
    }


def _cookie_values(response: httpx.Response) -> dict[str, str]:
    values = {}
    for name in COOKIE_NAMES:
        value = response.cookies.get(name)
        if value:
            values[name] = value
    # Some deployments return cookies on the shared client jar rather than the
    # response; fall back to parsing Set-Cookie headers.
    if len(values) != len(COOKIE_NAMES):
        for header in response.headers.get_list("set-cookie"):
            pair = header.split(";", 1)[0]
            if "=" not in pair:
                continue
            name, value = pair.split("=", 1)
            if name.strip() in COOKIE_NAMES and value:
                values[name.strip()] = value
    return values


async def _fetch_account(credentials: dict) -> dict:
    """Best effort: resolve the logged-in user's display name."""
    try:
        async with httpx.AsyncClient(timeout=10.0, headers=HEADERS) as client:
            response = await client.get(
                "https://api.bilibili.com/x/web-interface/nav",
                cookies={
                    "SESSDATA": credentials["sessdata"],
                    "bili_jct": credentials["bili_jct"],
                    "DedeUserID": str(credentials["dedeuserid"]),
                },
            )
        data = (response.json() or {}).get("data") or {}
        if data.get("isLogin"):
            return {"uname": data.get("uname") or "", "mid": data.get("mid")}
    except (httpx.HTTPError, ValueError):
        pass
    return {}


async def poll_qrcode(qrcode_key: str, owner_id: str = "") -> dict:
    """Poll one step of the login flow.

    Returns ``{"status": "waiting"|"scanned"|"expired"|"success", ...}``.
    Only the success response carries user info, never cookie values.
    """
    if not _QR_KEY_RE.fullmatch(qrcode_key or ""):
        raise BilibiliAuthError("无效的二维码标识")

    async with _client() as client:
        response = await client.get(
            "https://passport.bilibili.com/x/passport-login/web/qrcode/poll",
            params={"qrcode_key": qrcode_key},
        )
    if response.status_code != 200:
        raise BilibiliAuthError(f"查询扫码状态失败（HTTP {response.status_code}）")
    try:
        body = response.json()
        data = body.get("data") or {}
    except ValueError as exc:
        raise BilibiliAuthError("B 站返回了无法解析的响应") from exc

    code = data.get("code")
    if code == _POLL_WAITING:
        return {"status": "waiting"}
    if code == _POLL_SCANNED:
        return {"status": "scanned"}
    if code == _POLL_EXPIRED:
        return {"status": "expired"}
    if code != 0:
        raise BilibiliAuthError("扫码登录失败，请重试")

    cookies = _cookie_values(response)
    if len(cookies) != len(COOKIE_NAMES):
        raise BilibiliAuthError("登录成功但未获得完整凭证，请重试")

    credentials = {
        "sessdata": cookies["SESSDATA"],
        "bili_jct": cookies["bili_jct"],
        "dedeuserid": cookies["DedeUserID"],
        "expires_at": time.time() + COOKIE_TTL_SECONDS,
        "saved_at": time.time(),
    }
    account = await _fetch_account(credentials)
    credentials.update(account)
    save_credentials(credentials, owner_id)

    return {
        "status": "success",
        "user": {"uname": account.get("uname") or "", "mid": account.get("mid")},
    }
