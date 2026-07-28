"""鉴权：用户态 JWT（Cookie ``cf_ws_token``）与 Daemon 态 ``mdtt_`` 静态 token。

契约第 2 章：
- 用户态：``POST /api/v1/auth/login`` 以口令换 JWT，HttpOnly/Secure/
  SameSite=Strict Cookie，90 天；登录同 IP 每分钟限 5 次。
- Daemon 态：``Authorization: Bearer mdtt_xxx`` 静态 token。
- 两条线互不通用；``mdtt_`` 访问用户态专属端点返回 403 forbidden（契约 7.2）。
"""

from __future__ import annotations

import hmac
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta, timezone
from typing import Mapping, Optional

import jwt
from fastapi import Request, WebSocket

from twinspark.orchestrator.settings import OrchestratorSettings

COOKIE_NAME = "cf_ws_token"
JWT_ALGORITHM = "HS256"
DAEMON_TOKEN_PREFIX = "mdtt_"


class ApiError(Exception):
    """业务错误 → 契约 7.1 统一错误体 ``{ "error": ..., "detail"? }``。"""

    def __init__(
        self, status_code: int, error: str, detail: Optional[str] = None
    ) -> None:
        super().__init__(error)
        self.status_code = status_code
        self.error = error
        self.detail = detail


# --------------------------------------------------------------------------- #
# JWT 会话                                                                     #
# --------------------------------------------------------------------------- #
def create_session_token(settings: OrchestratorSettings) -> tuple[str, datetime]:
    """签发用户态 JWT，返回 ``(token, expires_at_utc)``。"""
    expires = datetime.now(timezone.utc) + timedelta(
        seconds=settings.session_max_age_seconds
    )
    token = jwt.encode(
        {"sub": "owner", "exp": expires}, settings.jwt_secret, algorithm=JWT_ALGORITHM
    )
    return token, expires


def verify_session_token(settings: OrchestratorSettings, token: str) -> bool:
    """校验用户态 JWT 是否有效（签名 + 过期时间）。"""
    try:
        jwt.decode(token, settings.jwt_secret, algorithms=[JWT_ALGORITHM])
    except jwt.InvalidTokenError:
        return False
    return True


# --------------------------------------------------------------------------- #
# 登录限流（内存滑动窗口，契约 2.1：同 IP 每分钟 5 次）                            #
# --------------------------------------------------------------------------- #
class LoginRateLimiter:
    """Per-key sliding-window rate limiter (in-memory)."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self._limit = limit
        self._window = window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        """记录一次尝试；窗口内超过上限返回 ``False``。"""
        now = time.monotonic()
        hits = self._hits[key]
        while hits and now - hits[0] > self._window:
            hits.popleft()
        if len(hits) >= self._limit:
            return False
        hits.append(now)
        return True


# --------------------------------------------------------------------------- #
# 凭证判定                                                                     #
# --------------------------------------------------------------------------- #
def has_user_session(
    settings: OrchestratorSettings, cookies: Mapping[str, str]
) -> bool:
    """Cookie 中是否携带有效的用户态 JWT。"""
    token = cookies.get(COOKIE_NAME)
    return bool(token) and verify_session_token(settings, token)


def has_daemon_token(
    settings: OrchestratorSettings, headers: Mapping[str, str]
) -> bool:
    """``Authorization: Bearer mdtt_...`` 是否与配置的 Daemon token 匹配。"""
    authorization = headers.get("authorization", "")
    if not authorization.startswith("Bearer "):
        return False
    token = authorization[len("Bearer ") :].strip()
    if not token.startswith(DAEMON_TOKEN_PREFIX):
        return False
    expected = settings.daemon_token
    if not expected or not expected.startswith(DAEMON_TOKEN_PREFIX):
        return False
    return hmac.compare_digest(token, expected)


def _settings_of(request: Request) -> OrchestratorSettings:
    return request.app.state.orch.settings


# --------------------------------------------------------------------------- #
# FastAPI 依赖注入 guard                                                        #
# --------------------------------------------------------------------------- #
async def require_user(request: Request) -> None:
    """用户态专属端点 guard：无有效 Cookie → 401；持 mdtt_ token → 403。"""
    settings = _settings_of(request)
    if has_user_session(settings, request.cookies):
        return
    if has_daemon_token(settings, request.headers):
        raise ApiError(403, "forbidden")
    raise ApiError(401, "unauthorized")


async def require_daemon(request: Request) -> None:
    """Daemon 专属端点 guard：``mdtt_`` token 无效 → 401。"""
    if not has_daemon_token(_settings_of(request), request.headers):
        raise ApiError(401, "unauthorized")


async def require_any(request: Request) -> None:
    """通用只读端点 guard：用户态 Cookie 或 Daemon token 二者其一即可。"""
    settings = _settings_of(request)
    if has_user_session(settings, request.cookies):
        return
    if has_daemon_token(settings, request.headers):
        return
    raise ApiError(401, "unauthorized")


def websocket_user_ok(websocket: WebSocket) -> bool:
    """前端实时 WS 握手鉴权（复用用户态 Cookie，契约 5）。"""
    settings: OrchestratorSettings = websocket.app.state.orch.settings
    return has_user_session(settings, websocket.cookies)


def websocket_daemon_ok(websocket: WebSocket) -> bool:
    """Daemon WS 握手鉴权（``Authorization: Bearer mdtt_...``，契约 6）。"""
    settings: OrchestratorSettings = websocket.app.state.orch.settings
    return has_daemon_token(settings, websocket.headers)
