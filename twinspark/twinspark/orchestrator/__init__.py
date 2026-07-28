"""TwinSparkBot 协调后端 orchestrator（契约：cogniflux docs/WORKSPACE_API.md）。

以独立 FastAPI 子应用形态提供，挂载于主应用 ``/api`` 前缀下（契约路径均为
``/api/v1/*``）。子应用拥有独立的异常处理器，保证契约 7.1 统一错误体
``{ "error": ..., "detail"? }``，且不影响主应用既有端点行为。

用法（见 twinspark/api.py）::

    orch_app = create_orchestrator_app()
    app.mount("/api", orch_app)
    # 主应用 lifespan 内：
    await orchestrator_startup(orch_app)   # 建表 + 启动看护协程
    ...
    await orchestrator_shutdown(orch_app)
"""

from __future__ import annotations

import logging
import secrets
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from twinspark.orchestrator.auth import ApiError, LoginRateLimiter
from twinspark.orchestrator.models import create_engine_and_sessionmaker, init_db
from twinspark.orchestrator.queue import Scheduler
from twinspark.orchestrator.realtime import RealtimeHub
from twinspark.orchestrator.settings import OrchestratorSettings

logger = logging.getLogger(__name__)

__all__ = [
    "OrchestratorSettings",
    "create_orchestrator_app",
    "orchestrator_startup",
    "orchestrator_shutdown",
]

# 契约 7.2 状态码 → 缺省错误码（HTTPException 兜底映射）
_STATUS_ERROR_CODES = {
    400: "invalid_request",
    401: "unauthorized",
    403: "forbidden",
    404: "not_found",
    405: "invalid_request",
    409: "invalid_state",
    429: "rate_limited",
    500: "internal_error",
    503: "service_unavailable",
}


class OrchestratorState:
    """orchestrator 子应用的进程级共享状态（挂在 ``app.state.orch``）。"""

    def __init__(self, settings: OrchestratorSettings) -> None:
        self.settings = settings
        if not settings.jwt_secret:
            # 未配置密钥时生成临时随机密钥（重启后既有会话失效）
            settings.jwt_secret = secrets.token_urlsafe(32)
            logger.warning(
                "WORKSPACE_JWT_SECRET not set; using an ephemeral random secret"
            )
        self.engine, self.sessionmaker = create_engine_and_sessionmaker(
            settings.db_path
        )
        self.hub = RealtimeHub()
        # 延迟导入避免 daemon_ws ←→ queue 环
        from twinspark.orchestrator.daemon_ws import DaemonHub

        self.daemon_hub = DaemonHub()
        self.limiter = LoginRateLimiter(
            settings.login_rate_limit, settings.login_rate_window_seconds
        )
        self.scheduler = Scheduler(self)
        self.started = False

    async def startup(self) -> None:
        """建表并启动看护协程（幂等）。"""
        if self.started:
            return
        await init_db(self.engine)
        await self.scheduler.start()
        self.started = True
        logger.info("orchestrator started (db=%s)", self.settings.db_path)

    async def shutdown(self) -> None:
        """停止看护协程并释放引擎（幂等）。"""
        if not self.started:
            return
        await self.scheduler.stop()
        await self.engine.dispose()
        self.started = False
        logger.info("orchestrator shut down")


def create_orchestrator_app(
    settings: Optional[OrchestratorSettings] = None,
) -> FastAPI:
    """构建 orchestrator 子应用（REST + 双 WS 通道 + 统一错误体）。"""
    from contextlib import asynccontextmanager

    from twinspark.orchestrator import daemon_ws, realtime, routes

    state = OrchestratorState(settings or OrchestratorSettings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 独立运行（uvicorn twinspark.orchestrator:...）或 TestClient 场景下
        # 生效；被 mount 时由主应用 lifespan 显式调用（幂等保护）。
        await state.startup()
        try:
            yield
        finally:
            await state.shutdown()

    app = FastAPI(
        title="TwinSpark Orchestrator",
        version="1.0.0",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.orch = state
    app.include_router(routes.router)
    app.include_router(realtime.router)
    app.include_router(daemon_ws.router)

    @app.exception_handler(ApiError)
    async def _api_error_handler(_: Request, exc: ApiError) -> JSONResponse:
        body: dict = {"error": exc.error}
        if exc.detail:
            body["detail"] = exc.detail
        return JSONResponse(body, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation_handler(
        _: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # 契约 7.2：请求体/参数校验失败 → 400 invalid_request
        return JSONResponse({"error": "invalid_request"}, status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def _http_exception_handler(
        _: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        error = _STATUS_ERROR_CODES.get(exc.status_code, "internal_error")
        return JSONResponse({"error": error}, status_code=exc.status_code)

    @app.exception_handler(Exception)
    async def _unhandled_handler(_: Request, exc: Exception) -> JSONResponse:
        logger.exception("unhandled orchestrator error", exc_info=exc)
        return JSONResponse({"error": "internal_error"}, status_code=500)

    return app


async def orchestrator_startup(app: FastAPI) -> None:
    """供宿主应用 lifespan 调用：初始化 DB 与看护协程。"""
    await app.state.orch.startup()


async def orchestrator_shutdown(app: FastAPI) -> None:
    """供宿主应用 lifespan 调用：停止看护协程并释放资源。"""
    await app.state.orch.shutdown()
