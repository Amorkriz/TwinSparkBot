"""Shared fixtures for orchestrator tests.

orchestrator 子应用可独立构建（不依赖 DASHSCOPE_API_KEY），每个测试获得
独立的 SQLite 文件与调度器实例；看护阈值可通过 overrides 注入短值。
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import pytest

os.environ.setdefault("DASHSCOPE_API_KEY", "test-key-not-real")

from twinspark.orchestrator import (  # noqa: E402
    OrchestratorSettings,
    create_orchestrator_app,
)

ORCH_PASSWORD = "test-password"
ORCH_DAEMON_TOKEN = "mdtt_test-token"
DAEMON_HEADERS = {"Authorization": f"Bearer {ORCH_DAEMON_TOKEN}"}


def make_orch_settings(tmp_path: Any, **overrides: Any) -> OrchestratorSettings:
    defaults: dict[str, Any] = dict(
        workspace_password=ORCH_PASSWORD,
        jwt_secret="test-jwt-secret",
        daemon_token=ORCH_DAEMON_TOKEN,
        db_path=str(tmp_path / "orchestrator.db"),
        watchdog_interval_seconds=0.05,
    )
    defaults.update(overrides)
    return OrchestratorSettings(**defaults)


@pytest.fixture
def orch_app(tmp_path):
    """未启动的 orchestrator 子应用（WS 测试用 TestClient 触发 lifespan）。"""
    return create_orchestrator_app(make_orch_settings(tmp_path))


@pytest.fixture
async def orch(tmp_path):
    """已启动的 (app, AsyncClient)。https base_url 使 Secure Cookie 可回传。"""
    app = create_orchestrator_app(make_orch_settings(tmp_path))
    await app.state.orch.startup()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="https://testserver"
    ) as client:
        yield app, client
    await app.state.orch.shutdown()


async def orch_login(client: httpx.AsyncClient) -> None:
    response = await client.post("/v1/auth/login", json={"password": ORCH_PASSWORD})
    assert response.status_code == 200, response.text


async def orch_create_agent(
    client: httpx.AsyncClient, slug: str = "agent-a", **overrides: Any
) -> dict:
    body: dict[str, Any] = {
        "name": "Test Agent",
        "slug": slug,
        "instructions": "遵循仓库规范，先读后写。",
        "provider": "claude-code",
    }
    body.update(overrides)
    response = await client.post("/v1/agents", json=body)
    assert response.status_code == 201, response.text
    return response.json()["agent"]


async def orch_create_task(
    client: httpx.AsyncClient, agent_id: str, prompt: str = "补充单元测试"
) -> dict:
    response = await client.post(
        "/v1/tasks", json={"agentId": agent_id, "prompt": prompt}
    )
    assert response.status_code == 201, response.text
    return response.json()["task"]
