"""orchestrator 鉴权测试（契约第 2 章 + 7.1 统一错误体）。

覆盖：登录成功/口令错误 401/限流 429、Cookie 属性、logout、me 探活、
无 Cookie 401、mdtt_ token 校验（错 token 401、访问用户态专属端点 403、
通用只读端点放行）。
"""

from __future__ import annotations

import pytest

from tests.conftest import (
    DAEMON_HEADERS,
    ORCH_PASSWORD,
    orch_create_agent,
    orch_login,
)

pytestmark = pytest.mark.asyncio


async def test_login_success_sets_cookie(orch):
    _, client = orch
    response = await client.post("/v1/auth/login", json={"password": ORCH_PASSWORD})
    assert response.status_code == 200
    body = response.json()
    assert body["ok"] is True
    assert "expiresAt" in body
    set_cookie = response.headers["set-cookie"]
    assert "cf_ws_token=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "Secure" in set_cookie
    assert "SameSite=strict" in set_cookie or "SameSite=Strict" in set_cookie
    assert "Max-Age=7776000" in set_cookie


async def test_login_wrong_password_401(orch):
    _, client = orch
    response = await client.post("/v1/auth/login", json={"password": "wrong"})
    assert response.status_code == 401
    assert response.json() == {"error": "invalid_credentials"}


async def test_login_missing_password_400(orch):
    _, client = orch
    response = await client.post("/v1/auth/login", json={})
    assert response.status_code == 400
    assert response.json()["error"] == "invalid_request"


async def test_login_rate_limited_429(orch):
    _, client = orch
    for _ in range(5):
        response = await client.post("/v1/auth/login", json={"password": "wrong"})
        assert response.status_code == 401
    response = await client.post("/v1/auth/login", json={"password": ORCH_PASSWORD})
    assert response.status_code == 429
    body = response.json()
    assert body["error"] == "rate_limited"
    assert "detail" in body


async def test_me_and_logout_flow(orch):
    _, client = orch
    # 未登录 → 401
    response = await client.get("/v1/auth/me")
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}
    # 登录 → me 200
    await orch_login(client)
    response = await client.get("/v1/auth/me")
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    # 登出 → Cookie 清除 → me 401
    response = await client.post("/v1/auth/logout")
    assert response.status_code == 200
    assert response.json() == {"ok": True}
    response = await client.get("/v1/auth/me")
    assert response.status_code == 401


async def test_user_endpoints_require_cookie(orch):
    _, client = orch
    response = await client.get("/v1/tasks")
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


async def test_daemon_token_validation(orch):
    _, client = orch
    # 无 token → 401
    response = await client.get("/v1/daemon/claim-tasks")
    assert response.status_code == 401
    # 错 token（带 mdtt_ 前缀但不匹配）→ 401
    response = await client.get(
        "/v1/daemon/claim-tasks", headers={"Authorization": "Bearer mdtt_wrong"}
    )
    assert response.status_code == 401
    # 非 mdtt_ 前缀 → 401
    response = await client.get(
        "/v1/daemon/claim-tasks", headers={"Authorization": "Bearer abc"}
    )
    assert response.status_code == 401
    # 正确 token → 200
    response = await client.get("/v1/daemon/claim-tasks", headers=DAEMON_HEADERS)
    assert response.status_code == 200
    assert response.json() == {"tasks": [], "agents": {}}


async def test_daemon_token_forbidden_on_user_endpoint(orch):
    """契约 1.2/7.2：mdtt_ token 不能访问用户态专属端点 → 403 forbidden。"""
    _, client = orch
    response = await client.post(
        "/v1/tasks",
        json={"agentId": "agt_x", "prompt": "hi"},
        headers=DAEMON_HEADERS,
    )
    assert response.status_code == 403
    assert response.json() == {"error": "forbidden"}


async def test_daemon_token_allowed_on_shared_read_endpoint(orch):
    """契约 1.2：通用只读端点（GET /v1/tasks/:taskId）两种凭证均可。"""
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    response = await client.post(
        "/v1/tasks", json={"agentId": agent["id"], "prompt": "hi"}
    )
    task_id = response.json()["task"]["id"]
    # 清空 Cookie，仅用 daemon token 读取
    client.cookies.clear()
    response = await client.get(f"/v1/tasks/{task_id}", headers=DAEMON_HEADERS)
    assert response.status_code == 200
    assert response.json()["task"]["id"] == task_id
