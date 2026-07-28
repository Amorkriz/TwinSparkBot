"""任务状态机 / cancel / seq / 超时看护测试（契约 1.3、3、6.3、6.4）。

Daemon 侧行为经降级轮询四端点驱动（claim-tasks / messages / complete / fail），
WS 全链见 test_orchestrator_ws.py。
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import httpx
import pytest

from tests.conftest import (
    DAEMON_HEADERS,
    make_orch_settings,
    orch_create_agent,
    orch_create_task,
    orch_login,
)
from twinspark.orchestrator import create_orchestrator_app

pytestmark = pytest.mark.asyncio


@asynccontextmanager
async def orch_client(
    tmp_path: Any, **overrides: Any
) -> AsyncIterator[tuple[Any, httpx.AsyncClient]]:
    """带自定义阈值的已启动 orchestrator（超时看护等注入短阈值用）。"""
    app = create_orchestrator_app(make_orch_settings(tmp_path, **overrides))
    await app.state.orch.startup()
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="https://testserver"
    ) as client:
        yield app, client
    await app.state.orch.shutdown()


async def _claim(client: httpx.AsyncClient, limit: int = 3) -> list[dict]:
    response = await client.get(
        f"/v1/daemon/claim-tasks?limit={limit}", headers=DAEMON_HEADERS
    )
    assert response.status_code == 200, response.text
    return response.json()["tasks"]


async def _post_message(
    client: httpx.AsyncClient, task_id: str, seq: int, content: str = "line",
    type_: str = "log", tool: str | None = None,
) -> httpx.Response:
    body: dict[str, Any] = {"seq": seq, "type": type_, "content": content}
    if tool is not None:
        body["tool"] = tool
    return await client.post(
        f"/v1/daemon/tasks/{task_id}/messages", json=body, headers=DAEMON_HEADERS
    )


# --------------------------------------------------------------------------- #
# 状态机全链（轮询模式）                                                          #
# --------------------------------------------------------------------------- #
async def test_full_chain_queued_dispatched_running_completed(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    assert task["status"] == "queued"
    assert task["seqVersion"] == 0
    assert task["context"] == {"source": "direct"}
    # camelCase 序列化断言（契约 1.5）
    assert "agentId" in task and "createdAt" in task
    assert "agent_id" not in task

    # Daemon 认领 → dispatched
    claimed = await _claim(client)
    assert [t["id"] for t in claimed] == [task["id"]]
    assert claimed[0]["status"] == "dispatched"

    # 首条 progress → running + startedAt
    response = await _post_message(client, task["id"], seq=1, content="启动")
    assert response.status_code == 200
    detail = (await client.get(f"/v1/tasks/{task['id']}")).json()
    assert detail["task"]["status"] == "running"
    assert detail["task"]["startedAt"]
    assert detail["seqVersion"] == 1

    # tool_call 消息
    response = await _post_message(
        client, task["id"], seq=2, type_="tool_call", tool="Bash", content="ls"
    )
    assert response.status_code == 200

    # complete：sessionId / workDir 合并入 result
    response = await client.post(
        f"/v1/daemon/tasks/{task['id']}/complete",
        json={
            "result": {"summary": "done"},
            "sessionId": "sess-1",
            "workDir": "/tmp/wd",
        },
        headers=DAEMON_HEADERS,
    )
    assert response.status_code == 200
    final = response.json()["task"]
    assert final["status"] == "completed"
    assert final["result"] == {
        "summary": "done", "sessionId": "sess-1", "workDir": "/tmp/wd",
    }
    assert final["seqVersion"] == 2
    assert final["completedAt"]

    # 终态后 progress → 409 invalid_state
    response = await _post_message(client, task["id"], seq=3)
    assert response.status_code == 409
    assert response.json()["error"] == "invalid_state"


async def test_claim_tasks_limit_zero_keepalive(orch):
    """契约 6.3：``limit=0`` 仅保活——刷新 Runtime last_seen，不认领任务。"""
    app, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])

    # 注册 Runtime（等价于 daemon:register）并取初始 lastSeenAt
    scheduler = app.state.orch.scheduler
    await scheduler.register_runtime({"name": "keepalive-rt"})
    before = (await client.get("/v1/runtimes")).json()["runtimes"][0]

    await asyncio.sleep(0.01)  # 确保 last_seen 时间戳可区分
    assert await _claim(client, limit=0) == []  # 不认领任何任务

    detail = (await client.get(f"/v1/tasks/{task['id']}")).json()
    assert detail["task"]["status"] == "queued"  # 任务仍在队列
    after = (await client.get("/v1/runtimes")).json()["runtimes"][0]
    assert after["lastSeenAt"] > before["lastSeenAt"]  # 保活已刷新
    assert after["status"] == "online"


async def test_fail_path(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    await _claim(client)
    response = await client.post(
        f"/v1/daemon/tasks/{task['id']}/fail",
        json={"error": "process exited 1", "failureReason": "process_exit"},
        headers=DAEMON_HEADERS,
    )
    assert response.status_code == 200
    failed = response.json()["task"]
    assert failed["status"] == "failed"
    assert failed["error"] == "process exited 1"


async def test_progress_on_queued_task_409(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    response = await _post_message(client, task["id"], seq=1)
    assert response.status_code == 409
    assert response.json()["error"] == "invalid_state"


# --------------------------------------------------------------------------- #
# cancel 各状态（契约 3.5）                                                      #
# --------------------------------------------------------------------------- #
async def test_cancel_queued(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    response = await client.post(f"/v1/tasks/{task['id']}/cancel")
    assert response.status_code == 200
    assert response.json()["task"]["status"] == "cancelled"
    # 终态再 cancel → 409
    response = await client.post(f"/v1/tasks/{task['id']}/cancel")
    assert response.status_code == 409
    assert response.json()["error"] == "invalid_state"


async def test_cancel_dispatched_and_running(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client, max_concurrent_tasks=2)
    task_a = await orch_create_task(client, agent["id"], prompt="A")
    task_b = await orch_create_task(client, agent["id"], prompt="B")
    await _claim(client)
    # dispatched → cancelled
    response = await client.post(f"/v1/tasks/{task_a['id']}/cancel")
    assert response.status_code == 200
    assert response.json()["task"]["status"] == "cancelled"
    # running → cancelled
    await _post_message(client, task_b["id"], seq=1)
    response = await client.post(f"/v1/tasks/{task_b['id']}/cancel")
    assert response.status_code == 200
    assert response.json()["task"]["status"] == "cancelled"


async def test_cancel_unknown_404(orch):
    _, client = orch
    await orch_login(client)
    response = await client.post("/v1/tasks/tsk_nope/cancel")
    assert response.status_code == 404
    assert response.json()["error"] == "task_not_found"


# --------------------------------------------------------------------------- #
# seq 单调 / 幂等 / fromSeq 增量（契约 5.4、6.1）                                 #
# --------------------------------------------------------------------------- #
async def test_seq_monotonic_and_duplicate_dropped(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    await _claim(client)
    for seq in (1, 2, 3):
        response = await _post_message(client, task["id"], seq=seq, content=f"m{seq}")
        assert response.status_code == 200
    # Daemon 重发旧 seq → 幂等丢弃，seqVersion 不变
    response = await _post_message(client, task["id"], seq=2, content="dup")
    assert response.status_code == 200
    detail = (await client.get(f"/v1/tasks/{task['id']}")).json()
    assert detail["seqVersion"] == 3
    seqs = [m["seq"] for m in detail["messages"]]
    assert seqs == [1, 2, 3]
    assert [m["content"] for m in detail["messages"]] == ["m1", "m2", "m3"]


async def test_messages_from_seq_incremental(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    task = await orch_create_task(client, agent["id"])
    await _claim(client)
    for seq in (1, 2, 3):
        await _post_message(client, task["id"], seq=seq, content=f"m{seq}")
    response = await client.get(f"/v1/tasks/{task['id']}/messages?fromSeq=1")
    assert response.status_code == 200
    body = response.json()
    assert [m["seq"] for m in body["messages"]] == [2, 3]
    assert body["seqVersion"] == 3
    # fromSeq 缺省 0 → 全量
    response = await client.get(f"/v1/tasks/{task['id']}/messages")
    assert [m["seq"] for m in response.json()["messages"]] == [1, 2, 3]
    # 未知任务 → 404
    response = await client.get("/v1/tasks/tsk_nope/messages")
    assert response.status_code == 404
    assert response.json()["error"] == "task_not_found"


# --------------------------------------------------------------------------- #
# Agent CRUD 错误码（契约 3.6–3.9）                                              #
# --------------------------------------------------------------------------- #
async def test_agent_crud_and_errors(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client, slug="agent-a")
    # slug 冲突 → 409 slug_conflict
    response = await client.post(
        "/v1/agents",
        json={
            "name": "Dup", "slug": "agent-a",
            "instructions": "x", "provider": "claude-code",
        },
    )
    assert response.status_code == 409
    assert response.json()["error"] == "slug_conflict"
    # 非法 slug → 400
    response = await client.post(
        "/v1/agents",
        json={
            "name": "Bad", "slug": "Bad_Slug",
            "instructions": "x", "provider": "claude-code",
        },
    )
    assert response.status_code == 400
    # 无 Runtime → 派生状态 offline
    response = await client.get("/v1/agents")
    assert response.status_code == 200
    assert response.json()["agents"][0]["status"] == "offline"
    # patch 更新 + 未知 agent 404
    response = await client.patch(
        f"/v1/agents/{agent['id']}", json={"name": "Renamed"}
    )
    assert response.status_code == 200
    assert response.json()["agent"]["name"] == "Renamed"
    response = await client.patch("/v1/agents/agt_nope", json={"name": "x"})
    assert response.status_code == 404
    assert response.json()["error"] == "agent_not_found"
    # 有非终态任务 → 删除 409 agent_busy
    task = await orch_create_task(client, agent["id"])
    response = await client.delete(f"/v1/agents/{agent['id']}")
    assert response.status_code == 409
    assert response.json()["error"] == "agent_busy"
    # 任务终态后可删
    await client.post(f"/v1/tasks/{task['id']}/cancel")
    response = await client.delete(f"/v1/agents/{agent['id']}")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


async def test_create_task_unknown_agent_404(orch):
    _, client = orch
    await orch_login(client)
    response = await client.post(
        "/v1/tasks", json={"agentId": "agt_nope", "prompt": "hi"}
    )
    assert response.status_code == 404
    assert response.json()["error"] == "agent_not_found"


# --------------------------------------------------------------------------- #
# 列表过滤 / 分页（契约 3.2）                                                    #
# --------------------------------------------------------------------------- #
async def test_task_list_filter_and_pagination(orch):
    _, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client)
    ids = []
    for index in range(3):
        task = await orch_create_task(client, agent["id"], prompt=f"t{index}")
        ids.append(task["id"])
    response = await client.get("/v1/tasks?limit=2")
    body = response.json()
    assert len(body["tasks"]) == 2
    assert body["total"] == 3
    # before 游标翻页
    before = body["tasks"][-1]["id"]
    response = await client.get(f"/v1/tasks?limit=2&before={before}")
    assert [t["id"] for t in response.json()["tasks"]] == [ids[0]]
    # status 过滤
    await client.post(f"/v1/tasks/{ids[0]}/cancel")
    response = await client.get("/v1/tasks?status=cancelled")
    body = response.json()
    assert body["total"] == 1
    assert body["tasks"][0]["id"] == ids[0]
    # 非法 status → 400
    response = await client.get("/v1/tasks?status=bogus")
    assert response.status_code == 400


# --------------------------------------------------------------------------- #
# 超时看护（契约 6.4，注入短阈值）                                                #
# --------------------------------------------------------------------------- #
async def test_watchdog_times_out_stalled_task(tmp_path):
    async with orch_client(
        tmp_path, task_timeout_seconds=0.3, watchdog_interval_seconds=0.05
    ) as (_, client):
        await orch_login(client)
        agent = await orch_create_agent(client)
        task = await orch_create_task(client, agent["id"])
        await _claim(client)  # dispatched
        deadline = asyncio.get_running_loop().time() + 3.0
        status = None
        while asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.1)
            detail = (await client.get(f"/v1/tasks/{task['id']}")).json()
            status = detail["task"]["status"]
            if status == "failed":
                break
        assert status == "failed"
        assert "timed out" in detail["task"]["error"]


async def test_watchdog_spares_active_task(tmp_path):
    """持续有 progress 的任务不会被超时看护误杀。"""
    async with orch_client(
        tmp_path, task_timeout_seconds=0.5, watchdog_interval_seconds=0.05
    ) as (_, client):
        await orch_login(client)
        agent = await orch_create_agent(client)
        task = await orch_create_task(client, agent["id"])
        await _claim(client)
        for seq in range(1, 5):
            await _post_message(client, task["id"], seq=seq)
            await asyncio.sleep(0.2)
        detail = (await client.get(f"/v1/tasks/{task['id']}")).json()
        assert detail["task"]["status"] == "running"
