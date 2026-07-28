"""Daemon connection：降级轮询认领 + REST 回传全链测试（对接真实 orchestrator）。

WS 不可用场景下（``_ws is None``）ServerConnection 的 Emitter 自动走 REST
四端点；用 ASGITransport 直连任务 #4 的 orchestrator 子应用作 mock 服务端。
"""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path
from typing import Any

import httpx

from tests.conftest import (
    DAEMON_HEADERS,
    orch_create_agent,
    orch_create_task,
    orch_login,
)
from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.connection import ServerConnection
from twinspark.daemon.executor import Executor
from twinspark.daemon.runtime import ProviderSpec


def _script(tmp_path: Path, name: str, body: str) -> str:
    path = tmp_path / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _daemon_settings(tmp_path: Path, **overrides: Any) -> DaemonSettings:
    defaults: dict[str, Any] = dict(
        daemon_token="mdtt_test-token",
        workdir_root=str(tmp_path / "workspaces"),
        task_timeout_seconds=10.0,
        term_grace_seconds=0.5,
        poll_interval_seconds=0.05,
    )
    defaults.update(overrides)
    return DaemonSettings(**defaults)


def _wire(
    tmp_path: Path,
    app: Any,
    exe: str,
    request_log: list[str] | None = None,
    **setting_overrides: Any,
) -> tuple[ServerConnection, Executor, httpx.AsyncClient]:
    """组装 ServerConnection + Executor（http 直连 ASGI，WS 保持断开）。"""
    settings = _daemon_settings(tmp_path, **setting_overrides)
    spec = ProviderSpec(
        provider="fake-echo", executable=exe,
        prompt_via="argv", output="text", available=True,
    )

    async def _record(request: httpx.Request) -> None:
        if request_log is not None:
            request_log.append(str(request.url))

    daemon_http = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="https://testserver",
        headers=DAEMON_HEADERS,
        event_hooks={"request": [_record]},
    )
    connection = ServerConnection(
        settings, {"fake-echo": spec}, http_client=daemon_http
    )
    executor = Executor(settings, {"fake-echo": spec}, connection)
    connection.executor = executor
    return connection, executor, daemon_http


async def _wait_status(
    client: httpx.AsyncClient, task_id: str, expected: str, timeout: float = 10.0
) -> dict[str, Any]:
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        detail = (await client.get(f"/v1/tasks/{task_id}")).json()
        if detail["task"]["status"] == expected:
            return detail["task"]
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(
                f"task {task_id} stuck at {detail['task']['status']}"
            )
        await asyncio.sleep(0.05)


# ------------------------------ 认领→执行→REST 回传 ------------------------ #
async def test_poll_claim_execute_complete_via_rest(orch, tmp_path: Path):
    app, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client, provider="fake-echo")
    task = await orch_create_task(client, agent["id"], prompt="hello daemon")

    exe = _script(tmp_path, "ok.sh", 'echo step-1\necho step-2\nexit 0')
    connection, executor, daemon_http = _wire(tmp_path, app, exe)
    try:
        assert not connection.ws_connected  # 全程 REST 降级
        claimed = await connection.poll_once()
        assert claimed == 1
        final = await _wait_status(client, task["id"], "completed")
        assert final["result"]["exitCode"] == 0
        assert final["result"]["workDir"]
        # messages 有序（seq 服务端幂等接收 Daemon 本地自增）
        messages = (
            await client.get(f"/v1/tasks/{task['id']}/messages")
        ).json()["messages"]
        seqs = [m["seq"] for m in messages]
        assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
        contents = [m["content"] for m in messages]
        assert "step-1" in contents and "step-2" in contents
        # 空队列再轮询 → 0
        assert await connection.poll_once() == 0
    finally:
        await executor.shutdown()
        await daemon_http.aclose()


async def test_poll_fail_path_via_rest(orch, tmp_path: Path):
    app, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client, provider="fake-echo")
    task = await orch_create_task(client, agent["id"])

    exe = _script(tmp_path, "bad.sh", 'echo doom >&2\nexit 3')
    connection, executor, daemon_http = _wire(tmp_path, app, exe)
    try:
        assert await connection.poll_once() == 1
        final = await _wait_status(client, task["id"], "failed")
        # TaskOut 不暴露 failureReason（存库字段），断言 error 摘要
        assert "code 3" in final["error"] and "doom" in final["error"]
    finally:
        await executor.shutdown()
        await daemon_http.aclose()


# ------------------------------ 容量与保活协调 ------------------------------ #
async def test_poll_keepalive_when_full(orch, tmp_path: Path):
    """满载时 poll_once 仍发 limit=0 保活请求，但不认领新任务。"""
    app, client = orch
    await orch_login(client)
    agent = await orch_create_agent(client, provider="fake-echo")
    task = await orch_create_task(client, agent["id"])

    exe = _script(tmp_path, "slow.sh", "sleep 30")
    request_log: list[str] = []
    connection, executor, daemon_http = _wire(
        tmp_path, app, exe, request_log=request_log, max_concurrent_tasks=1
    )
    try:
        assert await connection.poll_once() == 1  # 占满唯一槽位
        extra = await orch_create_task(client, agent["id"], prompt="第二个")
        request_log.clear()
        # 满载：不认领，但必须发出 limit=0 保活请求（契约 6.3 心跳）
        assert await connection.poll_once() == 0
        assert len(request_log) == 1
        assert "claim-tasks" in request_log[0] and "limit=0" in request_log[0]
        assert executor.running_task_ids == [task["id"]]  # 未启动新任务
        detail = (await client.get(f"/v1/tasks/{extra['id']}")).json()
        assert detail["task"]["status"] == "queued"  # 未被认领而滞留
    finally:
        await executor.shutdown()
        await daemon_http.aclose()


# ------------------------------ 注册 payload ------------------------------ #
async def test_register_payload_shape(tmp_path: Path):
    settings = _daemon_settings(tmp_path, daemon_name="test-mac")
    spec_ok = ProviderSpec(
        provider="claude-code", executable="/x", available=True
    )
    spec_no = ProviderSpec(provider="codex", executable="codex")
    connection = ServerConnection(
        settings, {"claude-code": spec_ok, "codex": spec_no},
        http_client=httpx.AsyncClient(base_url="http://unused"),
    )
    payload = connection._register_payload()
    assert payload["name"] == "test-mac"
    assert payload["detectedAgents"] == ["claude-code"]  # 仅 available
    assert payload["daemonVersion"] == settings.daemon_version
    await connection._http.aclose()


async def test_ws_url_derivation(tmp_path: Path):
    https = _daemon_settings(tmp_path, server_url="https://cogniflux.me")
    assert https.ws_url == "wss://cogniflux.me/api/v1/daemon/ws"
    http = _daemon_settings(tmp_path, server_url="http://127.0.0.1:8000/")
    assert http.ws_url == "ws://127.0.0.1:8000/api/v1/daemon/ws"
    assert http.api_base == "http://127.0.0.1:8000/api"
