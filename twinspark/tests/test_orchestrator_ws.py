"""双 WS 通道测试（契约第 5、6 章）：realtime 多播 + daemon 通道全链。

用 starlette TestClient（with 块触发 lifespan）驱动：
daemon:register → runtime:online → task:queued → task:assign → claim-ack →
task:dispatched → progress → task:running / task:message → complete →
task:completed；以及握手鉴权失败拒绝、runtime 失联看护广播。
"""

from __future__ import annotations

import time

import pytest
from starlette.testclient import TestClient

from tests.conftest import (
    DAEMON_HEADERS,
    ORCH_PASSWORD,
    make_orch_settings,
)
from twinspark.orchestrator import create_orchestrator_app

REGISTER_PAYLOAD = {
    "name": "test-daemon",
    "detectedAgents": ["claude-code"],
    "os": "darwin",
    "daemonVersion": "0.1.0",
}


def _client(tmp_path, **overrides) -> TestClient:
    app = create_orchestrator_app(make_orch_settings(tmp_path, **overrides))
    return TestClient(app, base_url="https://testserver")


def _login_cookie(client: TestClient) -> dict[str, str]:
    response = client.post("/v1/auth/login", json={"password": ORCH_PASSWORD})
    assert response.status_code == 200, response.text
    token = client.cookies.get("cf_ws_token")
    assert token
    return {"Cookie": f"cf_ws_token={token}"}


def test_realtime_rejects_without_cookie(tmp_path):
    with _client(tmp_path) as client:
        with pytest.raises(Exception):  # noqa: B017 - 版本差异：denial/close 异常类型不同
            with client.websocket_connect("/v1/realtime"):
                pass


def test_daemon_ws_rejects_wrong_token(tmp_path):
    with _client(tmp_path) as client:
        with pytest.raises(Exception):  # noqa: B017
            with client.websocket_connect(
                "/v1/daemon/ws", headers={"Authorization": "Bearer mdtt_wrong"}
            ):
                pass


def test_ws_full_chain(tmp_path):
    with _client(tmp_path) as client:
        cookie = _login_cookie(client)
        with client.websocket_connect("/v1/realtime", headers=cookie) as frontend:
            ready = frontend.receive_json()
            assert ready["type"] == "ready"
            assert "timestamp" in ready

            with client.websocket_connect(
                "/v1/daemon/ws", headers=DAEMON_HEADERS
            ) as daemon:
                # register → runtime:online（含完整 Runtime）
                daemon.send_json(
                    {"type": "daemon:register", "payload": REGISTER_PAYLOAD}
                )
                frame = frontend.receive_json()
                assert frame["type"] == "runtime:online"
                runtime = frame["payload"]["runtime"]
                assert runtime["status"] == "online"
                assert runtime["detectedAgents"] == ["claude-code"]
                assert runtime["metadata"]["os"] == "darwin"

                # 建 Agent + 任务 → task:queued 广播
                response = client.post(
                    "/v1/agents",
                    json={
                        "name": "WS Agent",
                        "slug": "ws-agent",
                        "instructions": "do it",
                        "provider": "claude-code",
                    },
                )
                assert response.status_code == 201, response.text
                agent = response.json()["agent"]
                response = client.post(
                    "/v1/tasks", json={"agentId": agent["id"], "prompt": "run"}
                )
                assert response.status_code == 201, response.text
                task_id = response.json()["task"]["id"]

                frame = frontend.receive_json()
                assert frame["type"] == "task:queued"
                assert frame["payload"]["task"]["id"] == task_id
                assert frame["payload"]["task"]["status"] == "queued"

                # Daemon 收到 task:assign（含 task + agent）
                assign = daemon.receive_json()
                assert assign["type"] == "task:assign"
                assert assign["payload"]["task"]["id"] == task_id
                assert assign["payload"]["agent"]["id"] == agent["id"]

                # claim-ack → task:dispatched
                daemon.send_json(
                    {"type": "task:claim-ack", "payload": {"taskId": task_id}}
                )
                frame = frontend.receive_json()
                assert frame["type"] == "task:dispatched"
                assert frame["payload"]["taskId"] == task_id
                assert frame["payload"]["runtimeId"] == runtime["id"]

                # 首条 progress → task:running + task:message(seq=1)
                daemon.send_json(
                    {
                        "type": "task:progress",
                        "payload": {
                            "taskId": task_id,
                            "seq": 1,
                            "type": "log",
                            "content": "started",
                        },
                    }
                )
                frame = frontend.receive_json()
                assert frame["type"] == "task:running"
                assert frame["payload"]["taskId"] == task_id
                assert frame["payload"]["startedAt"]
                frame = frontend.receive_json()
                assert frame["type"] == "task:message"
                assert frame["payload"] == {
                    "taskId": task_id,
                    "seq": 1,
                    "type": "log",
                    "content": "started",
                }

                # tool_call 消息（含 tool 字段）
                daemon.send_json(
                    {
                        "type": "task:progress",
                        "payload": {
                            "taskId": task_id,
                            "seq": 2,
                            "type": "tool_call",
                            "content": "ls -la",
                            "tool": "Bash",
                        },
                    }
                )
                frame = frontend.receive_json()
                assert frame["type"] == "task:message"
                assert frame["payload"]["seq"] == 2
                assert frame["payload"]["tool"] == "Bash"

                # complete → task:completed（result 合并会话恢复字段）
                daemon.send_json(
                    {
                        "type": "task:complete",
                        "payload": {
                            "taskId": task_id,
                            "result": {"summary": "ok"},
                            "sessionId": "sess-9",
                            "workDir": "/tmp/w",
                        },
                    }
                )
                frame = frontend.receive_json()
                assert frame["type"] == "task:completed"
                assert frame["payload"]["taskId"] == task_id
                assert frame["payload"]["seqVersion"] == 2
                assert frame["payload"]["result"] == {
                    "summary": "ok",
                    "sessionId": "sess-9",
                    "workDir": "/tmp/w",
                }

        # REST 侧最终快照与广播一致
        response = client.get(
            f"/v1/tasks/{task_id}", headers=DAEMON_HEADERS
        )
        body = response.json()
        assert body["task"]["status"] == "completed"
        assert body["seqVersion"] == 2
        assert [m["seq"] for m in body["messages"]] == [1, 2]


def test_ws_cancel_pushes_task_cancel_to_daemon(tmp_path):
    with _client(tmp_path) as client:
        cookie = _login_cookie(client)
        with client.websocket_connect("/v1/realtime", headers=cookie) as frontend:
            assert frontend.receive_json()["type"] == "ready"
            with client.websocket_connect(
                "/v1/daemon/ws", headers=DAEMON_HEADERS
            ) as daemon:
                daemon.send_json(
                    {"type": "daemon:register", "payload": REGISTER_PAYLOAD}
                )
                assert frontend.receive_json()["type"] == "runtime:online"
                response = client.post(
                    "/v1/agents",
                    json={
                        "name": "A",
                        "slug": "cancel-agent",
                        "instructions": "x",
                        "provider": "claude-code",
                    },
                )
                agent = response.json()["agent"]
                response = client.post(
                    "/v1/tasks", json={"agentId": agent["id"], "prompt": "run"}
                )
                task_id = response.json()["task"]["id"]
                assert frontend.receive_json()["type"] == "task:queued"
                assert daemon.receive_json()["type"] == "task:assign"
                daemon.send_json(
                    {"type": "task:claim-ack", "payload": {"taskId": task_id}}
                )
                assert frontend.receive_json()["type"] == "task:dispatched"

                # 用户取消已下发任务 → Daemon 收到 task:cancel
                response = client.post(f"/v1/tasks/{task_id}/cancel")
                assert response.status_code == 200
                frame = daemon.receive_json()
                assert frame["type"] == "task:cancel"
                assert frame["payload"]["taskId"] == task_id
                frame = frontend.receive_json()
                assert frame["type"] == "task:cancelled"
                assert frame["payload"]["taskId"] == task_id


def test_runtime_offline_watchdog_broadcast(tmp_path):
    """Daemon 断连且心跳超时 → 看护判 offline 并广播 runtime:offline。"""
    with _client(
        tmp_path, heartbeat_timeout_seconds=0.2, watchdog_interval_seconds=0.05
    ) as client:
        cookie = _login_cookie(client)
        with client.websocket_connect("/v1/realtime", headers=cookie) as frontend:
            assert frontend.receive_json()["type"] == "ready"
            with client.websocket_connect(
                "/v1/daemon/ws", headers=DAEMON_HEADERS
            ) as daemon:
                daemon.send_json(
                    {"type": "daemon:register", "payload": REGISTER_PAYLOAD}
                )
                frame = frontend.receive_json()
                assert frame["type"] == "runtime:online"
                runtime_id = frame["payload"]["runtime"]["id"]
            # daemon WS 已关闭；等待看护判定
            started = time.monotonic()
            frame = frontend.receive_json()
            assert frame["type"] == "runtime:offline"
            assert frame["payload"]["runtimeId"] == runtime_id
            assert time.monotonic() - started < 5.0
        # REST 侧状态一致（TestClient 已持会话 Cookie）
        response = client.get("/v1/runtimes")
        assert response.status_code == 200
        runtimes = response.json()["runtimes"]
        assert runtimes[0]["status"] == "offline"


def test_heartbeat_keeps_runtime_online(tmp_path):
    with _client(
        tmp_path, heartbeat_timeout_seconds=0.4, watchdog_interval_seconds=0.05
    ) as client:
        _login_cookie(client)
        with client.websocket_connect(
            "/v1/daemon/ws", headers=DAEMON_HEADERS
        ) as daemon:
            daemon.send_json(
                {"type": "daemon:register", "payload": REGISTER_PAYLOAD}
            )
            for _ in range(4):
                time.sleep(0.2)
                daemon.send_json(
                    {"type": "daemon:heartbeat", "payload": {"runningTaskIds": []}}
                )
            time.sleep(0.1)
            response = client.get("/v1/runtimes")
            assert response.json()["runtimes"][0]["status"] == "online"
