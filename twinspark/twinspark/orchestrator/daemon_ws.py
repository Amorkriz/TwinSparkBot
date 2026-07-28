"""Daemon 通道：WS ``/api/v1/daemon/ws`` 与降级轮询四端点（契约第 6 章）。

- WS 握手 ``Authorization: Bearer mdtt_xxx``，失败以 HTTP 401 拒绝升级；
- 上行：daemon:register / daemon:heartbeat / task:claim-ack / task:progress /
  task:complete / task:fail；下行：task:assign / task:cancel；
- 信封与前端通道完全一致 ``{ type, timestamp, payload }``；
- 降级轮询：GET claim-tasks、POST tasks/:id/messages|complete|fail。
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request, WebSocket, WebSocketDisconnect

from twinspark.orchestrator.auth import ApiError, require_daemon, websocket_daemon_ok
from twinspark.orchestrator.models import utcnow
from twinspark.orchestrator.realtime import deny_websocket
from twinspark.orchestrator.schemas import (
    AgentOut,
    DaemonCompleteIn,
    DaemonFailIn,
    DaemonProgressIn,
    TaskOut,
    dump,
    iso,
)

logger = logging.getLogger(__name__)

router = APIRouter()


class DaemonHub:
    """runtime_id → 已连接 Daemon WS，供 queue.py 下发 assign/cancel。"""

    def __init__(self) -> None:
        self._connections: dict[str, WebSocket] = {}

    def attach(self, runtime_id: str, websocket: WebSocket) -> None:
        self._connections[runtime_id] = websocket

    def detach(self, runtime_id: str) -> None:
        self._connections.pop(runtime_id, None)

    def is_connected(self, runtime_id: str) -> bool:
        return runtime_id in self._connections

    async def send(self, runtime_id: str, event_type: str, payload: dict) -> bool:
        """向指定 Runtime 下发信封消息；连接不存在/发送失败返回 ``False``。"""
        websocket = self._connections.get(runtime_id)
        if websocket is None:
            return False
        frame = {"type": event_type, "timestamp": iso(utcnow()), "payload": payload}
        try:
            await websocket.send_json(frame)
        except Exception:  # noqa: BLE001 - 死连接剔除
            self._connections.pop(runtime_id, None)
            return False
        return True


@router.websocket("/v1/daemon/ws")
async def daemon_websocket(websocket: WebSocket) -> None:
    """Daemon 双向通道：鉴权 → accept → 处理上行事件循环。"""
    if not websocket_daemon_ok(websocket):
        await deny_websocket(websocket)
        return

    state = websocket.app.state.orch
    scheduler = state.scheduler
    daemon_hub: DaemonHub = state.daemon_hub
    await websocket.accept()
    runtime_id: Optional[str] = None
    try:
        while True:
            frame = await websocket.receive_json()
            event_type = frame.get("type")
            payload: dict[str, Any] = frame.get("payload") or {}
            try:
                if event_type == "daemon:register":
                    runtime_id = await scheduler.register_runtime(payload)
                    daemon_hub.attach(runtime_id, websocket)
                    scheduler.kick()
                elif event_type == "daemon:heartbeat":
                    if runtime_id is not None:
                        await scheduler.heartbeat(
                            runtime_id, list(payload.get("runningTaskIds") or [])
                        )
                elif event_type == "task:claim-ack":
                    if runtime_id is not None and payload.get("taskId"):
                        await scheduler.claim_ack(payload["taskId"], runtime_id)
                elif event_type == "task:progress":
                    await scheduler.progress(
                        payload.get("taskId", ""),
                        payload.get("seq"),
                        payload.get("type", ""),
                        payload.get("content", ""),
                        payload.get("tool"),
                    )
                elif event_type == "task:complete":
                    await scheduler.complete(
                        payload.get("taskId", ""),
                        payload.get("result") or {},
                        payload.get("sessionId"),
                        payload.get("workDir"),
                    )
                elif event_type == "task:fail":
                    await scheduler.fail(
                        payload.get("taskId", ""),
                        payload.get("error", ""),
                        payload.get("failureReason", ""),
                    )
                else:
                    logger.debug("ignoring unknown daemon event: %s", event_type)
            except ApiError as exc:
                # 上行消息业务失败（如任务已终态）不断连，仅记录
                logger.warning(
                    "daemon event %s rejected: %s %s",
                    event_type,
                    exc.status_code,
                    exc.error,
                )
    except WebSocketDisconnect:
        pass
    finally:
        if runtime_id is not None:
            daemon_hub.detach(runtime_id)
        # offline 判定交由看护协程（45s 无心跳），支持 Daemon 快速重连恢复


# --------------------------------------------------------------------------- #
# 降级轮询四端点（契约 6.3，均要求 mdtt_ token）                                  #
# --------------------------------------------------------------------------- #
@router.get("/v1/daemon/claim-tasks", dependencies=[Depends(require_daemon)])
async def claim_tasks(
    request: Request, limit: int = Query(3, ge=0, le=100)
) -> dict[str, Any]:
    """原子认领至多 ``limit`` 个 queued 任务；请求本身充当一次心跳。

    ``limit=0``：仅保活——刷新 Runtime last_seen，不认领任何任务
    （Daemon 满载时的心跳保活，契约 6.3）。
    """
    scheduler = request.app.state.orch.scheduler
    tasks, agents = await scheduler.claim_tasks(limit)
    async with request.app.state.orch.sessionmaker() as session:
        from twinspark.orchestrator.queue import derive_agent_status

        agents_out: dict[str, dict[str, Any]] = {}
        for agent_id, agent in agents.items():
            status = await derive_agent_status(session, agent)
            agents_out[agent_id] = dump(AgentOut.from_row(agent, status))
    return {
        "tasks": [dump(TaskOut.from_row(t)) for t in tasks],
        "agents": agents_out,
    }


@router.post(
    "/v1/daemon/tasks/{task_id}/messages", dependencies=[Depends(require_daemon)]
)
async def daemon_post_message(
    task_id: str, body: DaemonProgressIn, request: Request
) -> dict[str, Any]:
    """回传进度（同 ``task:progress`` payload，不含 taskId）。"""
    scheduler = request.app.state.orch.scheduler
    await scheduler.progress(task_id, body.seq, body.type, body.content, body.tool)
    return {"ok": True}


@router.post(
    "/v1/daemon/tasks/{task_id}/complete", dependencies=[Depends(require_daemon)]
)
async def daemon_complete(
    task_id: str, body: DaemonCompleteIn, request: Request
) -> dict[str, Any]:
    """任务成功完成（同 ``task:complete`` payload，不含 taskId）。"""
    scheduler = request.app.state.orch.scheduler
    task = await scheduler.complete(task_id, body.result, body.session_id, body.work_dir)
    return {"task": dump(TaskOut.from_row(task))}


@router.post(
    "/v1/daemon/tasks/{task_id}/fail", dependencies=[Depends(require_daemon)]
)
async def daemon_fail(
    task_id: str, body: DaemonFailIn, request: Request
) -> dict[str, Any]:
    """任务失败（同 ``task:fail`` payload，不含 taskId）。"""
    scheduler = request.app.state.orch.scheduler
    task = await scheduler.fail(task_id, body.error, body.failure_reason)
    return {"task": dump(TaskOut.from_row(task))}
