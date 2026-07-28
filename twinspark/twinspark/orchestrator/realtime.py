"""前端实时通道 WS ``/api/v1/realtime``（契约第 5 章）。

- Cookie 鉴权（握手时校验，失败以 HTTP 401 拒绝升级）。
- 连接成功先发 ``ready`` 帧；此后统一信封 ``{ type, timestamp, payload }``
  多播 9 类业务事件给所有已连接前端。
- protocol-level ping/pong（30s ping / 60s 判死）由 uvicorn 服务器层承担：
  部署时以 ``--ws-ping-interval 30 --ws-ping-timeout 60`` 运行（ASGI 应用层
  无法发送协议级 ping 帧）。
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse

from twinspark.orchestrator.auth import websocket_user_ok
from twinspark.orchestrator.models import utcnow
from twinspark.orchestrator.schemas import iso

logger = logging.getLogger(__name__)

router = APIRouter()


class RealtimeHub:
    """已连接前端 WS 集合；``publish`` 供 queue.py 广播业务事件。"""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    def register(self, websocket: WebSocket) -> None:
        self._connections.add(websocket)

    def unregister(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def publish(self, event_type: str, payload: dict) -> None:
        """以统一信封多播事件；发送失败的连接直接剔除。"""
        frame = {"type": event_type, "timestamp": iso(utcnow()), "payload": payload}
        for websocket in list(self._connections):
            try:
                await websocket.send_json(frame)
            except Exception:  # noqa: BLE001 - 死连接剔除，不影响其余广播
                self._connections.discard(websocket)


async def deny_websocket(websocket: WebSocket) -> None:
    """以 HTTP 401 拒绝 WS 升级（契约 5/6）；不支持 denial response 时降级 close。"""
    try:
        await websocket.send_denial_response(
            JSONResponse({"error": "unauthorized"}, status_code=401)
        )
    except Exception:  # noqa: BLE001 - 服务器不支持 denial 扩展时的兜底
        await websocket.close(code=1008)


@router.websocket("/v1/realtime")
async def realtime_websocket(websocket: WebSocket) -> None:
    """前端实时通道：鉴权 → accept → ready 帧 → 挂入 hub 等待推送。"""
    if not websocket_user_ok(websocket):
        await deny_websocket(websocket)
        return

    hub: RealtimeHub = websocket.app.state.orch.hub
    await websocket.accept()
    await websocket.send_json({"type": "ready", "timestamp": iso(utcnow())})
    hub.register(websocket)
    try:
        while True:
            # 服务端→前端单向推送；前端来帧（如 pong 文本）一律忽略。
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        hub.unregister(websocket)
