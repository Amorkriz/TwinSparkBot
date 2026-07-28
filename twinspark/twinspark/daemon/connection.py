"""与协调后端的连接层（契约 6.1–6.3）。

- 首选 outbound WS ``/api/v1/daemon/ws``（``Authorization: Bearer mdtt_``）；
  连接后发 ``daemon:register``（含 detectedAgents），每 15s
  ``daemon:heartbeat``（带 runningTaskIds）；
- WS 断开：指数退避重连；退避窗口内自动降级为 3s 轮询
  ``GET /api/v1/daemon/claim-tasks`` + REST 回传（轮询请求本身充当心跳，
  契约 6.3）；WS 恢复后切回；
- 本类同时实现 executor 的 ``Emitter`` 接口：WS 可用走 WS 事件，否则走
  REST 四端点（messages / complete / fail）。
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import platform
from typing import Any, Optional

import httpx

from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.executor import Executor
from twinspark.daemon.runtime import ProviderSpec, detected_agent_ids

logger = logging.getLogger(__name__)


class ServerConnection:
    """双模连接（WS / 降级轮询），并作为 Executor 的上行 Emitter。"""

    def __init__(
        self,
        settings: DaemonSettings,
        specs: dict[str, ProviderSpec],
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._settings = settings
        self._specs = specs
        self._http = http_client or httpx.AsyncClient(
            base_url=settings.api_base,
            headers={"Authorization": f"Bearer {settings.daemon_token}"},
            timeout=30.0,
        )
        self._owns_http = http_client is None
        self._ws: Any = None
        self._stop = False
        self.executor: Optional[Executor] = None  # main.py 注入

    # ------------------------------ 生命周期 ------------------------------ #
    async def run(self) -> None:
        """主循环：WS 优先，断开退避重连，退避窗口内降级轮询。"""
        import websockets

        backoff = self._settings.reconnect_base_seconds
        while not self._stop:
            try:
                async with websockets.connect(
                    self._settings.ws_url,
                    additional_headers={
                        "Authorization": f"Bearer {self._settings.daemon_token}"
                    },
                ) as ws:
                    self._ws = ws
                    backoff = self._settings.reconnect_base_seconds
                    logger.info("daemon WS connected: %s", self._settings.ws_url)
                    await self._send_ws("daemon:register", self._register_payload())
                    heartbeat = asyncio.create_task(self._heartbeat_loop())
                    try:
                        async for raw in ws:
                            await self._handle_frame(raw)
                    finally:
                        heartbeat.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await heartbeat
                        self._ws = None
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - 网络异常统一退避
                self._ws = None
                logger.warning("daemon WS unavailable: %s", exc)
            if self._stop:
                break
            # 退避窗口内降级轮询（契约 6.3），随后重试 WS
            logger.info(
                "falling back to polling for %.1fs before WS retry", backoff
            )
            await self._poll_window(backoff)
            backoff = min(backoff * 2, self._settings.reconnect_max_seconds)

    async def stop(self) -> None:
        self._stop = True
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()
        if self._owns_http:
            await self._http.aclose()

    @property
    def ws_connected(self) -> bool:
        return self._ws is not None

    # ------------------------------ WS 收发 ------------------------------ #
    def _register_payload(self) -> dict[str, Any]:
        return {
            "name": self._settings.daemon_name,
            "detectedAgents": detected_agent_ids(self._specs),
            "os": platform.system().lower(),
            "daemonVersion": self._settings.daemon_version,
        }

    async def _send_ws(self, event_type: str, payload: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        frame = {"type": event_type, "payload": payload}
        try:
            await ws.send(json.dumps(frame, ensure_ascii=False))
            return True
        except Exception:  # noqa: BLE001 - 发送失败视为断连
            logger.warning("WS send failed for %s", event_type)
            self._ws = None
            return False

    async def _handle_frame(self, raw: str | bytes) -> None:
        try:
            frame = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            logger.warning("ignoring malformed WS frame")
            return
        event_type = frame.get("type")
        payload = frame.get("payload") or {}
        if self.executor is None:
            return
        if event_type == "task:assign":
            await self.executor.handle_assign(
                payload.get("task") or {}, payload.get("agent") or {}, ack=True
            )
        elif event_type == "task:cancel":
            task_id = payload.get("taskId")
            if task_id:
                await self.executor.cancel(str(task_id))
        # 其余下行事件（如 ready）忽略

    async def _heartbeat_loop(self) -> None:
        """契约 6.1：每 15s ``daemon:heartbeat``（带 runningTaskIds）。"""
        while True:
            await asyncio.sleep(self._settings.heartbeat_interval_seconds)
            running = (
                self.executor.running_task_ids if self.executor else []
            )
            await self._send_ws(
                "daemon:heartbeat", {"runningTaskIds": running}
            )

    # ------------------------------ 降级轮询 ------------------------------ #
    async def _poll_window(self, duration: float) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + duration
        while not self._stop and loop.time() < deadline:
            with contextlib.suppress(Exception):
                await self.poll_once()
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            await asyncio.sleep(
                min(self._settings.poll_interval_seconds, remaining)
            )

    async def poll_once(self) -> int:
        """认领并启动至多 free_slots 个任务；返回本轮认领数。

        契约 6.3：轮询请求本身充当心跳。满载（无空闲槽位）时仍需发
        ``limit=0`` 保活请求（服务端只刷新 last_seen、不认领任务），
        否则 45s 心跳超时会误判 runtime offline（契约 6.4）。
        """
        if self.executor is None:
            return 0
        slots = self.executor.free_slots()
        response = await self._http.get(
            "/v1/daemon/claim-tasks", params={"limit": slots}
        )
        response.raise_for_status()
        if slots <= 0:
            # 仅保活：limit=0 服务端不会返回任务，避免认领后无力执行
            return 0
        body = response.json()
        agents: dict[str, dict[str, Any]] = body.get("agents") or {}
        started = 0
        for task in body.get("tasks") or []:
            agent = agents.get(str(task.get("agentId"))) or {}
            # 轮询认领的任务服务端已置 dispatched，无需 claim-ack
            if await self.executor.handle_assign(task, agent, ack=False):
                started += 1
        return started

    # ------------------------------ Emitter ------------------------------ #
    async def claim_ack(self, task_id: str) -> None:
        await self._send_ws("task:claim-ack", {"taskId": task_id})

    async def progress(
        self,
        task_id: str,
        seq: int,
        type_: str,
        content: str,
        tool: Optional[str] = None,
    ) -> None:
        payload: dict[str, Any] = {
            "taskId": task_id, "seq": seq, "type": type_, "content": content,
        }
        if tool is not None:
            payload["tool"] = tool
        if await self._send_ws("task:progress", payload):
            return
        body = {k: v for k, v in payload.items() if k != "taskId"}
        response = await self._http.post(
            f"/v1/daemon/tasks/{task_id}/messages", json=body
        )
        response.raise_for_status()

    async def complete(
        self,
        task_id: str,
        result: dict[str, Any],
        session_id: Optional[str] = None,
        work_dir: Optional[str] = None,
    ) -> None:
        payload: dict[str, Any] = {"taskId": task_id, "result": result}
        if session_id:
            payload["sessionId"] = session_id
        if work_dir:
            payload["workDir"] = work_dir
        if await self._send_ws("task:complete", payload):
            return
        body = {k: v for k, v in payload.items() if k != "taskId"}
        response = await self._http.post(
            f"/v1/daemon/tasks/{task_id}/complete", json=body
        )
        response.raise_for_status()

    async def fail(
        self, task_id: str, error: str, failure_reason: str
    ) -> None:
        payload = {
            "taskId": task_id, "error": error, "failureReason": failure_reason,
        }
        if await self._send_ws("task:fail", payload):
            return
        body = {k: v for k, v in payload.items() if k != "taskId"}
        response = await self._http.post(
            f"/v1/daemon/tasks/{task_id}/fail", json=body
        )
        response.raise_for_status()
