"""asyncio 内存调度：任务队列、状态机、失联看护（契约 1.3 / 6.4）。

职责：
- 任务创建入队并广播 ``task:queued``；
- 有在线 Runtime 且 Agent 未超 ``maxConcurrentTasks`` 时经 daemon_ws 下发
  ``task:assign``；Daemon 回 ``task:claim-ack`` 后置 ``dispatched`` 并广播
  ``task:dispatched``（与契约 1.3 迁移表一致）；
- progress 消息落库（seq 服务端校验/分配、任务内严格自增从 1），更新
  ``seq_version`` 并广播 ``task:message``；首条 progress 隐含进入 running；
- complete / fail / cancel 更新终态并广播；
- 看护协程：45s 无心跳判 Runtime offline；dispatched/running 任务 30min
  无进展置 failed（``failureReason: "timeout"``）。
"""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any, Optional

from sqlalchemy import func, select

from twinspark.orchestrator.auth import ApiError
from twinspark.orchestrator.models import (
    MESSAGE_TYPES,
    TERMINAL_STATUSES,
    Runtime,
    TaskMessage,
    WorkflowAgent,
    WorkflowTask,
    utcnow,
)
from twinspark.orchestrator.schemas import (
    AgentOut,
    RuntimeOut,
    TaskOut,
    dump,
    new_id,
)

logger = logging.getLogger(__name__)


async def derive_agent_status(session: Any, agent: WorkflowAgent) -> str:
    """契约 4：有 running 任务为 working；无在线 Runtime 支持其 provider 为
    offline；否则 idle。"""
    running = await session.scalar(
        select(func.count())
        .select_from(WorkflowTask)
        .where(WorkflowTask.agent_id == agent.id, WorkflowTask.status == "running")
    )
    if running:
        return "working"
    runtimes = (
        (await session.execute(select(Runtime).where(Runtime.status == "online")))
        .scalars()
        .all()
    )
    for runtime in runtimes:
        if agent.provider in (runtime.detected_agents or []):
            return "idle"
    return "offline"


class Scheduler:
    """内存调度器。所有落库变更经内部锁串行化（单进程模型）。"""

    def __init__(self, state: Any) -> None:
        self._state = state
        self._lock = asyncio.Lock()
        self._watchdog_task: Optional[asyncio.Task] = None
        # task_id -> (runtime_id, monotonic-ish 时间戳)：已下发待 claim-ack
        self._pending_assign: dict[str, tuple[str, float]] = {}
        self._stopped = False

    # -------------------------- 生命周期 -------------------------- #
    async def start(self) -> None:
        """启动看护协程。"""
        self._stopped = False
        self._watchdog_task = asyncio.create_task(self._watchdog_loop())

    async def stop(self) -> None:
        """停止看护协程。"""
        self._stopped = True
        if self._watchdog_task is not None:
            self._watchdog_task.cancel()
            try:
                await self._watchdog_task
            except asyncio.CancelledError:
                pass
            self._watchdog_task = None

    def _session(self) -> Any:
        return self._state.sessionmaker()

    async def _publish(self, event_type: str, payload: dict) -> None:
        await self._state.hub.publish(event_type, payload)

    # -------------------------- 入队与派发 -------------------------- #
    async def on_task_created(self, task: WorkflowTask) -> None:
        """新任务入队：广播 ``task:queued`` 并尝试派发。"""
        await self._publish("task:queued", {"task": dump(TaskOut.from_row(task))})
        self.kick()

    def kick(self) -> None:
        """触发一轮派发（fire-and-forget）。"""
        asyncio.get_running_loop().create_task(self._dispatch_round())

    async def _dispatch_round(self) -> None:
        """扫描 queued 任务，向匹配的在线 Runtime 下发 ``task:assign``。"""
        try:
            async with self._lock:
                async with self._session() as session:
                    queued = (
                        (
                            await session.execute(
                                select(WorkflowTask)
                                .where(WorkflowTask.status == "queued")
                                .order_by(WorkflowTask.created_at.asc())
                            )
                        )
                        .scalars()
                        .all()
                    )
                    if not queued:
                        return
                    runtimes = (
                        (
                            await session.execute(
                                select(Runtime).where(Runtime.status == "online")
                            )
                        )
                        .scalars()
                        .all()
                    )
                    for task in queued:
                        if task.id in self._pending_assign:
                            continue
                        agent = await session.get(WorkflowAgent, task.agent_id)
                        if agent is None:
                            continue
                        if not await self._agent_has_capacity(session, agent):
                            continue
                        runtime = self._pick_runtime(runtimes, agent.provider)
                        if runtime is None:
                            continue
                        status = await derive_agent_status(session, agent)
                        sent = await self._state.daemon_hub.send(
                            runtime.id,
                            "task:assign",
                            {
                                "task": dump(TaskOut.from_row(task)),
                                "agent": dump(AgentOut.from_row(agent, status)),
                            },
                        )
                        if sent:
                            self._pending_assign[task.id] = (
                                runtime.id,
                                asyncio.get_running_loop().time(),
                            )
        except Exception:  # noqa: BLE001 - 派发失败不致命，等下一轮
            logger.exception("dispatch round failed")

    async def _agent_has_capacity(self, session: Any, agent: WorkflowAgent) -> bool:
        active = await session.scalar(
            select(func.count())
            .select_from(WorkflowTask)
            .where(
                WorkflowTask.agent_id == agent.id,
                WorkflowTask.status.in_(["dispatched", "running"]),
            )
        )
        # 已下发待 claim-ack 的任务也计入占用，避免超发
        pending_for_agent = 0
        for task_id in self._pending_assign:
            t = await session.get(WorkflowTask, task_id)
            if t is not None and t.agent_id == agent.id:
                pending_for_agent += 1
        return (active or 0) + pending_for_agent < agent.max_concurrent_tasks

    @staticmethod
    def _pick_runtime(runtimes: list[Runtime], provider: str) -> Optional[Runtime]:
        for runtime in runtimes:
            if provider in (runtime.detected_agents or []):
                return runtime
        return None

    # -------------------------- Daemon 上行 -------------------------- #
    async def register_runtime(self, payload: dict) -> str:
        """``daemon:register``：按 name upsert Runtime，广播 ``runtime:online``。"""
        async with self._lock:
            async with self._session() as session:
                name = str(payload.get("name") or "daemon")
                runtime = (
                    await session.execute(select(Runtime).where(Runtime.name == name))
                ).scalar_one_or_none()
                if runtime is None:
                    runtime = Runtime(id=new_id("rt"), name=name)
                    session.add(runtime)
                runtime.status = "online"
                runtime.detected_agents = list(payload.get("detectedAgents") or [])
                runtime.os = str(payload.get("os") or "")
                runtime.daemon_version = str(payload.get("daemonVersion") or "")
                runtime.last_seen_at = utcnow()
                await session.commit()
                await self._publish(
                    "runtime:online", {"runtime": dump(RuntimeOut.from_row(runtime))}
                )
                return runtime.id

    async def heartbeat(self, runtime_id: str, running_task_ids: list[str]) -> None:
        """``daemon:heartbeat``：刷新 last_seen；申明中的任务解除超时观察。"""
        async with self._lock:
            async with self._session() as session:
                runtime = await session.get(Runtime, runtime_id)
                if runtime is None:
                    return
                was_offline = runtime.status != "online"
                runtime.status = "online"
                runtime.last_seen_at = utcnow()
                for task_id in running_task_ids:
                    task = await session.get(WorkflowTask, task_id)
                    if task is not None and task.status in ("dispatched", "running"):
                        task.last_activity_at = utcnow()
                await session.commit()
                if was_offline:
                    await self._publish(
                        "runtime:online",
                        {"runtime": dump(RuntimeOut.from_row(runtime))},
                    )
        self.kick()

    async def claim_ack(self, task_id: str, runtime_id: str) -> None:
        """``task:claim-ack``：queued → dispatched，广播 ``task:dispatched``。"""
        async with self._lock:
            async with self._session() as session:
                task = await session.get(WorkflowTask, task_id)
                if task is None or task.status != "queued":
                    self._pending_assign.pop(task_id, None)
                    return
                task.status = "dispatched"
                task.runtime_id = runtime_id
                task.last_activity_at = utcnow()
                await session.commit()
                self._pending_assign.pop(task_id, None)
                await self._publish(
                    "task:dispatched", {"taskId": task.id, "runtimeId": runtime_id}
                )

    async def progress(
        self,
        task_id: str,
        seq: Optional[int],
        message_type: str,
        content: str,
        tool: Optional[str] = None,
    ) -> None:
        """``task:progress``：落库消息并广播 ``task:message``。

        - 首条 progress 隐含 dispatched → running（记录 startedAt，广播
          ``task:running``）；
        - seq 服务端按任务自增分配：校验 Daemon 传入 seq —— 若不大于当前
          ``seq_version`` 视为重复丢弃（幂等）；落库 seq 恒为
          ``seq_version + 1``，保证严格自增无空洞。
        """
        if message_type not in MESSAGE_TYPES:
            raise ApiError(400, "invalid_request", "invalid message type")
        async with self._lock:
            async with self._session() as session:
                task = await session.get(WorkflowTask, task_id)
                if task is None:
                    raise ApiError(404, "task_not_found")
                if task.status in TERMINAL_STATUSES or task.status == "queued":
                    raise ApiError(409, "invalid_state")
                now = utcnow()
                if task.status == "dispatched":
                    task.status = "running"
                    task.started_at = now
                    await self._publish(
                        "task:running",
                        {"taskId": task.id, "startedAt": self._iso(now)},
                    )
                if seq is not None and seq <= task.seq_version:
                    # Daemon 重发的旧消息：幂等丢弃
                    await session.commit()
                    return
                next_seq = task.seq_version + 1
                if seq is not None and seq != next_seq:
                    logger.warning(
                        "task %s progress seq %s != expected %s; server reassigns",
                        task_id,
                        seq,
                        next_seq,
                    )
                message = TaskMessage(
                    task_id=task.id,
                    seq=next_seq,
                    type=message_type,
                    content=content,
                    tool=tool,
                    created_at=now,
                )
                session.add(message)
                task.seq_version = next_seq
                task.last_activity_at = now
                await session.commit()
                payload: dict[str, Any] = {
                    "taskId": task.id,
                    "seq": next_seq,
                    "type": message_type,
                    "content": content,
                }
                if tool is not None:
                    payload["tool"] = tool
                await self._publish("task:message", payload)

    async def complete(
        self,
        task_id: str,
        result: Optional[dict],
        session_id: Optional[str] = None,
        work_dir: Optional[str] = None,
    ) -> WorkflowTask:
        """``task:complete``：置 completed，合并会话恢复字段入 result 并广播。"""
        async with self._lock:
            async with self._session() as session:
                task = await session.get(WorkflowTask, task_id)
                if task is None:
                    raise ApiError(404, "task_not_found")
                if task.status in TERMINAL_STATUSES or task.status == "queued":
                    raise ApiError(409, "invalid_state")
                now = utcnow()
                merged = dict(result or {})
                if session_id:
                    merged["sessionId"] = session_id
                    task.session_id = session_id
                if work_dir:
                    merged["workDir"] = work_dir
                    task.work_dir = work_dir
                if task.started_at is None:
                    task.started_at = now
                task.status = "completed"
                task.result = merged
                task.completed_at = now
                task.last_activity_at = now
                await session.commit()
                await self._publish(
                    "task:completed",
                    {
                        "taskId": task.id,
                        "result": merged,
                        "seqVersion": task.seq_version,
                    },
                )
                self.kick()
                return task

    async def fail(
        self, task_id: str, error: str, failure_reason: str
    ) -> WorkflowTask:
        """``task:fail``：置 failed 并广播 ``task:failed``。"""
        async with self._lock:
            async with self._session() as session:
                task = await session.get(WorkflowTask, task_id)
                if task is None:
                    raise ApiError(404, "task_not_found")
                if task.status in TERMINAL_STATUSES or task.status == "queued":
                    raise ApiError(409, "invalid_state")
                task = await self._mark_failed(session, task, error, failure_reason)
                await session.commit()
                await self._publish(
                    "task:failed",
                    {
                        "taskId": task.id,
                        "error": task.error,
                        "seqVersion": task.seq_version,
                    },
                )
                self.kick()
                return task

    async def _mark_failed(
        self, session: Any, task: WorkflowTask, error: str, failure_reason: str
    ) -> WorkflowTask:
        now = utcnow()
        task.status = "failed"
        task.error = error
        task.failure_reason = failure_reason
        task.completed_at = now
        task.last_activity_at = now
        self._pending_assign.pop(task.id, None)
        return task

    # -------------------------- 用户态操作 -------------------------- #
    async def cancel(self, task_id: str) -> WorkflowTask:
        """取消任务（契约 3.5）：终态返回 409；已下发则向 Daemon 推 ``task:cancel``。"""
        async with self._lock:
            async with self._session() as session:
                task = await session.get(WorkflowTask, task_id)
                if task is None:
                    raise ApiError(404, "task_not_found")
                if task.status in TERMINAL_STATUSES:
                    raise ApiError(409, "invalid_state")
                was_dispatched = task.status in ("dispatched", "running")
                runtime_id = task.runtime_id
                task.status = "cancelled"
                task.completed_at = utcnow()
                task.last_activity_at = task.completed_at
                await session.commit()
                self._pending_assign.pop(task.id, None)
                if was_dispatched and runtime_id:
                    await self._state.daemon_hub.send(
                        runtime_id, "task:cancel", {"taskId": task.id}
                    )
                await self._publish("task:cancelled", {"taskId": task.id})
                self.kick()
                return task

    # -------------------------- 降级轮询 -------------------------- #
    async def claim_tasks(
        self, limit: int
    ) -> tuple[list[WorkflowTask], dict[str, WorkflowAgent]]:
        """契约 6.3：原子认领至多 limit 个 queued 任务置 dispatched。

        轮询请求本身充当心跳：刷新最近一次注册的 Runtime 的 last_seen。
        """
        async with self._lock:
            async with self._session() as session:
                runtime = (
                    await session.execute(
                        select(Runtime).order_by(Runtime.last_seen_at.desc()).limit(1)
                    )
                ).scalar_one_or_none()
                if runtime is not None:
                    was_offline = runtime.status != "online"
                    runtime.status = "online"
                    runtime.last_seen_at = utcnow()
                    if was_offline:
                        await self._publish(
                            "runtime:online",
                            {"runtime": dump(RuntimeOut.from_row(runtime))},
                        )
                queued = (
                    (
                        await session.execute(
                            select(WorkflowTask)
                            .where(WorkflowTask.status == "queued")
                            .order_by(WorkflowTask.created_at.asc())
                        )
                    )
                    .scalars()
                    .all()
                )
                claimed: list[WorkflowTask] = []
                agents: dict[str, WorkflowAgent] = {}
                for task in queued:
                    if len(claimed) >= limit:
                        break
                    agent = await session.get(WorkflowAgent, task.agent_id)
                    if agent is None:
                        continue
                    if not await self._agent_has_capacity(session, agent):
                        continue
                    task.status = "dispatched"
                    task.runtime_id = runtime.id if runtime else None
                    task.last_activity_at = utcnow()
                    self._pending_assign.pop(task.id, None)
                    claimed.append(task)
                    agents[agent.id] = agent
                await session.commit()
                for task in claimed:
                    await self._publish(
                        "task:dispatched",
                        {"taskId": task.id, "runtimeId": task.runtime_id or ""},
                    )
                return claimed, agents

    # -------------------------- 失联看护 -------------------------- #
    async def _watchdog_loop(self) -> None:
        settings = self._state.settings
        while not self._stopped:
            try:
                await asyncio.sleep(settings.watchdog_interval_seconds)
                await self._watchdog_once()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - 看护自身异常不退出
                logger.exception("watchdog iteration failed")

    async def _watchdog_once(self) -> None:
        """单轮看护：Runtime 心跳超时判 offline；任务停滞超时判 failed。"""
        settings = self._state.settings
        now = utcnow()
        loop_now = asyncio.get_running_loop().time()
        # 超时未 ack 的 assign 释放，允许重新派发
        for task_id, (_, sent_at) in list(self._pending_assign.items()):
            if loop_now - sent_at > settings.assign_ack_timeout_seconds:
                self._pending_assign.pop(task_id, None)
        async with self._lock:
            async with self._session() as session:
                stale_cutoff = now - timedelta(
                    seconds=settings.heartbeat_timeout_seconds
                )
                runtimes = (
                    (
                        await session.execute(
                            select(Runtime).where(
                                Runtime.status == "online",
                                Runtime.last_seen_at < stale_cutoff,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                for runtime in runtimes:
                    runtime.status = "offline"
                task_cutoff = now - timedelta(seconds=settings.task_timeout_seconds)
                stalled = (
                    (
                        await session.execute(
                            select(WorkflowTask).where(
                                WorkflowTask.status.in_(["dispatched", "running"]),
                                WorkflowTask.last_activity_at < task_cutoff,
                            )
                        )
                    )
                    .scalars()
                    .all()
                )
                for task in stalled:
                    await self._mark_failed(
                        session,
                        task,
                        "task timed out: runtime lost or made no progress",
                        "timeout",
                    )
                await session.commit()
                for runtime in runtimes:
                    await self._publish("runtime:offline", {"runtimeId": runtime.id})
                for task in stalled:
                    await self._publish(
                        "task:failed",
                        {
                            "taskId": task.id,
                            "error": task.error,
                            "seqVersion": task.seq_version,
                        },
                    )
        if runtimes or stalled:
            self.kick()

    @staticmethod
    def _iso(dt: Any) -> str:
        from twinspark.orchestrator.schemas import iso

        return iso(dt)
