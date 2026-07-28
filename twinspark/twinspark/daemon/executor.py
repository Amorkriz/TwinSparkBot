"""任务执行器：拉起 provider CLI 子进程并流式回传进度（契约 6.1）。

流程：``task:assign`` → 回 ``task:claim-ack`` → 隔离工作目录拉起子进程
（注入 ``agent.customEnv``）→ stdout/stderr 逐行 ``task:progress``（seq 本地
按任务自增从 1；stdout → ``log``、stderr → ``error``）→ 退出码 0 →
``task:complete``（result 含 exitCode / summary / workDir，解析到则带
sessionId），非 0 → ``task:fail``（``failureReason: "process_exit"``）。

超时（可配，默认 25min）：SIGTERM → 宽限 → SIGKILL，``failureReason:
"timeout"``；``task:cancel``：杀进程、不回执（契约 6.2 服务端已置
cancelled）；Daemon 退出：对运行中任务发 ``failureReason:
"daemon_shutdown"``。
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import signal
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.runtime import ProviderSpec, parse_session_id
from twinspark.daemon.workdir import TaskWorkspace, create_workspace

logger = logging.getLogger(__name__)

_TAIL_LIMIT = 8192  # stdout/stderr 尾部保留字节（解析 sessionId / 错误摘要）


class Emitter(Protocol):
    """上行回传接口（由 connection 层实现：WS 或降级 REST）。"""

    async def claim_ack(self, task_id: str) -> None: ...

    async def progress(
        self, task_id: str, seq: int, type_: str, content: str,
        tool: Optional[str] = None,
    ) -> None: ...

    async def complete(
        self, task_id: str, result: dict[str, Any],
        session_id: Optional[str] = None, work_dir: Optional[str] = None,
    ) -> None: ...

    async def fail(
        self, task_id: str, error: str, failure_reason: str
    ) -> None: ...


@dataclass
class RunningTask:
    """单个执行中任务的运行时句柄。"""

    task_id: str
    workspace: TaskWorkspace
    process: Optional[asyncio.subprocess.Process] = None
    runner: Optional[asyncio.Task] = None
    seq: int = 0
    seq_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    cancelled: bool = False
    stdout_tail: str = ""
    stderr_tail: str = ""
    last_log_line: str = ""


class Executor:
    """并发受限的任务执行器（默认并发 2，可配）。"""

    def __init__(
        self,
        settings: DaemonSettings,
        specs: dict[str, ProviderSpec],
        emitter: Emitter,
    ) -> None:
        self._settings = settings
        self._specs = specs
        self._emitter = emitter
        self._running: dict[str, RunningTask] = {}

    # ------------------------------ 查询 ------------------------------ #
    @property
    def running_task_ids(self) -> list[str]:
        """心跳 ``runningTaskIds``。"""
        return list(self._running)

    def has_capacity(self) -> bool:
        return len(self._running) < self._settings.max_concurrent_tasks

    def free_slots(self) -> int:
        return max(
            0, self._settings.max_concurrent_tasks - len(self._running)
        )

    # ------------------------------ 入口 ------------------------------ #
    async def handle_assign(
        self, task: dict[str, Any], agent: dict[str, Any], ack: bool = True
    ) -> bool:
        """处理下发任务。``ack=True``（WS 路径）时先回 claim-ack。

        返回是否接受执行。无空闲槽位时不 ack（服务端 assign 超时后重派）。
        """
        task_id = str(task.get("id") or "")
        if not task_id or task_id in self._running:
            return False
        if not self.has_capacity():
            logger.info("no capacity; skip assign for %s", task_id)
            return False
        if ack:
            await self._emitter.claim_ack(task_id)
        # 会话恢复字段：context.sessionId（chat 续接）或上次 result 的
        # sessionId/workDir（契约 6.1 task:complete 合并语义）
        result = task.get("result") or {}
        context = task.get("context") or {}
        session_id = (
            task.get("sessionId")
            or result.get("sessionId")
            or context.get("sessionId")
        )
        reuse_work_dir = task.get("workDir") or result.get("workDir")
        workspace = create_workspace(
            self._settings.workdir_root, task_id, reuse_work_dir
        )
        running = RunningTask(task_id=task_id, workspace=workspace)
        self._running[task_id] = running
        running.runner = asyncio.create_task(
            self._run_task(running, task, agent, session_id)
        )
        return True

    async def cancel(self, task_id: str) -> None:
        """``task:cancel``：终止子进程；无需回执（服务端已置 cancelled）。"""
        running = self._running.get(task_id)
        if running is None:
            return
        running.cancelled = True
        await self._terminate(running)

    async def shutdown(self) -> None:
        """优雅退出：杀掉运行中任务并回 ``failureReason: "daemon_shutdown"``。"""
        for task_id in list(self._running):
            running = self._running.get(task_id)
            if running is None:
                continue
            running.cancelled = True  # 阻止 runner 再发终态
            await self._terminate(running)
            with contextlib.suppress(Exception):
                await self._emitter.fail(
                    task_id, "daemon shutting down", "daemon_shutdown"
                )
            running.workspace.write_meta(status="failed")
            if running.runner is not None:
                running.runner.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await running.runner
            self._running.pop(task_id, None)

    # ------------------------------ 执行 ------------------------------ #
    async def _run_task(
        self,
        running: RunningTask,
        task: dict[str, Any],
        agent: dict[str, Any],
        session_id: Optional[str],
    ) -> None:
        task_id = running.task_id
        try:
            spec = self._specs.get(str(agent.get("provider") or ""))
            if spec is None or not spec.available:
                await self._finish_fail(
                    running,
                    f"provider {agent.get('provider')!r} unavailable on this "
                    "runtime",
                    "spawn_error",
                )
                return
            argv, stdin_payload = spec.build_command(
                prompt=str(task.get("prompt") or ""),
                instructions=str(agent.get("instructions") or ""),
                session_id=session_id,
            )
            env = dict(os.environ)
            env.update(agent.get("customEnv") or {})
            try:
                process = await asyncio.create_subprocess_exec(
                    *argv,
                    cwd=str(running.workspace.workdir),
                    env=env,
                    stdin=asyncio.subprocess.PIPE if stdin_payload else None,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    start_new_session=True,  # 独立进程组：终止时可连带孙进程
                )
            except OSError as exc:
                await self._finish_fail(
                    running, f"failed to spawn {argv[0]}: {exc}", "spawn_error"
                )
                return
            running.process = process
            running.workspace.write_meta(
                status="running", provider=spec.provider, argv=argv
            )
            if stdin_payload and process.stdin is not None:
                process.stdin.write(stdin_payload.encode())
                await process.stdin.drain()
                process.stdin.close()

            readers = [
                asyncio.create_task(
                    self._stream(running, process.stdout, "log")
                ),
                asyncio.create_task(
                    self._stream(running, process.stderr, "error")
                ),
            ]
            try:
                await asyncio.wait_for(
                    process.wait(), self._settings.task_timeout_seconds
                )
            except asyncio.TimeoutError:
                await self._terminate(running)
                await asyncio.gather(*readers, return_exceptions=True)
                if not running.cancelled:
                    await self._finish_fail(
                        running,
                        "task timed out after "
                        f"{self._settings.task_timeout_seconds:.0f}s",
                        "timeout",
                    )
                return
            await asyncio.gather(*readers, return_exceptions=True)
            if running.cancelled:
                # 服务端已置 cancelled，不发终态（契约 6.2）
                running.workspace.write_meta(status="cancelled")
                return
            exit_code = process.returncode or 0
            if exit_code == 0:
                parsed_session = (
                    parse_session_id(running.stdout_tail)
                    if spec.output == "json"
                    else None
                )
                work_dir = str(running.workspace.workdir)
                result = {
                    "exitCode": 0,
                    "summary": running.last_log_line[:500],
                    "workDir": work_dir,
                }
                await self._emitter.complete(
                    task_id, result,
                    session_id=parsed_session or session_id,
                    work_dir=work_dir,
                )
                running.workspace.write_meta(
                    status="completed",
                    completedAt=time.time(),
                    sessionId=parsed_session or session_id,
                    workDir=work_dir,
                )
            else:
                tail = running.stderr_tail.strip()[-500:]
                await self._finish_fail(
                    running,
                    f"process exited with code {exit_code}"
                    + (f": {tail}" if tail else ""),
                    "process_exit",
                )
        except Exception:  # noqa: BLE001 - 执行器兜底，不让异常静默丢任务
            logger.exception("task %s runner crashed", task_id)
            with contextlib.suppress(Exception):
                await self._finish_fail(
                    running, "daemon internal error while running task",
                    "spawn_error",
                )
        finally:
            self._running.pop(task_id, None)

    async def _stream(
        self,
        running: RunningTask,
        reader: Optional[asyncio.StreamReader],
        message_type: str,
    ) -> None:
        """逐行读取子进程输出并回传 ``task:progress``（seq 本地自增）。"""
        if reader is None:
            return
        while True:
            try:
                line_bytes = await reader.readline()
            except (asyncio.LimitOverrunError, ValueError):
                # 超长行：按块读丢弃到行尾，回传截断标记
                line_bytes = b"...<line too long, truncated>...\n"
                with contextlib.suppress(Exception):
                    await reader.read(64 * 1024)
            if not line_bytes:
                return
            line = line_bytes.decode("utf-8", errors="replace").rstrip("\n")
            if message_type == "log":
                running.stdout_tail = (running.stdout_tail + line)[-_TAIL_LIMIT:]
                if line.strip():
                    running.last_log_line = line.strip()
            else:
                running.stderr_tail = (
                    running.stderr_tail + line + "\n"
                )[-_TAIL_LIMIT:]
            if not line.strip():
                continue
            async with running.seq_lock:
                running.seq += 1
                seq = running.seq
            message = {"seq": seq, "type": message_type, "content": line}
            running.workspace.append_message(message)
            with contextlib.suppress(Exception):  # 回传失败不终止执行
                await self._emitter.progress(
                    running.task_id, seq, message_type, line
                )

    async def _terminate(self, running: RunningTask) -> None:
        """SIGTERM → 宽限（可配）→ SIGKILL；按进程组发信号，连带孙进程
        （如 shell 拉起的子命令，否则孙进程占住管道导致 reader 悬挂）。"""
        process = running.process
        if process is None or process.returncode is not None:
            return
        self._signal_group(process, signal.SIGTERM)
        try:
            await asyncio.wait_for(
                process.wait(), self._settings.term_grace_seconds
            )
        except asyncio.TimeoutError:
            self._signal_group(process, signal.SIGKILL)
            with contextlib.suppress(Exception):
                await process.wait()

    @staticmethod
    def _signal_group(
        process: asyncio.subprocess.Process, sig: signal.Signals
    ) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(os.getpgid(process.pid), sig)
            return
        with contextlib.suppress(ProcessLookupError):  # 进程组不可用时退回单发
            process.send_signal(sig)

    async def _finish_fail(
        self, running: RunningTask, error: str, failure_reason: str
    ) -> None:
        with contextlib.suppress(Exception):
            await self._emitter.fail(running.task_id, error, failure_reason)
        running.workspace.write_meta(
            status="failed",
            completedAt=time.time(),
            error=error,
            failureReason=failure_reason,
        )
