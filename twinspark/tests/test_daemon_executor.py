"""Daemon executor：成功 / 失败 / 超时 / 取消四路径与 seq 单调测试。

用假 shell 脚本（echo / exit 1 / sleep）代替真实 Agent CLI；FakeEmitter
收集上行事件断言契约行为。
"""

from __future__ import annotations

import asyncio
import json
import stat
from pathlib import Path
from typing import Any, Optional

from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.executor import Executor
from twinspark.daemon.runtime import ProviderSpec


class FakeEmitter:
    """收集 executor 上行事件。"""

    def __init__(self) -> None:
        self.claim_acks: list[str] = []
        self.progresses: list[dict[str, Any]] = []
        self.completes: list[dict[str, Any]] = []
        self.fails: list[dict[str, Any]] = []

    async def claim_ack(self, task_id: str) -> None:
        self.claim_acks.append(task_id)

    async def progress(
        self, task_id: str, seq: int, type_: str, content: str,
        tool: Optional[str] = None,
    ) -> None:
        self.progresses.append(
            {"taskId": task_id, "seq": seq, "type": type_, "content": content}
        )

    async def complete(
        self, task_id: str, result: dict[str, Any],
        session_id: Optional[str] = None, work_dir: Optional[str] = None,
    ) -> None:
        self.completes.append(
            {"taskId": task_id, "result": result,
             "sessionId": session_id, "workDir": work_dir}
        )

    async def fail(self, task_id: str, error: str, failure_reason: str) -> None:
        self.fails.append(
            {"taskId": task_id, "error": error, "failureReason": failure_reason}
        )


def _script(tmp_path: Path, name: str, body: str) -> str:
    path = tmp_path / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return str(path)


def _settings(tmp_path: Path, **overrides: Any) -> DaemonSettings:
    defaults: dict[str, Any] = dict(
        daemon_token="mdtt_test",
        workdir_root=str(tmp_path / "workspaces"),
        task_timeout_seconds=5.0,
        term_grace_seconds=0.5,
        max_concurrent_tasks=2,
    )
    defaults.update(overrides)
    return DaemonSettings(**defaults)


def _spec(executable: str, provider: str = "fake") -> ProviderSpec:
    return ProviderSpec(
        provider=provider, executable=executable,
        prompt_via="argv", output="text", available=True,
    )


async def _wait_done(executor: Executor, task_id: str, timeout: float = 10.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while task_id in executor.running_task_ids:
        if asyncio.get_running_loop().time() > deadline:
            raise TimeoutError(f"task {task_id} still running")
        await asyncio.sleep(0.02)


TASK = {"id": "t-1", "prompt": "hello"}
AGENT = {"provider": "fake", "instructions": ""}


# ------------------------------ 成功路径 ------------------------------ #
async def test_success_path_complete_and_seq(tmp_path: Path) -> None:
    exe = _script(
        tmp_path, "ok.sh",
        'echo line-1\necho line-2\necho warn >&2\necho line-3\nexit 0',
    )
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    assert await executor.handle_assign(dict(TASK), dict(AGENT)) is True
    assert emitter.claim_acks == ["t-1"]  # WS 路径先 claim-ack
    await _wait_done(executor, "t-1")

    assert len(emitter.completes) == 1 and not emitter.fails
    done = emitter.completes[0]
    assert done["result"]["exitCode"] == 0
    assert done["result"]["summary"] == "line-3"
    assert done["workDir"] and "t-1" in done["workDir"]
    # seq 从 1 起、严格单调、无重复（stdout+stderr 合流分配）
    seqs = [m["seq"] for m in emitter.progresses]
    assert sorted(seqs) == list(range(1, len(seqs) + 1))
    types = {m["content"]: m["type"] for m in emitter.progresses}
    assert types["line-1"] == "log" and types["warn"] == "error"
    # 本地留痕 messages.jsonl 与回传一致
    messages_file = (
        Path(tmp_path / "workspaces") / "t-1" / "logs" / "messages.jsonl"
    )
    logged = [json.loads(l) for l in messages_file.read_text().splitlines()]
    assert sorted(m["seq"] for m in logged) == sorted(seqs)


async def test_no_ack_when_polled(tmp_path: Path) -> None:
    exe = _script(tmp_path, "ok.sh", "exit 0")
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT), ack=False)
    await _wait_done(executor, "t-1")
    assert emitter.claim_acks == []  # 轮询认领已 dispatched，不再 ack


async def test_custom_env_injected(tmp_path: Path) -> None:
    exe = _script(tmp_path, "env.sh", 'echo "VAL=$MY_CUSTOM_VAR"')
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    agent = {"provider": "fake", "customEnv": {"MY_CUSTOM_VAR": "sparks"}}
    await executor.handle_assign(dict(TASK), agent)
    await _wait_done(executor, "t-1")
    assert any("VAL=sparks" in m["content"] for m in emitter.progresses)


# ------------------------------ 失败路径 ------------------------------ #
async def test_failure_path_nonzero_exit(tmp_path: Path) -> None:
    exe = _script(tmp_path, "bad.sh", 'echo boom >&2\nexit 1')
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT))
    await _wait_done(executor, "t-1")
    assert not emitter.completes and len(emitter.fails) == 1
    failure = emitter.fails[0]
    assert failure["failureReason"] == "process_exit"
    assert "code 1" in failure["error"] and "boom" in failure["error"]


async def test_provider_unavailable_fails_spawn_error(tmp_path: Path) -> None:
    emitter = FakeEmitter()
    spec = ProviderSpec(provider="fake", executable="ghost", available=False)
    executor = Executor(_settings(tmp_path), {"fake": spec}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT))
    await _wait_done(executor, "t-1")
    assert emitter.fails and emitter.fails[0]["failureReason"] == "spawn_error"


# ------------------------------ 超时路径 ------------------------------ #
async def test_timeout_path(tmp_path: Path) -> None:
    exe = _script(tmp_path, "slow.sh", "sleep 30")
    emitter = FakeEmitter()
    settings = _settings(tmp_path, task_timeout_seconds=0.5)
    executor = Executor(settings, {"fake": _spec(exe)}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT))
    await _wait_done(executor, "t-1")
    assert not emitter.completes and len(emitter.fails) == 1
    assert emitter.fails[0]["failureReason"] == "timeout"


# ------------------------------ 取消路径 ------------------------------ #
async def test_cancel_path_no_terminal_event(tmp_path: Path) -> None:
    exe = _script(tmp_path, "slow.sh", "sleep 30")
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT))
    await asyncio.sleep(0.2)  # 等子进程真正拉起
    await executor.cancel("t-1")
    await _wait_done(executor, "t-1")
    # 契约 6.2：cancel 后服务端已置 cancelled，Daemon 不回终态
    assert not emitter.completes and not emitter.fails
    meta = json.loads(
        (Path(tmp_path / "workspaces") / "t-1" / ".twinspark_meta.json")
        .read_text()
    )
    assert meta["status"] == "cancelled"


async def test_shutdown_emits_daemon_shutdown(tmp_path: Path) -> None:
    exe = _script(tmp_path, "slow.sh", "sleep 30")
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    await executor.handle_assign(dict(TASK), dict(AGENT))
    await asyncio.sleep(0.2)
    await executor.shutdown()
    assert executor.running_task_ids == []
    assert len(emitter.fails) == 1
    assert emitter.fails[0]["failureReason"] == "daemon_shutdown"


# ------------------------------ 容量控制 ------------------------------ #
async def test_capacity_limit_rejects_assign(tmp_path: Path) -> None:
    exe = _script(tmp_path, "slow.sh", "sleep 30")
    emitter = FakeEmitter()
    settings = _settings(tmp_path, max_concurrent_tasks=1)
    executor = Executor(settings, {"fake": _spec(exe)}, emitter)
    assert await executor.handle_assign(
        {"id": "t-a", "prompt": "x"}, dict(AGENT)
    )
    accepted = await executor.handle_assign(
        {"id": "t-b", "prompt": "x"}, dict(AGENT)
    )
    assert accepted is False  # 无空闲槽位不接受、不 ack
    assert emitter.claim_acks == ["t-a"]
    assert executor.free_slots() == 0
    await executor.shutdown()


async def test_duplicate_assign_rejected(tmp_path: Path) -> None:
    exe = _script(tmp_path, "slow.sh", "sleep 30")
    emitter = FakeEmitter()
    executor = Executor(_settings(tmp_path), {"fake": _spec(exe)}, emitter)
    assert await executor.handle_assign(dict(TASK), dict(AGENT))
    assert await executor.handle_assign(dict(TASK), dict(AGENT)) is False
    await executor.shutdown()
