"""Daemon CLI 入口。

启动顺序：load config → detect CLI → connect/register →（心跳 + 认领循环
由 connection 承担）+ GC 协程；SIGINT/SIGTERM 优雅退出——对运行中任务发
``task:fail``（``failureReason: "daemon_shutdown"``）后断开。

运行方式：``python -m twinspark.daemon`` 或 console_script
``twinspark-daemon``。
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import signal
from typing import Optional

from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.connection import ServerConnection
from twinspark.daemon.executor import Executor
from twinspark.daemon.runtime import detect_providers, detected_agent_ids
from twinspark.daemon.workdir import gc_once

logger = logging.getLogger(__name__)


async def _gc_loop(settings: DaemonSettings) -> None:
    while True:
        await asyncio.sleep(settings.gc_interval_seconds)
        removed = await asyncio.to_thread(
            gc_once,
            settings.workdir_root,
            settings.gc_completed_ttl_seconds,
            settings.gc_orphan_ttl_seconds,
        )
        if removed:
            logger.info("workdir gc removed: %s", ", ".join(removed))


async def run_daemon(settings: Optional[DaemonSettings] = None) -> None:
    """Daemon 主协程（测试可注入 settings）。"""
    settings = settings or DaemonSettings()
    if not settings.daemon_token.startswith("mdtt_"):
        raise SystemExit(
            "DAEMON_TOKEN must be set and start with 'mdtt_' (contract 1.2)"
        )
    specs = detect_providers(settings.extra_providers)
    available = detected_agent_ids(specs)
    logger.info(
        "detected providers: %s (unavailable: %s)",
        ", ".join(available) or "<none>",
        ", ".join(p for p in specs if p not in available) or "<none>",
    )

    connection = ServerConnection(settings, specs)
    executor = Executor(settings, specs, connection)
    connection.executor = executor

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    tasks = [
        asyncio.create_task(connection.run(), name="daemon-connection"),
        asyncio.create_task(_gc_loop(settings), name="daemon-gc"),
    ]
    try:
        await stop_event.wait()
    finally:
        logger.info("shutting down daemon ...")
        # 先对运行中任务回 daemon_shutdown（此时连接仍可用）
        await executor.shutdown()
        await connection.stop()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        logger.info("daemon stopped")


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="twinspark-daemon",
        description="TwinSpark 本机 Daemon：连接协调后端并执行 Agent CLI 任务",
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true", help="debug 日志"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    asyncio.run(run_daemon())


if __name__ == "__main__":
    main()
