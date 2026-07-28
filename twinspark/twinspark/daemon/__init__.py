"""TwinSpark 本机 Daemon（契约：cogniflux docs/WORKSPACE_API.md 第 6 章）。

职责：探测本机 Agent CLI → 连接协调后端（WS 优先、降级轮询）→ 认领任务
→ 隔离工作目录拉起 CLI 子进程 → 流式回传进度与终态。

入口：``python -m twinspark.daemon`` / console_script ``twinspark-daemon``。
"""

from twinspark.daemon.config import DaemonSettings
from twinspark.daemon.connection import ServerConnection
from twinspark.daemon.executor import Executor
from twinspark.daemon.main import main, run_daemon
from twinspark.daemon.runtime import (
    ProviderSpec,
    detect_providers,
    detected_agent_ids,
)

__all__ = [
    "DaemonSettings",
    "ServerConnection",
    "Executor",
    "ProviderSpec",
    "detect_providers",
    "detected_agent_ids",
    "main",
    "run_daemon",
]
