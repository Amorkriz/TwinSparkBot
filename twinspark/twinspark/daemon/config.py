"""Daemon 配置（pydantic-settings，与 twinspark/config.py 风格一致）。

环境变量（亦可经 .env 注入）：
- ``SERVER_URL``：协调后端地址（如 ``https://cogniflux.me`` 或
  ``http://127.0.0.1:8000``）
- ``DAEMON_TOKEN``：``mdtt_`` 前缀静态 token（契约 1.2）
- ``DAEMON_NAME``：Runtime 名称，默认主机名
- ``WORKDIR_ROOT``：任务工作目录根，默认 ``~/twinspark_workspaces``
- ``DAEMON_EXTRA_PROVIDERS``：JSON 对象 ``{provider: 可执行路径}``，注册
  泛型 provider（prompt 作最后一个 argv），用于测试/自定义 CLI
"""

from __future__ import annotations

import socket
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class DaemonSettings(BaseSettings):
    """本机 Daemon 配置；全部阈值可注入（测试用短阈值）。"""

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore",
        populate_by_name=True,
    )

    server_url: str = Field("http://127.0.0.1:8000", alias="SERVER_URL")
    daemon_token: str = Field("", alias="DAEMON_TOKEN")
    daemon_name: str = Field(
        default_factory=socket.gethostname, alias="DAEMON_NAME"
    )
    workdir_root: str = Field(
        str(Path.home() / "twinspark_workspaces"), alias="WORKDIR_ROOT"
    )
    extra_providers: dict[str, str] = Field(
        default_factory=dict, alias="DAEMON_EXTRA_PROVIDERS"
    )

    # 心跳 / 轮询 / 重连（契约 6.1 心跳每 15s；6.3 轮询 3s）
    heartbeat_interval_seconds: float = Field(
        15.0, alias="DAEMON_HEARTBEAT_INTERVAL"
    )
    poll_interval_seconds: float = Field(3.0, alias="DAEMON_POLL_INTERVAL")
    reconnect_base_seconds: float = Field(1.0, alias="DAEMON_RECONNECT_BASE")
    reconnect_max_seconds: float = Field(60.0, alias="DAEMON_RECONNECT_MAX")

    # 执行（默认 25min 超时；SIGTERM 后宽限再 SIGKILL）
    task_timeout_seconds: float = Field(1500.0, alias="DAEMON_TASK_TIMEOUT")
    term_grace_seconds: float = Field(10.0, alias="DAEMON_TERM_GRACE")
    max_concurrent_tasks: int = Field(2, alias="DAEMON_MAX_CONCURRENT")

    # 工作目录 GC（completed 超 24h 全删；无 meta 孤儿超 72h 删）
    gc_interval_seconds: float = Field(3600.0, alias="DAEMON_GC_INTERVAL")
    gc_completed_ttl_seconds: float = Field(
        24 * 3600.0, alias="DAEMON_GC_COMPLETED_TTL"
    )
    gc_orphan_ttl_seconds: float = Field(
        72 * 3600.0, alias="DAEMON_GC_ORPHAN_TTL"
    )

    daemon_version: str = "0.1.0"

    @property
    def ws_url(self) -> str:
        """``SERVER_URL`` → Daemon WS 端点（http→ws / https→wss）。"""
        base = self.server_url.rstrip("/")
        if base.startswith("https://"):
            base = "wss://" + base[len("https://"):]
        elif base.startswith("http://"):
            base = "ws://" + base[len("http://"):]
        return base + "/api/v1/daemon/ws"

    @property
    def api_base(self) -> str:
        """REST 基地址（降级轮询用）。"""
        return self.server_url.rstrip("/") + "/api"
