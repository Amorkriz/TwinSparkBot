"""Orchestrator configuration (env-driven, pydantic-settings).

与 :mod:`twinspark.config` 同风格，但独立成类：orchestrator 不依赖
``DASHSCOPE_API_KEY``，可在无 LLM 配置的环境（如单元测试）独立构建。

环境变量：
- ``WORKSPACE_PASSWORD``    站点私有口令（用户态登录）。
- ``WORKSPACE_JWT_SECRET``  JWT 签名密钥；缺省时启动生成临时随机密钥。
- ``DAEMON_TOKEN``          Daemon 静态 token（必须以 ``mdtt_`` 为前缀）。
- ``ORCHESTRATOR_DB_PATH``  SQLite 数据库文件路径（默认 ``~/.twinspark/orchestrator.db``）。
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_ORCHESTRATOR_DB_PATH = "~/.twinspark/orchestrator.db"


class OrchestratorSettings(BaseSettings):
    """Runtime configuration for the orchestrator module.

    调度/看护阈值均可注入（测试中传入更短的值以验证超时行为）。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
        protected_namespaces=(),
    )

    workspace_password: str = Field("", alias="WORKSPACE_PASSWORD")
    jwt_secret: str = Field("", alias="WORKSPACE_JWT_SECRET")
    daemon_token: str = Field("", alias="DAEMON_TOKEN")
    db_path: Path = Field(
        Path(DEFAULT_ORCHESTRATOR_DB_PATH), alias="ORCHESTRATOR_DB_PATH"
    )

    # 会话与限流（契约 2.1：Cookie 90 天；同 IP 每分钟最多 5 次登录尝试）
    session_max_age_seconds: int = 7776000
    login_rate_limit: int = 5
    login_rate_window_seconds: float = 60.0
    cookie_secure: bool = True

    # 调度与失联看护阈值（契约 6.4：心跳 45s 判 offline；任务 30min 判 timeout）
    heartbeat_timeout_seconds: float = 45.0
    task_timeout_seconds: float = 1800.0
    watchdog_interval_seconds: float = 5.0
    assign_ack_timeout_seconds: float = 15.0

    @field_validator("db_path", mode="before")
    @classmethod
    def _expand_db_path(cls, value: object) -> Path:
        """Expand ``~`` and environment variables; keep ``:memory:`` as-is."""
        raw = str(value)
        if raw == ":memory:":
            return Path(raw)
        return Path(os.path.expandvars(raw)).expanduser()
