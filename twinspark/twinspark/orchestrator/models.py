"""SQLAlchemy models for the orchestrator (SQLite via aiosqlite).

四张表：``workflow_agent`` / ``workflow_task`` / ``task_message`` / ``runtime``。
字段对标 docs/WORKSPACE_API.md 第 4 章核心数据类型（Python 侧 snake_case，
API 序列化层输出 camelCase，见 :mod:`twinspark.orchestrator.schemas`）。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import JSON, Integer, String, Text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import StaticPool

# 契约 1.3 任务状态机
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
ACTIVE_STATUSES = frozenset({"queued", "dispatched", "running"})
ALL_STATUSES = TERMINAL_STATUSES | ACTIVE_STATUSES

# 契约 4：TaskMessage.type
MESSAGE_TYPES = frozenset({"log", "tool_call", "tool_result", "error"})


def utcnow() -> datetime:
    """Naive UTC now（SQLite 存储无时区 datetime，序列化时补 ``Z``）。"""
    return datetime.now(timezone.utc).replace(tzinfo=None)


class Base(DeclarativeBase):
    """Declarative base for orchestrator tables."""


class WorkflowAgent(Base):
    """编码 Agent 配置（契约 Agent）。``status`` 为派生字段，不落库。"""

    __tablename__ = "workflow_agent"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256))
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    description: Mapped[str] = mapped_column(Text, default="")
    instructions: Mapped[str] = mapped_column(Text)
    provider: Mapped[str] = mapped_column(String(64))
    max_concurrent_tasks: Mapped[int] = mapped_column(Integer, default=1)
    custom_env: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class WorkflowTask(Base):
    """任务（契约 Task）。

    ``session_id`` / ``work_dir`` 为 CLI 会话恢复字段（task:complete 上报，
    同时合并入 ``result``）；``last_activity_at`` 供失联看护（契约 6.4）使用。
    """

    __tablename__ = "workflow_task"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    agent_id: Mapped[str] = mapped_column(String(64), index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    prompt: Mapped[str] = mapped_column(Text)
    context_source: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    context_session_id: Mapped[Optional[str]] = mapped_column(
        String(128), nullable=True
    )
    result: Mapped[Optional[dict[str, Any]]] = mapped_column(JSON, nullable=True)
    error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    failure_reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    seq_version: Mapped[int] = mapped_column(Integer, default=0)
    runtime_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    # CLI 会话恢复字段
    session_id: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    work_dir: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow, index=True)
    started_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(nullable=True)
    last_activity_at: Mapped[datetime] = mapped_column(default=utcnow)


class TaskMessage(Base):
    """任务执行过程消息（契约 TaskMessage）。``seq`` 任务内严格自增从 1。"""

    __tablename__ = "task_message"

    task_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    seq: Mapped[int] = mapped_column(Integer, primary_key=True)
    type: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    tool: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


class Runtime(Base):
    """Daemon 注册的运行环境（契约 Runtime）。"""

    __tablename__ = "runtime"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), unique=True, index=True)
    status: Mapped[str] = mapped_column(String(16), default="online")
    detected_agents: Mapped[list[str]] = mapped_column(JSON, default=list)
    last_seen_at: Mapped[datetime] = mapped_column(default=utcnow)
    os: Mapped[str] = mapped_column(String(128), default="")
    daemon_version: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(default=utcnow)


def create_engine_and_sessionmaker(
    db_path: Path | str,
) -> tuple[AsyncEngine, async_sessionmaker[AsyncSession]]:
    """Create the async SQLite engine and session factory.

    ``:memory:`` 使用 StaticPool 共享同一连接（测试友好）；文件路径则自动
    创建父目录。
    """
    if str(db_path) == ":memory:":
        engine = create_async_engine(
            "sqlite+aiosqlite://",
            poolclass=StaticPool,
            connect_args={"check_same_thread": False},
        )
    else:
        path = Path(db_path).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    factory = async_sessionmaker(engine, expire_on_commit=False, class_=AsyncSession)
    return engine, factory


async def init_db(engine: AsyncEngine) -> None:
    """启动时自动建表（幂等）。"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
