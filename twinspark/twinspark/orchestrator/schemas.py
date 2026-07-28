"""Pydantic schemas for the orchestrator API (camelCase serialization).

契约 1.5：所有请求/响应 JSON 字段统一 camelCase；时间为 ISO 8601（UTC）。
Python 侧 snake_case，序列化经 ``alias_generator=to_camel`` 输出 camelCase。
"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field
from pydantic.alias_generators import to_camel

from twinspark.orchestrator.models import (
    Runtime,
    TaskMessage,
    WorkflowAgent,
    WorkflowTask,
)


def iso(dt: datetime) -> str:
    """Naive-UTC datetime → ISO 8601 毫秒精度字符串（如 ``2026-07-28T08:30:00.000Z``）。"""
    return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"


def new_id(prefix: str) -> str:
    """服务端生成的不透明 ID（契约 1.5）。"""
    return f"{prefix}_{uuid.uuid4().hex}"


class ApiModel(BaseModel):
    """Base model: camelCase alias 序列化 + 字段名/别名双向兼容。"""

    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)


def dump(model: ApiModel) -> dict[str, Any]:
    """序列化为契约形态：camelCase 且省略值为 None 的可选字段。"""
    return model.model_dump(by_alias=True, exclude_none=True)


# --------------------------------------------------------------------------- #
# 输出模型（契约第 4 章）                                                        #
# --------------------------------------------------------------------------- #
class TaskOut(ApiModel):
    """契约 Task。"""

    id: str
    agent_id: str
    status: str
    prompt: str
    context: dict[str, Any]
    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    seq_version: int
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None

    @classmethod
    def from_row(cls, t: WorkflowTask) -> "TaskOut":
        context: dict[str, Any] = {}
        if t.context_source is not None:
            context["source"] = t.context_source
        if t.context_session_id is not None:
            context["sessionId"] = t.context_session_id
        return cls(
            id=t.id,
            agent_id=t.agent_id,
            status=t.status,
            prompt=t.prompt,
            context=context,
            result=t.result,
            error=t.error,
            seq_version=t.seq_version,
            created_at=iso(t.created_at),
            started_at=iso(t.started_at) if t.started_at else None,
            completed_at=iso(t.completed_at) if t.completed_at else None,
        )


class TaskMessageOut(ApiModel):
    """契约 TaskMessage。"""

    task_id: str
    seq: int
    type: str
    content: str
    tool: Optional[str] = None
    created_at: str

    @classmethod
    def from_row(cls, m: TaskMessage) -> "TaskMessageOut":
        return cls(
            task_id=m.task_id,
            seq=m.seq,
            type=m.type,
            content=m.content,
            tool=m.tool,
            created_at=iso(m.created_at),
        )


class AgentOut(ApiModel):
    """契约 Agent。``status`` 为派生值，由调用方计算后传入。"""

    id: str
    name: str
    slug: str
    description: str
    instructions: str
    provider: str
    status: str
    max_concurrent_tasks: int
    custom_env: Optional[dict[str, str]] = None
    created_at: str

    @classmethod
    def from_row(cls, a: WorkflowAgent, status: str) -> "AgentOut":
        return cls(
            id=a.id,
            name=a.name,
            slug=a.slug,
            description=a.description,
            instructions=a.instructions,
            provider=a.provider,
            status=status,
            max_concurrent_tasks=a.max_concurrent_tasks,
            custom_env=a.custom_env,
            created_at=iso(a.created_at),
        )


class RuntimeOut(ApiModel):
    """契约 Runtime。"""

    id: str
    name: str
    status: str
    detected_agents: list[str]
    last_seen_at: str
    metadata: dict[str, str]

    @classmethod
    def from_row(cls, r: Runtime) -> "RuntimeOut":
        return cls(
            id=r.id,
            name=r.name,
            status=r.status,
            detected_agents=list(r.detected_agents or []),
            last_seen_at=iso(r.last_seen_at),
            metadata={"os": r.os, "daemonVersion": r.daemon_version},
        )


# --------------------------------------------------------------------------- #
# 输入模型（契约第 2、3、6 章请求体）                                             #
# --------------------------------------------------------------------------- #
class LoginIn(ApiModel):
    """契约 2.1 登录请求体。"""

    password: str


class TaskContextIn(ApiModel):
    """契约 3.1 ``context``。"""

    source: Optional[Literal["direct", "chat"]] = None
    session_id: Optional[str] = None


class TaskCreateIn(ApiModel):
    """契约 3.1 创建任务请求体。"""

    agent_id: str
    prompt: str
    context: Optional[TaskContextIn] = None


class AgentCreateIn(ApiModel):
    """契约 3.7 创建 Agent 请求体。"""

    name: str
    slug: str
    description: str = ""
    instructions: str
    provider: str
    max_concurrent_tasks: int = Field(1, ge=1)
    custom_env: Optional[dict[str, str]] = None


class AgentPatchIn(ApiModel):
    """契约 3.8 更新 Agent 请求体（全部可选）。"""

    name: Optional[str] = None
    slug: Optional[str] = None
    description: Optional[str] = None
    instructions: Optional[str] = None
    provider: Optional[str] = None
    max_concurrent_tasks: Optional[int] = Field(None, ge=1)
    custom_env: Optional[dict[str, str]] = None


class DaemonProgressIn(ApiModel):
    """契约 6.3 轮询回传进度请求体（同 ``task:progress`` payload 去 taskId）。"""

    seq: int = Field(ge=1)
    type: Literal["log", "tool_call", "tool_result", "error"]
    content: str
    tool: Optional[str] = None


class DaemonCompleteIn(ApiModel):
    """契约 6.3 轮询完成请求体（同 ``task:complete`` payload 去 taskId）。"""

    result: dict[str, Any] = Field(default_factory=dict)
    session_id: Optional[str] = None
    work_dir: Optional[str] = None


class DaemonFailIn(ApiModel):
    """契约 6.3 轮询失败请求体（同 ``task:fail`` payload 去 taskId）。"""

    error: str
    failure_reason: str
