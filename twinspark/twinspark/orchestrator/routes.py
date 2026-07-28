"""用户态 REST 端点（契约第 2、3 章）。

所有响应 JSON camelCase；错误体统一 ``{ "error": ..., "detail"? }``（由
orchestrator 子应用的异常处理器统一渲染，见 ``__init__.py``）。
"""

from __future__ import annotations

import re
from typing import Any, Optional

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import JSONResponse
from sqlalchemy import func, select

from twinspark.orchestrator.auth import (
    COOKIE_NAME,
    ApiError,
    LoginRateLimiter,
    create_session_token,
    has_user_session,
    require_any,
    require_user,
)
from twinspark.orchestrator.models import (
    ALL_STATUSES,
    TERMINAL_STATUSES,
    Runtime,
    TaskMessage,
    WorkflowAgent,
    WorkflowTask,
)
from twinspark.orchestrator.queue import derive_agent_status
from twinspark.orchestrator.schemas import (
    AgentCreateIn,
    AgentOut,
    AgentPatchIn,
    LoginIn,
    RuntimeOut,
    TaskCreateIn,
    TaskMessageOut,
    TaskOut,
    dump,
    new_id,
)

router = APIRouter()

SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")


def _state(request: Request) -> Any:
    return request.app.state.orch


# --------------------------------------------------------------------------- #
# 2. 鉴权端点                                                                   #
# --------------------------------------------------------------------------- #
@router.post("/v1/auth/login")
async def login(body: LoginIn, request: Request) -> JSONResponse:
    """契约 2.1：口令换 JWT；限流同 IP 每分钟 5 次。"""
    state = _state(request)
    settings = state.settings
    limiter: LoginRateLimiter = state.limiter
    client_ip = request.client.host if request.client else "unknown"
    if not limiter.allow(client_ip):
        raise ApiError(429, "rate_limited", "too many login attempts, retry later")

    import hmac as _hmac

    if not settings.workspace_password or not _hmac.compare_digest(
        body.password, settings.workspace_password
    ):
        raise ApiError(401, "invalid_credentials")

    token, expires = create_session_token(settings)
    from twinspark.orchestrator.schemas import iso

    response = JSONResponse(
        {
            "ok": True,
            "expiresAt": iso(expires.replace(tzinfo=None)),
        }
    )
    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=settings.session_max_age_seconds,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        path="/",
    )
    return response


@router.post("/v1/auth/logout", dependencies=[Depends(require_user)])
async def logout(request: Request) -> JSONResponse:
    """契约 2.2：清除会话 Cookie。"""
    settings = _state(request).settings
    response = JSONResponse({"ok": True})
    response.set_cookie(
        COOKIE_NAME,
        "",
        max_age=0,
        httponly=True,
        secure=settings.cookie_secure,
        samesite="strict",
        path="/",
    )
    return response


@router.get("/v1/auth/me")
async def me(request: Request) -> dict[str, Any]:
    """契约 2.3：会话探活。"""
    if not has_user_session(_state(request).settings, request.cookies):
        raise ApiError(401, "unauthorized")
    return {"ok": True}


# --------------------------------------------------------------------------- #
# 3.1–3.5 任务端点                                                              #
# --------------------------------------------------------------------------- #
@router.post(
    "/v1/tasks", status_code=201, dependencies=[Depends(require_user)]
)
async def create_task(body: TaskCreateIn, request: Request) -> dict[str, Any]:
    """契约 3.1：创建任务，入队等待并广播 ``task:queued``。"""
    state = _state(request)
    if not body.prompt.strip():
        raise ApiError(400, "invalid_request", "prompt must not be empty")
    async with state.sessionmaker() as session:
        agent = await session.get(WorkflowAgent, body.agent_id)
        if agent is None:
            raise ApiError(404, "agent_not_found")
        context = body.context or None
        task = WorkflowTask(
            id=new_id("tsk"),
            agent_id=agent.id,
            status="queued",
            prompt=body.prompt,
            context_source=(context.source if context else None) or "direct",
            context_session_id=context.session_id if context else None,
        )
        session.add(task)
        await session.commit()
        await session.refresh(task)
    await state.scheduler.on_task_created(task)
    return {"task": dump(TaskOut.from_row(task))}


@router.get("/v1/tasks", dependencies=[Depends(require_user)])
async def list_tasks(
    request: Request,
    status: Optional[str] = Query(None),
    limit: int = Query(20, ge=1, le=100),
    before: Optional[str] = Query(None),
) -> dict[str, Any]:
    """契约 3.2：任务列表，createdAt 倒序 + 游标分页。"""
    state = _state(request)
    statuses: Optional[list[str]] = None
    if status:
        statuses = [s.strip() for s in status.split(",") if s.strip()]
        if not statuses or any(s not in ALL_STATUSES for s in statuses):
            raise ApiError(400, "invalid_request", "invalid status filter")
    async with state.sessionmaker() as session:
        query = select(WorkflowTask)
        count_query = select(func.count()).select_from(WorkflowTask)
        if statuses:
            query = query.where(WorkflowTask.status.in_(statuses))
            count_query = count_query.where(WorkflowTask.status.in_(statuses))
        if before:
            anchor = await session.get(WorkflowTask, before)
            if anchor is None:
                raise ApiError(400, "invalid_request", "unknown before cursor")
            query = query.where(
                (WorkflowTask.created_at < anchor.created_at)
                | (
                    (WorkflowTask.created_at == anchor.created_at)
                    & (WorkflowTask.id < anchor.id)
                )
            )
        query = query.order_by(
            WorkflowTask.created_at.desc(), WorkflowTask.id.desc()
        ).limit(limit)
        tasks = (await session.execute(query)).scalars().all()
        total = await session.scalar(count_query)
    return {
        "tasks": [dump(TaskOut.from_row(t)) for t in tasks],
        "total": int(total or 0),
    }


@router.get("/v1/tasks/{task_id}", dependencies=[Depends(require_any)])
async def get_task(task_id: str, request: Request) -> dict[str, Any]:
    """契约 3.3：任务详情全量快照（通用只读端点，两种凭证均可）。"""
    state = _state(request)
    async with state.sessionmaker() as session:
        task = await session.get(WorkflowTask, task_id)
        if task is None:
            raise ApiError(404, "task_not_found")
        messages = (
            (
                await session.execute(
                    select(TaskMessage)
                    .where(TaskMessage.task_id == task_id)
                    .order_by(TaskMessage.seq.asc())
                )
            )
            .scalars()
            .all()
        )
    return {
        "task": dump(TaskOut.from_row(task)),
        "messages": [dump(TaskMessageOut.from_row(m)) for m in messages],
        "seqVersion": task.seq_version,
    }


@router.get("/v1/tasks/{task_id}/messages", dependencies=[Depends(require_any)])
async def get_task_messages(
    task_id: str,
    request: Request,
    from_seq: int = Query(0, alias="fromSeq", ge=0),
) -> dict[str, Any]:
    """契约 3.4：增量消息拉取（``seq > fromSeq``，升序）。"""
    state = _state(request)
    async with state.sessionmaker() as session:
        task = await session.get(WorkflowTask, task_id)
        if task is None:
            raise ApiError(404, "task_not_found")
        messages = (
            (
                await session.execute(
                    select(TaskMessage)
                    .where(
                        TaskMessage.task_id == task_id, TaskMessage.seq > from_seq
                    )
                    .order_by(TaskMessage.seq.asc())
                )
            )
            .scalars()
            .all()
        )
    return {
        "messages": [dump(TaskMessageOut.from_row(m)) for m in messages],
        "seqVersion": task.seq_version,
    }


@router.post("/v1/tasks/{task_id}/cancel", dependencies=[Depends(require_user)])
async def cancel_task(task_id: str, request: Request) -> dict[str, Any]:
    """契约 3.5：取消任务；终态返回 409 invalid_state。"""
    task = await _state(request).scheduler.cancel(task_id)
    return {"task": dump(TaskOut.from_row(task))}


# --------------------------------------------------------------------------- #
# 3.6–3.9 Agent 端点                                                            #
# --------------------------------------------------------------------------- #
@router.get("/v1/agents", dependencies=[Depends(require_user)])
async def list_agents(request: Request) -> dict[str, Any]:
    """契约 3.6：Agent 列表（status 派生）。"""
    state = _state(request)
    async with state.sessionmaker() as session:
        agents = (
            (
                await session.execute(
                    select(WorkflowAgent).order_by(WorkflowAgent.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
        items = []
        for agent in agents:
            status = await derive_agent_status(session, agent)
            items.append(dump(AgentOut.from_row(agent, status)))
    return {"agents": items}


@router.post(
    "/v1/agents", status_code=201, dependencies=[Depends(require_user)]
)
async def create_agent(body: AgentCreateIn, request: Request) -> dict[str, Any]:
    """契约 3.7：创建 Agent；slug 冲突返回 409 slug_conflict。"""
    state = _state(request)
    _validate_agent_fields(
        name=body.name, slug=body.slug, instructions=body.instructions,
        provider=body.provider,
    )
    async with state.sessionmaker() as session:
        existing = (
            await session.execute(
                select(WorkflowAgent).where(WorkflowAgent.slug == body.slug)
            )
        ).scalar_one_or_none()
        if existing is not None:
            raise ApiError(409, "slug_conflict")
        agent = WorkflowAgent(
            id=new_id("agt"),
            name=body.name,
            slug=body.slug,
            description=body.description,
            instructions=body.instructions,
            provider=body.provider,
            max_concurrent_tasks=body.max_concurrent_tasks,
            custom_env=body.custom_env,
        )
        session.add(agent)
        await session.commit()
        await session.refresh(agent)
        status = await derive_agent_status(session, agent)
    return {"agent": dump(AgentOut.from_row(agent, status))}


@router.patch("/v1/agents/{agent_id}", dependencies=[Depends(require_user)])
async def patch_agent(
    agent_id: str, body: AgentPatchIn, request: Request
) -> dict[str, Any]:
    """契约 3.8：更新 Agent（仅更新出现的字段）。"""
    state = _state(request)
    fields = body.model_dump(exclude_unset=True)
    if "name" in fields or "slug" in fields or "instructions" in fields or (
        "provider" in fields
    ):
        _validate_agent_fields(
            name=fields.get("name"),
            slug=fields.get("slug"),
            instructions=fields.get("instructions"),
            provider=fields.get("provider"),
            partial=True,
        )
    async with state.sessionmaker() as session:
        agent = await session.get(WorkflowAgent, agent_id)
        if agent is None:
            raise ApiError(404, "agent_not_found")
        new_slug = fields.get("slug")
        if new_slug and new_slug != agent.slug:
            conflict = (
                await session.execute(
                    select(WorkflowAgent).where(WorkflowAgent.slug == new_slug)
                )
            ).scalar_one_or_none()
            if conflict is not None:
                raise ApiError(409, "slug_conflict")
        for key, value in fields.items():
            setattr(agent, key, value)
        await session.commit()
        await session.refresh(agent)
        status = await derive_agent_status(session, agent)
    return {"agent": dump(AgentOut.from_row(agent, status))}


@router.delete("/v1/agents/{agent_id}", dependencies=[Depends(require_user)])
async def delete_agent(agent_id: str, request: Request) -> dict[str, Any]:
    """契约 3.9：删除 Agent；尚有非终态任务时 409 agent_busy。"""
    state = _state(request)
    async with state.sessionmaker() as session:
        agent = await session.get(WorkflowAgent, agent_id)
        if agent is None:
            raise ApiError(404, "agent_not_found")
        busy = await session.scalar(
            select(func.count())
            .select_from(WorkflowTask)
            .where(
                WorkflowTask.agent_id == agent_id,
                WorkflowTask.status.notin_(list(TERMINAL_STATUSES)),
            )
        )
        if busy:
            raise ApiError(409, "agent_busy")
        await session.delete(agent)
        await session.commit()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# 3.10 Runtime 端点                                                             #
# --------------------------------------------------------------------------- #
@router.get("/v1/runtimes", dependencies=[Depends(require_user)])
async def list_runtimes(request: Request) -> dict[str, Any]:
    """契约 3.10：Runtime 列表。"""
    state = _state(request)
    async with state.sessionmaker() as session:
        runtimes = (
            (
                await session.execute(
                    select(Runtime).order_by(Runtime.created_at.asc())
                )
            )
            .scalars()
            .all()
        )
    return {"runtimes": [dump(RuntimeOut.from_row(r)) for r in runtimes]}


def _validate_agent_fields(
    name: Optional[str],
    slug: Optional[str],
    instructions: Optional[str],
    provider: Optional[str],
    partial: bool = False,
) -> None:
    """Agent 字段校验：非空 + slug 格式（小写字母、数字、连字符）。"""

    def _bad(field: str, value: Optional[str]) -> bool:
        if value is None:
            return not partial
        return not value.strip()

    if _bad("name", name) or _bad("instructions", instructions) or _bad(
        "provider", provider
    ):
        raise ApiError(400, "invalid_request", "missing or empty required field")
    if slug is not None and not SLUG_RE.match(slug):
        raise ApiError(400, "invalid_request", "invalid slug format")
    if slug is None and not partial:
        raise ApiError(400, "invalid_request", "slug is required")
