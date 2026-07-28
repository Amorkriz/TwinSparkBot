"""任务工作目录管理与 GC。

布局：``WORKDIR_ROOT/<task-id>/``
- ``workdir/``：CLI 子进程 cwd（隔离执行）
- ``logs/messages.jsonl``：progress 消息本地留痕（每行一个 JSON）
- ``.twinspark_meta.json``：任务元数据（status / completedAt / sessionId 等）

会话恢复：assign 的 task 带 ``sessionId``/``workDir`` 时复用已有 workdir
（仅当其位于 WORKDIR_ROOT 内，防越界）。

GC（只在 WORKDIR_ROOT 内操作，逐路径校验防越界）：
- 有 meta 且终态、完成时刻超过 24h → 整目录删除；
- 无 meta 的孤儿目录、mtime 超过 72h → 删除。
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

META_FILENAME = ".twinspark_meta.json"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


def _is_within(root: Path, candidate: Path) -> bool:
    """``candidate``（resolve 后）是否位于 ``root`` 之内（防越界）。"""
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


@dataclass
class TaskWorkspace:
    """单个任务的本地工作区句柄。"""

    task_id: str
    base: Path       # WORKDIR_ROOT/<task-id>
    workdir: Path    # .../workdir（CLI cwd）
    messages_path: Path  # .../logs/messages.jsonl

    @property
    def meta_path(self) -> Path:
        return self.base / META_FILENAME

    def append_message(self, message: dict[str, Any]) -> None:
        """progress 留痕：追加一行 JSON 到 logs/messages.jsonl。"""
        try:
            with self.messages_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(message, ensure_ascii=False) + "\n")
        except OSError:  # 留痕失败不影响执行
            logger.exception("failed to append message log for %s", self.task_id)

    def write_meta(self, **fields: Any) -> None:
        """合并写入 ``.twinspark_meta.json``。"""
        meta = self.read_meta()
        meta.update(fields)
        meta.setdefault("taskId", self.task_id)
        try:
            self.meta_path.write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except OSError:
            logger.exception("failed to write meta for %s", self.task_id)

    def read_meta(self) -> dict[str, Any]:
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}


def create_workspace(
    root: Path | str,
    task_id: str,
    reuse_work_dir: Optional[str] = None,
) -> TaskWorkspace:
    """建立（或复用）任务工作区。

    ``reuse_work_dir``：assign 携带的历史 ``workDir``（会话恢复）；仅当其
    位于 ``root`` 内且存在时复用，否则回退新建标准布局。
    """
    root = Path(root).expanduser()
    base = root / task_id
    workdir = base / "workdir"
    if reuse_work_dir:
        candidate = Path(reuse_work_dir).expanduser()
        if _is_within(root, candidate) and candidate.is_dir():
            workdir = candidate
            base = candidate.parent if candidate.name == "workdir" else root / task_id
        else:
            logger.warning(
                "reuse workDir %s rejected (outside %s or missing); "
                "falling back to fresh workspace",
                reuse_work_dir,
                root,
            )
    logs = base / "logs"
    workdir.mkdir(parents=True, exist_ok=True)
    logs.mkdir(parents=True, exist_ok=True)
    workspace = TaskWorkspace(
        task_id=task_id,
        base=base,
        workdir=workdir,
        messages_path=logs / "messages.jsonl",
    )
    workspace.write_meta(status="running", createdAt=time.time())
    return workspace


def gc_once(
    root: Path | str,
    completed_ttl_seconds: float,
    orphan_ttl_seconds: float,
    now: Optional[float] = None,
) -> list[str]:
    """单轮 GC，返回被删除的目录名列表。

    安全边界：只遍历 ``root`` 的直接子目录；删除前二次校验 resolve 后仍在
    ``root`` 内（拒绝符号链接逃逸）。
    """
    root = Path(root).expanduser()
    if not root.is_dir():
        return []
    now = time.time() if now is None else now
    removed: list[str] = []
    for entry in root.iterdir():
        if not entry.is_dir() or entry.is_symlink():
            continue
        if not _is_within(root, entry):
            logger.warning("gc skips out-of-root path: %s", entry)
            continue
        meta_path = entry / META_FILENAME
        try:
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                status = meta.get("status")
                completed_at = meta.get("completedAt")
                if (
                    status in TERMINAL_STATUSES
                    and isinstance(completed_at, (int, float))
                    and now - completed_at > completed_ttl_seconds
                ):
                    shutil.rmtree(entry)
                    removed.append(entry.name)
            else:
                # 无 meta 孤儿：按目录 mtime 判定
                if now - entry.stat().st_mtime > orphan_ttl_seconds:
                    shutil.rmtree(entry)
                    removed.append(entry.name)
        except (OSError, json.JSONDecodeError):
            logger.exception("gc failed for %s", entry)
    return removed
