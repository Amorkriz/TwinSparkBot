"""Daemon workdir：布局 / 留痕 / 会话复用越界防护 / GC 边界测试。"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from twinspark.daemon.workdir import (
    META_FILENAME,
    create_workspace,
    gc_once,
)


# ------------------------------ 布局与留痕 ------------------------------ #
def test_create_workspace_layout(tmp_path: Path) -> None:
    ws = create_workspace(tmp_path, "task-1")
    assert ws.base == tmp_path / "task-1"
    assert ws.workdir.is_dir() and ws.workdir == ws.base / "workdir"
    assert ws.messages_path.parent.is_dir()
    meta = json.loads((ws.base / META_FILENAME).read_text())
    assert meta["taskId"] == "task-1" and meta["status"] == "running"


def test_append_message_jsonl(tmp_path: Path) -> None:
    ws = create_workspace(tmp_path, "task-2")
    ws.append_message({"seq": 1, "type": "log", "content": "a"})
    ws.append_message({"seq": 2, "type": "error", "content": "b"})
    lines = ws.messages_path.read_text().splitlines()
    assert [json.loads(l)["seq"] for l in lines] == [1, 2]


def test_write_meta_merges(tmp_path: Path) -> None:
    ws = create_workspace(tmp_path, "task-3")
    ws.write_meta(status="completed", completedAt=123.0)
    meta = ws.read_meta()
    assert meta["status"] == "completed"
    assert meta["completedAt"] == 123.0
    assert "createdAt" in meta  # 初始字段保留


# ------------------------------ 会话复用与越界 ------------------------------ #
def test_reuse_workdir_within_root(tmp_path: Path) -> None:
    first = create_workspace(tmp_path, "task-4")
    (first.workdir / "state.txt").write_text("keep")
    again = create_workspace(tmp_path, "task-4", str(first.workdir))
    assert again.workdir == first.workdir
    assert (again.workdir / "state.txt").read_text() == "keep"


def test_reuse_workdir_outside_root_rejected(tmp_path: Path) -> None:
    root = tmp_path / "root"
    outside = tmp_path / "outside"
    outside.mkdir()
    ws = create_workspace(root, "task-5", str(outside))
    # 越界路径被拒，回退标准布局
    assert ws.workdir == root / "task-5" / "workdir"


def test_reuse_workdir_missing_falls_back(tmp_path: Path) -> None:
    ws = create_workspace(tmp_path, "task-6", str(tmp_path / "task-6" / "gone"))
    assert ws.workdir == tmp_path / "task-6" / "workdir"


# ------------------------------ GC ------------------------------ #
def _make_terminal_dir(root: Path, name: str, completed_at: float) -> Path:
    base = root / name
    (base / "workdir").mkdir(parents=True)
    (base / META_FILENAME).write_text(
        json.dumps({"status": "completed", "completedAt": completed_at})
    )
    return base


def test_gc_removes_expired_terminal(tmp_path: Path) -> None:
    now = time.time()
    _make_terminal_dir(tmp_path, "old", now - 25 * 3600)
    _make_terminal_dir(tmp_path, "fresh", now - 1 * 3600)
    removed = gc_once(tmp_path, 24 * 3600, 72 * 3600, now=now)
    assert removed == ["old"]
    assert not (tmp_path / "old").exists()
    assert (tmp_path / "fresh").exists()


def test_gc_keeps_running_tasks(tmp_path: Path) -> None:
    base = tmp_path / "busy"
    base.mkdir()
    (base / META_FILENAME).write_text(json.dumps({"status": "running"}))
    removed = gc_once(tmp_path, 0, 0, now=time.time() + 10**6)
    assert removed == []
    assert base.exists()


def test_gc_removes_orphan_by_mtime(tmp_path: Path) -> None:
    orphan = tmp_path / "orphan"
    orphan.mkdir()
    stale = time.time() - 80 * 3600
    os.utime(orphan, (stale, stale))
    recent = tmp_path / "recent-orphan"
    recent.mkdir()
    removed = gc_once(tmp_path, 24 * 3600, 72 * 3600)
    assert removed == ["orphan"]
    assert recent.exists()


def test_gc_skips_symlink_escape(tmp_path: Path) -> None:
    """符号链接指向 root 外目录：GC 必须跳过，不得删除链接目标。"""
    root = tmp_path / "root"
    root.mkdir()
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "data.txt").write_text("precious")
    link = root / "escape"
    link.symlink_to(victim)
    stale = time.time() - 100 * 3600
    os.utime(victim, (stale, stale))
    removed = gc_once(root, 1, 1, now=time.time())
    assert "escape" not in removed
    assert victim.exists() and (victim / "data.txt").exists()


def test_gc_missing_root_noop(tmp_path: Path) -> None:
    assert gc_once(tmp_path / "nonexistent", 1, 1) == []


def test_gc_ignores_plain_files(tmp_path: Path) -> None:
    (tmp_path / "stray.txt").write_text("x")
    assert gc_once(tmp_path, 0, 0, now=time.time() + 10**6) == []
    assert (tmp_path / "stray.txt").exists()
