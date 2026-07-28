"""Daemon runtime：ProviderSpec 构造 / 探测降级 / session 解析测试。"""

from __future__ import annotations

import stat
from pathlib import Path

from twinspark.daemon.runtime import (
    CLAUDE_SPEC,
    ProviderSpec,
    detect_providers,
    detected_agent_ids,
    parse_session_id,
)


# ------------------------------ build_command ------------------------------ #
def test_build_command_argv_prompt() -> None:
    spec = ProviderSpec(
        provider="p", executable="/bin/tool", base_args=("-x",),
        prompt_via="argv", available=True,
    )
    argv, stdin = spec.build_command("do it")
    assert argv == ["/bin/tool", "-x", "do it"]
    assert stdin is None


def test_build_command_stdin_prompt() -> None:
    spec = ProviderSpec(
        provider="p", executable="/bin/tool", prompt_via="stdin",
    )
    argv, stdin = spec.build_command("do it")
    assert argv == ["/bin/tool"]
    assert stdin == "do it"


def test_build_command_system_prompt_args() -> None:
    argv, stdin = CLAUDE_SPEC.build_command(
        "fix bug", instructions="先读后写", session_id="sess-1"
    )
    assert argv[0] == "claude"
    assert "-p" in argv and "--output-format" in argv and "json" in argv
    assert "--append-system-prompt" in argv
    assert argv[argv.index("--append-system-prompt") + 1] == "先读后写"
    assert argv[argv.index("--resume") + 1] == "sess-1"
    assert argv[-1] == "fix bug"  # prompt 作最后一个 argv
    assert stdin is None


def test_build_command_instructions_prepended_without_system_args() -> None:
    spec = ProviderSpec(
        provider="p", executable="/bin/tool", prompt_via="argv",
        system_prompt_args=(),
    )
    argv, _ = spec.build_command("task", instructions="规范")
    assert argv[-1] == "规范\n\ntask"


def test_build_command_resume_ignored_without_template() -> None:
    spec = ProviderSpec(provider="p", executable="/bin/tool")
    argv, _ = spec.build_command("task", session_id="sess-1")
    assert "sess-1" not in argv


# ------------------------------ 探测与降级 ------------------------------ #
def test_detect_providers_placeholder_when_missing(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda _: None)
    specs = detect_providers()
    assert set(specs) >= {"claude-code", "codex", "qoder"}
    assert all(not s.available for s in specs.values())
    assert detected_agent_ids(specs) == []


def test_detect_providers_claude_help_verification(monkeypatch) -> None:
    """--help 缺关键选项 → claude 降级 unavailable。"""
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/fake/claude" if name == "claude" else None,
    )
    monkeypatch.setattr(
        "twinspark.daemon.runtime._probe_help",
        lambda path: "Usage: claude\n  --something-else",
    )
    specs = detect_providers()
    assert not specs["claude-code"].available


def test_detect_providers_claude_help_ok(monkeypatch) -> None:
    monkeypatch.setattr(
        "shutil.which",
        lambda name: "/fake/claude" if name == "claude" else None,
    )
    monkeypatch.setattr(
        "twinspark.daemon.runtime._probe_help",
        lambda path: (
            "Usage: claude [options] [prompt]\n"
            "  -p, --print\n  --output-format <format>\n"
            "  --append-system-prompt <prompt>\n  --resume [value]\n"
        ),
    )
    specs = detect_providers()
    spec = specs["claude-code"]
    assert spec.available
    assert spec.executable == "/fake/claude"
    assert "--output-format" in spec.help_evidence


def test_detect_providers_extra_generic(tmp_path: Path) -> None:
    script = tmp_path / "fake-cli"
    script.write_text("#!/bin/sh\necho hi\n")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    specs = detect_providers({"fake-echo": str(script)}, run_help_probe=False)
    spec = specs["fake-echo"]
    assert spec.available
    assert spec.prompt_via == "argv" and spec.output == "text"
    argv, _ = spec.build_command("hello")
    assert argv == [str(script), "hello"]


def test_detect_providers_extra_missing_executable(tmp_path: Path) -> None:
    specs = detect_providers(
        {"ghost": str(tmp_path / "nope")}, run_help_probe=False
    )
    assert not specs["ghost"].available
    assert "ghost" not in detected_agent_ids(specs)


# ------------------------------ parse_session_id --------------------------- #
def test_parse_session_id_plain_json() -> None:
    assert parse_session_id('{"session_id": "abc", "result": "ok"}') == "abc"


def test_parse_session_id_with_log_noise() -> None:
    tail = 'some log line\nanother\n{"sessionId": "xyz"}'
    assert parse_session_id(tail) == "xyz"


def test_parse_session_id_invalid() -> None:
    assert parse_session_id("") is None
    assert parse_session_id("not json at all") is None
    assert parse_session_id('{"other": 1}') is None
