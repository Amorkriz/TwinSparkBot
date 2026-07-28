"""Agent CLI 探测与调用模板（ProviderSpec）。

契约对齐：``Runtime.detectedAgents`` 元素为 provider 标识（如
``"claude-code"``），与 ``Agent.provider`` 匹配（契约第 4 章补充语义）。

每个 provider 的调用方式均以本机实际运行 ``--help`` 捕获的输出为依据
（关键行粘贴在各 spec 注释中）；未安装的 provider 保留占位 spec 并标记
``available=False``，安装后须重新以 ``--help`` 校验。
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field, replace
from typing import Any, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ProviderSpec:
    """单个 Agent CLI 的显式调用模板。

    - ``base_args``：非交互单次执行的固定参数（不含 prompt）；
    - ``prompt_via``：``"argv"``（prompt 作最后一个位置参数）或
      ``"stdin"``（经标准输入传入）；
    - ``system_prompt_args``：注入 ``agent.instructions`` 的参数模板，
      ``{instructions}`` 占位；空列表表示将 instructions 前置拼进 prompt；
    - ``resume_args``：会话恢复参数模板，``{session_id}`` 占位；
    - ``output``：``"json"``（stdout 末尾为单个 JSON 结果，可解析
      sessionId）或 ``"text"``（纯文本流）。
    """

    provider: str
    executable: str
    base_args: tuple[str, ...] = ()
    prompt_via: str = "argv"
    system_prompt_args: tuple[str, ...] = ()
    resume_args: tuple[str, ...] = ()
    output: str = "text"
    available: bool = False
    help_evidence: str = ""

    def build_command(
        self,
        prompt: str,
        instructions: str = "",
        session_id: Optional[str] = None,
    ) -> tuple[list[str], Optional[str]]:
        """展开模板 → ``(argv, stdin_payload)``。cwd 由调用方指定。"""
        argv: list[str] = [self.executable, *self.base_args]
        if instructions:
            if self.system_prompt_args:
                argv += [
                    part.format(instructions=instructions)
                    for part in self.system_prompt_args
                ]
            else:
                # 无系统指令参数的 CLI：instructions 前置拼入 prompt
                prompt = f"{instructions}\n\n{prompt}"
        if session_id and self.resume_args:
            argv += [
                part.format(session_id=session_id) for part in self.resume_args
            ]
        if self.prompt_via == "argv":
            return argv + [prompt], None
        return argv, prompt


# --------------------------------------------------------------------------- #
# claude（Claude Code CLI）—— 本机 --help 实测依据（2026-07-28）：
#   Usage: claude [options] [command] [prompt]
#   Arguments:
#     prompt                                Your prompt
#   -p, --print                           Print response and exit (useful for
#                                         pipes). Note: The workspace trust
#                                         dialog is skipped when Claude is run
#                                         in non-interactive mode (via -p, ...)
#   --output-format <format>              Output format (only works with
#                                         --print): "text" (default), "json"
#                                         (single result), or "stream-json"
#   --append-system-prompt <prompt>       Append a system prompt to the default
#                                         system prompt
#   -r, --resume [value]                  Resume a conversation by session ID
#   --dangerously-skip-permissions        Bypass all permission checks.
#                                         Recommended only for sandboxes ...
# 结论：非交互 = `claude -p --output-format json ... "<prompt>"`；工作目录
# 用子进程 cwd；`--output-format json` 的结果 JSON 含 `session_id` 字段，
# 供会话恢复（`--resume <session_id>`）。
# --------------------------------------------------------------------------- #
CLAUDE_SPEC = ProviderSpec(
    provider="claude-code",
    executable="claude",
    base_args=(
        "-p",
        "--output-format",
        "json",
        "--dangerously-skip-permissions",
    ),
    prompt_via="argv",
    system_prompt_args=("--append-system-prompt", "{instructions}"),
    resume_args=("--resume", "{session_id}"),
    output="json",
    help_evidence="claude --help: '-p, --print' + '--output-format json' 实测",
)

# --------------------------------------------------------------------------- #
# codex（OpenAI Codex CLI）—— 本机未安装（`which codex` 无结果），占位 spec：
# 依据公开文档惯例 `codex exec "<prompt>"` 为非交互模式；安装后必须运行
# `codex --help` / `codex exec --help` 校验并更新本模板。
# --------------------------------------------------------------------------- #
CODEX_SPEC = ProviderSpec(
    provider="codex",
    executable="codex",
    base_args=("exec", "--skip-git-repo-check"),
    prompt_via="argv",
    system_prompt_args=(),  # 未验证：instructions 前置拼入 prompt
    resume_args=(),
    output="text",
    help_evidence="未安装，占位模板；安装后以 --help 实测更新",
)

# --------------------------------------------------------------------------- #
# qoder（Qoder CLI）—— 本机未安装（`which qoder` 无结果），占位 spec：
# 假定 prompt 经 argv 传入的非交互模式；安装后必须以 --help 实测更新。
# --------------------------------------------------------------------------- #
QODER_SPEC = ProviderSpec(
    provider="qoder",
    executable="qoder",
    base_args=(),
    prompt_via="argv",
    system_prompt_args=(),
    resume_args=(),
    output="text",
    help_evidence="未安装，占位模板；安装后以 --help 实测更新",
)

KNOWN_SPECS: tuple[ProviderSpec, ...] = (CLAUDE_SPEC, CODEX_SPEC, QODER_SPEC)

# 合理别名 → 规范可执行名（如 brew 装的 claude-code 包仍暴露 claude）
_EXECUTABLE_ALIASES: dict[str, tuple[str, ...]] = {
    "claude": ("claude", "claude-code"),
    "codex": ("codex",),
    "qoder": ("qoder", "qodercli"),
}


def _probe_help(executable_path: str) -> str:
    """实际运行 ``--help`` 捕获输出（探测确认非交互调用方式的依据）。"""
    for flag in ("--help", "-h"):
        try:
            proc = subprocess.run(  # noqa: S603 - 固定 flag，无用户输入
                [executable_path, flag],
                capture_output=True,
                text=True,
                timeout=20,
                stdin=subprocess.DEVNULL,  # 防继承 TTY 致 SIGTTIN 挂停
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            logger.warning("%s %s failed: %s", executable_path, flag, exc)
            continue
        output = (proc.stdout or "") + (proc.stderr or "")
        if output.strip():
            return output
    return ""


def _verify_claude_help(help_text: str) -> bool:
    """校验 claude --help 仍含本模板依赖的关键选项。"""
    required = ("--print", "--output-format", "--append-system-prompt")
    return all(token in help_text for token in required)


def detect_providers(
    extra_providers: Optional[dict[str, str]] = None,
    run_help_probe: bool = True,
) -> dict[str, ProviderSpec]:
    """探测本机可用 CLI，返回 ``{provider: ProviderSpec}``（含不可用占位）。

    - ``shutil.which`` 找可执行文件（含合理别名）；
    - 找到后实际运行 ``--help`` 确认调用模板仍成立（claude 校验关键选项，
      不成立则降级标记 unavailable）；
    - ``extra_providers``（``{provider: 可执行路径}``）注册泛型 spec：
      prompt 作最后一个 argv、text 输出——测试与自定义 CLI 用。
    """
    specs: dict[str, ProviderSpec] = {}
    for spec in KNOWN_SPECS:
        path = None
        for candidate in _EXECUTABLE_ALIASES.get(
            spec.executable, (spec.executable,)
        ):
            path = shutil.which(candidate)
            if path:
                break
        if not path:
            specs[spec.provider] = spec  # 占位，available=False
            continue
        available = True
        evidence = spec.help_evidence
        if run_help_probe:
            help_text = _probe_help(path)
            if spec.provider == "claude-code":
                available = _verify_claude_help(help_text)
                if not available:
                    logger.warning(
                        "claude --help missing expected options; "
                        "marking unavailable"
                    )
            else:
                available = bool(help_text)
            evidence = _summarize_help(help_text) or evidence
        specs[spec.provider] = replace(
            spec, executable=path, available=available, help_evidence=evidence
        )
    for provider, path in (extra_providers or {}).items():
        resolved = shutil.which(path) or path
        specs[provider] = ProviderSpec(
            provider=provider,
            executable=resolved,
            prompt_via="argv",
            output="text",
            available=bool(shutil.which(resolved)),
            help_evidence="extra provider（泛型模板：prompt 作最后一个 argv）",
        )
    return specs


def detected_agent_ids(specs: dict[str, ProviderSpec]) -> list[str]:
    """``daemon:register.detectedAgents``：仅可用 provider。"""
    return [p for p, s in specs.items() if s.available]


def _summarize_help(help_text: str) -> str:
    """截取 --help 首行 + 关键选项行，作为探测证据留存。"""
    if not help_text:
        return ""
    lines = help_text.splitlines()
    keep = [lines[0].strip()] if lines else []
    for line in lines[1:]:
        stripped = line.strip()
        if stripped.startswith(("-p,", "--print", "--output-format", "--resume")):
            keep.append(stripped)
        if len(keep) >= 5:
            break
    return " | ".join(keep)[:500]


def parse_session_id(stdout_tail: str) -> Optional[str]:
    """从 JSON 输出 CLI（如 claude ``--output-format json``）解析 session_id。

    claude 的结果为单个 JSON 对象，含 ``session_id`` 字段；解析失败返回
    ``None``（不视为错误）。
    """
    text = stdout_tail.strip()
    if not text:
        return None
    # stdout 末尾可能混有非 JSON 日志行：从最后一个 '{' 起尝试
    for start in (0, text.rfind("{")):
        if start < 0:
            continue
        try:
            data: Any = json.loads(text[start:])
        except (json.JSONDecodeError, ValueError):
            continue
        if isinstance(data, dict):
            for key in ("session_id", "sessionId"):
                value = data.get(key)
                if isinstance(value, str) and value:
                    return value
    return None
