# TwinSpark

A minimal, clean agent built on **Alibaba Bailian (DashScope)** via its
OpenAI-compatible API. TwinSpark is a slimmed-down rewrite focused on a small,
readable core: configuration, an LLM client, lightweight memory, skills and
tools.

> Status: early scaffolding. The `core`, `memory`, `skills` and `tools`
> subpackages are placeholders — additional modules (`llm.py`, `store.py`,
> `cli.py`, `api.py`, ...) are actively being implemented.

## Installation

```bash
cd twinspark
pip install -e .
```

For development (tests):

```bash
pip install -e ".[dev]"
```

## Configuration

TwinSpark reads settings from environment variables and an optional `.env`
file. Copy the example and set your key:

```bash
cp .env.example .env
# then edit .env and set DASHSCOPE_API_KEY
```

Or export it directly:

```bash
export DASHSCOPE_API_KEY="your-key-here"
```

| Variable | Default | Description |
| --- | --- | --- |
| `DASHSCOPE_API_KEY` | *(required)* | DashScope / Bailian API key |
| `TWINSPARK_BASE_URL` | `https://dashscope.aliyuncs.com/compatible-mode/v1` | OpenAI-compatible endpoint |
| `TWINSPARK_MODEL` | `qwen-plus` | Default model name |
| `TWINSPARK_DB_PATH` | `~/.twinspark/state.db` | Local SQLite state database |
| `TWINSPARK_SKILLS_DIR` | `~/.twinspark/skills/` | User skills directory |

## Entry points

TwinSpark offers two ways to run (both implemented in later tasks):

- **CLI** — an interactive terminal session:

  ```bash
  twinspark
  ```

- **API** — an HTTP server:

  ```bash
  uvicorn twinspark.api:app
  ```

- **Daemon** — 本机执行守护进程（连接协调后端，认领并执行 Agent CLI 任务）：

  ```bash
  SERVER_URL=http://127.0.0.1:8000 DAEMON_TOKEN=mdtt_xxx python -m twinspark.daemon
  # 或安装后：twinspark-daemon
  ```

## Daemon 常驻（macOS launchd）

仓库附带模板 `launchd/com.twinspark.daemon.plist`（不会被自动安装）：

1. 编辑模板，替换 `__PYTHON__`（虚拟环境 Python 绝对路径）、`__SERVER_URL__`、`__DAEMON_TOKEN__`（`mdtt_` 前缀）；
2. `cp launchd/com.twinspark.daemon.plist ~/Library/LaunchAgents/`；
3. `launchctl load ~/Library/LaunchAgents/com.twinspark.daemon.plist`；
4. 日志见 `/tmp/com.twinspark.daemon.{out,err}.log`；卸载用 `launchctl unload`。

Daemon 行为：启动时探测本机 Agent CLI（`claude` / `codex` / `qoder`），经 WS
`/api/v1/daemon/ws` 注册并心跳（15s）；WS 不可用时自动降级 3s 轮询
`claim-tasks`；任务在 `~/twinspark_workspaces/<task-id>/workdir/` 隔离执行，
进度留痕于 `logs/messages.jsonl`，完成 24h 后由 GC 自动清理。

## License

MIT
