# syntax=docker/dockerfile:1
# TwinSpark Workspace 协调后端（orchestrator + API）容器镜像。
# 构建：docker build -t twinspark .
# 运行：docker run -e WORKSPACE_PASSWORD=... -e DAEMON_TOKEN=mdtt_... \
#        -e WORKSPACE_JWT_SECRET=... -v twinspark-data:/data -p 8000:8000 twinspark
FROM python:3.12-slim

# pip 源可在部署时用 --build-arg 覆盖（如国内 ECS 换镜像源），默认官方源
ARG PIP_INDEX_URL=https://pypi.org/simple
ENV PIP_INDEX_URL=${PIP_INDEX_URL} \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    ORCHESTRATOR_DB_PATH=/data/orchestrator.db

WORKDIR /app

COPY pyproject.toml README.md ./
COPY twinspark ./twinspark

RUN pip install --no-cache-dir .

# SQLite 数据落在挂载卷；密钥一律经环境变量注入，镜像内不含 .env
RUN mkdir -p /data
VOLUME /data

EXPOSE 8000

# --ws-ping-* 为契约要求的 WS 心跳参数，必须保留
CMD ["uvicorn", "twinspark.api:app", "--host", "0.0.0.0", "--port", "8000", \
     "--ws-ping-interval", "30", "--ws-ping-timeout", "60"]
