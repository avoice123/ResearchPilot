# 注意：此 Dockerfile 尚未在本地实际构建验证（当前电脑未安装 Docker）。
# 默认启动 FastAPI；Streamlit 界面由 compose.yaml 覆盖启动命令。
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DB_PATH=/app/runtime/research_pilot.db \
    TRACE_LOG_PATH=/app/runtime/logs/agent_trace.jsonl

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p /app/runtime/logs /app/data

EXPOSE 8000
# 数据库在 FastAPI lifespan 中自动初始化；API Key 通过运行时 --env-file / compose env_file 传入，不打进镜像
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
