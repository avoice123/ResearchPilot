"""集中读取运行配置。

所有配置都来自环境变量（可写在 .env 中），并且在 *调用时* 读取，
这样 pytest 可以用 monkeypatch.setenv 临时改配置，也不会在 import 时做重活。
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


def _int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是整数，当前值为 {raw!r}") from exc


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    dashscope_api_key: str | None
    dashscope_base_url: str
    llm_model: str
    embedding_model: str
    llm_timeout_seconds: float
    db_path: str
    chunk_index_path: str
    agent_max_rounds: int
    trace_enabled: bool
    trace_log_path: str
    trace_max_chars: int
    import_allowed_dir: str | None


def get_settings() -> Settings:
    return Settings(
        dashscope_api_key=os.getenv("DASHSCOPE_API_KEY") or None,
        dashscope_base_url=os.getenv(
            "DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
        ),
        llm_model=os.getenv("LLM_MODEL", "qwen-plus"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "text-embedding-v4"),
        llm_timeout_seconds=float(os.getenv("LLM_TIMEOUT_SECONDS", "60")),
        # 默认仍是相对路径 research_pilot.db，与原项目行为一致
        db_path=os.getenv("DB_PATH", "research_pilot.db"),
        chunk_index_path=os.getenv("CHUNK_INDEX_PATH", "./data/chunk_index.json"),
        agent_max_rounds=_int_env("AGENT_MAX_ROUNDS", 5),
        trace_enabled=_bool_env("TRACE_ENABLED", True),
        trace_log_path=os.getenv("TRACE_LOG_PATH", "./logs/agent_trace.jsonl"),
        trace_max_chars=_int_env("TRACE_MAX_CHARS", 500),
        import_allowed_dir=os.getenv("IMPORT_ALLOWED_DIR") or None,
    )
