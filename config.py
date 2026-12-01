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


RAG_SEARCH_METHODS = ("dense", "bm25", "hybrid")
# 默认 hybrid 是工程选择：把已有 Dense+BM25+RRF 接到 Agent。
# 不是本阶段用 holdout 调参后的实测结论；需要与更早仅 Dense 行为一致时设 RAG_SEARCH_METHOD=dense。
DEFAULT_RAG_SEARCH_METHOD = "hybrid"
DEFAULT_RAG_TOP_K = 3
DEFAULT_RAG_CANDIDATE_K = 20
DEFAULT_RAG_RRF_K = 60
# 默认关闭 Reranker：本机百炼账号当前欠费，且未经用户确认不得打真实排序 API 或下载本地大模型。
DEFAULT_RAG_RERANK_ENABLED = False
DEFAULT_RAG_RERANK_MODEL = "qwen3-rerank"
DEFAULT_RAG_RERANK_URL = "https://dashscope.aliyuncs.com/api/v1/services/rerank/text-rerank/text-rerank"
DEFAULT_RAG_RERANK_ON_ERROR = "fallback"
DEFAULT_RAG_RERANK_TIMEOUT_SECONDS = 30.0
# 瞬态网络错误的重试次数（不含首次尝试）。默认 2 次重试，共最多 3 次尝试；耗尽后仍降级。不改变默认关闭。
DEFAULT_RAG_RERANK_MAX_RETRIES = 2
DEFAULT_RAG_RERANK_BACKOFF_SECONDS = 0.5
RAG_RERANK_ON_ERRORS = ("fallback", "raise")

# 可选 Mem0 长期记忆：默认关闭。它从对话抽出值得记住的事实并在相关问题时取回，
# 不是提示词「记得更牢」的强度旋钮，也不是科研里的 Memory Capacity。
DEFAULT_MEM0_ENABLED = False
DEFAULT_MEM0_WRITE_ENABLED = True
DEFAULT_MEM0_USER_ID = "researchpilot-local"
DEFAULT_MEM0_PATH = "./data/mem0"
DEFAULT_MEM0_COLLECTION = "researchpilot_memories"
DEFAULT_MEM0_SEARCH_TOP_K = 5
DEFAULT_MEM0_SEARCH_THRESHOLD = 0.1
DEFAULT_MEM0_EMBEDDING_DIMS = 1024


def _positive_int_env(name: str, default: int) -> int:
    value = _int_env(name, default)
    if value < 1:
        raise ValueError(f"环境变量 {name} 必须是正整数，当前值为 {value!r}")
    return value


def _search_method_env(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value not in RAG_SEARCH_METHODS:
        allowed = ", ".join(RAG_SEARCH_METHODS)
        raise ValueError(f"环境变量 {name} 必须是 {allowed} 之一，当前值为 {raw!r}")
    return value


def _choice_env(name: str, default: str, allowed: tuple[str, ...]) -> str:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    value = raw.strip().lower()
    if value not in allowed:
        raise ValueError(f"环境变量 {name} 必须是 {', '.join(allowed)} 之一，当前值为 {raw!r}")
    return value


def _float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值为 {raw!r}") from exc
    if value <= 0:
        raise ValueError(f"环境变量 {name} 必须是正数，当前值为 {value!r}")
    return value


def _non_negative_int_env(name: str, default: int) -> int:
    value = _int_env(name, default)
    if value < 0:
        raise ValueError(f"环境变量 {name} 必须是非负整数，当前值为 {value!r}")
    return value


def _non_negative_float_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值为 {raw!r}") from exc
    if value < 0:
        raise ValueError(f"环境变量 {name} 必须是非负数，当前值为 {value!r}")
    return value



def _unit_interval_env(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"环境变量 {name} 必须是数字，当前值为 {raw!r}") from exc
    if value < 0 or value > 1:
        raise ValueError(f"环境变量 {name} 必须在 0 到 1 之间，当前值为 {value!r}")
    return value


@dataclass(frozen=True)
class Settings:
    dashscope_api_key: str | None
    dashscope_base_url: str
    llm_model: str
    embedding_model: str
    llm_timeout_seconds: float
    db_path: str
    results_db_path: str | None
    chunk_index_path: str
    rag_search_method: str
    rag_top_k: int
    rag_candidate_k: int
    rag_rrf_k: int
    rag_rerank_enabled: bool
    rag_rerank_model: str
    rag_rerank_url: str
    rag_rerank_on_error: str
    rag_rerank_timeout_seconds: float
    rag_rerank_max_retries: int
    rag_rerank_backoff_seconds: float
    agent_max_rounds: int
    trace_enabled: bool
    trace_log_path: str
    trace_max_chars: int
    import_allowed_dir: str | None
    langfuse_enabled: bool
    langfuse_public_key: str | None
    langfuse_secret_key: str | None
    langfuse_base_url: str
    langfuse_upload_payloads: bool
    mem0_enabled: bool
    mem0_write_enabled: bool
    mem0_user_id: str
    mem0_path: str
    mem0_collection: str
    mem0_search_top_k: int
    mem0_search_threshold: float
    mem0_llm_model: str | None
    mem0_embedding_dims: int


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
        # 实验结果查询库；未设置时由 results.resolve_results_db_path() 选择，不与 experiments 目录库混写
        results_db_path=(os.getenv("RESULTS_DB_PATH") or None),
        chunk_index_path=os.getenv("CHUNK_INDEX_PATH", "./data/chunk_index.json"),
        rag_search_method=_search_method_env("RAG_SEARCH_METHOD", DEFAULT_RAG_SEARCH_METHOD),
        rag_top_k=_positive_int_env("RAG_TOP_K", DEFAULT_RAG_TOP_K),
        rag_candidate_k=_positive_int_env("RAG_CANDIDATE_K", DEFAULT_RAG_CANDIDATE_K),
        rag_rrf_k=_positive_int_env("RAG_RRF_K", DEFAULT_RAG_RRF_K),
        rag_rerank_enabled=_bool_env("RAG_RERANK_ENABLED", DEFAULT_RAG_RERANK_ENABLED),
        rag_rerank_model=os.getenv("RAG_RERANK_MODEL", DEFAULT_RAG_RERANK_MODEL).strip() or DEFAULT_RAG_RERANK_MODEL,
        rag_rerank_url=os.getenv("RAG_RERANK_URL", DEFAULT_RAG_RERANK_URL).strip() or DEFAULT_RAG_RERANK_URL,
        rag_rerank_on_error=_choice_env("RAG_RERANK_ON_ERROR", DEFAULT_RAG_RERANK_ON_ERROR, RAG_RERANK_ON_ERRORS),
        rag_rerank_timeout_seconds=_float_env("RAG_RERANK_TIMEOUT_SECONDS", DEFAULT_RAG_RERANK_TIMEOUT_SECONDS),
        rag_rerank_max_retries=_non_negative_int_env("RAG_RERANK_MAX_RETRIES", DEFAULT_RAG_RERANK_MAX_RETRIES),
        rag_rerank_backoff_seconds=_non_negative_float_env(
            "RAG_RERANK_BACKOFF_SECONDS", DEFAULT_RAG_RERANK_BACKOFF_SECONDS
        ),
        agent_max_rounds=_int_env("AGENT_MAX_ROUNDS", 5),
        trace_enabled=_bool_env("TRACE_ENABLED", True),
        trace_log_path=os.getenv("TRACE_LOG_PATH", "./logs/agent_trace.jsonl"),
        trace_max_chars=_int_env("TRACE_MAX_CHARS", 500),
        import_allowed_dir=os.getenv("IMPORT_ALLOWED_DIR") or None,
        langfuse_enabled=_bool_env("LANGFUSE_ENABLED", False),
        langfuse_public_key=os.getenv("LANGFUSE_PUBLIC_KEY") or None,
        langfuse_secret_key=os.getenv("LANGFUSE_SECRET_KEY") or None,
        langfuse_base_url=os.getenv("LANGFUSE_BASE_URL") or os.getenv("LANGFUSE_HOST")
        or "https://cloud.langfuse.com",
        langfuse_upload_payloads=_bool_env("LANGFUSE_UPLOAD_PAYLOADS", False),
        mem0_enabled=_bool_env("MEM0_ENABLED", DEFAULT_MEM0_ENABLED),
        mem0_write_enabled=_bool_env("MEM0_WRITE_ENABLED", DEFAULT_MEM0_WRITE_ENABLED),
        mem0_user_id=(os.getenv("MEM0_USER_ID") or DEFAULT_MEM0_USER_ID).strip() or DEFAULT_MEM0_USER_ID,
        mem0_path=(os.getenv("MEM0_PATH") or DEFAULT_MEM0_PATH).strip() or DEFAULT_MEM0_PATH,
        mem0_collection=(os.getenv("MEM0_COLLECTION") or DEFAULT_MEM0_COLLECTION).strip() or DEFAULT_MEM0_COLLECTION,
        mem0_search_top_k=_positive_int_env("MEM0_SEARCH_TOP_K", DEFAULT_MEM0_SEARCH_TOP_K),
        mem0_search_threshold=_unit_interval_env("MEM0_SEARCH_THRESHOLD", DEFAULT_MEM0_SEARCH_THRESHOLD),
        mem0_llm_model=(os.getenv("MEM0_LLM_MODEL") or "").strip() or None,
        mem0_embedding_dims=_positive_int_env("MEM0_EMBEDDING_DIMS", DEFAULT_MEM0_EMBEDDING_DIMS),
    )
