"""可选的 Mem0 长期记忆适配层（对照官方 mem0ai OSS SDK）。

文档：
- https://docs.mem0.ai/open-source/python-quickstart
- https://docs.mem0.ai/open-source/configuration
- Memory.add / Memory.search：https://github.com/mem0ai/mem0/blob/main/mem0/memory/main.py

Mem0 是 Agent 的长期记忆层：从对话里抽出值得记住的事实，存起来，
下次相关问题再取回来塞进上下文。它不是把提示词「记得更牢」的强度旋钮，
也不是用户科研里的 Memory Capacity。MEM0_SEARCH_TOP_K / MEM0_SEARCH_THRESHOLD
只控制取回多少条旧记忆，不是 Mem0 的定义。

记忆层与 RAG 知识检索是两条路：RAG 查的是知识库原文，Mem0 存的是跨轮对话事实。

设计约束：
- 默认关闭（MEM0_ENABLED=false）。
- 真正调用官方 `mem0.Memory`（OSS / 本地），不要自写一套向量检索再贴 Mem0 名字，
  也不要默认使用 `MemoryClient`（Mem0 Cloud）。
- SDK 默认走 OpenAI；本适配层把 LLM 和 Embedder 显式配到百炼 DashScope 兼容模式
  （openai_base_url + DASHSCOPE_API_KEY），不强制 OpenAI Key，不强制注册 Mem0 Cloud。
- 未安装 mem0ai、未开开关、无密钥或读写失败时 fail-open，不影响 Agent 主流程。
- 默认不把科研全文、实验数据明细、API 密钥写入记忆。
- 只有显式启用后才会 import mem0ai。
"""
from __future__ import annotations

import argparse
import os
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from agent_trace import redact
from config import get_settings

logger = logging.getLogger(__name__)

DASHSCOPE_COMPAT_DEFAULT = "https://dashscope.aliyuncs.com/compatible-mode/v1"

# 给 Mem0 抽取模型的说明：约束「记什么」，不是检索强度。
MEM0_CUSTOM_INSTRUCTIONS = (
    "You are extracting durable long-term memories for a local research assistant. "
    "Store only stable facts the user asked to remember, durable preferences, "
    "and short project conventions. "
    "Do not store API keys, passwords, tokens, or credentials. "
    "Do not store full research papers, knowledge-base passages, experiment tables, "
    "raw numeric result dumps, or detailed lab data. "
    "If a message contains such material, keep at most a short non-sensitive preference "
    "or ignore it. Memories must stay brief."
)

MEMORY_CONTEXT_HEADER = (
    "以下是与当前问题可能相关的长期记忆（由 Mem0 从以往对话中取回的已保存事实。"
    "这不是知识库检索结果，也不是提示词记忆强度设置。"
    "相关时可以参考；若与本次工具返回的实验数据或知识库原文冲突，以本次工具结果为准。）"
)

_SECRET_PATTERN = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|authorization)\s*[:=]\s*\S+"
)
_SK_PATTERN = re.compile(r"(?i)\b(?:sk-|pk-|bearer\s+)[A-Za-z0-9_\-]{8,}")

# 写入记忆的单条消息上限，避免把长文或实验明细整段存进去。
_MAX_REMEMBER_CHARS = 500


def _ensure_mem0_telemetry_opt_out() -> None:
    """在 import mem0 之前关闭其默认的匿名 PostHog 遥测。

    这不是 Mem0 Cloud 记忆上报，但仍是对外发送。未显式设置时默认关闭。
    若用户已设置 MEM0_TELEMETRY，则尊重其值。
    """
    if "MEM0_TELEMETRY" not in os.environ:
        os.environ["MEM0_TELEMETRY"] = "false"


def mem0_sdk_available() -> bool:
    try:
        _ensure_mem0_telemetry_opt_out()
        import mem0  # noqa: F401
        return True
    except ImportError:
        return False


def memory_is_configured(settings=None) -> bool:
    """开关打开且有可用于 DashScope 兼容模式的密钥时，才应尝试启用。"""
    settings = settings or get_settings()
    if not settings.mem0_enabled:
        return False
    return bool(settings.dashscope_api_key)


def format_recalled_memories(memories: list[str]) -> str:
    lines = [MEMORY_CONTEXT_HEADER]
    for index, text in enumerate(memories, start=1):
        cleaned = " ".join(str(text).split())
        if cleaned:
            lines.append(f"{index}. {cleaned}")
    return "\n".join(lines)


def _safe_log_error(action: str, exc: BaseException) -> None:
    logger.warning("Mem0 %s failed (%s); Agent continues", action, type(exc).__name__)


def sanitize_memory_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """脱敏并截断，避免密钥、过长正文进入记忆。"""
    cleaned = redact(text or "", secrets)
    if not isinstance(cleaned, str):
        cleaned = str(cleaned)
    cleaned = _SECRET_PATTERN.sub(r"\1=***REDACTED***", cleaned)
    cleaned = _SK_PATTERN.sub("***REDACTED***", cleaned)
    cleaned = " ".join(cleaned.split())
    if len(cleaned) > _MAX_REMEMBER_CHARS:
        cleaned = cleaned[:_MAX_REMEMBER_CHARS].rstrip() + "…"
    return cleaned


def messages_for_remember(
    question: str,
    answer: str | None,
    *,
    secrets: tuple[str, ...] = (),
) -> list[dict[str, str]]:
    """只提交用户问题与最终回答，不提交工具返回的实验数据或知识库全文。"""
    user = sanitize_memory_text(question, secrets)
    assistant = sanitize_memory_text(answer or "", secrets)
    messages = []
    if user:
        messages.append({"role": "user", "content": user})
    if assistant:
        messages.append({"role": "assistant", "content": assistant})
    return messages


def normalize_search_results(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, dict):
        items = raw.get("results") or raw.get("memories") or []
    elif isinstance(raw, list):
        items = raw
    else:
        return []
    out: list[str] = []
    for item in items:
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("memory") or item.get("text") or item.get("data") or "").strip()
        else:
            continue
        if text:
            out.append(text)
    return out


def build_mem0_config(settings=None, *, path: str | None = None) -> dict[str, Any]:
    """构造官方 Memory.from_config 所需的 dict：DashScope 兼容模式 + 本地向量库。"""
    settings = settings or get_settings()
    root = Path(path or settings.mem0_path)
    api_key = settings.dashscope_api_key
    base_url = (settings.dashscope_base_url or DASHSCOPE_COMPAT_DEFAULT).rstrip("/")
    llm_model = settings.mem0_llm_model or settings.llm_model
    embed_model = settings.embedding_model
    dims = settings.mem0_embedding_dims
    return {
        "llm": {
            "provider": "openai",
            "config": {
                "model": llm_model,
                "api_key": api_key,
                "openai_base_url": base_url,
                "temperature": 0.1,
            },
        },
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embed_model,
                "api_key": api_key,
                "openai_base_url": base_url,
                "embedding_dims": dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": settings.mem0_collection,
                "embedding_model_dims": dims,
                "path": str(root / "qdrant"),
                "on_disk": True,
            },
        },
        "history_db_path": str(root / "history.db"),
        "custom_instructions": MEM0_CUSTOM_INSTRUCTIONS,
    }


def create_official_memory(config: dict[str, Any] | None = None):
    """实例化官方 mem0.Memory。调用方负责确保已安装 SDK。"""
    _ensure_mem0_telemetry_opt_out()
    from mem0 import Memory

    return Memory.from_config(config or build_mem0_config())


class NoOpMemoryStore:
    """默认关闭、未配置或 SDK 不可用时的空实现。"""

    enabled = False

    def recall(self, question: str) -> list[str]:
        return []

    def remember(self, question: str, answer: str | None = None) -> None:
        return None


class Mem0MemoryStore:
    """对官方 Memory.add / Memory.search 的薄封装，读写失败时吞掉异常。"""

    enabled = True

    def __init__(
        self,
        client,
        *,
        user_id: str,
        top_k: int,
        threshold: float,
        write_enabled: bool = True,
        secrets: tuple[str, ...] = (),
    ):
        self._client = client
        self.user_id = user_id
        self.top_k = top_k
        self.threshold = threshold
        self.write_enabled = write_enabled
        self._secrets = secrets

    def recall(self, question: str) -> list[str]:
        if not question or not str(question).strip():
            return []
        try:
            try:
                raw = self._client.search(
                    question,
                    filters={"user_id": self.user_id},
                    top_k=self.top_k,
                    threshold=self.threshold,
                    rerank=False,
                )
            except TypeError:
                # 兼容旧版 SDK 的 top-level user_id / limit 参数
                raw = self._client.search(
                    question, user_id=self.user_id, limit=self.top_k
                )
        except Exception as exc:
            _safe_log_error("search", exc)
            return []
        return normalize_search_results(raw)

    def remember(self, question: str, answer: str | None = None) -> None:
        if not self.write_enabled:
            return
        messages = messages_for_remember(question, answer, secrets=self._secrets)
        if not messages:
            return
        try:
            self._client.add(messages, user_id=self.user_id, infer=True)
        except Exception as exc:
            _safe_log_error("add", exc)


def get_memory_store(settings=None, client=None):
    """按配置返回记忆层。失败或未启用时返回 NoOpMemoryStore。"""
    settings = settings or get_settings()
    if client is not None:
        return Mem0MemoryStore(
            client,
            user_id=settings.mem0_user_id,
            top_k=settings.mem0_search_top_k,
            threshold=settings.mem0_search_threshold,
            write_enabled=settings.mem0_write_enabled,
            secrets=tuple(s for s in (settings.dashscope_api_key,) if s),
        )
    if not settings.mem0_enabled:
        return NoOpMemoryStore()
    if not settings.dashscope_api_key:
        logger.warning("MEM0_ENABLED=true but DASHSCOPE_API_KEY is missing; memory stays off")
        return NoOpMemoryStore()
    if not mem0_sdk_available():
        logger.warning("MEM0_ENABLED=true but mem0ai is not installed; memory stays off")
        return NoOpMemoryStore()
    try:
        Path(settings.mem0_path).mkdir(parents=True, exist_ok=True)
        official = create_official_memory(build_mem0_config(settings))
    except Exception as exc:
        _safe_log_error("init", exc)
        return NoOpMemoryStore()
    return Mem0MemoryStore(
        official,
        user_id=settings.mem0_user_id,
        top_k=settings.mem0_search_top_k,
        threshold=settings.mem0_search_threshold,
        write_enabled=settings.mem0_write_enabled,
        secrets=tuple(s for s in (settings.dashscope_api_key,) if s),
    )


def run_live_demo(*, output_dir: str | Path | None = None) -> dict[str, Any]:
    """一次小范围真实演示：写入一条记忆再用相关问题取回。不是质量结论。

    即使 MEM0_ENABLED 仍为 false，本函数也会临时走官方 Memory（本地存储 + 百炼兼容模式）。
    不修改用户 .env。
    """
    settings = get_settings()
    _ensure_mem0_telemetry_opt_out()
    stamp = time.strftime("%Y%m%d_%H%M%S")
    report_dir = Path(output_dir or "reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    store_path = Path(settings.mem0_path) / "live_demo" / stamp
    result: dict[str, Any] = {
        "label": "live",
        "success": False,
        "sdk_available": mem0_sdk_available(),
        "mem0_enabled_default": settings.mem0_enabled,
        "llm_model": settings.mem0_llm_model or settings.llm_model,
        "embedding_model": settings.embedding_model,
        "embedding_dims": settings.mem0_embedding_dims,
        "openai_base_url": (settings.dashscope_base_url or DASHSCOPE_COMPAT_DEFAULT).rstrip("/"),
        "store_path": str(store_path),
        "user_id": "researchpilot-live-demo",
        "infer": True,
        "fact": "用户希望演示报告的默认对比参数使用 Nv=50，这是偏好而不是一组实验结果。",
        "query": "演示报告默认用多大的 Nv？",
        "add_ms": None,
        "search_ms": None,
        "add_result": None,
        "recalled": [],
        "error_type": None,
        "error": None,
        "cost": "unknown",
    }
    if not settings.dashscope_api_key:
        result["error_type"] = "MissingAPIKey"
        result["error"] = "DASHSCOPE_API_KEY is not configured"
        _write_demo_report(report_dir, stamp, result)
        return result
    if not mem0_sdk_available():
        result["error_type"] = "ImportError"
        result["error"] = "mem0ai is not installed"
        _write_demo_report(report_dir, stamp, result)
        return result

    try:
        store_path.mkdir(parents=True, exist_ok=True)
        config = build_mem0_config(settings, path=str(store_path))
        memory = create_official_memory(config)
        user_id = result["user_id"]
        messages = [
            {"role": "user", "content": "以后写演示报告时，默认对比参数请用 Nv=50。这只是我的偏好，不是实验结果。"},
            {"role": "assistant", "content": "好的，我会记住演示报告默认使用 Nv=50 作为对比参数偏好。"},
        ]
        started = time.perf_counter()
        add_raw = memory.add(messages, user_id=user_id, infer=True)
        result["add_ms"] = (time.perf_counter() - started) * 1000
        result["add_result"] = _public_add_result(add_raw)
        started = time.perf_counter()
        search_raw = memory.search(
            result["query"],
            filters={"user_id": user_id},
            top_k=5,
            threshold=0.1,
            rerank=False,
        )
        result["search_ms"] = (time.perf_counter() - started) * 1000
        result["recalled"] = normalize_search_results(search_raw)
        result["success"] = True
    except Exception as exc:
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)
        result["success"] = False
        logger.warning("Mem0 live demo failed (%s)", type(exc).__name__)

    _write_demo_report(report_dir, stamp, result)
    return result


def _public_add_result(raw: Any) -> Any:
    """去掉可能含原文的过大字段，只保留事件摘要。"""
    if not isinstance(raw, dict):
        return {"type": type(raw).__name__}
    results = raw.get("results")
    if not isinstance(results, list):
        return {"keys": sorted(raw.keys())}
    slim = []
    for item in results:
        if not isinstance(item, dict):
            continue
        slim.append({
            "event": item.get("event"),
            "id": item.get("id"),
            "memory": sanitize_memory_text(str(item.get("memory") or "")),
        })
    return {"results": slim}


def _write_demo_report(report_dir: Path, stamp: str, result: dict[str, Any]) -> None:
    json_path = report_dir / f"mem0_demo_{stamp}.json"
    md_path = report_dir / f"mem0_demo_{stamp}.md"
    public = dict(result)
    json_path.write_text(json.dumps(public, ensure_ascii=False, indent=2), encoding="utf-8")
    status = "成功" if result.get("success") else "失败"
    recalled = result.get("recalled") or []
    lines = [
        f"# Mem0 真实记忆演示（{stamp}）",
        "",
        "这是一次小范围的真实 Mem0 OSS 演示（百炼 DashScope 兼容模式 + 本地存储），不是质量结论。",
        "单次写入/取回不能写成记忆能力提升。本次运行没有修改 `.env` 里的 `MEM0_ENABLED`，默认仍为关闭。",
        "",
        f"- 结果：{status}",
        f"- 是否真实 API：True（live）",
        f"- SDK 可用：{result.get('sdk_available')}",
        f"- 当时 MEM0_ENABLED 默认值：{result.get('mem0_enabled_default')}",
        f"- LLM：{result.get('llm_model')}（openai 兼容 provider，openai_base_url 指向百炼兼容模式）",
        f"- Embedder：{result.get('embedding_model')}，dims={result.get('embedding_dims')}",
        f"- 存储路径：`{result.get('store_path')}`（本地 Qdrant on-disk，不上报 Mem0 Cloud）",
        f"- infer：{result.get('infer')}",
        f"- 写入耗时 add_ms：{result.get('add_ms')}",
        f"- 检索耗时 search_ms：{result.get('search_ms')}",
        f"- cost：{result.get('cost')}",
        f"- 相关查询：{result.get('query')}",
        f"- 取回条数：{len(recalled)}",
    ]
    if recalled:
        lines.append("- 取回内容：")
        for item in recalled:
            lines.append(f"  - {sanitize_memory_text(item)}")
    if result.get("error_type"):
        lines.append(f"- 失败类型：{result.get('error_type')}")
        lines.append("- 失败原因已记录在同名 json 的 error 字段；日志与报告不写入密钥。")
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result["report_json"] = str(json_path)
    result["report_md"] = str(md_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ResearchPilot Mem0 adapter")
    parser.add_argument(
        "--live-demo",
        action="store_true",
        help="Run one live add+search demo against DashScope; does not change MEM0_ENABLED",
    )
    args = parser.parse_args(argv)
    if args.live_demo:
        result = run_live_demo()
        print(f"success={result['success']} report={result.get('report_md')} error_type={result.get('error_type')}")
        return 0 if result["success"] else 1
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
