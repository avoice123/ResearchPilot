"""可选的 Langfuse 可观测适配层（对照官方 Python SDK v5 API）。

文档：https://langfuse.com/docs/observability/sdk/overview
     https://langfuse.com/docs/observability/sdk/instrumentation

设计约束：
- 默认关闭；未安装 SDK、未配置密钥、或上报出错时，不得影响 Agent 主流程（fail-open）。
- 默认不上报问题原文、工具参数、工具返回和最终回答，只上报 task_id、状态、耗时和可用 Token。
- 本地 JSONL Trace 仍由 agent_trace.TraceLogger 负责，本模块不替代它。
- 不在导入或默认路径上连接 Langfuse 服务；只有显式启用且注入/创建客户端后才会调用 SDK。
"""
from __future__ import annotations

import logging
import sys
from contextlib import contextmanager
from typing import Any, Iterator

from agent_trace import redact, truncate
from agent_usage import usage_details_for_langfuse
from config import get_settings

logger = logging.getLogger(__name__)

# 与官方文档一致的 observation 类型
OBS_AGENT = "agent"
OBS_GENERATION = "generation"
OBS_TOOL = "tool"


class _NoOpObservation:
    """SDK 不可用或调用失败时的空观察对象，update 是空操作。"""

    trace_id = None
    id = None

    def update(self, **_kwargs: Any) -> None:
        return None


def langfuse_sdk_available() -> bool:
    try:
        import langfuse  # noqa: F401
        return True
    except ImportError:
        return False


def _is_hex_trace_id(task_id: str) -> bool:
    if not isinstance(task_id, str) or len(task_id) != 32:
        return False
    try:
        int(task_id, 16)
        return True
    except ValueError:
        return False


def _default_mask(secrets: tuple[str, ...]):
    """官方 Langfuse(mask=...) 同步脱敏钩子，只处理 SDK 属性，作为本地 redact 的补充。"""

    def mask(*, data: Any, **_kwargs: Any) -> Any:
        from agent_trace import redact
        return redact(data, secrets)

    return mask


def observer_is_configured(settings=None) -> bool:
    """是否应当尝试启用：开关打开且同时有 public/secret key。"""
    settings = settings or get_settings()
    if not settings.langfuse_enabled:
        return False
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key)


class LangfuseObserver:
    """对官方 `get_client()` / `start_as_current_observation()` / `observation.update()` 的薄封装。"""

    def __init__(
        self,
        *,
        enabled: bool | None = None,
        client: Any = None,
        upload_payloads: bool | None = None,
        settings=None,
        span_exporter: Any = None,
        langfuse_kwargs: dict[str, Any] | None = None,
    ):
        settings = settings or get_settings()
        self.upload_payloads = (
            settings.langfuse_upload_payloads if upload_payloads is None else upload_payloads
        )
        self.max_chars = settings.trace_max_chars
        self._secrets = tuple(s for s in (settings.dashscope_api_key, settings.langfuse_secret_key,
                                          settings.langfuse_public_key) if s)
        want = settings.langfuse_enabled if enabled is None else enabled
        self.enabled = bool(want)
        self.client = None
        self.active = False
        self.errors = 0
        if not self.enabled:
            return
        if client is not None:
            self.client = client
            self.active = True
            return
        if not observer_is_configured(settings):
            logger.info("Langfuse requested but keys or flag missing; observer stays inactive")
            return
        if not langfuse_sdk_available():
            logger.warning("Langfuse enabled but the langfuse package is not installed; observer stays inactive")
            return
        try:
            from langfuse import Langfuse

            kwargs: dict[str, Any] = {
                "public_key": settings.langfuse_public_key,
                "secret_key": settings.langfuse_secret_key,
                "base_url": settings.langfuse_base_url,
                "mask": _default_mask(self._secrets),
            }
            if span_exporter is not None:
                # 官方构造参数：自定义 exporter 时 SDK 不再创建指向 Langfuse 的 OTLP 导出器
                kwargs["span_exporter"] = span_exporter
            if langfuse_kwargs:
                kwargs.update(langfuse_kwargs)
            self.client = Langfuse(**kwargs)
            self.active = True
        except Exception as exc:  # noqa: BLE001 - 初始化失败不得阻断业务
            self.errors += 1
            # 不使用 exc_info，避免把构造参数（含密钥）打进堆栈日志
            logger.warning(
                "Failed to initialize Langfuse client (%s); continuing without it",
                type(exc).__name__,
            )
            self.client = None
            self.active = False

    def _safe(self, action: str, fn, default=None):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            # 只记录异常类型，不把可能含问题原文/参数的 traceback 打进日志
            logger.warning(
                "Langfuse %s failed (%s); Agent flow continues",
                action,
                type(exc).__name__,
            )
            return default

    def _metadata(self, task_id: str, extra: dict | None = None) -> dict:
        data = {"task_id": task_id, "source": "researchpilot"}
        if extra:
            data.update(extra)
        return redact(data, self._secrets)

    def _payload(self, value: Any) -> Any:
        if not self.upload_payloads:
            return None
        return truncate(redact(value, self._secrets), self.max_chars)


    def _observe(self, action: str, start_fn) -> Iterator[Any]:
        """Start an official observation context; any SDK error falls back to a no-op span."""
        obs = _NoOpObservation()
        if not self.active or self.client is None:
            yield obs
            return
        cm = self._safe(action, start_fn)
        if cm is None:
            yield obs
            return
        try:
            real = cm.__enter__()
        except Exception as exc:  # noqa: BLE001
            self.errors += 1
            logger.warning(
                "Langfuse %s enter failed (%s); Agent flow continues",
                action,
                type(exc).__name__,
            )
            yield obs
            return
        body_error = True
        try:
            yield real if real is not None else obs
            body_error = False
        finally:
            exc = sys.exc_info() if body_error else (None, None, None)
            try:
                cm.__exit__(*exc)
            except Exception as exit_exc:  # noqa: BLE001
                self.errors += 1
                logger.warning(
                    "Langfuse %s exit failed (%s); Agent flow continues",
                    action,
                    type(exit_exc).__name__,
                )

    @contextmanager
    def task_observation(self, task_id: str, *, question: Any = None, history_turns: int = 0) -> Iterator[Any]:
        """根观察：as_type='agent'。task_id 为 32 位 hex 时写入官方 trace_context.trace_id。"""
        kwargs: dict[str, Any] = {
            "as_type": OBS_AGENT,
            "name": "researchpilot.agent",
            "metadata": self._metadata(task_id, {"history_turns": history_turns}),
        }
        if _is_hex_trace_id(task_id):
            kwargs["trace_context"] = {"trace_id": task_id}
        payload = self._payload(question)
        if payload is not None:
            kwargs["input"] = payload
        yield from self._observe(
            "start_as_current_observation(agent)",
            lambda: self.client.start_as_current_observation(**kwargs),
        )

    @contextmanager
    def model_observation(self, task_id: str, *, round_idx: int, model: str) -> Iterator[Any]:
        kwargs = {
            "as_type": OBS_GENERATION,
            "name": f"researchpilot.model.round_{round_idx}",
            "model": model,
            "metadata": self._metadata(task_id, {"round": round_idx}),
        }
        yield from self._observe(
            "start_as_current_observation(generation)",
            lambda: self.client.start_as_current_observation(**kwargs),
        )

    @contextmanager
    def tool_observation(self, task_id: str, *, round_idx: int, tool_name: str) -> Iterator[Any]:
        kwargs = {
            "as_type": OBS_TOOL,
            "name": f"researchpilot.tool.{tool_name}",
            "metadata": self._metadata(task_id, {"round": round_idx, "tool_name": tool_name}),
        }
        yield from self._observe(
            "start_as_current_observation(tool)",
            lambda: self.client.start_as_current_observation(**kwargs),
        )

    def update_observation(
        self,
        observation: Any,
        *,
        task_id: str,
        status: str | None = None,
        duration_ms: float | None = None,
        error: str | None = None,
        usage: dict | None = None,
        output: Any = None,
        arguments: Any = None,
        level: str | None = None,
        extra_metadata: dict | None = None,
    ) -> None:
        if not self.active or observation is None or isinstance(observation, _NoOpObservation):
            return

        def _do():
            payload: dict[str, Any] = {}
            meta = {"task_id": task_id}
            if status is not None:
                meta["status"] = status
            if duration_ms is not None:
                meta["duration_ms"] = duration_ms
            if extra_metadata:
                meta.update(extra_metadata)
            payload["metadata"] = self._metadata(task_id, meta)
            if error:
                payload["level"] = "ERROR"
                payload["status_message"] = truncate(redact(error, self._secrets), self.max_chars)
            elif level:
                payload["level"] = level
            details = usage_details_for_langfuse(usage)
            if details:
                payload["usage_details"] = details
            if self.upload_payloads:
                if output is not None:
                    payload["output"] = self._payload(output)
                if arguments is not None:
                    payload["input"] = self._payload(arguments)
            observation.update(**payload)

        self._safe("observation.update", _do)

    def flush(self) -> None:
        if not self.active or self.client is None:
            return
        flush = getattr(self.client, "flush", None)
        if callable(flush):
            self._safe("flush", flush)


def search_fields_for_langfuse(meta: dict | None) -> dict:
    """把检索/重排元数据收成可上报字段：不含查询原文、知识块正文或密钥。

    这些字段即使 LANGFUSE_UPLOAD_PAYLOADS=false 也可以写入 observation.metadata。
    fallback_reason 只保留异常类型，避免把可能含查询或文档的完整异常信息送出。
    """
    if not meta:
        return {}
    out: dict[str, Any] = {}
    method = meta.get("search_method", meta.get("method"))
    if method is not None:
        out["search_method"] = method
    for key in (
        "rerank_enabled", "rerank_applied", "rerank_model",
        "candidate_count", "returned_count",
        "retrieve_ms", "rerank_ms", "total_ms",
        "usage_tokens", "cost",
    ):
        if key in meta:
            out[key] = meta[key]
    reason = meta.get("fallback_reason")
    out["fallback"] = bool(reason)
    if reason:
        out["fallback_reason_type"] = str(reason).split(":", 1)[0].strip()[:80]
    return out


def get_observer(
    *,
    client: Any = None,
    enabled: bool | None = None,
    upload_payloads: bool | None = None,
    span_exporter: Any = None,
    langfuse_kwargs: dict[str, Any] | None = None,
) -> LangfuseObserver:
    """供 run_agent 使用的工厂；测试可传入假 client 或官方 In-memory span_exporter。"""
    return LangfuseObserver(
        client=client,
        enabled=enabled,
        upload_payloads=upload_payloads,
        span_exporter=span_exporter,
        langfuse_kwargs=langfuse_kwargs,
    )
