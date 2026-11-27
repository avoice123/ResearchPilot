"""用已安装的官方 Langfuse Python SDK 做离线验收。

这些测试会真正构造 `langfuse.Langfuse`，并通过官方 `span_exporter` 参数接入
OpenTelemetry InMemorySpanExporter，从而验证 context / span 嵌套、usage 映射
和 task_id == trace_id。测试使用明显无效的占位密钥，并拦截出站 TCP，
不会连接 Langfuse Cloud，也不会创建账号或项目。

未安装 langfuse 时自动跳过，保证默认运行环境不依赖该可选包。
"""
from __future__ import annotations

import json
import socket
import uuid
from typing import Any

import pytest

langfuse = pytest.importorskip("langfuse")

from opentelemetry.sdk.trace.export import SpanExportResult, SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_trace import TraceLogger, load_trace
from evaluate_agent import ScriptedClient
from langfuse import Langfuse
from langfuse_obs import LangfuseObserver
from tools import run_agent


def _fake_keys():
    suffix = uuid.uuid4().hex
    return f"pk-lf-offline-test-{suffix}", f"sk-lf-offline-test-{suffix}"


class _BlockedSocket(socket.socket):
    def connect(self, *args, **kwargs):  # noqa: ANN002
        raise AssertionError(f"outbound connect blocked: {args[:1]}")

    def connect_ex(self, *args, **kwargs):  # noqa: ANN002
        raise AssertionError(f"outbound connect_ex blocked: {args[:1]}")


@pytest.fixture
def block_network(monkeypatch):
    monkeypatch.setattr(socket, "socket", _BlockedSocket)
    yield


def _memory_client(exporter: InMemorySpanExporter, **extra: Any) -> Langfuse:
    public_key, secret_key = _fake_keys()
    return Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url="https://example.invalid",
        span_exporter=exporter,
        tracing_enabled=True,
        flush_at=1,
        flush_interval=10_000,
        **extra,
    )


def _span_dump(spans) -> str:
    parts = []
    for span in spans:
        parts.append(span.name)
        parts.append(format(span.context.trace_id, "032x"))
        for key, value in (span.attributes or {}).items():
            parts.append(f"{key}={value}")
    return "\n".join(parts)


def test_installed_sdk_is_verified_version():
    import importlib.metadata as metadata
    from langfuse import Langfuse as Official

    assert metadata.version("langfuse") == "5.2.0"
    assert hasattr(Official, "start_as_current_observation")
    assert hasattr(Official, "flush")


def test_real_sdk_nests_spans_maps_usage_and_binds_task_id(tmp_path, block_network):
    exporter = InMemorySpanExporter()
    client = _memory_client(exporter)
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
    usage = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
    script = ScriptedClient([
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": {"experiment_id": 1}}], "usage": usage},
        {"content": "KF is 1", "usage": usage},
    ])
    secret_question = "SECRET_QUESTION_DO_NOT_EXPORT /private/lab/run.mat"
    result = run_agent(
        secret_question,
        client=script,
        tool_functions={"find_experiment_by_id": lambda experiment_id: {"id": experiment_id, "kf": 1}},
        langfuse_observer=observer,
        trace_logger=TraceLogger(path=tmp_path / "t.jsonl"),
    )
    observer.flush()
    client.flush()

    assert result["status"] == "completed"
    assert result["usage"]["usage_complete"] is True
    assert result["usage"]["total_tokens"] == 32
    events = load_trace(result["task_id"], tmp_path / "t.jsonl")
    assert any(event["event_type"] == "final_answer" for event in events)

    spans = list(exporter.get_finished_spans())
    by_name = {span.name: span for span in spans}
    assert "researchpilot.agent" in by_name
    assert "researchpilot.model.round_0" in by_name
    assert "researchpilot.tool.find_experiment_by_id" in by_name
    assert "researchpilot.model.round_1" in by_name

    task_id = result["task_id"]
    assert len(task_id) == 32
    for span in spans:
        assert format(span.context.trace_id, "032x") == task_id

    agent = by_name["researchpilot.agent"]
    tool = by_name["researchpilot.tool.find_experiment_by_id"]
    gen0 = by_name["researchpilot.model.round_0"]
    assert tool.parent is not None and tool.parent.span_id == agent.context.span_id
    assert gen0.parent is not None and gen0.parent.span_id == agent.context.span_id
    assert (gen0.attributes or {}).get("langfuse.observation.type") == "generation"
    assert (tool.attributes or {}).get("langfuse.observation.type") == "tool"
    assert (agent.attributes or {}).get("langfuse.observation.type") == "agent"
    usage_raw = (gen0.attributes or {}).get("langfuse.observation.usage_details")
    assert json.loads(usage_raw) == {
        "prompt_tokens": 11,
        "completion_tokens": 5,
        "total_tokens": 16,
    }

    dumped = _span_dump(spans)
    assert secret_question not in dumped
    assert "/private/lab/run.mat" not in dumped
    assert "KF is 1" not in dumped
    client.shutdown()


def test_observer_constructs_official_sdk_without_network(tmp_path, monkeypatch, block_network):
    exporter = InMemorySpanExporter()
    public_key, secret_key = _fake_keys()
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public_key)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret_key)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("LANGFUSE_UPLOAD_PAYLOADS", "false")
    observer = LangfuseObserver(enabled=True, upload_payloads=False, span_exporter=exporter)
    assert observer.active is True
    assert type(observer.client).__name__ == "Langfuse"

    result = run_agent(
        "hello",
        client=ScriptedClient([{"content": "ok"}]),
        langfuse_observer=observer,
        trace_logger=TraceLogger(path=tmp_path / "t.jsonl"),
    )
    observer.flush()
    observer.client.flush()
    spans = list(exporter.get_finished_spans())
    assert result["status"] == "completed"
    assert spans
    assert all(format(span.context.trace_id, "032x") == result["task_id"] for span in spans)
    observer.client.shutdown()


def test_real_sdk_flush_and_export_errors_are_fail_open(tmp_path, block_network, caplog):
    class BoomExporter(SpanExporter):
        def export(self, spans):  # noqa: ANN001
            raise RuntimeError("export boom")

        def shutdown(self):
            return SpanExportResult.SUCCESS

        def force_flush(self, timeout_millis: int = 0):
            raise RuntimeError("flush boom")

    client = _memory_client(BoomExporter())
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
    secret = "PRIVATE_LAB_PATH_SHOULD_NOT_APPEAR_IN_LOGS"
    with caplog.at_level("WARNING"):
        result = run_agent(
            secret,
            client=ScriptedClient([{"content": "ok"}]),
            langfuse_observer=observer,
            trace_logger=TraceLogger(path=tmp_path / "t.jsonl"),
        )
        observer.flush()
    assert result["answer"] == "ok"
    assert result["status"] == "completed"
    text = caplog.text
    assert secret not in text
    assert "PRIVATE_LAB_PATH" not in text
    try:
        client.shutdown()
    except Exception:
        pass


def test_constructor_failure_is_fail_open_and_omits_secrets(monkeypatch, caplog, block_network):
    import langfuse as lf

    secret = "sk-lf-offline-secret-must-not-appear-in-logs"
    public = "pk-lf-offline-public-must-not-appear-in-logs"

    def boom(**_kwargs):
        raise RuntimeError(f"cannot connect with {secret}")

    monkeypatch.setattr(lf, "Langfuse", boom)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", public)
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", secret)
    monkeypatch.setenv("LANGFUSE_BASE_URL", "https://example.invalid")
    with caplog.at_level("WARNING"):
        observer = LangfuseObserver(enabled=True, upload_payloads=False)
        result = run_agent("PRIVATE_QUESTION", client=ScriptedClient([{"content": "ok"}]), langfuse_observer=observer)
    assert observer.active is False
    assert result["answer"] == "ok"
    assert secret not in caplog.text
    assert public not in caplog.text
    assert "PRIVATE_QUESTION" not in caplog.text
    assert "cannot connect" not in caplog.text


def test_missing_sdk_path_still_documented_by_availability_helper(monkeypatch):
    # 与默认环境的“未安装则关闭”行为对照：此文件在已安装 SDK 时运行，
    # 只确认探测函数能看到包，而不会在无包时阻止导入（见 test_langfuse_obs.py）。
    from langfuse_obs import langfuse_sdk_available

    assert langfuse_sdk_available() is True
