"""Langfuse 适配层离线测试：默认用假客户端，不连接服务、不消耗额度。"""
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import langfuse_obs
from agent_trace import TraceLogger, load_trace
from evaluate_agent import ScriptedClient
from langfuse_obs import LangfuseObserver, langfuse_sdk_available
from tools import run_agent


def _scripted(answer="ok", usage=None):
    step = {"content": answer}
    if usage:
        step["usage"] = usage
    return ScriptedClient([step])


class FakeObservation:
    def __init__(self, name, kwargs):
        self.name = name
        self.kwargs = kwargs
        self.updates = []
        self.entered = False
        self.exited = False

    def update(self, **kwargs):
        self.updates.append(kwargs)

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, exc_type, exc, tb):
        self.exited = True
        return False


class FakeLangfuseClient:
    def __init__(self, fail_on=None):
        self.fail_on = fail_on or set()
        self.starts = []
        self.observations = []
        self.flush_calls = 0

    def start_as_current_observation(self, **kwargs):
        if "start" in self.fail_on:
            raise RuntimeError("start failed")
        obs = FakeObservation(kwargs.get("name"), kwargs)
        if "enter" in self.fail_on:
            def bad_enter(*_a):
                raise RuntimeError("enter failed")
            obs.__enter__ = bad_enter
        if "update" in self.fail_on:
            def boom(**_k):
                raise RuntimeError("update failed")
            obs.update = boom
        if "exit" in self.fail_on:
            def bad_exit(*_a):
                raise RuntimeError("exit failed")
            obs.__exit__ = bad_exit
        self.starts.append(kwargs)
        self.observations.append(obs)
        return obs

    def flush(self):
        if "flush" in self.fail_on:
            raise RuntimeError("flush failed")
        self.flush_calls += 1


def test_sdk_absence_is_detected_when_package_missing():
    """默认环境没有 langfuse 包；若当前 venv 已安装则跳过，避免把可选依赖当成硬性缺失。"""
    if langfuse_sdk_available():
        pytest.skip("langfuse is installed in this environment")
    assert langfuse_sdk_available() is False


def test_missing_sdk_stays_inactive_even_when_keys_present(monkeypatch, caplog):
    monkeypatch.setattr(langfuse_obs, "langfuse_sdk_available", lambda: False)
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-offline-not-a-credential")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-offline-not-a-credential")
    with caplog.at_level("WARNING"):
        observer = LangfuseObserver(enabled=True)
        result = run_agent("PRIVATE_QUESTION_SHOULD_NOT_APPEAR", client=_scripted("done"), langfuse_observer=observer)
    assert observer.active is False
    assert result["answer"] == "done"
    assert "PRIVATE_QUESTION_SHOULD_NOT_APPEAR" not in caplog.text
    assert "sk-lf-offline-not-a-credential" not in caplog.text


def test_import_and_default_observer_are_inactive(monkeypatch):
    monkeypatch.setenv("LANGFUSE_ENABLED", "true")
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    observer = LangfuseObserver()
    assert observer.active is False
    with observer.task_observation("a" * 32) as obs:
        observer.update_observation(obs, task_id="a" * 32, output="secret-body")
        observer.flush()


def test_disabled_observer_does_not_touch_client():
    client = FakeLangfuseClient()
    observer = LangfuseObserver(enabled=False, client=client)
    result = run_agent("hello", client=_scripted(), langfuse_observer=observer)
    assert result["status"] == "completed"
    assert client.starts == []
    assert client.flush_calls == 0


def test_sdk_errors_do_not_break_agent_or_jsonl(tmp_path, monkeypatch):
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "trace.jsonl"))
    client = FakeLangfuseClient(fail_on={"start", "update", "flush"})
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
    tracer = TraceLogger(path=tmp_path / "trace.jsonl")
    result = run_agent("hello", client=_scripted("done"), trace_logger=tracer, langfuse_observer=observer)
    assert result["answer"] == "done"
    assert result["task_id"] == tracer.task_id
    events = load_trace(result["task_id"], tmp_path / "trace.jsonl")
    assert [e["event_type"] for e in events][0] == "task_start"
    assert any(e["event_type"] == "final_answer" for e in events)


def test_enter_exit_flush_errors_are_fail_open_and_logs_omit_private_params(tmp_path, caplog):
    secret = "PRIVATE_QUESTION_PATH /secret/lab.mat"
    for fail_on in ({"enter"}, {"exit"}, {"flush"}):
        client = FakeLangfuseClient(fail_on=fail_on)
        observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
        with caplog.at_level("WARNING"):
            result = run_agent(
                secret,
                client=_scripted("done"),
                langfuse_observer=observer,
                trace_logger=TraceLogger(path=tmp_path / f"t-{next(iter(fail_on))}.jsonl"),
            )
        assert result["answer"] == "done"
        assert result["status"] == "completed"
        assert observer.errors >= 1
    assert secret not in caplog.text
    assert "/secret/lab.mat" not in caplog.text
    assert "exc_info" not in caplog.text


def test_default_payloads_are_not_uploaded():
    client = FakeLangfuseClient()
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
    question = "secret experiment path /private/lab/run.mat"
    result = run_agent(question, client=_scripted("final secret answer"), langfuse_observer=observer)
    assert result["status"] == "completed"
    assert client.flush_calls == 1
    dumped = json.dumps(client.starts + [u for obs in client.observations for u in obs.updates], ensure_ascii=False)
    assert question not in dumped
    assert "final secret answer" not in dumped
    assert all("task_id" in (item.get("metadata") or {}) for item in client.starts)
    # root observation uses official 32-hex trace_id when task_id is uuid hex
    agent_start = next(item for item in client.starts if item["as_type"] == "agent")
    assert agent_start["trace_context"]["trace_id"] == result["task_id"]
    assert len(result["task_id"]) == 32


def test_nested_model_and_tool_spans_and_usage(tmp_path):
    client = FakeLangfuseClient()
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)
    usage = {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16}
    script = ScriptedClient([
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": {"experiment_id": 1}}], "usage": usage},
        {"content": "KF is 1", "usage": usage},
    ])
    result = run_agent(
        "q",
        client=script,
        tool_functions={"find_experiment_by_id": lambda experiment_id: {"id": experiment_id, "kf": 1}},
        langfuse_observer=observer,
        trace_logger=TraceLogger(path=tmp_path / "t.jsonl"),
    )
    types = [item["as_type"] for item in client.starts]
    assert types == ["agent", "generation", "tool", "generation"]
    gen_updates = [u for obs in client.observations if obs.kwargs["as_type"] == "generation" for u in obs.updates]
    assert any(u.get("usage_details") == {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 16} for u in gen_updates)
    assert result["usage"]["usage_complete"] is True
    assert result["usage"]["total_tokens"] == 32


def test_missing_usage_is_nullable_and_incomplete(tmp_path):
    observer = LangfuseObserver(enabled=False)
    result = run_agent("q", client=_scripted("ok"), langfuse_observer=observer,
                       trace_logger=TraceLogger(path=tmp_path / "t.jsonl"))
    assert result["usage"]["usage_complete"] is False
    assert result["usage"]["prompt_tokens"] is None
    assert result["usage"]["cost"] is None



def test_search_fields_are_sanitized_and_omit_documents():
    from langfuse_obs import search_fields_for_langfuse
    fields = search_fields_for_langfuse({
        "method": "hybrid",
        "rerank_enabled": True,
        "rerank_applied": False,
        "rerank_model": "qwen3-rerank",
        "candidate_count": 4,
        "returned_count": 3,
        "retrieve_ms": 1.5,
        "rerank_ms": 2.5,
        "total_ms": 4.0,
        "usage_tokens": None,
        "cost": "unknown",
        "fallback_reason": "RerankError: document SECRET_CHUNK leaked",
        "query": "SECRET_QUERY",
        "hits": ["SECRET_CHUNK"],
    })
    assert fields["search_method"] == "hybrid"
    assert fields["rerank_enabled"] is True
    assert fields["rerank_applied"] is False
    assert fields["fallback"] is True
    assert fields["fallback_reason_type"] == "RerankError"
    dumped = json.dumps(fields, ensure_ascii=False)
    assert "SECRET_QUERY" not in dumped
    assert "SECRET_CHUNK" not in dumped
    assert "document" not in dumped
    assert search_fields_for_langfuse(None) == {}


def test_search_tool_observation_records_retrieval_fields(tmp_path):
    """检索字段写入 metadata；默认不上报知识块正文。"""
    from langfuse_obs import LangfuseObserver
    from tools import format_knowledge_hits, search_research_knowledge

    index = [
        ("lambda 选择方法 在验证集上完成", 0, [0.0, 1.0]),
        ("无关内容 MNIST", 1, [1.0, 0.0]),
    ]
    client = FakeLangfuseClient()
    observer = LangfuseObserver(enabled=True, client=client, upload_payloads=False)

    def search(question):
        hits, _meta = search_research_knowledge(
            question, index, top_k=2, method="hybrid", query_vector=[0.0, 1.0],
            rerank=False, return_metadata=True,
        )
        return format_knowledge_hits(hits, index)

    script = ScriptedClient([
        {"tool_calls": [{"name": "search_research_knowledge", "arguments": {"question": "lambda 选择"}}]},
        {"content": "根据资料，lambda 在验证集上选择"},
    ])
    result = run_agent(
        "PRIVATE_RAG_QUESTION lambda",
        client=script,
        tool_functions={"search_research_knowledge": search},
        langfuse_observer=observer,
        trace_logger=TraceLogger(path=tmp_path / "t.jsonl"),
    )
    assert result["status"] == "completed"
    tool_obs = next(obs for obs in client.observations if obs.kwargs.get("as_type") == "tool")
    assert tool_obs.updates
    meta = tool_obs.updates[0]["metadata"]
    assert meta["search_method"] == "hybrid"
    assert meta["rerank_enabled"] is False
    assert meta["rerank_applied"] is False
    assert meta["fallback"] is False
    assert "returned_count" in meta
    dumped = json.dumps(client.starts + [u for obs in client.observations for u in obs.updates], ensure_ascii=False)
    assert "PRIVATE_RAG_QUESTION" not in dumped
    assert "在验证集上完成" not in dumped
