import json

import pytest

from agent_trace import REDACTED, TraceLogger, format_trace, load_trace, redact, truncate
from evaluate_agent import ScriptedClient, make_mock_tools
from tools import MaxRoundsExceededError, ModelRequestError, run_agent


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_redact_sensitive_keys_and_values():
    data = {
        "api_key": "abc",
        "nested": {"Authorization": "Bearer abcdefghijkl", "question": "hi"},
        "text": "key=sk-1234567890abcdef and token: xyz123456",
        "items": [{"password": "p"}],
    }
    cleaned = redact(data, secrets=("my-real-secret-value",))
    assert cleaned["api_key"] == REDACTED
    assert cleaned["nested"]["Authorization"] == REDACTED
    assert cleaned["nested"]["question"] == "hi"
    assert "sk-1234567890abcdef" not in cleaned["text"]
    assert "xyz123456" not in cleaned["text"]
    assert cleaned["items"][0]["password"] == REDACTED
    assert redact("use my-real-secret-value now", ("my-real-secret-value",)) == f"use {REDACTED} now"


def test_truncate_long_text():
    assert truncate("abc", 10) == "abc"
    out = truncate("x" * 30, 10)
    assert out.startswith("x" * 10) and "truncated 20 chars" in out


def test_trace_persisted_as_jsonl_with_same_task_id(tmp_path):
    path = tmp_path / "t.jsonl"
    tracer = TraceLogger(path=path, max_chars=20)
    tracer.log("task_start", status="started")
    tracer.log("tool_result", tool_name="x", result_summary="y" * 100, arguments={"token": "t"})
    events = read_jsonl(path)
    assert [e["step"] for e in events] == [1, 2]
    assert {e["task_id"] for e in events} == {tracer.task_id}
    required = {"task_id", "step", "timestamp", "event_type", "tool_name", "arguments",
                "status", "duration_ms", "result_summary", "error"}
    assert required <= set(events[1])
    assert "truncated" in events[1]["result_summary"]
    assert events[1]["arguments"]["token"] == REDACTED
    assert load_trace(tracer.task_id, path) == events
    assert "tool_result" in format_trace(events)


def test_trace_write_failure_does_not_raise(tmp_path):
    blocker = tmp_path / "not_a_dir"
    blocker.write_text("file")
    tracer = TraceLogger(path=blocker / "trace.jsonl")  # 父路径是文件，必然写失败
    tracer.log("task_start")
    assert tracer.write_errors == 1
    assert len(tracer.events) == 1  # 内存中的记录仍然保留


def test_trace_secret_from_settings_is_redacted(tmp_path, monkeypatch):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-test-secret-0123456789")
    tracer = TraceLogger(path=tmp_path / "t.jsonl")
    tracer.log("model_error", error="auth failed for sk-test-secret-0123456789")
    assert "sk-test-secret-0123456789" not in (tmp_path / "t.jsonl").read_text(encoding="utf-8")


def _run(case_responses, tmp_path, tool_errors=None, question="q", **kwargs):
    case = {"mock": {"responses": case_responses, "tool_errors": tool_errors or {}}}
    tracer = TraceLogger(path=tmp_path / "trace.jsonl")
    result = run_agent(question, client=ScriptedClient(case_responses),
                       tool_functions=make_mock_tools(case), trace_logger=tracer, **kwargs)
    return result, tracer


def test_run_agent_full_trace_sequence(tmp_path):
    result, tracer = _run([
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": {"experiment_id": 1}}]},
        {"content": "IQ=0.89"},
    ], tmp_path)
    assert result["answer"] == "IQ=0.89"
    assert result["status"] == "completed"
    assert result["task_id"] == tracer.task_id
    events = load_trace(tracer.task_id, tmp_path / "trace.jsonl")
    assert [e["event_type"] for e in events] == [
        "task_start", "model_response", "tool_call", "tool_result",
        "model_response", "final_answer", "task_end"]
    tool_result = events[3]
    assert tool_result["tool_name"] == "find_experiment_by_id"
    assert tool_result["status"] == "ok"
    assert tool_result["duration_ms"] is not None
    assert events[-1]["status"] == "completed"
    # 兼容旧格式的精简 trace
    assert result["trace"][0]["tool"] == "find_experiment_by_id"
    assert result["trace"][0]["arguments"] == {"experiment_id": 1}


def test_run_agent_model_failure_is_traced(tmp_path):
    with pytest.raises(ModelRequestError) as info:
        _run([{"error": "timeout"}], tmp_path)
    events = load_trace(info.value.task_id, tmp_path / "trace.jsonl")
    assert [e["event_type"] for e in events] == ["task_start", "model_error", "task_end"]
    assert events[-1]["status"] == "failed"
    assert events[-1]["error"] == "model_request_error"


def test_run_agent_tool_exception_is_returned_to_model(tmp_path):
    result, tracer = _run([
        {"tool_calls": [{"name": "search_research_knowledge", "arguments": {"question": "x"}}]},
        {"content": "检索失败"},
    ], tmp_path, tool_errors={"search_research_knowledge": "disk error"})
    assert result["trace"][0]["status"] == "error"
    tool_result = [e for e in tracer.events if e["event_type"] == "tool_result"][0]
    assert tool_result["status"] == "error"
    assert "disk error" in tool_result["error"]


def test_run_agent_bad_arguments(tmp_path):
    result, _ = _run([
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": "{not json"}]},
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": {}}]},
        {"tool_calls": [{"name": "find_experiment_by_id", "arguments": {"experiment_id": "abc"}}]},
        {"tool_calls": [{"name": "no_such_tool", "arguments": {}}]},
        {"content": "done"},
    ], tmp_path)
    statuses = [step["status"] for step in result["trace"]]
    assert statuses == ["invalid_arguments", "invalid_arguments", "invalid_arguments", "unknown_tool"]


def test_run_agent_max_rounds(tmp_path):
    loop = [{"tool_calls": [{"name": "search_research_knowledge", "arguments": {"question": "x"}}]}] * 3
    with pytest.raises(MaxRoundsExceededError) as info:
        _run(loop, tmp_path, max_rounds=3)
    events = load_trace(info.value.task_id, tmp_path / "trace.jsonl")
    assert events[-1]["event_type"] == "task_end"
    assert events[-1]["error"] == "max_rounds_exceeded"


def test_run_agent_history_is_sent_to_model(tmp_path):
    seen = {}
    client = ScriptedClient([{"content": "ok"}])
    original = client.chat.completions.create

    def spy(**kwargs):
        seen["messages"] = list(kwargs["messages"])
        return original(**kwargs)

    client.chat.completions.create = spy
    history = [{"role": "user", "content": "先前的问题"}, {"role": "assistant", "content": "先前的回答"}]
    run_agent("追问", history=history, client=client, tool_functions={},
              trace_logger=TraceLogger(path=tmp_path / "t.jsonl"))
    roles = [m["role"] for m in seen["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert seen["messages"][-1]["content"] == "追问"
