import pytest

import evaluate_agent


def make_fake_run_agent(tools_by_question):
    """生成一个假的 run_agent：按题目返回预先写好的工具，不调用模型"""
    def fake_run_agent(question):
        tools = tools_by_question[question]
        if tools == "error":
            raise RuntimeError("Agent exceeded maximum rounds")
        trace = [{"round": i, "tool": t} for i, t in enumerate(tools)]
        return {"answer": "fake", "trace": trace, "rounds": len(tools) + 1}
    return fake_run_agent


def test_all_correct(monkeypatch):
    cases = [{"question": "q1", "expected_tools": ["A"]}]
    monkeypatch.setattr(evaluate_agent, "run_agent",
                        make_fake_run_agent({"q1": ["A"]}))
    metrics, _ = evaluate_agent.evaluate_agent(cases)
    assert metrics["tool_recall"] == 1.0
    assert metrics["full_coverage"] == 1.0
    assert metrics["extra_call_rate"] == 0
    assert metrics["avg_rounds"] == 2


def test_missing_and_extra_tools(monkeypatch):
    cases = [
        {"question": "q1", "expected_tools": ["A", "B"]},  # 漏了 B
        {"question": "q2", "expected_tools": ["A"]},       # 多用了 C
    ]
    monkeypatch.setattr(evaluate_agent, "run_agent",
                        make_fake_run_agent({"q1": ["A"], "q2": ["A", "C"]}))
    metrics, _ = evaluate_agent.evaluate_agent(cases)
    assert metrics["tool_recall"] == pytest.approx((0.5 + 1.0) / 2)
    assert metrics["full_coverage"] == 0.5
    assert metrics["extra_call_rate"] == 0.5


def test_duplicate_tool_calls_counted_once(monkeypatch):
    cases = [{"question": "q1", "expected_tools": ["A"]}]
    monkeypatch.setattr(evaluate_agent, "run_agent",
                        make_fake_run_agent({"q1": ["A", "A"]}))
    metrics, _ = evaluate_agent.evaluate_agent(cases)
    assert metrics["tool_recall"] == 1.0


def test_failure_counts_as_zero(monkeypatch):
    cases = [
        {"question": "q1", "expected_tools": ["A"]},
        {"question": "q2", "expected_tools": ["A"]},
    ]
    monkeypatch.setattr(evaluate_agent, "run_agent",
                        make_fake_run_agent({"q1": ["A"], "q2": "error"}))
    metrics, records = evaluate_agent.evaluate_agent(cases)
    assert metrics["failed"] == 1
    assert metrics["tool_recall"] == 0.5
    assert "error" in records[1]


def test_empty_cases_raise():
    with pytest.raises(ValueError):
        evaluate_agent.evaluate_agent([])
