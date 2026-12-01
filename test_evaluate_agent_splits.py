"""评测 CLI 的 mode/split 过滤：默认 mock；live 默认排除 unspecified。"""
import json
from pathlib import Path

import evaluate_agent
from evaluate_agent import (
    LIVE_DEFAULT_SPLITS,
    load_cases,
    parse_splits,
    resolve_requested_splits,
    resolve_split,
    select_cases,
)


UNSPECIFIED_LIVE = ("no_tool_greeting", "unanswerable", "multi_turn_followup")


def test_parse_splits_none_and_all_mean_no_filter():
    assert parse_splits(None) is None
    assert parse_splits("") is None
    assert parse_splits("all") is None
    assert parse_splits("tune,holdout") == ["tune", "holdout"]
    assert parse_splits(" holdout, tune, holdout ") == ["holdout", "tune"]


def test_live_default_splits_are_tune_and_holdout():
    assert resolve_requested_splits("mock", None) is None
    assert resolve_requested_splits("live", None) == list(LIVE_DEFAULT_SPLITS)
    assert resolve_requested_splits("live", "all") is None
    assert resolve_requested_splits("live", "tune,holdout,unspecified") == [
        "tune", "holdout", "unspecified",
    ]


def test_select_cases_live_default_excludes_unspecified_live_questions():
    cases = load_cases()
    splits = resolve_requested_splits("live", None)
    selected = select_cases(cases, mode="live", splits=splits)
    ids = [c["id"] for c in selected]
    for banned in UNSPECIFIED_LIVE:
        assert banned not in ids
    assert len(selected) == 15
    assert sum(1 for c in selected if resolve_split(c) == "tune") == 5
    assert sum(1 for c in selected if resolve_split(c) == "holdout") == 10
    assert all(c.get("live") for c in selected)
    assert all(resolve_split(c) in {"tune", "holdout"} for c in selected)


def test_select_cases_mock_default_keeps_all_including_unspecified():
    cases = load_cases()
    selected = select_cases(cases, mode="mock", splits=resolve_requested_splits("mock", None))
    assert len(selected) == len(cases)
    ids = {c["id"] for c in selected}
    for kept in UNSPECIFIED_LIVE:
        assert kept in ids


def test_cli_default_is_mock_and_does_not_build_live_runner(monkeypatch, tmp_path):
    called = {"live": 0}

    def boom_live(*args, **kwargs):
        called["live"] += 1
        raise AssertionError("默认不应构建 live runner")

    monkeypatch.setattr(evaluate_agent, "make_live_runner", boom_live)
    import llm_service
    real_client = llm_service.get_client

    def guarded_client(*args, **kwargs):
        raise AssertionError("默认 mock 不应创建真实模型客户端")

    guarded_client.cache_clear = real_client.cache_clear
    monkeypatch.setattr(llm_service, "get_client", guarded_client)

    cases = [
        {
            "id": "tune_ok", "split": "tune", "question": "q", "expected_tools": [],
            "answer_must_contain": ["ok"], "mock": {"responses": [{"content": "ok"}]},
        },
        {
            "id": "no_tool_greeting", "question": "hello", "expected_tools": [],
            "answer_must_contain_any": ["ok", "hello"],
            "mock": {"responses": [{"content": "ok"}]},
        },
    ]
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    evaluate_agent.main([
        "--cases", str(cases_path),
        "--report-dir", str(tmp_path / "reports"),
        "--trace-path", str(tmp_path / "trace.jsonl"),
    ])
    assert called["live"] == 0
    reports = list((tmp_path / "reports").glob("agent_eval_mock_*.json"))
    assert reports
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mode"] == "mock"
    assert payload["metrics"]["total"] == 2


def test_cli_live_selects_only_tune_holdout_and_uses_patched_live_runner(monkeypatch, tmp_path):
    seen_ids = []
    called = {"live": 0, "mock": 0, "client": 0}

    def fake_live(system_prompt=None, tool_schemas=None):
        called["live"] += 1

        def runner(case):
            seen_ids.append(case["id"])
            return {"answer": "ok", "trace": [], "status": "completed", "task_id": "t", "rounds": 1}
        runner.last_tracer = None
        return runner

    def boom_mock(*args, **kwargs):
        called["mock"] += 1
        raise AssertionError("显式 live 不应走 mock runner")

    monkeypatch.setattr(evaluate_agent, "make_live_runner", fake_live)
    monkeypatch.setattr(evaluate_agent, "make_mock_runner", boom_mock)
    import llm_service
    real_client = llm_service.get_client

    def guarded_client(*args, **kwargs):
        called["client"] += 1
        raise AssertionError("测试里不应创建真实模型客户端")

    guarded_client.cache_clear = real_client.cache_clear
    monkeypatch.setattr(llm_service, "get_client", guarded_client)

    # 直接使用仓库冻结后的真实题集，确认那 3 道 unspecified live 题被排除
    evaluate_agent.main([
        "--mode", "live",
        "--report-dir", str(tmp_path / "reports"),
        "--label", "split_filter_test",
    ])
    assert called["live"] == 1
    assert called["mock"] == 0
    assert called["client"] == 0
    assert len(seen_ids) == 15
    for banned in UNSPECIFIED_LIVE:
        assert banned not in seen_ids
    reports = list((tmp_path / "reports").glob("agent_eval_live_*.json"))
    assert reports
    payload = json.loads(reports[0].read_text(encoding="utf-8"))
    assert payload["mode"] == "live"
    assert payload["metrics"]["total"] == 15
    assert payload["run_config"]["requested_splits"] == ["tune", "holdout"]
    assert "no_tool_greeting" not in payload["run_config"]["case_ids"]
    assert "unanswerable" not in payload["run_config"]["case_ids"]
    assert "multi_turn_followup" not in payload["run_config"]["case_ids"]
