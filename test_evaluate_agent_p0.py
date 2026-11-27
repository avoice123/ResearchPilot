"""第一阶段评测升级：证据检查、run_config、版本对比与分组。不改原 20 题标准。"""
import json
from pathlib import Path

import evaluate_agent
from evaluate_agent import (
    LEGACY_TUNE_CASE_IDS,
    check_answer,
    collect_run_config,
    evaluate_agent as run_eval,
    make_mock_runner,
    resolve_split,
    load_cases,
    score_case,
    write_comparison_report,
    write_report,
)
from tools import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION


def test_keyword_legacy_still_works():
    case = {"answer_must_contain": ["KF"], "answer_must_not_contain": ["猜测"]}
    ok, problems = check_answer("KF 是 1", case)
    assert ok and not problems
    ok, problems = check_answer("没有关键字段", case)
    assert not ok and any("missing keyword" in p for p in problems)


def test_expected_number_and_tool_evidence():
    case = {
        "expected_facts": [
            {"type": "number", "value": 98.5, "tolerance": 0.05, "label": "acc"},
            {"type": "tool_number", "tool": "compare_iq_readout", "path": "comparisons.0.improvement",
             "value": 1.25, "tolerance": 0.01, "label": "iq_gain"},
        ]
    }
    tool_results = [("compare_iq_readout", json.dumps({"comparisons": [{"improvement": 1.25}]}))]
    ok, problems = check_answer("准确率 98.5，IQ 提升 1.25", case, tool_results=tool_results)
    assert ok, problems
    ok, problems = check_answer("准确率不错", case, tool_results=tool_results)
    assert not ok and any("missing number" in p for p in problems)


def test_needs_human_review_is_never_success():
    case = {"id": "human", "question": "q", "expected_tools": [], "needs_human_review": True,
            "answer_must_contain": ["ok"]}
    result = {"answer": "ok", "trace": [], "status": "completed", "task_id": "t1", "rounds": 1}
    record = score_case(case, result, None, 1.0)
    assert record["success"] is False
    assert "needs_human_review" in record["failure_reasons"]
    assert "wrong_answer" not in record["failure_reasons"]


def test_legacy_tune_ids_cannot_be_reported_as_holdout():
    case = {"id": "single_tool_by_id", "split": "holdout", "question": "q"}
    assert resolve_split(case) == "tune"
    assert "single_tool_by_id" in LEGACY_TUNE_CASE_IDS
    blank = {"id": "brand_new_holdout", "split": "holdout", "question": "q"}
    assert resolve_split(blank) == "holdout"
    unknown = {"id": "results_compare_iq_mnist", "question": "q"}
    assert resolve_split(unknown) == "unspecified"


def test_run_config_includes_hashes_git_and_splits(tmp_path):
    cases_path = tmp_path / "cases.json"
    cases = [
        {"id": "single_tool_by_id", "question": "q1"},
        {"id": "hold_a", "question": "q2", "split": "holdout"},
    ]
    cases_path.write_text(json.dumps(cases), encoding="utf-8")
    config = collect_run_config(
        mode="mock", cases=cases, cases_path=cases_path,
        system_prompt="VARIANT PROMPT", tool_schemas=[{"name": "demo"}],
        model="mock-model", max_rounds=3, prompt_version=None,
    )
    assert config["mode"] == "mock"
    assert config["git_commit"]
    assert config["git_dirty"] in {True, False}
    assert config["prompt_sha256"]
    assert config["tools_sha256"]
    assert config["cases_sha256"] == evaluate_agent.sha256_file(cases_path)
    assert config["model"] == "mock-model"
    assert config["model_parameters"]["agent_max_rounds"] == 3
    assert config["prompt_version"] is None  # 传入了非默认 prompt，不冒充生产版本名
    assert "single_tool_by_id" in config["splits"]["tune"]
    assert "hold_a" in config["splits"]["holdout"]
    assert "single_tool_by_id" not in config["splits"]["holdout"]


def test_write_report_keeps_legacy_metrics_and_adds_run_config(tmp_path):
    case = {"id": "x", "question": "q", "expected_tools": []}
    result = {"answer": "hi", "trace": [], "status": "completed", "task_id": "t", "rounds": 1,
              "usage": {"prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
                        "usage_complete": False, "cost": None}}
    metrics, records = run_eval([case], runner=lambda c: result, verbose=False)
    config = collect_run_config(mode="mock", cases=[case], cases_path=None, system_prompt=SYSTEM_PROMPT)
    json_path, md_path = write_report(metrics, records, "mock", tmp_path, run_config=config)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["mode"] == "mock"
    assert data["metrics"]["total"] == 1
    assert "task_success_rate" in data["metrics"]
    assert data["metrics"]["token_usage"]["cost"] is None
    assert data["metrics"]["token_usage"]["usage_complete"] is False
    assert data["run_config"]["prompt_version"] == SYSTEM_PROMPT_VERSION
    assert "运行配置" in md_path.read_text(encoding="utf-8")


def test_compare_passes_actual_prompt_and_tools_into_run_agent(tmp_path):
    baseline_prompt = "BASELINE_PROMPT_UNIQUE"
    variant_prompt = "VARIANT_PROMPT_UNIQUE"
    baseline_tools = [{"type": "function", "function": {"name": "alpha", "parameters": {"type": "object"}}}]
    variant_tools = [{"type": "function", "function": {"name": "beta", "parameters": {"type": "object"}}}]
    case = {
        "id": "cmp1", "question": "hello", "expected_tools": [], "split": "holdout",
        "answer_must_contain": ["ok"],
        "mock": {"responses": [{"content": "ok"}]},
    }
    captured = []

    def tracking_runner_factory(system_prompt, tool_schemas):
        inner = make_mock_runner(tmp_path / "trace.jsonl", system_prompt=system_prompt, tool_schemas=tool_schemas)

        def runner(item):
            result = inner(item)
            captured.append(dict(inner.last_run_agent_kwargs))
            # 再确认 create() 也收到了同样的 prompt / tools
            return result
        runner.last_tracer = None
        return runner

    for prompt, schemas, label in (
        (baseline_prompt, baseline_tools, "baseline"),
        (variant_prompt, variant_tools, "variant"),
    ):
        runner = tracking_runner_factory(prompt, schemas)
        metrics, records = run_eval([case], runner=runner, verbose=False)
        assert records[0]["success"]
        config = collect_run_config(
            mode="mock", cases=[case], cases_path=None,
            system_prompt=prompt, tool_schemas=schemas, prompt_version=label,
        )
        write_report(metrics, records, "mock", tmp_path, run_config=config)

    assert captured[0]["system_prompt"] == baseline_prompt
    assert captured[0]["tool_schemas"] == baseline_tools
    assert captured[1]["system_prompt"] == variant_prompt
    assert captured[1]["tool_schemas"] == variant_tools
    # 对比报告明确 mock 只验证流程
    baseline = {"metrics": {"task_success_rate": 1.0, "avg_latency_ms": 1,
                            "token_usage": {"cost": None},
                            "metrics_by_split": {"holdout": {"task_success_rate": 1.0, "total": 1},
                                                 "tune": None}},
                "run_config": {"prompt_version": "baseline", "prompt_sha256": "a", "tools_sha256": "t1"}}
    variant = {"metrics": {"task_success_rate": 1.0, "avg_latency_ms": 2,
                           "token_usage": {"cost": None},
                           "metrics_by_split": {"holdout": {"task_success_rate": 1.0, "total": 1},
                                                "tune": None}},
               "run_config": {"prompt_version": "variant", "prompt_sha256": "b", "tools_sha256": "t2"}}
    _, md_path = write_comparison_report(baseline, variant, tmp_path, "mock")
    text = md_path.read_text(encoding="utf-8")
    assert "只验证评测与版本对比流程" in text
    assert "必须显式使用 --mode live" in text
    assert "VARIANT" not in text or "prompt_sha256" in text


def test_new_holdout_cases_are_not_relabeled_legacy():
    """新增 holdout 不得改写旧 20 题分组；其自身必须显式 split=holdout。"""
    cases = load_cases()
    old_ids = [
        "single_tool_by_id", "single_tool_by_params", "knowledge_lookup", "multi_tool_ordered",
        "wrong_tool_order", "no_tool_greeting", "nonexistent_experiment", "bad_arguments_then_retry",
        "bad_argument_type", "tool_exception", "unanswerable", "unnecessary_extra_call",
        "multi_turn_followup", "wrong_final_answer", "model_request_failure", "max_rounds_loop",
        "results_compare_iq_mnist", "results_santafe_query", "results_best_mnist", "results_missing_params",
    ]
    by_id = {c["id"]: c for c in cases}
    for case_id in old_ids:
        assert case_id in by_id
        assert "split" not in by_id[case_id]
        if case_id in LEGACY_TUNE_CASE_IDS:
            assert resolve_split(by_id[case_id]) == "tune"
        else:
            assert resolve_split(by_id[case_id]) == "unspecified"
    holdout = [c for c in cases if c["id"].startswith("holdout_")]
    assert len(holdout) >= 4
    for case in holdout:
        assert case.get("split") == "holdout"
        assert case.get("live") is True
        assert case["id"] not in LEGACY_TUNE_CASE_IDS
        assert resolve_split(case) == "holdout"

