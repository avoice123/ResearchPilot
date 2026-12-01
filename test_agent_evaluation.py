"""新版 Agent 评测指标的单元测试（全部离线）。"""
import json
from collections import Counter

import pytest

import evaluate_agent
from evaluate_agent import compute_metrics, evaluate_agent as run_eval, score_case


def fake_result(tools, answer="ok", statuses=None):
    statuses = statuses or ["ok"] * len(tools)
    return {"answer": answer, "status": "completed", "rounds": len(tools) + 1,
            "trace": [{"tool": t, "status": s} for t, s in zip(tools, statuses)]}


def test_precision_recall_use_multiset_and_handle_duplicates():
    case = {"question": "q", "expected_tools": ["A"]}
    r = score_case(case, fake_result(["A", "A"]), None, 1.0)
    assert r["matched_calls"] == 1
    assert r["precision"] == 0.5 and r["recall"] == 1.0
    assert r["success"] is False and "unnecessary_tool" in r["failure_reasons"]


def test_duplicates_allowed_when_case_says_so():
    case = {"question": "q", "expected_tools": ["A"], "allow_extra_tools": True}
    assert score_case(case, fake_result(["A", "A"]), None, 1.0)["success"] is True


def test_no_tool_task():
    case = {"question": "hi", "expected_tools": []}
    ok = score_case(case, fake_result([]), None, 1.0)
    assert ok["success"] and ok["exact_sequence"] and ok["precision"] == 1.0 and ok["recall"] == 1.0
    bad = score_case(case, fake_result(["A"]), None, 1.0)
    assert not bad["success"] and bad["precision"] == 0.0 and "unnecessary_tool" in bad["failure_reasons"]


def test_wrong_order_detected():
    case = {"question": "q", "expected_tools": ["A", "B"], "require_exact_sequence": True}
    r = score_case(case, fake_result(["B", "A"]), None, 1.0)
    assert r["recall"] == 1.0 and r["precision"] == 1.0
    assert not r["exact_sequence"] and "wrong_order" in r["failure_reasons"]


def test_no_exception_is_not_success_when_answer_wrong():
    case = {"question": "q", "expected_tools": ["A"], "answer_must_contain": ["0.89"]}
    r = score_case(case, fake_result(["A"], answer="0.80"), None, 1.0)
    assert r["status"] == "completed" and r["tool_errors"] == 0
    assert not r["success"] and r["failure_reasons"] == ["wrong_answer"]


def test_failure_types_are_distinguished():
    case = {"question": "q", "expected_tools": ["A"]}
    from tools import MaxRoundsExceededError, ModelRequestError
    assert score_case(case, None, ModelRequestError("x"), 1.0)["error_type"] == "model_request_error"
    assert score_case(case, None, MaxRoundsExceededError("x"), 1.0)["error_type"] == "max_rounds_exceeded"
    assert score_case(case, None, KeyError("x"), 1.0)["error_type"] == "unexpected_error"
    tool_err = score_case(case, fake_result(["A"], statuses=["error"]), None, 1.0)
    assert tool_err["tool_errors"] == 1 and tool_err["success"]  # 工具失败但模型如实处理：可以算成功


def test_compute_metrics_definitions():
    records = [
        score_case({"question": "1", "expected_tools": ["A"]}, fake_result(["A"]), None, 10),
        score_case({"question": "2", "expected_tools": ["A", "B"]}, fake_result(["A"]), None, 20),
        score_case({"question": "3", "expected_tools": []}, fake_result(["C"]), None, 30),
    ]
    m = compute_metrics(records)
    assert m["task_success_rate"] == pytest.approx(1 / 3)
    assert m["tool_selection_precision"] == pytest.approx(2 / 3)   # 命中 2 / 实际 3
    assert m["tool_selection_recall"] == pytest.approx(2 / 3)      # 命中 2 / 预期 3
    assert m["exact_sequence_accuracy"] == pytest.approx(1 / 3)
    assert m["avg_tool_calls"] == pytest.approx(1.0)
    assert m["avg_latency_ms"] == pytest.approx(20.0)


def test_dataset_covers_required_categories():
    cases = evaluate_agent.load_cases()
    assert len(cases) >= 10
    categories = {c["category"] for c in cases}
    required = {"single_tool", "multi_tool", "no_tool", "tool_order", "nonexistent_id", "bad_arguments",
                "tool_exception", "unanswerable", "extra_call", "multi_turn"}
    assert required <= categories


def test_mock_evaluation_end_to_end(tmp_path):
    """真正跑一遍 run_agent（脚本化模型 + 假工具），检查每条用例的判定符合剧本预期。"""
    cases = evaluate_agent.load_cases()
    runner = evaluate_agent.make_mock_runner(tmp_path / "trace.jsonl")
    metrics, records = run_eval(cases, runner=runner, verbose=False)
    by_id = {r["id"]: r for r in records}

    # 剧本里故意做错的用例必须被判为失败，并给出正确的失败原因
    assert "wrong_order" in by_id["wrong_tool_order"]["failure_reasons"]
    assert "unnecessary_tool" in by_id["unnecessary_extra_call"]["failure_reasons"]
    assert by_id["wrong_final_answer"]["failure_reasons"] == ["wrong_answer"]
    assert by_id["model_request_failure"]["error_type"] == "model_request_error"
    assert by_id["model_request_failure"]["actual_tools"] == ["find_experiment_by_id"]
    assert by_id["max_rounds_loop"]["error_type"] == "max_rounds_exceeded"
    # 正常/异常处理得当的用例应当成功
    for case_id in ["single_tool_by_id", "single_tool_by_params", "knowledge_lookup", "multi_tool_ordered",
                    "no_tool_greeting", "nonexistent_experiment", "bad_arguments_then_retry",
                    "bad_argument_type", "tool_exception", "unanswerable", "multi_turn_followup"]:
        assert by_id[case_id]["success"], (case_id, by_id[case_id]["failure_reasons"])
    assert by_id["tool_exception"]["tool_errors"] == 1
    assert by_id["bad_argument_type"]["tool_statuses"] == ["invalid_arguments"]

    for case_id in ["results_compare_iq_mnist", "results_santafe_query", "results_best_mnist",
                    "results_missing_params"]:
        assert by_id[case_id]["success"], (case_id, by_id[case_id]["failure_reasons"])
        assert by_id[case_id]["tool_statuses"] == ["ok"]
    # 旧 20 题基线必须保持 15/20；新增 holdout 另行统计，不能混进旧基线
    legacy_ids = [
        "single_tool_by_id", "single_tool_by_params", "knowledge_lookup", "multi_tool_ordered",
        "wrong_tool_order", "no_tool_greeting", "nonexistent_experiment", "bad_arguments_then_retry",
        "bad_argument_type", "tool_exception", "unanswerable", "unnecessary_extra_call",
        "multi_turn_followup", "wrong_final_answer", "model_request_failure", "max_rounds_loop",
        "results_compare_iq_mnist", "results_santafe_query", "results_best_mnist", "results_missing_params",
    ]
    legacy = [r for r in records if r["id"] in legacy_ids]
    assert len(legacy) == 20
    assert sum(r["success"] for r in legacy) == 15
    assert sum(r["success"] for r in legacy) / 20 == pytest.approx(15 / 20)
    holdout = [r for r in records if r["id"].startswith("holdout_")]
    assert holdout and all(r["split"] == "holdout" for r in holdout)
    # 每个任务都写入了 trace 文件，且 task_id 唯一
    task_ids = [json.loads(l)["task_id"] for l in (tmp_path / "trace.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(set(task_ids)) == len(cases)
    assert Counter(r["task_id"] for r in records).most_common(1)[0][1] == 1

    json_path, md_path = evaluate_agent.write_report(metrics, records, "mock", tmp_path / "reports")
    assert json.loads(json_path.read_text(encoding="utf-8"))["metrics"]["total"] == len(cases)
    assert "失败案例" in md_path.read_text(encoding="utf-8")
