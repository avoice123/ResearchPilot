"""可控优化实验：默认 mock、禁止暗花额度、分组报告、审核门闩、不改标准答案、版本可追溯。"""
import json
from pathlib import Path

import pytest

import optimize_experiment as opt
from tools import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION


def _tiny_cases():
    return [
        {
            "id": "tune_ok",
            "split": "tune",
            "question": "hello",
            "expected_tools": [],
            "answer_must_contain": ["ok"],
            "mock": {"responses": [{"content": "ok"}]},
        },
        {
            "id": "holdout_ok",
            "split": "holdout",
            "question": "hold",
            "expected_tools": [],
            "answer_must_contain": ["ok"],
            "mock": {"responses": [{"content": "ok"}]},
        },
    ]


def _write_cases(path: Path, cases=None) -> Path:
    path.write_text(json.dumps(cases or _tiny_cases(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _write_baseline(dir_path: Path) -> Path:
    path = dir_path / "baseline.json"
    path.write_text(
        json.dumps(
            {
                "id": "baseline_test",
                "kind": "baseline",
                "prompt_version": "baseline-test",
                "use_production": True,
                "authored_by": "repository default",
                "target_splits": ["tune"],
                "do_not_target_splits": ["holdout"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def _write_candidate(dir_path: Path, *, prompt=None, target_splits=None) -> Path:
    path = dir_path / "candidate.json"
    prompt_path = dir_path / "candidate.prompt.txt"
    prompt_path.write_text(prompt or (SYSTEM_PROMPT + "\n11. CANDIDATE_MARKER_UNIQUE\n"), encoding="utf-8")
    path.write_text(
        json.dumps(
            {
                "id": "candidate_test",
                "kind": "candidate",
                "prompt_version": "candidate-test",
                "prompt_file": "candidate.prompt.txt",
                "authored_by": "human",
                "rationale": "单元测试用的人工候选，只在调优集上验证流程。",
                "target_splits": target_splits or ["tune"],
                "do_not_target_splits": ["holdout"],
                "tool_description_overrides": {
                    "find_experiment_by_id": "测试用的候选工具描述 CANDIDATE_TOOL_MARKER"
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return path


def test_default_compare_mode_is_mock():
    import inspect
    sig = inspect.signature(opt.compare_experiments)
    assert sig.parameters["mode"].default == "mock"
    assert opt.ensure_mock_mode("mock") == "mock"
    assert opt.ensure_mock_mode("MOCK") == "mock"


def test_non_live_modes_do_not_call_real_model(monkeypatch, tmp_path):
    called = {"live": 0, "client": 0}

    def boom_live(*args, **kwargs):
        called["live"] += 1
        raise AssertionError("未显式 live 不应构建 live runner")

    monkeypatch.setattr("evaluate_agent.make_live_runner", boom_live)
    import llm_service
    real_client = llm_service.get_client

    def guarded_client(*args, **kwargs):
        called["client"] += 1
        raise AssertionError("不应创建真实模型客户端")

    guarded_client.cache_clear = real_client.cache_clear
    monkeypatch.setattr(llm_service, "get_client", guarded_client)

    assert opt.resolve_experiment_mode(None) == "mock"
    assert opt.resolve_experiment_mode("mock") == "mock"
    with pytest.raises(opt.LiveModeNotAuthorizedError):
        opt.resolve_experiment_mode("prod")
    with pytest.raises(opt.LiveModeNotAuthorizedError):
        opt.build_experiment_runner("yes")
    # 不带 --mode live 的对照不会去构建 live runner
    opt.compare_experiments(
        _write_baseline(tmp_path),
        _write_candidate(tmp_path),
        mode="mock",
        cases_path=_write_cases(tmp_path / "cases.json"),
        report_dir=tmp_path / "reports",
        versions_dir=tmp_path / "versions",
        registry_path=tmp_path / "registry.json",
        trace_path=str(tmp_path / "trace.jsonl"),
    )
    assert called["live"] == 0
    assert called["client"] == 0
    assert opt.resolve_experiment_mode("live") == "live"


def test_compare_reports_tune_and_holdout_separately_and_stores_versions(tmp_path):
    cases_path = _write_cases(tmp_path / "cases.json")
    baseline = _write_baseline(tmp_path)
    candidate = _write_candidate(tmp_path)
    before = opt.cases_fingerprint(cases_path)

    result = opt.compare_experiments(
        baseline,
        candidate,
        mode="mock",
        cases_path=cases_path,
        report_dir=tmp_path / "reports",
        versions_dir=tmp_path / "versions",
        registry_path=tmp_path / "registry.json",
        trace_path=str(tmp_path / "trace.jsonl"),
    )

    assert result["mode"] == "mock"
    assert result["adopted"] is False
    b_split = result["baseline"]["metrics"]["metrics_by_split"]
    c_split = result["candidate"]["metrics"]["metrics_by_split"]
    assert b_split["tune"]["total"] == 1
    assert b_split["holdout"]["total"] == 1
    assert c_split["tune"]["total"] == 1
    assert c_split["holdout"]["total"] == 1
    assert b_split["tune"]["case_ids"] == ["tune_ok"]
    assert b_split["holdout"]["case_ids"] == ["holdout_ok"]

    report = json.loads(Path(result["json_path"]).read_text(encoding="utf-8"))
    md = Path(result["md_path"]).read_text(encoding="utf-8")
    assert report["mode"] == "mock"
    assert report["adopted"] is False
    assert report["adoption_status"] == "not_adopted"
    assert "不是 Qwen 准确率" in report["disclaimer"]
    assert "不是 Qwen 准确率" in md
    assert "不能写成质量提升" in md
    assert "holdout（仅报告，不据此改候选）" in md
    assert report["comparison"]["cost"]["baseline"] == "unknown"
    assert report["comparison"]["cost"]["candidate"] == "unknown"
    assert "Qwen 准确率" not in md.split("不是 Qwen 准确率")[0]  # 标题不把 mock 写成准确率

    after = opt.cases_fingerprint(cases_path)
    assert after == before

    assert (tmp_path / "registry.json").exists()
    stored = opt.list_versions(tmp_path / "registry.json")
    ids = {item["id"] for item in stored}
    assert "baseline_test" in ids
    assert "candidate_test" in ids
    cand_ver = next(item for item in stored if item["id"] == "candidate_test")
    reloaded = opt.load_stored_version(cand_ver["version_id"], versions_dir=tmp_path / "versions")
    assert "CANDIDATE_MARKER_UNIQUE" in reloaded["prompt"]
    assert reloaded["prompt_sha256"] == cand_ver["prompt_sha256"]
    assert SYSTEM_PROMPT_VERSION == "researchpilot-system-2.1"


def test_adopt_without_review_is_rejected(tmp_path):
    candidate = _write_candidate(tmp_path)
    with pytest.raises(opt.AdoptionRejected, match="审核人"):
        opt.adopt_candidate(
            candidate,
            reviewer="",
            report_path=tmp_path / "missing.md",
            rationale="测试",
            registry_path=tmp_path / "registry.json",
        )
    with pytest.raises(opt.AdoptionRejected, match="对照报告不存在"):
        opt.adopt_candidate(
            candidate,
            reviewer="tester",
            report_path=tmp_path / "missing.md",
            rationale="看起来不错",
            registry_path=tmp_path / "registry.json",
        )
    with pytest.raises(opt.AdoptionRejected, match="审核理由"):
        report = tmp_path / "report.md"
        report.write_text("dummy", encoding="utf-8")
        opt.adopt_candidate(
            candidate,
            reviewer="tester",
            report_path=report,
            rationale="  ",
            registry_path=tmp_path / "registry.json",
        )
    assert SYSTEM_PROMPT_VERSION == "researchpilot-system-2.1"
    assert "CANDIDATE_MARKER_UNIQUE" not in SYSTEM_PROMPT


def test_adopt_with_review_still_does_not_switch_production(tmp_path):
    candidate = _write_candidate(tmp_path)
    report = tmp_path / "report.md"
    report.write_text("mock 对照，不是质量提升", encoding="utf-8")
    before = SYSTEM_PROMPT
    record = opt.adopt_candidate(
        candidate,
        reviewer="shuai",
        report_path=report,
        rationale="仅记录审核，不切换生产配置",
        apply_production=False,
        registry_path=tmp_path / "registry.json",
    )
    assert record["applied"] is False
    assert record["status"] == "reviewed_not_applied"
    assert record["reviewer"] == "shuai"
    assert SYSTEM_PROMPT == before
    assert SYSTEM_PROMPT_VERSION == "researchpilot-system-2.1"

    with pytest.raises(opt.AdoptionRejected, match="不会把候选写入"):
        opt.adopt_candidate(
            candidate,
            reviewer="shuai",
            report_path=report,
            rationale="即使请求 apply 也不能改生产",
            apply_production=True,
            registry_path=tmp_path / "registry.json",
        )
    assert SYSTEM_PROMPT == before
    assert SYSTEM_PROMPT_VERSION == "researchpilot-system-2.1"
    registry = opt.load_registry(tmp_path / "registry.json")
    assert registry["production"]["applied_from_experiment"] is None
    assert any(item["status"] == "rejected_apply_production" for item in registry["adoptions"])


def test_compare_does_not_rewrite_gold_answers(tmp_path):
    original = _tiny_cases()
    # 故意放一个「错误答案」金标，实验不得把它改对
    original[0]["answer_must_contain"] = ["ok"]
    cases_path = _write_cases(tmp_path / "cases.json", original)
    raw_before = cases_path.read_text(encoding="utf-8")
    opt.compare_experiments(
        _write_baseline(tmp_path),
        _write_candidate(tmp_path),
        mode="mock",
        cases_path=cases_path,
        report_dir=tmp_path / "reports",
        versions_dir=tmp_path / "versions",
        registry_path=tmp_path / "registry.json",
        trace_path=str(tmp_path / "trace.jsonl"),
    )
    assert cases_path.read_text(encoding="utf-8") == raw_before
    loaded = json.loads(cases_path.read_text(encoding="utf-8"))
    assert loaded[0]["answer_must_contain"] == ["ok"]
    assert not hasattr(opt, "update_expected_answers")
    assert not hasattr(opt, "rewrite_gold")


def test_candidate_cannot_declare_holdout_as_target(tmp_path):
    cases_path = _write_cases(tmp_path / "cases.json")
    with pytest.raises(opt.ExperimentError, match="holdout"):
        opt.compare_experiments(
            _write_baseline(tmp_path),
            _write_candidate(tmp_path, target_splits=["tune", "holdout"]),
            mode="mock",
            cases_path=cases_path,
            report_dir=tmp_path / "reports",
            versions_dir=tmp_path / "versions",
            registry_path=tmp_path / "registry.json",
        )


def test_cli_compare_defaults_to_mock(tmp_path):
    cases_path = _write_cases(tmp_path / "cases.json")
    baseline = _write_baseline(tmp_path)
    candidate = _write_candidate(tmp_path)
    result = opt.main([
        "compare",
        "--baseline", str(baseline),
        "--candidate", str(candidate),
        "--cases", str(cases_path),
        "--report-dir", str(tmp_path / "reports"),
        "--versions-dir", str(tmp_path / "versions"),
        "--registry", str(tmp_path / "registry.json"),
        "--trace-path", str(tmp_path / "trace.jsonl"),
    ])
    assert result["mode"] == "mock"


def test_explicit_live_compare_excludes_unspecified_with_patched_runner(monkeypatch, tmp_path):
    seen = {"ids": []}
    called = {"live": 0, "client": 0}

    def fake_live(system_prompt=None, tool_schemas=None):
        called["live"] += 1

        def runner(case):
            seen["ids"].append(case["id"])
            return {"answer": "ok", "trace": [], "status": "completed", "task_id": "t", "rounds": 1}
        runner.last_tracer = None
        return runner

    monkeypatch.setattr(opt, "make_live_runner", fake_live)
    monkeypatch.setattr("evaluate_agent.make_live_runner", fake_live)
    import llm_service
    real_client = llm_service.get_client

    def guarded_client(*args, **kwargs):
        called["client"] += 1
        raise AssertionError("测试里不应创建真实模型客户端")

    guarded_client.cache_clear = real_client.cache_clear
    monkeypatch.setattr(llm_service, "get_client", guarded_client)

    # 用仓库真实题集，确认 live 默认排除 3 道 unspecified
    result = opt.main([
        "compare",
        "--mode", "live",
        "--baseline", str(_write_baseline(tmp_path)),
        "--candidate", str(_write_candidate(tmp_path)),
        "--report-dir", str(tmp_path / "reports"),
        "--versions-dir", str(tmp_path / "versions"),
        "--registry", str(tmp_path / "registry.json"),
    ])
    assert result["mode"] == "live"
    assert called["live"] >= 1
    assert called["client"] == 0
    # baseline + candidate 各跑一遍 15 题
    assert len(seen["ids"]) == 30
    assert seen["ids"].count("no_tool_greeting") == 0
    assert seen["ids"].count("unanswerable") == 0
    assert seen["ids"].count("multi_turn_followup") == 0
    assert result["baseline"]["metrics"]["total"] == 15
    assert result["candidate"]["metrics"]["total"] == 15
    assert result["baseline"]["metrics"]["metrics_by_split"]["tune"]["total"] == 5
    assert result["baseline"]["metrics"]["metrics_by_split"]["holdout"]["total"] == 10
    assert result["baseline"]["metrics"]["metrics_by_split"]["unspecified"] is None
