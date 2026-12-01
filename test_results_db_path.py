"""结果查询库路径解析：与 experiments 目录库分开，不串库、不改测试隔离。"""
from pathlib import Path

import pytest

from results import DEFAULT_RESULTS_DB, experiment_results_row_count, resolve_results_db_path
from tools import make_result_tools


def test_explicit_results_db_path_wins(monkeypatch, tmp_path):
    target = tmp_path / "custom_results.db"
    monkeypatch.setenv("RESULTS_DB_PATH", str(target))
    monkeypatch.setenv("DB_PATH", str(tmp_path / "catalog.db"))
    assert resolve_results_db_path() == str(target)


def test_explicit_db_path_is_not_redirected_to_demo(monkeypatch, tmp_path):
    catalog = tmp_path / "catalog.db"
    monkeypatch.setenv("DB_PATH", str(catalog))
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    assert resolve_results_db_path() == str(catalog)


def test_unset_db_path_uses_demo_when_it_has_rows(monkeypatch):
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    rows = experiment_results_row_count(DEFAULT_RESULTS_DB)
    if not rows:
        pytest.skip("data/results_demo.db 不存在或没有 experiment_results 行")
    resolved = resolve_results_db_path().replace("\\", "/")
    assert resolved.endswith("data/results_demo.db") or resolved.endswith(DEFAULT_RESULTS_DB.replace("\\", "/"))


def test_probe_does_not_create_missing_file(tmp_path):
    missing = tmp_path / "no_such.db"
    assert experiment_results_row_count(str(missing)) is None
    assert not missing.exists()


def test_default_result_tools_can_read_demo_when_db_path_unset(monkeypatch):
    monkeypatch.delenv("DB_PATH", raising=False)
    monkeypatch.delenv("RESULTS_DB_PATH", raising=False)
    rows = experiment_results_row_count(DEFAULT_RESULTS_DB)
    if not rows:
        pytest.skip("data/results_demo.db 不存在或没有 experiment_results 行")
    tools = make_result_tools()
    out = tools["query_experiment_results"](
        task="mnist", nv=35, theta_ps=500, readout="I", condition="direct"
    )
    assert out["rows"][0]["mean"] == 74.4
    missing = tools["query_experiment_results"](task="santafe", nv=200)
    assert missing.get("error") == "no matching results"
