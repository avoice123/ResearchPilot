"""真实实验 CSV 导入、长表查询、方向感知的最佳/对比、API 与 Agent 工具（全部离线，使用 tests_fixtures 小文件）。"""
import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api import app
from csv_importer import UnsupportedCSVError, detect_noise_condition, import_results_csv, parse_results_csv
from db import init_db
from evaluate_agent import ScriptedClient
from results import available_values, best_results, compare_iq, condition_matches, higher_is_better, query_results
from tools import DEFAULT_TOOL_FUNCTIONS, run_agent
from agent_trace import TraceLogger

FIX = Path(__file__).with_name("tests_fixtures")
MNIST = FIX / "mnist_fixed_delay_summary.csv"
SF_20DB = FIX / "quantization_fixedT_process_SNR20dB" / "summary.csv"
SF_CLEAN = FIX / "quantization_fixedT_clean" / "summary.csv"


@pytest.fixture
def db():
    init_db()  # conftest 已把 DB_PATH 指向临时文件


def by_key(rows):
    return {(r["condition"], r["readout"], r["split"], r["metric"]): r["mean"] for r in rows}


def test_parse_mnist_summary():
    fmt, rows = parse_results_csv(MNIST)
    assert fmt == "mnist_fixed_delay"
    assert len(rows) == 8  # 2 行 × (masked/direct × I/IQ)
    first = by_key([r for r in rows if r["nv"] == 50])
    assert first[("masked", "I", None, "accuracy_pct")] == 80.0
    assert first[("masked", "IQ", None, "accuracy_pct")] == 81.5
    assert first[("direct", "IQ", None, "accuracy_pct")] == 75.0
    assert all(r["task"] == "mnist" and r["theta_ps"] in (350.0, 175.0) for r in rows)
    assert rows[0]["source_row"] == 2


def test_parse_santafe_summary_with_inf_bits_and_condition_from_path():
    fmt, rows = parse_results_csv(SF_20DB)
    assert fmt == "santafe_split_summary"
    conditions = {r["condition"] for r in rows}
    assert conditions == {"SNR20dB;bits=8", "SNR20dB;bits=Inf"}
    k = by_key(rows)
    assert k[("SNR20dB;bits=8", "IQ", "test", "nmse")] == pytest.approx(0.12)
    assert k[("SNR20dB;bits=Inf", "I", "val", "nmse")] == pytest.approx(0.18)
    assert k[("SNR20dB;bits=8", "I", "test", "nmse_expanded")] == pytest.approx(0.21)
    assert not any("delta" in r["metric"] for r in rows)
    r = next(r for r in rows if r["readout"] == "IQ" and r["split"] == "test" and r["metric"] == "nmse")
    assert r["std"] == pytest.approx(0.006) and r["n_seeds"] == 10
    assert len(rows) == 2 * 2 * 2 * 2  # 2 行 × I/IQ × val/test × (nmse, nmse_expanded)


def test_detect_noise_condition():
    assert detect_noise_condition(r"C:\x\quantization_fixedT_process_SNR20dB\summary.csv") == "SNR20dB"
    assert detect_noise_condition(r"C:\x\quantization_fixedT_clean\summary.csv") == "clean"
    assert detect_noise_condition("/x/paper_SNR12p5dB/a.csv") == "SNR12.5dB"
    assert detect_noise_condition("/x/cleaner/a.csv") is None


def test_explicit_condition_overrides_path():
    _, rows = parse_results_csv(SF_CLEAN, condition="myrun")
    assert {r["condition"] for r in rows} == {"myrun;bits=8"}


@pytest.mark.parametrize("name, message", [
    ("readout_per_mask.csv", "per_mask"),
    ("correlation_summary.csv", "ACF"),
    ("unknown.csv", "无法识别"),
])
def test_unsupported_formats_have_clear_errors(name, message):
    with pytest.raises(UnsupportedCSVError, match=message):
        parse_results_csv(FIX / name)


def test_task_mismatch_and_empty(tmp_path):
    with pytest.raises(UnsupportedCSVError, match="不一致"):
        parse_results_csv(MNIST, task="santafe")
    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(UnsupportedCSVError):
        parse_results_csv(empty)
    header_only = tmp_path / "h.csv"
    header_only.write_text(MNIST.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(UnsupportedCSVError, match="没有数据行"):
        parse_results_csv(header_only)


def test_bad_number_reports_row(tmp_path):
    bad = tmp_path / "mnist.csv"
    lines = MNIST.read_text(encoding="utf-8").splitlines()
    bad.write_text(lines[0] + "\n50,350,abc,1,2,3,0,0,0\n", encoding="utf-8")
    with pytest.raises(UnsupportedCSVError, match="第 2 行"):
        parse_results_csv(bad)


def test_reimport_is_idempotent(db):
    first = import_results_csv(MNIST)
    second = import_results_csv(MNIST)
    assert (first["inserted"], first["skipped_duplicates"]) == (8, 0)
    assert (second["inserted"], second["skipped_duplicates"]) == (0, 8)
    assert len(query_results(task="mnist")) == 8


def test_direction_aware_best(db):
    import_results_csv(MNIST)
    import_results_csv(SF_20DB)
    best_acc = best_results("mnist", "accuracy_pct")[0]
    assert best_acc["mean"] == 82.0 and best_acc["nv"] == 100  # 准确率取最大
    best_nmse = best_results("santafe", "nmse", split="test")[0]
    assert best_nmse["mean"] == pytest.approx(0.11)  # NMSE 取最小（IQ, bits=Inf）
    assert best_nmse["readout"] == "IQ" and best_nmse["condition"] == "SNR20dB;bits=Inf"
    assert higher_is_better("accuracy_pct") and not higher_is_better("nmse")
    with pytest.raises(ValueError):
        higher_is_better("unknown_metric")


def test_compare_iq_math(db):
    import_results_csv(MNIST)
    import_results_csv(SF_20DB)
    import_results_csv(SF_CLEAN)
    mnist = compare_iq("mnist", 50, 350, condition="masked")
    assert len(mnist) == 1
    assert mnist[0]["I"] == 80.0 and mnist[0]["IQ"] == 81.5
    assert mnist[0]["improvement"] == pytest.approx(1.5) and mnist[0]["iq_better"]
    worse = compare_iq("mnist", 100, 175, condition="masked")[0]
    assert worse["improvement"] == pytest.approx(-1.0) and not worse["iq_better"]

    sf = compare_iq("santafe", 50, 350, condition="SNR20dB;bits=8", metric="nmse", split="test")
    assert len(sf) == 1
    assert sf[0]["I"] == pytest.approx(0.22) and sf[0]["IQ"] == pytest.approx(0.12)
    assert sf[0]["improvement"] == pytest.approx(0.10)  # 越低越好：I - IQ
    assert sf[0]["relative_improvement_pct"] == pytest.approx(0.10 / 0.22 * 100)
    # 条件部分匹配：只写 clean 也能找到 clean;bits=8
    assert {c["condition"] for c in compare_iq("santafe", 50, 350, condition="clean")} == {"clean;bits=8"}


def test_condition_matching():
    assert condition_matches("SNR20dB;bits=8", "snr20db;BITS=8")
    assert condition_matches("SNR20dB;bits=8", "bits=8")
    assert not condition_matches("SNR20dB;bits=8", "clean")
    assert not condition_matches("masked", "direct")
    assert condition_matches("anything", None)


# ------------------------------------ API ------------------------------------
@pytest.fixture
def client():
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_api_import_and_query(client):
    r = client.post("/results/import-csv", json={"file_path": str(MNIST)})
    assert r.status_code == 200, r.text
    assert r.json()["inserted"] == 8
    assert client.post("/results/import-csv", json={"file_path": str(MNIST)}).json()["skipped_duplicates"] == 8
    rows = client.get("/results", params={"task": "mnist", "nv": 50, "readout": "IQ"}).json()
    assert {r["condition"] for r in rows} == {"masked", "direct"}
    cmp_ = client.get("/results/compare-iq", params={"task": "mnist", "nv": 50, "theta_ps": 350,
                                                      "condition": "masked"}).json()
    assert cmp_[0]["improvement"] == pytest.approx(1.5)
    best = client.get("/results/best", params={"task": "mnist", "metric": "accuracy_pct", "top_k": 2}).json()
    assert [b["mean"] for b in best] == [82.0, 81.5]
    assert client.get("/results/compare-iq", params={"task": "mnist", "nv": 999, "theta_ps": 1}).status_code == 404


def test_api_import_validation(client, tmp_path, monkeypatch):
    assert client.post("/results/import-csv", json={"file_path": str(FIX / "README.md")}).status_code == 422
    r = client.post("/results/import-csv", json={"file_path": str(tmp_path / "missing.csv")})
    assert r.status_code == 400 and r.json()["detail"] == "CSV file not found"
    r = client.post("/results/import-csv", json={"file_path": str(FIX / "readout_per_mask.csv")})
    assert r.status_code == 422 and "summary" in r.json()["detail"]
    assert client.post("/results/import-csv", json={"file_path": str(MNIST), "task": "bad"}).status_code == 422
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("IMPORT_ALLOWED_DIR", str(allowed))
    r = client.post("/results/import-csv", json={"file_path": str(MNIST)})
    assert r.status_code == 400 and "outside the allowed directory" in r.json()["detail"]
    inside = allowed / "m.csv"
    shutil.copy(MNIST, inside)
    assert client.post("/results/import-csv", json={"file_path": str(inside)}).status_code == 200


def test_api_query_validation(client):
    assert client.get("/results", params={"metric": "bogus"}).status_code == 422
    assert client.get("/results", params={"split": "train"}).status_code == 422
    assert client.get("/results/best", params={"task": "mnist"}).status_code == 422  # 缺 metric
    assert client.get("/results/compare-iq", params={"task": "mnist", "nv": 0, "theta_ps": 350}).status_code == 422


# ---------------------------------- Agent 工具 ----------------------------------
def test_agent_calls_compare_tool(db, tmp_path):
    import_results_csv(MNIST)
    client = ScriptedClient([
        {"tool_calls": [{"name": "compare_iq_readout",
                         "arguments": {"task": "mnist", "nv": 50, "theta_ps": 350, "condition": "masked"}}]},
        {"content": "IQ 比 I 高 1.5 个百分点。"},
    ])
    result = run_agent("Nv=50 时 IQ 比 I 好多少", client=client, tool_functions=DEFAULT_TOOL_FUNCTIONS,
                       trace_logger=TraceLogger(path=tmp_path / "t.jsonl", max_chars=100000))
    step = result["trace"][0]
    assert step["tool"] == "compare_iq_readout" and step["status"] == "ok"
    payload = json.loads(client_tool_result(tmp_path))
    assert payload["comparisons"][0]["improvement"] == pytest.approx(1.5)


def client_tool_result(tmp_path):
    events = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text(encoding="utf-8").splitlines()]
    return next(e["result_summary"] for e in events if e["event_type"] == "tool_result")


def test_result_tools_validate_arguments(db):
    tools = DEFAULT_TOOL_FUNCTIONS
    with pytest.raises(ValueError):
        tools["query_experiment_results"](task="cifar")
    assert tools["query_experiment_results"](task="mnist", nv=12345)["error"] == "no matching results"
    with pytest.raises(TypeError):
        tools["find_best_results"](task="mnist", db_path="/etc/passwd")  # 模型无法注入数据库路径


def test_no_match_returns_available_values_hint(db):
    """查不到时把库里实际有的 theta/条件/划分告诉模型，而不是只回一个 error。"""
    import_results_csv(MNIST)
    import_results_csv(SF_20DB)
    tools = DEFAULT_TOOL_FUNCTIONS
    miss = tools["compare_iq_readout"](task="mnist", nv=50, theta_ps=100)  # 库里 Nv=50 只有 350 ps
    assert miss["error"] == "no matching I/IQ result pair"
    assert miss["available"]["scope"] == "task=mnist, nv=50"
    assert miss["available"]["theta_ps"] == [350.0]
    assert miss["available"]["condition"] == ["direct", "masked"]
    assert miss["available"]["nv"] == [50, 100]
    assert "available" in miss["hint"]
    # nv 也不存在：退回整个任务的取值
    q = tools["query_experiment_results"](task="mnist", nv=12345)
    assert q["error"] == "no matching results" and q["available"]["scope"] == "task=mnist"
    assert q["available"]["nv"] == [50, 100] and q["available"]["theta_ps"] == [175.0, 350.0]
    sf = tools["compare_iq_readout"](task="santafe", nv=50, condition="clean")
    assert set(sf["available"]["condition"]) == {"SNR20dB;bits=8", "SNR20dB;bits=Inf"}
    assert sf["available"]["split"] == ["test", "val"]
    best = tools["find_best_results"](task="mnist", condition="nonexistent")
    assert best["error"] == "no matching results" and best["available"]["condition"] == ["direct", "masked"]
    assert available_values("santafe", nv=50, metric="nmse")["split"] == ["test", "val"]


def test_compare_without_theta_returns_all_pairs(db):
    """不给 theta / 条件 / 划分时，返回该 Nv 下所有 I/IQ 对，每条带 theta_ps。"""
    import_results_csv(MNIST)
    import_results_csv(SF_20DB)
    tools = DEFAULT_TOOL_FUNCTIONS
    res = tools["compare_iq_readout"](task="mnist", nv=50)
    assert res["count"] == 2 and res["total_pairs"] == 2 and res["truncated"] is False
    by_cond = {c["condition"]: c for c in res["comparisons"]}
    assert set(by_cond) == {"masked", "direct"}
    assert by_cond["masked"]["theta_ps"] == 350.0 and by_cond["masked"]["improvement"] == pytest.approx(1.5)
    sf = tools["compare_iq_readout"](task="santafe", nv=50)
    assert sf["count"] == 4  # (bits=8, bits=Inf) × (val, test)，只比 nmse
    assert {(c["condition"], c["split"]) for c in sf["comparisons"]} == {
        ("SNR20dB;bits=8", "val"), ("SNR20dB;bits=8", "test"),
        ("SNR20dB;bits=Inf", "val"), ("SNR20dB;bits=Inf", "test")}
    assert all(c["metric"] == "nmse" and c["theta_ps"] == 350.0 for c in sf["comparisons"])
    # 只给 split 也行
    assert {c["split"] for c in tools["compare_iq_readout"](task="santafe", nv=50, split="test")["comparisons"]} == {"test"}
    # theta 不再是必填参数，模型只给 task + nv 时不会被参数校验拦下
    from tools import parse_tool_arguments
    assert parse_tool_arguments("compare_iq_readout", '{"task": "mnist", "nv": 50}') == {"task": "mnist", "nv": 50}
    # results.compare_iq 本身：不给 theta 时取数据里的 theta
    assert {c["theta_ps"] for c in compare_iq("mnist", 100)} == {175.0}


def test_compare_without_theta_is_capped(db, monkeypatch):
    import tools as tools_mod
    import_results_csv(SF_20DB)
    monkeypatch.setattr(tools_mod, "_COMPARE_LIMIT", 3)
    res = tools_mod.make_result_tools()["compare_iq_readout"](task="santafe", nv=50)
    assert res["count"] == 3 and res["total_pairs"] == 4 and res["truncated"] is True
    assert len(res["comparisons"]) == 3


def test_comparison_8bit_uses_process_noise_column(db):
    _, rows = parse_results_csv(FIX / "quantization_fixedT_process_SNR20dB" / "comparison_8bit.csv")
    assert {r["condition"] for r in rows} == {"clean;bits=Inf", "SNR20dB;bits=8"}
    # 与 summary.csv 里相同的测量值不会重复入库
    import_results_csv(SF_20DB)
    summary = import_results_csv(FIX / "quantization_fixedT_process_SNR20dB" / "comparison_8bit.csv")
    assert summary["skipped_duplicates"] == 4 and summary["inserted"] == 4


def test_noise_summary_val_test_and_noise_case():
    fmt, rows = parse_results_csv(FIX / "paper_SNR20dB" / "paper_noise_summary.csv")
    assert fmt == "santafe_noise_summary"
    k = by_key(rows)
    assert k[("clean", "I", "val", "nmse")] == pytest.approx(0.17)
    assert k[("SNR20dB", "IQ", "test", "nmse")] == pytest.approx(0.06)
    assert rows[0]["n_seeds"] == 10


def test_readout_summary_nv_theta_from_path():
    fmt, rows = parse_results_csv(FIX / "SantaFe_readout_ablation_Nv50_theta350" / "readout_summary.csv")
    assert fmt == "santafe_readout_summary"
    assert {(r["nv"], r["theta_ps"]) for r in rows} == {(50, 350.0)}
    assert {r["readout"] for r in rows} == {"I", "I_A"}
