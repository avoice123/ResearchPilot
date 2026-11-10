"""界面辅助逻辑与 Streamlit 页面冒烟测试（全部离线，不调用真实模型）。"""
from pathlib import Path

import pytest

from csv_importer import import_results_csv
from results import create_results_table
from tools import run_agent, make_result_tools
from agent_trace import TraceLogger
import ui_helpers as uh

FIX = Path(__file__).parent / "tests_fixtures"
MNIST = FIX / "mnist_fixed_delay_summary.csv"
SF_20DB = FIX / "quantization_fixedT_process_SNR20dB" / "summary.csv"


@pytest.fixture
def demo_db(tmp_path):
    db = str(tmp_path / "ui_demo.db")
    create_results_table(db)
    import_results_csv(MNIST, db_path=db)
    import_results_csv(SF_20DB, db_path=db)
    return db


def test_filter_options_cascade(demo_db):
    opts = uh.filter_options("mnist", demo_db)
    assert opts["nv"] == [50, 100]
    sub = uh.filter_options("mnist", demo_db, nv=50, theta_ps=350.0)
    assert sub["theta_ps"] == [350.0]
    assert sub["condition"] == ["direct", "masked"] and sub["split"] == [None]
    sf = uh.filter_options("santafe", demo_db, nv=50, theta_ps=350.0)
    assert sf["split"] == ["val", "test"] and "SNR20dB;bits=8" in sf["condition"]


def test_improvement_text_direction():
    acc = {"metric": "accuracy_pct", "higher_is_better": True, "I": 90.42, "IQ": 90.88,
           "improvement": 0.46, "relative_improvement_pct": 0.51}
    assert "IQ 比 I 高 0.46 个百分点" in uh.improvement_text(acc) and "IQ 更好" in uh.improvement_text(acc)
    nmse = {"metric": "nmse", "higher_is_better": False, "I": 0.2, "IQ": 0.05,
            "improvement": 0.15, "relative_improvement_pct": 75.0}
    text = uh.improvement_text(nmse)
    assert "越低越好" in text and "IQ 比 I 低 0.15" in text and "75.0%" in text and "IQ 更好" in text
    worse = dict(nmse, IQ=0.3, improvement=-0.1, relative_improvement_pct=-50.0)
    assert "I 更好" in uh.improvement_text(worse)


def test_run_compare_exact_condition(demo_db):
    comps = uh.run_compare("santafe", 50, 350.0, "SNR20dB;bits=8", "test", demo_db)
    assert comps and all(c["condition"] == "SNR20dB;bits=8" and c["split"] == "test" for c in comps)
    mn = uh.run_compare("mnist", 50, 350.0, "masked", None, demo_db)
    assert len(mn) == 1 and mn[0]["I"] == pytest.approx(80.0) and mn[0]["IQ"] == pytest.approx(81.5)
    assert uh.chart_data(mn) == {"读出": ["I", "IQ"], "值": [80.0, 81.5], "组": ["accuracy_pct"] * 2}


def test_validate_csv_path(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="请填写"):
        uh.validate_csv_path("  ")
    with pytest.raises(ValueError, match=r"\.csv"):
        uh.validate_csv_path(str(tmp_path / "a.mat"))
    with pytest.raises(ValueError, match="不存在"):
        uh.validate_csv_path(str(tmp_path / "missing.csv"))
    assert uh.validate_csv_path(f'"{MNIST}"') == MNIST.resolve()
    monkeypatch.setenv("IMPORT_ALLOWED_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="允许导入的目录"):
        uh.validate_csv_path(str(MNIST))


def test_save_upload_sanitizes_name(tmp_path):
    p = uh.save_upload("../../evil name.csv", b"a,b\n", upload_dir=tmp_path)
    assert p.parent == tmp_path and p.name == "evil_name.csv" and p.read_bytes() == b"a,b\n"
    with pytest.raises(ValueError):
        uh.save_upload("x.exe", b"", upload_dir=tmp_path)


def test_default_db_path(monkeypatch):
    monkeypatch.delenv("DB_PATH", raising=False)
    assert uh.default_db_path().replace("\\", "/").endswith("data/results_demo.db")


def test_offline_client_runs_real_tools_and_trace(demo_db, tmp_path):
    tracer = TraceLogger(path=tmp_path / "t.jsonl", max_chars=100000)
    result = run_agent("Nv=50 时 IQ 比 I 好多少？", client=uh.OfflineDemoClient(),
                       tool_functions=make_result_tools(demo_db), trace_logger=tracer)
    assert "离线演示" in result["answer"] and "81.5" in result["answer"]
    rows = uh.trace_rows(tracer.events)
    assert len(rows) == 1 and rows[0]["工具"] == "compare_iq_readout" and rows[0]["状态"] == "ok"
    assert rows[0]["参数"]["nv"] == 50 and rows[0]["耗时 ms"] is not None
    best = run_agent("哪组 MNIST 参数最好", client=uh.OfflineDemoClient(),
                     tool_functions=make_result_tools(demo_db), trace_logger=TraceLogger(path=tmp_path / "t.jsonl"))
    assert best["trace"][0]["tool"] == "find_best_results"
    sf = uh._offline_plan("santafe 20dB 下 8bit IQ test NMSE")
    assert sf["arguments"]["condition"] == "SNR20dB;bits=8" and sf["arguments"]["split"] == "test"


# ---------------------------------------------------------------- Streamlit AppTest
streamlit_testing = pytest.importorskip("streamlit.testing.v1")


def _app(monkeypatch, db):
    monkeypatch.setenv("DB_PATH", db)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    at = streamlit_testing.AppTest.from_file(str(Path(__file__).parent / "ui_app.py"), default_timeout=30)
    return at.run()


def test_app_compare_tab_renders(demo_db, monkeypatch):
    at = _app(monkeypatch, demo_db)
    assert not at.exception
    at.selectbox(key="cmp_cond").select("masked").run()
    text = " ".join(m.value for m in at.markdown)
    assert "I = 80" in text and "IQ = 81.5" in text and "IQ 更好" in text
    assert any("未配置" in w.value for w in at.sidebar.warning)


def test_app_offline_agent(demo_db, monkeypatch):
    at = _app(monkeypatch, demo_db)
    assert at.toggle[0].value is True  # 没有 Key 时默认离线演示
    at.button(key="agent_ask").click().run()
    assert not at.exception
    assert any("离线演示模板回答" in m.value for m in at.markdown)
