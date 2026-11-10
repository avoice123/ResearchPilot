"""后端工程化相关测试：Lifespan 建表、参数校验、安全的文件路径、统一异常处理。"""
import sqlite3

import pytest
from fastapi.testclient import TestClient
from scipy.io import savemat

import api
from api import app


@pytest.fixture
def client():
    # with 语句会触发 lifespan：启动时 init_db() 在临时数据库中建表
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def mat_files(tmp_path):
    state, result = tmp_path / "state.mat", tmp_path / "result.mat"
    savemat(str(state), {"KF": 15530000000, "KINJ": 12430000000})
    savemat(str(result), {"ACC_I": 0.90, "ACC_IQ": 0.89, "ACC_P": 0.88})
    return state, result


def test_lifespan_initializes_empty_database(client, tmp_path):
    response = client.get("/experiments")
    assert response.status_code == 200
    assert response.json() == []
    assert (tmp_path / "test_research_pilot.db").exists()


def test_import_query_and_analysis_flow(client, mat_files):
    state, result = mat_files
    r = client.post("/experiments/import", json={"state_file": str(state), "result_file": str(result)})
    assert r.status_code == 200
    exp_id = r.json()["id"]
    # 重复导入按 KF+KINJ 去重
    again = client.post("/experiments/import", json={"state_file": str(state), "result_file": str(result)})
    assert again.json()["id"] == exp_id
    assert client.get(f"/experiments/{exp_id}").json()["acc_iq"] == pytest.approx(0.89)
    analysis = client.get(f"/experiments/{exp_id}/analysis").json()
    assert analysis["best_readout"] == "I" and analysis["best_acc"] == pytest.approx(0.90)
    best = client.get("/analysis/best", params={"metric": "acc_iq"}).json()
    assert best["best_id"] == exp_id and best["metric"] == "acc_iq"
    by_params = client.get("/experiments/by-params", params={"kf": 15530000000, "kinj": 12430000000})
    assert by_params.status_code == 200


def test_import_rejects_non_mat_and_missing_files(client, tmp_path):
    r = client.post("/experiments/import", json={"state_file": "C:/Windows/win.ini", "result_file": "x.mat"})
    assert r.status_code == 422
    r = client.post("/experiments/import",
                    json={"state_file": str(tmp_path / "nope.mat"), "result_file": str(tmp_path / "nope2.mat")})
    assert r.status_code == 400 and r.json()["detail"] == "State file not found"


def test_import_respects_allowed_dir(client, mat_files, tmp_path, monkeypatch):
    state, result = mat_files
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    monkeypatch.setenv("IMPORT_ALLOWED_DIR", str(allowed))
    r = client.post("/experiments/import", json={"state_file": str(state), "result_file": str(result)})
    assert r.status_code == 400 and "outside the allowed directory" in r.json()["detail"]
    traversal = str(allowed / ".." / "state.mat")
    r = client.post("/experiments/import", json={"state_file": traversal, "result_file": str(result)})
    assert r.status_code == 400


def test_import_invalid_mat_content(client, tmp_path):
    bad_state, result = tmp_path / "bad.mat", tmp_path / "r.mat"
    savemat(str(bad_state), {"OTHER": 1})
    savemat(str(result), {"ACC_I": 0.9, "ACC_IQ": 0.8, "ACC_P": 0.7})
    r = client.post("/experiments/import", json={"state_file": str(bad_state), "result_file": str(result)})
    assert r.status_code == 422 and r.json()["detail"] == "Invalid state file: KeyError"


def test_parameter_validation(client):
    assert client.get("/experiments/0").status_code == 422
    assert client.get("/analysis/best", params={"metric": "bad"}).status_code == 422
    assert client.post("/agent/ask", json={"question": "   "}).status_code == 422
    assert client.post("/agent/ask", json={"question": "x" * 2001}).status_code == 422
    assert client.get("/experiments/999").status_code == 404


def test_unified_exception_handlers(client, monkeypatch):
    def broken_db():
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(api, "find_all_experiments", broken_db)
    r = client.get("/experiments")
    assert r.status_code == 500 and r.json() == {"detail": "Database error"}

    def boom(*_args):
        raise RuntimeError("secret internal detail")
    monkeypatch.setattr(api, "find_experiment_by_id", boom)
    r = client.get("/experiments/1")
    assert r.status_code == 500
    assert r.json() == {"detail": "Internal server error"}
    assert "secret" not in r.text


def test_agent_failure_without_api_key_returns_502(client):
    # conftest 删除了 DASHSCOPE_API_KEY：真实 Agent 立刻失败，返回 502 而不是发网络请求
    r = client.post("/agent/ask", json={"question": "实验1的数据？"})
    assert r.status_code == 502


def test_import_api_without_key():
    # 原来 import llm_service 时就创建 client；现在没有 Key 也能导入 api 模块
    import llm_service
    with pytest.raises(llm_service.LLMConfigError):
        llm_service.get_client()
