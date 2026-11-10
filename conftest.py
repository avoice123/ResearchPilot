"""pytest 全局夹具：保证测试完全离线、不碰真实数据库和真实 API Key。"""
import pytest

import llm_service
import tools


@pytest.fixture(autouse=True)
def isolated_env(tmp_path, monkeypatch):
    # 去掉真实 Key：任何“漏网”的真实模型调用都会立刻报 LLMConfigError，而不是花掉额度
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("DB_PATH", str(tmp_path / "test_research_pilot.db"))
    monkeypatch.setenv("TRACE_LOG_PATH", str(tmp_path / "logs" / "agent_trace.jsonl"))
    monkeypatch.delenv("IMPORT_ALLOWED_DIR", raising=False)
    llm_service.get_client.cache_clear()
    tools.get_chunk_index.cache_clear()
    yield
    llm_service.get_client.cache_clear()
    tools.get_chunk_index.cache_clear()
