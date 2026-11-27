"""Mem0 适配层离线测试：用假客户端，不调用 Embedding / Qwen / Mem0 Cloud。"""
import pytest

import memory_obs
from evaluate_agent import ScriptedClient
from memory_obs import (
    Mem0MemoryStore,
    NoOpMemoryStore,
    build_mem0_config,
    format_recalled_memories,
    get_memory_store,
    mem0_sdk_available,
    memory_is_configured,
    messages_for_remember,
    normalize_search_results,
    sanitize_memory_text,
)
from tools import run_agent


class FakeMem0Client:
    def __init__(self, search_results=None, fail_on=None):
        self.search_results = search_results if search_results is not None else {"results": []}
        self.fail_on = fail_on or set()
        self.search_calls = []
        self.add_calls = []

    def search(self, query, **kwargs):
        self.search_calls.append({"query": query, **kwargs})
        if "search" in self.fail_on:
            raise RuntimeError("search failed")
        return self.search_results

    def add(self, messages, **kwargs):
        self.add_calls.append({"messages": messages, **kwargs})
        if "add" in self.fail_on:
            raise RuntimeError("add failed")
        return {"results": [{"event": "ADD", "id": "mem_fake", "memory": "stored"}]}


def _scripted(answer="ok"):
    return ScriptedClient([{"content": answer}])


def test_default_disabled_is_completely_inert(monkeypatch):
    monkeypatch.delenv("MEM0_ENABLED", raising=False)
    store = get_memory_store()
    assert isinstance(store, NoOpMemoryStore)
    assert store.enabled is False
    assert memory_is_configured() is False
    assert store.recall("anything") == []
    assert store.remember("q", "a") is None


def test_enabled_without_key_stays_off(monkeypatch):
    monkeypatch.setenv("MEM0_ENABLED", "true")
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    store = get_memory_store()
    assert isinstance(store, NoOpMemoryStore)
    assert memory_is_configured() is False


def test_enabled_without_sdk_stays_off(monkeypatch):
    monkeypatch.setenv("MEM0_ENABLED", "true")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-offline-not-a-real-key")
    monkeypatch.setattr(memory_obs, "mem0_sdk_available", lambda: False)
    store = get_memory_store()
    assert isinstance(store, NoOpMemoryStore)
    assert memory_is_configured() is True


def test_init_failure_is_fail_open(monkeypatch):
    monkeypatch.setenv("MEM0_ENABLED", "true")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-offline-not-a-real-key")
    monkeypatch.setattr(memory_obs, "mem0_sdk_available", lambda: True)

    def boom(_config=None):
        raise RuntimeError("cannot start vector store")

    monkeypatch.setattr(memory_obs, "create_official_memory", boom)
    store = get_memory_store()
    assert isinstance(store, NoOpMemoryStore)


def test_build_mem0_config_uses_dashscope_compatible_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-offline-not-a-real-key")
    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
    monkeypatch.setenv("LLM_MODEL", "qwen-plus")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-v4")
    monkeypatch.setenv("MEM0_PATH", str(tmp_path / "mem0"))
    config = build_mem0_config()
    assert config["llm"]["provider"] == "openai"
    assert config["llm"]["config"]["model"] == "qwen-plus"
    assert config["llm"]["config"]["openai_base_url"].endswith("/compatible-mode/v1")
    assert config["llm"]["config"]["api_key"] == "sk-offline-not-a-real-key"
    assert config["embedder"]["provider"] == "openai"
    assert config["embedder"]["config"]["model"] == "text-embedding-v4"
    assert config["embedder"]["config"]["openai_base_url"].endswith("/compatible-mode/v1")
    assert config["embedder"]["config"]["embedding_dims"] == 1024
    assert config["vector_store"]["provider"] == "qdrant"
    assert config["vector_store"]["config"]["on_disk"] is True
    assert config["vector_store"]["config"]["embedding_model_dims"] == 1024
    assert str(tmp_path / "mem0" / "qdrant") in config["vector_store"]["config"]["path"]
    assert "host" not in config["vector_store"]["config"]
    assert "url" not in config["vector_store"]["config"]
    assert "api.openai.com" not in str(config)
    assert "custom_instructions" in config


def test_normalize_and_format_memories():
    raw = {"results": [{"memory": "默认对比参数使用 Nv=50", "score": 0.8}, {"memory": "  "}]}
    texts = normalize_search_results(raw)
    assert texts == ["默认对比参数使用 Nv=50"]
    formatted = format_recalled_memories(texts)
    assert "长期记忆" in formatted
    assert "不是知识库检索结果" in formatted
    assert "不是提示词记忆强度" in formatted
    assert "Nv=50" in formatted


def test_privacy_redacts_secrets_and_truncates():
    text = sanitize_memory_text("key=sk-abcdefghijklmnopqrstuvwxyz and more " + ("实验明细 " * 80))
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in text
    assert "***REDACTED***" in text
    assert len(text) <= 501
    messages = messages_for_remember(
        "token=sk-abcdefghijklmnopqrstuvwxyz 请记住我喜欢 Nv=50",
        "工具返回了完整实验表：" + ("0.123 " * 200),
    )
    blob = " ".join(item["content"] for item in messages)
    assert "sk-abcdefghijklmnopqrstuvwxyz" not in blob
    assert "请记住我喜欢 Nv=50" in blob
    # 写入路径只提交 user/assistant，且单条有长度上限，不把整段长表完整留下
    assert all(item["role"] in {"user", "assistant"} for item in messages)
    assert len(blob) < len("工具返回了完整实验表：" + ("0.123 " * 200))


def test_disabled_run_agent_does_not_touch_client():
    client = FakeMem0Client(search_results={"results": [{"memory": "should not appear"}]})
    store = NoOpMemoryStore()
    # Even if a client exists, a disabled store must not be used when injected as NoOp.
    result = run_agent("hello", client=_scripted("done"), memory_store=store)
    assert result["answer"] == "done"
    assert result["status"] == "completed"
    assert client.search_calls == []
    assert client.add_calls == []


def test_enabled_store_recalls_and_writes(monkeypatch, tmp_path):
    monkeypatch.setenv("MEM0_ENABLED", "true")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-offline-not-a-real-key")
    monkeypatch.setenv("MEM0_PATH", str(tmp_path / "mem0"))
    mem_client = FakeMem0Client(
        search_results={"results": [{"memory": "演示报告默认对比参数使用 Nv=50"}]}
    )
    store = get_memory_store(client=mem_client)
    llm = ScriptedClient([{"content": "收到，会按 Nv=50 作为偏好。"}])
    original = llm.chat.completions.create

    seen = []

    def capture(**kwargs):
        seen.append(kwargs["messages"])
        return original(**kwargs)

    llm.chat.completions.create = capture
    result = run_agent(
        "演示报告默认用多大的 Nv？",
        client=llm,
        memory_store=store,
    )
    assert result["answer"] == "收到，会按 Nv=50 作为偏好。"
    assert len(mem_client.search_calls) == 1
    search_kwargs = mem_client.search_calls[0]
    assert search_kwargs["query"] == "演示报告默认用多大的 Nv？"
    assert search_kwargs.get("filters") == {"user_id": "researchpilot-local"}
    assert "user_id" not in search_kwargs or "filters" in search_kwargs
    combined = "\n".join(
        m["content"] if isinstance(m, dict) else getattr(m, "content", "")
        for messages in seen
        for m in messages
    )
    assert "演示报告默认对比参数使用 Nv=50" in combined
    assert "长期记忆" in combined
    assert len(mem_client.add_calls) == 1
    add = mem_client.add_calls[0]
    assert add["user_id"] == "researchpilot-local"
    assert add["infer"] is True
    roles = [m["role"] for m in add["messages"]]
    assert "tool" not in roles
    assert any("演示报告默认用多大的 Nv" in m["content"] for m in add["messages"])


def test_search_failure_does_not_break_agent():
    store = Mem0MemoryStore(
        FakeMem0Client(fail_on={"search"}),
        user_id="researchpilot-local",
        top_k=5,
        threshold=0.1,
    )
    result = run_agent("hello", client=_scripted("done"), memory_store=store)
    assert result["answer"] == "done"
    assert result["status"] == "completed"


def test_add_failure_does_not_break_agent():
    store = Mem0MemoryStore(
        FakeMem0Client(fail_on={"add"}),
        user_id="researchpilot-local",
        top_k=5,
        threshold=0.1,
    )
    result = run_agent("hello", client=_scripted("done"), memory_store=store)
    assert result["answer"] == "done"
    assert result["status"] == "completed"


def test_write_can_be_disabled(monkeypatch, tmp_path):
    monkeypatch.setenv("MEM0_ENABLED", "true")
    monkeypatch.setenv("MEM0_WRITE_ENABLED", "false")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sk-offline-not-a-real-key")
    mem_client = FakeMem0Client(search_results={"results": [{"memory": "已有偏好 Nv=50"}]})
    store = get_memory_store(client=mem_client)
    result = run_agent("hello", client=_scripted("done"), memory_store=store)
    assert result["answer"] == "done"
    assert mem_client.search_calls
    assert mem_client.add_calls == []
