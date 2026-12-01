# -*- coding: utf-8 -*-
"""Hybrid vs Hybrid + Reranker 对照与降级：全部用可注入的假 Reranker，不打真实 API。"""
import json

import httpx
import pytest

import rerank as rerank_mod
import tools
from agent_trace import TraceLogger
from config import (
    DEFAULT_RAG_RERANK_BACKOFF_SECONDS,
    DEFAULT_RAG_RERANK_ENABLED,
    DEFAULT_RAG_RERANK_MAX_RETRIES,
    DEFAULT_RAG_RERANK_MODEL,
    DEFAULT_RAG_RERANK_ON_ERROR,
    get_settings,
)
from evaluate_agent import ScriptedClient
from rerank import (
    RerankError, call_dashscope_rerank, get_last_rerank_call_stats,
    is_transient_rerank_error, parse_rerank_response,
)
from tools import _tool_search_knowledge, search_research_knowledge


INDEX = [
    ("lambda 选择方法 在验证集上完成", 0, [0.0, 1.0]),
    ("无关内容 MNIST 分类准确率", 1, [1.0, 0.0]),
    ("lambda", 2, [0.7, 0.7]),
]
QUESTION = "lambda 选择"


def _ids(result):
    return [item[2] for item in result]


def _reverse_rerank(query, documents, top_n=None, **kwargs):
    """故意把检索顺序倒过来，只用于验证开关和对照，不是真实质量评测。"""
    assert query == QUESTION
    n = len(documents)
    ranked = [(i, (n - i) / n) for i in range(n - 1, -1, -1)]
    if top_n is not None:
        ranked = ranked[:top_n]
    return ranked, 12


def test_rerank_default_is_disabled(monkeypatch):
    monkeypatch.delenv("RAG_RERANK_ENABLED", raising=False)
    monkeypatch.delenv("RAG_RERANK_ON_ERROR", raising=False)
    monkeypatch.delenv("RAG_RERANK_MODEL", raising=False)
    settings = get_settings()
    assert DEFAULT_RAG_RERANK_ENABLED is False
    assert settings.rag_rerank_enabled is False
    assert settings.rag_rerank_model == DEFAULT_RAG_RERANK_MODEL == "qwen3-rerank"
    assert settings.rag_rerank_on_error == DEFAULT_RAG_RERANK_ON_ERROR == "fallback"
    assert DEFAULT_RAG_RERANK_MAX_RETRIES == 2
    assert DEFAULT_RAG_RERANK_BACKOFF_SECONDS == 0.5
    assert settings.rag_rerank_max_retries == 2
    assert settings.rag_rerank_backoff_seconds == 0.5


def test_invalid_rerank_on_error_raises(monkeypatch):
    monkeypatch.setenv("RAG_RERANK_ON_ERROR", "ignore")
    with pytest.raises(ValueError, match="fallback, raise"):
        get_settings()


def test_hybrid_vs_hybrid_rerank_order_differs_with_mock():
    """同一问题：Hybrid 与 Hybrid + 假 Reranker 的排序可以对照。

    这里的分数和名次来自注入的假排序函数，不是真实 qwen3-rerank 的质量评测，
    不能写成检索效果提升。
    """
    hybrid, hybrid_meta = search_research_knowledge(
        QUESTION, INDEX, top_k=3, method="hybrid", query_vector=[1.0, 0.0],
        rerank=False, return_metadata=True,
    )
    reranked, rerank_meta = search_research_knowledge(
        QUESTION, INDEX, top_k=3, method="hybrid", query_vector=[1.0, 0.0],
        rerank=True, rerank_fn=_reverse_rerank, return_metadata=True,
    )
    assert _ids(hybrid) != _ids(reranked)
    assert _ids(reranked) == list(reversed(_ids(hybrid)))
    assert hybrid_meta["rerank_enabled"] is False
    assert hybrid_meta["rerank_applied"] is False
    assert hybrid_meta["fallback_reason"] is None
    assert rerank_meta["rerank_enabled"] is True
    assert rerank_meta["rerank_applied"] is True
    assert rerank_meta["usage_tokens"] == 12
    assert rerank_meta["cost"] == "unknown"
    assert rerank_meta["retrieve_ms"] >= 0
    assert rerank_meta["rerank_ms"] >= 0
    assert rerank_meta["total_ms"] >= rerank_meta["retrieve_ms"]
    assert isinstance(search_research_knowledge(QUESTION, INDEX, 2, method="hybrid",
                                                query_vector=[1.0, 0.0], rerank=False), list)


def test_rerank_failure_falls_back_to_hybrid_and_records_reason():
    def boom(query, documents, top_n=None, **kwargs):
        raise RerankError("simulated ranking outage")

    hybrid = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0], rerank=False,
    )
    fallback, meta = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0],
        rerank=True, rerank_fn=boom, on_error="fallback", return_metadata=True,
    )
    assert _ids(fallback) == _ids(hybrid)
    assert meta["rerank_applied"] is False
    assert "simulated ranking outage" in meta["fallback_reason"]
    assert meta["cost"] == "unknown"


def test_rerank_on_error_raise():
    def boom(query, documents, top_n=None, **kwargs):
        raise RerankError("simulated ranking outage")

    with pytest.raises(RerankError, match="simulated ranking outage"):
        search_research_knowledge(
            QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0],
            rerank=True, rerank_fn=boom, on_error="raise",
        )


def test_missing_api_key_falls_back_without_http(monkeypatch):
    """开启 Reranker 但没有 Key（测试环境会删掉真实 Key）时，应降级而不是发请求。"""
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setattr(rerank_mod.httpx, "Client", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("缺少 API Key 时不应创建 HTTP 客户端")
    ))
    hits, meta = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0],
        rerank=True, on_error="fallback", return_metadata=True,
    )
    assert hits
    assert meta["rerank_applied"] is False
    assert "DASHSCOPE_API_KEY" in (meta["fallback_reason"] or "")


def test_parse_dashscope_and_compatible_payloads():
    ranked, tokens = parse_rerank_response({
        "output": {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}]},
        "usage": {"total_tokens": 79, "prompt_tokens": 79},
    })
    assert ranked == [(1, 0.9), (0, 0.1)]
    assert tokens == 79
    ranked, tokens = parse_rerank_response({
        "results": [{"index": 0, "relevance_score": 0.8}],
        "usage": {"total_tokens": 59},
    })
    assert ranked == [(0, 0.8)] and tokens == 59
    with pytest.raises(RerankError):
        parse_rerank_response({"output": {}})


def test_call_dashscope_rerank_uses_injected_http_and_does_not_touch_network():
    captured = {}

    def fake_post(url, json, headers, timeout):
        captured["url"] = url
        captured["model"] = json["model"]
        captured["query"] = json["input"]["query"]
        captured["docs"] = json["input"]["documents"]
        captured["auth_prefix"] = headers["Authorization"].split()[0]
        return {
            "output": {"results": [{"index": 1, "relevance_score": 0.7}, {"index": 0, "relevance_score": 0.2}]},
            "usage": {"total_tokens": 5},
        }

    ranked, tokens = call_dashscope_rerank(
        "q", ["a", "b"], top_n=2, api_key="sk-test-not-a-real-key",
        url="https://example.invalid/rerank", model="qwen3-rerank",
        timeout_seconds=3, http_post=fake_post,
    )
    assert captured["auth_prefix"] == "Bearer"
    assert captured["docs"] == ["a", "b"]
    assert ranked[0] == (1, 0.7) and tokens == 5


def test_disabled_rerank_does_not_call_rerank_fn():
    def boom(*args, **kwargs):
        raise AssertionError("关闭 Reranker 时不应调用 rerank_fn")

    hits, meta = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0],
        rerank=False, rerank_fn=boom, return_metadata=True,
    )
    assert hits and meta["rerank_applied"] is False


def test_agent_tool_keeps_list_interface_when_rerank_enabled(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_RERANK_ENABLED", "true")
    monkeypatch.setattr(tools, "load_chunk_index", lambda path: INDEX)
    tools.get_chunk_index.cache_clear()

    def recording_search(method, question, chunk_index, top_k=3, query_vector=None,
                         candidate_k=20, rrf_k=60):
        return [("h1", 0.2, 1), ("h0", 0.1, 0)]

    def rerank_fn(query, documents, top_n=None, **kwargs):
        return [(1, 0.99), (0, 0.1)], None

    monkeypatch.setattr(tools, "search_by_method", recording_search)
    # 工具函数本身不接受 rerank_fn，这里给 search_research_knowledge 包一层，保持给模型的仍是 list
    def tool(question):
        return search_research_knowledge(question, rerank=True, rerank_fn=rerank_fn)

    client = ScriptedClient([
        {"tool_calls": [{"name": "search_research_knowledge",
                         "arguments": {"question": QUESTION}}]},
        {"content": "ok"},
    ])
    result = tools.run_agent(
        QUESTION,
        client=client,
        tool_functions={"search_research_knowledge": tool},
        trace_logger=TraceLogger(path=tmp_path / "rerank.jsonl"),
    )
    assert result["status"] == "completed"
    payload = json.loads(result["trace"][0]["result_preview"])
    assert isinstance(payload, list)
    assert payload[0][0] == "h0"


def test_call_dashscope_rerank_retries_transient_then_succeeds():
    """第一次 SSL/协议类错误后重试成功；不打真实网络。"""
    calls = {"n": 0}
    delays = []

    def flaky_post(url, json, headers, timeout):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if calls["n"] == 2:
            raise httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol")
        return {
            "output": {"results": [{"index": 0, "relevance_score": 0.9}]},
            "usage": {"total_tokens": 7},
        }

    ranked, tokens = call_dashscope_rerank(
        "q", ["a"], top_n=1, api_key="sk-test-not-a-real-key",
        url="https://example.invalid/rerank", model="qwen3-rerank",
        timeout_seconds=3, http_post=flaky_post, max_retries=2, backoff_seconds=0.5,
        sleep_fn=delays.append,
    )
    assert calls["n"] == 3
    assert delays == [0.5, 1.0]
    assert ranked == [(0, 0.9)] and tokens == 7
    stats = get_last_rerank_call_stats()
    assert stats["attempts"] == 3 and stats["retries"] == 2
    assert stats["retry_exhausted"] is False


def test_call_dashscope_rerank_exhausted_retries_raises_and_records_stats():
    calls = {"n": 0}
    delays = []

    def always_ssl(url, json, headers, timeout):
        calls["n"] += 1
        raise httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol")

    with pytest.raises(RerankError, match="ConnectError"):
        call_dashscope_rerank(
            "q", ["a"], top_n=1, api_key="sk-test-not-a-real-key",
            url="https://example.invalid/rerank",
            http_post=always_ssl, max_retries=2, backoff_seconds=0.25,
            sleep_fn=delays.append,
        )
    assert calls["n"] == 3
    assert delays == [0.25, 0.5]
    stats = get_last_rerank_call_stats()
    assert stats["attempts"] == 3 and stats["retries"] == 2
    assert stats["retry_exhausted"] is True


def test_call_dashscope_rerank_does_not_retry_http_400_or_parse_error():
    calls = {"n": 0}
    delays = []

    def bad_request(url, json, headers, timeout):
        calls["n"] += 1
        request = httpx.Request("POST", url)
        response = httpx.Response(400, request=request, text="bad request")
        raise httpx.HTTPStatusError("bad request", request=request, response=response)

    with pytest.raises(RerankError, match="HTTP 400"):
        call_dashscope_rerank(
            "q", ["a"], api_key="sk-test-not-a-real-key",
            url="https://example.invalid/rerank",
            http_post=bad_request, max_retries=3, backoff_seconds=1,
            sleep_fn=delays.append,
        )
    assert calls["n"] == 1 and delays == []

    def bad_payload(url, json, headers, timeout):
        calls["n"] += 1
        return {"output": {}}

    with pytest.raises(RerankError, match="缺少 results"):
        call_dashscope_rerank(
            "q", ["a"], api_key="sk-test-not-a-real-key",
            url="https://example.invalid/rerank",
            http_post=bad_payload, max_retries=3, backoff_seconds=1,
            sleep_fn=delays.append,
        )
    assert calls["n"] == 2 and delays == []


def test_search_fallback_after_exhausted_retries_records_counts():
    import rerank as rerank_mod

    def always_ssl(url, json, headers, timeout):
        raise httpx.ConnectError("[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol")

    def rerank_fn(query, documents, top_n=None, **kwargs):
        return call_dashscope_rerank(
            query, documents, top_n=top_n, api_key="sk-test-not-a-real-key",
            url="https://example.invalid/rerank", http_post=always_ssl,
            max_retries=2, backoff_seconds=0, sleep_fn=lambda _d: None,
        )

    hybrid = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0], rerank=False,
    )
    fallback, meta = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0],
        rerank=True, rerank_fn=rerank_fn, on_error="fallback", return_metadata=True,
    )
    assert _ids(fallback) == _ids(hybrid)
    assert meta["rerank_applied"] is False
    assert meta["fallback_to"] == "hybrid"
    assert meta["rerank_retries"] == 2
    assert meta["rerank_attempts"] == 3
    assert "ConnectError" in (meta["fallback_reason"] or "")
    assert is_transient_rerank_error(httpx.RemoteProtocolError("disconnected"))

