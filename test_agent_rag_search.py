# -*- coding: utf-8 -*-
"""Agent 知识检索接入 dense / bm25 / hybrid：全部离线 mock，不调用真实 Embedding 或 Qwen。"""
import json

import pytest

import rag
import tools
from agent_trace import TraceLogger
from config import (
    DEFAULT_RAG_CANDIDATE_K,
    DEFAULT_RAG_RRF_K,
    DEFAULT_RAG_SEARCH_METHOD,
    DEFAULT_RAG_TOP_K,
    get_settings,
)
from evaluate_agent import ScriptedClient
from rag import search_by_method
from tools import _tool_search_knowledge, search_research_knowledge


# dense 向量 [1, 0] 会把 chunk 1 排第一；BM25 对 "lambda 选择" 会把 chunk 0 排第一。
INDEX = [
    ("lambda 选择方法 在验证集上完成", 0, [0.0, 1.0]),
    ("无关内容 MNIST 分类准确率", 1, [1.0, 0.0]),
    ("lambda", 2, [0.7, 0.7]),
]
QUESTION = "lambda 选择"


def _ids(result):
    return [item[2] for item in result]


def test_default_search_method_is_hybrid(monkeypatch):
    monkeypatch.delenv("RAG_SEARCH_METHOD", raising=False)
    monkeypatch.delenv("RAG_TOP_K", raising=False)
    monkeypatch.delenv("RAG_CANDIDATE_K", raising=False)
    monkeypatch.delenv("RAG_RRF_K", raising=False)
    settings = get_settings()
    assert DEFAULT_RAG_SEARCH_METHOD == "hybrid"
    assert settings.rag_search_method == "hybrid"
    assert settings.rag_top_k == DEFAULT_RAG_TOP_K == 3
    assert settings.rag_candidate_k == DEFAULT_RAG_CANDIDATE_K == 20
    assert settings.rag_rrf_k == DEFAULT_RAG_RRF_K == 60


def test_invalid_search_method_and_non_positive_params_raise(monkeypatch):
    monkeypatch.setenv("RAG_SEARCH_METHOD", "rerank")
    with pytest.raises(ValueError, match="dense, bm25, hybrid"):
        get_settings()
    monkeypatch.setenv("RAG_SEARCH_METHOD", "dense")
    monkeypatch.setenv("RAG_TOP_K", "0")
    with pytest.raises(ValueError, match="正整数"):
        get_settings()
    monkeypatch.setenv("RAG_TOP_K", "3")
    monkeypatch.setenv("RAG_CANDIDATE_K", "-1")
    with pytest.raises(ValueError, match="正整数"):
        get_settings()
    monkeypatch.setenv("RAG_CANDIDATE_K", "20")
    monkeypatch.setenv("RAG_RRF_K", "oops")
    with pytest.raises(ValueError, match="必须是整数"):
        get_settings()


def test_same_question_switches_dense_bm25_hybrid_rankings():
    dense = search_research_knowledge(QUESTION, INDEX, top_k=2, method="dense", query_vector=[1.0, 0.0])
    bm25 = search_research_knowledge(QUESTION, INDEX, top_k=2, method="bm25")
    hybrid = search_research_knowledge(
        QUESTION, INDEX, top_k=2, method="hybrid", query_vector=[1.0, 0.0]
    )
    assert _ids(dense)[0] == 1
    assert _ids(bm25)[0] == 0
    assert set(_ids(hybrid)) <= {0, 1, 2}
    assert _ids(dense) != _ids(bm25)
    # 位置参数兼容：search_research_knowledge(question, chunk_index, top_k)
    compat = search_research_knowledge(QUESTION, INDEX, 1, method="dense", query_vector=[1.0, 0.0])
    assert _ids(compat) == [1]


def test_config_selects_method_without_embedding_when_vector_provided(monkeypatch):
    calls = []

    def boom(text):
        calls.append(text)
        raise AssertionError("测试不得调用真实 Embedding")

    monkeypatch.setattr(rag, "get_embedding", boom)
    monkeypatch.setenv("RAG_SEARCH_METHOD", "dense")
    result = search_research_knowledge(QUESTION, INDEX, query_vector=[1.0, 0.0])
    assert _ids(result)[0] == 1
    monkeypatch.setenv("RAG_SEARCH_METHOD", "bm25")
    result = search_research_knowledge(QUESTION, INDEX)
    assert _ids(result)[0] == 0
    monkeypatch.setenv("RAG_SEARCH_METHOD", "hybrid")
    result = search_research_knowledge(QUESTION, INDEX, query_vector=[1.0, 0.0])
    assert result
    assert calls == []


def test_bm25_does_not_call_embedding_and_hybrid_calls_once(monkeypatch):
    calls = []

    def fake_embedding(text):
        calls.append(text)
        return [1.0, 0.0]

    monkeypatch.setattr(rag, "get_embedding", fake_embedding)
    search_by_method("bm25", QUESTION, INDEX, top_k=2)
    assert calls == []
    search_by_method("hybrid", QUESTION, INDEX, top_k=2)
    assert calls == [QUESTION]
    calls.clear()
    search_by_method("dense", QUESTION, INDEX, top_k=2)
    assert calls == [QUESTION]
    calls.clear()
    search_by_method("hybrid", QUESTION, INDEX, top_k=2, query_vector=[1.0, 0.0])
    search_by_method("dense", QUESTION, INDEX, top_k=2, query_vector=[1.0, 0.0])
    assert calls == []


def test_candidate_k_and_rrf_k_forwarded_from_config(monkeypatch):
    seen = {}

    def fake_hybrid(question, chunk_index, top_k=3, query_vector=None, candidate_k=20, rrf_k=60):
        seen["args"] = {
            "question": question,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "query_vector": query_vector,
        }
        return [("ok", 1.0, 0)]

    monkeypatch.setattr(rag, "search_chunks_hybrid", fake_hybrid)
    monkeypatch.setenv("RAG_SEARCH_METHOD", "hybrid")
    monkeypatch.setenv("RAG_TOP_K", "4")
    monkeypatch.setenv("RAG_CANDIDATE_K", "11")
    monkeypatch.setenv("RAG_RRF_K", "80")
    result = search_research_knowledge(QUESTION, INDEX, query_vector=[1.0, 0.0])
    assert result == [("ok", 1.0, 0)]
    assert seen["args"] == {
        "question": QUESTION,
        "top_k": 4,
        "candidate_k": 11,
        "rrf_k": 80,
        "query_vector": [1.0, 0.0],
    }


def test_unknown_method_raises_without_embedding(monkeypatch):
    monkeypatch.setattr(rag, "get_embedding", lambda text: (_ for _ in ()).throw(AssertionError(text)))
    with pytest.raises(ValueError, match="dense, bm25, hybrid"):
        search_research_knowledge(QUESTION, INDEX, method="magic")


def test_agent_tool_uses_configured_search_method(tmp_path, monkeypatch):
    """同一问题经 Agent 工具调用时，实际走配置指定的检索方法。"""
    used = []

    def fake_embedding(text):
        raise AssertionError("Agent 检索测试不得调用真实 Embedding")

    def recording_search(method, question, chunk_index, top_k=3, query_vector=None,
                         candidate_k=20, rrf_k=60):
        used.append(method)
        return [(f"{method}-hit", 1.0, 42)]

    monkeypatch.setattr(rag, "get_embedding", fake_embedding)
    monkeypatch.setattr(tools, "load_chunk_index", lambda path: INDEX)
    tools.get_chunk_index.cache_clear()
    monkeypatch.setattr(tools, "search_by_method", recording_search)

    for method in ("dense", "bm25", "hybrid"):
        used.clear()
        monkeypatch.setenv("RAG_SEARCH_METHOD", method)
        client = ScriptedClient([
            {"tool_calls": [{"name": "search_research_knowledge",
                             "arguments": {"question": QUESTION}}]},
            {"content": f"retrieved with {method}"},
        ])
        result = tools.run_agent(
            QUESTION,
            client=client,
            tool_functions={"search_research_knowledge": _tool_search_knowledge},
            trace_logger=TraceLogger(path=tmp_path / f"{method}.jsonl"),
        )
        assert result["status"] == "completed"
        assert used == [method]
        payload = json.loads(result["trace"][0]["result_preview"])
        assert payload["hits"][0]["text"] == f"{method}-hit"
        assert payload["hits"][0]["chunk_id"] == 42
        assert "source" in payload["hits"][0]
        assert result["retrieved_knowledge"][0]["text"] == f"{method}-hit"
        assert result["answer"] == f"retrieved with {method}"
