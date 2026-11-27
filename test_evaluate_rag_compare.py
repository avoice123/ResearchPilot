# -*- coding: utf-8 -*-
"""RAG 对照与独立 holdout：离线 mock，不调用 Embedding / Qwen / Rerank API。"""
import pytest

from evaluate_rag import (
    COMPARE_METHODS, METHODS, evaluate_methods, load_rag_cases, resolve_rag_split,
    run_method, summarize_by_split, validate_cases, write_report,
)
from rag import load_chunk_index


EXISTING_IDS = {
    "intensity_readout_dim", "quadratic_mc_target", "ridge_lambda_selection",
    "iq_vs_intensity_dim", "santafe_metric", "input_mask", "linear_mc_target",
    "mnist_seed", "mc_working_point", "xf_anomaly", "node_interval", "lambda_compare",
}


def _reverse_rerank(query, documents, top_n=None, **kwargs):
    n = len(documents)
    ranked = [(i, (n - i) / n) for i in range(n - 1, -1, -1)]
    if top_n is not None:
        ranked = ranked[:top_n]
    return ranked, 3


def test_existing_cases_not_relabeled_holdout_and_holdout_is_independent():
    cases = load_rag_cases()
    by_id = {c["id"]: c for c in cases}
    for case_id in EXISTING_IDS:
        assert case_id in by_id
        assert resolve_rag_split(by_id[case_id]) == "existing"
        assert by_id[case_id]["split"] == "existing"
    holdout = [c for c in cases if resolve_rag_split(c) == "holdout"]
    assert len(holdout) >= 4
    assert all(c["id"].startswith("holdout_") for c in holdout)
    assert not any(c["id"] in EXISTING_IDS for c in holdout)
    # 不是把 Agent 旧题或 live 题改标过来
    assert not any(c["id"].startswith(("single_tool", "holdout_results_", "results_")) for c in holdout)


def test_holdout_and_existing_evidence_match_index():
    index = load_chunk_index("./data/chunk_index.json")
    cases = load_rag_cases()
    assert validate_cases(cases, index) == []
    assert validate_cases([c for c in cases if resolve_rag_split(c) == "holdout"], index) == []


def test_default_evaluate_methods_still_skips_vectors_and_does_not_run_rerank():
    index = load_chunk_index("./data/chunk_index.json")
    cases = load_rag_cases()
    results, details = evaluate_methods(cases, index, ks=(1, 5))
    assert set(results) == set(METHODS)
    assert "hybrid_rerank" not in results
    assert results["dense"] is None and results["hybrid"] is None
    assert results["bm25"]["@5"]["recall"] >= results["bm25"]["@1"]["recall"]
    assert all(d["method"] == "bm25" for d in details)


def test_hybrid_rerank_is_skipped_without_fn_or_flag():
    index = [("证据一 在这里", 0, [1.0, 0.0]), ("证据二 在这里", 1, [0.0, 1.0])]
    cases = [{"question": "证据一", "gold_evidence": ["证据一"], "id": "t", "split": "holdout"}]
    results, _ = evaluate_methods(
        cases, index, ks=(1,), methods=COMPARE_METHODS, query_vectors={"证据一": [1.0, 0.0]},
    )
    assert results["dense"]["@1"]["mrr"] == 1.0
    assert results["hybrid"]["@1"]["hit"] == 1.0
    assert results["hybrid_rerank"] is None
    assert "Rerank" in evaluate_methods.last_skipped["hybrid_rerank"]


def test_hybrid_rerank_runs_with_injected_fn_and_split_metrics(tmp_path):
    """假 Reranker 只用于验证对照路径能跑通，不能当成真实质量提升。"""
    index = [
        ("证据一 在这里", 0, [0.0, 1.0]),
        ("无关内容", 1, [1.0, 0.0]),
        ("也有 证据一", 2, [0.2, 0.8]),
    ]
    cases = [
        {"id": "ex1", "split": "existing", "question": "证据一", "gold_evidence": ["证据一"]},
        {"id": "holdout_x", "split": "holdout", "question": "证据一", "gold_evidence": ["证据一"]},
    ]
    vectors = {"证据一": [0.0, 1.0]}
    results, details = evaluate_methods(
        cases, index, ks=(1, 2), methods=COMPARE_METHODS, query_vectors=vectors,
        rerank_fn=_reverse_rerank,
    )
    assert results["hybrid_rerank"] is not None
    rerank_rows = [d for d in details if d["method"] == "hybrid_rerank"]
    assert rerank_rows and all(row["rerank_applied"] for row in rerank_rows)
    hybrid_ids = next(d["retrieved_ids"] for d in details if d["method"] == "hybrid" and d["id"] == "ex1")
    rerank_ids = next(d["retrieved_ids"] for d in details if d["method"] == "hybrid_rerank" and d["id"] == "ex1")
    assert hybrid_ids != rerank_ids
    summary = summarize_by_split(details, cases, ks=(1, 2))
    assert summary["n_by_split"] == {"existing": 1, "holdout": 1}
    assert summary["results_by_split"]["hybrid_rerank"]["holdout"]["@1"]["hit"] in {0.0, 1.0}
    json_path, md_path = write_report(
        results, details, tmp_path,
        skipped=evaluate_methods.last_skipped,
        split_summary=summary,
        run_info={"n_total": 2, "n_existing": 1, "n_holdout": 1,
                  "used_real_embedding": False, "used_real_rerank": False},
    )
    text = md_path.read_text(encoding="utf-8")
    assert "holdout（n=1）" in text
    assert "是否使用真实 Rerank API：False" in text
    assert "检索指标" in text


def test_run_method_hybrid_rerank_requires_explicit_enablement(monkeypatch):
    def boom(*_a, **_k):
        raise AssertionError("测试不得调用真实 Rerank")

    import tools
    monkeypatch.setattr(tools, "search_research_knowledge", boom)
    index = [("a", 0, [1.0, 0.0])]
    with pytest.raises(RuntimeError, match="skipped"):
        run_method("hybrid_rerank", "a", index, 1, query_vector=[1.0, 0.0])
