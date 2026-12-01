# -*- coding: utf-8 -*-
"""RAG 对照与独立 holdout：离线 mock，不调用 Embedding / Qwen / Rerank API。"""
import hashlib
import json

import pytest

import hashlib
import json

from evaluate_rag import (
    COMPARE_METHODS, METHODS, evaluate_methods, load_rag_cases, resolve_rag_split,
    run_method, summarize_by_split, summarize_reliability, validate_cases, write_report,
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
    assert summary["n_by_split"]["existing"] == 1
    assert summary["n_by_split"]["holdout"] == 1
    assert summary["n_by_split"].get("dev", 0) == 0
    assert summary["results_by_split"]["hybrid_rerank"]["holdout"]["@1"]["hit"] in {0.0, 1.0}
    json_path, md_path = write_report(
        results, details, tmp_path,
        skipped=evaluate_methods.last_skipped,
        split_summary=summary,
        run_info={"n_total": 2, "n_existing": 1, "n_dev": 0, "n_holdout": 1,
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


EXISTING_CASES_SHA256 = "4f073daf7feb09a85cf5f9c38535e46cb49976d737ff1aea9e4ae9ecc8521eeb"
HOLDOUT_CASES_SHA256 = "a027aba3e8dcdd4decf9762e213990c1523c1ca9dbbbeb434aee528660f1f49f"
DEV_IDS = {
    "dev_intensity_formula_dim",
    "dev_quadratic_cross_delay_formula",
    "dev_lambda_train_val_test",
    "dev_xf_scan_step_nmse",
    "dev_mnist_purpose_folds",
    "dev_theta_steps_formula",
    "dev_h1_initial_conditions",
    "dev_dfb_rc_rs_mod",
    "dev_what_is_trained",
    "dev_short_delay_structure_doubt",
}


def _canon(cases):
    return json.dumps(cases, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def test_dev_cases_added_without_changing_existing_or_holdout():
    cases = load_rag_cases()
    existing = [c for c in cases if resolve_rag_split(c) == "existing"]
    dev = [c for c in cases if resolve_rag_split(c) == "dev"]
    holdout = [c for c in cases if resolve_rag_split(c) == "holdout"]
    assert len(existing) == 12
    assert 8 <= len(dev) <= 10
    assert len(holdout) == 8
    assert {c["id"] for c in existing} == EXISTING_IDS
    assert {c["id"] for c in dev} == DEV_IDS
    assert all(c["id"].startswith("dev_") for c in dev)
    assert all(c["split"] == "dev" for c in dev)
    assert not any(c["id"].startswith("holdout_") for c in dev)
    assert hashlib.sha256(_canon(existing).encode("utf-8")).hexdigest() == EXISTING_CASES_SHA256
    assert hashlib.sha256(_canon(holdout).encode("utf-8")).hexdigest() == HOLDOUT_CASES_SHA256


def test_report_includes_fallback_and_retry_counts(tmp_path):
    index = [
        ("证据一 在这里", 0, [0.0, 1.0]),
        ("无关内容", 1, [1.0, 0.0]),
    ]
    cases = [
        {"id": "ex1", "split": "existing", "question": "证据一", "gold_evidence": ["证据一"]},
        {"id": "dev_x", "split": "dev", "question": "证据一", "gold_evidence": ["证据一"]},
    ]
    calls = {"n": 0}

    def sometimes_fail(query, documents, top_n=None, **kwargs):
        from rerank import RerankError, _record_rerank_call_stats
        calls["n"] += 1
        if calls["n"] == 1:
            _record_rerank_call_stats(attempts=3, retries=2, retry_exhausted=True)
            raise RerankError("ConnectError: [SSL: UNEXPECTED_EOF_WHILE_READING]")
        return [(0, 0.9), (1, 0.1)], 4

    results, details = evaluate_methods(
        cases, index, ks=(1,), methods=COMPARE_METHODS, query_vectors={"证据一": [0.0, 1.0]},
        rerank_fn=sometimes_fail,
    )
    assert results["hybrid_rerank"] is not None
    rel = summarize_reliability(details)
    block = rel["by_method"]["hybrid_rerank"]
    assert block["n"] == 2
    assert block["fallback_count"] == 1
    assert block["success_without_fallback"] == 1
    assert block["retry_count_total"] >= 2
    assert "hybrid" in (block["fallback_to"] or [])
    json_path, md_path = write_report(
        results, details, tmp_path,
        skipped=evaluate_methods.last_skipped,
        split_summary=summarize_by_split(details, cases, ks=(1,)),
        run_info={"n_total": 2, "n_existing": 1, "n_dev": 1, "n_holdout": 0,
                  "used_real_embedding": False, "used_real_rerank": False},
        reliability=rel,
    )
    text = md_path.read_text(encoding="utf-8")
    assert "降级次数" in text
    assert "### dev（n=1）" in text
    assert "existing n=1" in text
    assert "ex1" in text
    assert "降级到 hybrid" in text
    assert "重试 2 次" in text

