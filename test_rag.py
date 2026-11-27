import math

import pytest

import rag
from evaluate_rag import evaluate_methods, evaluate_retrieval, load_rag_cases, score_ranking, validate_cases
from rag import (
    BM25Index, EmbeddingError, build_chunk_index, chunk_key, cosine_similarity, rrf_fuse, search_chunks,
    search_chunks_bm25, search_chunks_hybrid, split_text, tokenize, validate_embedding,
)


def test_cosine_zero_vector_returns_zero():
    assert cosine_similarity([0, 0], [1, 2]) == 0.0
    assert cosine_similarity([1, 0], [1, 0]) == pytest.approx(1.0)


def test_cosine_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="维度不一致"):
        cosine_similarity([1, 2, 3], [1, 2])


def test_search_with_fewer_chunks_than_top_k():
    index = [("a", 0, [1.0, 0.0]), ("b", 1, [0.0, 1.0])]
    result = search_chunks("q", index, top_k=5, query_vector=[1.0, 0.0])
    assert [r[2] for r in result] == [0, 1]
    assert search_chunks("q", [], top_k=3, query_vector=[1.0]) == []
    with pytest.raises(ValueError):
        search_chunks("q", index, top_k=0, query_vector=[1.0, 0.0])


def test_split_text_params_and_empty_document():
    assert split_text("") == [] and split_text("   \n") == []
    chunks = split_text("abcdefghij", size=4, overlap=1)
    assert chunks == ["abcd", "defg", "ghij"]  # 不再产生被上一块完全包含的尾部碎片
    for size, overlap in [(0, 0), (5, 5), (5, 6), (5, -1)]:
        with pytest.raises(ValueError):
            split_text("abc", size=size, overlap=overlap)
    with pytest.raises(TypeError):
        split_text("abc", size=2.5, overlap=1)


def test_validate_embedding_rejects_bad_vectors():
    for bad in [[], None, [1.0, float("nan")], [1.0, float("inf")], ["x"], [True]]:
        with pytest.raises(EmbeddingError):
            validate_embedding(bad)
    with pytest.raises(EmbeddingError):
        validate_embedding([1.0, 2.0], expected_dim=3)


def test_build_chunk_index_skips_empty_and_checks_dimensions():
    vectors = iter([[1.0, 0.0], [0.0, 1.0, 0.0]])
    with pytest.raises(EmbeddingError):
        build_chunk_index(["a", "  ", "b"], embed_fn=lambda _t: next(vectors))
    index = build_chunk_index(["a", "", "b"], embed_fn=lambda _t: [1.0, 1.0])
    assert [c[1] for c in index] == [0, 2]


def test_get_embedding_rejects_empty_text():
    with pytest.raises(ValueError):
        rag.get_embedding("  ")


def test_chunk_key_is_stable():
    assert chunk_key("同样的文本") == chunk_key("同样的文本") != chunk_key("不同的文本")


def test_tokenize_chinese_bigrams_and_words():
    assert tokenize("Ridge 正则化") == ["ridge", "正则", "则化"]


def test_bm25_ranks_keyword_match_first():
    index = [("激光器 反馈 强度", 0, [0.0]), ("Ridge Regression 正则化参数 lambda", 1, [0.0]),
             ("MNIST 分类", 2, [0.0])]
    result = search_chunks_bm25("lambda 如何选择", index, top_k=3)
    assert result[0][2] == 1
    assert all(r[1] > 0 for r in result)
    assert BM25Index([]).scores("x") == []


def test_rrf_fusion_math():
    dense = [("a", 0.9, "A"), ("b", 0.8, "B")]
    sparse = [("b", 5.0, "B"), ("c", 3.0, "C")]
    fused = rrf_fuse([dense, sparse], k=60)
    scores = {cid: s for _t, s, cid in fused}
    assert scores["B"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["A"] == pytest.approx(1 / 61)
    assert scores["C"] == pytest.approx(1 / 62)
    assert fused[0][2] == "B"  # 两路都靠前的结果排第一


def test_hybrid_search_combines_dense_and_bm25():
    index = [("lambda 选择方法", 0, [0.0, 1.0]), ("无关内容", 1, [1.0, 0.0]), ("lambda", 2, [0.7, 0.7])]
    result = search_chunks_hybrid("lambda 选择", index, top_k=2, query_vector=[1.0, 0.0])
    assert len(result) == 2
    assert {r[2] for r in result} <= {0, 1, 2}


def test_score_ranking_metrics():
    s = score_ranking(["x", "has gold A", "has gold B"], ["gold A", "gold B"], k=3)
    assert s == {"hit": 1.0, "recall": 1.0, "full_coverage": 1.0, "mrr": 0.5}
    s = score_ranking(["x", "has gold A"], ["gold A", "gold B"], k=1)
    assert s == {"hit": 0.0, "recall": 0.0, "full_coverage": 0.0, "mrr": 0.0}


def test_rag_eval_cases_match_real_index():
    """测试集用证据片段标注：每个片段都必须能在当前索引中找到。"""
    index = rag.load_chunk_index("./data/chunk_index.json")
    cases = load_rag_cases()
    assert len(cases) >= 10
    assert validate_cases(cases, index) == []


def test_evaluate_methods_offline_bm25_and_skips_dense_without_vectors():
    index = rag.load_chunk_index("./data/chunk_index.json")
    cases = load_rag_cases()
    results, details = evaluate_methods(cases, index, ks=(1, 5))
    assert results["dense"] is None and results["hybrid"] is None  # 没有缓存时不偷偷调用 API
    for value in results["bm25"]["@5"].values():
        assert 0.0 <= value <= 1.0
    assert results["bm25"]["@5"]["recall"] >= results["bm25"]["@1"]["recall"]


def test_evaluate_methods_with_fake_query_vectors():
    index = [("证据一 在这里", 0, [1.0, 0.0]), ("证据二 在这里", 1, [0.0, 1.0])]
    cases = [{"question": "证据一", "gold_evidence": ["证据一"]}]
    results, _ = evaluate_methods(cases, index, ks=(1,), query_vectors={"证据一": [1.0, 0.0]})
    assert results["dense"]["@1"]["mrr"] == 1.0
    assert results["hybrid"]["@1"]["hit"] == 1.0


def test_legacy_evaluate_retrieval_supports_gold_ids():
    index = [("a", 0, [1.0, 0.0]), ("b", 1, [0.0, 1.0])]
    cases = [{"question": "q", "gold_ids": [1]}]
    hit, recall, full = evaluate_retrieval(cases, index, top_k=1, query_vectors={"q": [0.0, 1.0]})
    assert (hit, recall, full) == (1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        evaluate_retrieval([], index)


def test_source_metadata_roundtrip(tmp_path):
    from rag import attach_source_metadata, load_chunk_index, save_chunk_index, source_metadata_for_item
    index = build_chunk_index(
        [("hello world", 0, 11)],
        embed_fn=lambda _t: [1.0, 0.0],
        source={"source_file": "doc.txt", "title": "Hello"},
    )
    path = tmp_path / "idx.json"
    save_chunk_index(index, path)
    loaded = load_chunk_index(path)
    assert loaded[0][3]["source_file"] == "doc.txt"
    meta = source_metadata_for_item(loaded[0])
    assert meta["char_start"] == 0 and meta["char_end"] == 11
    hits = attach_source_metadata([("hello world", 0.9, 0)], loaded)
    assert hits[0]["source"]["title"] == "Hello"
