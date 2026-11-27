# -*- coding: utf-8 -*-
"""知识块溯源与引用 validity / support：全部离线，不调用 Embedding 或 Qwen。"""
import json

import pytest

from citations import (
    SUPPORT_TOKEN_COVERAGE,
    claim_supported_by_chunk,
    collect_retrieved_hits,
    evaluate_answer_citations,
    extract_retrieved_hits,
    parse_citations,
)
from evaluate_agent import compute_metrics, score_case
from rag import (
    attach_source_metadata,
    build_chunk_index,
    chunk_key,
    format_knowledge_hits,
    search_by_method,
    source_metadata_for_item,
    split_text,
)
from tools import _tool_search_knowledge, search_research_knowledge


INDEX = [
    ("# 我的科研主线：DFB 激光\nlambda 选择方法 在验证集上完成，避免信息泄露。", 0, [0.0, 1.0]),
    ("无关内容 MNIST 分类准确率 98.5", 1, [1.0, 0.0]),
    ("lambda", 2, [0.7, 0.7]),
]
QUESTION = "lambda 选择"
SOURCE_INDEX = [
    ("Ridge Regression 的 lambda 在验证集上选择。", 0, [0.0, 1.0],
     {"source_file": "notes.md", "title": "正则化", "section": "lambda", "char_start": 0, "char_end": 40}),
    ("MNIST 准确率与 Nv 有关。", 1, [1.0, 0.0],
     {"source_file": "results.md", "page": 3}),
]


def test_legacy_index_exposes_chunk_id_key_and_inferred_title():
    meta = source_metadata_for_item(INDEX[0])
    assert meta["chunk_id"] == 0
    assert meta["chunk_key"] == chunk_key(INDEX[0][0])
    assert meta["title"] == "我的科研主线：DFB 激光"
    assert meta["section"] == "我的科研主线：DFB 激光"
    assert "source_file" not in meta  # 旧索引没有文件名，不能虚构


def test_stored_source_fields_win_over_inferred_heading():
    item = ("# 推断标题\n正文", 7, [0.0], {"source_file": "paper.md", "title": "存好的标题", "page": 2})
    meta = source_metadata_for_item(item)
    assert meta["title"] == "存好的标题"
    assert meta["source_file"] == "paper.md"
    assert meta["page"] == 2
    assert meta["section"] == "推断标题"
    assert meta["chunk_id"] == 7


def test_section_is_inherited_from_earlier_chunk_heading():
    hits = attach_source_metadata(
        [(INDEX[2][0], 0.1, 2)],
        INDEX,
    )
    source = hits[0]["source"]
    assert source["chunk_id"] == 2
    assert source["title"] == "我的科研主线：DFB 激光"
    assert source["section"] == "我的科研主线：DFB 激光"
    assert "source_file" not in source


def test_dense_bm25_hybrid_hits_all_carry_source_metadata():
    for method in ("dense", "bm25", "hybrid"):
        raw = search_by_method(
            method, QUESTION, SOURCE_INDEX, top_k=2, query_vector=[0.0, 1.0],
        )
        assert raw, method
        assert all(len(item) == 3 for item in raw), method  # 检索层仍是三元组
        hits = attach_source_metadata(raw, SOURCE_INDEX)
        assert hits[0]["source"]["source_file"] in {"notes.md", "results.md"}
        assert hits[0]["chunk_id"] == hits[0]["source"]["chunk_id"]
        assert hits[0]["chunk_key"] == chunk_key(hits[0]["text"])
        formatted = format_knowledge_hits(raw, SOURCE_INDEX)
        assert formatted["hits"][0]["source"]["source_file"]


def test_search_research_knowledge_still_returns_triples_by_default():
    result = search_research_knowledge(
        QUESTION, SOURCE_INDEX, top_k=1, method="bm25",
    )
    assert result[0][2] == 0
    assert len(result[0]) == 3


def test_build_chunk_index_writes_optional_source_and_offsets():
    windows = split_text("abcdefghijklmnopqrst", size=8, overlap=2, return_offsets=True)
    assert windows[0] == ("abcdefgh", 0, 8)
    index = build_chunk_index(
        windows,
        embed_fn=lambda _t: [1.0, 0.0],
        source={"source_file": "notes.md", "title": "文档"},
    )
    assert len(index[0]) == 4
    assert index[0][3]["source_file"] == "notes.md"
    assert index[0][3]["char_start"] == 0
    assert index[0][3]["char_end"] == 8
    # 不传来源时仍是三元组
    plain = build_chunk_index(["abc"], embed_fn=lambda _t: [1.0])
    assert len(plain[0]) == 3


def test_tool_output_includes_source_fields(monkeypatch):
    import tools

    def fake_get_chunk_index():
        return SOURCE_INDEX
    fake_get_chunk_index.cache_clear = lambda: None
    monkeypatch.setattr(tools, "get_chunk_index", fake_get_chunk_index)
    monkeypatch.setattr(
        tools, "search_research_knowledge",
        lambda question: search_research_knowledge(question, SOURCE_INDEX, top_k=1, method="bm25"),
    )
    payload = _tool_search_knowledge(QUESTION)
    hit = payload["hits"][0]
    assert hit["chunk_id"] == 0
    assert hit["source"]["source_file"] == "notes.md"
    assert hit["source"]["title"] == "正则化"
    assert hit["text"].startswith("Ridge Regression")
    assert extract_retrieved_hits(json.dumps(payload, ensure_ascii=False))[0]["source_file"] == "notes.md"


def test_parse_citations_accepts_documented_forms():
    text = "结论 A [chunk_id:12]。结论 B [chunk_key:abcdef123456]。结论 C [source:notes.md#0]。见参考资料2"
    parsed = parse_citations(text)
    assert [c.get("chunk_id") or c.get("chunk_key") or (c.get("source_file"), c.get("ref_index")) for c in parsed][0] == 12
    assert parsed[1]["chunk_key"] == "abcdef123456"
    assert parsed[2]["source_file"] == "notes.md" and parsed[2]["chunk_id"] == 0
    assert parsed[3]["ref_index"] == 2


def _hits():
    return attach_source_metadata(
        [(SOURCE_INDEX[0][0], 1.0, 0), (SOURCE_INDEX[1][0], 0.5, 1)],
        SOURCE_INDEX,
    )


def test_validity_positive_retrieved_chunk_id():
    report = evaluate_answer_citations(
        "lambda 在验证集上选择 [chunk_id:0]。",
        _hits(),
    )
    assert report["validity"]["total"] == 1
    assert report["validity"]["valid"] == 1
    assert report["validity"]["rate"] == 1.0


def test_validity_negative_unretrieved_chunk_id():
    report = evaluate_answer_citations(
        "另一篇文献写了准确率 99 [chunk_id:99]。",
        _hits(),
    )
    assert report["validity"]["valid"] == 0
    assert report["validity"]["rate"] == 0.0
    assert report["validity"]["items"][0]["reason"] == "citation not in retrieved chunks"
    # 无效引用不进入 support 分母
    assert report["support"]["total"] == 0
    assert report["support"]["rate"] is None


def test_validity_source_file_and_ref_index():
    hits = _hits()
    ok = evaluate_answer_citations("结论来自 [source:notes.md#0]。", hits)
    assert ok["validity"]["rate"] == 1.0
    by_file = evaluate_answer_citations("结论来自 [source:notes.md]。", hits)
    assert by_file["validity"]["rate"] == 1.0
    missing_file = evaluate_answer_citations("结论来自 [source:missing.txt]。", hits)
    assert missing_file["validity"]["rate"] == 0.0
    by_ref = evaluate_answer_citations("lambda 在验证集上选择。参考资料1", hits)
    assert by_ref["validity"]["rate"] == 1.0
    bad_ref = evaluate_answer_citations("编造 参考资料9", hits)
    assert bad_ref["validity"]["rate"] == 0.0


def test_support_positive_numbers_and_tokens():
    report = evaluate_answer_citations(
        "Ridge Regression 的 lambda 在验证集上选择 [chunk_id:0]。",
        _hits(),
    )
    assert report["validity"]["rate"] == 1.0
    assert report["support"]["total"] == 1
    assert report["support"]["supported"] == 1
    assert report["support"]["rate"] == 1.0


def test_support_negative_missing_number():
    report = evaluate_answer_citations(
        "lambda 在验证集上选择且准确率达到 98.5 [chunk_id:0]。",
        _hits(),
    )
    assert report["validity"]["rate"] == 1.0  # 来源检索到了，但块撑不住数字
    assert report["support"]["rate"] == 0.0
    assert any("missing number" in r for r in report["support"]["items"][0]["reasons"])


def test_support_negative_low_token_coverage():
    report = evaluate_answer_citations(
        "Quadratic Memory Capacity 与 Intensity Readout 的差异很大 [chunk_id:0]。",
        _hits(),
    )
    assert report["validity"]["rate"] == 1.0
    assert report["support"]["rate"] == 0.0
    assert any("token coverage" in r for r in report["support"]["items"][0]["reasons"])


def test_support_constant_is_fixed():
    assert SUPPORT_TOKEN_COVERAGE == 0.5
    supported, reasons, detail = claim_supported_by_chunk(
        "lambda 在验证集上选择",
        "Ridge Regression 的 lambda 在验证集上选择。",
    )
    assert supported is True
    assert detail["token_coverage"] >= SUPPORT_TOKEN_COVERAGE


def test_no_citations_leave_rates_none():
    report = evaluate_answer_citations("这里完全没有引用。", _hits())
    assert report["validity"]["total"] == 0
    assert report["validity"]["rate"] is None
    assert report["support"]["rate"] is None


def test_legacy_triple_payload_is_accepted():
    payload = [("Ridge 的 lambda 在验证集上选择", 1.0, 0)]
    report = evaluate_answer_citations("lambda 在验证集上选择 [chunk_id:0]。", payload)
    assert report["validity"]["rate"] == 1.0
    assert report["support"]["rate"] == 1.0


def test_collect_retrieved_hits_skips_other_tools():
    tool_results = [
        ("find_experiment_by_id", json.dumps({"id": 1})),
        ("search_research_knowledge", json.dumps(format_knowledge_hits(
            [(SOURCE_INDEX[0][0], 1.0, 0)], SOURCE_INDEX
        ), ensure_ascii=False)),
    ]
    hits = collect_retrieved_hits(tool_results)
    assert len(hits) == 1 and hits[0]["chunk_id"] == 0


def test_citation_metrics_do_not_change_task_success():
    case = {"question": "q", "expected_tools": ["search_research_knowledge"],
            "answer_must_contain": ["lambda"]}
    result = {
        "answer": "lambda 很好 [chunk_id:99]",
        "status": "completed",
        "rounds": 2,
        "trace": [{"tool": "search_research_knowledge", "status": "ok",
                   "result_preview": json.dumps(format_knowledge_hits(
                       [(SOURCE_INDEX[0][0], 1.0, 0)], SOURCE_INDEX), ensure_ascii=False)}],
        "retrieved_knowledge": attach_source_metadata(
            [(SOURCE_INDEX[0][0], 1.0, 0)], SOURCE_INDEX
        ),
    }
    record = score_case(case, result, None, 1.0)
    assert record["success"] is True
    assert record["failure_reasons"] == []
    assert record["citation_validity"]["rate"] == 0.0
    assert "citation" not in " ".join(record["failure_reasons"])

    good = dict(result)
    good["answer"] = "Ridge 的 lambda 在验证集上选择 [chunk_id:0]"
    good_record = score_case(case, good, None, 1.0)
    assert good_record["success"] is True
    assert good_record["citation_validity"]["rate"] == 1.0
    assert good_record["citation_support"]["rate"] == 1.0

    metrics = compute_metrics([record, good_record])
    assert metrics["task_success_rate"] == 1.0
    assert metrics["citation_validity_rate"] == pytest.approx(0.5)
    assert metrics["citation_support_rate"] == 1.0  # 只有有效引用进入 support
    assert "citation_validity_rate" in metrics
