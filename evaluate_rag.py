"""RAG 检索评测：Dense / BM25 / Hybrid(RRF) 在同一测试集上对比。

    python evaluate_rag.py                 # 离线：只跑 BM25；若已有查询向量缓存，同时跑 Dense 和 Hybrid
    python evaluate_rag.py --embed         # 调用 Embedding API 为测试问题生成向量并缓存（会消耗少量额度）

========================== 标注方式 ==========================
测试集 data/rag_eval_cases.json 不再标注易变的 chunk 序号（重新切分后序号会全部变化），
而是标注“证据片段” gold_evidence：答案依据的原文短语。
某个检索结果块包含任意一条证据片段，就认为它是相关块。

========================== 指标定义 ==========================
对第 q 题，G_q 为证据片段集合，R_q 为 Top-K 检索结果（按名次排列）。
  Hit@K          = (1/Q) Σ 1[Top-K 中至少有一个相关块]
  Recall@K       = (1/Q) Σ |{g ∈ G_q : g 出现在 Top-K 某个块中}| / |G_q|
  FullCoverage@K = (1/Q) Σ 1[G_q 中所有证据都出现在 Top-K 中]
  MRR@K          = (1/Q) Σ 1 / rank_q，rank_q 为第一个相关块的名次；Top-K 内没有则记 0
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

from config import get_settings
from rag import (
    get_embedding, load_chunk_index, search_chunks, search_chunks_bm25, search_chunks_hybrid,
)

DATA_DIR = Path(__file__).with_name("data")
DEFAULT_CASES_PATH = DATA_DIR / "rag_eval_cases.json"
DEFAULT_EMBED_CACHE = DATA_DIR / "rag_query_embeddings.json"
DEFAULT_REPORT_DIR = Path(__file__).with_name("reports")
METHODS = ("dense", "bm25", "hybrid")


def load_rag_cases(path=DEFAULT_CASES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_evidence(case: dict, chunk_index) -> dict[str, list]:
    """把证据片段映射到当前索引里的 chunk id（只用于展示和校验标注）。"""
    return {g: [c[1] for c in chunk_index if g in c[0]] for g in case["gold_evidence"]}


def validate_cases(cases, chunk_index) -> list[str]:
    """返回在当前索引中找不到的证据片段（说明标注或索引有问题）。"""
    problems = []
    for case in cases:
        if not case.get("gold_evidence"):
            problems.append(f"{case.get('id')}: gold_evidence 为空")
        for g, ids in resolve_evidence(case, chunk_index).items():
            if not ids:
                problems.append(f"{case.get('id')}: 证据片段不在索引中: {g!r}")
    return problems


def score_ranking(retrieved_chunks: list[str], gold_evidence: list[str], k: int) -> dict:
    top = retrieved_chunks[:k]
    covered = {g for g in gold_evidence if any(g in chunk for chunk in top)}
    first_rank = next((rank for rank, chunk in enumerate(top, start=1)
                       if any(g in chunk for g in gold_evidence)), None)
    return {
        "hit": 1.0 if first_rank else 0.0,
        "recall": len(covered) / len(gold_evidence),
        "full_coverage": 1.0 if len(covered) == len(gold_evidence) else 0.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
    }


def run_method(method, question, chunk_index, k, query_vector=None):
    if method == "bm25":
        return search_chunks_bm25(question, chunk_index, k)
    if method == "dense":
        return search_chunks(question, chunk_index, k, query_vector=query_vector)
    if method == "hybrid":
        return search_chunks_hybrid(question, chunk_index, k, query_vector=query_vector)
    raise ValueError(f"unknown method: {method}")


def evaluate_methods(cases, chunk_index, ks=(1, 3, 5), methods=METHODS, query_vectors=None):
    """返回 {method: {"@K": {metric: value}}} 以及逐题明细。

    dense / hybrid 需要 query_vectors[question]；缺失时跳过该方法（不会偷偷调用 API）。
    """
    if not cases:
        raise ValueError("测试问题不能为空")
    query_vectors = query_vectors or {}
    max_k = max(ks)
    results, details = {}, []
    for method in methods:
        if method in ("dense", "hybrid") and not all(c["question"] in query_vectors for c in cases):
            results[method] = None
            continue
        sums = {k: {"hit": 0.0, "recall": 0.0, "full_coverage": 0.0, "mrr": 0.0} for k in ks}
        for case in cases:
            ranked = run_method(method, case["question"], chunk_index, max_k,
                                query_vectors.get(case["question"]))
            chunks = [r[0] for r in ranked]
            for k in ks:
                for name, value in score_ranking(chunks, case["gold_evidence"], k).items():
                    sums[k][name] += value
            details.append({"method": method, "id": case.get("id"), "question": case["question"],
                            "retrieved_ids": [r[2] for r in ranked],
                            **{f"@{k}": score_ranking(chunks, case["gold_evidence"], k) for k in ks}})
        results[method] = {f"@{k}": {n: v / len(cases) for n, v in sums[k].items()} for k in ks}
    return results, details


def evaluate_retrieval(test_cases, chunk_index, top_k=5, method="dense", query_vectors=None):
    """兼容旧接口：返回 (hit_at_k, recall_at_k, full_coverage_at_k)。

    用例可以使用 gold_evidence（推荐）或旧的 gold_ids。
    """
    if not test_cases:
        raise ValueError("测试问题不能为空")
    hit = recall = full = 0.0
    for case in test_cases:
        vector = (query_vectors or {}).get(case["question"])
        ranked = run_method(method, case["question"], chunk_index, top_k, vector)
        if case.get("gold_evidence"):
            s = score_ranking([r[0] for r in ranked], case["gold_evidence"], top_k)
            hit, recall, full = hit + s["hit"], recall + s["recall"], full + s["full_coverage"]
        else:
            gold_ids = set(case["gold_ids"])
            if not gold_ids:
                raise ValueError("正确 Chunk ID 不能为空")
            got = gold_ids & {r[2] for r in ranked}
            hit += 1.0 if got else 0.0
            recall += len(got) / len(gold_ids)
            full += 1.0 if got == gold_ids else 0.0
    n = len(test_cases)
    return hit / n, recall / n, full / n


def load_query_vectors(path=DEFAULT_EMBED_CACHE) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if data.get("model") != get_settings().embedding_model:
        return {}  # 模型变了，旧向量不能与新的索引混用
    return data.get("vectors", {})


def build_query_vectors(cases, path=DEFAULT_EMBED_CACHE) -> dict:
    vectors = load_query_vectors(path)
    for case in cases:
        if case["question"] not in vectors:
            vectors[case["question"]] = get_embedding(case["question"])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"model": get_settings().embedding_model, "vectors": vectors}, f, ensure_ascii=False)
    return vectors


def write_report(results, details, report_dir=DEFAULT_REPORT_DIR) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path, md_path = report_dir / f"rag_eval_{stamp}.json", report_dir / f"rag_eval_{stamp}.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"created_at": stamp, "results": results, "details": details}, f, ensure_ascii=False, indent=2)
    lines = [f"# RAG 检索评测（{stamp}）", "", "| 方法 | K | Hit | Recall | FullCoverage | MRR |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, by_k in results.items():
        if by_k is None:
            lines.append(f"| {method} | - | 未运行（缺少查询向量缓存，运行 --embed 生成） | | | |")
            continue
        for k, m in by_k.items():
            lines.append(f"| {method} | {k[1:]} | {m['hit']:.3f} | {m['recall']:.3f} | "
                         f"{m['full_coverage']:.3f} | {m['mrr']:.3f} |")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchPilot RAG 检索评测")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--index", default=None, help="默认使用 CHUNK_INDEX_PATH")
    parser.add_argument("--embed", action="store_true", help="调用 Embedding API 生成并缓存查询向量")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    args = parser.parse_args(argv)

    chunk_index = load_chunk_index(args.index or get_settings().chunk_index_path)
    cases = load_rag_cases(args.cases)
    problems = validate_cases(cases, chunk_index)
    if problems:
        raise SystemExit("测试集标注与索引不一致：\n" + "\n".join(problems))
    vectors = build_query_vectors(cases) if args.embed else load_query_vectors()
    results, details = evaluate_methods(cases, chunk_index, query_vectors=vectors)
    for method, by_k in results.items():
        if by_k is None:
            print(f"{method}: 跳过（没有查询向量缓存；需要时运行 python evaluate_rag.py --embed）")
            continue
        for k, m in by_k.items():
            print(f"{method:>6} {k}: Hit={m['hit']:.3f} Recall={m['recall']:.3f} "
                  f"FullCov={m['full_coverage']:.3f} MRR={m['mrr']:.3f}")
    print("报告已保存：", *write_report(results, details, args.report_dir))
    return results


if __name__ == "__main__":
    main()
