"""RAG 检索评测：Dense / BM25 / Hybrid(RRF) / Hybrid+Reranker 在同一测试集上对比。

    python evaluate_rag.py                      # 离线：只跑 BM25；若已有查询向量缓存，同时跑 Dense 和 Hybrid
    python evaluate_rag.py --embed              # 调用 Embedding API 为测试问题生成向量并缓存（会消耗少量额度）
    python evaluate_rag.py --embed --rerank     # 在上述基础上临时开启 Hybrid+Reranker 真实对照（不改 .env 默认）
    python evaluate_rag.py --rerank-demo        # 一次真实 qwen3-rerank 演示，不是质量结论

检索指标与 Agent 端到端评测分开报告。hybrid_rerank 只在本次跑法里按参数临时开启，
不会修改 RAG_RERANK_ENABLED 的默认值。没有 --embed / 缓存或 --rerank / rerank_fn 时，
对应路径会被跳过，不会偷偷调用 Embedding 或 Rerank API。

========================== 标注与分组 ==========================
测试集 data/rag_eval_cases.json 标注“证据片段” gold_evidence：答案依据的原文短语。
某个检索结果块包含任意一条证据片段，就认为它是相关块。

split=existing：2026-11-10 / 2026-11-21 已经用过的 12 题，只补充分组标签，不改题目和证据。
split=dev：在开发集新增的更难题，不是 holdout；不得根据 holdout 结果改这些题或改参。
split=holdout：独立留出题，题目和金标冻结，不得改动。

========================== 指标定义 ==========================
对第 q 题，G_q 为证据片段集合，R_q 为 Top-K 检索结果（按名次排列）。
  Hit@K          = (1/Q) Σ 1[Top-K 中至少有一个相关块]
  Recall@K       = (1/Q) Σ |{g ∈ G_q : g 出现在 Top-K 某个块中}| / |G_q|
  FullCoverage@K = (1/Q) Σ 1[G_q 中所有证据都出现在 Top-K 中]
  MRR@K          = (1/Q) Σ 1 / rank_q，rank_q 为第一个相关块的名次；Top-K 内没有则记 0
"""
import argparse
import json
import time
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
COMPARE_METHODS = ("dense", "bm25", "hybrid", "hybrid_rerank")
RAG_SPLITS = ("existing", "dev", "holdout")


def load_rag_cases(path=DEFAULT_CASES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def resolve_rag_split(case: dict) -> str:
    """历史 12 题即使漏标也记为 existing；显式 split=dev 进入开发集；只有显式 split=holdout 才进入留出集。"""
    split = case.get("split")
    if split == "holdout":
        return "holdout"
    if split == "dev":
        return "dev"
    return "existing"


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


def run_method(method, question, chunk_index, k, query_vector=None,
               rerank_fn=None, allow_real_rerank=False):
    if method == "bm25":
        return search_chunks_bm25(question, chunk_index, k), {}
    if method == "dense":
        return search_chunks(question, chunk_index, k, query_vector=query_vector), {}
    if method == "hybrid":
        return search_chunks_hybrid(question, chunk_index, k, query_vector=query_vector), {}
    if method == "hybrid_rerank":
        if rerank_fn is None and not allow_real_rerank:
            raise RuntimeError("hybrid_rerank skipped: no rerank_fn and real rerank not enabled")
        from tools import search_research_knowledge
        hits, meta = search_research_knowledge(
            question, chunk_index, top_k=k, method="hybrid",
            query_vector=query_vector, rerank=True, rerank_fn=rerank_fn,
            on_error="fallback", return_metadata=True,
        )
        return hits, meta
    raise ValueError(f"unknown method: {method}")


def _method_needs_vectors(method: str) -> bool:
    return method in {"dense", "hybrid", "hybrid_rerank"}


def _can_run_method(method, cases, query_vectors, rerank_fn, allow_real_rerank):
    if _method_needs_vectors(method) and not all(c["question"] in (query_vectors or {}) for c in cases):
        return False, "缺少查询向量缓存，运行 --embed 生成"
    if method == "hybrid_rerank" and rerank_fn is None and not allow_real_rerank:
        return False, "未提供 rerank_fn，也未使用 --rerank，跳过以免调用真实 Rerank API"
    return True, None


def _empty_sums(ks):
    return {k: {"hit": 0.0, "recall": 0.0, "full_coverage": 0.0, "mrr": 0.0} for k in ks}


def _avg_sums(sums, n, ks):
    if not n:
        return None
    return {f"@{k}": {name: value / n for name, value in sums[k].items()} for k in ks}


def evaluate_methods(cases, chunk_index, ks=(1, 3, 5), methods=METHODS, query_vectors=None,
                     rerank_fn=None, allow_real_rerank=False):
    """返回 {method: {"@K": {metric: value}}} 以及逐题明细。

    dense / hybrid / hybrid_rerank 需要 query_vectors[question]；缺失时跳过该方法（不会偷偷调用 API）。
    hybrid_rerank 还需要 rerank_fn 或 allow_real_rerank=True，否则跳过。
    """
    if not cases:
        raise ValueError("测试问题不能为空")
    query_vectors = query_vectors or {}
    max_k = max(ks)
    results, details = {}, []
    # 跳过原因挂在函数属性上，保持返回值仍是 (results, details)，兼容旧测试。
    skip_reasons = {}
    for method in methods:
        ok, reason = _can_run_method(method, cases, query_vectors, rerank_fn, allow_real_rerank)
        if not ok:
            results[method] = None
            skip_reasons[method] = reason
            continue
        sums = _empty_sums(ks)
        for case in cases:
            started = time.perf_counter()
            ranked, meta = run_method(
                method, case["question"], chunk_index, max_k,
                query_vectors.get(case["question"]),
                rerank_fn=rerank_fn, allow_real_rerank=allow_real_rerank,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000
            chunks = [r[0] for r in ranked]
            row = {
                "method": method,
                "id": case.get("id"),
                "question": case["question"],
                "split": resolve_rag_split(case),
                "retrieved_ids": [r[2] for r in ranked],
                "elapsed_ms": elapsed_ms,
                "rerank_applied": bool((meta or {}).get("rerank_applied")),
                "fallback_reason": (meta or {}).get("fallback_reason"),
                "retrieve_ms": (meta or {}).get("retrieve_ms"),
                "rerank_ms": (meta or {}).get("rerank_ms"),
                "usage_tokens": (meta or {}).get("usage_tokens"),
                "cost": (meta or {}).get("cost"),
                "fallback_to": (meta or {}).get("fallback_to"),
                "rerank_retries": int((meta or {}).get("rerank_retries") or 0),
                "rerank_attempts": int((meta or {}).get("rerank_attempts") or 0),
                **{f"@{k}": score_ranking(chunks, case["gold_evidence"], k) for k in ks},
            }
            details.append(row)
            for k in ks:
                for name, value in row[f"@{k}"].items():
                    sums[k][name] += value
        results[method] = {f"@{k}": {n: v / len(cases) for n, v in sums[k].items()} for k in ks}
    evaluate_methods.last_skipped = skip_reasons
    return results, details


def summarize_by_split(details, cases, ks=(1, 3, 5), methods=COMPARE_METHODS) -> dict:
    """按 existing / dev / holdout 单独汇总；没有该分组或该方法未跑时为 None。"""
    cases_by_split = {split: [c for c in cases if resolve_rag_split(c) == split] for split in RAG_SPLITS}
    counts = {split: len(items) for split, items in cases_by_split.items()}
    out = {"n_by_split": counts, "results_by_split": {}}
    for method in methods:
        method_rows = [d for d in details if d.get("method") == method]
        if not method_rows:
            out["results_by_split"][method] = {split: None for split in RAG_SPLITS}
            continue
        split_block = {}
        for split in RAG_SPLITS:
            rows = [d for d in method_rows if d.get("split") == split]
            if not rows:
                split_block[split] = None
                continue
            sums = _empty_sums(ks)
            for row in rows:
                for k in ks:
                    for name, value in row[f"@{k}"].items():
                        sums[k][name] += value
            split_block[split] = _avg_sums(sums, len(rows), ks)
        out["results_by_split"][method] = split_block
    return out


FALLBACK_QUALITY_WARNING_RATE = 0.3


def summarize_reliability(details, methods=COMPARE_METHODS) -> dict:
    """按方法汇总成功次数、降级次数、降级落到何处、重试次数。不编造费用。"""
    out = {"by_method": {}, "quality_warning": None}
    any_mass_fallback = False
    for method in methods:
        rows = [d for d in details if d.get("method") == method]
        if not rows:
            out["by_method"][method] = None
            continue
        n = len(rows)
        fallback_rows = [d for d in rows if d.get("fallback_reason")]
        applied_rows = [d for d in rows if d.get("rerank_applied")]
        retry_then_ok = [
            d for d in rows
            if int(d.get("rerank_retries") or 0) > 0 and d.get("rerank_applied")
        ]
        tokens = [d.get("usage_tokens") for d in rows if d.get("usage_tokens") is not None]
        fallback_to = sorted({d.get("fallback_to") for d in fallback_rows if d.get("fallback_to")})
        reasons = [
            {
                "id": d.get("id"),
                "reason": d.get("fallback_reason"),
                "fallback_to": d.get("fallback_to"),
                "rerank_retries": int(d.get("rerank_retries") or 0),
                "rerank_attempts": int(d.get("rerank_attempts") or 0),
            }
            for d in fallback_rows
        ]
        fallback_count = len(fallback_rows)
        mass_fallback = bool(fallback_count and fallback_count / n >= FALLBACK_QUALITY_WARNING_RATE)
        if mass_fallback:
            any_mass_fallback = True
        out["by_method"][method] = {
            "n": n,
            "success_without_fallback": n - fallback_count,
            "fallback_count": fallback_count,
            "rerank_applied_count": len(applied_rows),
            "retry_count_total": sum(int(d.get("rerank_retries") or 0) for d in rows),
            "attempt_count_total": sum(int(d.get("rerank_attempts") or 0) for d in rows),
            "retry_then_success_count": len(retry_then_ok),
            "fallback_to": fallback_to,
            "fallback_reasons": reasons,
            "usage_tokens_sum": sum(tokens) if tokens else None,
            "cost": "unknown",
            "mass_fallback": mass_fallback,
        }
    if any_mass_fallback:
        out["quality_warning"] = (
            "本次 hybrid_rerank（或其他带 rerank 的方法）出现大面积降级，"
            "不得把这次跑当成已验证的检索质量或准确率提升；这是降级跑次。"
        )
    return out


def evaluate_retrieval(test_cases, chunk_index, top_k=5, method="dense", query_vectors=None):
    """兼容旧接口：返回 (hit_at_k, recall_at_k, full_coverage_at_k)。

    用例可以使用 gold_evidence（推荐）或旧的 gold_ids。
    """
    if not test_cases:
        raise ValueError("测试问题不能为空")
    hit = recall = full = 0.0
    for case in test_cases:
        vector = (query_vectors or {}).get(case["question"])
        ranked, _meta = run_method(method, case["question"], chunk_index, top_k, vector)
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


def _fmt_metric_row(method, k_label, metrics):
    return (f"| {method} | {k_label} | {metrics['hit']:.3f} | {metrics['recall']:.3f} | "
            f"{metrics['full_coverage']:.3f} | {metrics['mrr']:.3f} |")


def write_report(results, details, report_dir=DEFAULT_REPORT_DIR, *,
                 skipped=None, split_summary=None, run_info=None,
                 reliability=None) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path, md_path = report_dir / f"rag_eval_{stamp}.json", report_dir / f"rag_eval_{stamp}.md"
    payload = {"created_at": stamp, "results": results, "details": details}
    if skipped:
        payload["skipped"] = skipped
    if split_summary:
        payload["split_summary"] = split_summary
    if run_info:
        payload["run_info"] = run_info
    if reliability is None:
        reliability = summarize_reliability(details)
    payload["reliability"] = reliability
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    lines = [f"# RAG 检索评测（{stamp}）", ""]
    if run_info:
        lines += [
            f"- 样本：全部 n={run_info.get('n_total')}，"
            f"existing n={run_info.get('n_existing')}，"
            f"dev n={run_info.get('n_dev')}，holdout n={run_info.get('n_holdout')}",
            f"- 是否使用真实 Embedding API：{run_info.get('used_real_embedding')}",
            f"- 是否使用真实 Rerank API：{run_info.get('used_real_rerank')}",
            f"- RAG_RERANK_ENABLED 默认值未被本次跑法修改；Hybrid+Reranker 仅按命令行参数临时开启。",
            f"- 这些是检索指标（Hit / Recall / FullCoverage / MRR），不是 Agent 端到端任务成功率。本套件不计算 nDCG。",
            f"- 对照 2026-11-27 旧报告时：existing（12 题）和 holdout（8 题）金标未改，可按分组比；"
            f"全部样本因新增 dev 题而变大，不能把 overall 直接写成方法提升。",
            "",
        ]
    lines += ["| 方法 | K | Hit | Recall | FullCoverage | MRR |",
              "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for method, by_k in results.items():
        if by_k is None:
            reason = (skipped or {}).get(method, "未运行（缺少查询向量缓存，运行 --embed 生成）")
            lines.append(f"| {method} | - | 未运行（{reason}） | | | |")
            continue
        for k, m in by_k.items():
            lines.append(_fmt_metric_row(method, k[1:], m))

    if split_summary:
        lines += ["", "## 按分组", "",
                  "existing 是 2026-11 已用过的 12 题，与旧报告对照请看这一组；"
                  "dev 是本阶段在开发集新增的更难题，不是 holdout；"
                  "holdout 题目与金标未改。不要把 holdout 或 dev 小样本上的高低差夸大成确定的方法优势。", ""]
        for split in RAG_SPLITS:
            n = (split_summary.get("n_by_split") or {}).get(split, 0)
            if not n:
                continue
            lines += [f"### {split}（n={n}）", "",
                      "| 方法 | K | Hit | Recall | FullCoverage | MRR |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"]
            for method, block in (split_summary.get("results_by_split") or {}).items():
                by_k = (block or {}).get(split)
                if not by_k:
                    lines.append(f"| {method} | - | 未运行或该分组无题目 | | | |")
                    continue
                for k, m in by_k.items():
                    lines.append(_fmt_metric_row(method, k[1:], m))
            lines.append("")

    lines += ["", "## 降级与重试", ""]
    lines += [
        "| 方法 | 题数 | 成功（无降级） | 降级次数 | 降级落到 | 重试次数合计 | 尝试次数合计 | 重试后成功 | usage_tokens合计 | cost |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    rel_methods = (reliability or {}).get("by_method") or {}
    for method, block in rel_methods.items():
        if not block:
            lines.append(f"| {method} | - | 未运行 | | | | | | | |")
            continue
        fallback_to = ", ".join(str(x) for x in (block.get("fallback_to") or [])) or "-"
        tokens = block.get("usage_tokens_sum")
        tokens_s = "-" if tokens is None else str(tokens)
        lines.append(
            f"| {method} | {block['n']} | {block['success_without_fallback']} | "
            f"{block['fallback_count']} | {fallback_to} | {block['retry_count_total']} | "
            f"{block['attempt_count_total']} | {block['retry_then_success_count']} | "
            f"{tokens_s} | {block.get('cost', 'unknown')} |"
        )
    lines.append("")
    warning = (reliability or {}).get("quality_warning")
    if warning:
        lines += [f"**注意：{warning}**", ""]

    fallbacks = [d for d in details if d.get("fallback_reason")]
    if fallbacks:
        lines += ["### 降级明细", ""]
        for row in fallbacks:
            retries = row.get("rerank_retries") or 0
            fell = row.get("fallback_to") or "-"
            lines.append(
                f"- {row.get('id')} ({row.get('method')}): 降级到 {fell}，"
                f"重试 {retries} 次后仍失败：{row.get('fallback_reason')}"
            )
        lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path


def run_rerank_demo(question: str, chunk_index, *, query_vector=None, top_k=5,
                    candidate_k=20, report_dir=DEFAULT_REPORT_DIR) -> dict:
    """一次真实 qwen3-rerank 演示：比较 Hybrid 与 Hybrid+Reranker 的顺序，不作为质量结论。"""
    from tools import search_research_knowledge

    if query_vector is None:
        query_vector = get_embedding(question)
        used_real_embedding = True
    else:
        used_real_embedding = False

    hybrid, hybrid_meta = search_research_knowledge(
        question, chunk_index, top_k=top_k, method="hybrid",
        query_vector=query_vector, candidate_k=candidate_k,
        rerank=False, return_metadata=True,
    )
    reranked, rerank_meta = search_research_knowledge(
        question, chunk_index, top_k=top_k, method="hybrid",
        query_vector=query_vector, candidate_k=candidate_k,
        rerank=True, rerank_fn=None, on_error="fallback", return_metadata=True,
    )
    demo = {
        "question": question,
        "used_real_embedding": used_real_embedding,
        "used_real_rerank": True,
        "rerank_model": get_settings().rag_rerank_model,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "hybrid_ids": [item[2] for item in hybrid],
        "reranked_ids": [item[2] for item in reranked],
        "order_changed": [item[2] for item in hybrid] != [item[2] for item in reranked],
        "hybrid_meta": hybrid_meta,
        "rerank_meta": rerank_meta,
        "cost": (rerank_meta or {}).get("cost", "unknown"),
        "fallback_reason": (rerank_meta or {}).get("fallback_reason"),
        "note": "这是一次真实 API 演示，只报告重排前后的顺序、耗时和是否降级，不能写成检索质量提升。",
    }
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"rag_rerank_demo_{stamp}.json"
    md_path = report_dir / f"rag_rerank_demo_{stamp}.md"
    json_path.write_text(json.dumps(demo, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    lines = [
        f"# qwen3-rerank 演示（{stamp}）", "",
        "这是一次真实百炼 `qwen3-rerank` 调用演示，不是对照实验的质量结论。单次顺序变化不能写成检索提升。", "",
        f"- 问题：{question}",
        f"- 模型：{demo['rerank_model']}",
        f"- 是否真实 Embedding：{demo['used_real_embedding']}",
        f"- 是否真实 Rerank：{demo['used_real_rerank']}",
        f"- Hybrid 顺序（chunk_id）：{demo['hybrid_ids']}",
        f"- Hybrid+Reranker 顺序（chunk_id）：{demo['reranked_ids']}",
        f"- 顺序是否变化：{demo['order_changed']}",
        f"- retrieve_ms：{(rerank_meta or {}).get('retrieve_ms')}",
        f"- rerank_ms：{(rerank_meta or {}).get('rerank_ms')}",
        f"- total_ms：{(rerank_meta or {}).get('total_ms')}",
        f"- rerank_applied：{(rerank_meta or {}).get('rerank_applied')}",
        f"- fallback_reason：{demo['fallback_reason']}",
        f"- fallback_to：{(rerank_meta or {}).get('fallback_to')}",
        f"- rerank_retries：{(rerank_meta or {}).get('rerank_retries')}",
        f"- rerank_attempts：{(rerank_meta or {}).get('rerank_attempts')}",
        f"- usage_tokens：{(rerank_meta or {}).get('usage_tokens')}",
        f"- cost：{demo['cost']}",
        "",
        "本次演示没有修改 `.env` 里的 `RAG_RERANK_ENABLED`，默认仍为关闭。",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    demo["json_path"] = str(json_path)
    demo["md_path"] = str(md_path)
    return demo


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchPilot RAG 检索评测")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--index", default=None, help="默认使用 CHUNK_INDEX_PATH")
    parser.add_argument("--embed", action="store_true", help="调用 Embedding API 生成并缓存查询向量")
    parser.add_argument("--rerank", action="store_true",
                        help="本次跑法临时开启 Hybrid+Reranker 真实对照，不改 RAG_RERANK_ENABLED 默认值")
    parser.add_argument("--rerank-demo", action="store_true",
                        help="只做一次真实 qwen3-rerank 演示，不作为质量结论")
    parser.add_argument("--demo-question", default=None,
                        help="演示问题，默认使用 existing 集中的 ridge_lambda_selection")
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    args = parser.parse_args(argv)

    chunk_index = load_chunk_index(args.index or get_settings().chunk_index_path)
    cases = load_rag_cases(args.cases)
    problems = validate_cases(cases, chunk_index)
    if problems:
        raise SystemExit("测试集标注与索引不一致：\n" + "\n".join(problems))

    if args.rerank_demo:
        question = args.demo_question
        if not question:
            chosen = next((c for c in cases if c.get("id") == "ridge_lambda_selection"), cases[0])
            question = chosen["question"]
        cached = load_query_vectors()
        demo = run_rerank_demo(
            question, chunk_index,
            query_vector=cached.get(question),
            report_dir=args.report_dir,
        )
        print("qwen3-rerank 演示已保存：", demo["json_path"], demo["md_path"])
        print("顺序是否变化：", demo["order_changed"], "fallback：", demo["fallback_reason"], "cost：", demo["cost"])
        print(demo["note"])
        if not (args.embed or args.rerank):
            return demo

    vectors = build_query_vectors(cases) if args.embed else load_query_vectors()
    used_real_embedding = bool(args.embed)
    used_real_rerank = bool(args.rerank)
    if args.rerank and get_settings().rag_rerank_enabled:
        print("注意：配置里 RAG_RERANK_ENABLED 已是 true，但本次对照仍只通过 --rerank 临时开启评测路径，未改默认值。")

    results, details = evaluate_methods(
        cases, chunk_index, methods=COMPARE_METHODS, query_vectors=vectors,
        allow_real_rerank=used_real_rerank,
    )
    skipped = getattr(evaluate_methods, "last_skipped", {})
    split_summary = summarize_by_split(details, cases)
    run_info = {
        "n_total": len(cases),
        "n_existing": sum(1 for c in cases if resolve_rag_split(c) == "existing"),
        "n_dev": sum(1 for c in cases if resolve_rag_split(c) == "dev"),
        "n_holdout": sum(1 for c in cases if resolve_rag_split(c) == "holdout"),
        "used_real_embedding": used_real_embedding,
        "used_real_rerank": used_real_rerank,
        "methods": list(COMPARE_METHODS),
    }
    reliability = summarize_reliability(details)
    for method, by_k in results.items():
        if by_k is None:
            print(f"{method}: 跳过（{skipped.get(method)}）")
            continue
        for k, m in by_k.items():
            print(f"{method:>14} {k}: Hit={m['hit']:.3f} Recall={m['recall']:.3f} "
                  f"FullCov={m['full_coverage']:.3f} MRR={m['mrr']:.3f}")
    for method, block in (reliability.get("by_method") or {}).items():
        if not block:
            continue
        print(
            f"{method:>14} 可靠性: 成功(无降级)={block['success_without_fallback']}/{block['n']} "
            f"降级={block['fallback_count']} 落到={block['fallback_to'] or '-'} "
            f"重试次数合计={block['retry_count_total']} 重试后成功={block['retry_then_success_count']} "
            f"tokens={block['usage_tokens_sum']} cost={block['cost']}"
        )
    if reliability.get("quality_warning"):
        print(reliability["quality_warning"])
    json_path, md_path = write_report(
        results, details, args.report_dir,
        skipped=skipped, split_summary=split_summary, run_info=run_info,
        reliability=reliability,
    )
    print("报告已保存：", json_path, md_path)
    return results


if __name__ == "__main__":
    main()
