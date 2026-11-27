# -*- coding: utf-8 -*-
"""可选的百炼文本重排序（Reranker）适配层。

默认不启用、不发起网络请求。真实调用走官方 DashScope Text Rerank HTTP 接口，
可注入 rerank_fn 以便测试，避免消耗模型额度或下载本地大模型。
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Sequence

import httpx

from config import DEFAULT_RAG_RERANK_URL, get_settings

logger = logging.getLogger(__name__)

# 官方文档公示的华北 2（北京）目录价，仅作说明，不用于填写已结算账单。
# https://help.aliyun.com/zh/model-studio/qwen3-rerank
PUBLISHED_INPUT_PRICE_CNY_PER_MILLION_TOKENS_BEIJING = 0.5


class RerankError(RuntimeError):
    """Reranker 调用失败（网络、鉴权、响应格式等）。"""


RerankFn = Callable[..., Any]


def parse_rerank_response(payload: Any) -> tuple[list[tuple[int, float]], int | None]:
    """解析 DashScope 原生或 OpenAI 兼容形态的排序结果。

    返回 ([(index, relevance_score), ...], usage_tokens 或 None)。
    """
    if not isinstance(payload, dict):
        raise RerankError("Rerank 响应不是 JSON 对象")
    results = None
    output = payload.get("output")
    if isinstance(output, dict) and isinstance(output.get("results"), list):
        results = output["results"]
    elif isinstance(payload.get("results"), list):
        results = payload["results"]
    if not results:
        raise RerankError("Rerank 响应缺少 results")

    ranked: list[tuple[int, float]] = []
    for item in results:
        if not isinstance(item, dict) or "index" not in item:
            raise RerankError(f"Rerank 结果项缺少 index: {item!r}")
        try:
            index = int(item["index"])
            score = float(item.get("relevance_score", item.get("score", 0.0)))
        except (TypeError, ValueError) as exc:
            raise RerankError(f"Rerank 结果项无法解析: {item!r}") from exc
        ranked.append((index, score))

    usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
    output_usage = output.get("usage") if isinstance(output, dict) and isinstance(output.get("usage"), dict) else {}
    tokens = usage.get("total_tokens", usage.get("prompt_tokens",
                      output_usage.get("total_tokens", output_usage.get("prompt_tokens"))))
    try:
        usage_tokens = int(tokens) if tokens is not None else None
    except (TypeError, ValueError):
        usage_tokens = None
    return ranked, usage_tokens


def call_dashscope_rerank(
    query: str,
    documents: Sequence[str],
    *,
    top_n: int | None = None,
    api_key: str | None = None,
    url: str | None = None,
    model: str | None = None,
    timeout_seconds: float | None = None,
    http_post=None,
) -> tuple[list[tuple[int, float]], int | None]:
    """调用官方 DashScope 文本排序 HTTP 接口。测试中请注入 http_post 或 rerank_fn，不要走这里打真实 API。"""
    settings = get_settings()
    api_key = api_key if api_key is not None else settings.dashscope_api_key
    if not api_key:
        raise RerankError("缺少 DASHSCOPE_API_KEY，无法调用 Reranker")
    url = url or settings.rag_rerank_url or DEFAULT_RAG_RERANK_URL
    model = model or settings.rag_rerank_model
    timeout_seconds = settings.rag_rerank_timeout_seconds if timeout_seconds is None else timeout_seconds
    if top_n is None:
        top_n = len(documents)

    body = {
        "model": model,
        "input": {"query": query, "documents": list(documents)},
        "parameters": {"top_n": top_n, "return_documents": False},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _default_post(target, json, headers, timeout):
        with httpx.Client(timeout=timeout) as client:
            response = client.post(target, json=json, headers=headers)
            response.raise_for_status()
            return response.json()

    poster = http_post or _default_post
    try:
        payload = poster(url, json=body, headers=headers, timeout=timeout_seconds)
    except RerankError:
        raise
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code if exc.response is not None else "?"
        raise RerankError(f"Rerank HTTP {status}") from exc
    except Exception as exc:  # noqa: BLE001 - 统一包装为可降级错误
        raise RerankError(f"{type(exc).__name__}: {exc}") from exc
    return parse_rerank_response(payload)


def apply_rerank(
    query: str,
    candidates: Sequence[tuple],
    top_k: int,
    *,
    rerank_fn: RerankFn | None = None,
) -> tuple[list[tuple], int | None]:
    """用 Reranker 对已有候选重排，返回 (chunk, relevance_score, chunk_id) 和 usage_tokens。

    rerank_fn 可返回：
    - (ranked_pairs, usage_tokens)
    - ranked_pairs，其中每项为 (index, score) 或 {index, relevance_score}
    """
    if not candidates:
        return [], None
    documents = [item[0] for item in candidates]
    fn = rerank_fn or call_dashscope_rerank
    raw = fn(query, documents, top_n=top_k)
    usage_tokens = None
    if isinstance(raw, tuple) and len(raw) == 2 and isinstance(raw[0], list):
        ranked, usage_tokens = raw
    else:
        ranked = raw

    pairs: list[tuple[int, float]] = []
    for item in ranked:
        if isinstance(item, dict):
            pairs.append((int(item["index"]), float(item.get("relevance_score", item.get("score", 0.0)))))
        elif isinstance(item, (tuple, list)) and len(item) >= 2:
            pairs.append((int(item[0]), float(item[1])))
        else:
            raise RerankError(f"无法解析 Rerank 结果项: {item!r}")

    seen: set[int] = set()
    out: list[tuple] = []
    for index, score in pairs:
        if index < 0 or index >= len(candidates) or index in seen:
            continue
        seen.add(index)
        chunk, _old_score, cid = candidates[index]
        out.append((chunk, score, cid))
        if len(out) >= top_k:
            break
    if not out:
        raise RerankError("Rerank 未返回任何有效候选下标")
    return out, usage_tokens


def empty_search_metadata(*, method: str, rerank_enabled: bool, model: str | None = None) -> dict:
    return {
        "method": method,
        "rerank_enabled": bool(rerank_enabled),
        "rerank_applied": False,
        "rerank_model": model,
        "candidate_count": 0,
        "returned_count": 0,
        "retrieve_ms": 0.0,
        "rerank_ms": 0.0,
        "total_ms": 0.0,
        "usage_tokens": None,
        "cost": "unknown",
        "fallback_reason": None,
    }