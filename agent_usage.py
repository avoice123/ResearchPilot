"""从模型响应中提取并聚合 Token 用量。

部分轮次或字段缺失时，合计记为 None，并用 usage_complete=False 标明不完整，
不把局部数字当成完整用量。成本无法核实时一律为 None，不估算。
"""
from __future__ import annotations

from typing import Any


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    try:
        text = str(value).strip()
        if text == "":
            return None
        number = float(text)
        if number.is_integer():
            return int(number)
    except (TypeError, ValueError):
        return None
    return None


def extract_usage(response: Any) -> dict[str, int | None] | None:
    """从 OpenAI 兼容响应中读取 usage。三个字段都缺失则返回 None。"""
    if response is None:
        return None
    usage = getattr(response, "usage", None)
    if usage is None and isinstance(response, dict):
        usage = response.get("usage")
    if usage is None:
        return None
    if isinstance(usage, dict):
        prompt = usage.get("prompt_tokens", usage.get("input_tokens"))
        completion = usage.get("completion_tokens", usage.get("output_tokens"))
        total = usage.get("total_tokens")
    else:
        prompt = getattr(usage, "prompt_tokens", None)
        if prompt is None:
            prompt = getattr(usage, "input_tokens", None)
        completion = getattr(usage, "completion_tokens", None)
        if completion is None:
            completion = getattr(usage, "output_tokens", None)
        total = getattr(usage, "total_tokens", None)
    prompt_i, completion_i, total_i = _as_int(prompt), _as_int(completion), _as_int(total)
    if prompt_i is None and completion_i is None and total_i is None:
        return None
    return {
        "prompt_tokens": prompt_i,
        "completion_tokens": completion_i,
        "total_tokens": total_i,
    }


def aggregate_usages(per_round: list[dict[str, int | None] | None] | None) -> dict[str, Any]:
    """聚合多轮 usage。任一轮缺失或字段不全时，对应合计为 None。"""
    rounds = list(per_round or [])
    recorded = [item for item in rounds if item is not None]
    complete = bool(rounds) and len(recorded) == len(rounds) and all(
        item.get("prompt_tokens") is not None
        and item.get("completion_tokens") is not None
        and item.get("total_tokens") is not None
        for item in recorded
    )

    def _sum(field: str) -> int | None:
        if not rounds or any(item is None or item.get(field) is None for item in rounds):
            return None
        return sum(item[field] for item in rounds)  # type: ignore[index]

    return {
        "prompt_tokens": _sum("prompt_tokens") if complete else None,
        "completion_tokens": _sum("completion_tokens") if complete else None,
        "total_tokens": _sum("total_tokens") if complete else None,
        "usage_complete": complete,
        "model_rounds": len(rounds),
        "usage_recorded_rounds": len(recorded),
        "cost": None,
        "rounds": recorded if recorded else [],
    }


def usage_details_for_langfuse(usage: dict[str, int | None] | None) -> dict[str, int] | None:
    """转换成 Langfuse 5.2.0 generation.update(usage_details=...) 的官方字段名。

    已安装 SDK 的文档与示例使用 prompt_tokens / completion_tokens / total_tokens，
    而不是 OpenTelemetry 风格的 input_tokens / output_tokens。缺失字段省略。
    """
    if not usage:
        return None
    details: dict[str, int] = {}
    if usage.get("prompt_tokens") is not None:
        details["prompt_tokens"] = usage["prompt_tokens"]
    if usage.get("completion_tokens") is not None:
        details["completion_tokens"] = usage["completion_tokens"]
    if usage.get("total_tokens") is not None:
        details["total_tokens"] = usage["total_tokens"]
    return details or None
