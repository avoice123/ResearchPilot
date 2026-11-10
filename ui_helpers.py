"""Streamlit 界面用到的纯 Python 逻辑（不依赖 streamlit，便于单元测试）。

界面直接调用 results.py / csv_importer.py / tools.py，而不是通过 HTTP 调 FastAPI：
单机演示只需启动一个进程；FastAPI 和界面共用同一套函数，行为一致。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from config import get_settings
from results import compare_iq, higher_is_better, query_results

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_UI_DB = "data/results_demo.db"
UPLOAD_DIR = REPO_DIR / "data" / "uploads"
DEFAULT_METRIC = {"mnist": "accuracy_pct", "santafe": "nmse"}
METRIC_LABELS = {"accuracy_pct": "准确率 (%)", "nmse": "NMSE", "nmse_expanded": "NMSE (expanded)"}
SPLIT_LABELS = {None: "（无划分）", "val": "验证集 val", "test": "测试集 test"}


def default_db_path() -> str:
    """界面默认使用演示库；设置了 DB_PATH 环境变量时用它。相对路径按仓库目录解析。"""
    raw = os.getenv("DB_PATH") or DEFAULT_UI_DB
    path = Path(raw)
    return str(path if path.is_absolute() else REPO_DIR / path)


def api_key_configured() -> bool:
    """只返回是否配置，绝不返回 Key 本身。"""
    return bool(get_settings().dashscope_api_key)


def validate_csv_path(raw: str) -> Path:
    """与 API 相同的规则：必须是存在的 .csv 文件；配置 IMPORT_ALLOWED_DIR 时必须在该目录内。"""
    text = (raw or "").strip().strip('"').strip("'")
    if not text:
        raise ValueError("请填写 CSV 文件路径")
    path = Path(text).expanduser()
    if path.suffix.lower() != ".csv":
        raise ValueError("只能导入 .csv 文件")
    path = path.resolve()
    allowed = get_settings().import_allowed_dir
    if allowed and not path.is_relative_to(Path(allowed).expanduser().resolve()):
        raise ValueError(f"文件不在允许导入的目录内（IMPORT_ALLOWED_DIR={allowed}）")
    if not path.is_file():
        raise ValueError(f"文件不存在：{path}")
    return path


def safe_upload_name(name: str) -> str:
    """上传文件名只保留安全字符，防止路径穿越。"""
    base = Path(name or "").name
    stem = re.sub(r"[^\w.\-]+", "_", Path(base).stem).strip("._") or "upload"
    return f"{stem[:80]}.csv"


def save_upload(name: str, data: bytes, upload_dir: Path = UPLOAD_DIR) -> Path:
    if Path(name or "").suffix.lower() != ".csv":
        raise ValueError("只能上传 .csv 文件")
    upload_dir.mkdir(parents=True, exist_ok=True)
    target = upload_dir / safe_upload_name(name)
    target.write_bytes(data)
    return target


def filter_options(task: str, db_path: str, nv: int | None = None, theta_ps: float | None = None) -> dict:
    """为下拉框生成选项：nv 列表；选定 nv 后的 theta 列表；选定两者后的 condition / split 列表。"""
    rows = query_results(task=task, limit=100000, db_path=db_path)
    nvs = sorted({r["nv"] for r in rows})
    if nv is not None:
        rows = [r for r in rows if r["nv"] == nv]
    thetas = sorted({r["theta_ps"] for r in rows})
    if theta_ps is not None:
        rows = [r for r in rows if abs(r["theta_ps"] - theta_ps) < 1e-6]
    conditions = sorted({r["condition"] for r in rows})
    splits = sorted({r["split"] for r in rows}, key=lambda s: {None: 0, "val": 1, "test": 2}.get(s, 3))
    metrics = sorted({r["metric"] for r in rows})
    return {"nv": nvs, "theta_ps": thetas, "condition": conditions, "split": splits, "metric": metrics}


def improvement_text(comp: dict) -> str:
    """把 compare_iq 的一行变成一句中文结论，方向与指标一致。"""
    metric = comp["metric"]
    label = METRIC_LABELS.get(metric, metric)
    i, iq, imp = comp["I"], comp["IQ"], comp["improvement"]
    rel = comp.get("relative_improvement_pct")
    if comp["higher_is_better"]:
        unit = " 个百分点" if metric == "accuracy_pct" else ""
        direction = "越高越好"
        core = f"IQ 比 I {'高' if iq >= i else '低'} {abs(iq - i):.4g}{unit}"
    else:
        direction = "越低越好"
        core = f"IQ 比 I {'低' if iq <= i else '高'} {abs(i - iq):.4g}"
        if rel is not None:
            core += f"（相对 {abs(rel):.1f}%）"
    verdict = "IQ 更好" if imp > 0 else ("两者相同" if imp == 0 else "I 更好")
    return f"{label}（{direction}）：I = {i:.6g}，IQ = {iq:.6g}，{core}，{verdict}。"


def comparison_table(comps: list[dict]) -> list[dict]:
    return [{"条件": c["condition"], "指标": METRIC_LABELS.get(c["metric"], c["metric"]),
             "划分": SPLIT_LABELS.get(c["split"], c["split"]), "I": c["I"], "IQ": c["IQ"],
             "I_std": c["I_std"], "IQ_std": c["IQ_std"], "IQ 改善量": c["improvement"],
             "IQ 更好": "是" if c["iq_better"] else "否"} for c in comps]


def chart_data(comps: list[dict]) -> dict[str, list]:
    """柱状图数据：每个指标一组 I / IQ。"""
    return {"读出": ["I", "IQ"] * len(comps),
            "值": [v for c in comps for v in (c["I"], c["IQ"])],
            "组": [f"{c['metric']}" for c in comps for _ in (0, 1)]}


def run_compare(task: str, nv: int, theta_ps: float, condition: str | None, split: str | None,
                db_path: str) -> list[dict]:
    # 下拉框选的是完整条件字符串，这里要求精确相等，避免 "masked" 也匹配到其他组合
    comps = compare_iq(task, nv, theta_ps, condition=condition, split=split, db_path=db_path)
    if condition is not None:
        comps = [c for c in comps if c["condition"] == condition]
    if split is None:
        comps = [c for c in comps if c["split"] is None]
    return comps


def trace_rows(events: list[dict]) -> list[dict]:
    """把 Trace 事件按 tool_call_id 合并成“每次工具调用一行”。"""
    calls: dict[str, dict] = {}
    order: list[str] = []
    for ev in events:
        if ev.get("event_type") not in ("tool_call", "tool_result"):
            continue
        key = ev.get("tool_call_id") or f"step{ev.get('step')}"
        row = calls.get(key)
        if row is None:
            row = calls[key] = {"轮次": ev.get("round"), "工具": ev.get("tool_name"), "参数": None,
                                "状态": None, "耗时 ms": None, "结果摘要": None}
            order.append(key)
        if ev["event_type"] == "tool_call":
            row["参数"] = ev.get("arguments")
        else:
            row["状态"] = ev.get("status")
            row["耗时 ms"] = ev.get("duration_ms")
            row["结果摘要"] = ev.get("result_summary")
            if ev.get("error"):
                row["错误"] = ev["error"]
    return [calls[k] for k in order]


# ---------------------------------------------------------------- 离线演示用的“模型”
def _offline_plan(question: str) -> dict:
    q = question.lower()
    task = "santafe" if ("santa" in q or "nmse" in q) else "mnist"
    if any(w in question for w in ("最好", "最佳", "最优")):
        return {"name": "find_best_results", "arguments": {"task": task, "top_k": 3}}
    nv = re.search(r"nv\s*[=＝:：]?\s*(\d+)", q)
    theta = re.search(r"(?:theta|θ|thetaps)\s*[_=＝:：]?\s*(\d+(?:\.\d+)?)", q)
    nv_val = int(nv.group(1)) if nv else 50
    theta_map = {35: 500, 50: 350, 70: 250, 100: 175, 125: 140, 140: 125, 175: 100}  # 固定总延时的扫描
    args: dict[str, Any] = {"task": task, "nv": nv_val,
                            "theta_ps": float(theta.group(1)) if theta else float(theta_map.get(nv_val, 350))}
    if task == "mnist":
        args["condition"] = "direct" if "direct" in q else "masked"
    else:
        bits = re.search(r"(\d+)\s*bit", q)
        args["condition"] = ";".join(filter(None, ["clean" if "clean" in q else "SNR20dB",
                                                   f"bits={bits.group(1)}" if bits else None]))
        args["split"] = "val" if ("val" in q or "验证" in question) else "test"
    return {"name": "compare_iq_readout", "arguments": args}


def _offline_answer(tool_name: str, payload: dict) -> str:
    if "error" in payload:
        return f"（离线演示模板回答）工具没有找到数据：{payload['error']}。请换一组 Nv / theta 或先导入 CSV。"
    if tool_name == "compare_iq_readout":
        lines = [improvement_text(c) for c in payload.get("comparisons", [])]
        return "（离线演示模板回答）" + " ".join(lines[:2])
    if tool_name == "find_best_results":
        best = payload.get("best", [])
        items = "；".join(f"Nv={b['nv']} θ={b['theta_ps']:g}ps {b['condition']} {b['readout']} = {b['mean']:.6g}"
                         for b in best)
        return f"（离线演示模板回答）按 {payload.get('metric')}（{payload.get('direction')}）排序：{items}。"
    return "（离线演示模板回答）" + json.dumps(payload, ensure_ascii=False)[:300]


class OfflineDemoClient:
    """离线演示用的假模型：第一轮按关键词规则选一个结果查询工具，第二轮用模板把工具结果写成回答。

    工具调用、数据库查询和 Trace 都是真实执行的；只有“模型”是规则模板，不代表 Qwen 的能力。
    """

    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, *, messages: list, **_: Any):
        self.calls += 1
        last = messages[-1]
        if isinstance(last, dict) and last.get("role") == "tool":
            # 找到对应的工具名
            name = next((tc.function.name for m in reversed(messages)
                         if not isinstance(m, dict) and getattr(m, "tool_calls", None)
                         for tc in m.tool_calls), "")
            try:
                payload = json.loads(last["content"])
            except (TypeError, ValueError):
                payload = {"error": "工具返回无法解析"}
            msg = SimpleNamespace(role="assistant", content=_offline_answer(name, payload), tool_calls=None)
        else:
            question = last.get("content", "") if isinstance(last, dict) else ""
            plan = _offline_plan(question)
            call = SimpleNamespace(id=f"offline_{self.calls}", type="function",
                                   function=SimpleNamespace(name=plan["name"],
                                                            arguments=json.dumps(plan["arguments"], ensure_ascii=False)))
            msg = SimpleNamespace(role="assistant", content=None, tool_calls=[call])
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])
