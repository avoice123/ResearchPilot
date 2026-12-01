"""Agent 自动评测。

两种模式：
  python evaluate_agent.py              # 默认 mock：脚本化模型 + 假工具，离线、0 API 花费、结果可复现
  python evaluate_agent.py --mode live  # 真实 Qwen + 真实数据库/知识库，会消耗 API 额度

mock 模式真正执行的是 tools.run_agent 这套 Agent Loop（参数解析、工具分发、异常处理、Trace），
只是把“模型”换成按剧本返回的假客户端，把数据库/知识库换成固定的假数据。
因此 mock 指标衡量的是：评测逻辑 + Agent Loop 的工程行为，而不是 Qwen 的真实能力。
数据集里有几条剧本是故意“做错”的（顺序错误、多余调用、答案错误、模型故障、死循环），
用来验证评测指标能把这些问题识别出来。

========================== 指标定义 ==========================
记第 i 个任务的预期工具序列为 E_i，实际调用序列为 A_i（按调用顺序，含重复），N 为任务数。
m_i = |E_i ∩ A_i|（多重集交集：同一工具预期 1 次却调用 2 次，只有 1 次算命中）

  Task Success Rate        = (1/N) Σ success_i
      success_i = 1 当且仅当：
        (a) Agent 正常给出最终回答（没有模型请求失败 / 超过最大轮数）；
        (b) 最终回答通过答案检查（必须包含 / 不得包含的关键词）；
        (c) 预期工具全部被调用：m_i = |E_i|；
        (d) 若 require_exact_sequence：A_i == E_i；
        (e) 若不允许多余调用（默认）：|A_i| == m_i。
      “没有抛异常” 不等于成功，(b)~(e) 任一不满足都算失败。
  Tool Selection Precision = Σ m_i / Σ |A_i|      （Σ|A_i| = 0 时记为 1.0：没有做出任何错误调用）
  Tool Selection Recall    = Σ m_i / Σ |E_i|      （Σ|E_i| = 0 时记为 1.0）
  Exact Sequence Accuracy  = (1/N) Σ 1[A_i == E_i]   （预期不调用工具时，A_i 也必须为空）
  Average Tool Calls       = (1/N) Σ |A_i|
  Average Latency (ms)     = (1/N) Σ latency_i      （单个任务从开始到结束/失败的墙钟时间）
  Tool Execution Success   = 执行状态为 ok 的工具调用数 / 全部工具调用数
      （工具执行成功 ≠ 任务成功：工具都成功但答案错，任务仍失败）

失败原因（一个任务可以有多个）：
  model_request_error / max_rounds_exceeded / unexpected_error   Agent 没能给出回答
  missing_tool / unnecessary_tool / wrong_order                    工具选择问题
  wrong_answer                                                     最终答案未通过检查
  另外单独记录 tool_errors（工具执行失败次数），它是观测项，不直接判定任务失败。

旧版指标（tool_recall / full_coverage / extra_call_rate / avg_rounds）保留，便于与 2026-11-07 的结果对比。
"""
import argparse
import hashlib
import json
import logging
import platform
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from agent_trace import TOOL_CALL, TOOL_RESULT, TraceLogger
from citations import collect_retrieved_hits, empty_citation_metrics, evaluate_answer_citations
from rag import format_knowledge_hits
from tools import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION, run_agent
from tools import tools as DEFAULT_TOOL_SCHEMAS

DEFAULT_CASES_PATH = Path(__file__).with_name("data") / "agent_eval_cases.json"
DEFAULT_REPORT_DIR = Path(__file__).with_name("reports")

# 旧的 7 道在线评测题（2026-11-07 使用），保留以便 live 模式复现历史对照
test_cases = [
    {"question": "实验1的 KF 和 KINJ 分别是多少？", "expected_tools": ["find_experiment_by_id"]},
    {"question": "实验1的 IQ accuracy 是多少？", "expected_tools": ["find_experiment_by_id"]},
    {"question": "KF=15530000000，KINJ=12430000000 的实验，三种 readout 准确率分别是多少？",
     "expected_tools": ["find_experiment_by_params"]},
    {"question": "Intensity Readout 是如何定义的？", "expected_tools": ["search_research_knowledge"]},
    {"question": "Ridge Regression 的正则化参数 lambda 如何选择？", "expected_tools": ["search_research_knowledge"]},
    {"question": "实验1的 IQ accuracy 为什么比 I accuracy 低？",
     "expected_tools": ["find_experiment_by_id", "search_research_knowledge"]},
    {"question": "实验99的准确率是多少？", "expected_tools": ["find_experiment_by_id"]},
]



# 2026-11-07 用于调整工具描述与提示词的题目（及对应现用用例 id）。不得被报告成 holdout。
LEGACY_TUNE_CASE_IDS = frozenset({
    "single_tool_by_id",
    "single_tool_by_params",
    "knowledge_lookup",
    "multi_tool_ordered",
    "nonexistent_experiment",
})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256_json(obj) -> str:
    return sha256_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str))


def git_workspace_state(repo: Path | None = None) -> dict:
    """记录当前工作区提交与是否有未提交改动。git 不可用时字段为 None。"""
    repo = repo or Path(__file__).resolve().parent

    def _run(args: list[str]) -> tuple[int, str]:
        try:
            proc = subprocess.run(args, cwd=repo, capture_output=True, text=True, timeout=5)
            return proc.returncode, (proc.stdout or "").strip()
        except (OSError, subprocess.TimeoutExpired):
            return 1, ""

    code, commit = _run(["git", "rev-parse", "HEAD"])
    dirty_code, porcelain = _run(["git", "status", "--porcelain"])
    return {
        "git_commit": commit or None if code == 0 else None,
        "git_dirty": bool(porcelain) if dirty_code == 0 else None,
    }


def resolve_split(case: dict) -> str:
    """调优集与留出集必须显式可区分；历史调优题即使被标成 holdout 也仍记为 tune。"""
    case_id = case.get("id", case.get("question"))
    explicit = case.get("split")
    if case_id in LEGACY_TUNE_CASE_IDS:
        return "tune"
    if explicit in {"tune", "holdout"}:
        return explicit
    return "unspecified"


def collect_run_config(
    *,
    mode: str,
    cases: list[dict],
    cases_path,
    system_prompt: str | None = None,
    tool_schemas=None,
    model: str | None = None,
    max_rounds: int | None = None,
    prompt_version: str | None = None,
) -> dict:
    from config import get_settings

    settings = get_settings()
    prompt = SYSTEM_PROMPT if system_prompt is None else system_prompt
    schemas = DEFAULT_TOOL_SCHEMAS if tool_schemas is None else tool_schemas
    path = Path(cases_path) if cases_path else None
    splits = {"tune": [], "holdout": [], "unspecified": []}
    for case in cases:
        splits[resolve_split(case)].append(case.get("id", case.get("question")))
    config = {
        "mode": mode,
        "cases_path": str(path) if path else None,
        "cases_sha256": sha256_file(path) if path and path.exists() else None,
        "case_count": len(cases),
        "case_ids": [c.get("id", c.get("question")) for c in cases],
        "splits": splits,
        "prompt_version": prompt_version if prompt_version is not None else (
            SYSTEM_PROMPT_VERSION if (system_prompt is None or system_prompt == SYSTEM_PROMPT) else None
        ),
        "prompt_sha256": sha256_text(prompt),
        "tools_sha256": sha256_json(schemas),
        "model": model or settings.llm_model,
        "model_parameters": {
            "agent_max_rounds": max_rounds if max_rounds is not None else settings.agent_max_rounds,
        },
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    config.update(git_workspace_state())
    return config


def load_prompt_file(path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_tools_file(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_cases(path=DEFAULT_CASES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    ids = [c["id"] for c in cases]
    if len(ids) != len(set(ids)):
        raise ValueError("评测用例 id 重复")
    return cases


# ------------------------------- Mock 模型与工具 -------------------------------
class ScriptedClient:
    """按剧本依次返回模型响应的假 OpenAI 客户端（接口形状与 client.chat.completions.create 一致）。

    剧本每一步可以是：
      {"tool_calls": [{"name": ..., "arguments": {...} 或 原始字符串}]}
      {"content": "最终回答"}
      {"error": "错误描述"}   -> 模拟模型请求失败（超时、限流等）
    """

    def __init__(self, responses: list[dict]):
        self._responses = list(responses)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls += 1
        if not self._responses:
            raise RuntimeError("mock script exhausted")
        step = self._responses.pop(0)
        if "error" in step:
            raise TimeoutError(step["error"])
        tool_calls = None
        if step.get("tool_calls"):
            tool_calls = []
            for n, call in enumerate(step["tool_calls"]):
                args = call.get("arguments", {})
                raw = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
                tool_calls.append(SimpleNamespace(
                    id=f"call_{self.calls}_{n}", type="function",
                    function=SimpleNamespace(name=call["name"], arguments=raw)))
        message = SimpleNamespace(role="assistant", content=step.get("content"), tool_calls=tool_calls)
        usage = None
        if step.get("usage"):
            raw = step["usage"]
            usage = SimpleNamespace(
                prompt_tokens=raw.get("prompt_tokens", raw.get("input_tokens")),
                completion_tokens=raw.get("completion_tokens", raw.get("output_tokens")),
                total_tokens=raw.get("total_tokens"),
            )
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=usage)


MOCK_EXPERIMENTS = {
    1: {"id": 1, "kf": 15530000000.0, "kinj": 12430000000.0, "acc_i": 0.90, "acc_iq": 0.89,
        "acc_p": 0.88, "state_file": "state_1.mat", "result_file": "result_1.mat",
        "created_at": "2026-11-07T17:00:00"},
}
MOCK_KNOWLEDGE = [
    "## IQ Readout 保留光场的实部和虚部，每个虚拟节点得到两个状态。Nv = 250 时 IQ State Dimension = 500。",
    "## Intensity Readout 只保留光强 |a|^2，每个虚拟节点一个状态。Nv = 250 时 Intensity State Dimension = 250。",
    "Ridge Regression 的正则化参数 lambda 在验证集上选择，测试集只用于最终评估，避免信息泄露。",
]


def make_mock_tools(case: dict) -> dict:
    """返回与真实工具同名的假实现；case["mock"]["tool_errors"] 指定哪些工具要抛异常。"""
    from rag import search_chunks_bm25  # 假知识库直接复用 BM25，再补上来源字段，与真实工具输出一致

    errors = case.get("mock", {}).get("tool_errors", {})
    kb = [(text, i, [0.0]) for i, text in enumerate(MOCK_KNOWLEDGE)]

    def maybe_fail(name):
        if name in errors:
            raise RuntimeError(errors[name])

    def find_by_id(experiment_id):
        maybe_fail("find_experiment_by_id")
        return MOCK_EXPERIMENTS.get(int(experiment_id), {"error": "experiment not found"})

    def find_by_params(kf, kinj):
        maybe_fail("find_experiment_by_params")
        for exp in MOCK_EXPERIMENTS.values():
            if exp["kf"] == float(kf) and exp["kinj"] == float(kinj):
                return exp
        return {"error": "experiment not found"}

    def search(question):
        maybe_fail("search_research_knowledge")
        hits = search_chunks_bm25(question, kb, top_k=3)
        return format_knowledge_hits(hits, kb)

    return {"find_experiment_by_id": find_by_id, "find_experiment_by_params": find_by_params,
            "search_research_knowledge": search, **_mock_result_tools()}


MOCK_RESULTS_FIXTURES = Path(__file__).with_name("tests_fixtures")
_mock_results_db: str | None = None


def _mock_result_tools() -> dict:
    """实验结果工具使用真实查询代码，但数据库是用 tests_fixtures 里的合成 CSV 建的临时库。"""
    global _mock_results_db
    from csv_importer import import_results_csv
    from results import create_results_table
    from tools import make_result_tools

    if _mock_results_db is None:
        path = str(Path(tempfile.mkdtemp(prefix="rp_mock_results_")) / "mock_results.db")
        create_results_table(path)
        for csv_file in ("mnist_fixed_delay_summary.csv",
                         "quantization_fixedT_process_SNR20dB/summary.csv",
                         "quantization_fixedT_clean/summary.csv"):
            import_results_csv(MOCK_RESULTS_FIXTURES / csv_file, db_path=path)
        _mock_results_db = path
    return make_result_tools(_mock_results_db)


def make_mock_runner(trace_path=None, system_prompt=None, tool_schemas=None):
    def runner(case):
        tracer = TraceLogger(path=trace_path) if trace_path else TraceLogger()
        runner.last_tracer = tracer
        kwargs = dict(history=case.get("history"),
                      client=ScriptedClient(case["mock"]["responses"]),
                      tool_functions=make_mock_tools(case), trace_logger=tracer,
                      system_prompt=system_prompt, tool_schemas=tool_schemas)
        runner.last_run_agent_kwargs = kwargs
        return run_agent(case["question"], **kwargs)
    runner.last_tracer = None
    runner.last_run_agent_kwargs = None
    return runner


def make_live_runner(system_prompt=None, tool_schemas=None):
    def runner(case):
        tracer = TraceLogger()
        runner.last_tracer = tracer
        kwargs = dict(history=case.get("history"), trace_logger=tracer,
                      system_prompt=system_prompt, tool_schemas=tool_schemas)
        runner.last_run_agent_kwargs = kwargs
        return run_agent(case["question"], **kwargs)
    runner.last_tracer = None
    runner.last_run_agent_kwargs = None
    return runner


def _default_runner(case):
    # 运行时再查找模块级 run_agent，测试里 monkeypatch evaluate_agent.run_agent 才会生效
    if case.get("history"):
        return run_agent(case["question"], history=case["history"])
    return run_agent(case["question"])


# --------------------------------- 打分逻辑 ---------------------------------
def multiset_matches(expected: list[str], actual: list[str]) -> int:
    return sum((Counter(expected) & Counter(actual)).values())


def is_subsequence(expected: list[str], actual: list[str]) -> bool:
    """expected 是否按顺序出现在 actual 中（中间允许夹杂其他调用）。"""
    it = iter(actual)
    return all(any(a == e for a in it) for e in expected)


_NUMBER_IN_TEXT = re.compile(r"[-+]?(?:\d+\.\d+|\d+\.?|\.\d+)(?:[eE][-+]?\d+)?")


def _number_in_text(text: str, value: float, tolerance: float = 0.0) -> bool:
    """答案中是否出现与期望值一致（允许公差）的数字。"""
    target = float(value)
    for match in _NUMBER_IN_TEXT.findall(text or ""):
        try:
            if abs(float(match) - target) <= tolerance:
                return True
        except ValueError:
            continue
    return False


def _lookup_path(payload, path: str):
    current = payload
    for part in path.split("."):
        if current is None:
            return None
        if part.isdigit():
            try:
                current = current[int(part)]
            except (TypeError, KeyError, IndexError):
                return None
        elif isinstance(current, dict):
            current = current.get(part)
        else:
            return None
    return current


def _tool_payloads(tool_results) -> list[tuple[str | None, object]]:
    parsed = []
    for item in tool_results or []:
        if isinstance(item, tuple) and len(item) == 2:
            name, raw = item
        elif isinstance(item, dict):
            name, raw = item.get("tool") or item.get("tool_name"), item.get("result") or item.get("result_summary")
        else:
            name, raw = None, item
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, json.JSONDecodeError):
                pass
        parsed.append((name, raw))
    return parsed


def check_expected_facts(answer, case: dict, tool_results=None) -> list[str]:
    """基于明确数值或工具返回的证据检查。缺证据时记问题，不把待人工当成通过。"""
    problems = []
    text = answer if isinstance(answer, str) else ""
    payloads = _tool_payloads(tool_results)
    for index, fact in enumerate(case.get("expected_facts") or []):
        kind = fact.get("type", "number")
        label = fact.get("label") or fact.get("path") or f"fact[{index}]"
        if kind in {"number", "number_in_answer"}:
            value, tolerance = fact["value"], float(fact.get("tolerance") or 0)
            if not _number_in_text(text, value, tolerance):
                problems.append(f"missing number {label}: {value}")
        elif kind == "tool_number":
            value, tolerance = fact["value"], float(fact.get("tolerance") or 0)
            tool_name, path = fact.get("tool"), fact.get("path")
            found = None
            for name, payload in payloads:
                if tool_name and name != tool_name:
                    continue
                found = _lookup_path(payload, path) if path else payload
                if found is not None:
                    break
            if found is None:
                problems.append(f"missing tool evidence {label}")
                continue
            try:
                actual = float(found)
            except (TypeError, ValueError):
                problems.append(f"tool evidence {label} is not numeric: {found!r}")
                continue
            if abs(actual - float(value)) > tolerance:
                problems.append(f"tool evidence {label} expected {value}, got {actual}")
            if fact.get("require_in_answer", True) and not _number_in_text(text, value, tolerance):
                problems.append(f"answer missing evidenced number {label}: {value}")
        else:
            problems.append(f"unknown fact type: {kind}")
    return problems


def check_answer(answer, case: dict, tool_results=None) -> tuple[bool, list[str]]:
    problems = []
    text = answer if isinstance(answer, str) else ""
    if not text.strip():
        problems.append("empty answer")
    for kw in case.get("answer_must_contain", []):
        if kw not in text:
            problems.append(f"missing keyword: {kw}")
    any_of = case.get("answer_must_contain_any", [])
    if any_of and not any(kw in text for kw in any_of):
        problems.append(f"missing any of: {any_of}")
    for kw in case.get("answer_must_not_contain", []):
        if kw in text:
            problems.append(f"forbidden keyword: {kw}")
    problems.extend(check_expected_facts(answer, case, tool_results=tool_results))
    if case.get("needs_human_review") or case.get("answer_check") == "human":
        problems.append("needs_human_review")
    return not problems, problems


def _classify_exception(exc: Exception) -> str:
    error_type = getattr(exc, "error_type", None)
    if error_type:
        return error_type
    if "maximum rounds" in str(exc):
        return "max_rounds_exceeded"
    return "unexpected_error"


def _calls_from_tracer(tracer) -> tuple[list[str], list[str]]:
    if tracer is None:
        return [], []
    names = [e["tool_name"] for e in tracer.events if e["event_type"] == TOOL_CALL]
    statuses = [e["status"] for e in tracer.events if e["event_type"] == TOOL_RESULT]
    return names, statuses


def score_case(case: dict, result: dict | None, error: Exception | None, latency_ms: float,
               tracer=None) -> dict:
    expected = list(case.get("expected_tools", []))
    if result is not None:
        actual = [step["tool"] for step in result.get("trace", [])]
        statuses = [step.get("status", "ok") for step in result.get("trace", [])]
    else:
        actual, statuses = _calls_from_tracer(tracer)  # 失败的任务也统计已经发生的调用

    matched = multiset_matches(expected, actual)
    recall_i = matched / len(expected) if expected else 1.0
    precision_i = matched / len(actual) if actual else 1.0
    exact = actual == expected
    reasons = []

    tool_results = None
    if tracer is not None:
        tool_results = [(e.get("tool_name"), e.get("result_summary"))
                        for e in tracer.events if e.get("event_type") == TOOL_RESULT]
    elif result is not None:
        tool_results = [(step.get("tool"), step.get("result_preview"))
                        for step in result.get("trace", [])]

    if error is not None:
        status, error_type, answer, answer_ok, answer_problems = "failed", _classify_exception(error), None, False, []
        reasons.append(error_type)
    else:
        status, error_type, answer = result.get("status", "completed"), None, result.get("answer")
        answer_ok, answer_problems = check_answer(answer, case, tool_results=tool_results)
        if "needs_human_review" in answer_problems:
            reasons.append("needs_human_review")
        elif not answer_ok:
            reasons.append("wrong_answer")

    if matched < len(expected):
        reasons.append("missing_tool")
    if len(actual) > matched and not case.get("allow_extra_tools", False):
        reasons.append("unnecessary_tool")
    if matched == len(expected) and not is_subsequence(expected, actual):
        reasons.append("wrong_order")  # 预期工具都调用了，但先后顺序不对
    if case.get("require_exact_sequence") and not exact and not reasons:
        reasons.append("not_exact_sequence")

    success = error is None and not reasons

    # 引用检查独立于 task success：不写入 failure_reasons，也不影响 success。
    retrieved = []
    if result is not None and result.get("retrieved_knowledge"):
        retrieved = result["retrieved_knowledge"]
    else:
        retrieved = collect_retrieved_hits(tool_results)
    citation = evaluate_answer_citations(answer, retrieved) if answer else empty_citation_metrics()
    if not answer:
        citation["retrieved_count"] = len(retrieved)

    return {
        "id": case.get("id", case["question"]),
        "category": case.get("category"),
        "question": case["question"],
        "expected_tools": expected,
        "actual_tools": actual,
        "tool_statuses": statuses,
        "tool_errors": sum(1 for s in statuses if s != "ok"),
        "matched_calls": matched,
        "precision": precision_i,
        "recall": recall_i,
        "exact_sequence": exact,
        "status": status,
        "error_type": error_type,
        "error": repr(error) if error is not None else None,
        "answer": answer,
        "answer_ok": answer_ok,
        "answer_problems": answer_problems,
        "success": success,
        "failure_reasons": reasons,
        "latency_ms": round(latency_ms, 2),
        "rounds": result.get("rounds") if result else None,
        "task_id": (result or {}).get("task_id") or getattr(error, "task_id", None),
        "split": resolve_split(case),
        "usage": (result or {}).get("usage"),
        "citation_validity": citation["validity"],
        "citation_support": citation["support"],
        "retrieved_knowledge_count": citation.get("retrieved_count", 0),
    }



def _aggregate_record_usage(records: list[dict]) -> dict:
    """所有任务 usage 均完整才给出合计；否则 Token 与成本为 null。"""
    usages = [r.get("usage") or {} for r in records]
    complete = bool(records) and all(u.get("usage_complete") for u in usages)

    def _sum(field: str):
        if not complete:
            return None
        return sum(u.get(field) or 0 for u in usages)

    return {
        "prompt_tokens": _sum("prompt_tokens"),
        "completion_tokens": _sum("completion_tokens"),
        "total_tokens": _sum("total_tokens"),
        "usage_complete": complete,
        "cost": None,
    }


def _subset_success(records: list[dict], split: str) -> dict | None:
    subset = [r for r in records if r.get("split") == split]
    if not subset:
        return None
    return {
        "total": len(subset),
        "task_success_rate": sum(r["success"] for r in subset) / len(subset),
        "case_ids": [r["id"] for r in subset],
    }


def _aggregate_citation_metrics(records: list[dict]) -> dict:
    """按引用条数汇总 validity / support，缺引用时 rate 为 None，不并入 task_success_rate。"""
    v_total = sum((r.get("citation_validity") or {}).get("total") or 0 for r in records)
    v_valid = sum((r.get("citation_validity") or {}).get("valid") or 0 for r in records)
    s_total = sum((r.get("citation_support") or {}).get("total") or 0 for r in records)
    s_ok = sum((r.get("citation_support") or {}).get("supported") or 0 for r in records)
    return {
        "citation_validity_rate": (v_valid / v_total) if v_total else None,
        "citation_support_rate": (s_ok / s_total) if s_total else None,
        "citation_total": v_total,
        "citations_valid": v_valid,
        "citation_support_total": s_total,
        "citations_supported": s_ok,
        "answers_with_citations": sum(
            1 for r in records if (r.get("citation_validity") or {}).get("total")
        ),
    }


def compute_metrics(records: list[dict]) -> dict:

    n = len(records)
    total_actual = sum(len(r["actual_tools"]) for r in records)
    total_expected = sum(len(r["expected_tools"]) for r in records)
    total_matched = sum(r["matched_calls"] for r in records)
    all_statuses = [s for r in records for s in r["tool_statuses"]]
    reasons = Counter(reason for r in records for reason in r["failure_reasons"])
    completed = [r for r in records if r["status"] != "failed"]
    return {
        "total": n,
        "task_success_rate": sum(r["success"] for r in records) / n,
        "tool_selection_precision": total_matched / total_actual if total_actual else 1.0,
        "tool_selection_recall": total_matched / total_expected if total_expected else 1.0,
        "exact_sequence_accuracy": sum(r["exact_sequence"] for r in records) / n,
        "avg_tool_calls": total_actual / n,
        "avg_latency_ms": sum(r["latency_ms"] for r in records) / n,
        "tool_execution_success_rate": (sum(1 for s in all_statuses if s == "ok") / len(all_statuses)
                                        if all_statuses else 1.0),
        "tasks_with_tool_errors": sum(1 for r in records if r["tool_errors"]),
        "failure_reasons": dict(reasons),
        # ---- 旧版指标（定义与 2026-11-07 版本一致）----
        "failed": n - len(completed),  # 仅统计 status=failed（Agent 未完成），不等于 [FAIL]/success=false 条数
        "tool_recall": sum(_set_recall(r) for r in records if r["status"] != "failed") / n,
        "full_coverage": sum(1 for r in completed
                             if set(r["expected_tools"]) <= set(r["actual_tools"])) / n,
        "extra_call_rate": (sum(1 for r in completed if set(r["actual_tools"]) - set(r["expected_tools"]))
                            / len(completed) if completed else 0),
        "avg_rounds": (sum(r["rounds"] or 0 for r in completed) / len(completed) if completed else 0),
        "token_usage": _aggregate_record_usage(records),
        "metrics_by_split": {
            split: _subset_success(records, split)
            for split in ("tune", "holdout", "unspecified")
        },
        **_aggregate_citation_metrics(records),
    }


def _set_recall(record: dict) -> float:
    expected = set(record["expected_tools"])
    if not expected:
        return 1.0
    return len(expected & set(record["actual_tools"])) / len(expected)


def evaluate_agent(test_cases, runner=None, verbose=True):
    """逐题运行并打分，返回 (metrics, records)。runner(case) -> run_agent 的返回值。"""
    if not test_cases:
        raise ValueError("测试问题不能为空")
    runner = runner or _default_runner
    records = []
    for case in test_cases:
        started = time.perf_counter()
        result, error = None, None
        try:
            result = runner(case)
        except Exception as exc:  # noqa: BLE001 - 评测需要记录所有失败
            error = exc
        latency = (time.perf_counter() - started) * 1000
        record = score_case(case, result, error, latency, getattr(runner, "last_tracer", None))
        records.append(record)
        if verbose:
            flag = "PASS" if record["success"] else "FAIL"
            print(f"[{flag}] {record['id']}: expected={record['expected_tools']} "
                  f"actual={record['actual_tools']} reasons={record['failure_reasons'] or '-'}")
    return compute_metrics(records), records


# --------------------------------- 报告 ---------------------------------
def _fmt_optional_rate(value):
    if value is None:
        return "None"
    return f"{value * 100:.1f}%"


def write_report(metrics: dict, records: list[dict], mode: str, report_dir=DEFAULT_REPORT_DIR,
                 run_config: dict | None = None) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    label = (run_config or {}).get("variant_label")
    suffix = f"_{label}" if label and label != "baseline" else ""
    json_path = report_dir / f"agent_eval_{mode}{suffix}_{stamp}.json"
    md_path = report_dir / f"agent_eval_{mode}{suffix}_{stamp}.md"
    payload = {"mode": mode, "created_at": stamp, "metrics": metrics, "records": records}
    if run_config is not None:
        payload["run_config"] = run_config
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    pct = lambda v: f"{v * 100:.1f}%"
    usage = metrics.get("token_usage") or {}
    lines = [
        f"# Agent 评测报告（mode={mode}，{stamp}）", "",
        "mock 模式使用脚本化模型和假工具，衡量的是 Agent Loop 与评测逻辑，不代表 Qwen 真实能力。" if mode == "mock" else
        "live 模式调用真实 Qwen，结果会随模型输出变化。真实模型评测必须显式使用 --mode live。", "",
    ]
    if run_config:
        lines += [
            "## 运行配置", "",
            f"- git: `{run_config.get('git_commit')}` dirty={run_config.get('git_dirty')}",
            f"- prompt_version: {run_config.get('prompt_version')}  sha256=`{run_config.get('prompt_sha256')}`",
            f"- tools_sha256: `{run_config.get('tools_sha256')}`",
            f"- cases: {run_config.get('cases_path')}  sha256=`{run_config.get('cases_sha256')}`  count={run_config.get('case_count')}",
            f"- model: {run_config.get('model')}  params={json.dumps(run_config.get('model_parameters'), ensure_ascii=False)}",
            f"- splits: tune={len((run_config.get('splits') or {}).get('tune') or [])}  "
            f"holdout={len((run_config.get('splits') or {}).get('holdout') or [])}  "
            f"unspecified={len((run_config.get('splits') or {}).get('unspecified') or [])}",
            "",
        ]
    lines += [
        "| 指标 | 值 |", "| --- | ---: |",
        f"| Task Success Rate | {pct(metrics['task_success_rate'])} ({sum(r['success'] for r in records)}/{metrics['total']}) |",
        f"| Tool Selection Precision | {pct(metrics['tool_selection_precision'])} |",
        f"| Tool Selection Recall | {pct(metrics['tool_selection_recall'])} |",
        f"| Exact Sequence Accuracy | {pct(metrics['exact_sequence_accuracy'])} |",
        f"| Average Tool Calls | {metrics['avg_tool_calls']:.2f} |",
        f"| Average Latency | {metrics['avg_latency_ms']:.1f} ms |",
        f"| Tool Execution Success | {pct(metrics['tool_execution_success_rate'])} |",
        f"| Citation Validity Rate | {_fmt_optional_rate(metrics.get('citation_validity_rate'))} "
        f"({metrics.get('citations_valid')}/{metrics.get('citation_total')}) |",
        f"| Citation Support Rate | {_fmt_optional_rate(metrics.get('citation_support_rate'))} "
        f"({metrics.get('citations_supported')}/{metrics.get('citation_support_total')}) |",
        f"| Token usage complete | {usage.get('usage_complete')} |",
        f"| prompt_tokens | {usage.get('prompt_tokens')} |",
        f"| completion_tokens | {usage.get('completion_tokens')} |",
        f"| total_tokens | {usage.get('total_tokens')} |",
        f"| cost | {usage.get('cost')} |",
        f"| Agent unfinished (metrics[failed], status=failed) | {metrics['failed']} |",
        "", f"失败原因统计：{json.dumps(metrics['failure_reasons'], ensure_ascii=False)}", "",
        "说明：`metrics['failed']` 只统计 Agent 未完成的任务（`status=failed`，例如模型请求失败、超过最大轮数）。"
        "下面「失败案例」列出的是所有 `success=false` 的题目（含答错、工具选错等），数量通常更多；二者不是同一指标。判分标准未改。"
        "Citation Validity / Support 只检查回答里的引用是否来自本次检索、以及被引块是否支撑论断，不计入 Task Success Rate。没有引用时这两项为 None。",
        "",
        "## 失败案例（success=false，控制台亦打印为 [FAIL]）", "",
    ]
    failed = [r for r in records if not r["success"]]
    if not failed:
        lines.append("无")
    for r in failed:
        lines += [f"### {r['id']}（{r['category']}）",
                  f"- 问题：{r['question']}",
                  f"- 预期工具：{r['expected_tools']}，实际：{r['actual_tools']}",
                  f"- 失败原因：{', '.join(r['failure_reasons'])}",
                  f"- 答案问题：{'; '.join(r['answer_problems']) or '-'}",
                  f"- 错误：{r['error'] or '-'}",
                  f"- task_id：{r['task_id']}", ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def write_comparison_report(baseline: dict, variant: dict, report_dir, mode: str) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"agent_eval_compare_{mode}_{stamp}.json"
    md_path = report_dir / f"agent_eval_compare_{mode}_{stamp}.md"
    payload = {"mode": mode, "created_at": stamp, "baseline": baseline, "variant": variant}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    b_m, v_m = baseline["metrics"], variant["metrics"]
    note = ("mock 对比只验证评测与版本对比流程（候选 Prompt / 工具描述会真实传入 run_agent），"
            "不代表 Qwen 真实能力。真实模型对比必须显式使用 --mode live。")
    if mode == "live":
        note = "live 对比调用真实模型，结果会随模型输出变化。"
    def _row(name, a, b):
        return f"| {name} | {a} | {b} |"
    lines = [
        f"# Agent 版本对比报告（mode={mode}，{stamp}）", "", note, "",
        "| 项 | baseline | variant |", "| --- | --- | --- |",
        _row("prompt_version", (baseline["run_config"] or {}).get("prompt_version"),
             (variant["run_config"] or {}).get("prompt_version")),
        _row("prompt_sha256", (baseline["run_config"] or {}).get("prompt_sha256"),
             (variant["run_config"] or {}).get("prompt_sha256")),
        _row("tools_sha256", (baseline["run_config"] or {}).get("tools_sha256"),
             (variant["run_config"] or {}).get("tools_sha256")),
        _row("task_success_rate", b_m["task_success_rate"], v_m["task_success_rate"]),
        _row("holdout_success_rate",
             (b_m.get("metrics_by_split") or {}).get("holdout"),
             (v_m.get("metrics_by_split") or {}).get("holdout")),
        _row("tune_success_rate",
             (b_m.get("metrics_by_split") or {}).get("tune"),
             (v_m.get("metrics_by_split") or {}).get("tune")),
        _row("avg_latency_ms", b_m["avg_latency_ms"], v_m["avg_latency_ms"]),
        _row("token_usage", b_m.get("token_usage"), v_m.get("token_usage")),
        _row("citation_validity_rate", b_m.get("citation_validity_rate"), v_m.get("citation_validity_rate")),
        _row("citation_support_rate", b_m.get("citation_support_rate"), v_m.get("citation_support_rate")),
        "",
        "holdout 只统计显式标记为 holdout 且不属于历史调优集的题目；未分组题目记为 unspecified，不会被改写成 holdout。",
        "Citation Validity / Support 不计入 task_success_rate。",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path



VALID_SPLITS = ("tune", "holdout", "unspecified")
LIVE_DEFAULT_SPLITS = ("tune", "holdout")
UNSPECIFIED_LIVE_EXCLUDED_BY_DEFAULT = (
    "no_tool_greeting",
    "unanswerable",
    "multi_turn_followup",
)


def parse_splits(value) -> list[str] | None:
    """解析 --splits。None/'all'/空表示不按分组过滤；否则返回去重后的分组列表。"""
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "all":
        return None
    parts = [p.strip().lower() for p in text.split(",") if p.strip()]
    bad = [p for p in parts if p not in VALID_SPLITS]
    if bad:
        raise ValueError(f"未知 split：{bad}。可选：{', '.join(VALID_SPLITS)} 或 all")
    return list(dict.fromkeys(parts))


def resolve_requested_splits(mode: str, splits_arg=None) -> list[str] | None:
    """mock 默认不过滤分组；live 默认只跑 tune+holdout。

    未传入 splits_arg（None）时：mock 不过滤，live 用 tune+holdout。
    显式传入 all 或空字符串时：不按 split 过滤（live 仍只保留 live=true 的题）。
    """
    if splits_arg is None:
        if mode == "live":
            return list(LIVE_DEFAULT_SPLITS)
        return None
    return parse_splits(splits_arg)


def select_cases(cases: list[dict], *, mode: str, splits: list[str] | None = None) -> list[dict]:
    """按运行模式和 split 选择用例。live 只保留 live=true 的题，再按 splits 过滤。"""
    selected = list(cases)
    if mode == "live":
        selected = [c for c in selected if c.get("live", False)]
    if splits is not None:
        selected = [c for c in selected if resolve_split(c) in set(splits)]
    if not selected:
        raise ValueError("按 mode/split 过滤后没有评测用例")
    return selected


def _build_runner(mode: str, trace_path, system_prompt, tool_schemas):
    if mode == "mock":
        logging.getLogger("tools").setLevel(logging.CRITICAL)
        return make_mock_runner(trace_path, system_prompt=system_prompt, tool_schemas=tool_schemas)
    return make_live_runner(system_prompt=system_prompt, tool_schemas=tool_schemas)


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchPilot Agent 评测")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock",
                        help="默认 mock。只有显式传入 --mode live 才会调用真实模型")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--trace-path", default=None, help="mock 模式下 trace 写入的文件（默认 TRACE_LOG_PATH）")
    parser.add_argument("--system-prompt-file", default=None, help="覆盖默认 SYSTEM_PROMPT，内容会真实传入 run_agent")
    parser.add_argument("--tools-schema-file", default=None, help="覆盖默认工具定义 JSON，内容会真实传入 run_agent")
    parser.add_argument("--variant-prompt-file", default=None, help="与 --system-prompt-file/默认提示词做对比的候选 Prompt")
    parser.add_argument("--variant-tools-file", default=None, help="与默认或 --tools-schema-file 对比的候选工具描述")
    parser.add_argument(
        "--splits", default=None,
        help="逗号分隔的分组：tune,holdout,unspecified。mock 默认全部；"
             "live 默认 tune,holdout（排除 unspecified）。传入 all 表示不按 split 过滤",
    )
    parser.add_argument("--label", default=None, help="写入报告文件名的可选标签，例如 baseline_r1")
    args = parser.parse_args(argv)

    if args.mode != "live" and (args.mode != "mock"):
        raise SystemExit("未知模式")
    cases = load_cases(args.cases)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        splits = resolve_requested_splits(args.mode, args.splits)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    cases = select_cases(cases, mode=args.mode, splits=splits)
    system_prompt = load_prompt_file(args.system_prompt_file) if args.system_prompt_file else None
    tool_schemas = load_tools_file(args.tools_schema_file) if args.tools_schema_file else None
    from config import get_settings
    settings = get_settings()

    def _one(prompt, schemas, label):
        runner = _build_runner(args.mode, args.trace_path, prompt, schemas)
        metrics, records = evaluate_agent(cases, runner=runner)
        run_config = collect_run_config(
            mode=args.mode, cases=cases, cases_path=args.cases,
            system_prompt=prompt, tool_schemas=schemas,
            model=settings.llm_model, max_rounds=settings.agent_max_rounds,
        )
        run_config["variant_label"] = args.label or label
        run_config["requested_splits"] = splits
        json_path, md_path = write_report(metrics, records, args.mode, args.report_dir, run_config=run_config)
        return {"metrics": metrics, "records": records, "run_config": run_config,
                "json_path": str(json_path), "md_path": str(md_path)}

    baseline = _one(system_prompt, tool_schemas, "baseline")
    print("===== 汇总 =====")
    for k, v in baseline["metrics"].items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    print("说明: metrics['failed'] 是 Agent 未完成（status=failed）的任务数，"
          "与上面 [FAIL]（success=false）条数含义不同；判分标准未改。")
    print("报告已保存：", baseline["json_path"], baseline["md_path"])

    if args.variant_prompt_file or args.variant_tools_file:
        variant_prompt = (load_prompt_file(args.variant_prompt_file)
                          if args.variant_prompt_file else system_prompt)
        variant_tools = (load_tools_file(args.variant_tools_file)
                         if args.variant_tools_file else tool_schemas)
        variant = _one(variant_prompt, variant_tools, "variant")
        print("===== 候选版本汇总 =====")
        for k, v in variant["metrics"].items():
            print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
        print("候选报告已保存：", variant["json_path"], variant["md_path"])
        cmp_json, cmp_md = write_comparison_report(baseline, variant, args.report_dir, args.mode)
        print("对比报告已保存：", cmp_json, cmp_md)
        return {"baseline": baseline["metrics"], "variant": variant["metrics"]}
    return baseline["metrics"]

if __name__ == "__main__":
    main()
