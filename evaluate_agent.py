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
import json
import logging
import tempfile
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from agent_trace import TOOL_CALL, TOOL_RESULT, TraceLogger
from tools import run_agent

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
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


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
    from rag import search_chunks_bm25  # 假知识库直接复用 BM25，保证返回格式与真实检索一致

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
        return search_chunks_bm25(question, kb, top_k=3)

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


def make_mock_runner(trace_path=None):
    def runner(case):
        tracer = TraceLogger(path=trace_path) if trace_path else TraceLogger()
        runner.last_tracer = tracer
        return run_agent(case["question"], history=case.get("history"),
                         client=ScriptedClient(case["mock"]["responses"]),
                         tool_functions=make_mock_tools(case), trace_logger=tracer)
    runner.last_tracer = None
    return runner


def make_live_runner():
    def runner(case):
        tracer = TraceLogger()
        runner.last_tracer = tracer
        return run_agent(case["question"], history=case.get("history"), trace_logger=tracer)
    runner.last_tracer = None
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


def check_answer(answer, case: dict) -> tuple[bool, list[str]]:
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

    if error is not None:
        status, error_type, answer, answer_ok, answer_problems = "failed", _classify_exception(error), None, False, []
        reasons.append(error_type)
    else:
        status, error_type, answer = result.get("status", "completed"), None, result.get("answer")
        answer_ok, answer_problems = check_answer(answer, case)
        if not answer_ok:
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
        "failed": n - len(completed),
        "tool_recall": sum(_set_recall(r) for r in records if r["status"] != "failed") / n,
        "full_coverage": sum(1 for r in completed
                             if set(r["expected_tools"]) <= set(r["actual_tools"])) / n,
        "extra_call_rate": (sum(1 for r in completed if set(r["actual_tools"]) - set(r["expected_tools"]))
                            / len(completed) if completed else 0),
        "avg_rounds": (sum(r["rounds"] or 0 for r in completed) / len(completed) if completed else 0),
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
def write_report(metrics: dict, records: list[dict], mode: str, report_dir=DEFAULT_REPORT_DIR) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"agent_eval_{mode}_{stamp}.json"
    md_path = report_dir / f"agent_eval_{mode}_{stamp}.md"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump({"mode": mode, "created_at": stamp, "metrics": metrics, "records": records},
                  f, ensure_ascii=False, indent=2, default=str)

    pct = lambda v: f"{v * 100:.1f}%"
    lines = [
        f"# Agent 评测报告（mode={mode}，{stamp}）", "",
        "mock 模式使用脚本化模型和假工具，衡量的是 Agent Loop 与评测逻辑，不代表 Qwen 真实能力。" if mode == "mock" else
        "live 模式调用真实 Qwen，结果会随模型输出变化。", "",
        "| 指标 | 值 |", "| --- | ---: |",
        f"| Task Success Rate | {pct(metrics['task_success_rate'])} ({sum(r['success'] for r in records)}/{metrics['total']}) |",
        f"| Tool Selection Precision | {pct(metrics['tool_selection_precision'])} |",
        f"| Tool Selection Recall | {pct(metrics['tool_selection_recall'])} |",
        f"| Exact Sequence Accuracy | {pct(metrics['exact_sequence_accuracy'])} |",
        f"| Average Tool Calls | {metrics['avg_tool_calls']:.2f} |",
        f"| Average Latency | {metrics['avg_latency_ms']:.1f} ms |",
        f"| Tool Execution Success | {pct(metrics['tool_execution_success_rate'])} |",
        "", f"失败原因统计：{json.dumps(metrics['failure_reasons'], ensure_ascii=False)}", "",
        "## 失败案例", "",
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="ResearchPilot Agent 评测")
    parser.add_argument("--mode", choices=["mock", "live"], default="mock")
    parser.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    parser.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    parser.add_argument("--trace-path", default=None, help="mock 模式下 trace 写入的文件（默认 TRACE_LOG_PATH）")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    if args.mode == "mock":
        # mock 用例会故意制造工具异常/模型超时；完整错误已写入 trace 文件，这里不再刷屏打印堆栈
        logging.getLogger("tools").setLevel(logging.CRITICAL)
        runner = make_mock_runner(args.trace_path)
    else:
        cases = [c for c in cases if c.get("live", False)]
        runner = make_live_runner()
    metrics, records = evaluate_agent(cases, runner=runner)
    json_path, md_path = write_report(metrics, records, args.mode, args.report_dir)
    print("===== 汇总 =====")
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")
    print("报告已保存：", json_path, md_path)
    return metrics


if __name__ == "__main__":
    main()
