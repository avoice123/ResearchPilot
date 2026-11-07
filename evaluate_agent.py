import json
from datetime import datetime

from tools import run_agent

# 每道题标好“应该用到的工具” expected_tools
test_cases = [
    {
        "question": "实验1的 KF 和 KINJ 分别是多少？",
        "expected_tools": ["find_experiment_by_id"],
    },
    {
        "question": "实验1的 IQ accuracy 是多少？",
        "expected_tools": ["find_experiment_by_id"],
    },
    {
        "question": "KF=15530000000，KINJ=12430000000 的实验，三种 readout 准确率分别是多少？",
        "expected_tools": ["find_experiment_by_params"],
    },
    {
        "question": "Intensity Readout 是如何定义的？",
        "expected_tools": ["search_research_knowledge"],
    },
    {
        "question": "Ridge Regression 的正则化参数 lambda 如何选择？",
        "expected_tools": ["search_research_knowledge"],
    },
    {
        "question": "实验1的 IQ accuracy 为什么比 I accuracy 低？",
        "expected_tools": ["find_experiment_by_id", "search_research_knowledge"],
    },
    {
        "question": "实验99的准确率是多少？",
        "expected_tools": ["find_experiment_by_id"],
    },
]


def evaluate_agent(test_cases):
    if not test_cases:
        raise ValueError("测试问题不能为空")

    recall_sum = 0
    full_coverage_count = 0
    extra_call_count = 0
    rounds_sum = 0
    success_count = 0
    failed_count = 0
    records = []

    for test_case in test_cases:
        expected = set(test_case["expected_tools"])
        try:
            result = run_agent(test_case["question"])
        except Exception as e:
            failed_count += 1
            print("问题：", test_case["question"])
            print("运行失败：", repr(e))
            print("-" * 40)
            records.append({**test_case, "error": repr(e)})
            continue

        used = {step["tool"] for step in result["trace"]}
        correct = expected & used
        extra = used - expected
        recall = len(correct) / len(expected)

        success_count += 1
        recall_sum += recall
        rounds_sum += result["rounds"]
        if expected <= used:
            full_coverage_count += 1
        if extra:
            extra_call_count += 1

        print("问题：", test_case["question"])
        print("应用工具：", expected)
        print("实际工具：", used)
        print("多余工具：", extra or "无")
        print("本题Recall：", recall, "| 轮数：", result["rounds"])
        print("-" * 40)

        records.append({**test_case, **result})

    n = len(test_cases)
    metrics = {
        "total": n,
        "failed": failed_count,
        # 召回和覆盖按全部题算：失败的题记为0分
        "tool_recall": recall_sum / n,
        "full_coverage": full_coverage_count / n,
        "extra_call_rate": extra_call_count / success_count if success_count else 0,
        "avg_rounds": rounds_sum / success_count if success_count else 0,
    }
    return metrics, records


if __name__ == "__main__":
    metrics, records = evaluate_agent(test_cases)
    print("===== 汇总 =====")
    for k, v in metrics.items():
        print(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}")

    out = f"./data/agent_eval_{datetime.now():%Y%m%d_%H%M%S}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "records": records}, f,
                  ensure_ascii=False, indent=2, default=str)
    print("详细记录已保存：", out)
