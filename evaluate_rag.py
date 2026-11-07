from llm_service import client, ask_llm
import math
import json

from rag import load_chunk_index, search_chunks

test_cases = [
    {
        "question": "Intensity Readout 如何定义？当 Nv=250 时状态维度是多少？",
        "gold_ids": [11]
    },
    {
        "question": "当前 Quadratic Memory Capacity 使用什么形式的目标函数？是否包含 single-delay Legendre polynomial 项？",
        "gold_ids": [31]
    },
    {
        "question": "Ridge Regression 的正则化参数 lambda 如何选择？",
        "gold_ids": [23]
    },
    {
        "question": "在 DFB 激光储备计算中，IQ Readout 和 Intensity Readout 有什么区别？当 Nv=250 时，两者的状态维度分别是多少？",
        "gold_ids": [10, 11]
    }
]
chunk_index = load_chunk_index("./data/chunk_index.json")

def evaluate_retrieval(test_cases, chunk_index, top_k=5):
    hit_chunk_count = 0
    recall_sum = 0
    full_coverage_count = 0

    question_count = len(test_cases)

    if not test_cases:
        raise ValueError("测试问题不能为空")

    for test_case in test_cases:
        gold_ids = set(test_case["gold_ids"])

        if not gold_ids:
            raise ValueError("正确 Chunk ID 不能为空")

        results = search_chunks(
            test_case["question"], chunk_index, top_k
        )

        retrieved_ids = {result[2] for result in results}
        if gold_ids <= retrieved_ids:
            full_coverage_count += 1

        correct_ids = gold_ids & retrieved_ids
        print("问题：", test_case["question"])
        print("正确ID：", gold_ids)
        print("检索ID：", retrieved_ids)
        print("命中ID：", correct_ids)
        print("本题Recall：", len(correct_ids) / len(gold_ids))
        print("-" * 40)
        if correct_ids:
            hit_chunk_count += 1

        recall_sum += len(correct_ids) / len(gold_ids)

    hit_at_k = hit_chunk_count / question_count
    recall_at_k = recall_sum / question_count
    full_coverage_at_k = full_coverage_count / question_count

    return hit_at_k, recall_at_k, full_coverage_at_k

if __name__ == "__main__":
    question_1 = "IQ Readout 的定义是什么？Nv=250 时状态维度是多少？"
    question_2 = "Intensity Readout 的定义是什么？Nv=250 时状态维度是多少？"
    chunk_index = load_chunk_index("./data/chunk_index.json")
    search_results_1 = search_chunks(question_1, chunk_index, top_k=2)
    search_results_2 = search_chunks(question_2, chunk_index, top_k=2)
    ids_1 = {result[2] for result in search_results_1}
    ids_2 = {result[2] for result in search_results_2}

    merged_ids = ids_1 | ids_2

    print("合并后的 Chunk ID：", sorted(merged_ids))
    print("是否完整覆盖：", {10, 11} <= merged_ids)




