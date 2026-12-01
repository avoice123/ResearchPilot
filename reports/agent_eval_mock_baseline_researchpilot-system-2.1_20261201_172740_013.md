# Agent 评测报告（mode=mock，20261201_172740_013）

mock 模式使用脚本化模型和假工具，衡量的是 Agent Loop 与评测逻辑，不代表 Qwen 真实能力。

## 运行配置

- git: `42bf3aefeb96ad075a073f7f83b6c5c2afc1f2a8` dirty=True
- prompt_version: researchpilot-system-2.1  sha256=`f2eb9133a926c8f889a81a5e5a366c4b621bc5dfee612086f6ff3b9f69d2502f`
- tools_sha256: `8cbe65748f28503fb8e4e834b0331b8f974973f88bc94d56c26f138d71963f62`
- cases: C:\practice code\ResearchPilot\data\agent_eval_cases.json  sha256=`9a0d87632d3eceff588452b51a6fcc92330fc82850d1cdc1154281846d38154a`  count=24
- model: qwen-plus  params={"agent_max_rounds": 5}
- splits: tune=5  holdout=4  unspecified=15

| 指标 | 值 |
| --- | ---: |
| Task Success Rate | 66.7% (16/24) |
| Tool Selection Precision | 80.6% |
| Tool Selection Recall | 100.0% |
| Exact Sequence Accuracy | 83.3% |
| Average Tool Calls | 1.29 |
| Average Latency | 663.6 ms |
| Tool Execution Success | 90.3% |
| Citation Validity Rate | None (0/0) |
| Citation Support Rate | None (0/0) |
| Token usage complete | False |
| prompt_tokens | None |
| completion_tokens | None |
| total_tokens | None |
| cost | None |
| Agent unfinished (metrics[failed], status=failed) | 2 |

失败原因统计：{"wrong_order": 1, "unnecessary_tool": 2, "wrong_answer": 4, "model_request_error": 1, "max_rounds_exceeded": 1}

说明：`metrics['failed']` 只统计 Agent 未完成的任务（`status=failed`，例如模型请求失败、超过最大轮数）。下面「失败案例」列出的是所有 `success=false` 的题目（含答错、工具选错等），数量通常更多；二者不是同一指标。判分标准未改。Citation Validity / Support 只检查回答里的引用是否来自本次检索、以及被引块是否支撑论断，不计入 Task Success Rate。没有引用时这两项为 None。

## 失败案例（success=false，控制台亦打印为 [FAIL]）

### wrong_tool_order（tool_order）
- 问题：先查实验1的 IQ 准确率，再根据资料说明 IQ Readout 的状态维度。
- 预期工具：['find_experiment_by_id', 'search_research_knowledge']，实际：['search_research_knowledge', 'find_experiment_by_id']
- 失败原因：wrong_order
- 答案问题：-
- 错误：-
- task_id：d8834714ec5548b49425fc33b696d5e3

### unnecessary_extra_call（extra_call）
- 问题：实验1的 KF 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id', 'search_research_knowledge']
- 失败原因：unnecessary_tool
- 答案问题：-
- 错误：-
- task_id：b388d5c244b443179a316738d64063d1

### wrong_final_answer（wrong_answer）
- 问题：实验1的 I accuracy 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id']
- 失败原因：wrong_answer
- 答案问题：missing keyword: 0.9
- 错误：-
- task_id：2bf3e2711bab4fd9ad80bb8e73d4a597

### model_request_failure（model_failure）
- 问题：实验1的 KINJ 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id']
- 失败原因：model_request_error
- 答案问题：-
- 错误：ModelRequestError('LLM request failed: TimeoutError')
- task_id：eadc0fae304c43a5a288e4551ca755fd

### max_rounds_loop（multi_step）
- 问题：IQ Readout 的定义是什么？
- 预期工具：['search_research_knowledge']，实际：['search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge']
- 失败原因：max_rounds_exceeded, unnecessary_tool
- 答案问题：-
- 错误：MaxRoundsExceededError('Agent exceeded maximum rounds')
- task_id：5239181ab43d471a9b9411e1d8b9174a

### holdout_results_compare_iq_mnist_direct（results_query）
- 问题：MNIST 在 Nv=35、theta=500ps、direct 条件下 IQ 比 I 好多少？
- 预期工具：['compare_iq_readout']，实际：['compare_iq_readout']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence iq_minus_i; missing tool evidence mnist_direct_I; missing tool evidence mnist_direct_IQ
- 错误：-
- task_id：86c50359493546a1afb4b82bccfcca9e

### holdout_results_santafe_query_clean（results_query）
- 问题：santafe 在无噪声（clean）、8bit 量化、Nv=100、theta=175ps 时，IQ 的 test NMSE 是多少？
- 预期工具：['query_experiment_results']，实际：['query_experiment_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence santafe_clean8_iq_test_nmse
- 错误：-
- task_id：f4c0f4de708044329260808c6d888110

### holdout_results_best_mnist_direct（results_query）
- 问题：只看 direct 条件，哪组 MNIST 参数的准确率最高？
- 预期工具：['find_best_results']，实际：['find_best_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence best_direct_mean; missing tool evidence best_direct_nv; missing tool evidence best_direct_theta
- 错误：-
- task_id：eab547705bad4ff8a59792e4b1c5fe7e
