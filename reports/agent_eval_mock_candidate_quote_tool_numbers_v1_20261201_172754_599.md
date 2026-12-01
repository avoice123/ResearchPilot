# Agent 评测报告（mode=mock，20261201_172754_599）

mock 模式使用脚本化模型和假工具，衡量的是 Agent Loop 与评测逻辑，不代表 Qwen 真实能力。

## 运行配置

- git: `42bf3aefeb96ad075a073f7f83b6c5c2afc1f2a8` dirty=True
- prompt_version: candidate-quote-tool-numbers-v1  sha256=`68fb2171d7edbf5c2c31abfc7649eabe968f14025f5ce59955073a7451f406fd`
- tools_sha256: `7f3a9a80b3aa34b78afda11a5959af4cc6a74d5320496bc54d3415f82bbb685c`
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
| Average Latency | 603.1 ms |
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
- task_id：a5832438291749119a854baf80e4d7ed

### unnecessary_extra_call（extra_call）
- 问题：实验1的 KF 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id', 'search_research_knowledge']
- 失败原因：unnecessary_tool
- 答案问题：-
- 错误：-
- task_id：b3f55b106e004780b72d0eb55b25b08d

### wrong_final_answer（wrong_answer）
- 问题：实验1的 I accuracy 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id']
- 失败原因：wrong_answer
- 答案问题：missing keyword: 0.9
- 错误：-
- task_id：9262815b7d2c47a4afe0ec2a41a69e20

### model_request_failure（model_failure）
- 问题：实验1的 KINJ 是多少？
- 预期工具：['find_experiment_by_id']，实际：['find_experiment_by_id']
- 失败原因：model_request_error
- 答案问题：-
- 错误：ModelRequestError('LLM request failed: TimeoutError')
- task_id：54fdfcf8d2bb46fa9e72bfadd2e30fd0

### max_rounds_loop（multi_step）
- 问题：IQ Readout 的定义是什么？
- 预期工具：['search_research_knowledge']，实际：['search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge', 'search_research_knowledge']
- 失败原因：max_rounds_exceeded, unnecessary_tool
- 答案问题：-
- 错误：MaxRoundsExceededError('Agent exceeded maximum rounds')
- task_id：d6a38a118f9e416787f0361d5e684cb8

### holdout_results_compare_iq_mnist_direct（results_query）
- 问题：MNIST 在 Nv=35、theta=500ps、direct 条件下 IQ 比 I 好多少？
- 预期工具：['compare_iq_readout']，实际：['compare_iq_readout']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence iq_minus_i; missing tool evidence mnist_direct_I; missing tool evidence mnist_direct_IQ
- 错误：-
- task_id：4ba8b0bb1a6140188a958cf770fc3360

### holdout_results_santafe_query_clean（results_query）
- 问题：santafe 在无噪声（clean）、8bit 量化、Nv=100、theta=175ps 时，IQ 的 test NMSE 是多少？
- 预期工具：['query_experiment_results']，实际：['query_experiment_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence santafe_clean8_iq_test_nmse
- 错误：-
- task_id：9b52a5993f4e4899b62e7ae9afa0cb56

### holdout_results_best_mnist_direct（results_query）
- 问题：只看 direct 条件，哪组 MNIST 参数的准确率最高？
- 预期工具：['find_best_results']，实际：['find_best_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence best_direct_mean; missing tool evidence best_direct_nv; missing tool evidence best_direct_theta
- 错误：-
- task_id：84efbf5082c1463a86490fd0a038b6f8
