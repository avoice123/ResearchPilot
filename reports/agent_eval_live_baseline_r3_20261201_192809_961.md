# Agent 评测报告（mode=live，20261201_192809_961）

live 模式调用真实 Qwen，结果会随模型输出变化。真实模型评测必须显式使用 --mode live。

## 运行配置

- git: `108fca14eebcbc62cf5e2f78a88c96825dc8467f` dirty=True
- prompt_version: researchpilot-system-2.1  sha256=`f2eb9133a926c8f889a81a5e5a366c4b621bc5dfee612086f6ff3b9f69d2502f`
- tools_sha256: `8cbe65748f28503fb8e4e834b0331b8f974973f88bc94d56c26f138d71963f62`
- cases: data\agent_eval_cases.json  sha256=`171144f91f204ac97b03410529f7971e9e170f3c60b81f22e87911f6a7e842d2`  count=15
- model: qwen-plus  params={"agent_max_rounds": 5}
- splits: tune=5  holdout=10  unspecified=0

| 指标 | 值 |
| --- | ---: |
| Task Success Rate | 73.3% (11/15) |
| Tool Selection Precision | 94.1% |
| Tool Selection Recall | 94.1% |
| Exact Sequence Accuracy | 86.7% |
| Average Tool Calls | 1.13 |
| Average Latency | 9068.2 ms |
| Tool Execution Success | 100.0% |
| Citation Validity Rate | 87.5% (7/8) |
| Citation Support Rate | 16.7% (1/6) |
| Token usage complete | True |
| prompt_tokens | 72362 |
| completion_tokens | 3838 |
| total_tokens | 76200 |
| cost | None |
| Agent unfinished (metrics[failed], status=failed) | 0 |

失败原因统计：{"wrong_answer": 4, "missing_tool": 1}

说明：`metrics['failed']` 只统计 Agent 未完成的任务（`status=failed`，例如模型请求失败、超过最大轮数）。下面「失败案例」列出的是所有 `success=false` 的题目（含答错、工具选错等），数量通常更多；二者不是同一指标。判分标准未改。Citation Validity / Support 只检查回答里的引用是否来自本次检索、以及被引块是否支撑论断，不计入 Task Success Rate。没有引用时这两项为 None。

## 失败案例（success=false，控制台亦打印为 [FAIL]）

### single_tool_by_params（single_tool）
- 问题：KF=15530000000，KINJ=12430000000 的实验，三种 readout 准确率分别是多少？
- 预期工具：['find_experiment_by_params']，实际：['find_experiment_by_params']
- 失败原因：wrong_answer
- 答案问题：missing keyword: 0.9; missing keyword: 0.89; missing keyword: 0.88
- 错误：-
- task_id：cd63c2185fd84d7a9f60083f405a05ea

### multi_tool_ordered（multi_tool）
- 问题：实验1的 IQ accuracy 为什么比 I accuracy 低？
- 预期工具：['find_experiment_by_id', 'search_research_knowledge']，实际：['search_research_knowledge']
- 失败原因：wrong_answer, missing_tool
- 答案问题：missing keyword: 0.01
- 错误：-
- task_id：63c73f5f9a0a43ee93145d78c093d45c

### holdout_results_santafe_query_clean（results_query）
- 问题：santafe 在无噪声（clean）、8bit 量化、Nv=100、theta=175ps 时，IQ 的 test NMSE 是多少？
- 预期工具：['query_experiment_results']，实际：['query_experiment_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence santafe_clean8_iq_test_nmse
- 错误：-
- task_id：4421543d1d3e4168a68fb96337bc0fe2

### holdout_results_best_mnist_direct（results_query）
- 问题：只看 direct 条件，哪组 MNIST 参数的准确率最高？
- 预期工具：['find_best_results']，实际：['find_best_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence best_direct_mean; missing tool evidence best_direct_nv; missing tool evidence best_direct_theta
- 错误：-
- task_id：d4fbba4b4939492ebb96716d20289128
