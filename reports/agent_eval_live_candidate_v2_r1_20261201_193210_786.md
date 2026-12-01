# Agent 评测报告（mode=live，20261201_193210_786）

live 模式调用真实 Qwen，结果会随模型输出变化。真实模型评测必须显式使用 --mode live。

## 运行配置

- git: `108fca14eebcbc62cf5e2f78a88c96825dc8467f` dirty=True
- prompt_version: None  sha256=`b43f1ca8aee5a9bd5fd13f2c73062d562392296111cbb6ea02a54dcfe828c11d`
- tools_sha256: `2280d758c2372a58e583a9402f45f2757d353a3cfab668d7efd0fb54dab57cbb`
- cases: data\agent_eval_cases.json  sha256=`171144f91f204ac97b03410529f7971e9e170f3c60b81f22e87911f6a7e842d2`  count=15
- model: qwen-plus  params={"agent_max_rounds": 5}
- splits: tune=5  holdout=10  unspecified=0

| 指标 | 值 |
| --- | ---: |
| Task Success Rate | 73.3% (11/15) |
| Tool Selection Precision | 94.4% |
| Tool Selection Recall | 100.0% |
| Exact Sequence Accuracy | 93.3% |
| Average Tool Calls | 1.20 |
| Average Latency | 8175.7 ms |
| Tool Execution Success | 100.0% |
| Citation Validity Rate | 100.0% (5/5) |
| Citation Support Rate | 25.0% (1/4) |
| Token usage complete | True |
| prompt_tokens | 89722 |
| completion_tokens | 2614 |
| total_tokens | 92336 |
| cost | None |
| Agent unfinished (metrics[failed], status=failed) | 0 |

失败原因统计：{"wrong_answer": 4}

说明：`metrics['failed']` 只统计 Agent 未完成的任务（`status=failed`，例如模型请求失败、超过最大轮数）。下面「失败案例」列出的是所有 `success=false` 的题目（含答错、工具选错等），数量通常更多；二者不是同一指标。判分标准未改。Citation Validity / Support 只检查回答里的引用是否来自本次检索、以及被引块是否支撑论断，不计入 Task Success Rate。没有引用时这两项为 None。

## 失败案例（success=false，控制台亦打印为 [FAIL]）

### single_tool_by_params（single_tool）
- 问题：KF=15530000000，KINJ=12430000000 的实验，三种 readout 准确率分别是多少？
- 预期工具：['find_experiment_by_params']，实际：['find_experiment_by_params']
- 失败原因：wrong_answer
- 答案问题：missing keyword: 0.88
- 错误：-
- task_id：56041d5c2c5c414c829a80141f0d1691

### multi_tool_ordered（multi_tool）
- 问题：实验1的 IQ accuracy 为什么比 I accuracy 低？
- 预期工具：['find_experiment_by_id', 'search_research_knowledge']，实际：['find_experiment_by_id', 'search_research_knowledge']
- 失败原因：wrong_answer
- 答案问题：missing keyword: 0.01
- 错误：-
- task_id：094d07620ef5419ab39ba3a1eaab4a7c

### holdout_results_santafe_query_clean（results_query）
- 问题：santafe 在无噪声（clean）、8bit 量化、Nv=100、theta=175ps 时，IQ 的 test NMSE 是多少？
- 预期工具：['query_experiment_results']，实际：['query_experiment_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence santafe_clean8_iq_test_nmse
- 错误：-
- task_id：535b690ab7a84c2c968064cff18f1afe

### holdout_results_best_mnist_direct（results_query）
- 问题：只看 direct 条件，哪组 MNIST 参数的准确率最高？
- 预期工具：['find_best_results']，实际：['find_best_results']
- 失败原因：wrong_answer
- 答案问题：missing tool evidence best_direct_mean; missing tool evidence best_direct_nv; missing tool evidence best_direct_theta
- 错误：-
- task_id：4831e7f7464b44b9b3845617244d007a
