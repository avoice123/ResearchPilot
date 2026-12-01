# 可控优化实验报告（mode=mock，20261201_172754，Asia/Shanghai）

这是受控对照实验，不是自进化 Agent。第一版只用 mock 跑通「基线 vs 人工候选」流程。

**重要说明：** mock 使用脚本化模型和假工具。下面的成功率、错误分类只反映评测流程与 Agent Loop，**不是 Qwen 准确率，也不能写成质量提升。** 真实模型对照必须另行授权并显式使用 live（本模块第一版尚未开放）。
调优集（tune）与留出集（holdout）分开报告；候选若依据失败案例，只针对调优集失败原因编写。holdout 只用于报告，不根据 holdout 结果改候选或改标准答案。成本无法核实时记为 unknown，未做估算。

## 实验元数据

- experiment_id: `opt_20261201_172723`
- 采用状态: 未采用（第一版只做对照与报告，不切换生产 Prompt）
- 当前生产 Prompt: `researchpilot-system-2.1`  sha256=`f2eb9133a926c8f889a81a5e5a366c4b621bc5dfee612086f6ff3b9f69d2502f`
- 用例: `C:\practice code\ResearchPilot\data\agent_eval_cases.json`  sha256=`9a0d87632d3eceff588452b51a6fcc92330fc82850d1cdc1154281846d38154a`（实验前后未改）
- 基线版本: `baseline_researchpilot-system-2.1_f2eb9133`
- 候选版本: `candidate_quote_tool_numbers_v1_68fb2171`
- 基线配置: `C:\practice code\ResearchPilot\experiments\configs\baseline_researchpilot-system-2.1.json`  authored_by=repository default
- 候选配置: `C:\practice code\ResearchPilot\experiments\configs\candidate_quote_tool_numbers_v1.json`  authored_by=human
- 候选针对分组: ['tune']
- 候选明确不针对: ['holdout']
- 失败摘要: experiments/failure_summaries/live_20261127_tune.md

## 对照结果

| 项 | baseline | candidate |
| --- | --- | --- |
| prompt_version | researchpilot-system-2.1 | candidate-quote-tool-numbers-v1 |
| prompt_sha256 | `f2eb9133a926c8f889a81a5e5a366c4b621bc5dfee612086f6ff3b9f69d2502f` | `68fb2171d7edbf5c2c31abfc7649eabe968f14025f5ce59955073a7451f406fd` |
| tools_sha256 | `8cbe65748f28503fb8e4e834b0331b8f974973f88bc94d56c26f138d71963f62` | `7f3a9a80b3aa34b78afda11a5959af4cc6a74d5320496bc54d3415f82bbb685c` |
| Task Success Rate（全体，mock） | 66.7% (16/24) | 66.7% (16/24) |
| tune | 100.0% (5/5) | 100.0% (5/5) |
| holdout（仅报告，不据此改候选） | 25.0% (1/4) | 25.0% (1/4) |
| unspecified | 66.7% (10/15) | 66.7% (10/15) |
| failure_reasons | {"wrong_order": 1, "unnecessary_tool": 2, "wrong_answer": 4, "model_request_error": 1, "max_rounds_exceeded": 1} | {"wrong_order": 1, "unnecessary_tool": 2, "wrong_answer": 4, "model_request_error": 1, "max_rounds_exceeded": 1} |
| avg_latency_ms | 663.6 | 603.1 |
| cost | unknown | unknown |
| token usage complete | False | False |

## 候选说明（人工编写，未自动采用）

根据 2026-11-27 live 基线中调优集失败案例人工编写，不是模型自动改写的生产代码。single_tool_by_params：工具选对了，但回答把工具里的小数准确率改成了百分数，因而没有出现 0.9 / 0.89 / 0.88。multi_tool_ordered：工具顺序正确，也提到了资料不足，但没有写出 I 与 IQ 的数值差 0.01。候选在原 2.1 提示词上增加两条规则：照抄工具返回的原始数字形式；比较结果时同时写出两个数值及其差值，资料不足时仍须逐字写「当前资料不足以确定原因」。同时补充 find_experiment_by_id / find_experiment_by_params 的工具描述，标明 acc_* 是小数形式。未针对 holdout_results_santafe_query_clean 或其他留出集失败改写。本候选只供对照，不得根据 mock 结果宣传质量提升，也尚未采用。

分项评测报告：
- 基线：`C:\practice code\ResearchPilot\reports\agent_eval_mock_baseline_researchpilot-system-2.1_20261201_172740_013.md`
- 候选：`C:\practice code\ResearchPilot\reports\agent_eval_mock_candidate_quote_tool_numbers_v1_20261201_172754_599.md`

版本快照已写入 `experiments/versions/`，可用于查看或作为后续对照的可回退记录。要把候选变成默认生产配置，必须走独立的 adopt 命令并提供审核记录；第一版即使审核完整也不会改写 `tools.py`。
