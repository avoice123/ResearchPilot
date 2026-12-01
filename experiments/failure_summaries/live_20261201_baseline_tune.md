# 2026-12-01 基线 3 轮 live 的调优集失败摘要（供人工编写候选）

来源：
- reports/agent_eval_live_baseline_r1_20261201_192323_616.md
- reports/agent_eval_live_baseline_r2_20261201_192539_793.md
- reports/agent_eval_live_baseline_r3_20261201_192809_961.md

只根据 tune 失败编写候选。holdout 结果仅用于事后对照，不在此作为改 Prompt 的依据。未改标准答案。

## tune 三轮均失败的题目

### single_tool_by_params（3/3 wrong_answer）
- 工具选择正确：find_experiment_by_params
- 三轮回答都把工具返回的小数改写成了「I 90.84%、IQ 89.74%、P 89.84%」
- 判分关键词 0.9 / 0.89 / 0.88 因此缺失
- 人工判断：约束按工具返回的原始小数形式照抄，不要改成百分比

### multi_tool_ordered（3/3 wrong_answer + missing_tool）
- 三轮都没有调用 find_experiment_by_id（两轮只检索知识库，一轮未调用任何工具）
- 模型把「实验1」理解成未定义的结果表参数，向用户追问 ID 或 MNIST/Santa Fe 条件
- 因此也没有写出数值差 0.01
- 人工判断：明确「实验N」就是 experiment_id=N，应立即查询；需要数据+解释时必须先查实验再检索，并写出两个数值及其差值

## 说明

tune 题 single_tool_by_params 的关键词金标仍是 0.9/0.89/0.88（未改）。本机真实库为 acc_i=0.9084、acc_iq=0.8974、acc_p=0.8984。照抄原始小数可能覆盖 0.9 与 0.89 子串，但不保证出现 0.88；不得为了凑关键词去编造 0.88。
