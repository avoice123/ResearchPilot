# Agent live 对照汇总（2026-12-01）

- 时区：Asia/Shanghai。只跑 tune+holdout（15 题；tune 5、holdout 10）。
- 基线：生产 Prompt `researchpilot-system-2.1`，3 轮。
- 候选：人工编写的 `candidate_tune_id_and_raw_numbers_v2`，3 轮；未写入生产 `tools.py`。
- 判定看 holdout：均值差值 0，**未观察到显著提升**，候选未采用。
- tune 均值 60.0%→73.3% 是对照集本身，不能当推广证据。
- 六轮 usage_tokens 合计 498830；cost 为 unknown（未估算，不折算人民币）。
- 冻结哈希：`171144f91f204ac97b03410529f7971e9e170f3c60b81f22e87911f6a7e842d2`。

## 均值

| 分组 | 基线 2.1 均值（min–max） | 候选 v2 均值（min–max） | 差值 |
| --- | ---: | ---: | ---: |
| tune（n=5） | 60.0%（60.0%–60.0%） | 73.3%（60.0%–80.0%） | +13.3 个百分点 |
| holdout（n=10） | 76.7%（70.0%–80.0%） | 76.7%（70.0%–80.0%） | 0.0 个百分点 |
| 全体 15 题 | 71.1%（66.7%–73.3%） | 75.6%（73.3%–80.0%） | +4.4 个百分点 |

## 各轮

| 轮次 | 报告 | tune | holdout | 全体 | tokens |
| --- | --- | ---: | ---: | ---: | ---: |
| baseline_r1_20261201_192323_616 | [agent_eval_live_baseline_r1_20261201_192323_616.md](agent_eval_live_baseline_r1_20261201_192323_616.md) | 3/5（60.0%） | 8/10（80.0%） | 11/15（73.3%） | 73193 |
| baseline_r2_20261201_192539_793 | [agent_eval_live_baseline_r2_20261201_192539_793.md](agent_eval_live_baseline_r2_20261201_192539_793.md) | 3/5（60.0%） | 7/10（70.0%） | 10/15（66.7%） | 72728 |
| baseline_r3_20261201_192809_961 | [agent_eval_live_baseline_r3_20261201_192809_961.md](agent_eval_live_baseline_r3_20261201_192809_961.md) | 3/5（60.0%） | 8/10（80.0%） | 11/15（73.3%） | 76200 |
| candidate_v2_r1_20261201_193210_786 | [agent_eval_live_candidate_v2_r1_20261201_193210_786.md](agent_eval_live_candidate_v2_r1_20261201_193210_786.md) | 3/5（60.0%） | 8/10（80.0%） | 11/15（73.3%） | 92336 |
| candidate_v2_r2_20261201_193405_851 | [agent_eval_live_candidate_v2_r2_20261201_193405_851.md](agent_eval_live_candidate_v2_r2_20261201_193405_851.md) | 4/5（80.0%） | 7/10（70.0%） | 11/15（73.3%） | 92205 |
| candidate_v2_r3_20261201_193557_232 | [agent_eval_live_candidate_v2_r3_20261201_193557_232.md](agent_eval_live_candidate_v2_r3_20261201_193557_232.md) | 4/5（80.0%） | 8/10（80.0%） | 12/15（80.0%） | 92168 |

## 说明

- 生产系统提示词版本仍是 `researchpilot-system-2.1`，本对照没有 adopt。
- 没有改金标或 holdout 题目。
- 本汇总由各轮 JSON 汇总生成；路径已去掉本机绝对路径，不含密钥。
