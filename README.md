# ResearchPilot

面向光子储备计算实验的科研问答工具。ResearchPilot 将 MATLAB 实验结果存入 SQLite，把科研资料建成可检索的文本索引，再通过一个 FastAPI 接口回答实验查询和资料问答。涉及实验原因时，Agent 会尝试结合数据库记录和资料；提示词要求在证据不足时明确说明。

**技术栈：** Python · FastAPI · Pydantic · SQLite · SciPy · Qwen Tool Calling · pytest · GitHub Actions

## 快速开始

以下命令以 Windows PowerShell 为例。请先安装 Python 3.13（与 CI 一致）和 Git，确认 `python --version` 显示 3.13，再在仓库根目录运行。数据库和知识索引使用相对路径；仓库已包含 `data/chunk_index.json`，无需重建索引。

```powershell
git clone https://github.com/avoice123/ResearchPilot.git
Set-Location ResearchPilot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
.\.venv\Scripts\python.exe -m uvicorn api:app
```

打开 [Swagger UI](http://127.0.0.1:8000/docs)，或访问 [健康检查](http://127.0.0.1:8000/health)（预期返回 `{"status":"ok"}`）。

- **数据库初始化：** 服务启动时（FastAPI lifespan）会自动执行 `init_db()`，在 `DB_PATH`（默认 `research_pilot.db`）创建 `experiments` 表，可重复执行。不启动服务也可以手动初始化：`.\.venv\Scripts\python.exe db.py`。空库下 `GET /experiments` 返回 `[]`。
- **只体验导入、查询和数值分析：** 不需要 API Key。模型客户端改为第一次真正调用模型时才创建。
- **体验 Agent 和 AI 分析：** 将 `.env` 的 `DASHSCOPE_API_KEY` 替换为自己的阿里云百炼（DashScope）API Key，再重启服务。模型对话默认使用 `qwen-plus`，知识查询使用 `text-embedding-v4`，均需要网络访问。`.env` 已被 Git 忽略。
- **其他配置：** 见 [.env.example](.env.example)，包括数据库路径、知识索引路径、Agent 最大轮数、Trace 日志路径、导入目录白名单、可选 Langfuse 与可选 Mem0 长期记忆等。
- **知识检索策略：** Agent 的 `search_research_knowledge` 可通过环境变量 `RAG_SEARCH_METHOD` 在 `dense`、`bm25`、`hybrid` 之间切换，默认 `hybrid`（先 Dense + BM25，再用 RRF 融合）。这是把仓库里已有的混合检索接入 Agent 的工程默认，不是 holdout 上已经证实的效果优势。2026-12-01 的 RAG 对照已在同一查询向量缓存下比较 dense / bm25 / hybrid / hybrid_rerank，详见下文「RAG 检索评测」。若要与更早的仅 Dense 行为一致，设置 `RAG_SEARCH_METHOD=dense`。可选参数：`RAG_TOP_K`（默认 3）、`RAG_CANDIDATE_K`（Hybrid 每路候选数，默认 20）、`RAG_RRF_K`（默认 60）。可选 Reranker **默认关闭**（`RAG_RERANK_ENABLED=false`）：设置 `RAG_RERANK_ENABLED=true` 后，会在检索候选上调用百炼 `qwen3-rerank`（与现有 `DASHSCOPE_API_KEY` 共用额度；欠费时不要开启）。失败时默认回退到未重排的 Hybrid/检索结果，并记录原因；可用 `RAG_RERANK_ON_ERROR=raise` 改为直接报错。瞬时失败会按 `RAG_RERANK_MAX_RETRIES`（默认 2）和 `RAG_RERANK_BACKOFF_SECONDS`（默认 0.5）重试，耗尽后仍按 `RAG_RERANK_ON_ERROR` 失败开放；这两项不会把默认开关打开。修改 `.env` 后需重启服务。知识检索工具现在会一并返回可溯源字段：`chunk_id`、内容哈希 `chunk_key`，以及索引里已有的来源文件、标题、章节、页码或字符偏移；现成的 `data/chunk_index.json` 只有块文本和序号，因此不会虚构文件名，只根据块内 Markdown 标题推断 `title`/`section`。Agent 回答中的引用用 `[chunk_id:<id>]` 标注。评测会单独统计 Citation Validity（引用是否出现在本次检索结果中）和 Citation Support（被引块是否按确定规则支撑论断：论断中的数字须出现在块内，且实词覆盖率至少 0.5），这两项不计入 Task Success Rate，也不调用模型。
- **macOS / Linux：** 用 `python3.13 -m venv .venv` 创建环境，后续使用 `./.venv/bin/python`；用 `cp .env.example .env` 创建配置（仅在 `.env` 不存在时）。

## 演示：从 MAT 导入到 Agent 问答

服务启动后，在第二个 PowerShell 窗口切到仓库根目录。下面的命令在系统临时目录生成两个**合成样例**，再通过 API 导入、查询。无需提供原始科研文件。

```powershell
$demoFiles = @'
from pathlib import Path
from tempfile import mkdtemp
from scipy.io import savemat

folder = Path(mkdtemp(prefix="researchpilot-demo-"))
state = folder / "state.mat"
result = folder / "result.mat"
savemat(str(state), {"KF": 15530000000, "KINJ": 12430000000})
savemat(str(result), {"ACC_I": 0.90, "ACC_IQ": 0.89, "ACC_P": 0.88})
print(state)
print(result)
'@ | & .\.venv\Scripts\python.exe -

$body = @{state_file = $demoFiles[0]; result_file = $demoFiles[1]} | ConvertTo-Json
$demo = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/experiments/import" -ContentType "application/json; charset=utf-8" -Body $body
Invoke-RestMethod "http://127.0.0.1:8000/experiments/$($demo.id)/analysis"
```

在空库导入这组数据后，分析接口应返回 `best_readout: I` 和 `best_acc: 0.90`。导入按 `KF + KINJ` 去重；如果数据库已有相同参数，接口会返回现有记录的 ID。导入接口接收的是**服务端能读取的 `.mat` 文件路径**，不是文件上传；设置 `IMPORT_ALLOWED_DIR` 后只允许读取该目录内的文件。使用自己的 MAT 文件时，状态文件应包含 `KF`、`KINJ`，结果文件应包含 `ACC_I`、`ACC_IQ`、`ACC_P`，各字段都应是单元素值；字段缺失时接口返回 422。

配置真实 Key 后，可在 Swagger UI 的 `POST /agent/ask` 中提交以下请求。若导入返回的 ID 不是 1，请替换问题中的编号。

```json
{"question": "实验 1 的 IQ 准确率比 I 低多少？资料能否解释原因？"}
```

这个问题同时需要数据库记录和科研资料。预期的工具路线是先按 ID 查实验，再检索知识库；按样例数据，IQ 比 I 低 1 个百分点。如果资料无法解释原因，提示词要求明确回答证据不足。API 返回 `{"answer": "..."}`；完整执行轨迹见下一节的 Trace 日志。模型输出和实际工具路线可能随运行而变化。

## 导入真实实验 CSV

除了上面的 `.mat` 导入，ResearchPilot 可以直接导入 MATLAB 实验脚本输出的汇总 CSV，存入长表 `experiment_results`（一行 = 任务 × Nv × theta × 条件 × 读出 × 数据划分 × 指标）。同一个测量值只保存一次，重复导入会显示“跳过重复”。

| 支持的文件 | 识别方式 | 写入内容 |
| --- | --- | --- |
| `mnist_fixed_delay_summary.csv` | 表头含 `Nv,ThetaPs,MaskedIntensityPct,...` | `task=mnist`，`metric=accuracy_pct`（越高越好），条件 `masked` / `direct`，Intensity 记为 `I` |
| 量化实验 `summary.csv`、`comparison_8bit.csv` | 表头含 `I_val_mean` / `IQ_val_mean` | `task=santafe`，`metric=nmse`（越低越好，另有 `nmse_expanded`），`val` / `test`，条件如 `SNR20dB;bits=8`、`clean;bits=Inf` |
| `fixedT_noise_summary.csv`、`paper_noise_summary.csv`、`SantaFe_Nv_fixedT_scan.csv` | 表头含 `I_mean,IQ_mean` | `I_mean` 为验证集 NMSE（已与 per_mask 文件核对），`I_test_mean` 为测试集 |
| `readout_summary.csv` | 表头含 `readout,...,test_mean` | 各种读出（I、A、I_A…）的 val / test NMSE |

噪声条件优先取文件自身的列（`noise_case`、`process_noise`、`noise_level`），否则从路径推断（文件夹名含 `SNR20dB` 或 `clean`），也可以用 `--condition` 指定。per_mask / per_case 原始数据、lambda 曲线、ACF / 相关性分析、配对差值文件会被明确拒绝并说明原因。

下面的命令导入到单独的演示库 `data\results_demo.db`（`*.db` 已被 Git 忽略），不会改动 `research_pilot.db`。在 PowerShell 中逐段复制运行：

```powershell
Set-Location "C:\practice code\ResearchPilot"
$env:DB_PATH = "data\results_demo.db"      # 不设置则写入默认的 research_pilot.db

# 1. 导入（可一次传多个文件；重复运行只会显示“跳过重复”）
.\.venv\Scripts\python.exe import_results.py "C:\Users\Administrator\Documents\Codex\2026-10-07\11\outputs\mnist_fixed_delay_scan\mnist_fixed_delay_summary.csv"
.\.venv\Scripts\python.exe import_results.py "C:\Users\Administrator\Desktop\LK_SantaFe_Noise\outputs\quantization_fixedT_process_SNR20dB\summary.csv" "C:\Users\Administrator\Desktop\LK_SantaFe_Noise\outputs\quantization_fixedT_clean\summary.csv"

# 只看 I / IQ 对比、不写数据库
.\.venv\Scripts\python.exe analyze_experiment.py "C:\Users\Administrator\Documents\Codex\2026-10-07\11\outputs\mnist_fixed_delay_scan\mnist_fixed_delay_summary.csv"

# 2. 启动服务（保持这个窗口开着）
.\.venv\Scripts\python.exe -m uvicorn api:app --port 8010
```

浏览器打开 http://127.0.0.1:8010/docs 可以直接试接口。或者在第二个 PowerShell 窗口中运行：

```powershell
# MNIST Nv=50、theta=350 ps、masked：IQ 比 I 好多少（improvement 单位为百分点）
Invoke-RestMethod "http://127.0.0.1:8010/results/compare-iq?task=mnist&nv=50&theta_ps=350&condition=masked" | Format-List

# Santa Fe 20 dB 过程噪声 + 8 bit 量化，Nv=50 的 IQ 测试集 NMSE
Invoke-RestMethod "http://127.0.0.1:8010/results?task=santafe&nv=50&readout=IQ&split=test&metric=nmse&condition=SNR20dB;bits=8" | Format-Table nv,theta_ps,condition,readout,split,mean,std

# 准确率最高的 3 组 MNIST 参数（NMSE 会自动取最小）
Invoke-RestMethod "http://127.0.0.1:8010/results/best?task=mnist&metric=accuracy_pct&top_k=3" | Format-Table nv,theta_ps,condition,readout,mean

# 通过 API 导入（路径必须是服务端可读的 .csv；设置 IMPORT_ALLOWED_DIR 后只能导入该目录内的文件）
$body = @{ file_path = "C:\Users\Administrator\Desktop\LK_SantaFe_Noise\outputs\quantization_fixedT_clean\summary.csv" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8010/results/import-csv" -ContentType "application/json" -Body $body
```

配置真实 `DASHSCOPE_API_KEY` 后，`POST /agent/ask` 以及命令行 `run_agent` 可以回答“Nv=50 时 IQ 比 I 好多少”“santafe 20dB 下 8bit IQ test NMSE 是多少”“哪组 MNIST 参数最好”等问题。`query_experiment_results`、`compare_iq_readout`、`find_best_results` 三个工具在未设置 `DB_PATH`/`RESULTS_DB_PATH` 时，会读取已有结果库 `data/results_demo.db`（本机约 600 行 `experiment_results`），而不会去查默认没有结果表数据的 `research_pilot.db`，也不会把两库合并。若要指定结果库，请设置 `RESULTS_DB_PATH`。离线评测里原有 `results_*` 用例仍使用 `tests_fixtures/` 合成数据；新增的 `holdout_results_*` 题目以本机真实结果库为准，并可用 `--mode live` 做有证据评测。

## 图形界面（Streamlit）

一个单页界面，方便演示导入、对比和 Agent 问答，不需要另外启动 FastAPI（界面直接调用 `csv_importer.py`、`results.py`、`tools.py`，和 API 共用同一套函数）。

**启动方式一：** 双击桌面上的 `ResearchPilot` 快捷方式（指向仓库根目录的 `start_researchpilot.bat`）。窗口里会显示地址，几秒后浏览器自动打开 http://127.0.0.1:8501 。关闭这个黑色窗口即停止服务。

**启动方式二：** 在 PowerShell 中运行：

```powershell
Set-Location "C:\practice code\ResearchPilot"
$env:DB_PATH = "data\results_demo.db"
.\.venv\Scripts\python.exe -m streamlit run ui_app.py --server.port 8501
```

| 页签 | 作用 |
| --- | --- |
| 导入实验 CSV | 填写本机 CSV 路径或上传文件（保存到 `data\uploads\`，已被 Git 忽略），可选任务和条件；显示解析 / 新增 / 跳过重复行数，格式不支持时给出中文原因。上传会丢失文件夹名，Santa Fe 的 `SNR20dB` / `clean` 条件需要手动填写。 |
| I vs IQ 对比 | 选择任务后，Nv、theta_ps、条件、划分的下拉框从数据库里读取；显示对比表、I/IQ 柱状图和结论（准确率越高越好，NMSE 越低越好）。下方“最佳结果”按指标方向排序。 |
| 问 Agent | 输入问题，调用现有的 `run_agent()`，显示回答和可展开的执行轨迹（工具名、参数、状态、耗时、结果摘要）。 |

默认使用演示库 `data\results_demo.db`，不会改动 `research_pilot.db`；侧边栏可以改数据库路径。

“问 Agent” 的真实模式需要在 `.env` 中配置 `DASHSCOPE_API_KEY`，会消耗 Qwen 额度；侧边栏只显示 Key 是否已配置，不显示内容。打开 “离线演示” 后，模型由规则模板代替（标注为 mock），工具调用、数据库查询和 Trace 仍是真实执行的，不消耗额度，回答也不代表 Qwen 的能力。

## Agent 执行轨迹（Trace）

每次 `run_agent()` 都会生成一个 `task_id`，并把这次任务的每个事件以 JSONL 追加写入 `TRACE_LOG_PATH`（默认 `logs/agent_trace.jsonl`，已被 Git 忽略）。

| 字段 | 含义 |
| --- | --- |
| `task_id` / `step` / `timestamp` | 任务唯一标识、任务内递增步号、事件时间 |
| `event_type` | `task_start`、`model_response`、`model_error`、`tool_call`、`tool_result`、`final_answer`、`task_end` |
| `round` / `tool_name` / `arguments` | 第几轮模型请求、工具名、工具参数（已脱敏） |
| `status` / `duration_ms` / `error` | 执行状态（工具为 `ok` / `invalid_arguments` / `unknown_tool` / `error`；任务结束为 `completed` / `failed`）、耗时、错误信息 |
| `result_summary` | 工具结果或回答摘要，超过 `TRACE_MAX_CHARS`（默认 500）会截断 |

- 敏感字段名（`api_key`、`token`、`password`、`authorization` 等）和形如 `sk-...`、`Bearer ...` 的值会替换为 `***REDACTED***`，当前配置的 `DASHSCOPE_API_KEY` 原文也会被替换。
- 写日志失败只记录 warning，不会中断 Agent；`TRACE_ENABLED=false` 可关闭落盘。
- 还原某次任务：`.\.venv\Scripts\python.exe agent_trace.py <task_id>`。
- 工具参数解析失败、工具抛异常时，错误会以 JSON 形式交还给模型继续处理，而不是让整个请求 500；模型请求失败和超过最大轮数会写入 `task_end(status=failed)` 后抛出带 `task_id` 的异常（API 返回 502）。

## 模块与接口

| 模块 | 职责 |
| --- | --- |
| [importer.py](importer.py)、[db.py](db.py) | 读取 MATLAB 标量，合并参数与结果；在 SQLite 中保存实验并按 ID 或参数查询。连接统一由 `get_connection()` 管理（自动提交/回滚/关闭）。 |
| [rag.py](rag.py) | 文本按 200 字符切分、重叠 50 字符，生成向量后按余弦相似度排序；另提供纯 Python 的 BM25 检索和 RRF 混合检索。索引保存在 JSON 中。 |
| [tools.py](tools.py)、[llm_service.py](llm_service.py) | Agent 可调用按 ID 查询、按参数查询、知识检索等工具；知识检索默认走配置中的方法（默认 hybrid，可改为 dense 或 bm25）；回传结果后继续推理，最多请求模型 `AGENT_MAX_ROUNDS`（默认 5）轮。 |
| [csv_importer.py](csv_importer.py)、[results.py](results.py)、[import_results.py](import_results.py) | 识别并解析真实实验 CSV，写入 `experiment_results` 长表；指标方向（准确率越高越好、NMSE 越低越好）、I/IQ 对比与最佳结果查询；命令行导入。 |
| [ui_app.py](ui_app.py)、[ui_helpers.py](ui_helpers.py)、[start_researchpilot.bat](start_researchpilot.bat) | Streamlit 单页界面、界面辅助逻辑（可单测）、Windows 一键启动脚本。 |
| [agent_trace.py](agent_trace.py) | 结构化 JSONL 执行轨迹、脱敏、截断、按 task_id 还原。 |
| [config.py](config.py) | 从环境变量 / `.env` 读取全部配置。 |
| [memory_obs.py](memory_obs.py) | 可选 Mem0 长期记忆薄适配层（默认关闭）：取回相关记忆并在轮次结束后失败安全地写入。与 RAG 知识检索分开。 |
| [api.py](api.py) | 提供实验导入、查询、数值分析和 Agent 问答等接口；请求与响应模型由 Pydantic 定义，含统一异常处理。 |

常用接口：`GET /experiments` 查看实验列表；`GET /experiments/by-params?kf=...&kinj=...` 按参数查询；`GET /experiments/{id}/analysis` 比较同一实验的三种读出准确率；`GET /analysis/best?metric=acc_i|acc_iq|acc_p` 查找最优实验；`POST /agent/ask` 处理自然语言问题；`POST /results/import-csv`、`GET /results`、`GET /results/compare-iq`、`GET /results/best` 处理真实实验 CSV 结果。完整请求和响应定义见 `/docs`。

## 评测与测试

### Agent 评测（[evaluate_agent.py](evaluate_agent.py)）

```powershell
.\.venv\Scripts\python.exe evaluate_agent.py
# 离线 mock，不需要 Key，不消耗额度

.\.venv\Scripts\python.exe evaluate_agent.py --mode live
# 真实 Qwen，必须显式 --mode live 才会花额度；默认只跑 tune+holdout，不跑 unspecified

.\.venv\Scripts\python.exe evaluate_agent.py --mode live --splits holdout --label holdout_only
# 可按分组过滤；--label 写入报告文件名
```

数据集 [data/agent_eval_cases.json](data/agent_eval_cases.json) 现为 30 题。前 24 题在本次扩题时保持不变：原 20 条的分组未改（5 道历史调优题记为 tune，其余 15 道仍为 unspecified，没有被改标成 holdout）；另外已有显式 `split=holdout` 且 `live=true` 的结果查询题（数值来自本机 `data/results_demo.db`）。随后把 holdout 扩到 10 题，冻结记录见 [experiments/holdout_freeze.json](experiments/holdout_freeze.json)，冻结哈希 `171144f91f204ac97b03410529f7971e9e170f3c60b81f22e87911f6a7e842d2`。原 20 条里的 4 道 `results_*` 仍使用 `tests_fixtures/` 合成 CSV 作为 mock 预期。报告旧 20 题基线时只看这 20 题（mock 应为 15/20、0.750），不要把 holdout 混进旧基线。`--mode live` 仍只跑 `live=true` 的题目，并且**默认只跑 tune+holdout**（当前 15 题），不会自动跑 unspecified。每次运行在 `reports/` 下生成 `agent_eval_<mode>_<时间>.json/.md`。

指标定义（E 为预期工具序列，A 为实际调用序列，m = 两者多重集交集大小）：

| 指标 | 定义 |
| --- | --- |
| Task Success Rate | 成功任务数 / 总任务数。成功 = 给出最终回答 ∧ 答案通过关键词检查 ∧ 预期工具全部调用 ∧（要求时）顺序完全一致 ∧（默认）没有多余调用。没有抛异常不等于成功。 |
| Tool Selection Precision | Σm / Σ\|A\|（重复调用和多余调用都会拉低） |
| Tool Selection Recall | Σm / Σ\|E\| |
| Exact Sequence Accuracy | A 与 E 完全相同（含顺序、含都为空）的任务比例 |
| Average Tool Calls / Latency | 平均每个任务的工具调用次数 / 耗时（ms） |
| Tool Execution Success | 状态为 ok 的工具调用 / 全部工具调用（工具执行成功 ≠ 任务成功） |

失败原因分开统计：`model_request_error`、`max_rounds_exceeded`、`missing_tool`、`unnecessary_tool`、`wrong_order`、`wrong_answer`。

**mock 模式说明：** mock 模式执行的是真实的 `run_agent()` Agent Loop，只是把模型换成按剧本返回的假客户端、把数据库和知识库换成固定假数据。其中 5 条剧本故意做错（顺序错误、多余调用、答案错误、模型超时、死循环），用来验证指标能识别这些问题。因此原 20 题的 mock 指标（15/20 成功、task_success_rate=0.750）反映的是评测逻辑和 Agent 工程行为，**不代表 Qwen 的真实能力**；模型能力请用 `--mode live` 评测。报告里的 `metrics['failed']` 只统计 Agent 未完成（`status=failed`）的任务数，与控制台 `[FAIL]`（`success=false`，含答错和工具选错）不是同一指标。

2026-11-07 的在线对照（旧版 7 道题，旧指标）：

| 2026-11-07 本地对照（同一组 7 题） | 调整前 | 调整工具描述与提示词后 |
| --- | ---: | ---: |
| 工具召回率 | 71.4% | 100% |
| 覆盖全部预期工具的题目 | 5/7 | 7/7 |
| 平均模型请求轮数 | 1.86 | 2.14 |

两道知识问答从未检索直接作答，变为先调用知识检索。该对照只衡量这组题的工具选择，不代表回答准确率或未见题表现。

2026-11-27 17:11–17:13（Asia/Shanghai）在本机对 12 道 `live=true` 题跑过一次真实 Qwen（`--mode live`）。结果：task_success_rate 58.3%（7/12）；调优集 3/5，留出集 3/4（n=4，样本很小，不能写成高准确率）；Tool Selection Precision 85.7%，Recall 100%，Exact Sequence Accuracy 83.3%，Tool Execution Success 100%。5 道失败是答错或多调了工具，不是接口中途挂掉。这是已验证的真实模型基线，不是很高的端到端准确率。该次报告已在整理 `reports/` 时去掉（每类只保留最新），数字以本节为准。

2026-12-01（Asia/Shanghai）在生产 Prompt `researchpilot-system-2.1` 上做过一次 Agent live 对照：只跑 tune+holdout（15 题；holdout 10 题，与冻结哈希一致），基线与候选各 3 轮。候选 `candidate_tune_id_and_raw_numbers_v2` 是根据基线 tune 失败摘要人工编写的，主要补了 multi_tool 的工具顺序说明；没有改生产 `tools.py` 里的系统提示词，也没有改金标或 holdout。各轮报告与汇总见 [reports/agent_eval_live_compare_20261201.md](reports/agent_eval_live_compare_20261201.md)。

| 2026-12-01 live（tune+holdout，各 3 轮） | 基线 2.1 均值（min–max） | 候选 v2 均值（min–max） | 差值 |
| --- | ---: | ---: | ---: |
| tune（n=5） | 60.0%（60.0–60.0%） | 73.3%（60.0–80.0%） | +13.3 个百分点 |
| holdout（n=10） | 76.7%（70.0–80.0%） | 76.7%（70.0–80.0%） | 0 |
| 全体 15 题 | 71.1%（66.7–73.3%） | 75.6%（73.3–80.0%） | +4.4 个百分点 |

结论：**未观察到显著提升**（判定看 holdout：均值差值 0，没有超过 3 轮波动）。tune 从 60% 升到 73.3% 只说明对照集本身，**不能当推广证据**。候选未采用，生产 Prompt 仍是 `researchpilot-system-2.1`。六轮合计 token 用量约 498830，cost 为 unknown（未估算，不折算人民币）。该次跑次没有 TLS/鉴权失败。



### RAG 检索评测（[evaluate_rag.py](evaluate_rag.py)）

检索指标与 Agent 端到端任务成功率分开报告。

```powershell
.\.venv\Scripts\python.exe evaluate_rag.py                      # 离线：BM25；已有查询向量缓存时同时跑 Dense 和 Hybrid
.\.venv\Scripts\python.exe evaluate_rag.py --embed              # 调用 Embedding API 生成并缓存查询向量
.\.venv\Scripts\python.exe evaluate_rag.py --embed --rerank     # 本次跑法临时对照 Hybrid+Reranker（不改 .env 里的 RAG_RERANK_ENABLED）
.\.venv\Scripts\python.exe evaluate_rag.py --rerank-demo        # 一次真实 qwen3-rerank 演示，不是质量结论
```

测试集 [data/rag_eval_cases.json](data/rag_eval_cases.json) 用**证据片段**标注（原文短语），检索块包含该片段即视为相关。现为 30 题：`split=existing` 12 题是 2026-11-10 / 2026-11-21 已经用过的题目（只补了分组标签，题目和证据未改）；`split=holdout` 8 题是此前新增的独立留出题，金标未改，不是把 Agent 旧题改标过来的；`split=dev` 10 题是 2026-12-01 在开发集新增的更难题，证据短语取自当前 `chunk_index`，**不是 holdout**。测试会检查每条证据都能在当前索引中找到。

指标：Hit@K、Recall@K、FullCoverage@K、MRR@K，定义与原先相同。本套件**不算 nDCG**。Hybrid 使用 RRF：`score(d) = Σ 1 / (60 + rank_r(d))`，融合 Dense 与 BM25 各自的前 20 名。Hybrid+Reranker 在 Hybrid 候选上调用百炼 `qwen3-rerank`；瞬时失败会重试并退避，耗尽后按 `RAG_RERANK_ON_ERROR=fallback` 回退到未重排结果。默认配置里 Reranker 仍是关闭的（`RAG_RERANK_ENABLED=false`）。

2026-12-01 19:53（Asia/Shanghai）在本机做了一次完整真实对照（`--embed --rerank`，报告 [reports/rag_eval_20261201_195309.md](reports/rag_eval_20261201_195309.md)）：Embedding 与 Rerank 都走百炼 API。全部 n=30（existing 12 + dev 10 + holdout 8）。`hybrid_rerank` 30/30 一次成功、无降级、重试次数合计 0、尝试次数合计 30，rerank usage_tokens 合计 76566，cost 为 unknown，约 161 秒。这是完整跑次，不是降级跑次。默认 `RAG_RERANK_ENABLED` 仍为 false，本次只按命令行临时开启对照。

**全部 30 题 overall 不能直接和 2026-11-27 的 20 题比成方法提升**（开发集新加了 10 题）。与旧报告对照时，只应看 existing 12 与 holdout 8（这两组题目和金标未改）；这两组上 dense / bm25 / hybrid 与 2026-11-27 报告一致。旧 holdout 的 `hybrid_rerank` 有 4/8 因 TLS 降级，不能把旧降级跑次当成已验证检索质量，也不能把这次差额简单写成方法变强。

全部 30 题（2026-12-01，完整 rerank）：

| 方法 | K | Hit | Recall | FullCoverage | MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| dense | 1 | 0.767 | 0.689 | 0.633 | 0.767 |
| dense | 5 | 0.967 | 0.928 | 0.900 | 0.851 |
| bm25 | 1 | 0.800 | 0.739 | 0.667 | 0.800 |
| bm25 | 5 | 1.000 | 1.000 | 1.000 | 0.892 |
| hybrid | 1 | 0.833 | 0.706 | 0.600 | 0.833 |
| hybrid | 5 | 1.000 | 1.000 | 1.000 | 0.900 |
| hybrid_rerank | 1 | 0.967 | 0.878 | 0.800 | 0.967 |
| hybrid_rerank | 5 | 1.000 | 1.000 | 1.000 | 0.983 |

existing（n=12）@5：dense Hit 0.917 / Recall 0.875；bm25、hybrid、hybrid_rerank 均为 Hit 1.000 / Recall 1.000。dev（n=10）@5：dense Hit 1.000 / Recall 0.933；bm25 / hybrid / hybrid_rerank 均为 Hit 1.000 / Recall 1.000。holdout（n=8）@5：四种方法 Hit、Recall、FullCoverage 均为 1.000；holdout `hybrid_rerank` 的 Recall@1 为 0.938、FullCoverage@1 为 0.875。n=8 或 n=10 的分组不能单独写成很强的方法结论。

作为历史对照：2026-11-27 20:47（Asia/Shanghai）也曾跑过 `--embed --rerank`，当时全部 n=20（existing 12 + holdout 8）。`hybrid_rerank` 20 题里有 14 题真正完成重排（usage_tokens 合计 34242，cost 为 unknown），6 题因 TLS/连接错误降级为未重排的 Hybrid 顺序（existing 2 题、holdout 4 题）。该次全部 20 题数字为：dense@5 Hit 0.950 / Recall 0.925；bm25@5 与 hybrid@5 均为 1.000；hybrid_rerank@1 Hit 0.950 / Recall 0.842 / FullCoverage 0.750，@5 为 1.000。旧 holdout 上降级后的 hybrid_rerank Recall@1 为 0.792、FullCoverage@1 为 0.625，与这次干净跑次的 0.938 / 0.875 之差包含「完整 rerank 对降级跑次」，不能只写成方法变强。该次报告已在整理 `reports/` 时去掉，数字以本节为准。

一次真实 `qwen3-rerank` 演示（问题：Ridge Regression 的正则化参数 lambda 如何选择？）2026-11-27 第一次（20:46）因 `ConnectError: SSL UNEXPECTED_EOF_WHILE_READING` 降级，顺序未变，cost=unknown。第二次（20:48，使用已缓存查询向量）重排成功：Hybrid 顺序 `[22, 2, 23, 21, 8]`，重排后 `[22, 23, 24, 2, 5]`，rerank_ms≈8992，usage_tokens=2233，cost=unknown，报告 [reports/rag_rerank_demo_20261127_204857.md](reports/rag_rerank_demo_20261127_204857.md)。这只说明官方接口可以调通并改变顺序，不能写成质量提升。

### 自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖 API、SQLite、Trace、Agent Loop、Agent 评测指标、RAG 可靠性与检索评测、检索对照/留出集分组、Langfuse 检索字段（离线假客户端），以及可选 Mem0 长期记忆（离线假客户端，默认关闭与 fail-open）。`conftest.py` 会在测试期间移除 `DASHSCOPE_API_KEY`、把数据库和 Trace 指向临时目录，保证测试不会调用真实模型、不会改动本地数据库。[GitHub Actions](.github/workflows/ci.yml) 在 push 和 pull request 时运行测试、mock Agent 评测和 BM25 检索评测，并上传评测报告。

2026-12-01（Asia/Shanghai）本机仓库 venv 下 pytest -q 为 203 passed、1 skipped（含本次新增的 live 分组过滤、优化实验与 RAG 重试/对照测试）。测试过程不调用真实模型。

### 第一阶段：可观测性与评测升级（Langfuse 可选）

本地 JSONL Trace（`task_id`、模型/工具耗时与错误）仍然默认写入 `TRACE_LOG_PATH`，不会因为接入 Langfuse 被删除。

Langfuse 是可选能力，默认关闭。没有配置 `LANGFUSE_ENABLED=true` 以及公钥/私钥，或未安装 `langfuse` 包时，Agent 主流程不变。监控故障也被隔离，不会让问答失败。默认只上报 `task_id`、调用层级、耗时、状态和可用 Token，不上报问题原文、工具参数、工具返回或最终回答；如需上传正文，必须显式设置 `LANGFUSE_UPLOAD_PAYLOADS=true`。真实上报联调需要安装可选依赖并配置密钥，离线测试不会连接 Langfuse 服务。适配层已按官方 Python SDK v5 接口编写，并在隔离环境用 langfuse==5.2.0 做了无外网、内存 exporter 的构造与嵌套验证；这不等于已经完成云端项目联调。知识检索现在会把检索方法、retrieve/rerank/total 耗时、是否启用或实际执行 rerank、是否降级（只保留异常类型）、候选/返回条数、usage_tokens 和 cost 写入 observation metadata；默认仍不上报问题原文、知识块正文或工具返回。这些字段已用假客户端做离线测试覆盖。尚未在 Langfuse 云端项目里核对这些新字段，所以不能写成已经完成云端验证。

模型响应中的 Token 用量按轮次采集。某一轮或某个字段缺失时，合计为 `null`，并用 `usage_complete=false` 标明不完整，不会把局部数字当成完整用量。成本无法核实时记为 `null`，不估算。

`POST /agent/ask` 现在会在响应里附带可选的 `task_id`，便于对照 Trace；其他接口路径保持不变。

Agent 评测报告增加 `run_config`：记录 git 提交与工作区是否有未提交改动、实际使用的 Prompt / 工具定义 / 用例哈希、模型与轮数、以及调优集 / 留出集分组。2026-11-07 用于调整提示词和工具描述的题目只会记为调优集，不会被改写成留出集。答案检查仍保留原来的关键词规则；若用例提供 `expected_facts`，会额外按数值或工具返回做证据核对。标记为待人工检查的题目不能算成功。

对比不同 Prompt 或工具描述版本时，候选内容会真实传入 `run_agent`，而不是只比较哈希：

```powershell
.\.venv\Scripts\python.exe evaluate_agent.py --mode mock --variant-prompt-file candidate_prompt.txt
```

mock 对比只验证评测和版本对比流程，不代表 Qwen 的真实能力。真实模型评测或对比必须显式加上 `--mode live`。

### 可控优化实验（借鉴 Harness² 的审核门闩，不是自进化 Agent）

[optimize_experiment.py](optimize_experiment.py) 把一次 Prompt 或工具描述改动做成可对照的实验：先根据失败案例**人工编写**候选，再在固定测试集上分别跑原版本和候选，比较成功率、错误、延迟和可核实成本，并留下可回退的版本记录。它借鉴的是 Harness²「提出修改 → 验证 → 人工审核后采用」的思路，**不是**把完整 [Harness²](https://github.com/google-research/harness2) 搬进仓库，也**不是自进化**：不会让程序自动改生产代码、自动采用新配置，或改写评测标准答案。默认仍是 mock，不花 Qwen 额度；要跑真实模型必须显式传入 `--mode live`。

```powershell
.\.venv\Scripts\python.exe optimize_experiment.py compare
.\.venv\Scripts\python.exe optimize_experiment.py compare --baseline experiments/configs/baseline_researchpilot-system-2.1.json --candidate experiments/configs/candidate_quote_tool_numbers_v1.json
```

默认 `--mode mock`，不调用百炼、不消耗额度。第一版会拒绝 `--mode live`；真实 Qwen 对照需要另行明确授权。mock 对照里的成功率只反映同一套脚本化评测在两个配置下的流程结果，**不能写成 Qwen 准确率，也不能写成质量提升**。两边若使用同一批 mock 剧本，成功率通常相同，这是预期现象，不代表候选已经更好。

调优集（tune）与留出集（holdout）必须分开报告。候选若依据失败案例，只针对调优集失败原因来写；holdout 只用于报告，不根据 holdout 差去改候选或改标准答案。当前示例候选 `candidate_quote_tool_numbers_v1` 依据的是 2026-11-27 live 基线中调优集的失败摘要（见 [experiments/failure_summaries/live_20261127_tune.md](experiments/failure_summaries/live_20261127_tune.md)）：照抄工具返回的原始数字，并在比较结果时写出差值。它没有针对留出集失败题来写。

采用新配置是独立命令，必须提供审核人、对照报告路径和理由：

```powershell
.\.venv\Scripts\python.exe optimize_experiment.py adopt --candidate experiments/configs/candidate_quote_tool_numbers_v1.json --reviewer 你的名字 --report reports/optimize_experiment_mock_<时间>.md --rationale "审核意见"
```

第一版即使审核记录完整，也**不会**把候选写进 `tools.py` 的默认 `SYSTEM_PROMPT`（当前生产版本仍是 `researchpilot-system-2.1`）。`--apply-production` 同样会被拒绝，只会留下审核记录。版本快照在 `experiments/versions/`，可用于查看和作为后续对照的可回退记录，但不能绕过审核门闩去改生产提示词。

2026-12-01 17:27（Asia/Shanghai）在本机用 mock 跑过一次 baseline（`researchpilot-system-2.1`）对 `candidate_quote_tool_numbers_v1` 的对照，报告见 [reports/optimize_experiment_mock_20261201_172754.md](reports/optimize_experiment_mock_20261201_172754.md)。全体均为 16/24（66.7%）：调优集 5/5，留出集 1/4，未分组 10/15。成本均为 unknown（未估算）。两边成功率相同是预期现象（同一套 mock 剧本），**不能写成质量提升，也不能写成 Qwen 准确率**。该候选未采用。

同日随后做了上面记录的 Agent live 对照（候选 v2，只跑 tune+holdout）。holdout 均值差值 0，结论「未观察到显著提升」，候选仍未采用。当前生产 Prompt 仍是 `researchpilot-system-2.1`。


### 可选长期记忆（Mem0）

Mem0 是 Agent 的长期记忆层：从对话里抽出值得记住的事实，存到本地，下次相关问题再取回来塞进上下文。它**不是**把提示词「记得更牢」的强度旋钮，也**不是**用户科研里的 Memory Capacity。`MEM0_SEARCH_TOP_K` / `MEM0_SEARCH_THRESHOLD` 只控制取回多少条旧记忆，不是它的定义。记忆层与 RAG 知识检索是两条路：RAG 查知识库原文，Mem0 存跨轮对话事实。

本仓库通过官方 `mem0ai` OSS SDK（`mem0.Memory`）接入，不做一套自写检索再贴 Mem0 名字，也默认不使用 `MemoryClient`（Mem0 Cloud）。SDK 默认会走 OpenAI；适配层把 LLM 和 Embedder 显式配到百炼 DashScope 兼容模式（`openai` provider + `openai_base_url=https://dashscope.aliyuncs.com/compatible-mode/v1` + 已有 `DASHSCOPE_API_KEY`），不强制 OpenAI Key，不强制注册 Mem0 Cloud。向量库使用本地 Qdrant on-disk（`MEM0_PATH`，默认 `./data/mem0`，已写入 `.gitignore`），不另起 Docker/WSL 向量库服务。`mem0ai` 会默认向 PostHog 发匿名遥测；适配层在未设置 `MEM0_TELEMETRY` 时会在 import 之前把它设为 `false`。

默认关闭（`MEM0_ENABLED=false`）。未安装 `mem0ai`、未开开关、无密钥或记忆读写失败时，Agent 主流程仍可运行（fail-open）。轮次结束后可选写入（`MEM0_WRITE_ENABLED`，开启记忆时默认 true），只提交用户问题与最终回答，不提交工具返回的实验数据或知识库全文，并做密钥脱敏和长度截断。抽取说明会要求不要保存科研全文、实验明细和密钥。

启用前先安装可选依赖，再在 `.env` 里打开开关（不要把默认改成开启）：

```powershell
.\.venv\Scripts\python.exe -m pip install mem0ai
# 然后在 .env 中设置 MEM0_ENABLED=true
```

本机 venv 为了一次真实演示安装过 `mem0ai==2.2.1`；它仍是可选依赖，未写入必装的 `requirements.txt`。安装后若出现 spaCy / fastembed 提示，只表示 Mem0 的可选 NLP 与 BM25 关键字检索未装，不是接入失败。

离线验证（不花 Embedding / Qwen / Mem0 额度）：假客户端测试覆盖默认关闭完全无效、开启时能取回并写入、写入/检索失败不打断 Agent。2026-11-27（Asia/Shanghai）本机 `pytest -q` 为 182 passed、1 skipped，其中包含这些用例；既有 RAG / 引用 / Langfuse / Agent 评测测试仍然通过。未改旧 Agent 20 题或 live 12 题的判分标准。

2026-11-27 21:19（Asia/Shanghai）做过一次小范围真实演示（`python memory_obs.py --live-demo`，明确标成 live）。当时 `MEM0_ENABLED` 仍为 false，演示单独走官方 Memory，没有改 `.env`。使用已有百炼 Key：LLM `qwen-plus`，Embedder `text-embedding-v4`（dims=1024），`infer=True`，本地路径 `data/mem0/live_demo/20261127_211926`。先写入一条「演示报告默认对比参数用 Nv=50」的偏好，再用「演示报告默认用多大的 Nv？」取回 1 条记忆（“User prefers to use Nv=50 as the default contrast parameter in demonstration reports”）。add_ms≈9818，search_ms≈947，cost=unknown。报告：`reports/mem0_demo_20261127_211926.md`。这只说明官方接口可以在本机写入并取回，不能写成记忆质量或回答准确率提升。

### Docker（2026-12-01 已在本机验证 `/health` 与 8501）

日常本机演示仍可用上面的 `start_researchpilot.bat`，不必先开 Docker。

若要用容器启动，先把 `.env.example` 复制为 `.env`。没有 Key 也能先打开界面和接口文档；只有 Agent 问答、AI 分析和 Embedding 检索需要填写 `DASHSCOPE_API_KEY`。切勿把 `.env` 打进镜像或提交到 Git。镜像不会写入密钥。

在仓库根目录执行：

```powershell
docker compose -f compose.yaml up --build -d
```

启动后检查：

- 健康检查：http://127.0.0.1:8000/health（预期 HTTP 200，`{"status":"ok"}`）
- 图形界面：http://127.0.0.1:8501
- API / Swagger：http://127.0.0.1:8000/docs

2026-12-01（Asia/Shanghai）已在本机用 `compose.yaml` 构建并启动：`GET http://127.0.0.1:8000/health` 返回 200 `{"status":"ok"}`，`http://127.0.0.1:8501/` 可打开 Streamlit 页面（`/_stcore/health` 返回 200 `ok`）。这只说明当时映射端口可用，不是更早未验证状态的补写。容器内默认开关仍为 `RAG_RERANK_ENABLED=false`、`MEM0_ENABLED=false`、`LANGFUSE_UPLOAD_PAYLOADS=false`。

两个服务共用同一份镜像、不同启动命令。界面默认读写 `data/results_demo.db`（演示结果库），API 使用 `runtime/research_pilot.db`。这两个库用途不同，不要改成同一个路径。数据通过挂载目录留在本机：`data/`（结果库和上传文件）、`runtime/`（API 数据库和 Trace 日志）。关掉容器后这些文件还在。

只启动 API 也可以：

```powershell
docker build -t researchpilot .
docker run --rm -p 8000:8000 --env-file .env -v ${PWD}/runtime:/app/runtime researchpilot
```

停止：执行 `docker compose -f compose.yaml down`。前台启动时也可在该终端按 `Ctrl+C`。

已知限制：本机 Docker Desktop 的 AutoStart 为 false，Quit Desktop 会停止容器（Compose 的 RestartPolicy 为 no）。重新打开 Docker Desktop 后需要再执行一次 `docker compose -f compose.yaml up -d`。

## 当前范围

这是一个面向本地科研场景的原型。知识索引使用 JSON 和内存相似度计算，适合小规模语料；项目尚未提供鉴权或面向公网的部署配置。Agent 的 mock 评测验证的是工程行为，不能当成 Qwen 准确率。真实模型方面：2026-11-27 的 live 12 题成功率为 58.3%（不是高准确率）；2026-12-01 在 tune+holdout（15 题）上对生产 Prompt `researchpilot-system-2.1` 与人工候选 v2 各跑 3 轮，holdout 均值都是 76.7%、差值 0，结论「未观察到显著提升」，候选未采用。答案检查目前仍以关键词和 expected_facts 规则判定任务是否成功；知识库引用的 validity / support 是单独统计的指标，不计入任务成功率。最新完整 RAG 对照是 2026-12-01 的 30 题跑次（30/30 rerank 一次成功、无降级），口径是 Hit/Recall/FullCoverage/MRR，不算 nDCG；全部 30 题 overall 不能直接和 2026-11-27 的 20 题比成方法提升。Reranker、Mem0 默认关闭，`LANGFUSE_UPLOAD_PAYLOADS` 默认 false。Mem0 的一次真实演示只验证了可以写入并取回，不把未验证的记忆提升写成成果。可选的可控优化实验（`optimize_experiment.py`）只做受控对照：人工编写候选、在固定集上比较、审核通过前不采用，**不是自进化**；默认 mock，live 必须显式 `--mode live`；mock 对照不是质量提升，也不会自动把候选写成默认系统提示词。生产 Prompt 仍是 `researchpilot-system-2.1`。
