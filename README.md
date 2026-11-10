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
- **其他配置：** 见 [.env.example](.env.example)，包括数据库路径、知识索引路径、Agent 最大轮数、Trace 日志路径、导入目录白名单等。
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

配置真实 `DASHSCOPE_API_KEY` 后，`POST /agent/ask` 可以回答“Nv=50 时 IQ 比 I 好多少”“santafe 20dB 下 8bit IQ test NMSE 是多少”“哪组 MNIST 参数最好”等问题：Agent 新增了 `query_experiment_results`、`compare_iq_readout`、`find_best_results` 三个工具（离线评测见 `data/agent_eval_cases.json` 中 `results_*` 用例；真实模型下的表现尚未评测）。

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
| [tools.py](tools.py)、[llm_service.py](llm_service.py) | Agent 可调用按 ID 查询、按参数查询、知识检索三个工具；回传结果后继续推理，最多请求模型 `AGENT_MAX_ROUNDS`（默认 5）轮。 |
| [csv_importer.py](csv_importer.py)、[results.py](results.py)、[import_results.py](import_results.py) | 识别并解析真实实验 CSV，写入 `experiment_results` 长表；指标方向（准确率越高越好、NMSE 越低越好）、I/IQ 对比与最佳结果查询；命令行导入。 |
| [ui_app.py](ui_app.py)、[ui_helpers.py](ui_helpers.py)、[start_researchpilot.bat](start_researchpilot.bat) | Streamlit 单页界面、界面辅助逻辑（可单测）、Windows 一键启动脚本。 |
| [agent_trace.py](agent_trace.py) | 结构化 JSONL 执行轨迹、脱敏、截断、按 task_id 还原。 |
| [config.py](config.py) | 从环境变量 / `.env` 读取全部配置。 |
| [api.py](api.py) | 提供实验导入、查询、数值分析和 Agent 问答等接口；请求与响应模型由 Pydantic 定义，含统一异常处理。 |

常用接口：`GET /experiments` 查看实验列表；`GET /experiments/by-params?kf=...&kinj=...` 按参数查询；`GET /experiments/{id}/analysis` 比较同一实验的三种读出准确率；`GET /analysis/best?metric=acc_i|acc_iq|acc_p` 查找最优实验；`POST /agent/ask` 处理自然语言问题；`POST /results/import-csv`、`GET /results`、`GET /results/compare-iq`、`GET /results/best` 处理真实实验 CSV 结果。完整请求和响应定义见 `/docs`。

## 评测与测试

### Agent 评测（[evaluate_agent.py](evaluate_agent.py)）

```powershell
.\.venv\Scripts\python.exe evaluate_agent.py              # 离线 mock，不需要 Key，不消耗额度
.\.venv\Scripts\python.exe evaluate_agent.py --mode live  # 真实 Qwen，会消耗额度
```

数据集 [data/agent_eval_cases.json](data/agent_eval_cases.json) 共 20 条，覆盖单工具、多工具、不需要工具、调用顺序、不存在的实验 ID、错误参数、工具异常、无法回答、多余调用、多轮追问、模型请求失败、超过最大轮数，以及 4 条真实实验结果查询（使用 `tests_fixtures/` 里的合成 CSV 建的临时库）。每次运行在 `reports/` 下生成 `agent_eval_<mode>_<时间>.json/.md`，包含各项指标和失败案例。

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

**mock 模式说明：** mock 模式执行的是真实的 `run_agent()` Agent Loop，只是把模型换成按剧本返回的假客户端、把数据库和知识库换成固定假数据。其中 5 条剧本故意做错（顺序错误、多余调用、答案错误、模型超时、死循环），用来验证指标能识别这些问题。因此 mock 指标（当前 15/20 成功）反映的是评测逻辑和 Agent 工程行为，**不代表 Qwen 的真实能力**；模型能力请用 `--mode live` 评测。

2026-11-07 的在线对照（旧版 7 道题，旧指标）：

| 2026-11-07 本地对照（同一组 7 题） | 调整前 | 调整工具描述与提示词后 |
| --- | ---: | ---: |
| 工具召回率 | 71.4% | 100% |
| 覆盖全部预期工具的题目 | 5/7 | 7/7 |
| 平均模型请求轮数 | 1.86 | 2.14 |

两道知识问答从未检索直接作答，变为先调用知识检索。该对照只衡量这组题的工具选择，不代表回答准确率或未见题表现。

### RAG 检索评测（[evaluate_rag.py](evaluate_rag.py)）

```powershell
.\.venv\Scripts\python.exe evaluate_rag.py          # 离线：BM25；已有查询向量缓存时同时跑 Dense 和 Hybrid
.\.venv\Scripts\python.exe evaluate_rag.py --embed  # 调用 Embedding API 生成 12 个查询向量并缓存，之后可离线复跑
```

测试集 [data/rag_eval_cases.json](data/rag_eval_cases.json) 共 12 题，不再标注易变的 chunk 序号，而是标注答案依据的**证据片段**（原文短语）：检索结果块包含证据片段即为相关。重新切分或重建索引后，标注依然有效；测试会检查每个证据片段都能在当前索引中找到。

指标：Hit@K（Top-K 至少命中一个相关块）、Recall@K（被 Top-K 覆盖的证据片段比例）、FullCoverage@K（证据全部覆盖）、MRR@K（第一个相关块名次的倒数，K 内未命中记 0）。Hybrid 使用 RRF：`score(d) = Σ 1 / (60 + rank_r(d))`，融合 Dense 与 BM25 各自的前 20 名。

### 自动化测试

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

测试覆盖 API、SQLite、Trace、Agent Loop、Agent 评测指标、RAG 可靠性与检索评测。`conftest.py` 会在测试期间移除 `DASHSCOPE_API_KEY`、把数据库和 Trace 指向临时目录，保证测试不会调用真实模型、不会改动本地数据库。[GitHub Actions](.github/workflows/ci.yml) 在 push 和 pull request 时运行测试、mock Agent 评测和 BM25 检索评测，并上传评测报告。

### Docker（未在本地验证）

```powershell
docker build -t researchpilot .
docker run --rm -p 8000:8000 --env-file .env researchpilot
```

镜像内数据库与 Trace 写在 `/app/runtime/`，如需持久化可挂载卷：`-v ${PWD}/runtime:/app/runtime`。

## 当前范围

这是一个面向本地科研场景的原型。知识索引使用 JSON 和内存相似度计算，适合小规模语料；项目尚未提供鉴权或面向公网的部署配置。Agent 的 mock 评测验证的是工程行为，真实模型表现需要 live 评测；答案检查目前是关键词规则，尚未做基于证据的答案核对。
