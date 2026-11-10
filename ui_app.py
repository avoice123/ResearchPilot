"""ResearchPilot 单页图形界面（Streamlit）。

启动：双击 start_researchpilot.bat，或
    .\\.venv\\Scripts\\python.exe -m streamlit run ui_app.py --server.port 8501

界面直接调用 Python 模块（csv_importer / results / tools），不需要另外启动 FastAPI。
"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from agent_trace import TraceLogger
from csv_importer import UnsupportedCSVError, import_results_csv
from results import best_results, create_results_table
from tools import DEFAULT_TOOL_FUNCTIONS, AgentError, make_result_tools, run_agent
from ui_helpers import (METRIC_LABELS, SPLIT_LABELS, OfflineDemoClient, api_key_configured,
                        chart_data, comparison_table, default_db_path, filter_options, improvement_text,
                        run_compare, save_upload, trace_rows, validate_csv_path)

st.set_page_config(page_title="ResearchPilot", page_icon="🔬", layout="wide")

# ---------------------------------------------------------------- 侧边栏
with st.sidebar:
    st.header("ResearchPilot")
    db_path = st.text_input("结果数据库", value=default_db_path(),
                            help="默认是演示库 data\\results_demo.db，不会改动 research_pilot.db")
    try:
        create_results_table(db_path)  # 建表（已存在则跳过）
        db_ok = True
    except Exception as exc:  # noqa: BLE001
        st.error(f"无法打开数据库：{exc}")
        db_ok = False
    if api_key_configured():
        st.success("DASHSCOPE_API_KEY：已配置")
    else:
        st.warning("DASHSCOPE_API_KEY：未配置（问 Agent 只能用离线演示）")
    st.caption("界面不会显示 Key 的内容。")

st.title("ResearchPilot 实验结果助手")
tab_import, tab_compare, tab_agent = st.tabs(["导入实验 CSV", "I vs IQ 对比", "问 Agent"])

# ---------------------------------------------------------------- 1. 导入
with tab_import:
    st.subheader("导入实验 CSV")
    st.write("支持 MNIST 固定延时汇总、Santa Fe 量化/噪声/读出汇总。ACF、per_mask 等原始文件会被拒绝并说明原因。")
    source = st.radio("来源", ["本机路径", "上传文件"], horizontal=True)
    csv_path = st.text_input("CSV 路径", placeholder=r"C:\...\summary.csv") if source == "本机路径" else None
    uploaded = st.file_uploader("选择 CSV", type=["csv"]) if source == "上传文件" else None
    if source == "上传文件":
        st.caption("提示：上传后文件夹名丢失，Santa Fe 的噪声条件（SNR20dB / clean）请在下面手动填写。")
    c1, c2 = st.columns(2)
    task_opt = c1.selectbox("任务（可选）", ["自动识别", "mnist", "santafe"])
    cond_opt = c2.text_input("条件（可选）", placeholder="例如 SNR20dB 或 clean")
    if st.button("导入", type="primary", disabled=not db_ok):
        try:
            if source == "本机路径":
                path = validate_csv_path(csv_path or "")
            else:
                if uploaded is None:
                    raise ValueError("请先选择要上传的 CSV 文件")
                path = save_upload(uploaded.name, uploaded.getvalue())
            summary = import_results_csv(str(path), task=None if task_opt == "自动识别" else task_opt,
                                         condition=cond_opt.strip() or None, db_path=db_path)
        except (ValueError, UnsupportedCSVError) as exc:
            st.error(f"导入失败：{exc}")
        except Exception as exc:  # noqa: BLE001
            st.error(f"导入失败（{type(exc).__name__}）：{exc}")
        else:
            st.success(f"导入完成：解析 {summary['parsed']} 行，新增 {summary['inserted']} 行，"
                       f"跳过重复 {summary['skipped_duplicates']} 行")
            st.json({"格式": summary["format"], "任务": summary["task"], "条件": summary["conditions"],
                     "文件": summary["file"]})

# ---------------------------------------------------------------- 2. 对比
with tab_compare:
    st.subheader("I vs IQ 对比")
    task = st.selectbox("任务", ["mnist", "santafe"], key="cmp_task")
    opts = filter_options(task, db_path) if db_ok else {"nv": []}
    if not opts["nv"]:
        st.info("这个任务还没有数据，请先在“导入实验 CSV”中导入。")
    else:
        c1, c2, c3, c4 = st.columns(4)
        nv = c1.selectbox("Nv", opts["nv"], index=opts["nv"].index(50) if 50 in opts["nv"] else 0, key="cmp_nv")
        thetas = filter_options(task, db_path, nv=nv)["theta_ps"]
        theta = c2.selectbox("theta_ps", thetas, format_func=lambda v: f"{v:g}", key="cmp_theta")
        sub = filter_options(task, db_path, nv=nv, theta_ps=theta)
        cond_default = sub["condition"].index("masked") if "masked" in sub["condition"] else 0
        condition = c3.selectbox("条件", sub["condition"], index=cond_default,
                                 format_func=lambda v: v or "（无）", key="cmp_cond")
        split = c4.selectbox("划分", sub["split"], format_func=lambda v: SPLIT_LABELS.get(v, v), key="cmp_split")
        comps = run_compare(task, nv, theta, condition, split, db_path)
        if not comps:
            st.warning("这组参数下没有同时具备 I 和 IQ 的结果。")
        else:
            for comp in comps:
                st.markdown(f"**{improvement_text(comp)}**")
            st.dataframe(pd.DataFrame(comparison_table(comps)), hide_index=True, width="stretch")
            cols = st.columns(len(comps))
            for col, comp in zip(cols, comps):
                col.caption(METRIC_LABELS.get(comp["metric"], comp["metric"]))
                col.bar_chart(pd.DataFrame({"值": [comp["I"], comp["IQ"]]}, index=["I", "IQ"]))

    st.divider()
    st.subheader("最佳结果")
    b1, b2, b3, b4 = st.columns(4)
    btask = b1.selectbox("任务", ["mnist", "santafe"], key="best_task")
    metric_choices = ["accuracy_pct"] if btask == "mnist" else ["nmse", "nmse_expanded"]
    bmetric = b2.selectbox("指标", metric_choices, format_func=lambda m: METRIC_LABELS[m], key="best_metric")
    breadout = b3.selectbox("读出", ["全部", "I", "IQ"], key="best_readout")
    bsplit = b4.selectbox("划分", [None] if btask == "mnist" else ["test", "val"],
                          format_func=lambda v: SPLIT_LABELS.get(v, v), key="best_split")
    bcond = st.text_input("条件包含（可选，例如 SNR20dB;bits=8）", key="best_cond")
    top_k = st.slider("显示前几名", 1, 20, 5, key="best_k")
    if db_ok:
        best = best_results(btask, bmetric, readout=None if breadout == "全部" else breadout,
                            condition=bcond.strip() or None, split=bsplit, top_k=top_k, db_path=db_path)
        if best:
            st.caption("准确率按从高到低排序，NMSE 按从低到高排序。")
            st.dataframe(pd.DataFrame([{k: r[k] for k in ("nv", "theta_ps", "condition", "readout", "split",
                                                         "mean", "std", "n_seeds")} for r in best]),
                         hide_index=True, width="stretch")
        else:
            st.info("没有符合条件的结果。")

# ---------------------------------------------------------------- 3. 问 Agent
with tab_agent:
    st.subheader("问 Agent")
    offline = st.toggle("离线演示（mock 模型，不消耗额度）", value=not api_key_configured())
    if offline:
        st.info("离线演示：模型由规则模板代替，只会调用结果查询工具；工具调用、数据库查询和 Trace 是真实执行的。"
                "回答不代表 Qwen 的能力。")
    elif not api_key_configured():
        st.warning("未配置 DASHSCOPE_API_KEY：请在仓库根目录的 .env 中填写后重启，或打开“离线演示”。")
    question = st.text_input("问题", value="Nv=50 时 IQ 比 I 好多少？", key="agent_q")
    examples = "示例：santafe 20dB 下 8bit IQ test NMSE 是多少？ / 哪组 MNIST 参数最好？"
    st.caption(examples)
    can_ask = db_ok and (offline or api_key_configured())
    if st.button("提问", type="primary", disabled=not can_ask, key="agent_ask"):
        tools = {**DEFAULT_TOOL_FUNCTIONS, **make_result_tools(db_path)}
        tracer = TraceLogger()
        result, error = None, None
        with st.spinner("Agent 思考中…"):
            try:
                result = run_agent(question, client=OfflineDemoClient() if offline else None,
                                   tool_functions=tools, trace_logger=tracer)
            except AgentError as exc:
                error = f"{type(exc).__name__}：{exc}"
            except Exception as exc:  # noqa: BLE001
                error = f"请求失败（{type(exc).__name__}）：{exc}"
        st.session_state["agent_result"] = {"result": result, "error": error, "events": tracer.events,
                                            "task_id": tracer.task_id, "offline": offline}
    data = st.session_state.get("agent_result")
    if data:
        if data["error"]:
            st.error(data["error"])
        else:
            st.markdown("**回答**" + ("（离线演示 mock）" if data["offline"] else ""))
            st.write(data["result"]["answer"])
        rows = trace_rows(data["events"])
        with st.expander(f"执行轨迹 task_id={data['task_id']}（{len(rows)} 次工具调用）"):
            for i, row in enumerate(rows, 1):
                st.markdown(f"**{i}. {row['工具']}** — 状态 `{row['状态']}`，耗时 {row['耗时 ms']} ms")
                st.json({"参数": row["参数"], "结果摘要": row["结果摘要"], **({"错误": row["错误"]} if "错误" in row else {})})
            st.caption("完整事件已写入 Trace JSONL，可用 python agent_trace.py <task_id> 查看。")
