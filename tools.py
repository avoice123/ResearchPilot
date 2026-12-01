import json
import logging
import time
from functools import lru_cache
from typing import Any, Callable

from agent_trace import (
    FINAL_ANSWER, MODEL_ERROR, MODEL_RESPONSE, TASK_END, TASK_START,
    TOOL_CALL, TOOL_RESULT, TraceLogger,
)
from agent_usage import aggregate_usages, extract_usage
from config import get_settings
from langfuse_obs import LangfuseObserver, get_observer, search_fields_for_langfuse
from memory_obs import format_recalled_memories, get_memory_store
from db import find_experiment_by_id, find_experiment_by_params
from llm_service import get_client
from citations import extract_retrieved_hits
from rag import format_knowledge_hits, load_chunk_index, search_by_method
from rerank import apply_rerank, empty_search_metadata, get_last_rerank_call_stats
from results import available_values, best_results, compare_iq, query_results, resolve_results_db_path

logger = logging.getLogger(__name__)


class AgentError(RuntimeError):
    """Agent 任务失败的基类；error_type 用于评测区分失败原因。"""
    error_type = "agent_error"

    def __init__(self, message: str, task_id: str | None = None):
        super().__init__(message)
        self.task_id = task_id


class ModelRequestError(AgentError):
    error_type = "model_request_error"


class MaxRoundsExceededError(AgentError):
    error_type = "max_rounds_exceeded"


class ToolArgumentError(ValueError):
    """模型给出的工具参数无法解析或缺少必填字段。"""


_LAST_SEARCH_METADATA = None


def last_search_metadata():
    return dict(_LAST_SEARCH_METADATA) if _LAST_SEARCH_METADATA else None


@lru_cache(maxsize=1)
def get_chunk_index():
    """第一次检索时才读取知识索引（原来在 import tools 时就读 1.4MB JSON）。"""
    return load_chunk_index(get_settings().chunk_index_path)


def search_research_knowledge(question: str, chunk_index=None, top_k=None, *,
                              method=None, query_vector=None,
                              candidate_k=None, rrf_k=None,
                              rerank=None, rerank_fn=None, on_error=None,
                              return_metadata=False):
    """按配置选择 dense / bm25 / hybrid，默认 hybrid。调用签名保持兼容。

    原接口为 search_research_knowledge(question, chunk_index=None, top_k=3)。
    不传 top_k 时使用 RAG_TOP_K（默认仍为 3）。新增关键字参数不影响位置参数。
    传入 query_vector 时不再生成 Embedding。

    rerank 默认跟随 RAG_RERANK_ENABLED（默认关闭）。开启后先取 candidate_k 条检索
    结果再重排序，失败时默认回退到未重排结果并写入 fallback_reason。
    默认仍只返回 [(chunk, score, chunk_id), ...]；return_metadata=True 时返回
    (hits, metadata)，供对照与测试使用，不改变 Agent 工具的返回形态。
    """
    settings = get_settings()
    if chunk_index is None:
        chunk_index = get_chunk_index()
    if top_k is None:
        top_k = settings.rag_top_k
    if method is None:
        method = settings.rag_search_method
    if candidate_k is None:
        candidate_k = settings.rag_candidate_k
    if rrf_k is None:
        rrf_k = settings.rag_rrf_k
    if rerank is None:
        rerank = settings.rag_rerank_enabled
    if on_error is None:
        on_error = settings.rag_rerank_on_error

    retrieve_k = max(int(candidate_k), int(top_k)) if rerank else top_k
    meta = empty_search_metadata(
        method=method, rerank_enabled=bool(rerank), model=settings.rag_rerank_model,
    )
    started = time.perf_counter()
    hits = search_by_method(
        method, question, chunk_index, retrieve_k,
        query_vector=query_vector, candidate_k=candidate_k, rrf_k=rrf_k,
    )
    meta["retrieve_ms"] = (time.perf_counter() - started) * 1000
    meta["candidate_count"] = len(hits)

    if rerank and hits:
        rerank_started = time.perf_counter()
        try:
            hits, usage_tokens = apply_rerank(
                question, hits, top_k, rerank_fn=rerank_fn,
            )
            stats = get_last_rerank_call_stats()
            meta["rerank_applied"] = True
            meta["usage_tokens"] = usage_tokens
            meta["rerank_retries"] = int(stats.get("retries") or 0)
            meta["rerank_attempts"] = int(stats.get("attempts") or 0)
            meta["fallback_to"] = None
        except Exception as exc:  # noqa: BLE001 - 可配置降级，避免 Agent 因重排失败而中断
            stats = get_last_rerank_call_stats()
            reason = f"{type(exc).__name__}: {exc}"
            meta["fallback_reason"] = reason
            meta["fallback_to"] = method
            meta["rerank_retries"] = int(stats.get("retries") or 0)
            meta["rerank_attempts"] = int(stats.get("attempts") or 0)
            meta["rerank_ms"] = (time.perf_counter() - rerank_started) * 1000
            meta["total_ms"] = (time.perf_counter() - started) * 1000
            if on_error == "raise":
                raise
            logger.warning("Rerank failed, falling back to retrieved ranking: %s", reason)
            hits = hits[:top_k]
        meta["rerank_ms"] = (time.perf_counter() - rerank_started) * 1000
    else:
        hits = hits[:top_k]

    meta["returned_count"] = len(hits)
    meta["total_ms"] = (time.perf_counter() - started) * 1000
    # 接口即使返回 usage tokens，也拿不到已结算账单金额。
    meta["cost"] = "unknown"
    global _LAST_SEARCH_METADATA
    _LAST_SEARCH_METADATA = dict(meta)
    if return_metadata:
        return hits, meta
    return hits


tools = [
    {
        "type": "function",
        "function": {
            "name": "find_experiment_by_id",
            "description": "根据实验ID查询一个实验的数据",
            "parameters": {
                "type": "object",
                "properties": {
                    "experiment_id":
                        {"type": "integer",
                         "description": "实验的ID"
                         }
                },
                "required": ["experiment_id"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_experiment_by_params",
            "description": "根据 KF 和 KINJ 查询实验数据",
            "parameters": {
                "type": "object",
                "properties": {
                    "kf": {
                        "type": "number",
                        "description": "实验参数 KF"
                    },
                    "kinj": {
                        "type": "number",
                        "description": "实验参数 KINJ"
                    }
                },
                "required": ["kf", "kinj"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_research_knowledge",
            "description": "从科研知识库中检索资料，返回带 chunk_id 和来源信息的知识块。凡是概念定义、方法说明、参数如何选择、物理机制或原因解释类问题，都必须先调用本工具，不能直接凭自身知识回答。回答时用 [chunk_id:<id>] 引用本次返回的块",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "需要检索的科研问题"
                    }
                },
                "required": ["question"]
            }
        }
    }
]

_TASK_PROP = {"type": "string", "enum": ["mnist", "santafe"],
              "description": "任务：mnist（分类准确率 %，越高越好）或 santafe（时间序列预测 NMSE，越低越好）"}
_CONDITION_PROP = {"type": "string",
                   "description": "实验条件，可只写一部分，多个部分用分号连接。MNIST: masked / direct；"
                                  "Santa Fe: clean 或 SNR20dB，量化位数写 bits=8、bits=Inf，例如 SNR20dB;bits=8"}
_SPLIT_PROP = {"type": "string", "enum": ["val", "test"], "description": "Santa Fe 的验证集 val 或测试集 test"}

tools.extend([
    {
        "type": "function",
        "function": {
            "name": "query_experiment_results",
            "description": "查询已导入的真实实验结果表（MNIST 准确率、Santa Fe NMSE），可按任务、Nv、theta、读出方式、条件、数据划分筛选。"
                           "问到某组参数的具体数值时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": _TASK_PROP,
                    "nv": {"type": "integer", "description": "虚拟节点数 Nv"},
                    "theta_ps": {"type": "number", "description": "节点间隔 theta，单位 ps"},
                    "readout": {"type": "string", "enum": ["I", "IQ"], "description": "读出方式：I（光强）或 IQ"},
                    "condition": _CONDITION_PROP,
                    "split": _SPLIT_PROP,
                },
                "required": ["task"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "compare_iq_readout",
            "description": "比较同一组 Nv、theta 和条件下 IQ 读出与 I 读出的差异，已按指标方向计算 IQ 的改善量"
                           "（MNIST 为准确率百分点，Santa Fe 为 NMSE 降低量）。问“IQ 比 I 好多少”时使用。"
                           "只有 task 和 nv 必填：用户没说 theta、条件或数据划分时不要填也不要猜，"
                           "工具会返回该 Nv 下所有能配对的 I/IQ 结果（每条都带 theta_ps、condition、split）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": _TASK_PROP,
                    "nv": {"type": "integer", "description": "虚拟节点数 Nv"},
                    "theta_ps": {"type": "number", "description": "节点间隔 theta，单位 ps；用户没给就不填"},
                    "condition": _CONDITION_PROP,
                    "split": _SPLIT_PROP,
                },
                "required": ["task", "nv"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "find_best_results",
            "description": "按指标方向找出最好的实验参数组合（MNIST 准确率最高，Santa Fe NMSE 最低）。问“哪组参数最好”时使用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": _TASK_PROP,
                    "readout": {"type": "string", "enum": ["I", "IQ"], "description": "只看某种读出方式"},
                    "condition": _CONDITION_PROP,
                    "split": _SPLIT_PROP,
                    "top_k": {"type": "integer", "description": "返回前几名，默认 3", "minimum": 1, "maximum": 10},
                },
                "required": ["task"]
            }
        }
    },
])

SYSTEM_PROMPT = """
    你是 ResearchPilot 科研助手。
    规则：
    1. 查询具体实验数据时，必须使用实验数据库工具。
    0. 任何科研概念、定义、方法或参数选择类问题，回答前必须先调用 search_research_knowledge 检索，禁止不检索就直接作答。
    2. 涉及实验结果的原因、物理机制、科研解释时，
       不能只依赖你自己的知识，必须检索科研知识库。
    3. 如果问题同时需要实验数据和科研解释，
       应先查询实验数据，再检索科研知识库，然后综合回答。
    4. 如果科研知识库没有提供足够证据解释原因，
   必须明确回答“当前资料不足以确定原因”。

   不得继续列举基于模型自身知识推测出的潜在原因、
   物理机制、参数范围或实验结论。

   可以提出“下一步应进行哪些实验或检索来验证原因”，
   但必须明确这些是验证建议，而不是已经得到证据支持的结论。
   5. 没有重复实验、误差范围或统计检验时，
   不得使用“显著”“统计显著”等表述。
   只能客观描述数值差异。

6. 提出后续验证方案时，不得自行编造具体参数、
   阈值、步长或实验条件。
   如果这些设置没有来源，应只提出验证方向。

7. 生成知识库检索问题时，应优先保持中性，
   使用用户问题和已确认事实进行检索，
   不得把未经证实的候选机制预先写入检索问题。

8. 涉及 MNIST 准确率或 Santa Fe NMSE 的真实实验结果时，
   使用 query_experiment_results / compare_iq_readout / find_best_results 查询，
   回答时注明 Nv、theta、条件和数据划分；MNIST 准确率越高越好，Santa Fe NMSE 越低越好。
   查询结果为空时如实说明没有该组数据。

9. 用户没有给出的参数（如 theta、条件、数据划分）不要自己猜数值，
   只用用户给出的参数调用工具（compare_iq_readout 只需 task 和 nv）。
   工具返回 error 且带 available 字段时，说明库里实际有哪些取值：
   最多再用其中的取值重试一次；如果用户指定的取值不在其中，就直接回答库里没有该组数据，
   并列出 available 里实际有的取值。

10. 引用知识库资料时，每个主要结论用 [chunk_id:<本次检索返回的 id>] 标注来源。
    只能引用本次 search_research_knowledge 返回的 chunk_id，不得编造未检索到的来源。
    """

# 当前生产提示词的命名版本；内容变更时再升级。哈希在评测 run_config 中即时计算。
SYSTEM_PROMPT_VERSION = "researchpilot-system-2.1"

_REQUIRED_ARGS = {t["function"]["name"]: t["function"]["parameters"].get("required", []) for t in tools}


# ---- 工具实现：返回可 JSON 序列化的结果（与原来 tool_result 的内容保持一致） ----
def _tool_find_by_id(experiment_id):
    result = find_experiment_by_id(int(experiment_id))
    return {"error": "experiment not found"} if result is None else result.__dict__


def _tool_find_by_params(kf, kinj):
    result = find_experiment_by_params(float(kf), float(kinj))
    return {"error": "experiment not found"} if result is None else result.__dict__


def _tool_search_knowledge(question):
    """检索结果带上来源元数据，供回答时按 chunk_id 引用。"""
    hits = search_research_knowledge(question)
    return format_knowledge_hits(hits, get_chunk_index())


_DEFAULT_METRIC = {"mnist": "accuracy_pct", "santafe": "nmse"}
_TOOL_RESULT_LIMIT = 40
_COMPARE_LIMIT = 20  # 不给 theta/条件时最多返回的 I/IQ 对数
_NO_MATCH_HINT = ("没有完全匹配的数据。available 列出了库里实际存在的取值："
                  "请只从中选一个重试（最多重试一次），不要再猜其他数值；"
                  "如果用户指定的取值不在其中，直接回答库里没有该组数据，并告诉用户实际有哪些取值。")


def _slim(row: dict) -> dict:
    """给模型看的精简行：去掉内部 id 和完整路径，只保留文件名与行号用于溯源。"""
    keep = ("task", "nv", "theta_ps", "condition", "readout", "split", "metric", "mean", "std", "n_seeds")
    out = {k: row[k] for k in keep}
    out["source"] = f"{str(row['source_file']).replace(chr(92), '/').rsplit('/', 1)[-1]}#L{row['source_row']}"
    return out


def _check_task(task):
    if task not in _DEFAULT_METRIC:
        raise ValueError(f"task must be one of {sorted(_DEFAULT_METRIC)}")
    return task


def make_result_tools(db_path: str | None = None) -> dict[str, Callable[..., Any]]:
    """真实实验结果查询工具。db_path 通过闭包绑定（离线评测用假库），模型无法通过参数改写它。

    未显式传入 db_path 时，在每次查询时调用 resolve_results_db_path()：默认读已有结果库
    data/results_demo.db，而不是没有 experiment_results 数据的 experiments 目录库。
    """

    def _bound_db_path() -> str:
        return db_path if db_path is not None else resolve_results_db_path()

    def _no_match(error, task, filters, nv=None, metric=None):
        """查询为空时附上库里实际存在的取值和一句提示，让模型下一轮能选对，而不是继续猜。"""
        return {"error": error, "filters": filters,
                "available": available_values(task, nv=nv, metric=metric, db_path=_bound_db_path()),
                "hint": _NO_MATCH_HINT}

    def query_experiment_results(task, nv=None, theta_ps=None, readout=None, condition=None, split=None):
        rows = query_results(task=_check_task(task), nv=int(nv) if nv is not None else None,
                             theta_ps=float(theta_ps) if theta_ps is not None else None,
                             readout=readout, condition=condition, split=split,
                             limit=_TOOL_RESULT_LIMIT + 1, db_path=_bound_db_path())
        if not rows:
            return _no_match("no matching results", task,
                             {"task": task, "nv": nv, "theta_ps": theta_ps, "readout": readout,
                              "condition": condition, "split": split}, nv=nv)
        return {"count": min(len(rows), _TOOL_RESULT_LIMIT), "truncated": len(rows) > _TOOL_RESULT_LIMIT,
                "rows": [_slim(r) for r in rows[:_TOOL_RESULT_LIMIT]]}

    def compare_iq_readout(task, nv, theta_ps=None, condition=None, split=None):
        task = _check_task(task)
        metric = _DEFAULT_METRIC[task]
        pairs = compare_iq(task, int(nv), float(theta_ps) if theta_ps is not None else None,
                           condition=condition, metric=metric, split=split, db_path=_bound_db_path())
        if not pairs:
            return _no_match("no matching I/IQ result pair", task,
                             {"task": task, "nv": nv, "theta_ps": theta_ps, "condition": condition, "split": split},
                             nv=nv, metric=metric)
        return {"count": min(len(pairs), _COMPARE_LIMIT), "total_pairs": len(pairs),
                "truncated": len(pairs) > _COMPARE_LIMIT,
                "comparisons": pairs[:_COMPARE_LIMIT]}

    def find_best_results(task, readout=None, condition=None, split=None, top_k=3):
        task = _check_task(task)
        top_k = max(1, min(int(top_k), 10))
        rows = best_results(task, _DEFAULT_METRIC[task], readout=readout, condition=condition,
                            split=split, top_k=top_k, db_path=_bound_db_path())
        if not rows:
            return _no_match("no matching results", task,
                             {"task": task, "readout": readout, "condition": condition, "split": split},
                             metric=_DEFAULT_METRIC[task])
        return {"metric": _DEFAULT_METRIC[task],
                "direction": "higher is better" if task == "mnist" else "lower is better",
                "best": [_slim(r) for r in rows]}

    return {"query_experiment_results": query_experiment_results,
            "compare_iq_readout": compare_iq_readout,
            "find_best_results": find_best_results}


DEFAULT_TOOL_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "find_experiment_by_id": _tool_find_by_id,
    "find_experiment_by_params": _tool_find_by_params,
    "search_research_knowledge": _tool_search_knowledge,
    **make_result_tools(),
}


def parse_tool_arguments(tool_name: str, raw_arguments) -> dict:
    """解析模型给出的参数 JSON，并检查必填字段。失败抛 ToolArgumentError。"""
    if isinstance(raw_arguments, dict):
        arguments = raw_arguments
    else:
        try:
            arguments = json.loads(raw_arguments or "{}")
        except (TypeError, json.JSONDecodeError) as exc:
            raise ToolArgumentError(f"arguments is not valid JSON: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ToolArgumentError("arguments must be a JSON object")
    missing = [key for key in _REQUIRED_ARGS.get(tool_name, []) if key not in arguments]
    if missing:
        raise ToolArgumentError(f"missing required arguments: {missing}")
    return arguments


def execute_tool(tool_name: str, arguments: dict, tool_functions: dict) -> tuple[str, str, str | None]:
    """执行一个工具，返回 (tool_result_json, status, error)。

    status:
      ok              工具正常执行（结果可能是 "experiment not found"，那是业务结果而不是执行失败）
      invalid_arguments 参数类型/取值错误
      unknown_tool    模型调用了不存在的工具
      error           工具内部抛出异常
    任何情况下都返回一段 JSON 交还给模型，让模型有机会自行纠正，而不是让整个请求 500。
    """
    func = tool_functions.get(tool_name)
    if func is None:
        return json.dumps({"error": f"unknown tool call: {tool_name}"}, ensure_ascii=False), "unknown_tool", f"unknown tool: {tool_name}"
    try:
        result = func(**arguments)
    except (TypeError, ValueError) as exc:
        return (json.dumps({"error": f"invalid arguments: {exc}"}, ensure_ascii=False),
                "invalid_arguments", f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - 工具故障要反馈给模型并记录
        logger.exception("Tool %s failed", tool_name)
        return (json.dumps({"error": f"tool execution failed: {type(exc).__name__}"}, ensure_ascii=False),
                "error", f"{type(exc).__name__}: {exc}")
    return json.dumps(result, ensure_ascii=False, default=str), "ok", None


def run_agent(
    question,
    *,
    history: list[dict] | None = None,
    client=None,
    tool_functions: dict | None = None,
    trace_logger: TraceLogger | None = None,
    max_rounds: int | None = None,
    model: str | None = None,
    system_prompt: str | None = None,
    tool_schemas: list | None = None,
    langfuse_observer: LangfuseObserver | None = None,
    memory_store=None,
):
    """Agent Loop：模型 -> (工具调用 -> 工具结果)* -> 最终回答。

    架构与原来一致；新增的参数都是可选的“依赖注入”入口：
      history         多轮对话的历史消息（[{"role": "user"/"assistant", "content": ...}]）
      client          OpenAI 兼容客户端，测试/离线评测时传入 Mock
      tool_functions  工具名 -> 函数，测试时可替换为假的数据库/检索
      trace_logger    轨迹记录器，默认写入 TRACE_LOG_PATH
      system_prompt   覆盖默认 SYSTEM_PROMPT（评测对比时传入候选版本）
      tool_schemas    覆盖默认 tools 定义（评测对比时传入候选工具描述）
      langfuse_observer 可选观测器；默认按配置构建，失败不影响主流程
      memory_store    可选长期记忆层（Mem0）；默认按配置构建，失败不影响主流程
    返回 {"answer", "trace", "rounds", "task_id", "status", "usage",
          "system_prompt_version"}；
    模型请求失败抛 ModelRequestError，超过最大轮数抛 MaxRoundsExceededError（都带 task_id）。
    """
    settings = get_settings()
    client = client or get_client()
    tool_functions = DEFAULT_TOOL_FUNCTIONS if tool_functions is None else tool_functions
    tracer = trace_logger or TraceLogger()
    max_rounds = max_rounds or settings.agent_max_rounds
    model = model or settings.llm_model
    prompt_text = SYSTEM_PROMPT if system_prompt is None else system_prompt
    schemas = tools if tool_schemas is None else tool_schemas
    observer = langfuse_observer if langfuse_observer is not None else get_observer()
    memory = memory_store if memory_store is not None else get_memory_store()

    trace = []  # 精简版工具轨迹（兼容旧的评测代码：round/tool/arguments/result_preview）
    retrieved_knowledge = []  # 本次任务检索到的知识块（完整、未截断），供引用检查
    seen_knowledge = set()
    messages = [{"role": "system", "content": prompt_text}]
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": question})
    recalled = memory.recall(question)
    if recalled:
        messages.insert(-1, {"role": "system", "content": format_recalled_memories(recalled)})
    tracer.log(TASK_START, arguments={"question": question, "history_turns": len(history or [])},
               status="started")
    usage_rounds: list[dict | None] = []

    def _result(answer, status, rounds):
        return {
            "answer": answer,
            "trace": trace,
            "rounds": rounds,
            "task_id": tracer.task_id,
            "status": status,
            "usage": aggregate_usages(usage_rounds),
            "system_prompt_version": SYSTEM_PROMPT_VERSION if system_prompt is None else None,
            "retrieved_knowledge": retrieved_knowledge,
        }

    def _end_task(obs, *, status, duration_ms, error=None, answer=None, rounds=None, tool_calls=None):
        extra = {"rounds": rounds, "tool_calls": tool_calls}
        extra = {k: v for k, v in extra.items() if v is not None}
        tracer.log(TASK_END, status=status, duration_ms=duration_ms, error=error, **extra,
                   usage=aggregate_usages(usage_rounds))
        observer.update_observation(
            obs, task_id=tracer.task_id, status=status, duration_ms=duration_ms,
            error=error, usage=aggregate_usages(usage_rounds), output=answer,
        )
        observer.flush()

    with observer.task_observation(
        tracer.task_id, question=question, history_turns=len(history or []),
    ) as task_obs:
        for round_idx in range(max_rounds):
            started = time.perf_counter()
            with observer.model_observation(tracer.task_id, round_idx=round_idx, model=model) as model_obs:
                try:
                    response = client.chat.completions.create(
                        model=model,
                        messages=messages,
                        tools=schemas,
                    )
                    assistant_message = response.choices[0].message
                except Exception as exc:
                    duration = (time.perf_counter() - started) * 1000
                    usage_rounds.append(None)
                    logger.exception("LLM request failed (task_id=%s)", tracer.task_id)
                    tracer.log(MODEL_ERROR, round_idx=round_idx, status="error", duration_ms=duration,
                               error=f"{type(exc).__name__}: {exc}")
                    observer.update_observation(
                        model_obs, task_id=tracer.task_id, status="error", duration_ms=duration,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    _end_task(task_obs, status="failed", duration_ms=tracer.elapsed_ms(),
                              error="model_request_error", rounds=round_idx + 1)
                    raise ModelRequestError(f"LLM request failed: {type(exc).__name__}", tracer.task_id) from exc

                usage = extract_usage(response)
                usage_rounds.append(usage)
                duration = (time.perf_counter() - started) * 1000
                tool_calls = getattr(assistant_message, "tool_calls", None) or []
                tracer.log(MODEL_RESPONSE, round_idx=round_idx, status="ok",
                           duration_ms=duration,
                           result_summary=getattr(assistant_message, "content", None),
                           tool_calls=[tc.function.name for tc in tool_calls],
                           usage=usage)
                observer.update_observation(
                    model_obs, task_id=tracer.task_id, status="ok", duration_ms=duration,
                    usage=usage, output=getattr(assistant_message, "content", None),
                    extra_metadata={"tool_calls": [tc.function.name for tc in tool_calls]},
                )
            messages.append(assistant_message)

            if tool_calls:
                for tool_call in tool_calls:
                    tool_name = tool_call.function.name
                    raw_arguments = tool_call.function.arguments
                    logger.info("Agent selected tool: %s (task_id=%s)", tool_name, tracer.task_id)
                    tool_started = time.perf_counter()
                    with observer.tool_observation(
                        tracer.task_id, round_idx=round_idx, tool_name=tool_name,
                    ) as tool_obs:
                        try:
                            arguments = parse_tool_arguments(tool_name, raw_arguments)
                        except ToolArgumentError as exc:
                            arguments = raw_arguments
                            tracer.log(TOOL_CALL, round_idx=round_idx, tool_name=tool_name, arguments=raw_arguments,
                                       tool_call_id=tool_call.id)
                            tool_result = json.dumps({"error": f"invalid arguments: {exc}"}, ensure_ascii=False)
                            status, error = "invalid_arguments", str(exc)
                        else:
                            tracer.log(TOOL_CALL, round_idx=round_idx, tool_name=tool_name, arguments=arguments,
                                       tool_call_id=tool_call.id)
                            tool_result, status, error = execute_tool(tool_name, arguments, tool_functions)
                        duration = (time.perf_counter() - tool_started) * 1000
                        tracer.log(TOOL_RESULT, round_idx=round_idx, tool_name=tool_name, status=status,
                                   duration_ms=duration, result_summary=tool_result, error=error,
                                   tool_call_id=tool_call.id)
                        extra_meta = None
                        if tool_name == "search_research_knowledge":
                            extra_meta = search_fields_for_langfuse(last_search_metadata()) or None
                        observer.update_observation(
                            tool_obs, task_id=tracer.task_id, status=status, duration_ms=duration,
                            error=error, arguments=arguments, output=tool_result,
                            extra_metadata=extra_meta,
                        )

                    if tool_name == "search_research_knowledge" and status == "ok":
                        for hit in extract_retrieved_hits(tool_result):
                            marker = (hit.get("chunk_id"), hit.get("chunk_key"), hit.get("text"))
                            if marker in seen_knowledge:
                                continue
                            seen_knowledge.add(marker)
                            retrieved_knowledge.append(hit)

                    trace.append({
                        "round": round_idx,
                        "tool": tool_name,
                        "arguments": arguments,
                        "status": status,
                        "duration_ms": round(duration, 2),
                        "result_preview": tool_result[:200],
                    })
                    messages.append(
                        {
                            "role": "tool",
                            "content": tool_result,
                            "tool_call_id": tool_call.id,
                        })
            else:
                answer = assistant_message.content
                tracer.log(FINAL_ANSWER, round_idx=round_idx, status="ok", result_summary=answer)
                _end_task(task_obs, status="completed", duration_ms=tracer.elapsed_ms(),
                          answer=answer, rounds=round_idx + 1, tool_calls=len(trace))
                memory.remember(question, answer)
                return _result(answer, "completed", round_idx + 1)
        _end_task(task_obs, status="failed", duration_ms=tracer.elapsed_ms(),
                  error="max_rounds_exceeded", rounds=max_rounds, tool_calls=len(trace))
        raise MaxRoundsExceededError("Agent exceeded maximum rounds", tracer.task_id)


def ask_with_tools(question):
    return run_agent(question)["answer"]


if __name__=="__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print(ask_with_tools("实验1的 IQ accuracy 为什么比 I accuracy 低？"))
