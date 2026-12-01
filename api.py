import logging
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path as FilePath
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config import get_settings
from db import find_all_experiments, find_experiment_by_id, insert_experiment, find_experiment_by_params, init_db
from importer import read_result, read_state,merge_experiment
from models import Experiment
from llm_service import analyze_experiment_with_llm, ask_about_experiment
from tools import run_agent
from csv_importer import UnsupportedCSVError, import_results_csv
from results import METRIC_HIGHER_IS_BETTER, best_results, compare_iq, query_results

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用启动时做一次初始化（建表等），而不是在 import 时做。"""
    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    init_db()
    logger.info("Database initialized at %s", FilePath(get_settings().db_path).resolve())
    yield


app = FastAPI(title="ResearchPilot", lifespan=lifespan)


@app.exception_handler(sqlite3.Error)
async def sqlite_error_handler(request: Request, exc: sqlite3.Error):
    logger.exception("Database error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Database error"})


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception):
    # 统一兜底：记录完整堆栈，但不把内部异常细节（可能含路径/密钥）返回给客户端
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def experiment_to_dict(experiment: Experiment) -> dict[str, object]:
    return {
        "id": experiment.id,
        "kf": experiment.kf,
        "kinj": experiment.kinj,
        "acc_i": experiment.acc_i,
        "acc_iq": experiment.acc_iq,
        "acc_p": experiment.acc_p,
        "state_file": experiment.state_file,
        "result_file": experiment.result_file,
        "created_at": experiment.created_at
    }
class ExperimentResponse(BaseModel):
    id: int
    kf: float
    kinj:float
    acc_i: float
    acc_iq: float
    acc_p: float
    state_file:str
    result_file:str
    created_at:str|None
class BestAnalysisResponse(BaseModel):
    best_id: int
    best_kf: float
    best_kinj: float
    metric: str
    best_acc: float

ExperimentId = Path(ge=1, description="实验 ID（正整数）")


@app.get("/health")
def health():
    return {"status": "ok"}
@app.get("/experiments",response_model=list[ExperimentResponse])
def get_experiments():
    return [experiment_to_dict(experiment) for experiment in find_all_experiments()]
@app.get("/experiments/by-params",response_model=ExperimentResponse)
def get_experiments_by_params(kf:float,kinj:float):
    experiment=find_experiment_by_params(kf,kinj)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    return experiment_to_dict(experiment)
@app.get("/experiments/{experiment_id}",response_model=ExperimentResponse)
def get_experiment(experiment_id: int = ExperimentId):
   result=find_experiment_by_id(experiment_id)
   if result is None:
       raise HTTPException(status_code=404, detail="Experiment not found")

   return experiment_to_dict(result)


class ImportRequest(BaseModel):
    state_file: str=Field(min_length=1, max_length=1024)
    result_file: str=Field(min_length=1, max_length=1024)

    @field_validator("state_file", "result_file")
    @classmethod
    def must_be_mat_file(cls, value: str) -> str:
        value = value.strip()
        if "\x00" in value:
            raise ValueError("path contains NUL byte")
        if FilePath(value).suffix.lower() != ".mat":
            raise ValueError("only .mat files are allowed")
        return value


def _resolve_import_path(raw: str, label: str) -> FilePath:
    """解析导入路径：必须是已存在的文件；配置了 IMPORT_ALLOWED_DIR 时必须位于该目录内。
    （后缀 .mat / .csv 已在 Pydantic 模型里校验）"""
    path = FilePath(raw).expanduser().resolve()
    allowed = get_settings().import_allowed_dir
    if allowed:
        base = FilePath(allowed).expanduser().resolve()
        if not path.is_relative_to(base):
            raise HTTPException(status_code=400, detail=f"{label} file is outside the allowed directory")
    if not path.is_file():
        raise HTTPException(status_code=400, detail=f"{label} file not found")
    return path


@app.post("/experiments/import")
def import_experiment(request: ImportRequest):
    state_path = _resolve_import_path(request.state_file, "State")
    result_path = _resolve_import_path(request.result_file, "Result")
    try:
        result_state=read_state(str(state_path))
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="State file not found")
    except Exception as exc:  # 字段缺失、非标量、文件损坏等
        raise HTTPException(status_code=422, detail=f"Invalid state file: {type(exc).__name__}")
    try:
        result_result=read_result(str(result_path))
    except FileNotFoundError:
        raise HTTPException(status_code=400, detail="Result file not found")
    except Exception as exc:  # 字段缺失、非标量、文件损坏等
        raise HTTPException(status_code=422, detail=f"Invalid result file: {type(exc).__name__}")
    result=merge_experiment(result_state,result_result)
    experiment_id=insert_experiment(result,request.state_file,request.result_file)
    return {"id":experiment_id}
@app.get("/experiments/{experiment_id}/analysis")
def get_analysis(experiment_id: int = ExperimentId):
    result=find_experiment_by_id(experiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    best_acc=max(result.acc_i,result.acc_iq,result.acc_p)
    if best_acc==result.acc_i:
        best_readout="I"
    elif best_acc==result.acc_iq:
        best_readout="IQ"
    else:
        best_readout="P"
    return {"id":experiment_id,
        "best_readout":best_readout,
            "best_acc":best_acc}
@app.get("/analysis/best",response_model=BestAnalysisResponse)
def get_analysis_best(metric: Literal["acc_i", "acc_iq", "acc_p"]):
    experiments = find_all_experiments()
    if not experiments :
        raise HTTPException(status_code=404, detail="Experiment not found")
    best = max(experiments, key=lambda experiment: getattr(experiment, metric))
    return {"best_id":best.id,
            "best_kf":best.kf,
            "best_kinj":best.kinj,
            "best_acc":getattr(best, metric),
            "metric":metric}

class AIAnalysisResponse(BaseModel):
    id: int
    analysis: str
@app.get("/experiments/{experiment_id}/ai-analysis",response_model=AIAnalysisResponse)
def get_ai_analysis(experiment_id: int = ExperimentId):
    experiment=find_experiment_by_id(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    try:
        result=analyze_experiment_with_llm(experiment)
    except Exception :
        logger.exception("LLM analysis failed for experiment %s", experiment_id)
        raise HTTPException(status_code=502, detail="LLM service failed")
    return {"id":experiment.id,"analysis":result}


class _QuestionModel(BaseModel):
    @field_validator("*", mode="before")
    @classmethod
    def strip_text(cls, value):
        return value.strip() if isinstance(value, str) else value


class AskExperimentResponse(BaseModel):
    id: int
    result:str=Field(min_length=1)
class AskExperimentRequest(_QuestionModel):
    quest:str=Field(min_length=1, max_length=2000)
@app.post("/experiments/{experiment_id}/ask",response_model=AskExperimentResponse)
def ask_experiment(quest:AskExperimentRequest,experiment_id: int = ExperimentId):
    experiment=find_experiment_by_id(experiment_id)
    if experiment is None:
        raise HTTPException(status_code=404, detail="Experiment not found")
    try:
        result=ask_about_experiment(experiment,quest.quest)
    except Exception :
        logger.exception("LLM question failed for experiment %s", experiment_id)
        raise HTTPException(status_code=502, detail="LLM service failed")
    return {"id":experiment.id,"result":result}
class AskLLMRequest(_QuestionModel):
    question:str=Field(min_length=1, max_length=2000)
class AskLLMResponse(BaseModel):
    answer:str=Field(min_length=1)
    task_id: str | None = None
@app.post("/agent/ask",response_model=AskLLMResponse)
def agent_ask(quest:AskLLMRequest):
    try:
        result_llm=run_agent(quest.question)
    except Exception as exc:
        # task_id 可用于在 trace 文件中定位这次失败：python agent_trace.py <task_id>
        logger.error("Agent request failed: %s (task_id=%s)", type(exc).__name__, getattr(exc, "task_id", None))
        raise HTTPException(status_code=502, detail="Agent service failed")
    return {"answer": result_llm["answer"], "task_id": result_llm.get("task_id")}


# ============================ 真实实验结果（CSV 长表） ============================
TaskName = Literal["mnist", "santafe"]
MetricName = Literal[tuple(METRIC_HIGHER_IS_BETTER)]  # type: ignore[valid-type]
SplitName = Literal["val", "test"]


class CSVImportRequest(BaseModel):
    file_path: str = Field(min_length=1, max_length=1024, description="服务端可读取的 .csv 文件路径")
    task: TaskName | None = Field(default=None, description="不填则按表头自动识别")
    condition: str | None = Field(default=None, max_length=100,
                                  description="实验条件，如 SNR20dB / clean；Santa Fe 不填时从路径推断")

    @field_validator("file_path")
    @classmethod
    def must_be_csv_file(cls, value: str) -> str:
        value = value.strip()
        if "\x00" in value:
            raise ValueError("path contains NUL byte")
        if FilePath(value).suffix.lower() != ".csv":
            raise ValueError("only .csv files are allowed")
        return value


class ResultRow(BaseModel):
    id: int
    task: str
    nv: int
    theta_ps: float
    condition: str
    readout: str
    split: str | None
    metric: str
    mean: float
    std: float | None
    n_seeds: int | None
    source_file: str
    source_row: int
    created_at: str


@app.post("/results/import-csv")
def import_results(request: CSVImportRequest):
    path = _resolve_import_path(request.file_path, "CSV")
    try:
        return import_results_csv(path, task=request.task, condition=request.condition)
    except UnsupportedCSVError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except UnicodeDecodeError:
        raise HTTPException(status_code=422, detail="CSV must be UTF-8 encoded")


@app.get("/results", response_model=list[ResultRow])
def list_results(task: TaskName | None = None, nv: int | None = Query(default=None, ge=1),
                 theta_ps: float | None = Query(default=None, gt=0), readout: str | None = None,
                 condition: str | None = Query(default=None, max_length=100),
                 metric: MetricName | None = None, split: SplitName | None = None,
                 limit: int = Query(default=200, ge=1, le=1000)):
    return query_results(task=task, nv=nv, theta_ps=theta_ps, readout=readout, condition=condition,
                         metric=metric, split=split, limit=limit)


@app.get("/results/compare-iq")
def get_compare_iq(task: TaskName, nv: int = Query(ge=1), theta_ps: float = Query(gt=0),
                   condition: str | None = Query(default=None, max_length=100),
                   metric: MetricName | None = None, split: SplitName | None = None):
    comparisons = compare_iq(task, nv, theta_ps, condition=condition, metric=metric, split=split)
    if not comparisons:
        raise HTTPException(status_code=404, detail="No matching I/IQ result pair")
    return comparisons


@app.get("/results/best", response_model=list[ResultRow])
def get_best_results(task: TaskName, metric: MetricName, readout: str | None = None,
                     condition: str | None = Query(default=None, max_length=100),
                     split: SplitName | None = None, top_k: int = Query(default=1, ge=1, le=50)):
    rows = best_results(task, metric, readout=readout, condition=condition, split=split, top_k=top_k)
    if not rows:
        raise HTTPException(status_code=404, detail="No matching results")
    return rows
