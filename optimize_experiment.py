"""可控优化实验：对照人工候选与基线，写出报告；采用须经审核，且第一版不改生产配置。

借鉴 Harness²「提出修改 → 在固定测试集上验证 → 人工审核后才采用」的思路，
但不引入完整 Harness²，也不自动改生产 Prompt、工具描述或评测标准答案。

默认 --mode mock，走 evaluate_agent 的既有评测，不调用真实 Qwen，不消耗 DashScope 额度。
只有显式传入 --mode live 才会调用真实模型。live 默认只跑 tune+holdout，不跑 unspecified。
mock 成功率不能写成 Qwen 准确率。
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

import evaluate_agent
from evaluate_agent import (
    DEFAULT_CASES_PATH,
    DEFAULT_REPORT_DIR,
    collect_run_config,
    evaluate_agent as run_eval,
    load_cases,
    make_live_runner,
    make_mock_runner,
    resolve_requested_splits,
    select_cases,
    sha256_file,
    sha256_json,
    sha256_text,
    write_report,
)
from tools import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION
from tools import tools as DEFAULT_TOOL_SCHEMAS

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = ROOT / "experiments" / "configs"
DEFAULT_VERSIONS_DIR = ROOT / "experiments" / "versions"
DEFAULT_REGISTRY_PATH = DEFAULT_VERSIONS_DIR / "registry.json"
DEFAULT_BASELINE_CONFIG = DEFAULT_CONFIG_DIR / "baseline_researchpilot-system-2.1.json"
DEFAULT_CANDIDATE_CONFIG = DEFAULT_CONFIG_DIR / "candidate_quote_tool_numbers_v1.json"
PRODUCTION_PROMPT_VERSION = "researchpilot-system-2.1"
SHANGHAI = timezone(timedelta(hours=8), name="Asia/Shanghai")

ALLOWED_MODES = {"mock", "live"}


class LiveModeNotAuthorizedError(ValueError):
    """未以显式 --mode live 授权，或传入了未知模式。"""


class AdoptionRejected(ValueError):
    """审核记录不完整，或第一版拒绝改写生产配置。"""


class ExperimentError(ValueError):
    """实验配置或输入不合法。"""


def now_shanghai() -> datetime:
    return datetime.now(SHANGHAI)


def format_cost(value) -> str:
    """拿不到已核实成本时记 unknown，不估算、不编造。"""
    if value is None or value == "" or value == "unknown":
        return "unknown"
    return str(value)


def format_rate(value) -> str:
    if value is None:
        return "n/a"
    return f"{value * 100:.1f}%"


def split_success_text(metrics: dict, split: str) -> str:
    block = (metrics.get("metrics_by_split") or {}).get(split)
    if not block:
        return "n/a（本跑次无该分组）"
    total = block["total"]
    successes = int(round(block["task_success_rate"] * total))
    return f"{format_rate(block['task_success_rate'])} ({successes}/{total})"


def production_prompt_state() -> dict:
    return {
        "prompt_version": SYSTEM_PROMPT_VERSION,
        "prompt_sha256": sha256_text(SYSTEM_PROMPT),
        "tools_sha256": sha256_json(DEFAULT_TOOL_SCHEMAS),
        "source": "tools.py:SYSTEM_PROMPT",
    }


def _read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def empty_registry() -> dict:
    return {
        "schema_version": 1,
        "production": {
            "prompt_version": PRODUCTION_PROMPT_VERSION,
            "source": "tools.py:SYSTEM_PROMPT",
            "applied_from_experiment": None,
        },
        "versions": [],
        "adoptions": [],
    }


def load_registry(path: Path | None = None) -> dict:
    path = Path(path or DEFAULT_REGISTRY_PATH)
    if not path.exists():
        return empty_registry()
    data = _read_json(path)
    data.setdefault("schema_version", 1)
    data.setdefault("production", empty_registry()["production"])
    data.setdefault("versions", [])
    data.setdefault("adoptions", [])
    return data


def save_registry(registry: dict, path: Path | None = None) -> Path:
    return _write_json(Path(path or DEFAULT_REGISTRY_PATH), registry)


def load_experiment_config(path, *, default_tools=None) -> dict:
    """读取人工审定的实验配置；候选文本必须来自配置文件，不会在这里自动改写。"""
    path = Path(path)
    if not path.exists():
        raise ExperimentError(f"找不到实验配置：{path}")
    raw = _read_json(path)
    if not isinstance(raw, dict):
        raise ExperimentError(f"实验配置必须是 JSON 对象：{path}")

    cfg_id = raw.get("id") or path.stem
    kind = raw.get("kind") or "candidate"
    prompt_version = raw.get("prompt_version")
    tools_schemas = copy.deepcopy(DEFAULT_TOOL_SCHEMAS if default_tools is None else default_tools)

    if raw.get("use_production"):
        prompt = SYSTEM_PROMPT
        prompt_version = prompt_version or SYSTEM_PROMPT_VERSION
        tools_schemas = copy.deepcopy(DEFAULT_TOOL_SCHEMAS)
    else:
        if raw.get("prompt_file"):
            prompt_path = Path(raw["prompt_file"])
            if not prompt_path.is_absolute():
                # 相对仓库根目录，其次相对配置文件所在目录
                candidate_paths = [ROOT / prompt_path, path.parent / prompt_path]
                prompt_path = next((p for p in candidate_paths if p.exists()), candidate_paths[0])
            prompt = prompt_path.read_text(encoding="utf-8")
        elif "prompt" in raw:
            prompt = raw["prompt"]
        else:
            raise ExperimentError(f"配置缺少 prompt 或 prompt_file：{path}")
        if raw.get("tool_schemas_file"):
            tools_path = Path(raw["tool_schemas_file"])
            if not tools_path.is_absolute():
                tools_path = (ROOT / tools_path) if (ROOT / tools_path).exists() else path.parent / tools_path
            tools_schemas = json.loads(tools_path.read_text(encoding="utf-8"))
        elif raw.get("tool_schemas") is not None:
            tools_schemas = copy.deepcopy(raw["tool_schemas"])

    overrides = raw.get("tool_description_overrides") or {}
    if overrides:
        applied = set()
        for schema in tools_schemas:
            name = (schema.get("function") or {}).get("name")
            if name in overrides:
                schema["function"]["description"] = overrides[name]
                applied.add(name)
        missing = set(overrides) - applied
        if missing:
            raise ExperimentError(f"工具描述覆盖找不到对应工具：{sorted(missing)}")

    if not prompt_version:
        prompt_version = cfg_id

    return {
        "id": cfg_id,
        "kind": kind,
        "path": str(path),
        "prompt": prompt,
        "prompt_version": prompt_version,
        "tool_schemas": tools_schemas,
        "authored_by": raw.get("authored_by") or "human",
        "rationale": raw.get("rationale") or "",
        "source_failure_summary": raw.get("source_failure_summary"),
        "target_splits": list(raw.get("target_splits") or ["tune"]),
        "do_not_target_splits": list(raw.get("do_not_target_splits") or ["holdout"]),
        "notes": raw.get("notes") or "",
        "use_production": bool(raw.get("use_production")),
        "prompt_sha256": sha256_text(prompt),
        "tools_sha256": sha256_json(tools_schemas),
    }


def resolve_experiment_mode(mode: str | None) -> str:
    """默认 mock；只有精确的 live 才会调用真实模型。"""
    if mode is None or str(mode).strip() == "":
        return "mock"
    mode = str(mode).strip().lower()
    if mode == "mock":
        return "mock"
    if mode == "live":
        return "live"
    raise LiveModeNotAuthorizedError(
        f"未知模式 {mode!r}。默认 mock；只有显式传入 --mode live 才会调用真实模型。"
    )


def ensure_mock_mode(mode: str) -> str:
    """兼容旧测试名：非 mock 时，仅当精确为 live 才放行。"""
    resolved = resolve_experiment_mode(mode)
    if resolved == "mock":
        return "mock"
    if resolved == "live":
        return "live"
    raise LiveModeNotAuthorizedError("只有显式 --mode live 才会调用真实模型。")


def build_experiment_runner(mode: str, trace_path=None, system_prompt=None, tool_schemas=None):
    """mock 走脚本化 runner；只有 mode=live 才构建真实模型 runner。"""
    mode = resolve_experiment_mode(mode)
    if mode == "mock":
        logging.getLogger("tools").setLevel(logging.CRITICAL)
        return make_mock_runner(trace_path, system_prompt=system_prompt, tool_schemas=tool_schemas)
    return make_live_runner(system_prompt=system_prompt, tool_schemas=tool_schemas)


def cases_fingerprint(cases_path) -> dict:
    path = Path(cases_path)
    return {
        "path": str(path),
        "sha256": sha256_file(path) if path.exists() else None,
        "size": path.stat().st_size if path.exists() else None,
    }


def assert_cases_unchanged(before: dict, after: dict) -> None:
    if before != after:
        raise ExperimentError(
            "评测标准或用例文件在实验过程中被改动了。优化实验禁止改写标准答案来制造提升。"
        )


def snapshot_version(config: dict, versions_dir: Path, *, experiment_id: str | None = None) -> dict:
    versions_dir = Path(versions_dir)
    versions_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_shanghai().strftime("%Y%m%d_%H%M%S")
    short = config["prompt_sha256"][:8]
    version_id = f"{config['id']}_{short}"
    payload = {
        "version_id": version_id,
        "experiment_id": experiment_id,
        "stored_at": now_shanghai().isoformat(timespec="seconds"),
        "id": config["id"],
        "kind": config["kind"],
        "prompt_version": config["prompt_version"],
        "prompt": config["prompt"],
        "tool_schemas": config["tool_schemas"],
        "prompt_sha256": config["prompt_sha256"],
        "tools_sha256": config["tools_sha256"],
        "authored_by": config.get("authored_by"),
        "rationale": config.get("rationale"),
        "source_failure_summary": config.get("source_failure_summary"),
        "target_splits": config.get("target_splits"),
        "do_not_target_splits": config.get("do_not_target_splits"),
        "notes": config.get("notes"),
        "source_config_path": config.get("path"),
        "stamp": stamp,
    }
    stored_path = versions_dir / f"{version_id}.json"
    # 同一内容重复对照时覆盖同名快照，避免堆积完全相同的文件
    _write_json(stored_path, payload)
    record = {
        "version_id": version_id,
        "id": config["id"],
        "kind": config["kind"],
        "prompt_version": config["prompt_version"],
        "prompt_sha256": config["prompt_sha256"],
        "tools_sha256": config["tools_sha256"],
        "path": str(stored_path),
        "stored_at": payload["stored_at"],
        "experiment_id": experiment_id,
    }
    return record


def upsert_version(registry: dict, record: dict) -> dict:
    others = [item for item in registry["versions"] if item.get("version_id") != record["version_id"]]
    others.append(record)
    registry["versions"] = others
    return registry


def load_stored_version(version_id: str, versions_dir: Path | None = None) -> dict:
    versions_dir = Path(versions_dir or DEFAULT_VERSIONS_DIR)
    path = versions_dir / f"{version_id}.json"
    if not path.exists():
        # 允许传入路径
        alt = Path(version_id)
        if alt.exists():
            path = alt
        else:
            raise ExperimentError(f"找不到版本快照：{version_id}")
    data = _read_json(path)
    data["prompt_sha256"] = sha256_text(data["prompt"])
    data["tools_sha256"] = sha256_json(data["tool_schemas"])
    data["path"] = str(path)
    return data


def _run_variant(
    *,
    config: dict,
    cases: list[dict],
    cases_path,
    mode: str,
    report_dir: Path,
    trace_path=None,
) -> dict:
    runner = build_experiment_runner(
        mode, trace_path=trace_path, system_prompt=config["prompt"], tool_schemas=config["tool_schemas"]
    )
    metrics, records = run_eval(cases, runner=runner, verbose=True)
    run_config = collect_run_config(
        mode=mode,
        cases=cases,
        cases_path=cases_path,
        system_prompt=config["prompt"],
        tool_schemas=config["tool_schemas"],
        prompt_version=config["prompt_version"],
    )
    run_config["variant_label"] = config["id"]
    run_config["experiment_config_id"] = config["id"]
    run_config["experiment_kind"] = config["kind"]
    json_path, md_path = write_report(metrics, records, mode, report_dir, run_config=run_config)
    return {
        "config": {
            "id": config["id"],
            "kind": config["kind"],
            "prompt_version": config["prompt_version"],
            "prompt_sha256": config["prompt_sha256"],
            "tools_sha256": config["tools_sha256"],
            "authored_by": config.get("authored_by"),
            "rationale": config.get("rationale"),
            "source_failure_summary": config.get("source_failure_summary"),
            "target_splits": config.get("target_splits"),
            "do_not_target_splits": config.get("do_not_target_splits"),
            "path": config.get("path"),
        },
        "metrics": metrics,
        "records": records,
        "run_config": run_config,
        "json_path": str(json_path),
        "md_path": str(md_path),
    }


def write_experiment_report(
    *,
    experiment_id: str,
    mode: str,
    baseline: dict,
    candidate: dict,
    cases_fp: dict,
    production: dict,
    version_records: dict,
    report_dir: Path,
    adopted: bool = False,
) -> tuple[Path, Path]:
    report_dir = Path(report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    stamp = now_shanghai().strftime("%Y%m%d_%H%M%S")
    json_path = report_dir / f"optimize_experiment_{mode}_{stamp}.json"
    md_path = report_dir / f"optimize_experiment_{mode}_{stamp}.md"

    b_m, c_m = baseline["metrics"], candidate["metrics"]
    payload = {
        "experiment_id": experiment_id,
        "kind": "optimize_experiment",
        "mode": mode,
        "created_at": now_shanghai().isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "adopted": adopted,
        "adoption_status": "not_adopted",
        "disclaimer": (
            (
                "本次为 mock 对照，使用脚本化模型和假工具，衡量的是评测流程与 Agent Loop 在两个配置下的行为；"
                "其中的成功率不是 Qwen 准确率，也不能写成质量提升。"
            ) if mode == "mock" else (
                "本次为 live 对照，调用真实 Qwen；结果会随模型输出变化，不能把单次波动写成稳定提升。"
            )
        ) + (
            "调优集与留出集分开报告；不得根据 holdout 改候选或改标准答案。"
            "成本无法核实时记为 unknown，未估算。"
        ),
        "cases": cases_fp,
        "production_prompt": production,
        "versions": version_records,
        "baseline": {
            "config": baseline["config"],
            "metrics": b_m,
            "run_config": baseline["run_config"],
            "report_json": baseline["json_path"],
            "report_md": baseline["md_path"],
        },
        "candidate": {
            "config": candidate["config"],
            "metrics": c_m,
            "run_config": candidate["run_config"],
            "report_json": candidate["json_path"],
            "report_md": candidate["md_path"],
        },
        "comparison": {
            "task_success_rate": {
                "baseline": b_m["task_success_rate"],
                "candidate": c_m["task_success_rate"],
            },
            "metrics_by_split": {
                "baseline": b_m.get("metrics_by_split"),
                "candidate": c_m.get("metrics_by_split"),
            },
            "failure_reasons": {
                "baseline": b_m.get("failure_reasons"),
                "candidate": c_m.get("failure_reasons"),
            },
            "avg_latency_ms": {
                "baseline": b_m.get("avg_latency_ms"),
                "candidate": c_m.get("avg_latency_ms"),
            },
            "cost": {
                "baseline": format_cost((b_m.get("token_usage") or {}).get("cost")),
                "candidate": format_cost((c_m.get("token_usage") or {}).get("cost")),
            },
        },
    }
    _write_json(json_path, payload)

    def _success_line(metrics):
        total = metrics["total"]
        ok = int(round(metrics["task_success_rate"] * total))
        return f"{format_rate(metrics['task_success_rate'])} ({ok}/{total})"

    lines = [
        f"# 可控优化实验报告（mode={mode}，{stamp}，Asia/Shanghai）",
        "",
        "这是受控对照实验，不是自进化 Agent。默认 mock；只有显式 --mode live 才会调用真实模型。",
        "",
        (
            "**重要说明：** mock 使用脚本化模型和假工具。下面的成功率、错误分类只反映评测流程与 Agent Loop，"
            "**不是 Qwen 准确率，也不能写成质量提升。**"
            if mode == "mock" else
            "**重要说明：** 本次为 live 对照，调用真实 Qwen。结果会随模型输出变化；调优集与留出集必须分开报告，"
            "不能把单次或波动范围内的差异写成稳定质量提升。"
        ),
        "调优集（tune）与留出集（holdout）分开报告；候选若依据失败案例，只针对调优集失败原因编写。"
        "holdout 只用于报告，不根据 holdout 结果改候选或改标准答案。成本无法核实时记为 unknown，未做估算。",
        "",
        "## 实验元数据",
        "",
        f"- experiment_id: `{experiment_id}`",
        f"- 采用状态: 未采用（第一版只做对照与报告，不切换生产 Prompt）",
        f"- 当前生产 Prompt: `{production['prompt_version']}`  sha256=`{production['prompt_sha256']}`",
        f"- 用例: `{cases_fp['path']}`  sha256=`{cases_fp['sha256']}`（实验前后未改）",
        f"- 基线版本: `{version_records['baseline']['version_id']}`",
        f"- 候选版本: `{version_records['candidate']['version_id']}`",
        f"- 基线配置: `{baseline['config']['path']}`  authored_by={baseline['config'].get('authored_by')}",
        f"- 候选配置: `{candidate['config']['path']}`  authored_by={candidate['config'].get('authored_by')}",
        f"- 候选针对分组: {candidate['config'].get('target_splits')}",
        f"- 候选明确不针对: {candidate['config'].get('do_not_target_splits')}",
        f"- 失败摘要: {candidate['config'].get('source_failure_summary') or '（无）'}",
        "",
        "## 对照结果",
        "",
        "| 项 | baseline | candidate |",
        "| --- | --- | --- |",
        f"| prompt_version | {baseline['config']['prompt_version']} | {candidate['config']['prompt_version']} |",
        f"| prompt_sha256 | `{baseline['config']['prompt_sha256']}` | `{candidate['config']['prompt_sha256']}` |",
        f"| tools_sha256 | `{baseline['config']['tools_sha256']}` | `{candidate['config']['tools_sha256']}` |",
        f"| Task Success Rate（全体，mock） | {_success_line(b_m)} | {_success_line(c_m)} |",
        f"| tune | {split_success_text(b_m, 'tune')} | {split_success_text(c_m, 'tune')} |",
        f"| holdout（仅报告，不据此改候选） | {split_success_text(b_m, 'holdout')} | {split_success_text(c_m, 'holdout')} |",
        f"| unspecified | {split_success_text(b_m, 'unspecified')} | {split_success_text(c_m, 'unspecified')} |",
        f"| failure_reasons | {json.dumps(b_m.get('failure_reasons'), ensure_ascii=False)} | {json.dumps(c_m.get('failure_reasons'), ensure_ascii=False)} |",
        f"| avg_latency_ms | {b_m.get('avg_latency_ms'):.1f} | {c_m.get('avg_latency_ms'):.1f} |",
        f"| cost | {format_cost((b_m.get('token_usage') or {}).get('cost'))} | {format_cost((c_m.get('token_usage') or {}).get('cost'))} |",
        f"| token usage complete | {(b_m.get('token_usage') or {}).get('usage_complete')} | {(c_m.get('token_usage') or {}).get('usage_complete')} |",
        "",
        "## 候选说明（人工编写，未自动采用）",
        "",
        candidate["config"].get("rationale") or "（配置中未写 rationale）",
        "",
        "分项评测报告：",
        f"- 基线：`{baseline['md_path']}`",
        f"- 候选：`{candidate['md_path']}`",
        "",
        "版本快照已写入 `experiments/versions/`，可用于查看或作为后续对照的可回退记录。"
        "要把候选变成默认生产配置，必须走独立的 adopt 命令并提供审核记录；第一版即使审核完整也不会改写 `tools.py`。",
        "",
    ]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def compare_experiments(
    baseline_path,
    candidate_path,
    *,
    mode: str = "mock",
    cases_path=DEFAULT_CASES_PATH,
    report_dir=DEFAULT_REPORT_DIR,
    versions_dir=DEFAULT_VERSIONS_DIR,
    registry_path=DEFAULT_REGISTRY_PATH,
    trace_path=None,
    splits=None,
) -> dict:
    mode = resolve_experiment_mode(mode)
    cases_path = Path(cases_path)
    report_dir = Path(report_dir)
    versions_dir = Path(versions_dir)
    registry_path = Path(registry_path)

    before = cases_fingerprint(cases_path)
    cases = load_cases(cases_path)
    requested_splits = resolve_requested_splits(mode, splits)
    cases = select_cases(cases, mode=mode, splits=requested_splits)
    baseline_cfg = load_experiment_config(baseline_path)
    candidate_cfg = load_experiment_config(candidate_path)
    if "holdout" in (candidate_cfg.get("target_splits") or []):
        raise ExperimentError("候选不得把 holdout 列为调优目标；holdout 只用于报告对照。")

    experiment_id = f"opt_{now_shanghai().strftime('%Y%m%d_%H%M%S')}"
    print(f"===== 优化实验 {experiment_id} mode={mode} =====")
    print(f"基线：{baseline_cfg['id']} ({baseline_cfg['prompt_version']})")
    print("----- baseline -----")
    baseline = _run_variant(
        config=baseline_cfg, cases=cases, cases_path=cases_path, mode=mode,
        report_dir=report_dir, trace_path=trace_path,
    )
    print("----- candidate -----")
    candidate = _run_variant(
        config=candidate_cfg, cases=cases, cases_path=cases_path, mode=mode,
        report_dir=report_dir, trace_path=trace_path,
    )

    after = cases_fingerprint(cases_path)
    assert_cases_unchanged(before, after)

    baseline_ver = snapshot_version(baseline_cfg, versions_dir, experiment_id=experiment_id)
    candidate_ver = snapshot_version(candidate_cfg, versions_dir, experiment_id=experiment_id)
    registry = load_registry(registry_path)
    upsert_version(registry, baseline_ver)
    upsert_version(registry, candidate_ver)
    save_registry(registry, registry_path)

    production = production_prompt_state()
    json_path, md_path = write_experiment_report(
        experiment_id=experiment_id,
        mode=mode,
        baseline=baseline,
        candidate=candidate,
        cases_fp=after,
        production=production,
        version_records={"baseline": baseline_ver, "candidate": candidate_ver},
        report_dir=report_dir,
        adopted=False,
    )
    print("===== 对照汇总（mock，不是 Qwen 准确率） =====")
    print("baseline task_success_rate:", baseline["metrics"]["task_success_rate"])
    print("candidate task_success_rate:", candidate["metrics"]["task_success_rate"])
    print("tune:", split_success_text(baseline["metrics"], "tune"), "->",
          split_success_text(candidate["metrics"], "tune"))
    print("holdout（仅报告）:", split_success_text(baseline["metrics"], "holdout"), "->",
          split_success_text(candidate["metrics"], "holdout"))
    print("cost:", format_cost((baseline["metrics"].get("token_usage") or {}).get("cost")),
          format_cost((candidate["metrics"].get("token_usage") or {}).get("cost")))
    print("未采用候选。生产 Prompt 仍是:", production["prompt_version"])
    print("实验报告：", json_path, md_path)
    return {
        "experiment_id": experiment_id,
        "mode": mode,
        "adopted": False,
        "baseline": baseline,
        "candidate": candidate,
        "json_path": str(json_path),
        "md_path": str(md_path),
        "versions": {"baseline": baseline_ver, "candidate": candidate_ver},
        "cases": after,
        "production": production,
    }


def _validate_review_record(*, reviewer: str | None, report_path, rationale: str | None) -> Path:
    if not reviewer or not str(reviewer).strip():
        raise AdoptionRejected("采用失败：缺少审核人（--reviewer）。未审核不能采用。")
    if not rationale or not str(rationale).strip():
        raise AdoptionRejected("采用失败：缺少审核理由（--rationale）。未审核不能采用。")
    if not report_path:
        raise AdoptionRejected("采用失败：缺少对照报告路径（--report）。未审核不能采用。")
    path = Path(report_path)
    if not path.exists():
        raise AdoptionRejected(f"采用失败：对照报告不存在：{path}")
    return path


def adopt_candidate(
    candidate,
    *,
    reviewer: str | None,
    report_path,
    rationale: str | None,
    apply_production: bool = False,
    registry_path=DEFAULT_REGISTRY_PATH,
    versions_dir=DEFAULT_VERSIONS_DIR,
) -> dict:
    """记录一次人工审核。第一版即使审核完整，也不会改写 tools.py 里的生产 Prompt。"""
    report = _validate_review_record(reviewer=reviewer, report_path=report_path, rationale=rationale)

    if isinstance(candidate, dict) and candidate.get("prompt"):
        cfg = candidate
    else:
        cand_path = Path(candidate)
        if cand_path.exists() and cand_path.suffix == ".json" and "versions" not in cand_path.parts:
            cfg = load_experiment_config(cand_path)
        else:
            cfg = load_stored_version(str(candidate), versions_dir=versions_dir)

    production_before = production_prompt_state()
    record = {
        "status": "reviewed_not_applied",
        "reviewer": str(reviewer).strip(),
        "rationale": str(rationale).strip(),
        "report_path": str(report),
        "reviewed_at": now_shanghai().isoformat(timespec="seconds"),
        "timezone": "Asia/Shanghai",
        "candidate_id": cfg.get("id"),
        "candidate_prompt_version": cfg.get("prompt_version"),
        "candidate_prompt_sha256": cfg.get("prompt_sha256") or sha256_text(cfg["prompt"]),
        "apply_production_requested": bool(apply_production),
        "production_prompt_version_before": production_before["prompt_version"],
        "production_prompt_sha256_before": production_before["prompt_sha256"],
        "applied": False,
    }
    if apply_production:
        # 第一版明确拒绝写生产配置；留下审核记录，便于以后在授权下再做切换。
        record["status"] = "rejected_apply_production"
        registry = load_registry(registry_path)
        registry["adoptions"].append(record)
        save_registry(registry, registry_path)
        production_after = production_prompt_state()
        if production_after != production_before:
            raise RuntimeError("采用过程意外改动了生产 Prompt，已中止。")
        raise AdoptionRejected(
            "审核记录已保存，但第一版不会把候选写入 tools.py 的默认 SYSTEM_PROMPT。"
            "如需切换生产配置，必须在人工确认后另做代码改动，并保留可回退版本。"
        )

    registry = load_registry(registry_path)
    registry["adoptions"].append(record)
    save_registry(registry, registry_path)
    production_after = production_prompt_state()
    if production_after != production_before:
        raise RuntimeError("采用过程意外改动了生产 Prompt，已中止。")
    record["production_prompt_version_after"] = production_after["prompt_version"]
    return record


def list_versions(registry_path=DEFAULT_REGISTRY_PATH) -> list[dict]:
    return list(load_registry(registry_path).get("versions") or [])


def main(argv=None) -> dict | list | None:
    parser = argparse.ArgumentParser(
        description="ResearchPilot 可控优化实验（默认 mock；只有显式 --mode live 才调用真实模型，不自动采用）"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cmp = sub.add_parser("compare", help="在固定测试集上对照 baseline 与候选（默认 mock）")
    cmp.add_argument("--baseline", default=str(DEFAULT_BASELINE_CONFIG))
    cmp.add_argument("--candidate", default=str(DEFAULT_CANDIDATE_CONFIG))
    cmp.add_argument("--mode", default="mock", help="默认 mock。只有显式 --mode live 才会调用真实模型")
    cmp.add_argument("--cases", default=str(DEFAULT_CASES_PATH))
    cmp.add_argument("--report-dir", default=str(DEFAULT_REPORT_DIR))
    cmp.add_argument("--versions-dir", default=str(DEFAULT_VERSIONS_DIR))
    cmp.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    cmp.add_argument("--trace-path", default=None)
    cmp.add_argument(
        "--splits", default=None,
        help="逗号分隔的分组。mock 默认全部；live 默认 tune,holdout。传入 all 表示不按 split 过滤",
    )

    adp = sub.add_parser("adopt", help="记录人工审核；第一版不会切换生产 Prompt")
    adp.add_argument("--candidate", required=True, help="候选配置文件或 versions 下的 version_id")
    adp.add_argument("--reviewer", default=None)
    adp.add_argument("--report", default=None, help="对照报告路径")
    adp.add_argument("--rationale", default=None)
    adp.add_argument(
        "--apply-production",
        action="store_true",
        help="即使提供了完整审核记录，第一版也会拒绝真正改写生产 Prompt",
    )
    adp.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    adp.add_argument("--versions-dir", default=str(DEFAULT_VERSIONS_DIR))

    lst = sub.add_parser("list-versions", help="列出已入库的基线/候选版本快照")
    lst.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))

    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare_experiments(
            args.baseline,
            args.candidate,
            mode=args.mode,
            cases_path=args.cases,
            report_dir=args.report_dir,
            versions_dir=args.versions_dir,
            registry_path=args.registry,
            trace_path=args.trace_path,
            splits=args.splits,
        )
    if args.command == "adopt":
        record = adopt_candidate(
            args.candidate,
            reviewer=args.reviewer,
            report_path=args.report,
            rationale=args.rationale,
            apply_production=args.apply_production,
            registry_path=args.registry,
            versions_dir=args.versions_dir,
        )
        print("已记录审核，但未采用为生产配置：", json.dumps(record, ensure_ascii=False))
        return record
    if args.command == "list-versions":
        items = list_versions(args.registry)
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return items
    raise SystemExit(f"未知命令：{args.command}")


if __name__ == "__main__":
    main()
