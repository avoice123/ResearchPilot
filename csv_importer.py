"""把真实实验输出的 CSV 解析成 experiment_results 长表的行（只用标准库 csv）。

支持的格式（按表头自动识别）：
  mnist_fixed_delay   Nv,ThetaPs,MaskedIntensityPct,DirectIntensityPct,MaskedIQPct,DirectIQPct,...
                      MNIST 分类准确率（%），condition = masked / direct，readout Intensity -> I
  santafe_split_summary
                      Nv,theta_ps,[bits],[n_masks],I_val_mean,I_val_std,I_test_mean,...,IQ_test_std
                      Santa Fe NMSE 汇总（quantization_* /summary.csv、comparison_8bit.csv 等）
  santafe_readout_summary
                      [Nv,theta_ps],readout,...,val_mean|validation_mean,val_std,test_mean,test_std
                      （没有 Nv/theta_ps 列时从路径 ..._Nv50_theta350 推断）
  santafe_noise_summary
                      Nv,theta_ps,...,I_mean,I_std,IQ_mean,IQ_std,[I_test_mean,...]
                      fixedT_noise_summary.csv / paper_noise_summary.csv / SantaFe_Nv_fixedT_scan.csv；
                      I_mean 是验证集 NMSE（与同目录 per_mask 的 I_validation_NMSE 均值一致）
任何不认识的格式都会抛出 UnsupportedCSVError，并说明原因（例如 per_mask 原始数据、ACF 相关性分析）。
"""
import csv
import math
import re
from pathlib import Path


class UnsupportedCSVError(ValueError):
    """CSV 格式无法识别或不属于任务性能结果。"""


# ---------------------------------- 工具函数 ----------------------------------
def _num(value: str, column: str, row_no: int) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise UnsupportedCSVError(f"第 {row_no} 行列 {column} 不是数字: {value!r}") from None
    return x


def _opt_num(row: dict, column: str | None, row_no: int):
    if not column or column not in row or row[column] in ("", None):
        return None
    x = _num(row[column], column, row_no)
    return None if math.isnan(x) else x


def _bits_label(value: str) -> str:
    v = str(value).strip()
    if v.lower() in ("inf", "+inf", "infinity"):
        return "Inf"
    x = float(v)
    if math.isinf(x):
        return "Inf"
    return str(int(x)) if x.is_integer() else v


def detect_noise_condition(path: str | Path) -> str | None:
    """从路径推断噪声条件：..._SNR20dB -> SNR20dB，..._clean -> clean。"""
    text = str(path).replace("\\", "/")
    m = re.search(r"SNR[_-]?(\d+(?:[p.]\d+)?)\s*dB", text, re.IGNORECASE)
    if m:
        return f"SNR{m.group(1).replace('p', '.')}dB"
    if re.search(r"(^|[/_\-])clean([/_\-.]|$)", text, re.IGNORECASE):
        return "clean"
    return None


def join_condition(*parts) -> str:
    return ";".join(str(p).strip() for p in parts if p not in (None, "") and str(p).strip())


def _int(value: float, column: str, row_no: int) -> int:
    if not float(value).is_integer():
        raise UnsupportedCSVError(f"第 {row_no} 行列 {column} 应为整数: {value}")
    return int(value)


# ---------------------------------- 各种格式 ----------------------------------
MNIST_COLUMNS = {
    "MaskedIntensityPct": ("I", "masked"),
    "DirectIntensityPct": ("I", "direct"),
    "MaskedIQPct": ("IQ", "masked"),
    "DirectIQPct": ("IQ", "direct"),
}


def _parse_mnist(rows, header, source, user_condition):
    out = []
    for row_no, row in rows:
        nv = _int(_num(row["Nv"], "Nv", row_no), "Nv", row_no)
        theta = _num(row["ThetaPs"], "ThetaPs", row_no)
        for column, (readout, mode) in MNIST_COLUMNS.items():
            value = _opt_num(row, column, row_no)
            if value is None:
                continue
            out.append({"task": "mnist", "nv": nv, "theta_ps": theta,
                        "condition": join_condition(user_condition, mode), "readout": readout,
                        "split": None, "metric": "accuracy_pct", "mean": value, "std": None,
                        "n_seeds": None, "source_file": source, "source_row": row_no})
    return out


_SPLIT_COL = re.compile(r"^(I|IQ)_(val|test)(_expanded)?_mean$")


def _parse_santafe_split(rows, header, source, user_condition):
    targets = [(c, *_SPLIT_COL.match(c).groups()) for c in header if _SPLIT_COL.match(c)]
    out = []
    for row_no, row in rows:
        nv = _int(_num(row["Nv"], "Nv", row_no), "Nv", row_no)
        theta = _num(row["theta_ps"], "theta_ps", row_no)
        if "process_noise" in row and row["process_noise"] not in ("", None):
            # comparison_8bit.csv：同一文件里同时有无噪声和有过程噪声的行，
            # 文字列 condition（"No noise" 等）只是说明，噪声条件以 process_noise 为准
            noisy = _num(row["process_noise"], "process_noise", row_no) != 0
            parts = [(user_condition if user_condition and user_condition != "clean" else "process_noise")
                     if noisy else "clean"]
        else:
            parts = [user_condition]
            if "condition" in row and row["condition"]:
                parts.append(row["condition"])
        if "bits" in row and row["bits"] not in ("", None):
            parts.append(f"bits={_bits_label(row['bits'])}")
        condition = join_condition(*parts)
        n_seeds = _opt_num(row, "n_masks", row_no)
        for column, readout, split, expanded in targets:
            mean = _opt_num(row, column, row_no)
            if mean is None:
                continue
            out.append({"task": "santafe", "nv": nv, "theta_ps": theta, "condition": condition,
                        "readout": readout, "split": split,
                        "metric": "nmse_expanded" if expanded else "nmse", "mean": mean,
                        "std": _opt_num(row, column[:-5] + "_std", row_no),
                        "n_seeds": int(n_seeds) if n_seeds is not None else None,
                        "source_file": source, "source_row": row_no})
    return out


def _noise_case_label(value: str) -> str:
    v = value.strip()
    m = re.search(r"snr[_-]?(\d+(?:[p.]\d+)?)\s*db", v, re.IGNORECASE)
    if m:
        return f"SNR{m.group(1).replace('p', '.')}dB"
    return v


def _parse_santafe_val_test(rows, header, source, user_condition):
    """I_mean/IQ_mean 为验证集 NMSE 均值（已用同目录 per_mask 文件核对），I_test_mean/IQ_test_mean 为测试集。"""
    n_col = next((c for c in ("masks_completed", "n_masks") if c in header), None)
    out = []
    for row_no, row in rows:
        nv = _int(_num(row["Nv"], "Nv", row_no), "Nv", row_no)
        theta = _num(row["theta_ps"], "theta_ps", row_no)
        parts = [user_condition]
        if row.get("noise_case"):
            parts = [_noise_case_label(row["noise_case"])]  # 文件自带的噪声标签比路径更准确
        elif row.get("noise_level") not in (None, ""):
            parts.append(f"noise_level={row['noise_level']}")
        condition = join_condition(*parts)
        n_seeds = _opt_num(row, n_col, row_no)
        for readout in ("I", "IQ"):
            for split, mean_col, std_col in (("val", f"{readout}_mean", f"{readout}_std"),
                                             ("test", f"{readout}_test_mean", f"{readout}_test_std")):
                mean = _opt_num(row, mean_col, row_no)
                if mean is None:
                    continue
                out.append({"task": "santafe", "nv": nv, "theta_ps": theta, "condition": condition,
                            "readout": readout, "split": split, "metric": "nmse", "mean": mean,
                            "std": _opt_num(row, std_col, row_no),
                            "n_seeds": int(n_seeds) if n_seeds is not None else None,
                            "source_file": source, "source_row": row_no})
    return out


def _nv_theta_from_path(path: str):
    m_nv = re.search(r"Nv[_-]?(\d+)", path)
    m_th = re.search(r"theta[_-]?(\d+(?:\.\d+)?)(?:ps)?", path, re.IGNORECASE)
    return (int(m_nv.group(1)) if m_nv else None, float(m_th.group(1)) if m_th else None)


def _parse_santafe_readout(rows, header, source, user_condition):
    val_col = "val_mean" if "val_mean" in header else "validation_mean"
    val_std = "val_std" if "val_std" in header else "validation_std"
    n_col = "masks" if "masks" in header else None
    path_nv, path_theta = _nv_theta_from_path(source)
    out = []
    for row_no, row in rows:
        if "Nv" in row and "theta_ps" in row:
            nv = _int(_num(row["Nv"], "Nv", row_no), "Nv", row_no)
            theta = _num(row["theta_ps"], "theta_ps", row_no)
        elif path_nv is not None and path_theta is not None:
            nv, theta = path_nv, path_theta  # 例如 .../SantaFe_readout_ablation_Nv50_theta350/readout_summary.csv
        else:
            raise UnsupportedCSVError("读出汇总文件缺少 Nv / theta_ps 列，且无法从路径推断")
        n_seeds = _opt_num(row, n_col, row_no)
        for split, mean_col, std_col in (("val", val_col, val_std), ("test", "test_mean", "test_std")):
            mean = _opt_num(row, mean_col, row_no)
            if mean is None:
                continue
            out.append({"task": "santafe", "nv": nv, "theta_ps": theta, "condition": user_condition or "",
                        "readout": row["readout"].strip(), "split": split, "metric": "nmse", "mean": mean,
                        "std": _opt_num(row, std_col, row_no),
                        "n_seeds": int(n_seeds) if n_seeds is not None else None,
                        "source_file": source, "source_row": row_no})
    return out


# 被识别但明确拒绝的文件：给出原因和建议
_REJECT_RULES = [
    (lambda h, n: {"lag_ps", "acf"} <= h or {"lag_ps", "acf_mean"} <= h or "temporal_acf" in h
     or "temporal_acf_mean" in h or "C10_mean" in h or "C_own_mean" in h or "pulse_width_ps" in h,
     "这是 ACF / 相关性 / 脉冲分析输出，不是任务性能结果，暂不导入。"),
    (lambda h, n: "lambda" in h and any(c.endswith("_validation_NMSE") for c in h) and "mask" not in h,
     "这是正则化 lambda 曲线，不是汇总结果；请导入同目录的 summary 文件。"),
    (lambda h, n: "mask" in h or "noise_repeat" in h or "noise_replicate" in h,
     "这是逐 mask / 逐次重复的原始数据（per_mask / per_case）；请导入同目录的 summary.csv 汇总文件。"),
    (lambda h, n: any("difference" in c or c.startswith("paired_") for c in h),
     "这是配对差值统计（paired_*），不是单个读出的结果，暂不导入。"),
]


def detect_format(header: list[str], filename: str = "") -> str:
    h = set(header)
    if {"Nv", "ThetaPs"} <= h and set(MNIST_COLUMNS) & h:
        return "mnist_fixed_delay"
    for rule, message in _REJECT_RULES:
        if rule(h, filename):
            raise UnsupportedCSVError(f"{filename}: {message}")
    if {"Nv", "theta_ps"} <= h and any(c in h for c in ("I_val_mean", "IQ_val_mean")):
        return "santafe_split_summary"
    if {"readout", "test_mean"} <= h and ({"val_mean"} & h or {"validation_mean"} & h):
        return "santafe_readout_summary"
    if {"Nv", "theta_ps", "I_mean", "IQ_mean"} <= h:
        return "santafe_noise_summary"
    raise UnsupportedCSVError(
        f"{filename}: 无法识别的 CSV 格式。支持：MNIST 汇总（Nv,ThetaPs,MaskedIntensityPct,...）、"
        "Santa Fe 汇总（Nv,theta_ps,I_val_mean,...,IQ_test_mean 或 I_mean,IQ_mean,I_test_mean）、"
        f"Santa Fe 读出汇总（readout,val_mean,test_mean）。当前表头: {','.join(header[:12])}")


_PARSERS = {
    "mnist_fixed_delay": ("mnist", _parse_mnist),
    "santafe_split_summary": ("santafe", _parse_santafe_split),
    "santafe_readout_summary": ("santafe", _parse_santafe_readout),
    "santafe_noise_summary": ("santafe", _parse_santafe_val_test),
}


def parse_results_csv(path: str | Path, task: str | None = None, condition: str | None = None) -> tuple[str, list[dict]]:
    """解析一个 CSV，返回 (格式名, 结果行列表)。

    condition 不传时，Santa Fe 文件会从路径推断 SNR20dB / clean；显式传入则以传入为准。
    """
    path = Path(path)
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        header = [c.strip() for c in (reader.fieldnames or [])]
        if not header:
            raise UnsupportedCSVError(f"{path.name}: 文件为空或没有表头")
        reader.fieldnames = header
        rows = [(i, {k: (v.strip() if isinstance(v, str) else v) for k, v in r.items()})
                for i, r in enumerate(reader, start=2)]  # 行号与 Excel 一致（表头是第 1 行）
    fmt = detect_format(header, path.name)
    expected_task, parser = _PARSERS[fmt]
    if task and task.lower() != expected_task:
        raise UnsupportedCSVError(f"{path.name} 是 {expected_task} 格式，与指定的 task={task} 不一致")
    if not rows:
        raise UnsupportedCSVError(f"{path.name}: 没有数据行")
    if condition is None and expected_task == "santafe":
        condition = detect_noise_condition(path)
    results = parser(rows, header, str(path.resolve()), condition)
    if not results:
        raise UnsupportedCSVError(f"{path.name}: 没有解析出任何数值")
    return fmt, results


def import_results_csv(path: str | Path, task: str | None = None, condition: str | None = None,
                       db_path: str | None = None) -> dict:
    """解析并写入数据库，返回导入摘要。重复导入会被跳过（幂等）。"""
    from results import insert_results  # 延迟导入，避免循环依赖

    fmt, rows = parse_results_csv(path, task=task, condition=condition)
    inserted, skipped = insert_results(rows, db_path=db_path)
    return {"file": str(Path(path).resolve()), "format": fmt, "task": rows[0]["task"],
            "conditions": sorted({r["condition"] for r in rows}),
            "parsed": len(rows), "inserted": inserted, "skipped_duplicates": skipped}
