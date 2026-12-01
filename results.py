"""长表（tidy）形式的实验结果：一行 = 一个 (任务, 参数, 条件, 读出方式, 数据划分, 指标) 的数值。

    task       mnist / santafe
    nv         虚拟节点数 Nv
    theta_ps   节点间隔 theta（ps）
    condition  实验条件，多个部分用 ';' 连接，如 "masked"、"SNR20dB;bits=8"、"clean;bits=Inf"
    readout    I / IQ（也允许 A、I_A 等其他读出名）
    split      val / test；文件没有区分时为空
    metric     accuracy_pct（越高越好）/ nmse（越低越好）
    mean, std, n_seeds  均值、标准差、mask/seed 数量（文件没有时为空）

唯一约束 (task, nv, theta_ps, condition, readout, split, metric)：同一个测量值只保存一次，
重复导入同一个文件（或另一个文件里的同一组数据）会被跳过，而不是产生重复行。
"""
import os
import sqlite3
from datetime import datetime
from pathlib import Path

from db import get_connection

# 结果查询默认库：与 experiments 目录库（DB_PATH / research_pilot.db）分开，避免串库。
DEFAULT_RESULTS_DB = "data/results_demo.db"


def experiment_results_row_count(db_path: str) -> int | None:
    """只读探测：文件不存在或没有 experiment_results 表时返回 None。不建文件、不建表。"""
    path = Path(db_path)
    if not path.is_file():
        return None
    try:
        uri = f"file:{path.as_posix()}?mode=ro"
        with sqlite3.connect(uri, uri=True) as conn:
            has = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='experiment_results'"
            ).fetchone()
            if not has:
                return None
            return int(conn.execute("SELECT COUNT(*) FROM experiment_results").fetchone()[0])
    except sqlite3.Error:
        return None


def resolve_results_db_path() -> str:
    """给实验结果查询工具选库，不改变 experiments 所用的 DB_PATH。

    优先级：
    1. 显式 RESULTS_DB_PATH
    2. 若测试或用户显式设置了 DB_PATH，沿用该路径（保持测试隔离，不跳到演示库）
    3. 未设置 DB_PATH 时，若 data/results_demo.db 已有结果行，则用它
    4. 否则回退到 DB_PATH 的默认值
    """
    explicit = (os.getenv("RESULTS_DB_PATH") or "").strip()
    if explicit:
        return explicit
    if os.getenv("DB_PATH") is not None:
        from config import get_settings
        return get_settings().db_path
    rows = experiment_results_row_count(DEFAULT_RESULTS_DB)
    if rows and rows > 0:
        return DEFAULT_RESULTS_DB
    from config import get_settings
    return get_settings().db_path


# 指标方向：True = 越大越好。“最佳”查询和 I/IQ 对比都依赖这张表。
METRIC_HIGHER_IS_BETTER = {
    "accuracy_pct": True,
    "nmse": False,
    "nmse_expanded": False,  # 扩展 lambda 网格后的 NMSE（量化实验输出）
}

RESULT_FIELDS = ("task", "nv", "theta_ps", "condition", "readout", "split", "metric",
                 "mean", "std", "n_seeds", "source_file", "source_row")

CREATE_SQL = """
CREATE TABLE IF NOT EXISTS experiment_results (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    task        TEXT    NOT NULL,
    nv          INTEGER NOT NULL,
    theta_ps    REAL    NOT NULL,
    condition   TEXT    NOT NULL DEFAULT '',
    readout     TEXT    NOT NULL,
    split       TEXT    NOT NULL DEFAULT '',
    metric      TEXT    NOT NULL,
    mean        REAL    NOT NULL,
    std         REAL,
    n_seeds     INTEGER,
    source_file TEXT    NOT NULL,
    source_row  INTEGER NOT NULL,
    created_at  TEXT    NOT NULL,
    UNIQUE (task, nv, theta_ps, condition, readout, split, metric)
)
"""


def create_results_table(db_path: str | None = None) -> None:
    with get_connection(db_path) as conn:
        conn.execute(CREATE_SQL)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_results_lookup "
                     "ON experiment_results (task, nv, theta_ps, metric)")


def higher_is_better(metric: str) -> bool:
    if metric not in METRIC_HIGHER_IS_BETTER:
        raise ValueError(f"未知指标 {metric!r}，无法判断优劣方向；已知指标: {sorted(METRIC_HIGHER_IS_BETTER)}")
    return METRIC_HIGHER_IS_BETTER[metric]


def insert_results(rows: list[dict], db_path: str | None = None) -> tuple[int, int]:
    """插入多行结果，返回 (新增行数, 跳过的重复行数)。整个文件在一个事务里完成。"""
    created_at = datetime.now().isoformat(timespec="seconds")
    sql = ("INSERT OR IGNORE INTO experiment_results "
           f"({', '.join(RESULT_FIELDS)}, created_at) VALUES ({', '.join('?' * (len(RESULT_FIELDS) + 1))})")
    inserted = 0
    with get_connection(db_path) as conn:
        for row in rows:
            values = [row.get(f) for f in RESULT_FIELDS]
            values[RESULT_FIELDS.index("condition")] = row.get("condition") or ""
            values[RESULT_FIELDS.index("split")] = row.get("split") or ""
            cursor = conn.execute(sql, (*values, created_at))
            inserted += cursor.rowcount
    return inserted, len(rows) - inserted


def _row_to_dict(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["split"] = d["split"] or None
    return d


def condition_matches(stored: str, wanted: str | None) -> bool:
    """wanted 的每一部分都出现在 stored 里就算匹配（不区分大小写、不要求顺序）。

    例："SNR20dB;bits=8" 匹配 "snr20db;bits=8"，"bits=8" 也匹配它；"masked" 不匹配 "direct"。
    """
    if not wanted:
        return True
    have = {p.strip().lower() for p in (stored or "").split(";") if p.strip()}
    need = {p.strip().lower() for p in wanted.replace(",", ";").split(";") if p.strip()}
    return need <= have


def query_results(task=None, nv=None, theta_ps=None, readout=None, condition=None,
                  metric=None, split=None, limit: int = 500, db_path: str | None = None) -> list[dict]:
    clauses, params = [], []
    for column, value in (("task", task), ("nv", nv), ("readout", readout), ("metric", metric)):
        if value is not None:
            clauses.append(f"{column} = ?" + (" COLLATE NOCASE" if isinstance(value, str) else ""))
            params.append(value)
    if theta_ps is not None:
        clauses.append("ABS(theta_ps - ?) < 1e-6")
        params.append(float(theta_ps))
    if split is not None:
        clauses.append("split = ? COLLATE NOCASE")
        params.append(split)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (f"SELECT id, {', '.join(RESULT_FIELDS)}, created_at FROM experiment_results {where} "
           "ORDER BY task, nv, theta_ps, condition, metric, split, readout")
    with get_connection(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = [_row_to_dict(r) for r in conn.execute(sql, params).fetchall()]
    rows = [r for r in rows if condition_matches(r["condition"], condition)]
    return rows[:limit]


def compare_iq(task: str, nv: int, theta_ps: float | None = None, condition: str | None = None,
               metric: str | None = None, split: str | None = None, db_path: str | None = None) -> list[dict]:
    """同一组 (theta, 条件, 指标, 划分) 下比较 I 与 IQ。

    theta_ps / condition / split 都可以不给：不给时返回该 Nv 下所有能配成 I/IQ 对的结果，
    每一对的 theta_ps 取自数据本身。

    improvement = IQ 相对 I 变好的量（正数表示 IQ 更好）：
      越高越好的指标：improvement = IQ - I
      越低越好的指标：improvement = I - IQ，relative_improvement_pct = (I - IQ) / I * 100
    """
    rows = query_results(task=task, nv=nv, theta_ps=theta_ps, condition=condition, metric=metric, split=split,
                         limit=100000, db_path=db_path)
    groups: dict[tuple, dict] = {}
    for r in rows:
        if r["readout"].upper() not in ("I", "IQ"):
            continue
        key = (r["theta_ps"], r["condition"], r["metric"], r["split"])
        groups.setdefault(key, {})[r["readout"].upper()] = r
    out = []
    for (theta, cond, met, spl), pair in groups.items():
        if "I" not in pair or "IQ" not in pair:
            continue
        i_val, iq_val = pair["I"]["mean"], pair["IQ"]["mean"]
        better_high = higher_is_better(met)
        improvement = (iq_val - i_val) if better_high else (i_val - iq_val)
        out.append({
            "task": task, "nv": nv, "theta_ps": theta, "condition": cond, "metric": met, "split": spl,
            "higher_is_better": better_high,
            "I": i_val, "IQ": iq_val, "I_std": pair["I"]["std"], "IQ_std": pair["IQ"]["std"],
            "improvement": round(improvement, 10),
            "relative_improvement_pct": (round(improvement / abs(i_val) * 100, 6) if i_val else None),
            "iq_better": improvement > 0,
            "unit": "percentage points" if met == "accuracy_pct" else met,
        })
    return out


def available_values(task: str, nv: int | None = None, metric: str | None = None,
                     max_items: int = 30, db_path: str | None = None) -> dict:
    """查询为空时告诉调用方“库里实际有什么”：该任务的全部 Nv，以及该 Nv（若存在）下的 theta、条件、划分。

    nv 不给或库里没有这个 nv 时，theta/条件/划分按整个任务统计（scope 字段说明统计范围）。
    每个列表最多 max_items 项。
    """
    rows = query_results(task=task, metric=metric, limit=1000000, db_path=db_path)
    out: dict = {"nv": sorted({r["nv"] for r in rows})[:max_items]}
    scoped = [r for r in rows if nv is not None and r["nv"] == int(nv)]
    if scoped:
        out["scope"] = f"task={task}, nv={int(nv)}"
    else:
        scoped = rows
        out["scope"] = f"task={task}"
    out["theta_ps"] = sorted({r["theta_ps"] for r in scoped})[:max_items]
    out["condition"] = sorted({r["condition"] for r in scoped})[:max_items]
    out["split"] = sorted({r["split"] for r in scoped if r["split"]})
    out["readout"] = sorted({r["readout"] for r in scoped})
    return out


def best_results(task: str, metric: str, readout: str | None = None, condition: str | None = None,
                 split: str | None = None, top_k: int = 1, db_path: str | None = None) -> list[dict]:
    """按指标方向排序后取前 top_k 行（accuracy 取最大，nmse 取最小）。"""
    better_high = higher_is_better(metric)
    rows = query_results(task=task, metric=metric, readout=readout, condition=condition, split=split,
                         limit=100000, db_path=db_path)
    rows.sort(key=lambda r: r["mean"], reverse=better_high)
    return rows[:top_k]
