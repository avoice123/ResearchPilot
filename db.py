import logging
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from config import get_settings
from models import Experiment

logger = logging.getLogger(__name__)

# 明确列出列名，避免 SELECT * 在表结构变化时悄悄错位
_COLUMNS = "id, KF, KINJ, ACC_I, ACC_IQ, ACC_P, state_file, result_file, created_at"


def row_to_experiment(row:tuple)->Experiment:
    experiment=Experiment(row[0],row[1],row[2],row[3],row[4],row[5],row[6],row[7],row[8])
    return experiment


def get_db_path() -> str:
    """每次调用时读取 DB_PATH（默认相对路径 research_pilot.db，与原来一致）。"""
    return get_settings().db_path


@contextmanager
def get_connection(db_path: str | None = None):
    """统一管理连接：正常结束提交，出错回滚，无论如何都关闭连接。

    原来每个函数手写 connect/close，一旦中途抛异常连接就不会关闭。
    """
    path = db_path or get_db_path()
    if path != ":memory:":
        parent = Path(path).parent
        if str(parent) not in ("", "."):
            parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def create_table()->None:
    sql = """
          CREATE TABLE IF NOT EXISTS experiments
          (
              id          INTEGER PRIMARY KEY AUTOINCREMENT,
              KF          REAL,
              KINJ        REAL,
              ACC_I       REAL,
              ACC_IQ      REAL,
              ACC_P       REAL,
              state_file  TEXT,
              result_file TEXT,
              created_at  TEXT
          );"""
    with get_connection() as conn:
        conn.execute(sql)


def init_db() -> None:
    """应用启动时调用的数据库初始化入口（幂等，可重复执行）。"""
    create_table()
    from results import create_results_table  # 延迟导入：results 依赖本模块的 get_connection
    create_results_table()


def insert_experiment(merged_data,state_file,result_file)->int:
    check_sql = "SELECT id FROM experiments WHERE KF = ? and KINJ = ?"
    sql = """
            INSERT INTO experiments
            ( KF, KINJ, ACC_I,ACC_IQ,ACC_P,state_file,result_file,created_at)
            VALUES(?,?,?,?,?,?,?,?)
            """
    with get_connection() as conn:
        existing = conn.execute(check_sql, (merged_data["KF"], merged_data["KINJ"])).fetchone()
        if existing is not None:
            logger.info("Experiment already exists, id=%s", existing[0])
            return existing[0]
        created_at = datetime.now().isoformat(timespec="seconds")
        cursor = conn.execute(sql, (merged_data["KF"], merged_data["KINJ"], merged_data["ACC_I"],
                                    merged_data["ACC_IQ"], merged_data["ACC_P"],
                                    state_file, result_file, created_at))
        return cursor.lastrowid


def find_experiment_by_id(experiment_id:int)->Experiment|None:
    with get_connection() as conn:
        row = conn.execute(f"SELECT {_COLUMNS} FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
    return None if row is None else row_to_experiment(row)


def find_all_experiments()->list[Experiment]:
    with get_connection() as conn:
        rows = conn.execute(f"SELECT {_COLUMNS} FROM experiments ORDER BY id").fetchall()
    return [row_to_experiment(row) for row in rows]


def find_experiment_by_params(kf:float, kinj:float)->Experiment|None:
    with get_connection() as conn:
        row = conn.execute(f"SELECT {_COLUMNS} FROM experiments WHERE KF = ? and KINJ = ?", (kf, kinj)).fetchone()
    return None if row is None else row_to_experiment(row)


if __name__ == "__main__":
    init_db()
    print(f"数据库已初始化: {Path(get_db_path()).resolve()}")
