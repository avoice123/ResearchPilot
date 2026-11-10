"""命令行导入真实实验 CSV。

    python import_results.py <csv> [<csv> ...] [--task mnist|santafe] [--condition SNR20dB]

数据库路径由 DB_PATH 决定（默认 research_pilot.db）。重复导入同一文件只会显示 skipped。
"""
import argparse
import sys

from csv_importer import UnsupportedCSVError, import_results_csv
from db import get_db_path, init_db


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="导入实验结果 CSV 到 experiment_results 表")
    parser.add_argument("files", nargs="+", help="一个或多个 CSV 文件路径")
    parser.add_argument("--task", choices=["mnist", "santafe"], default=None, help="不填则按表头自动识别")
    parser.add_argument("--condition", default=None,
                        help="实验条件，例如 SNR20dB 或 clean；Santa Fe 文件不填时从路径推断")
    args = parser.parse_args(argv)

    init_db()
    print(f"数据库: {get_db_path()}")
    exit_code = 0
    for path in args.files:
        try:
            summary = import_results_csv(path, task=args.task, condition=args.condition)
        except FileNotFoundError:
            print(f"[失败] {path}: 文件不存在")
            exit_code = 1
            continue
        except UnsupportedCSVError as exc:
            print(f"[失败] {exc}")
            exit_code = 1
            continue
        print(f"[完成] {path}\n  格式={summary['format']} task={summary['task']} "
              f"条件={summary['conditions']}\n  解析 {summary['parsed']} 行，"
              f"新增 {summary['inserted']} 行，跳过重复 {summary['skipped_duplicates']} 行")
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
