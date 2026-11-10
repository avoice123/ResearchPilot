"""快速查看一个实验结果 CSV（不写数据库）：识别格式，并按条件列出 I 与 IQ 的对比。

    python analyze_experiment.py <csv> [--condition SNR20dB]

原来的占位函数 analyze_experiment(csv_path) 只检查 xx/yy/zz 列，项目中没有任何地方调用它；
现在保留同名函数，改为调用新的 CSV 解析器并返回 I/IQ 对比。
"""
import argparse
from collections import defaultdict

from csv_importer import parse_results_csv
from results import higher_is_better


def analyze_experiment(csv_path, condition=None) -> list[dict]:
    fmt, rows = parse_results_csv(csv_path, condition=condition)
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["task"], r["nv"], r["theta_ps"], r["condition"], r["metric"], r["split"])][r["readout"]] = r["mean"]
    out = []
    for (task, nv, theta, cond, metric, split), values in sorted(groups.items(), key=lambda kv: str(kv[0])):
        if "I" in values and "IQ" in values:
            diff = values["IQ"] - values["I"] if higher_is_better(metric) else values["I"] - values["IQ"]
            out.append({"format": fmt, "task": task, "nv": nv, "theta_ps": theta, "condition": cond,
                        "metric": metric, "split": split, "I": values["I"], "IQ": values["IQ"],
                        "iq_improvement": diff})
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description="查看实验结果 CSV 中 I 与 IQ 的对比（不写数据库）")
    parser.add_argument("csv_path")
    parser.add_argument("--condition", default=None)
    args = parser.parse_args(argv)
    for row in analyze_experiment(args.csv_path, args.condition):
        split = row["split"] or "-"
        print(f"{row['task']:8} Nv={row['nv']:<5} theta={row['theta_ps']:g}ps {row['condition']:<20} "
              f"{row['metric']:<13} {split:<5} I={row['I']:.6g} IQ={row['IQ']:.6g} "
              f"IQ改善={row['iq_improvement']:+.6g}")


if __name__ == "__main__":
    main()
