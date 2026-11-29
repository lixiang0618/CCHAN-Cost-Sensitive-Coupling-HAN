"""Summarize verified completed groups without exposing private fold files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


FIELDS = ("accuracy", "precision", "recall", "f1", "roc_auc", "ap", "savings")


def tabulate(title, cols, rows):
    return "\n".join([f"### {title}", "", "| " + " | ".join(cols) + " |",
                      "|" + "|".join("---" for _ in cols) + "|",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def fmt(values):
    x = np.asarray(values, dtype=float)
    return f"{x.mean():.4f} ± {x.std(ddof=1):.4f}"


def collect(inputs, output):
    output.mkdir(parents=True, exist_ok=True)
    found = {}
    for root in inputs:
        for file in root.rglob("result.json"):
            row = json.loads(file.read_text(encoding="utf-8"))
            config = row.get("config", {})
            if config.get("model") not in MODELS:
                continue
            key = config["model"], config["loss"], config["fold"]
            if key in found and found[key][0] != row:
                raise ValueError(f"Conflicting artifacts for {key}")
            found[key] = row, file.parent
    if len({r["config"]["input_hash"] for r, _ in found.values()}) > 1:
        raise ValueError("Inputs differ between runs")
    metric_rows, summary, budget_rows, runtime_rows = [], [], [], []
    for model in sorted(MODELS):
        for loss in ("BCE", "Cost-BCE"):
            records = [found[model, loss, fold] for fold in range(1, 11) if (model, loss, fold) in found]
            metric_rows.extend({"model": model, "loss": loss, "fold": r["config"]["fold"], **r["metrics"]}
                               for r, _ in records)
            if len(records) != 10:
                continue
            rows, paths = zip(*records)
            heldout = [np.load(p / "private_holdout_scores.npz")["row"] for p in paths]
            if len(np.unique(np.concatenate(heldout))) != sum(len(x) for x in heldout):
                raise ValueError(f"Overlapping holdout rows: {model} {loss}")
            summary.append([model, loss, *(fmt([r["metrics"][k] for r in rows]) for k in FIELDS)])
            for i, budget in enumerate(rows[0]["budgets"]):
                budget_rows.append([model, loss, budget["fraction"],
                                    *(fmt([r["budgets"][i][k] for r in rows])
                                      for k in ("precision", "recall", "savings", "monetary_recall"))])
            runtime_rows.append([model, loss, rows[0]["params"],
                                 *(fmt([r[k] for r in rows]) for k in
                                   ("peak_gpu_bytes", "preprocess_seconds", "train_seconds", "inference_seconds"))])
            curves = pd.concat([pd.read_csv(p / "topk.csv") for p in paths])
            curves.groupby("k").agg(["mean", "std"]).to_csv(output / f"{model}-{loss}-topk.csv")
    pd.DataFrame(metric_rows).to_csv(output / "hetero_metrics_by_fold.csv", index=False)
    text = "\n\n".join([
        f"已核对 {len(found)}/140 个折结果。十折汇总只纳入已完成全部十折的组合。",
        tabulate("留出集十折结果", ["模型", "损失", *FIELDS], summary),
        tabulate("同等审核预算", ["模型", "损失", "比例", "Precision", "Recall", "Savings", "Monetary Recall"], budget_rows),
        tabulate("计算开销", ["模型", "损失", "参数", "峰值字节", "预处理秒", "训练秒", "推理秒"], runtime_rows),
    ])
    (output / "README-hetero-results.md").write_text(text + "\n", encoding="utf-8")


MODELS = {"han", "magnn", "hgt", "simplehgn", "sehgnn", "hinormer", "phgt"}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    args = parser.parse_args()
    collect(args.inputs, args.output)
