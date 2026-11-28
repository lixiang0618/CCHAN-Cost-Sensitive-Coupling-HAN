"""Render aggregate-only Markdown from successful PBS feature-cross jobs."""

import argparse
import csv
import json
from pathlib import Path


MODELS = ("dcn-residual-1", "dcn-residual-2", "dcn-residual-3", "dcn-deep",
          "senet-bilinear", "fibinet-coupling", "dynamic-coupling", "dynamic-control")
NAMES = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP", "Savings")
FIELDS = ("accuracy", "precision", "recall", "f1", "roc_auc", "ap", "savings")
ABLATIONS = ("Coupling", "All-PP", "All-PH", "All-PD", "All-HD", "Basic+PP", "Basic+PH", "Basic+PD", "Basic+HD")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(names, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in (names, ["---"] * len(names), *rows))


def num(x):
    return "—" if x is None else f"{float(x):.4f}"


def values(row):
    return [num(row["metrics"][k]) for k in FIELDS]


def render(root):
    baseline = read(Path(__file__).with_name("adaptive_manual_reference.json"))
    main = {m: read(root / "main" / m / "result.json") for m in MODELS}
    for m, row in main.items():
        c = row["config"]
        if c["operator"] != m or c["variant"] != "All" or c["fold"] != 1 or c["epochs"] != 200 or c["pilot"]:
            raise ValueError(c)
    if len({r["config"]["data_manifest_sha256"] for r in main.values()}) != 1:
        raise ValueError("Main jobs used different private inputs")
    ablations = {v: read(root / "ablation" / v / "result.json") for v in ABLATIONS}
    operators = {r["config"]["operator"] for r in ablations.values()}
    winner, = operators
    entries = {**baseline, **main}
    portions = [
        "### 单折主结果",
        table(["模型", *NAMES], [[m, *values(r)] for m, r in entries.items()]),
        "同一留出折用于模型选型与探索性消融。不同硬件上的时间只作记录。",
        table(["新模型", "对照", *["Δ " + k for k in NAMES]],
              [[m, b, *[f"{r['metrics'][k] - entries[b]['metrics'][k]:+.4f}" for k in FIELDS]]
               for m, r in main.items() for b in ("HAN-Basic", "CCHAN-Concat")]),
        "### 固定审核预算",
        table(["模型", "名额", "人数", "Recall", "Precision", "Savings", "Monetary Recall"],
              [[m, f"{b['fraction']:.0%}", b["k"], *[num(b.get(k)) for k in
                ("recall", "precision", "savings", "monetary_recall")]]
               for m, r in entries.items() for b in r["budgets"]]),
        "### 开销",
        table(["模型", "GPU", "参数", "峰值 GiB", "训练秒", "推理秒"],
              [[m, r["config"]["device"], r["parameters"], num(r["peak_gpu_bytes"] / (1 << 30)),
                num(r["train_seconds"]), num(r.get("inference_seconds"))] for m, r in entries.items()]),
        "### 路径权重和末 20 轮",
    ]
    for name in MODELS:
        with (root / "main" / name / "path_summary.csv").open(newline="", encoding="utf-8") as handle:
            ordered = sorted(csv.DictReader(handle), key=lambda r: -float(r["last20_mean"]))
        portions.extend([f"#### {name}", table(["路径", "最终权重", "末 20 轮均值", "权重标准差", "平均排名", "排名标准差"],
                         [[p["path"], *[num(p[k]) for k in ("final", "last20_mean", "last20_std",
                                                          "last20_mean_rank", "last20_rank_std")]] for p in ordered])])
    portions.extend([
        f"### {winner} 消融",
        "主实验在 AP、ROC-AUC、Savings 和 5% 预算 Monetary Recall 上等权排序，排名和最低者进入消融，同分优先 AP。"
        "动态架构对照只用于归因。Basic 行复用已有 HAN；若胜出为 Dynamic-Coupling，其额外上下文层的影响需结合 Dynamic-Control 分开解读。",
        table(["配置", *NAMES], [["Basic", *values(baseline["HAN-Basic"])], ["All", *values(main[winner])],
                                  *[[k, *values(v)] for k, v in ablations.items()]]),
        table(["移除类型", "All−移除 ΔAP", "All−移除 ΔROC-AUC", "All−移除 ΔSavings"],
              [[k, *[f"{main[winner]['metrics'][v] - ablations['All-' + k]['metrics'][v]:+.4f}"
                     for v in ("ap", "roc_auc", "savings")]] for k in ("PP", "PH", "PD", "HD")]),
        "路径权重只反映本模型的语义注意力分配，重训练消融才用于检验边际贡献。",
    ])
    return "\n\n".join(portions) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(render(a.results), encoding="utf-8")
