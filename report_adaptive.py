"""Render aggregate-only adaptive results for the repository README."""

import argparse
import csv
import json
from pathlib import Path

MODELS = ("Basic", "Concat", "FM", "DCN")
FIELDS = ("accuracy", "precision", "recall", "f1", "roc_auc", "ap", "savings")
NAMES = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP", "Savings")
TYPES = {"P": "患者", "H": "医院", "D": "诊断", "PP": "共享环境的患者对",
         "PH": "患者—医院组合", "PD": "患者—诊断组合", "HD": "医院—诊断组合"}


def table(headers, entries):
    return "\n".join("| " + " | ".join(map(str, row)) + " |"
                     for row in (headers, ["---"] * len(headers), *entries))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def number(value):
    return "—" if value is None else f"{float(value):.4f}"


def values(record):
    return [number(record["metrics"][name]) for name in FIELDS]


def make_report(results):
    baseline = read_json(Path(__file__).with_name("adaptive_manual_reference.json"))
    main = {key: read_json(results / "main" / key / "result.json") for key in MODELS}
    for name, record in main.items():
        config = record["config"]
        if config["pilot"] or config["fold"] != 1 or config["operator"] != name or config["variant"] != "All":
            raise ValueError(f"Unexpected run configuration for {name}")
    if len({record["config"]["input_manifest_sha256"] for record in main.values()}) != 1:
        raise ValueError("The adaptive runs do not use identical inputs")
    entries = list(baseline.items()) + [(f"Adaptive-{k}", v) for k, v in main.items()]
    parsed = [("### 固定第 1 折预测指标", table(["模型", *NAMES],
                                               [[name, *values(record)] for name, record in entries])),
              ("### 计算开销", table(["模型", "硬件", "参数数", "显存峰值 GiB", "训练秒", "推理秒"],
                                    [[name, record["config"]["device"], record["parameters"],
                                      number(record["peak_gpu_bytes"] / (1 << 30)),
                                      number(record["train_seconds"]), number(record.get("inference_seconds"))]
                                     for name, record in entries])),
              ("### 固定预算", table(["模型", "比例", "患者数", "Precision", "Recall", "Savings", "Monetary Recall"],
                                    [[name, f'{r["fraction"]:.0%}', r["k"],
                                      *[number(r.get(k)) for k in ("precision", "recall", "savings", "monetary_recall")]]
                                     for name, record in entries for r in record["budgets"]]))]
    for name in MODELS:
        root = results / "main" / name
        top = rows(root / "top20_paths.csv")
        summary = rows(root / "path_mass_by_epoch.csv")
        manual = read_json(root / "manual_path_comparison.json")
        bullets = [
            table(["路径", "原人工路径", "最终权重", "末 20 轮权重", "末 20 轮均值排名", "排名标准差"],
                  [[r["path"], r["manual"], *[number(r[k]) for k in ("normalized", "last20_mean",
                                                                   "last20_mean_rank", "last20_rank_std")]]
                   for r in top]),
            table(["权重组", "末 20 轮均值"],
                  [[key, number(sum(float(x[key]) for x in summary[-20:]) / 20)]
                   for key in ("basic", "coupling", "PP", "PH", "PD", "HD", "length_0", "length_1",
                               "length_2", "length_3", "length_4", "retained_mass_before_normalization")]),
            table(["十条人工路径", "回读路径权重"], [[k, number(v["last20_mean"]) if v else "不可达或不适用"]
                                                   for k, v in manual.items()]),
        ]
        novel = [r for r in top if not r["manual"] and int(r["length"]) > 1][:4]
        bullets.extend("- " + r["path"] + " 串联" + "、".join(TYPES[k] for k in r["path"].split("-"))
                       + "。可作为共享就诊或诊断环境的核查线索，实际贡献由移除实验检验。" for r in novel)
        parsed.append((f"### Adaptive-{name} 路径分析", "\n\n".join(bullets)))
    winner = max(MODELS[1:], key=lambda name: main[name]["metrics"]["ap"])
    removed = read_json(results / "main" / winner / "removed_paths.json")
    ablations = sorted((results / "ablations" / winner).glob("*/result.json"))
    parsed.append((f"### 候选胜出模型 Adaptive-{winner} 的消融", "\n\n".join([
        "候选按同一留出折 AP 选定。后续消融在同一折上进行探索性比较。",
        f"重训练配置已完成 {len(ablations)}/13 项。",
        table(["配置", *NAMES], [["Basic", *values(main["Basic"])], ["All", *values(main[winner])],
                                  *[[p.parent.name, *values(read_json(p))] for p in ablations]]),
        table(["推理时移除的路径数", "路径", *NAMES],
              [[len(r["removed"]), ", ".join(r["removed"]), *values(r)] for r in removed]),
    ])))
    return "\n\n".join(f"{header}\n\n{body}" for header, body in parsed) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(make_report(args.results), encoding="utf-8")
