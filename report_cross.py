"""Render the fixed-fold Kaggle outputs as a GitHub README section."""

import argparse
import csv
import json
from pathlib import Path


OPERATORS = ("Concat", "FM", "DCN")
VARIANTS = ("All", "Coupling", "All-PP", "All-PH", "All-PD", "All-HD", "direct", "group", "enhanced")
COUPLED = ("PP", "PH", "PD", "HD")
METRICS = ("accuracy", "precision", "recall", "f1", "roc_auc", "ap", "savings")
LABELS = ("Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "AP", "Savings")


def read(root, operator, name):
    files = list(root.rglob(f"cross_{operator.lower()}_{name}.csv"))
    if len(files) != 1:
        raise FileNotFoundError(f"Expected one {operator} {name} file, found {files}")
    with files[0].open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def table(headers, rows):
    return "\n".join([
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
    ])


def fmt(values, fields=METRICS, delta=False):
    return [f"{float(values[k]):+.4f}" if delta else f"{float(values[k]):.4f}" for k in fields]


def render(root):
    metrics = {}
    attention, budgets, storage, traces = {}, {}, {}, {}
    configs = {}
    for operator in OPERATORS:
        samples = read(root, operator, "metrics")
        entries = {r["variant"]: r for r in samples}
        expected = {*VARIANTS, "Basic"} if operator == "Concat" else set(VARIANTS)
        if set(entries) != expected or len(samples) != len(expected):
            raise ValueError(f"Incomplete or duplicated runs for {operator}: {list(entries)}")
        metrics[operator] = entries
        attention[operator] = {r["path"]: r for r in read(root, operator, "attention") if r["variant"] == "All"}
        budgets[operator] = {(r["variant"], float(r["fraction"])): r for r in read(root, operator, "budgets")}
        storage[operator] = [r for r in read(root, operator, "storage") if r["variant"] == "All"]
        traces[operator] = read(root, operator, "attention_trace")
        config_files = list(root.rglob(f"cross_{operator.lower()}_config.json"))
        if len(config_files) != 1:
            raise FileNotFoundError(f"Expected one completed run config for {operator}")
        configs[operator] = json.loads(config_files[0].read_text(encoding="utf-8"))
        if len(attention[operator]) != 10 or abs(sum(float(r["weight"]) for r in attention[operator].values()) - 1) > 1e-5:
            raise ValueError(f"Invalid semantic weights for {operator}")
        if {(int(r["epoch"]), r["path"]) for r in traces[operator]} != {
            (epoch, path) for epoch in range(1, 201) for path in attention[operator]
        } or len(traces[operator]) != 2000:
            raise ValueError(f"Incomplete semantic weight history for {operator}")
    if any(config != configs["Concat"] for config in configs.values()):
        raise ValueError(f"Run settings differ: {configs}")
    if any(set(paths) != set(attention["Concat"]) for paths in attention.values()):
        raise ValueError("Path sets differ")

    model_rows = [("Vanilla HAN", "Concat", "Basic"),
                  *((f"CCHAN-{op}", op, "All") for op in OPERATORS)]
    winners = {
        field: max(model_rows, key=lambda x: float(metrics[x[1]][x[2]][field]))[0]
        for field in ("ap", "roc_auc", "savings")
    }
    budget_winner = max(model_rows, key=lambda x: float(budgets[x[1]][(x[2], 0.05)]["savings"]))[0]
    lines = [
        "### 固定一折实测结果",
        "",
        "同折共 18,000 人训练、2,000 人留出评估。Adam 学习率为 0.0005，训练 200 轮，使用 Cost-BCE。"
        "阈值固定为 0.5。Basic 不含耦合参数，三个算子共享这一次同折训练。",
        "",
        table(["模型", *LABELS, "标记人数", "真阳性", "误报"], [
            [name, *fmt(metrics[op][variant]),
             int(metrics[op][variant]["tp"]) + int(metrics[op][variant]["fp"]),
             metrics[op][variant]["tp"], metrics[op][variant]["fp"]]
            for name, op, variant in model_rows
        ]),
        "",
        f"本折 AP 最高的是 {winners['ap']}，ROC-AUC 最高的是 {winners['roc_auc']}，"
        f"0.5 阈值的 Savings 最高的是 {winners['savings']}。"
        f"固定只查 5% 时，Savings 最高的是 {budget_winner}。",
        "",
        "### 节点和元路径消融",
        "",
        table(["表示", "配置", *LABELS], [
            [op, variant, *fmt(metrics[op][variant] if variant != "Basic" else metrics["Concat"]["Basic"])]
            for op in OPERATORS for variant in ("Basic", *VARIANTS)
        ]),
        "",
        "下表为同折差值，按完整模型减去对照计算。正值表示该指标随完整模型而升高。",
        "",
        table(["表示", "完整模型减去", "Δ Recall", "Δ ROC-AUC", "Δ AP", "Δ Savings"], [
            [op, variant, *fmt({k: float(metrics[op]["All"][k]) - float(other[k]) for k in selected},
                             selected, delta=True)]
            for op in OPERATORS for variant in ("Basic", "All-PP", "All-PH", "All-PD", "All-HD")
            for other in [metrics["Concat"]["Basic"] if variant == "Basic" else metrics[op][variant]]
            for selected in [("recall", "roc_auc", "ap", "savings")]
        ]),
        "",
        "### 十条元路径的语义注意力",
        "",
        table(["元路径", "类别", "Concat 权重", "FM 权重", "DCN 权重",
               "FM−Concat", "DCN−Concat", "排名 Concat/FM/DCN"], [
            [path, attention["Concat"][path]["group"], *(f"{x:.4f}" for x in weights),
             f"{weights[1] - weights[0]:+.4f}", f"{weights[2] - weights[0]:+.4f}",
             "/".join(str(sorted(attention[op], key=lambda name: -float(attention[op][name]["weight"]))
                          .index(path) + 1) for op in OPERATORS)]
            for path in sorted(attention["Concat"], key=lambda name: -float(attention["Concat"][name]["weight"]))
            for weights in [[float(attention[op][path]["weight"]) for op in OPERATORS]]
        ]),
        "",
        table(["路径集合", *OPERATORS], [
            [label, *(f"{sum(float(r['weight']) for r in attention[op].values() if include(r)):.4f}"
                      for op in OPERATORS)]
            for label, include in [
                ("基础相关", lambda r: r["coupled"] == "False"),
                ("耦合相关", lambda r: r["coupled"] == "True"),
                *((name, lambda r, group=name: r["group"] == group) for name in ("direct", "group", "enhanced")),
            ]
        ]),
        "",
        "最后 20 轮的权重均值如下，用来核对最终一次权重排序是否稳定。",
        "",
        table(["元路径", *OPERATORS], [
            [path, *(f"{sum(float(r['weight']) for r in traces[op] if r['path'] == path and int(r['epoch']) > 180) / 20:.4f}"
                     for op in OPERATORS)]
            for path in sorted(attention["Concat"])
        ]),
        "",
        "按类别检查注意力与移除效应。对于同一类型，权重合计包括所有使用该类型的路径，"
        "各类别可重叠。Δ AP 与 Δ Savings 是重新训练后完整模型相对逐类移除模型的差值。",
        "",
        table(["表示", "类型", "权重合计", "Δ AP", "Δ Savings"], [
            [op, kind, f"{sum(float(r['weight']) for path, r in attention[op].items() if kind in path.split('-')):.4f}",
             *(f"{float(metrics[op]['All'][k]) - float(metrics[op]['All-' + kind][k]):+.4f}"
               for k in ("ap", "savings"))]
            for op in OPERATORS for kind in COUPLED
        ]),
        "",
        "### 同等检查预算",
        "",
        table(["检查比例", "人数", *[f"{name} Recall / Savings" for name, _, _ in model_rows]], [
            [f"{fraction:.0%}", budgets["Concat"][("Basic", fraction)]["checked"],
             *[" / ".join(fmt(budgets[op][(variant, fraction)], ("recall", "savings")))
               for _, op, variant in model_rows]]
            for fraction in (0.01, 0.05, 0.10, 0.20, 0.50)
        ]),
        "",
        "### 计算与存储开销",
        "",
        table(["模型", "训练参数", "峰值显存 GiB", "训练秒数"], [
            [name, f"{int(r['parameters']):,}", f"{int(r['peak_gpu_bytes']) / (1 << 30):.2f}",
             f"{float(r['train_seconds']):.1f}"]
            for name, op, variant in model_rows for r in [metrics[op][variant]]
        ]),
        "",
        table(["表示", "耦合类型", "节点数", "交互维度", "进入 HAN 的维度", "配对索引 MiB",
               "原生表示若显式展开 MiB", "HAN 表示 MiB", "算子参数"], [
            [op, r["coupling"], f"{int(r['nodes']):,}", r["interaction_dim"], r["han_dim"],
             *(f"{int(r[k]) / (1 << 20):.2f}" for k in (
                 "pair_index_bytes", "native_dense_fp32_bytes_if_materialized", "han_activation_fp32_bytes")),
             f"{int(r['coupling_parameters']):,}"]
            for op in OPERATORS for r in storage[op]
        ]),
        "",
        "存储表按 FP32 估算单个张量。峰值显存包含图、激活、梯度及优化器状态，"
        "训练时间包含 200 轮前向、反向和更新，预处理和留出折评估不计入。",
        "单折结果只用于探索。注意力权重反映模型的分配，性能贡献须以逐类移除结果为准。",
    ]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(render(args.results), encoding="utf-8")


if __name__ == "__main__":
    main()
