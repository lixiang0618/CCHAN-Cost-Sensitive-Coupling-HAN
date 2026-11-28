"""Paper comparisons, ablations and inspection analysis on held-out patients."""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torch.nn import functional as F
from xgboost import XGBClassifier

import experiment as base


EPOCHS = 200
PATHS = tuple(path for paths in base.PATHS.values() for path in paths)
BASIC = ("PHP", "PDP", "PHPHP", "PDPDP")
COUPLING = tuple(path for path in PATHS if path not in BASIC)
GRAPH_BASELINES = ("GCN", "GraphSAGE", "GAT")
NAMES = {"PXP": "P-HD-P", "PQHQP": "PP-H-PP", "PQDQP": "PP-D-PP",
         "PADAP": "PH-D-PH", "PHPHP": "H-P-H", "PHBHP": "H-PD-H",
         "PDPDP": "D-P-D", "PDADP": "D-PH-D", "PHP": "P-H-P", "PDP": "P-D-P"}


def hospital_neighbors(edges, patient_count, device):
    """Bound the hospital co-visit graph to eight peers per patient per hospital."""
    membership = pd.DataFrame(edges["PH"].cpu().numpy().T, columns=["patient", "hospital"])
    membership = membership.sort_values(["hospital", "patient"])
    groups = membership.groupby("hospital", sort=False)["patient"]
    peers = [
        np.column_stack([membership["patient"][mask], shifted[mask]])
        for offset in range(1, 9)
        for shifted in [groups.shift(-offset)]
        for mask in [shifted.notna()]
    ]
    edge = np.concatenate(peers).astype(np.int64)
    edge = np.unique(np.concatenate([edge, edge[:, ::-1]], axis=0), axis=0)
    return torch.as_tensor(edge.T.copy(), device=device)


class PatientGNN(nn.Module):
    def __init__(self, kind, columns):
        super().__init__()
        self.kind = kind
        self.input = nn.Linear(columns, 64)
        self.layers = nn.ModuleList(nn.Linear(128 if kind == "GraphSAGE" else 64, 64) for _ in range(2))
        self.attention = nn.ModuleList(base.GraphAttention() for _ in range(2)) if kind == "GAT" else None
        self.output = nn.Linear(64, 1)

    def forward(self, features, edge):
        x = self.input(features).relu()
        src, dst = edge
        degree = torch.bincount(dst, minlength=len(x)).to(x.dtype)
        for i, layer in enumerate(self.layers):
            if self.kind == "GAT":
                update = self.attention[i](x, x, edge) + x
            elif self.kind == "GraphSAGE":
                mean = torch.zeros_like(x).index_add_(0, dst, x[src]) / degree.clamp_min(1)[:, None]
                update = torch.cat([x, mean], dim=1)
            else:
                scale = (degree + 1).rsqrt()
                update = torch.zeros_like(x).index_add_(
                    0, dst, x[src] * (scale[src] * scale[dst])[:, None]
                ) + x * scale.square()[:, None]
            x = layer(update).relu()
        return self.output(x).squeeze(1), None


def fit_graph(model, inputs, train, y, amounts, paths, cost_bce, trace):
    model.to(y.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4 if paths else 1e-5)
    y_train, amount = y[train], amounts[train]
    for epoch in range(1, EPOCHS + 1):
        optimizer.zero_grad()
        logits, attention = model(*inputs)
        selected = logits[train]
        loss = F.binary_cross_entropy_with_logits(selected, y_train, reduction="none")
        if cost_bce:
            p = selected.sigmoid()
            weight = y_train * (base.LAMBDA * base.CHECK_COST * p + amount * (1 - p))
            weight = weight + (1 - y_train) * base.CHECK_COST * p
            loss = loss * (weight / weight.mean().clamp_min(1e-8))
        loss = loss.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        loss.backward()
        optimizer.step()
        if trace is not None:
            trace.append(attention.detach().mean(0).cpu().tolist())
        if epoch in (1, 50, 100, 150, EPOCHS):
            print(f"epoch {epoch} loss {loss.item():.6f}", flush=True)
    model.eval()
    with torch.no_grad():
        logits, _ = model(*inputs)
        return logits.sigmoid().cpu().numpy()


def scores(y, p, amount):
    row = base.evaluate(y, p, amount)
    flagged = p >= 0.5
    positive = y == 1
    row.update(average_precision=average_precision_score(y, p), flagged_rate=flagged.mean(),
               tp=int((flagged & positive).sum()), fp=int((flagged & ~positive).sum()),
               fn=int((~flagged & positive).sum()), tn=int((~flagged & ~positive).sum()))
    return row


def inspection_curve(y, p, amount, max_k=None, check_cost=base.CHECK_COST, coefficient=base.LAMBDA):
    amount = np.asarray(amount, dtype=np.float64)
    if not np.isfinite(p).all() or not np.isfinite(amount).all() or (amount < 0).any():
        raise ValueError("Top-K requires finite predictions and nonnegative amounts")
    positives = int(np.count_nonzero(y == 1))
    no_check = amount[y == 1].sum()
    reference = min(no_check, check_cost * (len(y) - positives + coefficient * positives))
    if reference <= 0:
        raise ValueError("Top-K cost reference must be positive")
    order = np.argsort(-p, kind="stable")
    if max_k is not None:
        order = order[:max_k]
    truth, loss = y[order], amount[order]
    detected = np.r_[0, np.cumsum(truth == 1)]
    recovered = np.r_[0., np.cumsum(np.where(truth == 1, loss, 0.))]
    k = np.arange(len(detected))
    cost = no_check - recovered + check_cost * (k - detected + coefficient * detected)
    return pd.DataFrame({"k": k, "cost": cost, "savings": 1 - cost / reference,
                         "recall": detected / positives, "precision": detected / np.maximum(k, 1)})


def figure7_cohort(y, amounts, seed=base.SEED):
    negative = np.flatnonzero(y == 0)
    positive = np.flatnonzero(y == 1)
    if len(negative) < 900 or len(positive) < 100:
        raise ValueError("Figure 7 requires at least 900 normal and 100 fraudulent patients")
    if not np.isfinite(amounts).all():
        raise ValueError("Invalid amounts for the Figure 7 cohort")
    descending = positive[np.argsort(-amounts[positive], kind="stable")]
    rng = np.random.default_rng(seed)
    cohort = np.r_[rng.choice(negative, 900, replace=False), descending[:20], descending[-80:]]
    # Avoid making cohort construction order a score tie-breaker.
    return rng.permutation(cohort)


def write_table(rows, name, keys):
    frame = pd.DataFrame(rows)
    frame.to_csv(f"{name}_folds.csv", index=False)
    frame.drop(columns="fold").groupby(keys).agg(["mean", "std"]).to_csv(f"{name}_summary.csv")


def write_figure7(y, figure_amounts, predictions):
    # Figure 7 does not give a reproducible cost scale. Use the audited
    # notebook's normalized amount and matching inspection cost for this curve.
    cohort = figure7_cohort(y, figure_amounts)
    curves = []
    for name, p in predictions.items():
        curve = inspection_curve(y[cohort], p[cohort], figure_amounts[cohort],
                                 max_k=100, check_cost=0.06, coefficient=0.8)
        curves.append(curve.assign(model=name))
        plt.plot(curve["k"], curve["cost"], label=name)
    pd.concat(curves, ignore_index=True).to_csv("figure7_inspection_curve.csv", index=False)
    plt.xlabel("Number inspected")
    plt.ylabel("Total cost (normalized amount units)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("figure7_inspection_curve.png", dpi=160)
    plt.close()


def finish_inspection(y, amounts, figure_amounts, predictions, attention):
    write_figure7(y, figure_amounts, predictions)
    frame = pd.DataFrame(attention)
    frame.to_csv("figure6_attention.csv", index=False)
    frame.boxplot(column="weight", by="path", rot=45, figsize=(11, 5))
    plt.suptitle("")
    plt.title("Meta-path attention across folds and epochs")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig("figure6_attention.png", dpi=160)
    plt.close()

    # Report amount bands so illustrative examples do not expose individual records.
    p = predictions["CCHAN"]
    examples = pd.DataFrame({"amount": amounts, "score": p})
    examples["amount_band"] = pd.qcut(examples["amount"], 5)
    examples.groupby("amount_band", observed=True).agg(
        patients=("amount", "size"), median_amount=("amount", "median"),
        median_priority_score=("score", "median"),
    ).to_csv("table8_priority_by_amount_band.csv")


def classical_models():
    return {
        "LR": base.LogisticRegression(max_iter=500),
        "RF": RandomForestClassifier(n_estimators=100, random_state=base.SEED, n_jobs=2),
        "XGB": XGBClassifier(n_estimators=300, learning_rate=0.01, random_state=base.SEED, n_jobs=2),
        "SVM": SVC(kernel="rbf", probability=True, random_state=base.SEED),
    }


def figure7_in_sample(raw, labels, normalized, device, sizes, edges, patient_edges):
    scaled = StandardScaler().fit_transform(raw)
    features = torch.as_tensor(scaled, dtype=torch.float32, device=device)
    y, cost = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (labels, normalized)]
    train = np.arange(len(y))
    predictions = {}
    for name, estimator in classical_models().items():
        print(f"Training {name}", flush=True)
        predictions[name] = estimator.fit(scaled, labels).predict_proba(scaled)[:, 1]
    for name in GRAPH_BASELINES:
        print(f"Training {name}", flush=True)
        torch.manual_seed(base.SEED + 1)
        model = PatientGNN(name, features.shape[1])
        predictions[name] = fit_graph(model, (features, patient_edges), train, y, cost, (), False, None)
    print("Training CCHAN", flush=True)
    torch.manual_seed(base.SEED + 1)
    base.CHECK_COST = 0.06
    model = base.CCHAN(features.shape[1], sizes, PATHS)
    predictions["CCHAN"] = fit_graph(model, (features, edges), train, y, cost, PATHS, True, None)
    # Keep individual scores only in the private Kaggle job output.
    pd.DataFrame({"label": labels, "amount_normalized": normalized, **predictions}).to_csv(
        "figure7_private_in_sample_scores.csv", index=False)
    write_figure7(labels, normalized, predictions)
    Path("figure7_run_config.json").write_text(json.dumps({
        "evaluation": "in-sample", "train_patients": len(labels), "epochs": EPOCHS,
        "seed": base.SEED, "max_k": 100, "check_cost": 0.06, "lambda": 0.8,
        "cohort": {"normal": 900, "highest_amount_fraud": 20, "lowest_amount_fraud": 80},
    }, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure7-in-sample", action="store_true")
    parser.add_argument("--figure7-scores", type=Path, help="Replot locally from private saved scores")
    args = parser.parse_args()
    if args.figure7_scores:
        saved = pd.read_csv(args.figure7_scores)
        labels = saved.pop("label").to_numpy()
        normalized = saved.pop("amount_normalized").to_numpy()
        write_figure7(labels, normalized, {name: scores.to_numpy() for name, scores in saved.items()})
        return
    os.chdir("/kaggle/working")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Enable a Kaggle GPU for the full experiment")
    base.WIDTH = 64
    patients, claims = base.load_input()
    sizes, edges = base.build_graph(patients, claims, device)
    counts = {"claims": len(claims), "nodes": sizes,
              "directed_edges": {key: val.shape[1] for key, val in edges.items()}}
    del claims
    Path("table4_graph.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    patient_edges = hospital_neighbors(edges, len(patients), device)
    raw = patients.drop(columns=[base.PATIENT, base.LABEL, base.AMOUNT, "_merge"])
    raw = raw.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy()
    labels = patients[base.LABEL].to_numpy(dtype=np.int64)
    figure_amounts = pd.to_numeric(patients["总审批金额"], errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(figure_amounts).all() or not np.all((figure_amounts >= 0) & (figure_amounts <= 1.000001)):
        raise ValueError("Figure 7 expects normalized amounts in [0, 1]")
    if args.figure7_in_sample:
        figure7_in_sample(raw, labels, figure_amounts, device, sizes, edges, patient_edges)
        return
    amounts = patients[base.AMOUNT].to_numpy(dtype=np.float32)
    if not np.isfinite(amounts).all() or (amounts < 0).any():
        raise ValueError("Invalid approval amounts")
    y, cost = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in (labels, amounts)]
    predictions = {name: np.full(len(y), np.nan)
                   for name in ("LR", "RF", "XGB", "SVM", *GRAPH_BASELINES, "CCHAN")}
    main_rows, type_rows, path_rows, capacity_rows, attention = [], [], [], [], []
    cv = KFold(n_splits=base.FOLDS, shuffle=True, random_state=base.SEED)
    for fold, (train, test) in enumerate(cv.split(raw), 1):
        print(f"Fold {fold}/{base.FOLDS}", flush=True)
        scaled = StandardScaler().fit(raw[train]).transform(raw)
        features = torch.as_tensor(scaled, dtype=torch.float32, device=device)
        classical = classical_models()
        configurations = {
            **{(nodes, loss): paths for nodes, paths in
               {"Basic": BASIC, "Coupling": COUPLING, "ALL": PATHS}.items()
               for loss in ("BCE", "Cost-BCE")},
            **{(group, "Cost-BCE"): paths for group, paths in base.PATHS.items()},
        }
        truth, claim = labels[test], amounts[test]
        for name, estimator in classical.items():
            print(name, flush=True)
            estimator.fit(scaled[train], labels[train])
            predictions[name][test] = estimator.predict_proba(scaled[test])[:, 1]
        for name in GRAPH_BASELINES:
            print(name, flush=True)
            torch.manual_seed(base.SEED + fold)
            model = PatientGNN(name, features.shape[1])
            p = fit_graph(model, (features, patient_edges), train, y, cost, (), False, None)
            predictions[name][test] = p[test]
        all_bce_scores = None
        for (name, loss), paths in configurations.items():
            print(name, loss, flush=True)
            torch.manual_seed(base.SEED + fold)
            model = base.CCHAN(features.shape[1], sizes, paths)
            full = (name, loss) == ("ALL", "Cost-BCE")
            trace = [] if full else None
            p = fit_graph(model, (features, edges), train, y, cost, paths, loss == "Cost-BCE", trace)[test]
            row = {"fold": fold, "variant": name, "loss": loss, **scores(truth, p, claim)}
            if name in ("Basic", "Coupling", "ALL"):
                type_rows.append(row)
            if name in base.PATHS or full:
                path_rows.append(row)
            if (name, loss) == ("ALL", "BCE"):
                all_bce_scores = p
            if full:
                predictions["CCHAN"][test] = p
                attention.extend({"fold": fold, "epoch": epoch, "path": NAMES[path], "weight": weight}
                                 for epoch, weights in enumerate(trace, 1)
                                 for path, weight in zip(paths, weights))
        for name, all_scores in predictions.items():
            p = all_scores[test]
            main_rows.append({"fold": fold, "model": name, **scores(truth, p, claim)})
        capacity_scores = {name: all_scores[test] for name, all_scores in predictions.items()}
        capacity_scores["CCHAN-BCE"] = all_bce_scores
        for name, p in capacity_scores.items():
            curve = inspection_curve(truth, p, claim)
            for fraction in (0.01, 0.05, 0.10, 0.20, 0.50):
                row = curve.iloc[round(fraction * len(test))].to_dict()
                capacity_rows.append({"fold": fold, "model": name, "fraction": fraction, **row})
        write_table(main_rows, "table5_models", ["model"])
        write_table(type_rows, "table6_node_ablation", ["variant", "loss"])
        write_table(path_rows, "table7_path_ablation", ["variant", "loss"])
        write_table(capacity_rows, "matched_inspection_budget", ["model", "fraction"])
        print(pd.DataFrame(main_rows).tail(len(predictions)).to_string(index=False), flush=True)
    finish_inspection(labels, amounts, figure_amounts, predictions, attention)
    Path("full_run_config.json").write_text(json.dumps({
        "folds": base.FOLDS, "epochs": EPOCHS, "pytorch": torch.__version__, "seed": base.SEED,
        "cost": base.CHECK_COST, "lambda": base.LAMBDA, "threshold": 0.5,
        "graph_baseline_hospital_peers_per_direction": 8, "pp_neighbors": base.PAIR_NEIGHBORS,
        "patients": len(patients), "fraud": int(labels.sum()), "features": raw.shape[1],
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
