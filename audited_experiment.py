"""Paper-aligned coupling ablations with held-out evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
import torch_geometric
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATConv

from audited_graph import COMPONENTS, PATHS, PATH_GROUPS, load_audited_inputs


SEED = 42
CHECK_COST = 0.06
LAMBDA = 0.8
COUPLING_TYPES = frozenset(COMPONENTS)
VARIANTS = {
    "Basic": tuple(p for p in PATHS if not COUPLING_TYPES.intersection(p)),
    "Coupling": tuple(p for p in PATHS if COUPLING_TYPES.intersection(p)),
    "All": PATHS,
    **{f"All-{kind}": tuple(p for p in PATHS if kind not in p) for kind in COMPONENTS},
}


class PathAttention(nn.Module):
    """Propagate on a named two-hop path, then read the endpoint out to P if needed."""

    def __init__(self, hidden_per_head, heads, readout):
        super().__init__()
        width = hidden_per_head * heads

        def layer():
            return GATConv((width, width), hidden_per_head, heads=heads, concat=True,
                           add_self_loops=False, bias=False)

        self.to_middle = layer()
        self.to_center = layer()
        self.to_patient = layer() if readout else None

    def forward(self, center, middle, patient, inbound, outbound, readout):
        # The message sources at the first layer include the middle node itself.
        # This keeps its Eq. (2) features in propagated values.
        middle_rows = torch.arange(len(middle), device=middle.device)
        explicit_loops = torch.stack((middle_rows + len(center), middle_rows))
        inbound_with_loops = torch.cat((inbound, explicit_loops), dim=1)
        middle_state = self.to_middle((torch.cat((center, middle)), middle), inbound_with_loops).relu()
        center_state = self.to_center((middle_state, center), outbound).relu()
        if self.to_patient is None:
            return center_state
        return self.to_patient((center_state, patient), readout).relu()


class CCHAN(nn.Module):
    def __init__(self, feature_dims, paths, hidden_per_head=64, heads=4, recompute=True):
        super().__init__()
        self.paths = paths
        self.recompute = recompute
        self.required = sorted(set().union(*map(set, paths), {"P"}))
        width = hidden_per_head * heads
        self.projections = nn.ModuleDict({kind: nn.Linear(feature_dims[kind], width, bias=False)
                                          for kind in self.required})
        self.path_layers = nn.ModuleDict({
            "-".join(path): PathAttention(hidden_per_head, heads, path[0] != "P")
            for path in paths
        })
        self.semantic_projection = nn.Linear(width, width)
        self.semantic_query = nn.Linear(width, 1, bias=False)
        self.classifier = nn.Linear(width, 1)

    def encode(self, features, edges, pairs):
        nodes = {}
        for kind in self.required:
            if kind in COMPONENTS:
                left_type, right_type = COMPONENTS[kind]
                left, right = pairs[kind].T
                # W[x_left || x_right] == W_left x_left + W_right x_right.
                # Project before indexing to avoid materializing all long PP rows.
                left_features, right_features = features[left_type], features[right_type]
                w_left, w_right = self.projections[kind].weight.split(
                    (left_features.shape[1], right_features.shape[1]), dim=1
                )
                nodes[kind] = F.linear(left_features, w_left)[left] + F.linear(right_features, w_right)[right]
            else:
                nodes[kind] = self.projections[kind](features[kind])
        path_outputs = []
        for center, middle, _ in self.paths:
            layer = self.path_layers[f"{center}-{middle}-{center}"]
            args = (nodes[center], nodes[middle], nodes["P"], edges[center, middle],
                    edges[middle, center], edges.get((center, "P")))
            if self.training and self.recompute:
                path_outputs.append(checkpoint(layer, *args, use_reentrant=False))
            else:
                path_outputs.append(layer(*args))
        return torch.stack(path_outputs, dim=1)

    def forward(self, features, edges, pairs, semantic_rows):
        stacked = self.encode(features, edges, pairs)
        scores = self.semantic_query(self.semantic_projection(stacked[semantic_rows]).tanh())
        # Eq. (7) pools over nodes before softmax. One vector per fold applies to all patients.
        weights = scores.mean(dim=0).squeeze(-1).softmax(dim=0)
        logits = self.classifier((stacked * weights[None, :, None]).sum(dim=1)).squeeze(1)
        return logits, weights


def cost_bce(logits, labels, amounts, check_cost=CHECK_COST, coefficient=LAMBDA):
    p = logits.sigmoid()
    weights = torch.where(labels.bool(), coefficient * check_cost * p + amounts * (1 - p),
                          check_cost * p)
    # Equations (11)–(14) retain the gradient through p and the mean weight.
    weights = weights / weights.mean().clamp_min(torch.finfo(weights.dtype).tiny)
    return (weights * F.binary_cross_entropy_with_logits(logits, labels, reduction="none")).mean()


def fold_features(graph, train, device):
    features = {}
    for kind, values in graph.features.items():
        if kind == "P":
            fit = values[train]
        else:
            patient, entity = graph.edges["P", kind]
            observed = np.unique(entity[np.isin(patient, train)])
            fit = values[observed] if len(observed) else np.zeros((1, values.shape[1]))
        transformed = StandardScaler().fit(fit).transform(values)
        features[kind] = torch.as_tensor(transformed, dtype=torch.float32, device=device)
    return features


def metrics(labels, probs, amounts, predicted=None):
    if predicted is None:
        predicted = probs >= 0.5
    tn, fp, fn, tp = confusion_matrix(labels, predicted, labels=[0, 1]).ravel()
    full_cost = CHECK_COST * ((labels == 0).sum() + LAMBDA * (labels == 1).sum())
    no_cost = amounts[labels == 1].sum(dtype=np.float64)
    cost = amounts[(labels == 1) & ~predicted].sum(dtype=np.float64) + CHECK_COST * (fp + LAMBDA * tp)
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted, zero_division=0),
        "f1": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs),
        "ap": average_precision_score(labels, probs),
        "savings": 1 - cost / min(full_cost, no_cost),
        "flagged_rate": predicted.mean(), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def matched_budgets(labels, probs, amounts):
    order = np.argsort(-probs, kind="stable")
    for fraction in (0.01, 0.05, 0.10, 0.20, 0.50):
        count = round(fraction * len(labels))
        selected = np.zeros(len(labels), dtype=bool)
        selected[order[:count]] = True
        result = metrics(labels, probs, amounts, predicted=selected)
        yield {"fraction": fraction, "checked": count,
               **{key: result[key] for key in ("recall", "precision", "savings", "tp", "fp")}}


def helper_tensors(graph, device):
    return ({k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in graph.edges.items()},
            {k: torch.as_tensor(v, dtype=torch.long, device=device) for k, v in graph.pairs.items()})


def feature_dimensions(features):
    return {**{k: v.shape[1] for k, v in features.items()}, **{
        kind: features[first].shape[1] + features[second].shape[1]
        for kind, (first, second) in COMPONENTS.items()
    }}


def fit(graph, labels, amounts, destination, epochs, device):
    edges, pairs = helper_tensors(graph, device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    cost = torch.as_tensor(amounts, dtype=torch.float32, device=device)
    rows, weights, budgets = [], [], []
    splitter = KFold(n_splits=10, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(splitter.split(labels), 1):
        features = fold_features(graph, train, device)
        dimensions = feature_dimensions(features)
        for name, paths in {**VARIANTS, **PATH_GROUPS}.items():
            losses = ("Cost-BCE",) if name in PATH_GROUPS else ("BCE", "Cost-BCE")
            for loss_name in losses:
                print(f"Fold {fold}/10 {name} {loss_name}", flush=True)
                torch.manual_seed(SEED + fold)
                model = CCHAN(dimensions, paths).to(device)
                optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
                model.train()
                for epoch in range(1, epochs + 1):
                    optimizer.zero_grad(set_to_none=True)
                    logits, attention = model(features, edges, pairs, train)
                    if name == "All" and loss_name == "Cost-BCE":
                        weights.extend({"fold": fold, "epoch": epoch, "path": "-".join(path), "weight": value}
                                       for path, value in zip(paths, attention.detach().cpu().tolist()))
                    loss = (cost_bce(logits[train], y[train], cost[train]) if loss_name == "Cost-BCE"
                            else F.binary_cross_entropy_with_logits(logits[train], y[train]))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    logits, _ = model(features, edges, pairs, train)
                    probs = logits[test].sigmoid().cpu().numpy()
                rows.append({"fold": fold, "variant": name, "loss": loss_name,
                             **metrics(labels[test], probs, amounts[test])})
                budgets.extend({"fold": fold, "variant": name, "loss": loss_name, **row}
                               for row in matched_budgets(labels[test], probs, amounts[test]))
                pd.DataFrame(rows).to_csv(destination / "audited_ablation_folds.csv", index=False)
                pd.DataFrame(weights).to_csv(destination / "audited_attention.csv", index=False)
                pd.DataFrame(budgets).to_csv(destination / "audited_matched_budget.csv", index=False)
    results = pd.DataFrame(rows)
    results.drop(columns="fold").groupby(["variant", "loss"]).agg(["mean", "std"]).to_csv(
        destination / "audited_ablation_summary.csv")
    measured = ["precision", "recall", "roc_auc", "ap", "savings"]
    indexed = results.set_index(["fold", "loss"])
    all_paths = indexed.loc[indexed["variant"].eq("All"), measured]
    paired = [
        (all_paths - indexed.loc[indexed["variant"].eq(name), measured])
        .assign(comparison=f"All minus {name}").reset_index()
        for name in ("Basic", "All-HD", "All-PH", "All-PD", "All-PP")
    ]
    pd.concat(paired, ignore_index=True).to_csv(destination / "audited_paired_deltas.csv", index=False)


def validate_real(graph, labels, amounts):
    if not torch.cuda.is_available():
        raise RuntimeError("Real graph validation requires a Kaggle GPU")
    device = torch.device("cuda")
    train, test = next(KFold(n_splits=10, shuffle=True, random_state=SEED).split(labels))
    features = fold_features(graph, train, device)
    edges, pairs = helper_tensors(graph, device)
    y = torch.as_tensor(labels, dtype=torch.float32, device=device)
    cost = torch.as_tensor(amounts, dtype=torch.float32, device=device)
    torch.manual_seed(SEED)
    model = CCHAN(feature_dimensions(features), PATHS).to(device)
    logits, attention = model(features, edges, pairs, train)
    loss = cost_bce(logits[train], y[train], cost[train])
    loss.backward()
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite real-data validation")
    gradients = {}
    for kind in COMPONENTS:
        grad = model.projections[kind].weight.grad
        if grad is None or not torch.isfinite(grad).all() or grad.abs().sum() == 0:
            raise RuntimeError(f"Missing or invalid contribution from {kind}")
        gradients[kind] = float(grad.norm())
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__, "pyg": torch_geometric.__version__,
        "train_nodes": len(train), "held_out_nodes": len(test),
        "initial_loss": float(loss.detach()),
        "attention_sum": float(attention.sum().detach()),
        "coupling_gradient_norms": gradients,
        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
        "optimizer_steps": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--formal", action="store_true", help="Explicitly start the ten-fold training")
    mode.add_argument("--validate-real", action="store_true", help="Check one forward/backward without training")
    args = parser.parse_args()
    graph, labels, amounts = load_audited_inputs(args.inputs)
    args.output.mkdir(parents=True, exist_ok=True)
    report = {**graph.audit, "node_counts": graph.sizes,
              "edge_counts": {"->".join(k): v.shape[1] for k, v in graph.edges.items()},
              "feature_dimensions": feature_dimensions(graph.features),
              "patients": len(labels), "fraud": int(labels.sum()), "amount_range": [amounts.min(), amounts.max()]}
    (args.output / "audited_graph_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)
    if args.validate_real:
        validation = validate_real(graph, labels, amounts)
        (args.output / "audited_validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
        print(json.dumps(validation, indent=2), flush=True)
    if args.formal:
        if not torch.cuda.is_available():
            raise RuntimeError("The formal ablation uses a Kaggle GPU")
        fit(graph, labels, amounts, args.output, epochs=200, device=torch.device("cuda"))


if __name__ == "__main__":
    main()
