"""Rebuild the CCHAN graph and evaluate patient fraud detection on Kaggle."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torch.nn import functional as F


SEED = 42
FOLDS = 10
EPOCHS = 50
LEARNING_RATE = 1e-3
CHECK_COST = 280.9
LAMBDA = 0.8
PAIR_NEIGHBORS = 2
WIDTH = 32
HEADS = 4
PATIENT, HOSPITAL, DIAGNOSIS = "个人编码", "医院编码", "出院诊断病种名称"
LABEL, AMOUNT = "欺诈状态", "approval_amount_raw"
PATHS = {
    "direct": ("PHP", "PDP", "PXP"),
    "group": ("PQHQP", "PQDQP", "PADAP"),
    "enhanced": ("PHPHP", "PHBHP", "PDPDP", "PDADP"),
}


def load_input():
    inputs = Path("/kaggle/input")
    feature_paths = list(inputs.rglob("finalfeatures.csv"))
    if len(feature_paths) != 1:
        raise FileNotFoundError(f"Expected one feature file. Mounted files: {list(inputs.rglob('*'))[:30]}")
    root = feature_paths[0].parent
    claims_path = root / "claim_graph.csv.gz"
    if not claims_path.is_file():
        claims_path = root / "claim_graph.csv"
    if not claims_path.is_file():
        raise FileNotFoundError(f"Missing claims file. Dataset files: {list(root.iterdir())}")
    features = pd.read_csv(root / "finalfeatures.csv", dtype={PATIENT: str})
    labels = pd.read_csv(root / "df_train_id3.csv", dtype={PATIENT: str})[[PATIENT, LABEL]]
    patients = labels.merge(features.drop(columns=LABEL, errors="ignore"), on=PATIENT,
                            how="left", validate="one_to_one", indicator=True)
    if not patients["_merge"].eq("both").all() or set(patients[LABEL]) != {0, 1}:
        raise ValueError("Patient features or binary labels are incomplete")
    claims = pd.read_csv(claims_path, dtype=str, keep_default_na=False)
    amounts = pd.read_csv(root / "approval_amount.csv", dtype={PATIENT: str})
    patients = patients.merge(amounts, on=PATIENT, how="left", validate="one_to_one")
    return patients, claims


def build_graph(patients, claims, device):
    patient_index = pd.Index(patients[PATIENT])
    claims["P"] = patient_index.get_indexer(claims[PATIENT])
    claims = claims.loc[claims["P"].ge(0)].copy()
    claims["H"] = pd.factorize(claims[HOSPITAL].str.strip().replace("", np.nan))[0]
    visits = claims.loc[claims["H"].ge(0), ["P", "H"]].drop_duplicates()
    diagnoses = claims[["P", "H", DIAGNOSIS]].drop_duplicates()
    diagnoses[DIAGNOSIS] = diagnoses[DIAGNOSIS].str.split(r"[;；]", regex=True)
    diagnoses = diagnoses.explode(DIAGNOSIS)
    diagnoses[DIAGNOSIS] = diagnoses[DIAGNOSIS].str.strip()
    diagnoses = diagnoses.loc[diagnoses[DIAGNOSIS].ne("")].copy()
    diagnoses["D"] = pd.factorize(diagnoses[DIAGNOSIS])[0]
    events = diagnoses.loc[diagnoses["H"].ge(0), ["P", "H", "D"]].drop_duplicates().copy()
    sizes = {"P": len(patients), "H": visits["H"].nunique(), "D": diagnoses["D"].nunique()}
    edges = {}

    def connect(frame, left, right):
        pair = frame[[left, right]].drop_duplicates().to_numpy(dtype=np.int64).T.copy()
        edge = torch.as_tensor(pair, device=device)
        edges[left + right] = edge
        edges[right + left] = edge.flip(0)

    connect(visits, "P", "H")
    connect(diagnoses, "P", "D")
    # X = HD, A = PH, B = PD, Q = PP.
    for node, columns, destinations in [
        ("X", ["H", "D"], "P"), ("A", ["P", "H"], "PD"), ("B", ["P", "D"], "H")
    ]:
        events[node] = events.groupby(columns, sort=False).ngroup()
        sizes[node] = events[node].nunique()
        for destination in destinations:
            connect(events, node, destination)

    # Pair nearby patients within each sorted hospital/diagnosis membership.
    # This bounds PP growth and uses only claim structure.
    group_pairs = {}
    for kind, membership in [("H", visits), ("D", diagnoses)]:
        members = membership[["P", kind]].drop_duplicates().sort_values([kind, "P"])
        groups = members.groupby(kind, sort=False)["P"]
        pieces = []
        for distance in range(1, PAIR_NEIGHBORS + 1):
            pair = members.assign(peer=groups.shift(-distance)).dropna(subset=["peer"])
            pieces.append(pair.astype({"peer": "int64"}))
        group_pairs[kind] = pd.concat(pieces, ignore_index=True)

    pairs = pd.concat(
        [frame[["P", "peer"]] for frame in group_pairs.values()], ignore_index=True
    ).drop_duplicates()
    pairs["Q"] = np.arange(len(pairs))
    sizes["Q"] = len(pairs)
    connect(pd.concat([pairs[["Q", "P"]], pairs[["Q", "peer"]].rename(columns={"peer": "P"})]),
            "P", "Q")
    for kind, frame in group_pairs.items():
        connect(frame.merge(pairs, on=["P", "peer"], validate="many_to_one"), "Q", kind)

    print("Claims:", len(claims), "Nodes:", sizes, "Edges:", {k: v.shape[1] for k, v in edges.items()})
    return sizes, edges


class GraphAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Linear(WIDTH, WIDTH, bias=False)
        self.source_score = nn.Linear(WIDTH, HEADS, bias=False)
        self.target_score = nn.Linear(WIDTH, HEADS, bias=False)

    def forward(self, source, target, edge):
        src, dst = edge
        logits = F.leaky_relu(self.source_score(source)[src] + self.target_score(target)[dst], 0.2)
        index = dst[:, None].expand(-1, HEADS)
        shape = (len(target), HEADS)
        maximum = logits.new_full(shape, -torch.inf).scatter_reduce_(
            0, index, logits.detach(), reduce="amax"
        )
        exp = (logits - maximum[dst]).exp()
        denominator = logits.new_zeros(shape).scatter_add_(0, index, exp)
        attention = exp / denominator[dst].clamp_min(1e-12)
        values = self.project(source).reshape(-1, HEADS, WIDTH // HEADS)[src]
        messages = (values * attention.unsqueeze(-1)).flatten(1)
        return target.new_zeros(target.shape).index_add_(0, dst, messages)


class CCHAN(nn.Module):
    def __init__(self, feature_count, sizes, paths):
        super().__init__()
        self.paths = paths
        self.patient_projection = nn.Linear(feature_count, WIDTH)
        self.entities = nn.ParameterDict({
            kind: nn.Parameter(torch.randn(size, WIDTH) * 0.05)
            for kind, size in sizes.items() if kind != "P"
        })
        relations = {a + b for path in paths for a, b in zip(path, path[1:])}
        self.attention = nn.ModuleDict({key: GraphAttention() for key in sorted(relations)})
        self.semantic = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Tanh(), nn.Linear(WIDTH, 1))
        self.output = nn.Linear(2 * WIDTH, 1)

    def forward(self, features, edges):
        patient = F.relu(self.patient_projection(features))
        nodes = {**self.entities, "P": patient}
        states = []
        for path in self.paths:
            state = patient
            for left, right in zip(path, path[1:]):
                relation = left + right
                state = F.relu(self.attention[relation](state, nodes[right], edges[relation]))
            states.append(state)
        stack = torch.stack(states, dim=1)
        weights = self.semantic(stack).softmax(dim=1)
        output = self.output(torch.cat([patient, (stack * weights).sum(dim=1)], dim=1))
        return output.squeeze(1), weights.squeeze(2)


def evaluate(labels, probs, amounts):
    predicted = probs >= 0.5
    fraud = labels == 1
    cost = amounts[fraud & ~predicted].sum()
    cost += CHECK_COST * (predicted[~fraud].sum() + LAMBDA * predicted[fraud].sum())
    reference = min(amounts[fraud].sum(), CHECK_COST * ((~fraud).sum() + LAMBDA * fraud.sum()))
    if reference <= 0:
        raise ValueError("Savings baseline must have positive cost")
    return {
        "accuracy": accuracy_score(labels, predicted),
        "precision": precision_score(labels, predicted, zero_division=0),
        "recall": recall_score(labels, predicted),
        "f1": f1_score(labels, predicted, zero_division=0),
        "roc_auc": roc_auc_score(labels, probs),
        "savings": 1 - cost / reference,
    }


def train(features, labels, amounts, train_index, test_index, sizes, edges, paths, cost_sensitive):
    torch.manual_seed(SEED)
    model = CCHAN(features.shape[1], sizes, paths).to(features.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    y = labels[train_index]
    claim = amounts[train_index]
    for epoch in range(EPOCHS):
        optimizer.zero_grad()
        logits, _ = model(features, edges)
        logits = logits[train_index]
        loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
        if cost_sensitive:
            p = logits.sigmoid()
            cost = y * (LAMBDA * CHECK_COST * p + claim * (1 - p)) + (1 - y) * CHECK_COST * p
            loss = loss * (cost / cost.mean().clamp_min(1e-8))
        loss = loss.mean()
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        loss.backward()
        optimizer.step()
        print(f"Epoch {epoch + 1}/{EPOCHS}: loss={loss.item():.6f}", flush=True)
    with torch.no_grad():
        logits, attention = model(features, edges)
        return logits[test_index].sigmoid().cpu().numpy(), attention[test_index].mean(0).cpu().tolist()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device, "PyTorch:", torch.__version__, flush=True)
    patients, claims = load_input()
    sizes, edges = build_graph(patients, claims, device)
    del claims
    raw = patients.drop(columns=[PATIENT, LABEL, AMOUNT, "_merge"]).apply(pd.to_numeric, errors="coerce")
    raw = raw.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy()
    amount = pd.to_numeric(patients[AMOUNT], errors="raise").to_numpy(dtype=np.float32)
    if not np.isfinite(amount).all():
        raise ValueError("Invalid approval amount")
    amount = amount.clip(min=0)
    labels = patients[LABEL].to_numpy(dtype=np.int64)
    tensors = [torch.as_tensor(values, dtype=torch.float32, device=device) for values in (labels, amount)]
    paths = tuple(path for group in PATHS.values() for path in group)
    rows = []
    attention_rows = []
    folds = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_index, test_index) in enumerate(folds.split(raw), start=1):
        transformed = StandardScaler().fit(raw[train_index]).transform(raw)
        features = torch.as_tensor(transformed, dtype=torch.float32, device=device)
        truth, cost = labels[test_index], amount[test_index]
        lr = LogisticRegression(max_iter=500).fit(transformed[train_index], labels[train_index])
        baseline = lr.predict_proba(transformed[test_index])[:, 1]
        rows.append({"fold": fold, "model": "LR", **evaluate(truth, baseline, cost)})
        for name, selected_paths, with_cost in [
            ("Basic-BCE", ("PHP", "PDP", "PHPHP", "PDPDP"), False),
            ("CCHAN-BCE", paths, False),
            ("CCHAN-CostBCE", paths, True),
        ]:
            print(f"Fold {fold}, {name}", flush=True)
            probs, attention = train(features, *tensors, train_index, test_index,
                                     sizes, edges, selected_paths, with_cost)
            rows.append({"fold": fold, "model": name, **evaluate(truth, probs, cost)})
            attention_rows.extend(
                {"fold": fold, "model": name, "path": path, "weight": weight}
                for path, weight in zip(selected_paths, attention)
            )
        results = pd.DataFrame(rows)
        results.to_csv("fold_metrics.csv", index=False)
        results.drop(columns="fold").groupby("model").agg(["mean", "std"]).to_csv("summary.csv")
        pd.DataFrame(attention_rows).to_csv("attention.csv", index=False)
        print(results.to_string(index=False), flush=True)
    Path("run_config.json").write_text(json.dumps({
        "patients": len(labels), "fraud": int(labels.sum()), "graph_nodes": sizes,
        "folds_completed": FOLDS, "cv_folds": FOLDS, "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE, "hidden_width": WIDTH, "heads": HEADS,
        "seed": SEED, "check_cost": CHECK_COST, "lambda": LAMBDA,
        "pair_neighbors": PAIR_NEIGHBORS, "paths": PATHS, "threshold": 0.5,
        "cost_amount_source": "sum of original approved claim amounts per patient",
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
