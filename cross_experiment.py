"""Fixed first-fold comparison of concatenation and cross-entity operators."""

import argparse
import gc
import json
import time
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch

from audited_experiment import SEED, VARIANTS, cost_bce, fold_features, helper_tensors, matched_budgets, metrics
from audited_graph import COMPONENTS, PATH_GROUPS, PATHS, load_audited_inputs
from cross_coupling import CrossCCHAN, DCNCoupling, FMCoupling


EPOCHS = 200
LR = 5e-4
OPERATORS = ("Concat", "FM", "DCN")


class OperatorChecks(unittest.TestCase):
    def test_zero_symmetry_shapes_and_optimizer(self):
        torch.manual_seed(SEED)
        for factory in (FMCoupling, DCNCoupling):
            for kind, dimensions in {"PP": (5, 5), "PH": (5, 3), "PD": (5, 4), "HD": (3, 4)}.items():
                with self.subTest(operator=factory.__name__, node=kind):
                    symmetric = kind == "PP"
                    extra = {"chunk_size": 2} if factory is DCNCoupling else {}
                    operator = factory(*dimensions, 11, symmetric=symmetric, **extra)
                    left, right = torch.randn(7, dimensions[0]), torch.randn(7, dimensions[1])
                    if symmetric:
                        right = left
                    pairs = torch.tensor([[0, 2], [1, 3], [2, 5], [4, 6], [0, 1]])
                    result = operator(left, right, pairs)
                    self.assertEqual(result.shape, (5, 11))
                    if symmetric:
                        torch.testing.assert_close(result, operator(left, left, pairs.flip(1)))
                        changed = torch.randn_like(left)
                        torch.testing.assert_close(operator(left, changed, pairs),
                                                   operator(changed, left, pairs.flip(1)))
                        # For PP a single feature table represents both members. Zero one
                        # endpoint by changing that row, not by supplying a second table.
                        for side in (0, 1):
                            one_pair = pairs[:1]
                            changed = left.clone()
                            changed[one_pair[0, side]] = 0
                            torch.testing.assert_close(operator(changed, changed, one_pair), torch.zeros(1, 11))
                    for a, b in ((torch.zeros_like(left), right), (left, torch.zeros_like(right))):
                        torch.testing.assert_close(operator(a, b, pairs), torch.zeros_like(result))
                    optimizer = torch.optim.Adam(operator.parameters(), lr=LR)
                    before = {name: p.detach().clone() for name, p in operator.named_parameters()}
                    result.square().mean().backward()
                    optimizer.step()
                    for name, param in operator.named_parameters():
                        self.assertTrue(torch.isfinite(param.grad).all())
                        self.assertGreater(float(param.grad.abs().sum()), 0)
                        self.assertFalse(torch.equal(before[name], param))

    def test_matches_explicit_cross_formula(self):
        torch.manual_seed(SEED)
        a, b = torch.randn(5, 7), torch.randn(4, 3)
        pairs = torch.tensor([[0, 1], [3, 2], [4, 0]])
        i, j = pairs.T
        fm = FMCoupling(7, 3, 4, rank=2)
        torch.testing.assert_close(fm(a, b, pairs), fm.output(fm.left(a[i]) * fm.right(b[j])))
        dcn = DCNCoupling(7, 3, 4, chunk_size=1)
        cross = torch.cat((a[i] * dcn.to_left(b[j]), b[j] * dcn.to_right(a[i])), dim=1)
        torch.testing.assert_close(dcn(a, b, pairs), dcn.output(cross))

    def test_baseline_is_identical_without_coupled_paths(self):
        features = {k: torch.empty(2, d) for k, d in {"P": 5, "H": 3, "D": 4}.items()}
        states = []
        for operator in OPERATORS:
            torch.manual_seed(SEED)
            states.append(CrossCCHAN(features, VARIANTS["Basic"], operator, 4, 2).state_dict())
        for state in states[1:]:
            self.assertEqual(state.keys(), states[0].keys())
            for key in state:
                torch.testing.assert_close(state[key], states[0][key])


def prepare(root):
    if not torch.cuda.is_available():
        raise RuntimeError("Enable the Kaggle GPU")
    device = torch.device("cuda")
    graph, labels, amounts = load_audited_inputs(root)
    train, test = next(KFold(n_splits=10, shuffle=True, random_state=SEED).split(labels))
    assert len(np.intersect1d(train, test)) == 0
    features = fold_features(graph, train, device)
    edges, pairs = helper_tensors(graph, device)
    y = torch.as_tensor(labels[train], device=device, dtype=torch.float32)
    cost = torch.as_tensor(amounts[train], device=device, dtype=torch.float32)
    return graph, labels, amounts, train, test, features, edges, pairs, y, cost


def validate_real(root, destination):
    graph, _, _, train, _, features, edges, pairs, y, cost = prepare(root)
    results = {}
    for operator in ("FM", "DCN"):
        torch.manual_seed(SEED + 1)
        torch.cuda.reset_peak_memory_stats()
        model = CrossCCHAN(features, PATHS, operator).cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        learnable = {name: p for name, p in model.named_parameters()
                     if name.split(".")[0] == "projections" and name.split(".")[1] in COMPONENTS}
        before = {name: p.detach().clone() for name, p in learnable.items()}
        logits, weights = model(features, edges, pairs, train)
        assert logits.shape == (graph.sizes["P"],) and weights.shape == (len(PATHS),)
        loss = cost_bce(logits[train], y, cost)
        assert torch.isfinite(loss)
        loss.backward()
        optimizer.step()
        changed = {}
        for name, param in learnable.items():
            if param.grad is None or not torch.isfinite(param.grad).all() or torch.equal(before[name], param):
                raise RuntimeError(f"Coupling parameter did not update: {operator} {name}")
            changed[name] = float(param.grad.norm())
        results[operator] = {"loss": float(loss.detach()), "updated_parameters": changed,
                             "peak_allocated_bytes": torch.cuda.max_memory_allocated()}
        print(operator, results[operator], flush=True)
        del model, optimizer, learnable, before, logits, loss
        torch.cuda.empty_cache()
    (destination / "cross_validation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


def configurations(operator, worker=0, workers=1):
    variants = {**VARIANTS, **PATH_GROUPS}
    names = ("All", "Coupling", "All-PP", "All-PH", "All-PD", "All-HD", "direct", "group", "enhanced")
    if operator == "Concat":
        names += ("Basic",)
    return {k: variants[k] for k in names[worker::workers]}


def measure_storage(graph, features, model, variant):
    rows = []
    for kind, (left, right) in COMPONENTS.items():
        if kind not in model.projections:
            continue
        module = model.projections[kind]
        native = getattr(module, "interaction_dim", features[left].shape[1] + features[right].shape[1])
        count = len(graph.pairs[kind])
        rows.append({
            "operator": model.operator, "variant": variant, "coupling": kind, "nodes": count,
            "interaction_dim": native, "han_dim": 256,
            "pair_index_bytes": graph.pairs[kind].nbytes,
            "native_dense_fp32_bytes_if_materialized": count * native * 4,
            "han_activation_fp32_bytes": count * 256 * 4,
            "coupling_parameters": sum(p.numel() for p in module.parameters()),
        })
    return rows


def experiment(root, destination, operator, worker=0, workers=1):
    graph, labels, amounts, train, test, features, edges, pairs, y, cost = prepare(root)
    results, budgets, attention, storage, attention_trace = [], [], [], [], []
    torch.manual_seed(SEED + 1)
    reference = CrossCCHAN(features, PATHS, operator).state_dict()
    for variant, paths in configurations(operator, worker, workers).items():
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(SEED + 1)
        model = CrossCCHAN(features, paths, operator)
        model.load_state_dict({key: reference[key] for key in model.state_dict()})
        model.cuda()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        print(f"START {operator} {variant}", flush=True)
        history = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for epoch in range(1, EPOCHS + 1):
            optimizer.zero_grad(set_to_none=True)
            logits, weights = model(features, edges, pairs, train)
            loss = cost_bce(logits[train], y, cost)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{operator} {variant}: nonfinite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            if variant == "All":
                history.append(weights.detach())
            if epoch in (1, 50, 100, 150, EPOCHS):
                print(f"{operator} {variant} epoch {epoch}/{EPOCHS} loss {loss.item():.6f}", flush=True)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated()
        model.eval()
        with torch.inference_mode():
            logits, weights = model(features, edges, pairs, train)
            scores = logits[test].sigmoid().cpu().numpy()
        measured = metrics(labels[test], scores, amounts[test])
        row = {"operator": operator, "variant": variant, **measured,
               "parameters": sum(p.numel() for p in model.parameters()),
               "peak_gpu_bytes": peak, "train_seconds": elapsed}
        results.append(row)
        attention.extend({"operator": operator, "variant": variant, "path": "-".join(path),
                          "group": group, "coupled": bool(set(path) & COMPONENTS.keys()), "weight": w}
                         for path, w in zip(paths, weights.cpu().tolist())
                         for group, members in PATH_GROUPS.items() if path in members)
        if history:
            attention_trace = [
                {"operator": operator, "variant": variant, "epoch": epoch, "path": "-".join(path), "weight": w}
                for epoch, snapshot in enumerate(torch.stack(history).cpu().tolist(), 1)
                for path, w in zip(paths, snapshot)
            ]
        budgets.extend({"operator": operator, "variant": variant, **row}
                       for row in matched_budgets(labels[test], scores, amounts[test]))
        storage.extend(measure_storage(graph, features, model, variant))
        for name, rows in (("metrics", results), ("attention", attention), ("budgets", budgets), ("storage", storage)):
            pd.DataFrame(rows).to_csv(destination / f"cross_{operator.lower()}_{name}.csv", index=False)
        if attention_trace:
            pd.DataFrame(attention_trace).to_csv(destination / f"cross_{operator.lower()}_attention_trace.csv", index=False)
        print("RESULT", json.dumps({k: float(v) if isinstance(v, np.number) else v for k, v in row.items()}), flush=True)
        del model, optimizer, logits, weights, loss
    config = {"fold": 1, "folds": 10, "training": len(train), "test": len(test), "epochs": EPOCHS,
              "seed": SEED, "optimizer": "Adam", "learning_rate": LR, "loss": "Cost-BCE",
              "threshold": 0.5, "device": torch.cuda.get_device_name(), "han_dim": 256,
              "pp_pairs": graph.sizes["PP"]}
    (destination / f"cross_{operator.lower()}_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("task", choices=("validate", *OPERATORS))
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.task == "validate":
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(OperatorChecks)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
        validate_real(args.inputs, args.output)
    else:
        experiment(args.inputs, args.output, args.task, args.worker, args.workers)


if __name__ == "__main__":
    main()
