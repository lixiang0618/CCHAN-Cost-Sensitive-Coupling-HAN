"""Resumable first-fold cross-feature training with private replay artifacts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import unittest

import numpy as np
from sklearn.model_selection import KFold
import torch

from adaptive_experiment import csv_report, evaluate, save_checkpoint, write_json
from audited_experiment import SEED, cost_bce, fold_features, helper_tensors
from audited_graph import COMPONENTS, PATHS, load_audited_inputs
from feature_cross_models import MODELS, FeatureCrossHAN, DynamicBilinear


VARIANTS = ("All", "Coupling", *(f"All-{k}" for k in COMPONENTS), *(f"Basic+{k}" for k in COMPONENTS))


def select(root):
    available = [m for m in MODELS if m != "dynamic-control"]
    runs = {m: json.loads((root / "main" / m / "result.json").read_text()) for m in available}
    ranks = dict.fromkeys(available, 0)
    for field in ("ap", "roc_auc", "savings", "monetary_recall_at_5pct"):
        def value(m):
            return (runs[m]["metrics"][field] if field != "monetary_recall_at_5pct"
                    else next(b["monetary_recall"] for b in runs[m]["budgets"] if b["fraction"] == .05))
        for model in available:
            ranks[model] += sum(value(other) > value(model) for other in available)
    return min(available, key=lambda m: (ranks[m], -runs[m]["metrics"]["ap"], m))


def paths_for(variant):
    if variant == "All":
        return PATHS
    if variant == "Coupling":
        return tuple(p for p in PATHS if set(p) & COMPONENTS.keys())
    if variant.startswith("All-"):
        return tuple(p for p in PATHS if variant[4:] not in p)
    kind = variant[6:]
    return tuple(p for p in PATHS if (set(p) & COMPONENTS.keys()) <= {kind})


class OperatorChecks(unittest.TestCase):
    def test_all_four_node_types_and_pp_symmetry(self):
        torch.manual_seed(SEED)
        features = {"P": torch.randn(5, 7), "H": torch.randn(4, 3), "D": torch.randn(4, 5)}
        pair = torch.tensor([[0, 1], [1, 3], [2, 0]])
        for name in MODELS:
            model = FeatureCrossHAN(features, PATHS, name)
            for kind in COMPONENTS:
                with self.subTest(model=name, kind=kind):
                    result = model.project_coupled(kind, features, pair)
                    self.assertEqual(result.shape, (3, 256))
                    if kind == "PP":
                        torch.testing.assert_close(result, model.project_coupled(kind, features, pair.flip(1)))
                    result.square().mean().backward()
                    grads = [p.grad for p in model.projections[kind].parameters()]
                    self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))
            if name == "dynamic-coupling":
                z = torch.randn(5, 256)
                layer = DynamicBilinear(True)
                torch.testing.assert_close(layer(z, z, pair), layer(z, z, pair.flip(1)))


def write_predictions(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Submit via a PBS GPU job")
    operator = select(args.root) if args.operator in ("winner", "winner-control") else args.operator
    args.output.mkdir(parents=True, exist_ok=True)
    if args.operator == "winner-control":
        if operator != "dynamic-coupling":
            write_json(args.output / "skipped.json", {"winner": operator, "reason": "No contextual control required"})
            return
        operator = "dynamic-control"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"Already complete: {out}", flush=True)
        return
    if args.pilot:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(OperatorChecks)
        if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
            raise SystemExit(1)
    graph, labels, amounts = load_audited_inputs(args.inputs)
    train, test = next(KFold(n_splits=10, shuffle=True, random_state=SEED).split(labels))
    device = torch.device("cuda")
    features = fold_features(graph, train, device)
    edges, pairs = helper_tensors(graph, device)
    paths = paths_for(args.variant)
    config = {"operator": operator, "variant": args.variant, "fold": 1, "epochs": args.epochs,
              "pilot": args.pilot, "train": len(train), "held_out": len(test), "seed": SEED + 1,
              "lr": .0005, "cost": .06, "lambda": .8, "width": 256, "device": torch.cuda.get_device_name(),
              "torch": str(torch.__version__), "paths": ["-".join(p) for p in paths],
              "data_manifest_sha256": hashlib.sha256((args.inputs / "SHA256SUMS").read_bytes()).hexdigest()}
    torch.manual_seed(config["seed"])
    ref = FeatureCrossHAN(features, PATHS, operator).state_dict()
    model = FeatureCrossHAN(features, paths, operator)
    model.load_state_dict({key: ref[key] for key in model.state_dict()})
    del ref
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    y, amounts_train = [torch.as_tensor(x[train], dtype=torch.float32, device=device) for x in (labels, amounts)]
    path = out / "checkpoint.pt"
    history, elapsed, peak = [], 0., 0
    if path.exists():
        saved = torch.load(path, map_location=device, weights_only=True)
        if saved["config"] != config:
            raise ValueError("Checkpoint belongs to a different configuration")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        history, elapsed, peak = saved["history"], saved["seconds"], saved["peak"]
        torch.set_rng_state(saved["cpu_rng"].cpu())
        torch.cuda.set_rng_state(saved["cuda_rng"].cpu())
    for epoch in range(len(history) + 1, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        logits, weights = model(features, edges, pairs, train)
        loss = cost_bce(logits[train], y, amounts_train)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss in epoch {epoch}")
        loss.backward()
        if args.pilot:
            for kind in model.coupled:
                operator_params = (model.dynamic_gat[0][kind].parameters() if model.dynamic_gat is not None
                                   else model.projections[kind].parameters()) if model.contextual else model.projections[kind].parameters()
                if not any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                           for p in operator_params):
                    raise RuntimeError(f"Missing or invalid coupling gradient for {kind}")
        opt.step()
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        peak = max(peak, torch.cuda.max_memory_allocated())
        history.append({"epoch": epoch, "loss": loss.item(),
                        **dict(zip(config["paths"], weights.detach().cpu().tolist()))})
        save_checkpoint(path, {"config": config, "model": model.state_dict(), "optimizer": opt.state_dict(),
                               "history": history, "seconds": elapsed, "peak": peak,
                               "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()})
        csv_report(out / "path_trace.csv", history)
        print(f"{operator} {args.variant} epoch {epoch}/{args.epochs} loss={loss.item():.6f} peak={peak}", flush=True)
    result = {"config": config, "train_seconds": elapsed, "peak_gpu_bytes": peak,
              "parameters": sum(p.numel() for p in model.parameters())}
    if not args.pilot:
        opt.zero_grad(set_to_none=True)
        model.eval()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.inference_mode():
            logits, weights = model(features, edges, pairs, train)
            probabilities = logits.sigmoid().cpu().numpy()
        torch.cuda.synchronize()
        result["inference_seconds"] = time.perf_counter() - start
        result["metrics"], result["budgets"] = evaluate(labels[test], probabilities[test], amounts[test])
        last = np.array([[r[k] for k in config["paths"]] for r in history[-20:]])
        ranks = np.argsort(np.argsort(-last, axis=1, kind="stable"), axis=1, kind="stable") + 1
        csv_report(out / "path_summary.csv", [
            {"path": p, "final": value, "last20_mean": last[:, i].mean(), "last20_std": last[:, i].std(),
             "last20_mean_rank": ranks[:, i].mean(), "last20_rank_std": ranks[:, i].std()}
            for i, (p, value) in enumerate(zip(config["paths"], weights.cpu().tolist()))])
        write_predictions(out / "private_predictions.npz", row_index=np.arange(len(labels)),
                          train=train, test=test, labels=labels, amounts=amounts,
                          logits=logits.cpu().numpy(), probabilities=probabilities)
    write_json(out / "result.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--operator", required=True, choices=(*MODELS, "winner", "winner-control"))
    p.add_argument("--variant", default="All", choices=VARIANTS)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--pilot", action="store_true")
    run(p.parse_args())
