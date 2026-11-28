"""Run resumable adaptive single-fold experiments on a PBS GPU compute node."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
from sklearn.model_selection import KFold
import torch

from adaptive_paths import AdaptiveCCHAN, Relations, manual_paths, path_mass
from audited_experiment import cost_bce, fold_features, metrics, SEED
from audited_graph import COMPONENTS, load_audited_inputs


OPERATORS = ("Basic", "Concat", "FM", "DCN")
VARIANTS = ("All", "Coupling", *(f"All-{k}" for k in COMPONENTS),
            *(f"Basic+{k}" for k in COMPONENTS), "Hops1", "Hops2", "Hops3", "NoSemantic")
BUDGETS = (.01, .05, .1, .2, .5)


def atomic_text(path, value):
    staging = path.with_suffix(path.suffix + ".tmp")
    with staging.open("w", encoding="utf-8") as handle:
        handle.write(value)
        handle.flush()
        os.fsync(handle.fileno())
    staging.replace(path)


def write_json(path, value):
    atomic_text(path, json.dumps(value, indent=2, default=lambda x: x.item()))


def csv_report(path, rows):
    if not rows:
        return
    staging = path.with_suffix(path.suffix + ".tmp")
    with staging.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    staging.replace(path)


def evaluate(y, probabilities, amount):
    result = metrics(y, probabilities, amount)
    order = np.argsort(-probabilities, kind="stable")
    budgets = []
    for fraction in BUDGETS:
        k = round(fraction * len(y))
        selected = np.zeros(len(y), dtype=bool)
        selected[order[:k]] = True
        row = metrics(y, probabilities, amount, selected)
        budgets.append({"fraction": fraction, "k": k, **{key: row[key] for key in ("precision", "recall", "savings")},
                        "monetary_recall": amount[selected & (y == 1)].sum() / amount[y == 1].sum()})
    return result, budgets


def settings(operator, variant):
    allowed = {"P", "H", "D"}
    if operator != "Basic":
        allowed.update(COMPONENTS)
    if variant.startswith("All-"):
        allowed.remove(variant[4:])
    if variant.startswith("Basic+"):
        allowed = {"P", "H", "D", variant[6:]}
    hops = int(variant[-1]) if variant.startswith("Hops") else 4
    return allowed, hops, variant != "NoSemantic", variant == "Coupling"


def explain(relations, history, config, output, final_weights):
    paths = relations.paths(config["hops"])
    coupling = np.array([bool(set(p) & COMPONENTS.keys()) for p in paths])
    if config["coupling_only"]:
        paths = [p for p, keep in zip(paths, coupling) if keep]
    weights = np.asarray([r["relations"] for r in history])
    beta = np.asarray([r["semantic"] for r in history])
    masses = np.stack([(path_mass(weights, relations.names, p) * beta).sum(1) for p in paths], axis=1)
    legal_total = masses.sum(1)
    normalized = masses / legal_total[:, None]
    final_alpha = np.asarray(final_weights["relations"])
    final_beta = np.asarray(final_weights["semantic"])
    final_mass = np.array([(path_mass(final_alpha, relations.names, p) * final_beta).sum() for p in paths])
    final_normalized = final_mass / final_mass.sum()
    # Ranks are computed on normalized mass, including non-top-20 paths.
    rank = np.argsort(np.argsort(-normalized, axis=1, kind="stable"), axis=1, kind="stable") + 1
    window = normalized[-20:]
    means = window.mean(0)
    manual = manual_paths()
    rows = [{"path": "-".join(p), "length": len(p) - 1,
             "manual": next((name for name, ep in manual.items() if ep == p), ""),
             "mass": final_mass[i], "normalized": final_normalized[i], "last20_mean": means[i],
             "last20_mean_rank": rank[-20:, i].mean(), "last20_rank_std": rank[-20:, i].std()}
            for i, p in enumerate(paths)]
    by_epoch = []
    for epoch, (mass, normalized_mass) in enumerate(zip(legal_total, normalized), 1):
        item = {"epoch": epoch, "retained_mass_before_normalization": mass}
        item["basic"] = sum(w for p, w in zip(paths, normalized_mass) if not set(p) & COMPONENTS.keys())
        item["coupling"] = 1 - item["basic"]
        for kind in COMPONENTS:
            item[kind] = sum(w for p, w in zip(paths, normalized_mass) if kind in p)
        for length in range(config["hops"] + 1):
            item[f"length_{length}"] = sum(w for p, w in zip(paths, normalized_mass) if len(p) == length + 1)
        by_epoch.append(item)
    csv_report(output / "path_mass_by_epoch.csv", by_epoch)
    ordered = sorted(rows, key=lambda r: -r["last20_mean"])
    csv_report(output / "all_effective_paths.csv", ordered)
    csv_report(output / "top20_paths.csv", ordered[:20])
    csv_report(output / "effective_path_trace.csv", (
        [{"epoch": epoch, "path": "-".join(path), "normalized": value}
         for epoch, values in enumerate(normalized, 1) for path, value in zip(paths, values)]
    ))
    write_json(output / "manual_path_comparison.json", {
        label: next((row for row in rows if row["path"] == "-".join(p)), None)
        for label, p in manual.items()})
    top = [p for p, _ in sorted(zip(paths, means), key=lambda pair: -pair[1])
           if len(p) > 1][:5]
    return top


def save_checkpoint(destination, payload):
    interim = destination.with_suffix(".tmp")
    with interim.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    interim.replace(destination)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("Run on an NSCC GPU compute node via PBS")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "result.json").exists():
        print(f"Already complete: {out}", flush=True)
        return
    graph, labels, amounts = load_audited_inputs(args.inputs)
    train, test = next(KFold(n_splits=10, shuffle=True, random_state=SEED).split(labels))
    device = torch.device("cuda")
    features = fold_features(graph, train, device)
    pairs = {k: torch.as_tensor(v, device=device) for k, v in graph.pairs.items()}
    allowed, hops, semantic, coupling_only = settings(args.operator, args.variant)
    relations = Relations(graph, allowed, device)
    config = {"operator": args.operator, "variant": args.variant, "hops": hops, "channels": 4,
              "semantic": semantic, "coupling_only": coupling_only, "epochs": args.epochs,
              "width": 256, "seed": SEED + 1, "lr": .0005, "fold": 1, "pilot": args.pilot,
              "nodes": {k: graph.sizes[k] for k in sorted(allowed)}, "relations": list(relations.names),
              "device": torch.cuda.get_device_name()}
    config["input_manifest_sha256"] = hashlib.sha256((args.inputs / "SHA256SUMS").read_bytes()).hexdigest()
    torch.manual_seed(config["seed"])
    model = AdaptiveCCHAN(features, relations, "Concat" if args.operator == "Basic" else args.operator,
                          hops=hops, semantic=semantic, coupling_only=coupling_only).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config["lr"])
    y, monetary = [torch.as_tensor(x[train], dtype=torch.float32, device=device) for x in (labels, amounts)]
    checkpoint_path = out / "checkpoint.pt"
    history, elapsed, peak, first = [], 0., 0, 1
    if checkpoint_path.exists():
        previous = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if previous["config"] != config:
            raise ValueError("Checkpoint does not match the requested configuration")
        model.load_state_dict(previous["model"])
        opt.load_state_dict(previous["optimizer"])
        history, elapsed, peak = previous["history"], previous["seconds"], previous["peak"]
        first = len(history) + 1
    for epoch in range(first, args.epochs + 1):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        model.train()
        opt.zero_grad(set_to_none=True)
        before = model.selectors.detach().clone() if args.pilot else None
        logits, alpha, beta = model(features, pairs, train)
        loss = cost_bce(logits[train], y, monetary)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        loss.backward()
        if args.pilot and (not torch.isfinite(model.selectors.grad).all() or model.selectors.grad.abs().sum() == 0):
            raise RuntimeError("Selectors did not receive a finite nonzero gradient")
        opt.step()
        if args.pilot and torch.equal(before, model.selectors):
            raise RuntimeError("Optimizer did not update relation selectors")
        torch.cuda.synchronize()
        elapsed += time.perf_counter() - start
        peak = max(peak, torch.cuda.max_memory_allocated())
        history.append({"epoch": epoch, "loss": loss.item(), "relations": alpha.detach().cpu().tolist(),
                        "semantic": beta.detach().cpu().tolist()})
        save_checkpoint(checkpoint_path, {"config": config, "model": model.state_dict(),
                                         "optimizer": opt.state_dict(), "history": history,
                                         "seconds": elapsed, "peak": peak})
        write_json(out / "weight_trace.json", {"relation_names": relations.names,
                                              "sampling_point": "before the epoch optimizer step", "epochs": history})
        print(f"{args.operator} {args.variant} epoch {epoch} loss {loss.item():.6f} peak {peak}", flush=True)
    report = {"config": config, "parameters": sum(p.numel() for p in model.parameters()),
              "train_seconds": elapsed, "peak_gpu_bytes": peak}
    if not args.pilot:
        model.eval()
        torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            logits, alpha, beta = model(features, pairs, train)
            probabilities = logits[test].sigmoid().cpu().numpy()
        torch.cuda.synchronize()
        report["inference_seconds"] = time.perf_counter() - start
        report["metrics"], report["budgets"] = evaluate(labels[test], probabilities, amounts[test])
        final_weights = {"relations": alpha.cpu().tolist(), "semantic": beta.cpu().tolist()}
        write_json(out / "final_weights.json", {"relation_names": relations.names, **final_weights})
        top = explain(relations, history, config, out, final_weights)
        if args.variant == "All":
            removals = []
            for count in (1, 3, 5):
                with torch.no_grad():
                    removed = model(features, pairs, train, remove_paths=top[:count])[0][test].sigmoid().cpu().numpy()
                result, budget = evaluate(labels[test], removed, amounts[test])
                removals.append({"removed": ["-".join(p) for p in top[:count]], "metrics": result, "budgets": budget})
            write_json(out / "removed_paths.json", removals)
        # Patient-level outputs remain in private NSCC storage; no IDs are exported.
        np.savez_compressed(out / "private_holdout_scores.npz", scores=probabilities,
                            labels=labels[test], amount=amounts[test])
    write_json(out / "result.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--operator", choices=OPERATORS, required=True)
    parser.add_argument("--variant", choices=VARIANTS, default="All")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    if args.operator == "Basic" and args.variant != "All":
        parser.error("Adaptive-Basic is shared and is run once")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    run(args)
