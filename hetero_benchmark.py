"""Official heterogeneous baselines on the audited ten-fold split."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import torch
from torch.nn import functional as F

from adaptive_experiment import evaluate, save_checkpoint, write_json
from audited_experiment import CHECK_COST, LAMBDA, SEED, cost_bce, fold_features
from audited_graph import load_audited_inputs
from feature_cross_run import write_predictions
from hetero_baselines import load_model
from hetero_data import TypedInput


def binary(logits):
    return logits[:, 1] - logits[:, 0]


def terms(logit, labels, amount):
    probability = logit.sigmoid()
    weights = torch.where(labels.bool(), LAMBDA * CHECK_COST * probability + amount * (1 - probability),
                          CHECK_COST * probability)
    return weights * F.binary_cross_entropy_with_logits(logit, labels, reduction="none"), weights


def train_epoch(model, batches, y, amounts, loss_name):
    if len(batches) == 1:
        ids = batches[0]
        logits = binary(model(ids))
        loss = (cost_bce(logits, y[ids], amounts[ids]) if loss_name == "Cost-BCE"
                else F.binary_cross_entropy_with_logits(logits, y[ids]))
        loss.backward()
        return loss.detach().item()
    if loss_name == "BCE":
        total, size = 0., sum(len(ids) for ids in batches)
        for ids in batches:
            loss = F.binary_cross_entropy_with_logits(binary(model(ids)), y[ids], reduction="sum") / size
            loss.backward()
            total += loss.detach().item()
        return total
    # A two-pass quotient gradient preserves Eq. (12)'s entire training-fold
    # normalization while discarding each token batch graph after backward.
    rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state()
    with torch.no_grad():
        numerator, denominator = 0., 0.
        for ids in batches:
            a, b = terms(binary(model(ids)), y[ids], amounts[ids])
            numerator += a.sum().item()
            denominator += b.sum().item()
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0:
        raise FloatingPointError("Invalid full training-fold Cost-BCE")
    torch.set_rng_state(rng)
    torch.cuda.set_rng_state(cuda_rng)
    quotient = numerator / denominator
    for ids in batches:
        a, b = terms(binary(model(ids)), y[ids], amounts[ids])
        ((a.sum() - quotient * b.sum()) / denominator).backward()
    return quotient


def predict(model, batches):
    values, total_attention, count = [], None, 0
    model.eval()
    with torch.inference_mode():
        for ids in batches:
            values.append(binary(model(ids, capture=True)).cpu())
            if model.attention is not None:
                measured = model.attention.cpu() * len(ids)
                total_attention = measured if total_attention is None else total_attention + measured
                count += len(ids)
    return torch.cat(values).numpy(), total_attention.div(count).tolist() if count else None


def inspect_cost(y, p, amount):
    order = np.argsort(-p, kind="stable")
    truth, money = y[order] == 1, amount[order]
    k = np.arange(len(y) + 1)
    tp = np.r_[0, truth.cumsum()]
    recovered = np.r_[0., np.cumsum(np.where(truth, money, 0), dtype=np.float64)]
    cost = amount[y == 1].sum() - recovered + CHECK_COST * (k - tp + LAMBDA * tp)
    return pd.DataFrame({"k": k, "cost": cost, "monetary_recall": recovered / amount[y == 1].sum()})


def lookup(source, variant):
    return json.loads((source / "hetero_upstream.json").read_text(encoding="utf-8"))[variant]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("sources", type=Path)
    parser.add_argument("model", choices=("han", "magnn", "hgt", "simplehgn", "sehgnn", "hinormer", "phgt"))
    parser.add_argument("--loss", required=True, choices=("BCE", "Cost-BCE"))
    parser.add_argument("--fold-start", type=int, default=1)
    parser.add_argument("--fold-end", type=int, default=10)
    args = parser.parse_args()
    if not 1 <= args.fold_start <= args.fold_end <= 10:
        parser.error("Fold range must lie inside 1–10")
    device = torch.device("cuda")
    start = time.perf_counter()
    graph, labels, amounts = load_audited_inputs(args.inputs, base_only=True)
    graph_setup_seconds = time.perf_counter() - start
    y, money = [torch.as_tensor(v, dtype=torch.float32, device=device) for v in (labels, amounts)]
    source = lookup(Path(__file__).parent, args.model)
    for fold, (train, test) in enumerate(KFold(10, shuffle=True, random_state=SEED).split(labels), 1):
        if not args.fold_start <= fold <= args.fold_end:
            continue
        out = args.output / args.model / args.loss / f"fold-{fold:02d}"
        out.mkdir(parents=True, exist_ok=True)
        if (out / "result.json").is_file():
            continue
        start = time.perf_counter()
        torch.manual_seed(SEED + fold)
        torch.cuda.reset_peak_memory_stats()
        model = load_model(args.model, TypedInput(graph, fold_features(graph, train, device), device),
                           args.sources).to(device)
        torch.cuda.synchronize()
        preprocessing = time.perf_counter() - start
        torch.cuda.reset_peak_memory_stats()
        opt = torch.optim.Adam(model.parameters(), lr=.0005)
        batch = {"hinormer": 256, "phgt": 256, "magnn": 1024}.get(args.model, len(labels))
        batches = torch.as_tensor(train, device=device).split(batch)
        history, seconds = [], 0.
        config = {"model": args.model, "fold": fold, "loss": args.loss, "upstream": source,
                  "epochs": 200, "lr": .0005, "batch_size": batch, "fold_seed": SEED,
                  "input_hash": hashlib.sha256((args.inputs / "SHA256SUMS").read_bytes()).hexdigest(),
                  "dtype": "float32", "hardware": torch.cuda.get_device_name(), "torch": str(torch.__version__)}
        checkpoint = out / "checkpoint.pt"
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["config"] != config:
                raise ValueError("Checkpoint config mismatch")
            model.load_state_dict(saved["model"])
            opt.load_state_dict(saved["optimizer"])
            torch.set_rng_state(saved["rng"])
            torch.cuda.set_rng_state(saved["cuda_rng"])
            history, seconds = saved["history"], saved["seconds"]
        for epoch in range(len(history) + 1, config["epochs"] + 1):
            model.train()
            opt.zero_grad(set_to_none=True)
            start = time.perf_counter()
            loss = train_epoch(model, batches, y, money, args.loss)
            if not np.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in fold {fold}, epoch {epoch}")
            opt.step()
            torch.cuda.synchronize()
            seconds += time.perf_counter() - start
            history.append(loss)
            if epoch % 10 == 0:
                save_checkpoint(checkpoint, {"config": config, "model": model.state_dict(), "optimizer": opt.state_dict(),
                                    "history": history, "seconds": seconds, "rng": torch.get_rng_state(),
                                    "cuda_rng": torch.cuda.get_rng_state()})
                print(f"{args.model} {args.loss} fold={fold}/10 epoch={epoch}/200 loss={loss:.7f}", flush=True)
        peak = torch.cuda.max_memory_allocated()
        start = time.perf_counter()
        logits, attention = predict(model, torch.as_tensor(test, device=device).split(batch))
        torch.cuda.synchronize()
        inference = time.perf_counter() - start
        p = torch.from_numpy(logits).sigmoid().numpy()
        metrics, budgets = evaluate(labels[test], p, amounts[test])
        write_predictions(out / "private_holdout_scores.npz", row=test, labels=labels[test],
                          amounts=amounts[test], scores=p, logits=logits)
        inspect_cost(labels[test], p, amounts[test]).to_csv(out / "topk.csv", index=False)
        write_json(out / "result.json", {"config": config, "metrics": metrics, "budgets": budgets,
            "paths": list(getattr(model, "aggregated", {})) if args.model == "sehgnn"
            else (["PHP", "PDP", "PHDP", "PDHP"] if attention is not None else None),
            "path_attention": attention, "params": sum(w.numel() for w in model.parameters()),
            "peak_gpu_bytes": peak, "preprocess_seconds": preprocessing, "graph_load_seconds": graph_setup_seconds,
            "train_seconds": seconds, "inference_seconds": inference})
        del model, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
