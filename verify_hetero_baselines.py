"""CUDA forward/backward checks using a synthetic P-H-D graph and no real folds."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

from audited_experiment import cost_bce
from hetero_baselines import load_model
from hetero_data import TypedInput


def main():
    source, name = Path(sys.argv[1]), sys.argv[2]
    device = torch.device("cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("Need a Kaggle GPU")
    torch.manual_seed(42)
    edge = np.stack((np.tile(np.arange(24), 2), np.r_[np.arange(24), np.roll(np.arange(24), 1)]))
    types = ("P", "H", "D")
    graph = SimpleNamespace(edges={(a, b): edge if a < b else edge[::-1].copy()
                                   for a in types for b in types if a != b})
    features = {k: torch.randn(24, 5 + i, device=device) for i, k in enumerate(types)}
    model = load_model(name, TypedInput(graph, features, device), source).to(device)
    ids = torch.arange(12, device=device)
    logits = model(ids)
    assert logits.shape == (12, 2) and torch.isfinite(logits).all()
    labels = (ids % 2).float()
    loss = cost_bce(logits[:, 1] - logits[:, 0], labels, labels + .01)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and any(g.abs().max() > 0 for g in grads)
    model.eval()
    with torch.no_grad():
        logits = model(ids, capture=True)
        assert logits.shape == (12, 2) and torch.isfinite(logits).all()
    print(json.dumps({"model": name, "ok": True, "gpu": torch.cuda.get_device_name()}), flush=True)


if __name__ == "__main__":
    main()
