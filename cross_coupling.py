"""Cross-entity features only, with a shared downstream audited HAN."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from audited_experiment import CCHAN
from audited_graph import COMPONENTS


class FMCoupling(nn.Module):
    def __init__(self, left_dim, right_dim, width, symmetric=False, rank=64):
        super().__init__()
        self.symmetric = symmetric
        self.left = nn.Linear(left_dim, rank, bias=False)
        self.right = None if symmetric else nn.Linear(right_dim, rank, bias=False)
        self.output = nn.Linear(rank, width, bias=False)
        self.interaction_dim = rank

    def forward(self, left, right, pairs):
        i, j = pairs.T
        a = self.left(left)
        if self.symmetric:
            b = a if right is left else self.left(right)
        else:
            b = self.right(right)
        return self.output(a[i] * b[j])


class DCNCoupling(nn.Module):
    def __init__(self, left_dim, right_dim, width, symmetric=False, chunk_size=8192):
        super().__init__()
        self.symmetric = symmetric
        self.chunk_size = chunk_size
        self.to_left = nn.Linear(right_dim, left_dim, bias=False)
        self.to_right = None if symmetric else nn.Linear(left_dim, right_dim, bias=False)
        self.interaction_dim = left_dim if symmetric else left_dim + right_dim
        self.output = nn.Linear(self.interaction_dim, width, bias=False)

    def _chunk(self, left, right, transformed_left, transformed_right, pairs):
        i, j = pairs.T
        left_cross = left[i] * transformed_right[j]
        right_cross = right[j] * transformed_left[i]
        if self.symmetric:
            return self.output((left_cross + right_cross) * 0.5)
        return self.output(torch.cat((left_cross, right_cross), dim=1))

    def forward(self, left, right, pairs):
        transformed_right = self.to_left(right)
        if self.symmetric:
            transformed_left = transformed_right if left is right else self.to_left(left)
        else:
            transformed_left = self.to_right(left)
        encoded = []
        for chunk in pairs.split(self.chunk_size):
            args = (left, right, transformed_left, transformed_right, chunk)
            if self.training and torch.is_grad_enabled():
                encoded.append(checkpoint(self._chunk, *args, use_reentrant=False))
            else:
                encoded.append(self._chunk(*args))
        return torch.cat(encoded)


class CrossCCHAN(CCHAN):
    def __init__(self, features, paths, operator, hidden_per_head=64, heads=4):
        dimensions = {k: x.shape[1] for k, x in features.items()}
        dimensions.update({k: dimensions[i] + dimensions[j] for k, (i, j) in COMPONENTS.items()})
        super().__init__(dimensions, paths, hidden_per_head, heads)
        if operator not in ("Concat", "FM", "DCN"):
            raise ValueError(f"Unknown operator {operator}")
        self.operator = operator
        if operator == "Concat":
            return
        factory = {"FM": FMCoupling, "DCN": DCNCoupling}[operator]
        for kind, (left, right) in COMPONENTS.items():
            if kind in self.projections:
                self.projections[kind] = factory(
                    dimensions[left], dimensions[right], hidden_per_head * heads, symmetric=kind == "PP"
                )

    def project_coupled(self, kind, features, pairs):
        if self.operator == "Concat":
            return super().project_coupled(kind, features, pairs)
        left, right = COMPONENTS[kind]
        return self.projections[kind](features[left], features[right], pairs)
