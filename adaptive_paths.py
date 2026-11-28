"""GTN-style learned relation products, applied to features with sparse SpMM."""

import itertools

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from audited_graph import COMPONENTS, PATHS
from cross_coupling import DCNCoupling, FMCoupling


class FixedSpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, matrix, transpose):
        ctx.save_for_backward(transpose)
        return torch.sparse.mm(matrix, values)

    @staticmethod
    def backward(ctx, grad):
        transpose, = ctx.saved_tensors
        return torch.sparse.mm(transpose, grad.contiguous()), None, None


class Relations:
    def __init__(self, graph, types, device):
        self.types = tuple(sorted(types))
        self.sizes = graph.sizes
        self.names = ("I", *sorted(f"{a}->{b}" for (a, b), e in graph.edges.items()
                                  if a in types and b in types and e.shape[1]))
        self.cpu = {}
        self.gpu = {}
        for name in self.names[1:]:
            a, b = name.split("->")
            src, dst = graph.edges[a, b]
            mat = csr_matrix((np.ones(len(src), dtype=np.float32), (dst, src)),
                             shape=(self.sizes[b], self.sizes[a]))
            self.cpu[name] = mat
            degree = np.maximum(np.asarray(mat.sum(1)).ravel(), 1)
            normalized = mat.multiply((1 / degree)[:, None]).tocsr()
            self.gpu[name] = tuple(self.as_tensor(x, device) for x in (normalized, normalized.T.tocsr()))

    @staticmethod
    def as_tensor(matrix, device):
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, device=device),
            torch.as_tensor(matrix.indices, device=device),
            torch.as_tensor(matrix.data, device=device), size=matrix.shape, device=device)

    def apply(self, name, values):
        return FixedSpMM.apply(values, *self.gpu[name])

    def paths(self, hops):
        """Enumerate type-valid paths ending at P with at least one real walk."""
        paths = [("P",)]
        incoming = {b: [(a, f"{a}->{b}") for a in self.types if f"{a}->{b}" in self.cpu]
                    for b in self.types}

        def visit(path, mask):
            if len(path) > hops:
                return
            for source, name in incoming[path[0]]:
                alive = self.cpu[name].T @ mask > 0
                if alive.any():
                    longer = (source, *path)
                    paths.append(longer)
                    visit(longer, alive.astype(np.float32))

        visit(("P",), np.ones(self.sizes["P"], np.float32))
        return paths


def path_mass(weights, names, path):
    """Sum weights over all identity placements yielding the same effective path."""
    steps = tuple(names.index(f"{a}->{b}") for a, b in zip(path, path[1:]))
    length = weights.shape[-2]
    total = weights[..., 0, 0] * 0
    for slots in itertools.combinations(range(length), len(steps)):
        choice = dict(zip(slots, steps))
        total = total + weights[..., range(length), [choice.get(i, 0) for i in range(length)]].prod(-1)
    return total


def manual_paths():
    endpoints = {
        "P": ("P",), "H": ("P",), "D": ("P",), "PH": ("P",), "PP": ("P",)
    }
    return {"-".join(p): p if p[-1] == "P" else (*p, *endpoints[p[-1]]) for p in PATHS}


class AdaptiveCCHAN(nn.Module):
    def __init__(self, features, relations, operator, width=256, hops=4, channels=4,
                 semantic=True, coupling_only=False):
        super().__init__()
        if not 1 <= hops <= 4 or channels < 1:
            raise ValueError("Use 1–4 hops and at least one channel")
        self.relations, self.semantic, self.coupling_only = relations, semantic, coupling_only
        self.projections = nn.ModuleDict()
        self.operator = operator
        for kind in relations.types:
            if kind not in COMPONENTS:
                self.projections[kind] = nn.Linear(features[kind].shape[1], width, bias=False)
                continue
            a, b = COMPONENTS[kind]
            m, n = features[a].shape[1], features[b].shape[1]
            factory = {"FM": FMCoupling, "DCN": DCNCoupling}.get(operator)
            self.projections[kind] = (nn.Linear(m + n, width, bias=False) if factory is None
                                      else factory(m, n, width, symmetric=kind == "PP"))
        self.selectors = nn.Parameter(torch.empty(channels, hops, len(relations.names)).normal_(std=.1))
        if semantic:
            self.semantic_projection = nn.Linear(width, width)
            self.semantic_query = nn.Linear(width, 1, bias=False)
        self.classifier = nn.Linear(width, 1)

    def project(self, features, pairs):
        nodes = {}
        for kind, layer in self.projections.items():
            if kind not in COMPONENTS:
                nodes[kind] = layer(features[kind])
                continue
            a, b = COMPONENTS[kind]
            if self.operator == "Concat":
                i, j = pairs[kind].T
                w_a, w_b = layer.weight.split((features[a].shape[1], features[b].shape[1]), 1)
                nodes[kind] = F.linear(features[a], w_a)[i] + F.linear(features[b], w_b)[j]
            else:
                nodes[kind] = layer(features[a], features[b], pairs[kind])
        return nodes

    def propagate(self, nodes, weights, basic_only=False):
        state = {k: v for k, v in nodes.items() if not basic_only or k not in COMPONENTS}
        for alpha in weights:
            updated = {kind: value * alpha[0] for kind, value in state.items()}
            for index, name in enumerate(self.relations.names[1:], 1):
                a, b = name.split("->")
                if a in state and b in state:
                    updated[b] = updated[b] + alpha[index] * self.relations.apply(name, state[a])
            state = updated
        return state["P"]

    def channel(self, weights, *values):
        nodes = dict(zip(self.relations.types, values))
        state = self.propagate(nodes, weights)
        if self.coupling_only:
            state = state - self.propagate(nodes, weights, basic_only=True)
        return state

    def forward(self, features, pairs, train, remove_paths=()):
        nodes = self.project(features, pairs)
        values = tuple(nodes[k] for k in self.relations.types)
        weights = self.selectors.softmax(-1)
        channels = []
        for alpha in weights:
            latent = (checkpoint(self.channel, alpha, *values, use_reentrant=False)
                      if self.training else self.channel(alpha, *values))
            for path in remove_paths:
                contribution = nodes[path[0]]
                for a, b in zip(path, path[1:]):
                    contribution = self.relations.apply(f"{a}->{b}", contribution)
                latent = latent - path_mass(alpha, self.relations.names, path) * contribution
            channels.append(latent.relu())
        stacked = torch.stack(channels, dim=1)
        if self.semantic:
            importance = self.semantic_query(self.semantic_projection(stacked[train]).tanh())
            beta = importance.mean(0).squeeze(-1).softmax(0)
        else:
            beta = weights.new_full((len(channels),), 1 / len(channels))
        return self.classifier((stacked * beta[None, :, None]).sum(1)).squeeze(-1), weights, beta
