"""New coupling operators on the audited manual-path GAT backbone."""

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GATConv

from audited_experiment import CCHAN
from audited_graph import COMPONENTS


MODELS = ("dcn-residual-1", "dcn-residual-2", "dcn-residual-3", "dcn-deep",
          "senet-bilinear", "fibinet-coupling", "dynamic-coupling", "dynamic-control")
WIDTH = 256


class ChunkedPair(nn.Module):
    def __init__(self, symmetric, chunk_size=8192):
        super().__init__()
        self.symmetric = symmetric
        self.chunk_size = chunk_size

    def forward(self, left, right, pairs):
        result = []
        for chunk in pairs.split(self.chunk_size):
            args = (left, right, chunk)
            result.append(checkpoint(self.gather, *args, use_reentrant=False)
                          if self.training and torch.is_grad_enabled() else self.gather(*args))
        return torch.cat(result)

    def gather(self, left, right, pair):
        i, j = pair.T
        return self.cross(left[i], right[j])


class ResidualCross(ChunkedPair):
    def __init__(self, left, right, symmetric, depth, deep=False, width=WIDTH):
        super().__init__(symmetric)
        size = left + right
        self.layers = nn.ModuleList(nn.Linear(size, size) for _ in range(depth))
        for layer in self.layers:
            nn.init.xavier_uniform_(layer.weight, gain=.1)
            nn.init.zeros_(layer.bias)
        self.deep = nn.Sequential(nn.Linear(size, width), nn.ReLU(), nn.Linear(width, width), nn.ReLU()) if deep else None
        self.output = nn.Linear(size + (width if deep else 0), width)

    def ordered(self, a, b):
        initial = torch.cat((a, b), dim=1)
        value = initial
        for layer in self.layers:
            value = value + initial * layer(value)
        if self.deep is not None:
            value = torch.cat((value, self.deep(initial)), dim=1)
        return self.output(value)

    def cross(self, a, b):
        result = self.ordered(a, b)
        return (result + self.ordered(b, a)) * .5 if self.symmetric else result


class SqueezeExcite(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(width, width // 4), nn.ReLU(), nn.Linear(width // 4, width), nn.Sigmoid())

    def forward(self, z):
        # Each tabular feature is already a scalar channel, so squeeze is the identity.
        return z * self.gate(z)


class BilinearFeatures(ChunkedPair):
    def __init__(self, left, right, symmetric, fusion, width=WIDTH, rank=64):
        super().__init__(symmetric)
        self.left = nn.Linear(left, rank, bias=False)
        self.right = self.left if symmetric else nn.Linear(right, rank, bias=False)
        self.se = SqueezeExcite(rank)
        self.bilinear = nn.Linear(rank, rank, bias=False)
        self.fusion = fusion
        self.output = (nn.Sequential(nn.Linear(4 * rank, width), nn.ReLU(), nn.Linear(width, width))
                       if fusion else nn.Linear(rank, width))

    def ordered(self, a, b, aa, bb):
        weighted = aa * self.bilinear(bb)
        if not self.fusion:
            return self.output(weighted)
        return self.output(torch.cat((a, b, a * self.bilinear(b), weighted), 1))

    def cross(self, left, right):
        a, b = self.left(left), self.right(right)
        aa, bb = self.se(a), self.se(b)
        result = self.ordered(a, b, aa, bb)
        return (result + self.ordered(b, a, bb, aa)) * .5 if self.symmetric else result


class DynamicBilinear(ChunkedPair):
    def __init__(self, symmetric):
        super().__init__(symmetric)
        self.bilinear = nn.Linear(WIDTH, WIDTH, bias=False)
        self.output = nn.Linear(WIDTH, WIDTH, bias=False)

    def cross(self, a, b):
        interaction = a * self.bilinear(b)
        if self.symmetric:
            interaction = .5 * (interaction + b * self.bilinear(a))
        return self.output(interaction)


class FeatureCrossHAN(CCHAN):
    def __init__(self, features, paths, operator):
        dimensions = {name: x.shape[1] for name, x in features.items()}
        dimensions.update({kind: dimensions[a] + dimensions[b] for kind, (a, b) in COMPONENTS.items()})
        super().__init__(dimensions, paths)
        if operator not in MODELS:
            raise ValueError(operator)
        self.operator = operator
        self.contextual = operator.startswith("dynamic-")
        self.coupled = tuple(kind for kind in self.required if kind in COMPONENTS)
        for kind in self.coupled:
            a, b = COMPONENTS[kind]
            m, n = dimensions[a], dimensions[b]
            if operator.startswith("dcn-"):
                depth = 2 if operator == "dcn-deep" else int(operator[-1])
                self.projections[kind] = ResidualCross(m, n, kind == "PP", depth, deep=operator == "dcn-deep")
            elif not self.contextual:
                self.projections[kind] = BilinearFeatures(m, n, kind == "PP", operator == "fibinet-coupling")
        if self.contextual:
            for kind in ("P", "H", "D"):
                if kind not in self.projections:
                    self.projections[kind] = nn.Linear(dimensions[kind], WIDTH, bias=False)
            self.basic_gat = nn.ModuleList([
                nn.ModuleDict({a + b: GATConv((WIDTH, WIDTH), 64, heads=4, concat=True,
                                             add_self_loops=False, bias=False)
                               for a in "PHD" for b in "PHD" if a != b})
                for _ in range(2)])
            self.dynamic_gat = (nn.ModuleList([nn.ModuleDict({k: DynamicBilinear(k == "PP") for k in self.coupled})
                                               for _ in range(2)]) if operator == "dynamic-coupling" else None)

    def project_coupled(self, kind, features, pairs):
        a, b = COMPONENTS[kind]
        if not self.contextual:
            return self.projections[kind](features[a], features[b], pairs)
        initial = super().project_coupled(kind, features, pairs)
        if kind != "PP":
            return initial
        return .5 * (initial + super().project_coupled(kind, features, pairs.flip(1)))

    def encode(self, features, edges, pairs):
        if not self.contextual:
            return super().encode(features, edges, pairs)
        nodes = {k: self.projections[k](features[k]) for k in "PHD"}
        nodes.update({k: self.project_coupled(k, features, pairs[k]) for k in self.coupled})
        for depth, context in enumerate(self.basic_gat):
            moved = {kind: torch.zeros_like(nodes[kind]) for kind in "PHD"}
            for name, conv in context.items():
                a, b = name
                args = ((nodes[a], nodes[b]), edges[a, b])
                contribution = checkpoint(conv, *args, use_reentrant=False) if self.training else conv(*args)
                moved[b] = moved[b] + contribution
            for k in moved:
                nodes[k] = nodes[k] + .5 * moved[k].relu()
            if self.dynamic_gat is not None:
                for k in self.coupled:
                    a, b = COMPONENTS[k]
                    nodes[k] = nodes[k] + self.dynamic_gat[depth][k](nodes[a], nodes[b], pairs[k])
        states = []
        for a, b, _ in self.paths:
            layer = self.path_layers[f"{a}-{b}-{a}"]
            args = (nodes[a], nodes[b], nodes["P"], edges[a, b], edges[b, a], edges.get((a, "P")))
            states.append(checkpoint(layer, *args, use_reentrant=False) if self.training else layer(*args))
        return torch.stack(states, dim=1)
