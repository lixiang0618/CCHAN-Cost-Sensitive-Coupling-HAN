"""Sparse audited P-H-D inputs for the official baseline adapters."""

import numpy as np
from scipy.sparse import csr_matrix
import torch


KINDS = ("P", "H", "D")
METAPATHS = ("PHP", "PDP", "PHDP", "PDHP")


class TypedInput:
    def __init__(self, graph, features, device):
        self.features = features
        self.device = device
        self.sizes = {k: len(features[k]) for k in KINDS}
        self.n = self.sizes["P"]
        self.offsets = dict(zip(KINDS, np.r_[0, np.cumsum(list(self.sizes.values()))[:-1]]))
        self.num_nodes = sum(self.sizes.values())
        self.types = np.repeat(np.arange(len(KINDS)), list(self.sizes.values()))
        self.edge_types = (("P", "H"), ("H", "P"), ("P", "D"), ("D", "P"), ("H", "D"), ("D", "H"))
        self.csr = {}
        edges, relations = [], []
        for i, (a, b) in enumerate(self.edge_types):
            source, target = graph.edges[a, b]
            self.csr[a, b] = csr_matrix((np.ones(len(source), np.float32), (source, target)),
                                        shape=(self.sizes[a], self.sizes[b]))
            edges.append(np.stack((source + self.offsets[a], target + self.offsets[b])))
            relations.append(np.full(len(source), i))
        loops = np.arange(self.num_nodes)
        edges.append(np.stack((loops, loops)))
        relations.append(np.full(self.num_nodes, len(self.edge_types)))
        self.edges = torch.as_tensor(np.concatenate(edges, axis=1), device=device)
        self.relations = torch.as_tensor(np.concatenate(relations), device=device, dtype=torch.long)
        self.types_tensor = torch.as_tensor(self.types, device=device, dtype=torch.long)
        self._dgl = None

    def dgl_graph(self):
        if self._dgl is None:
            import dgl
            self._dgl = dgl.graph(tuple(self.edges), num_nodes=self.num_nodes, device=self.device)
        return self._dgl

    def walks(self, path, fanout, seed):
        """Sample real path instances from each target row; retain all intermediate IDs."""
        rng = np.random.default_rng(seed)
        rows = np.repeat(np.arange(self.n), fanout)
        active = np.ones(len(rows), dtype=bool)
        seq = [rows + self.offsets[path[0]]]
        for a, b in zip(path, path[1:]):
            adj = self.csr[a, b]
            start = adj.indptr[rows]
            count = np.diff(adj.indptr)[rows]
            active &= count > 0
            rows = np.where(active, adj.indices[np.minimum(
                start + (rng.random(len(rows)) * np.maximum(count, 1)).astype(np.int64),
                len(adj.indices) - 1)], 0)
            seq.append(rows + self.offsets[b])
        return np.stack(seq, axis=1), active

    def node_tokens(self, size=24, seed=42):
        """Root-first bounded two-hop BFS without constructing reachability matrices."""
        edge = self.edges.cpu().numpy()
        adj = csr_matrix((np.ones(edge.shape[1], dtype=np.float32), tuple(edge)),
                         shape=(self.num_nodes, self.num_nodes))
        rng = np.random.default_rng(seed)
        seq = np.empty((self.n, size), dtype=np.int64)
        for root in range(self.n):
            context = [root]
            seen = {root}
            frontier = [root]
            for _ in range(2):
                follow = []
                for node in frontier:
                    for neighbor in rng.permutation(adj.indices[adj.indptr[node]:adj.indptr[node + 1]]):
                        if neighbor not in seen:
                            seen.add(neighbor)
                            context.append(neighbor)
                            follow.append(neighbor)
                            if len(context) == size:
                                break
                    if len(context) == size:
                        break
                frontier = follow
                if len(context) == size:
                    break
            seq[root] = (context * ((size + len(context) - 1) // len(context)))[:size]
        return torch.as_tensor(seq, device=self.device)

    def aggregate(self, tail, hops=2):
        """SeHGNN mean feature channels. Labels are absent from this interface."""
        matrices = {}
        for edge, mat in self.csr.items():
            degree = np.maximum(np.asarray(mat.sum(1)).ravel(), 1)
            matrices[edge] = mat.multiply((1 / degree)[:, None]).tocsr()
        channels = {t: self.features[t].cpu().numpy() for t in KINDS}
        keep = {tail: channels[tail]}
        for _ in range(hops):
            channels = {a + path: mat @ feature for (a, b), mat in matrices.items()
                        for path, feature in channels.items() if path[0] == b}
            keep.update({path: x for path, x in channels.items() if path[0] == tail})
        return {k: torch.as_tensor(v, device=self.device) for k, v in keep.items()}
