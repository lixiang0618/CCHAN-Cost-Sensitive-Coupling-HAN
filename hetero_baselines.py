"""Adapters to pinned author models, except a sparse port of TensorFlow HAN."""

import importlib
import sys
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F

from hetero_data import KINDS, METAPATHS


class VanillaHAN(nn.Module):
    """Author HeteGAT_multi layout with per-patient semantic attention."""

    def __init__(self, data):
        super().__init__()
        from torch_geometric.nn import GATConv
        self.channels = nn.ModuleList(GATConv(data.features["P"].shape[1], 8, heads=8, dropout=.2)
                                      for _ in METAPATHS)
        self.semantic = nn.Sequential(nn.Linear(64, 128), nn.Tanh(), nn.Linear(128, 1, bias=False))
        self.classifier = nn.Linear(64, 2)
        self.attention = None
        self.paths = []
        for path in METAPATHS:
            walks, valid = data.walks(path, 64, 42)
            # HAN uses metapath-reachable endpoints, one edge per endpoint pair.
            edge = np.unique(walks[valid][:, [-1, 0]], axis=0)
            self.paths.append(torch.as_tensor(edge.T.copy(), device=data.device))
        self.x = data.features["P"]

    def forward(self, rows, capture=False):
        x = F.dropout(self.x, .2, self.training)
        states = torch.stack([F.elu(layer(x, edge))[rows] for layer, edge in zip(self.channels, self.paths)], 1)
        weight = self.semantic(states).squeeze(-1).softmax(-1)
        if capture:
            self.attention = weight.detach().mean(0)
        return self.classifier((states * weight.unsqueeze(-1)).sum(1))


class OfficialAdapter(nn.Module):
    def __init__(self, name, data, sources):
        super().__init__()
        self.name, self.data = name, data
        self.attention = None
        self.features = [data.features[k] for k in KINDS]
        dims = [x.shape[1] for x in self.features]
        path = sources / name
        sys.path.insert(0, str(path))
        if name == "hgt":
            model = importlib.import_module("pyHGT.model")
            self.model = model.GNN(max(dims), 64, 3, 7, 4, 2, use_RTE=False)
            self.classifier = nn.Linear(64, 2)
            self.flat_features = torch.cat([F.pad(x, (0, max(dims) - x.shape[1])) for x in self.features])
            self.edge_time = torch.zeros_like(data.relations)
        elif name == "simplehgn":
            sys.path.insert(0, str(path / "NC/benchmark/methods/baseline"))
            model = importlib.import_module("GNN")
            self.model = model.myGAT(data.dgl_graph(), 64, 7, dims, 64, 2, 2, [4, 4, 1], F.elu,
                                     .2, .2, .2, True, .05)
        elif name == "magnn":
            model = importlib.import_module("model.MAGNN_nc_mb")
            ids = {e: i for i, e in enumerate(data.edge_types)}
            self.model = model.MAGNN_nc_mb(len(METAPATHS), 6,
                [[ids[e] for e in zip(p, p[1:])] for p in METAPATHS], dims, 64, 2, 4, 128,
                rnn_type="gru", dropout_rate=.2)
            self.walks, self.graph_batches = [], {}
            for p in METAPATHS:
                walk, valid = data.walks(p, 32, 42)
                # DGL eid order must coincide with instance order. Retain repeated
                # endpoints with different intermediates, deduplicate identical walks.
                self.walks.append(np.unique(walk[valid], axis=0))
        elif name == "sehgnn":
            sys.path.insert(0, str(path / "hgb"))
            model = importlib.import_module("model")
            self.aggregated = data.aggregate("P")
            self.model = model.SeHGNN("CCHAN", 64, 64, 2, list(self.aggregated), [], "P",
                                      .2, .2, .2, 2, 2, "none", residual=True,
                                      data_size={k: v.shape[1] for k, v in self.aggregated.items()}, num_heads=4)
        elif name == "hinormer":
            model = importlib.import_module("model")
            self.model = model.HINormer(data.dgl_graph(), 2, dims, embeddings_dimension=64,
                                       num_layers=2, num_gnns=2, nheads=4, dropout=.2, num_type=3)
            self.sequence = data.node_tokens()
            self.type_embedding = torch.eye(3, device=data.device)
        elif name == "phgt":
            model = importlib.import_module("models.Transformer")
            from graph_coarsening.coarsening_utils import coarsen
            from pygsp import graphs
            self.sequence = data.node_tokens()
            tokens = []
            for p in METAPATHS:
                walk, valid = data.walks(p, 4, 42)
                walk = np.pad(walk, ((0, 0), (0, 4 - len(p))), constant_values=data.num_nodes)
                walk[~valid] = data.num_nodes
                tokens.append(walk.reshape(data.n, 4, 4))
            self.path_sequence = torch.as_tensor(np.concatenate(tokens, axis=1), device=data.device)
            edge = data.edges.cpu().numpy()
            adj = csr_matrix((np.ones(edge.shape[1]), tuple(edge)), shape=(data.num_nodes, data.num_nodes))
            adj.setdiag(0)
            adj.eliminate_zeros()
            # Run the variation_neighborhood branch in the author helper on PHD.
            clusters = min(128, max(2, data.num_nodes // 4))
            C, _, _, _ = coarsen(graphs.Graph(adj), K=min(10, data.num_nodes - 2),
                                  r=1 - clusters / data.num_nodes, method="variation_neighborhood")
            C = C.tocsr()
            C = C.multiply(1 / np.maximum(np.asarray(C.sum(1)), 1e-12)).tocsr()
            coarse = torch.sparse_csr_tensor(C.indptr, C.indices, C.data.astype(np.float32), size=C.shape,
                                             device=data.device)
            args = SimpleNamespace(device=data.device, dataset="CCHAN", global_token_flag=True,
                                   path_token_flag=True, node_token_flag=True)
            self.model = model.GT(2, dims, 64, num_layers=2, nheads=4, dropout=.2, hg=data.dgl_graph(),
                                  coarsen_mat=coarse, args=args, g=data.dgl_graph(), id_dim=16,
                                  hgnn_params={"dim": 64, "num_etypes": 7, "in_dim": dims,
                                               "num_layers": 2, "num_heads": [4, 4, 1], "dropout": .2})
        else:
            raise ValueError(name)

    def forward(self, rows, capture=False):
        model, data = self.model, self.data
        if self.name == "hgt":
            values = model(self.flat_features, data.types_tensor, self.edge_time, data.edges, data.relations)
            return self.classifier(values[rows])
        if self.name == "simplehgn":
            return model(self.features, data.relations)[rows]
        if self.name == "magnn":
            import dgl
            hook = None
            if capture:
                scores = []
                hook = model.layer1.ctr_ntype_layer.fc2.register_forward_hook(
                    lambda _module, _input, output: scores.append(output.detach()))
            indices = rows.detach().cpu().numpy()
            key = tuple(indices)
            if key not in self.graph_batches:
                graphs, instances = [], []
                for sampled in self.walks:
                    walk = sampled[np.isin(sampled[:, 0], indices)]
                    edge = torch.as_tensor(walk[:, [-1, 0]].T.copy(), device=data.device)
                    graphs.append(dgl.graph(tuple(edge), num_nodes=data.n, device=data.device))
                    instances.append(torch.as_tensor(walk[:, ::-1].copy(), device=data.device))
                self.graph_batches[key] = graphs, instances
            graphs, instances = self.graph_batches[key]
            try:
                logits, _ = model((graphs, self.features, data.types, instances, [indices] * len(METAPATHS)))
            finally:
                if hook:
                    hook.remove()
            if capture:
                self.attention = torch.cat(scores).softmax(0)
            return logits
        if self.name == "sehgnn":
            hook = None
            if capture:
                def collect(layer, inputs):
                    x, = inputs
                    b, m, _ = x.shape
                    q = layer.query(x).reshape(b, m, layer.num_heads, -1).transpose(1, 2)
                    k = layer.key(x).reshape(b, m, layer.num_heads, -1).permute(0, 2, 3, 1)
                    self.attention = layer.act(q @ k / q.shape[-1] ** .5).softmax(-1).mean((0, 1))
                hook = model.semantic_fusion.register_forward_pre_hook(collect)
            try:
                return model(rows, {k: v[rows] for k, v in self.aggregated.items()}, {})
            finally:
                if hook:
                    hook.remove()
        if self.name == "hinormer":
            return model(self.features, self.sequence[rows], self.type_embedding, data.types_tensor)
        if self.name == "phgt":
            return model(self.features, data.relations, self.sequence[rows], self.path_sequence[rows])
        raise RuntimeError(self.name)


def load_model(name, data, sources):
    return VanillaHAN(data) if name == "han" else OfficialAdapter(name, data, sources)
