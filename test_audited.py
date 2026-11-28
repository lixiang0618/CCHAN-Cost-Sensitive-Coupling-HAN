"""Synthetic correctness checks. No real data or optimization runs are needed."""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn

from audited_experiment import (CCHAN, VARIANTS, cost_bce, feature_dimensions, fold_features,
                                helper_tensors, matched_budgets, metrics)
from audited_graph import COMPONENTS, KEYS, PATHS, build_graph, clean_keys, expand_diagnoses


def synthetic_graph():
    patients = pd.DataFrame([[1, 2], [3, 5], [7, 11], [13, 17]], index=["001", "002", "003", "004"])
    hospital = pd.DataFrame([[2, 3], [5, 13]], index=["h1", "h2"])
    disease = pd.DataFrame([[3, 7], [11, 19]], index=["d1", "d2"])
    claims = pd.DataFrame([
        ["001", "h1", "d1"], ["001", "h2", "d2"],
        ["002", "h1", "d2"], ["003", "h1", "d2"],
        ["004", "h2", "d2"], ["004", "h2", "d2"],
    ], columns=KEYS)
    return build_graph(patients, claims, hospital, disease, pp_per_member=None, count_pp=True)


class AuditedChecks(unittest.TestCase):
    def test_graph_and_candidate_counts(self):
        graph = synthetic_graph()
        self.assertEqual(graph.sizes["HD"], 3)
        self.assertEqual(graph.audit["notebook_patient_history_hd_nodes"], 7)
        self.assertEqual(graph.audit["all_unordered_pp_candidates"], 6)
        self.assertEqual(graph.audit["pp_eligible_before_sampling"], 6)
        self.assertEqual(graph.sizes["PP"], 6)
        for (source, target), edges in graph.edges.items():
            np.testing.assert_array_equal(edges[::-1], graph.edges[target, source])
        hd_id = graph.pairs["HD"].tolist().index([0, 1])
        self.assertEqual(set(graph.edges["HD", "P"][1, graph.edges["HD", "P"][0] == hd_id]), {1, 2})
        ph_id = graph.pairs["PH"].tolist().index([0, 0])
        self.assertEqual(set(graph.edges["PH", "D"][1, graph.edges["PH", "D"][0] == ph_id]), {0, 1})
        pd_id = graph.pairs["PD"].tolist().index([0, 0])
        self.assertEqual(set(graph.edges["PD", "H"][1, graph.edges["PD", "H"][0] == pd_id]), {0})

    def test_diagnosis_cleanup(self):
        raw = pd.DataFrame([[" 001 ", " h1", "d1； d2; "], ["002", "", "d3"]], columns=KEYS)
        clean = clean_keys(raw)
        self.assertEqual(expand_diagnoses(clean).to_numpy().tolist(), [["001", "h1", "d1； d2"]])
        self.assertEqual(expand_diagnoses(clean, r"[;；]").to_numpy().tolist(),
                         [["001", "h1", "d1"], ["001", "h1", "d2"]])

    def test_ablation_definitions(self):
        for kind in COMPONENTS:
            paths = VARIANTS[f"All-{kind}"]
            self.assertEqual(set(paths), {p for p in PATHS if kind not in p})
        self.assertFalse(set(VARIANTS["Basic"]) & set(VARIANTS["Coupling"]))
        self.assertEqual(set(VARIANTS["Basic"]) | set(VARIANTS["Coupling"]), set(PATHS))

    def test_real_attributes_and_coupled_values_are_differentiable(self):
        graph = synthetic_graph()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        features = {k: torch.as_tensor(v, device=device).requires_grad_() for k, v in graph.features.items()}
        edges, pairs = helper_tensors(graph, device)
        for kind in COMPONENTS:
            with self.subTest(kind=kind):
                paths = tuple(p for p in PATHS if kind in p)
                model = CCHAN(feature_dimensions(features), paths, hidden_per_head=4, heads=2).to(device)
                with torch.no_grad():
                    for layer in model.modules():
                        if isinstance(layer, nn.Linear):
                            layer.weight.fill_(0.05)
                    for layer in model.path_layers.values():
                        for gat in (layer.to_middle, layer.to_center, layer.to_patient):
                            if gat is not None:
                                gat.lin_src.weight.fill_(0.05)
                                gat.lin_dst.weight.fill_(0.05)
                                # Uniform edge attention isolates the message-value gradient.
                                gat.att_src.zero_()
                                gat.att_dst.zero_()
                for value in features.values():
                    value.grad = None
                logits, weights = model(features, edges, pairs, [0, 1, 2])
                self.assertEqual(list(logits.shape), [4])
                torch.testing.assert_close(weights.sum(), torch.ones((), device=device))
                logits.sum().backward()
                grad = model.projections[kind].weight.grad
                left_width = features[COMPONENTS[kind][0]].shape[1]
                self.assertGreater(grad[:, :left_width].abs().sum().item(), 0)
                self.assertGreater(grad[:, left_width:].abs().sum().item(), 0)
                for component in set(COMPONENTS[kind]):
                    self.assertGreater(features[component].grad.abs().sum().item(), 0)

    def test_cost_formula_scale_and_gradient(self):
        logits = torch.tensor([-0.7, 0.4, 1.1], dtype=torch.float64, requires_grad=True)
        labels = torch.tensor([0., 1., 0.], dtype=torch.float64)
        amounts = torch.tensor([0.4, 0.5, 0.3], dtype=torch.float64)
        prob = logits.sigmoid()
        raw = labels * (0.8 * 0.06 * prob + amounts * (1 - prob)) + (1 - labels) * 0.06 * prob
        expected = -(raw * (labels * prob.log() + (1 - labels) * (1 - prob).log())).sum() / raw.sum()
        actual = cost_bce(logits, labels, amounts)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(torch.autograd.grad(actual, logits)[0], torch.autograd.grad(expected, logits)[0])
        torch.testing.assert_close(actual, cost_bce(logits, labels, 10 * amounts, check_cost=0.6))

    def test_semantic_attention_pools_before_softmax(self):
        dims = {k: 1 for k in ("P", "H", "D")}
        model = CCHAN(dims, (("P", "H", "P"), ("P", "D", "P")), hidden_per_head=1, heads=1)
        for layer in (model.semantic_projection, model.semantic_query, model.classifier):
            nn.init.ones_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        stack = torch.tensor([[[3.], [0.]], [[0.], [1.]], [[20.], [-20.]]])
        with patch.object(model, "encode", return_value=stack):
            logits, weights = model({}, {}, {}, [0, 1])
        expected = stack[:2].tanh().mean(0).squeeze(-1).softmax(0)
        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(logits, (stack.squeeze(-1) * expected).sum(1))

    def test_fold_scaling_and_metrics(self):
        graph = synthetic_graph()
        x = fold_features(graph, np.array([0, 1, 2]), torch.device("cpu"))
        np.testing.assert_allclose(x["P"][:3].mean(0), 0, atol=1e-6)
        self.assertGreater(x["P"][3].mean().item(), 0)
        labels = np.array([0, 1, 0, 1])
        probabilities = np.array([0.1, 0.4, 0.9, 0.7])
        cost = np.array([0.2, 0.1, 0.2, 0.5])
        report = metrics(labels[[1, 2]], probabilities[[1, 2]], cost[[1, 2]])
        self.assertEqual([report[key] for key in ("tn", "fp", "fn", "tp")], [0, 1, 1, 0])
        for row in matched_budgets(labels, probabilities, cost):
            self.assertEqual(row["tp"] + row["fp"], row["checked"])


if __name__ == "__main__":
    unittest.main()
