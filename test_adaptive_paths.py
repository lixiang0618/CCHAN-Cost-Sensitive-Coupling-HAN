"""Check sparse algebra, actual reachability, and path deletion."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from adaptive_paths import AdaptiveCCHAN, Relations, path_mass


class AdaptiveChecks(unittest.TestCase):
    def setUp(self):
        graph = SimpleNamespace(
            sizes={"P": 2, "H": 2, "D": 1},
            edges={("P", "H"): np.array([[0], [0]]), ("H", "P"): np.array([[0], [0]]),
                   ("H", "D"): np.array([[1], [0]]), ("D", "H"): np.array([[0], [1]])},
        )
        self.rel = Relations(graph, {"P", "H", "D"}, torch.device("cpu"))

    def test_reachability_and_identity_aggregation(self):
        paths = self.rel.paths(4)
        self.assertIn(("P", "H", "P"), paths)
        self.assertNotIn(("D", "H", "P"), paths)
        names = ("I", "P->H", "H->P")
        w = np.array([[.6, .3, .1], [.5, .2, .3], [.2, .1, .7]])
        self.assertAlmostEqual(path_mass(w, names, ("P", "H", "P")),
                               .3 * .3 * .2 + .3 * .5 * .7 + .6 * .2 * .7)

    def test_sparse_forward_and_backward_agree_with_dense_toy_reference(self):
        x = torch.randn(2, 4, requires_grad=True)
        expected = torch.tensor([[1., 0.], [0., 0.]]) @ x
        observed = self.rel.apply("P->H", x)
        torch.testing.assert_close(observed, expected)
        torch.testing.assert_close(torch.autograd.grad(observed.square().sum(), x)[0],
                                   torch.autograd.grad(expected.square().sum(), x)[0])

    def test_exact_subtraction_and_relation_gradients(self):
        x = {"P": torch.ones(2, 1), "H": torch.ones(2, 1), "D": torch.ones(1, 1)}
        model = AdaptiveCCHAN(x, self.rel, "Concat", width=1, hops=2, channels=1, semantic=False)
        for layer in list(model.projections.values()) + [model.classifier]:
            torch.nn.init.ones_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
        normal, w, _ = model(x, {}, [0])
        cut, _, _ = model(x, {}, [0], remove_paths=(("P", "H", "P"),))
        expected = path_mass(w[0], self.rel.names, ("P", "H", "P"))
        torch.testing.assert_close(normal - cut, torch.stack((expected, expected * 0)))
        normal.sum().backward()
        self.assertGreater(model.selectors.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
