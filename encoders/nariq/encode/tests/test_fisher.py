"""Output-side factor (YAQA): E[g g^T] with g the output gradient of -log q(y), y sampled from the model's own
distribution, estimates the curvature of the KL. The old estimator (outer products of the KL gradient at the
quantized model) measures the current error instead."""
import unittest

import torch

from nariq.encode import fisher


class TestFisher(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.d, self.h, self.V, self.n = 16, 24, 50, 4000
        self.A = torch.randn(self.h, self.d) / 4
        self.B = torch.randn(self.V, self.h) / 3
        self.X = torch.randn(self.n, self.d)

    def exact(self, A, B):
        """Gauss-Newton output factor of h = A x: E_x[B^T (diag p - p p^T) B] (the KL Hessian at the optimum)."""
        p = torch.softmax(self.X @ A.T @ B.T, -1)
        M = torch.diag_embed(p) - p[:, :, None] * p[:, None, :]
        return torch.einsum("vh,nvw,wk->hk", B, M, B) / self.n

    def test_sampled_fisher_matches_curvature(self):
        H = self.exact(self.A, self.B)
        est = fisher.sampled_output_factor(self.X, self.A, self.B, samples=8, generator=torch.Generator().manual_seed(1))
        rel = ((est - H).norm() / H.norm()).item()
        # old estimator: KL(p || q) gradient outer products at a slightly perturbed (quantized) A
        Aq = self.A + torch.randn_like(self.A) * 0.02
        old = fisher.kl_gradient_factor(self.X, self.A, Aq, self.B)
        cos = (old * H).sum() / (old.norm() * H.norm())
        print(f"sampled Fisher rel. error {rel:.3f}; KL-gradient factor scale {old.norm() / H.norm():.2e}, "
              f"cosine to curvature {cos:.3f}")
        self.assertLess(rel, 0.1)
        self.assertLess((old.norm() / H.norm()).item(), 0.05)  # scales with the error, not the curvature

    def test_heldout_estimator_identity(self):
        """||G E X^T||^2 / (n m) = tr(E^T Hout E Hin) with the factors built from the same samples."""
        G, X, E = torch.randn(300, 40, dtype=torch.float64), torch.randn(200, 30, dtype=torch.float64), \
            torch.randn(40, 30, dtype=torch.float64)
        lhs = fisher.heldout_error(E, G, X)
        rhs = torch.trace(E.T @ (G.T @ G / 300) @ E @ (X.T @ X / 200))
        self.assertAlmostEqual(lhs, float(rhs), places=8)

    def test_paired_heldout_estimator_identity(self):
        """mean_t (g_t^T E x_t)^2 matches the direct per-token Sketch A quadratic form."""
        torch.manual_seed(2)
        G = torch.randn(250, 40, dtype=torch.float64)
        X = torch.randn(250, 30, dtype=torch.float64)
        E = torch.randn(40, 30, dtype=torch.float64)
        lhs = fisher.paired_heldout_error(E, G, X)
        rhs = float(torch.stack([(G[t] @ E @ X[t]) ** 2 for t in range(250)]).mean())
        self.assertAlmostEqual(lhs, rhs, places=8)


if __name__ == "__main__":
    unittest.main()
