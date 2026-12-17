"""Output-side statistics for two-sided rounding (YAQA, as the paper uses it).

The output factor of a linear is H_out = E[g g^T], g the gradient of -log q(y) with respect to the linear's outputs,
y sampled from the model's own next-token distribution at the target positions (a Fisher estimate of the KL
curvature). The student accumulates it in the rotated output basis, where its coded matmul produces outputs
(student.CodedLinear with track_hout). Held-out rows of g and of the inputs give the paper's held-out
curvature-weighted error for the two-sided test.

This module holds the estimators; tests/test_fisher.py checks them against exact curvature on a small model.
"""
from __future__ import annotations

import torch


def sampled_output_factor(X, A, B, samples: int = 1, generator=None) -> torch.Tensor:
    """Reference estimator on h = A x, logits = B h: mean over x and y ~ softmax(B A x) of g g^T, g = d(-log q_y)/dh."""
    logits = X @ A.T @ B.T
    p = torch.softmax(logits, -1)
    acc = torch.zeros(A.shape[0], A.shape[0])
    for _ in range(samples):
        y = torch.multinomial(p, 1, generator=generator).squeeze(1)
        e = p.clone()
        e[torch.arange(len(y)), y] -= 1.0  # d(-log q_y)/dlogits
        g = e @ B
        acc += g.T @ g
    return acc / (samples * X.shape[0])


def kl_gradient_factor(X, A_ref, A_q, B) -> torch.Tensor:
    """The estimator this replaces: outer products of the gradient of KL(p_ref || q) at the quantized model."""
    p = torch.softmax(X @ A_ref.T @ B.T, -1)
    q = torch.softmax(X @ A_q.T @ B.T, -1)
    g = (q - p) @ B
    return g.T @ g / X.shape[0]


def heldout_error(E: torch.Tensor, G: torch.Tensor, X: torch.Tensor) -> float:
    """Curvature-weighted error tr(E^T H_out E H_in) with H_out = G^T G / n and H_in = X^T X / m from held-out rows:
    ||G E X^T||_F^2 / (n m), computed without forming the factors."""
    n, m = G.shape[0], X.shape[0]
    total = 0.0
    for a in range(0, m, 1024):
        total += float((G @ (E @ X[a:a + 1024].T)).pow(2).sum())
    return total / (n * m)


def paired_heldout_error(E: torch.Tensor, G: torch.Tensor, X: torch.Tensor) -> float:
    """Per-token Sketch A curvature-weighted error mean_t (g_t^T E x_t)^2 on paired held-out rows (G, X)."""
    n = X.shape[0]
    total = 0.0
    for a in range(0, n, 1024):
        total += float(((X[a:a + 1024] @ E.T) * G[a:a + 1024]).sum(1).pow(2).sum())
    return total / max(n, 1)
