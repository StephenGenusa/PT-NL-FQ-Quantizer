"""Unit tests for FITQ 2.0.1 activation-weighted energy-preserving scales in Track A (ptq_gptq.py)."""
from __future__ import annotations

import math
import unittest

import torch

from prismml import ptq_gptq
from prismml import tern as T


class TestEnergyPreservingScalesTrackA(unittest.TestCase):
    def _make_problem(self, seed: int = 7, n_out: int = 48, n_in: int = 256):
        torch.manual_seed(seed)
        blk = 256
        sign = torch.where(torch.randn(n_in) >= 0, 1.0, -1.0)
        latent = torch.randn(512, 16)
        proj = torch.randn(16, n_in) * 2.0
        X = latent @ proj + 0.15 * torch.randn(512, n_in)
        Xr = T.fwht(X * sign, blk)
        H = (Xr.double().T @ Xr.double() / Xr.shape[0]).float()
        W = torch.randn(n_out, n_in) * 0.05
        W[0].zero_()
        W[1] = 1e-10  # dead row
        Wr = T.rotate(W, sign, blk)
        return Wr, H

    @staticmethod
    def _h_energy(M: torch.Tensor, H: torch.Tensor) -> float:
        md = M.double()
        hd = H.double()
        return float(((md @ hd) * md).sum().item())

    def test_energy_preserving_restores_h_energy_and_preserves_ptq1_0_contract(self) -> None:
        Wr, H = self._make_problem()
        tr, sc = ptq_gptq.gptq_ternary(Wr, H, mode="optimal", damp=0.01, h_scale_refit=True)
        q_before = T.dense(tr, sc)
        ew = self._h_energy(Wr, H)
        eq_before = self._h_energy(q_before, H)
        # Least-squares ternary quantization shrinks activation-weighted output energy
        self.assertLess(eq_before, ew)

        sc_ep, gamma = ptq_gptq.apply_energy_preserving_scales(Wr, tr, sc, H=H, mode="h", max_gamma=1.50)
        _, gamma_frob = ptq_gptq.apply_energy_preserving_scales(Wr, tr, sc, H=H, mode="frob", max_gamma=1.50)
        q_after = T.dense(tr, sc_ep)
        eq_after = self._h_energy(q_after, H)

        expected_gamma = min(1.50, math.sqrt(ew / eq_before))
        self.assertAlmostEqual(gamma, expected_gamma, places=5)
        self.assertGreater(gamma, 1.0)
        # Activation-weighted gamma_H avoids Frobenius overshoot on anisotropic H
        self.assertLess(gamma, gamma_frob)
        # Output energy should match target within FP16 scale quantization tolerance
        self.assertAlmostEqual(eq_after / ew, 1.0, delta=0.01)

        # Dead rows remain exact zero
        self.assertTrue(bool((sc_ep[:2] == 0).all()))

        # PTQ1_0 snapping contract remains exact
        wq = q_after.reshape(-1, T.G)
        s_flat = sc_ep.reshape(-1)
        self.assertTrue(torch.equal(wq.abs().amax(dim=1), s_flat))
        live = s_flat > 0
        re_t = torch.round(wq[live] / s_flat[live].unsqueeze(1)).to(torch.int8)
        self.assertTrue(torch.equal(re_t, tr.reshape(-1, T.G)[live]))

    def test_energy_preserving_clamps_max_gamma_and_never_shrinks(self) -> None:
        Wr, H = self._make_problem(seed=13)
        tr, sc = ptq_gptq.gptq_ternary(Wr, H, mode="optimal", damp=0.01, h_scale_refit=True)

        # Tight cap must clamp gamma on strongly shrunk scales
        sc_shrunk = (sc * 0.5).half().float()
        sc_cap, g_cap = ptq_gptq.apply_energy_preserving_scales(Wr, tr, sc_shrunk, H=H, mode="h", max_gamma=1.10)
        self.assertAlmostEqual(g_cap, 1.10, places=6)
        self.assertTrue(bool((sc_cap >= sc_shrunk).all()))

        # Already-inflated scales (E_Q > E_W) must not be shrunk (gamma == 1.0)
        sc_big = (sc * 2.0).half().float()
        sc_out, g_noop = ptq_gptq.apply_energy_preserving_scales(Wr, tr, sc_big, H=H, mode="h", max_gamma=1.50)
        self.assertEqual(g_noop, 1.0)
        self.assertTrue(torch.equal(sc_out, sc_big))

        # mode='off' is a strict no-op
        sc_off, g_off = ptq_gptq.apply_energy_preserving_scales(Wr, tr, sc, H=H, mode="off")
        self.assertEqual(g_off, 1.0)
        self.assertTrue(torch.equal(sc_off, sc))

    def test_frob_mode_and_gptq_ternary_flag(self) -> None:
        Wr, H = self._make_problem(seed=21)
        tr_off, sc_off = ptq_gptq.gptq_ternary(Wr, H, mode="optimal", damp=0.01, energy_preserve="off")
        tr_h, sc_h = ptq_gptq.gptq_ternary(Wr, H, mode="optimal", damp=0.01, energy_preserve="h")
        tr_f, sc_f = ptq_gptq.gptq_ternary(Wr, H, mode="optimal", damp=0.01, energy_preserve="frob")

        # Trits are identical (post-rounding +0 B scale adjustment only)
        self.assertTrue(torch.equal(tr_off, tr_h))
        self.assertTrue(torch.equal(tr_off, tr_f))
        self.assertGreater(float(sc_h.sum()), float(sc_off.sum()))
        self.assertGreater(float(sc_f.sum()), float(sc_off.sum()))


if __name__ == "__main__":
    unittest.main()
