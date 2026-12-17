"""A coded linear decodes in the fork exactly as the encoder reconstructs it; LDLQ lowers the Hessian-weighted error."""
import unittest

import numpy as np
import torch

from nariq.encode import ggml_ref, linear


def desc_of(c: linear.Coded, n: int) -> list[int]:
    side = lambda s: (0, 0, 1) if s.kind == "none" else (1, s.block, 1)
    return [*side(c.rows), *side(c.cols), 1, n]


def gathers(c: linear.Coded):
    pin = None if c.cols.perm is None else c.cols.perm.cpu().numpy().astype(np.int32)
    pout = None if c.rows.perm is None else np.argsort(c.rows.perm.cpu().numpy()).astype(np.int32)
    return pin, pout


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestLinear(unittest.TestCase):
    def roundtrip(self, rows, rb, cols, cb, k, H=None):
        torch.manual_seed(0)
        N, K = 256, 512
        w = (torch.randn(N, K) * torch.linspace(0.5, 2.0, N)[:, None]).cuda()
        c = linear.encode(w, k, rows, rb, cols, cb, H=H, seed=3)
        ours = c.dense().cpu().numpy()
        pin, pout = gathers(c)
        ref = ggml_ref.dequantize(c.words.cpu().numpy(), k, c.s16.cpu().numpy(), c.su.cpu().numpy(),
                                  (c.sv * c.row_scale).cpu().numpy(), desc_of(c, N), pin, pout)
        np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5 * np.abs(ref).max())
        rel = float(((ours - w.cpu().numpy()) ** 2).sum() / (w.cpu().numpy() ** 2).sum())
        return c, w, rel

    def test_sides(self):
        for rows, rb, cols, cb in [("rht", 128, "rht", 128), ("rhtp", 64, "rht", 256), ("none", 0, "rhtp", 128),
                                   ("rhtp", 256, "rhtp", 512)]:
            for k in (2, 3):
                _, _, rel = self.roundtrip(rows, rb, cols, cb, k)
                print(rows, rb, cols, cb, k, f"rel err {rel:.4f}")
                self.assertLess(rel, {2: 0.09, 3: 0.025}[k])

    def test_ldlq_helps(self):
        torch.manual_seed(1)
        K = 512
        X = torch.randn(4096, K) @ (torch.randn(K, K) * 0.1 + torch.eye(K))  # correlated inputs
        X[:, :8] *= 20  # a few outlier channels
        H = (X.T @ X / X.shape[0]).cuda()
        for k in (2, 3):
            out = {}
            for name, h in (("mse", None), ("ldlq", H)):
                c, w, _ = self.roundtrip("rht", 128, "rht", 128, k, H=h)
                e = c.dense() - w
                out[name] = float(torch.trace(e @ H @ e.T) / torch.trace(w @ H @ w.T))
            print(k, out)
            self.assertLess(out["ldlq"], 0.8 * out["mse"])

    def test_two_sided_helps(self):
        torch.manual_seed(2)
        N, K = 256, 512
        X = torch.randn(4096, K) @ (torch.randn(K, K) * 0.1 + torch.eye(K))
        Hin = (X.T @ X / X.shape[0]).cuda()
        Gm = torch.randn(4096, 16) @ torch.randn(16, N) + 0.3 * torch.randn(4096, N)  # correlated outputs
        Hout = (Gm.T @ Gm / Gm.shape[0]).cuda()  # in the rotated output basis
        w = torch.randn(N, K, device="cuda")
        out = {}
        for name, ho in (("one", None), ("two", Hout)):
            c = linear.encode(w, 2, "rht", 128, "rht", 128, H=Hin, H_out=ho, seed=3)
            # the objective in the rotated output basis: E_r rows = T_r diag(1/post) E
            e = c.rows.forward((c.dense() - w).T, 1.0 / (c.sv * c.row_scale)).T
            out[name] = float(torch.trace(e.T @ Hout @ e @ Hin))
        print(out)
        self.assertLess(out["two"], 0.9 * out["one"])

    def test_stored_hessian_stays_positive_definite(self):
        """Input Hessians with outlier channels survive save/load: the reloaded, rotated, damped matrix factors."""
        import tempfile
        from pathlib import Path
        from nariq.encode.sequential import load_hessians, save_hessians
        torch.manual_seed(4)
        K = 2048
        X = torch.randn(3000, K)
        X[:, :6] *= 300  # outlier channels, as in real activations
        H = (X.T @ X / X.shape[0]).cuda()
        with tempfile.TemporaryDirectory() as d:
            save_hessians(Path(d) / "h.safetensors", {"g": H})
            H2 = load_hessians(Path(d) / "h.safetensors")["g"]
        su = (torch.randint(0, 2, (K,), device="cuda") * 2 - 1).float()
        side = linear.Side("rht", 128)
        Hr = side.forward(side.forward(H2, su).T, su).T
        linear.regularized_ldl(Hr, 0.025)  # raises if not positive definite
        self.assertLess(((H2 - H).norm() / H.norm()).item(), 1e-6)

    def test_factorization_retries_with_more_damping(self):
        """A Hessian that is not positive definite after the standard damping is damped further, as in exllamav3's
        block_ldl, instead of stopping a run that is hours in."""
        torch.manual_seed(5)
        K = 256
        Q, _ = torch.linalg.qr(torch.randn(K, K))
        ev = torch.linspace(0.5, 1.5, K)
        ev[0] = -0.06  # more negative than the 0.025 damping
        H = ((Q * ev) @ Q.T).cuda()
        H = (H + H.T) / 2
        L = linear.regularized_ldl(H, 0.025)
        self.assertTrue(torch.isfinite(L).all())
        self.assertTrue(torch.equal(L.diagonal(), torch.ones(K, device="cuda")))

    def test_encoder_reaches_the_allocation_mse(self):
        """The allocation's r_k (alloc.GAUSSIAN_MSE, the paper's "trellis code's measured mean squared error") is the
        MSE the encoder itself reaches on unit Gaussians, and the scale factor is near its optimum at every width."""
        from nariq.encode.alloc import GAUSSIAN_MSE
        torch.manual_seed(0)
        w = torch.randn(512, 2048, device="cuda")
        off = {}
        for k in range(1, 7):
            mse = ((linear.encode(w, k, "none", 0, "none", 0).dense() - w) ** 2).mean().item()
            off[k] = round(mse / GAUSSIAN_MSE[k] - 1, 3)
            print(f"k={k} encoder mse {mse:.6f} r_k {GAUSSIAN_MSE[k]}")
            for f in (0.9, 1.1):  # the scale factor is a local optimum
                linear.SCALE_FACTOR[k], k_f = linear.SCALE_FACTOR[k] * f, linear.SCALE_FACTOR[k]
                other = ((linear.encode(w, k, "none", 0, "none", 0).dense() - w) ** 2).mean().item()
                linear.SCALE_FACTOR[k] = k_f
                self.assertGreater(other, 0.995 * mse, f"k={k}: scale factor x {f} gives {other:.6f}")
        self.assertTrue(all(abs(v) < 0.03 for v in off.values()), off)


class TestLinearCPU(unittest.TestCase):
    def test_block_ldl_fp64_parity_and_reconstruction(self):
        torch.manual_seed(10)
        K, b = 128, 16
        X = torch.randn(512, K, dtype=torch.float64) @ (torch.randn(K, K, dtype=torch.float64) * 0.2 + torch.eye(K, dtype=torch.float64))
        X[:, :4] *= 100.0
        H = X.T @ X / X.shape[0]
        Hd = linear.prepare_hessian(H, 0.025)
        L = linear.block_ldl(Hd, b=b)

        # Compare against explicit block-diagonal inverse reference in FP64
        m = K // b
        Lc = torch.linalg.cholesky(Hd)
        DL = torch.diagonal(Lc.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)
        L_ref = torch.einsum("nmb,mbc->nmc", Lc.reshape(K, m, b), torch.linalg.inv(DL)).reshape(K, K)
        rel = float((L - L_ref).norm() / L_ref.norm())
        self.assertLess(rel, 1e-12)

        # Verify H = L D L^T where D is block-diagonal
        D = torch.linalg.solve_triangular(L, torch.linalg.solve_triangular(L, Hd, upper=False).T, upper=False).T
        recon = L @ D @ L.T
        self.assertLess(float((recon - Hd).norm() / Hd.norm()), 1e-12)
        # Off-block entries of D must be ~0
        Db = D.view(m, b, m, b).clone()
        idx = torch.arange(m)
        Db[idx, :, idx, :] = 0.0
        self.assertLess(float(Db.abs().max()), 1e-11)

    def test_prepare_hessian_decouples_dead_channels(self):
        torch.manual_seed(11)
        K = 64
        X = torch.randn(256, K)
        X[:, 5] = 0.0
        X[:, 19] = 0.0
        H = X.T @ X / X.shape[0]
        # Inject tiny off-diagonal asymmetry + negative zero-noise on dead channel
        H = H.clone()
        H[5, 5] = -1e-12
        H[5, 10] = 1e-7
        Hd = linear.prepare_hessian(H, 0.025)
        # Dead channels are decoupled and set to 1 + sigma_reg on diag
        for d_idx in (5, 19):
            row = Hd[d_idx].clone()
            row[d_idx] = 0.0
            self.assertEqual(float(row.abs().max()), 0.0)
            self.assertAlmostEqual(float(Hd[d_idx, d_idx]), 1.025, places=12)
        L = linear.regularized_ldl(H, 0.025)
        self.assertTrue(torch.isfinite(L).all())
        # Dead channels must not propagate error to or from other blocks
        for d_idx in (5, 19):
            col = L[:, d_idx].clone()
            col[d_idx] = 0.0
            self.assertLess(float(col.abs().max()), 1e-6)

    def test_regularized_ldl_retries_on_cpu(self):
        torch.manual_seed(12)
        K = 128
        Q, _ = torch.linalg.qr(torch.randn(K, K))
        ev = torch.linspace(0.5, 1.5, K)
        ev[0] = -0.06
        H = ((Q * ev) @ Q.T).float()
        H = (H + H.T) / 2
        L = linear.regularized_ldl(H, 0.025)
        self.assertTrue(torch.isfinite(L).all())
        self.assertTrue(torch.allclose(L.diagonal(), torch.ones(K), atol=1e-6))


if __name__ == "__main__":
    unittest.main()
