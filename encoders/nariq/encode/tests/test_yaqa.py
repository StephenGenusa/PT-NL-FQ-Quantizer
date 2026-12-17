"""YAQA Sketch A on the BF16 model (YAQA section 3.2.1, its custom_linear_A.py): the alternating factor updates, their
convergence to the best Kronecker factors of the per-token Hessian, the factor storage, the layer-by-layer pass against
plain autograd, and the rotation of output-side statistics into a coded module's basis."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from nariq.encode import linear, yaqa
from nariq.encode.calib import Calib
from nariq.encode.fisher import heldout_error


class TestSketchA(unittest.TestCase):
    def test_update_formula(self):
        """H_out += sum_t g_t g_t^T (x_t^T H_in x_t) / ||H_in||_F^2 (custom_linear_A.py, odd iterations); H_in the
        same with the roles swapped."""
        torch.manual_seed(0)
        x, g = torch.randn(50, 6, dtype=torch.float64), torch.randn(50, 4, dtype=torch.float64)
        A = torch.randn(6, 6, dtype=torch.float64)
        Hin = A @ A.T
        acc = torch.zeros(4, 4, dtype=torch.float64)
        yaqa.accumulate(acc, g, x, Hin)
        ref = sum(torch.outer(g[t], g[t]) * (x[t] @ Hin @ x[t]) for t in range(50)) / Hin.norm() ** 2
        torch.testing.assert_close(acc, ref)

    def test_alternating_updates_find_the_best_kronecker_factors(self):
        """Power iteration on the per-token Hessian H_A = E[x x^T kron g g^T] (YAQA eq. 10-11) converges to the
        leading singular pair of its rearrangement (the Frobenius-best H_O kron H_I, Van Loan-Pitsianis)."""
        torch.manual_seed(1)
        T, n, m = 400, 5, 4
        x = torch.randn(T, n, dtype=torch.float64) @ torch.randn(n, n, dtype=torch.float64)
        g = torch.randn(T, m, dtype=torch.float64) @ torch.randn(m, m, dtype=torch.float64)
        g = g * (1 + x[:, :1].abs())  # correlated sides: the factors are not just E[xx^T] and E[gg^T]
        R = torch.stack([torch.outer(x[t], x[t]).flatten() for t in range(T)]).T @ \
            torch.stack([torch.outer(g[t], g[t]).flatten() for t in range(T)]) / T
        U, S, Vh = torch.linalg.svd(R)
        best_in, best_out = U[:, 0].reshape(n, n), Vh[0].reshape(m, m)
        Hin = x.T @ x / T  # iteration 0: the LDLQ Hessian
        for it in range(6):
            Hout = torch.zeros(m, m, dtype=torch.float64)
            yaqa.accumulate(Hout, g, x, Hin)
            Hin_new = torch.zeros(n, n, dtype=torch.float64)
            yaqa.accumulate(Hin_new, x, g, Hout / T)
            Hin = Hin_new / T
        cos = lambda a, b: float(abs((a * b).sum()) / (a.norm() * b.norm()))
        print(f"cosine to the best Kronecker factors: in {cos(Hin, best_in):.6f}, out {cos(Hout, best_out):.6f}")
        self.assertGreater(cos(Hin, best_in), 0.9999)
        self.assertGreater(cos(Hout, best_out), 0.9999)

    def test_block_triangular_storage_roundtrip(self):
        torch.manual_seed(2)
        for n in (5, 64, 1000):
            A = torch.randn(n, n)
            A = A + A.T
            packed = yaqa.pack_symmetric(A, block=64)
            self.assertLess(packed.numel(), 0.6 * n * n + 64 * n)
            torch.testing.assert_close(yaqa.unpack_symmetric(packed, n, block=64), A)


def tiny():
    cfg = Qwen3_5TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                            linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=128,
                            layer_types=["linear_attention", "full_attention", "linear_attention"])
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    layers = []
    for i in range(3):
        layer = mq.Qwen3_5DecoderLayer(cfg, i).cuda()
        with torch.no_grad():
            for p in layer.parameters():
                p.add_(0.1 * torch.randn_like(p))
        layers.append(layer.eval())
    return cfg, layers


class TinySource:
    """The interface yaqa reads the BF16 model through (stream.Model in a real run), here fp32 and exact."""

    def __init__(self):
        self.cfg, self.layers = tiny()
        g = torch.Generator().manual_seed(3)
        self.E = torch.randn(128, 64, generator=g)
        self.norm_weight = (0.1 * torch.randn(64, generator=g)).cuda()
        self.lm_head = (0.3 * torch.randn(128, 64, generator=g)).cuda()
        self.loads = 0

    def layer(self, i):
        self.loads += 1
        return self.layers[i]

    def embed(self, ids):
        return self.E[ids.cpu()]


def tiny_calib():
    seqs = []
    g = torch.Generator().manual_seed(4)
    for n in (37, 50, 23, 41):
        ids = torch.randint(0, 128, (n,), generator=g).numpy().astype("int32")
        mask = (torch.rand(n, generator=g) < 0.5).numpy().astype("uint8")
        seqs.append((ids, mask))
    return Calib.build(seqs)


def brute_force(src, calib, seqs, bands, update, fixed, seed):
    """Plain autograd through the whole model, one sequence at a time, the same labels."""
    acc, rows = {}, {}
    rot = mq.Qwen3_5TextRotaryEmbedding(src.cfg).cuda()
    for s in seqs:
        ids, mask = calib.seq(s)
        caps = {}
        handles = []
        for i, layer in enumerate(src.layers):
            for name, mod in layer.named_modules():
                if isinstance(mod, torch.nn.Linear):
                    key = f"model.language_model.layers.{i}.{name}"

                    def hook(m, inp, out, key=key):
                        caps[key] = [inp[0].detach().reshape(-1, inp[0].shape[-1]), out]
                        out.retain_grad()
                    handles.append(mod.register_forward_hook(hook))
        x = src.embed(torch.as_tensor(ids, dtype=torch.long)).cuda()[None]
        n = x.shape[1]
        pe = rot(x, torch.arange(n, device="cuda").view(1, 1, -1).expand(3, 1, n))
        h = x
        for layer in src.layers:
            h = layer(h, position_embeddings=pe)
        hn = h[0].float()
        hn = hn * torch.rsqrt(hn.pow(2).mean(-1, keepdim=True) + src.cfg.rms_norm_eps) * (1 + src.norm_weight)
        target = torch.as_tensor(mask[1:], dtype=torch.bool, device="cuda")
        xt = hn[:-1][target]
        logits = xt @ src.lm_head.T
        y = yaqa.sample_labels(logits.detach(), seed, s)
        loss = torch.nn.functional.cross_entropy(logits, y, reduction="sum")
        loss.backward()
        for h_ in handles:
            h_.remove()
        dlog = torch.softmax(logits.detach(), -1)
        dlog[torch.arange(len(y)), y] -= 1
        for b, (name, cols) in enumerate(bands):
            caps[name] = [xt.detach(), None, dlog[:, cols]]
        for key, c in caps.items():
            xin = c[0].float()
            gout = c[2] if len(c) == 3 else c[1].grad.reshape(-1, c[1].shape[-1]).float()
            a, b_, F = (gout, xin, fixed[key]) if update == "out" else (xin, gout, fixed[key])
            if key not in acc:
                acc[key] = torch.zeros(a.shape[1], a.shape[1], device="cuda")
                rows[key] = 0
            yaqa.accumulate(acc[key], a, b_, F)
            rows[key] += a.shape[0]
    return {k: acc[k] / rows[k] for k in acc}


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestFactorPass(unittest.TestCase):
    def setUp(self):
        self.src = TinySource()
        self.calib = tiny_calib()
        order = torch.randperm(128, generator=torch.Generator().manual_seed(5))
        self.bands_meta = {"bands": [{"key": "band00", "n": 64}, {"key": "band01", "n": 64}],
                           "vocab_order": order.tolist()}
        self.bands = [("lm_head.band00", order[:64].cuda()), ("lm_head.band01", order[64:].cuda())]
        self.modules = yaqa.all_modules(self.src.cfg, self.bands_meta)
        g = torch.Generator().manual_seed(6)
        self.fixed_in, self.fixed_out = {}, {}
        for m, (n_in, n_out) in self.modules.items():
            A, B = torch.randn(n_in, n_in, generator=g), torch.randn(n_out, n_out, generator=g)
            self.fixed_in[m] = (A @ A.T / n_in + torch.eye(n_in)).cuda()
            self.fixed_out[m] = (B @ B.T / n_out + torch.eye(n_out)).cuda()

    def run_pass(self, update, act_bytes, store_dir=None, segment=8, chunk=4096):
        fixed = self.fixed_in if update == "out" else self.fixed_out
        out = {}
        p = yaqa.FactorPass(self.src, self.calib, [0, 1, 2, 3], self.modules, self.bands_meta, seed=7, mlp_chunk=chunk,
                            act_bytes=act_bytes, store_dir=store_dir, segment=segment)
        p.run(update, lambda m: fixed[m], lambda m, acc, n: out.__setitem__(m, out.get(m, 0) + acc.clone()) or
              out.__setitem__(m + "#n", out.get(m + "#n", 0) + n))
        return {m: out[m] / out[m + "#n"] for m in self.modules}

    def test_factors_match_autograd(self):
        """Every segment length (checkpoints every layer, a partial last segment, one segment for all layers). The MLP
        runs unchunked here: chunks change matrix-product shapes, and the DeltaNet kernels (TF32 dot products) amplify
        those last-bit differences to about 1e-4 (test_mlp_chunks_move_factors_by_rounding_only)."""
        for update in ("out", "in"):
            fixed = self.fixed_in if update == "out" else self.fixed_out
            ref = brute_force(self.src, self.calib, [0, 1, 2, 3], self.bands, update, fixed, seed=7)
            for segment in (1, 2, 8):
                ours = self.run_pass(update, act_bytes=1 << 30, segment=segment)
                self.assertEqual(set(ours), set(ref))
                for m in ref:
                    err = float((ours[m] - ref[m]).norm() / ref[m].norm())
                    self.assertLess(err, 1e-5, f"{update} segment {segment} {m}: {err}")

    def test_mlp_chunks_move_factors_by_rounding_only(self):
        for update in ("out", "in"):
            whole, chunked = self.run_pass(update, 1 << 30), self.run_pass(update, 1 << 30, chunk=8)
            for m in whole:
                self.assertLess(float((chunked[m] - whole[m]).norm() / whole[m].norm()), 1e-3, m)

    def test_batches_through_disk_give_the_same_factors(self):
        one = self.run_pass("out", act_bytes=1 << 30)
        with tempfile.TemporaryDirectory() as d:
            small = 15 * yaqa.store_bytes_per_token(3, 64, 8, 4)[0]  # room for 15 tokens: one sequence per batch
            loads = self.src.loads
            many = self.run_pass("out", act_bytes=small, store_dir=Path(d))
            self.assertGreater(self.src.loads - loads, 3 * 2)  # several batches, each loading the layers again
        for m in one:
            self.assertLess(float((many[m] - one[m]).norm() / one[m].norm()), 1e-5, m)

    def test_heldout_rows(self):
        p = yaqa.FactorPass(self.src, self.calib, [0, 1], self.modules, self.bands_meta, seed=7, mlp_chunk=8,
                            act_bytes=1 << 30)
        pairs = p.collect_rows(stride=3, max_rows=10, band_stride=2)
        for m, (n_in, n_out) in self.modules.items():
            X, G = pairs[m]
            self.assertEqual(X.shape[1], n_in, m)
            self.assertEqual(G.shape[1], n_out, m)
            self.assertEqual(X.shape[0], G.shape[0], m)
            self.assertLessEqual(G.shape[0], 10)
            self.assertGreater(G.shape[0], 0)


class TestHostMemory(unittest.TestCase):
    """In a container /proc/meminfo shows the host; the cgroup limit less the working set is what the job may use."""

    def tree(self, files: dict[str, str]) -> Path:
        root = Path(tempfile.mkdtemp())
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        return root

    MEMINFO = "MemTotal: 538968064 kB\nMemAvailable: 524288000 kB\n"  # 500 GiB free on the host

    def test_no_cgroup_limit_uses_meminfo(self):
        root = self.tree({"proc/meminfo": self.MEMINFO})
        self.assertEqual(yaqa.available_host_bytes(root), 500 * 2 ** 30)

    def test_cgroup_v2_unlimited_uses_meminfo(self):
        root = self.tree({"proc/meminfo": self.MEMINFO, "sys/fs/cgroup/memory.max": "max\n",
                          "sys/fs/cgroup/memory.current": str(2 ** 30), "sys/fs/cgroup/memory.stat": "inactive_file 0\n"})
        self.assertEqual(yaqa.available_host_bytes(root), 500 * 2 ** 30)

    def test_cgroup_v2_limit_less_working_set(self):
        """256 GiB limit, 40 GiB charged of which 10 GiB is reclaimable page cache: 226 GiB usable."""
        root = self.tree({"proc/meminfo": self.MEMINFO, "sys/fs/cgroup/memory.max": str(256 * 2 ** 30),
                          "sys/fs/cgroup/memory.current": str(40 * 2 ** 30),
                          "sys/fs/cgroup/memory.stat": f"anon 1\ninactive_file {10 * 2 ** 30}\nactive_file 5\n"})
        self.assertEqual(yaqa.available_host_bytes(root), 226 * 2 ** 30)

    def test_cgroup_v1_limit_less_working_set(self):
        root = self.tree({"proc/meminfo": self.MEMINFO,
                          "sys/fs/cgroup/memory/memory.limit_in_bytes": str(142 * 2 ** 30),
                          "sys/fs/cgroup/memory/memory.usage_in_bytes": str(12 * 2 ** 30),
                          "sys/fs/cgroup/memory/memory.stat": f"total_inactive_file {2 * 2 ** 30}\n"})
        self.assertEqual(yaqa.available_host_bytes(root), 132 * 2 ** 30)

    def test_cgroup_v1_unlimited_sentinel_uses_meminfo(self):
        root = self.tree({"proc/meminfo": self.MEMINFO,
                          "sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712\n",
                          "sys/fs/cgroup/memory/memory.usage_in_bytes": "0", "sys/fs/cgroup/memory/memory.stat": ""})
        self.assertEqual(yaqa.available_host_bytes(root), 500 * 2 ** 30)

    def test_host_tighter_than_cgroup_uses_host(self):
        root = self.tree({"proc/meminfo": "MemAvailable: 1048576 kB\n", "sys/fs/cgroup/memory.max": str(256 * 2 ** 30),
                          "sys/fs/cgroup/memory.current": "0", "sys/fs/cgroup/memory.stat": ""})
        self.assertEqual(yaqa.available_host_bytes(root), 2 ** 30)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestRotation(unittest.TestCase):
    def test_output_statistics_rotate_into_the_coded_basis(self):
        """two_sided takes H_out and G in the original basis; the coded module's rotated output basis must keep
        g^T E x, so the held-out curvature-weighted error and tr(E^T H_out E H_in) are unchanged."""
        torch.manual_seed(0)
        N, K = 256, 512
        w = torch.randn(N, K, device="cuda")
        c = linear.encode(w, 2, "rhtp", 128, "rht", 512, seed=3)
        E = c.dense() - w
        G, X = torch.randn(300, N, device="cuda"), torch.randn(200, K, device="cuda")
        from nariq.encode import reencode
        Er = reencode.rotated_error(c, w)
        Gr = reencode.rotate_rows(c, G)
        a, b = heldout_error(E, G, X), heldout_error(Er, Gr, X)
        self.assertLess(abs(a - b) / a, 1e-4)
        H = G.T @ G
        Hr = reencode.rotate_factor(c, H)
        torch.testing.assert_close(Hr, Gr.T @ Gr, rtol=1e-3, atol=1e-2)

    def test_staged_factor_store_preserves_previous_until_commit(self):
        with tempfile.TemporaryDirectory() as d:
            store = yaqa.FactorStore(Path(d), "hout", staged=True)
            a1 = torch.eye(4, device="cuda") * 2.0
            store.add("m", a1, 1)
            store.commit()
            store.fresh.clear()
            a2 = torch.eye(4, device="cuda") * 5.0
            store.add("m", a2, 1)
            torch.testing.assert_close(store.get("m", 4), a1)  # mid-iteration crash keeps committed t-2 factor
            store.commit()
            torch.testing.assert_close(store.get("m", 4), a2)


if __name__ == "__main__":
    unittest.main()
