"""The coded token embedding of the student: rows as the encoder reconstructs them, trainable scales, bounded GPU
memory, and width scores for frequency bands (paper section 2: every coded matrix's scales are tuned; at 2.0 bpw the
embedding bands are modules of the allocation)."""
import unittest

import torch

from nariq.encode import linear, student
from nariq.encode.export import coded_record, coded_tensors


def band(n, k_dim, bits, seed):
    torch.manual_seed(seed)
    w = torch.randn(n, k_dim) * torch.linspace(0.5, 2.0, n)[:, None]
    c = linear.encode_rowwise(w, bits, "rht", 128, seed=seed)
    t = {k: v.cuda() for k, v in coded_tensors("e", c).items()}
    return c, (t, coded_record(c), "e")


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestCodedEmbedding(unittest.TestCase):
    def test_rows_match_dense_and_memory_is_bounded(self):
        n, k_dim = 32768, 512
        c, part = band(n, k_dim, 2, 1)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        emb = student.CodedEmbedding([part], None, "cuda", chunk=2048)
        peak = torch.cuda.max_memory_allocated() - base
        table = 4 * n * k_dim
        print(f"embedding build peak {peak / table:.2f} x the fp32 table")
        self.assertLess(peak, 0.5 * table)  # a whole-matrix decode on the GPU takes about 4 x
        ids = torch.randint(0, n, (300,))
        ref = c.dense()[ids.cuda()]
        out = emb(ids).float()
        self.assertLess(((out - ref).norm() / ref.norm()).item(), 5e-3)  # bf16 output

    def test_bands_and_scale_gradients(self):
        k_dim = 256
        sizes = [64, 32, 48]
        coded, parts = zip(*[band(n, k_dim, 3, 10 + b) for b, n in enumerate(sizes)])
        order = torch.randperm(sum(sizes), generator=torch.Generator().manual_seed(0))  # banded position -> token
        emb = student.CodedEmbedding(list(parts), order, "cuda")
        table = torch.empty(sum(sizes), k_dim, device="cuda")
        table[order.cuda()] = torch.cat([c.dense() for c in coded])
        ids = torch.randint(0, sum(sizes), (200,))
        g = torch.randn(200, k_dim, device="cuda")
        out = emb(ids, dtype=torch.float32)
        self.assertLess(((out - table[ids.cuda()]).norm() / table.norm()).item(), 1e-5)
        (out * g).sum().backward()
        # reference: the dense formula of band 1 with autograd on its scales
        c = coded[1]
        s16 = c.s16.float().clone().requires_grad_()
        pre = c.su.clone().requires_grad_()
        post = (c.sv * c.row_scale).clone().requires_grad_()
        W = c.cols.inverse(c.grid() * s16.repeat_interleave(16)[None, :], pre) * post[:, None]
        pos = torch.empty(sum(sizes), dtype=torch.long)
        pos[order] = torch.arange(sum(sizes))
        rows = pos[ids] - sizes[0]
        sel = (rows >= 0) & (rows < sizes[1])
        (W[rows[sel].cuda()] * g[sel.cuda()]).sum().backward()
        b = emb.bands[1]
        for name, ours, theirs in (("s16", b.m_s16.grad, s16.grad * b.s16_0), ("pre", b.m_pre.grad, pre.grad * b.pre_0),
                                   ("post", b.m_post.grad, post.grad * b.post_0)):
            self.assertLess(((ours - theirs).norm() / theirs.norm()).item(), 1e-4, name)

    def test_band_scores(self):
        """<G, W_c - W_k> of an embedding band is the sum over its tokens of g_t . (row_c - row_k)."""
        k_dim, sizes = 256, [64, 64]
        order = torch.arange(128)
        cur = [band(n, k_dim, 2, 20 + b) for b, n in enumerate(sizes)]
        alt = [band(n, k_dim, 3, 20 + b) for b, n in enumerate(sizes)]
        emb = student.CodedEmbedding([p for _, p in cur], order, "cuda")
        emb.alts = {1: [(3, student.EmbedBand(*alt[1][1], "cuda"))]}
        ids = torch.randint(0, 128, (500,))
        g = torch.randn(500, k_dim, device="cuda")
        scores = emb.band_scores(ids, g)
        self.assertEqual(set(scores), {1})
        sel = ids >= 64
        d = (cur[1][0].dense() - alt[1][0].dense())[(ids[sel] - 64).cuda()]
        ref = float((g[sel.cuda()] * d).sum())
        self.assertAlmostEqual(scores[1][3], ref, delta=1e-4 * abs(ref))


if __name__ == "__main__":
    unittest.main()
