"""CodedLinear matches the dense reconstruction, and its scale gradients match a differentiable reference."""
import unittest

import torch

from nariq.encode import linear, student
from nariq.encode.export import coded_record, coded_tensors


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestCodedLinear(unittest.TestCase):
    def make(self, leaf, N, K):
        torch.manual_seed(0)
        w = torch.randn(N, K, device="cuda")
        rk, rb, ck, cb = student.qwen35.SIDES[leaf]
        c = linear.encode(w, 3, rk, rb, ck, cb, seed=5)
        t = coded_tensors("m", c)
        return c, student.CodedLinear({k: v.cuda() for k, v in t.items()}, coded_record(c), "m")

    def test_forward_and_grads(self):
        for leaf, N, K in (("self_attn.o_proj", 512, 2048), ("linear_attn.in_proj_qkv", 4096, 512),
                           ("mlp.down_proj", 256, 1024)):
            c, cl = self.make(leaf, N, K)
            x = torch.randn(7, K, device="cuda", dtype=torch.bfloat16)
            y = cl(x)
            ref = x.float() @ c.dense().T
            rel = ((y.float() - ref).norm() / ref.norm()).item()
            self.assertLess(rel, 2e-2, leaf)
            # gradients of s16 / pre / post against the dense formula with autograd
            g = torch.randn_like(y.float())
            (y.float() * g).sum().backward()
            s16 = c.s16.float().clone().requires_grad_()
            pre = c.su.clone().requires_grad_()
            post = (c.sv * c.row_scale).clone().requires_grad_()
            grid = c.grid()
            W = grid * s16.repeat_interleave(16)[None, :]
            W = c.cols.inverse(W, pre)
            W = c.rows.inverse(W.T, post).T
            ((x.float() @ W.T) * g).sum().backward()
            # multipliers start at 1: d/dm = base * d/d(effective)
            for name, ours, theirs in (("s16", cl.m_s16.grad, s16.grad * cl.s16_0), ("pre", cl.m_pre.grad, pre.grad * cl.pre_0),
                                       ("post", cl.m_post.grad, post.grad * cl.post_0)):
                err = ((ours - theirs).norm() / theirs.norm()).item()
                self.assertLess(err, 3e-2, f"{leaf} {name} {err}")

    def test_output_factor_in_host_memory(self):
        """H_out accumulated through host memory (more factors per pass) equals the factor kept on the GPU."""
        _, cl = self.make("mlp.down_proj", 256, 1024)
        out = {}
        for host in (False, True):
            torch.manual_seed(3)
            cl.track_hout(host=host)
            cl.hout_active = True
            for _ in range(3):
                x = torch.randn(50, 1024, device="cuda", dtype=torch.bfloat16).requires_grad_()
                y = cl(x)
                (y.float() * torch.randn_like(y.float())).sum().backward()
                cl.flush_hout()
            self.assertEqual(cl.hout.is_cuda, not host)
            self.assertIsNone(cl.hout_part)
            out[host] = (cl.hout.cpu() / cl.hout_n).clone()
            self.assertEqual(cl.hout_n, 150)
            cl.release_hout()
        torch.testing.assert_close(out[True], out[False], rtol=1e-5, atol=1e-7)


class TestKL(unittest.TestCase):
    def test_full_kl_matches_reference(self):
        torch.manual_seed(0)
        t = torch.randn(64, 5000) * 3
        q = t + torch.randn_like(t) * 0.5
        ref = torch.nn.functional.kl_div(torch.log_softmax(q, -1), torch.log_softmax(t, -1), log_target=True,
                                         reduction="none").sum(-1)
        ours = student.full_kl(q, t)
        torch.testing.assert_close(ours, ref, rtol=1e-5, atol=1e-6)

    def test_topk_approximation_is_biased(self):
        """The old top-64 + tail bucket underestimates KL when the student moves mass inside the tail."""
        torch.manual_seed(1)
        t = torch.randn(256, 20000) * 2.0  # high-entropy rows, like plain-text positions
        q = t + torch.randn_like(t) * 0.3
        exact = student.full_kl(q, t).mean().item()
        lt = torch.log_softmax(t, -1)
        v, ix = lt.topk(64, -1)
        lq = torch.log_softmax(q, -1)
        lq_k = lq.gather(1, ix)
        tail_p = (1 - v.exp().sum(-1)).clamp_min(1e-8)
        tail_q = (1 - lq_k.exp().sum(-1)).clamp_min(1e-8)
        approx = ((v.exp() * (v - lq_k)).sum(-1) + tail_p * (tail_p.log() - tail_q.log())).mean().item()
        print(f"exact KL {exact:.5f}, top-64 approximation {approx:.5f} ({approx / exact:.1%})")
        self.assertLess(approx, 0.5 * exact)


if __name__ == "__main__":
    unittest.main()
