"""The layer-by-layer backward pass of the student (layer inputs in host memory, the MLP in position chunks) gives the
gradients of plain autograd, and the split of a decoder layer matches the Hugging Face layer."""
import unittest

import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from nariq.encode import student
from nariq.encode.tests.test_tune import small_layers


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestBackward(unittest.TestCase):
    def setUp(self):
        self.cfg, self.layers = small_layers()
        rot = mq.Qwen3_5TextRotaryEmbedding(self.cfg).cuda()
        torch.manual_seed(1)
        self.x = torch.randn(1, 40, 64, device="cuda").to(torch.bfloat16)
        self.pe = rot(self.x, torch.arange(40, device="cuda").view(1, 1, -1).expand(3, 1, 40))
        self.w = torch.randn(40, 64, device="cuda")

    def test_layer_split_matches_the_model(self):
        for layer in self.layers:
            with torch.no_grad():
                ref = layer(self.x, position_embeddings=self.pe)
                whole = student.forward_layer(layer, self.x, self.pe, chunk=4096)
                chunked = student.forward_layer(layer, self.x, self.pe, chunk=16)
            self.assertTrue(torch.equal(whole, ref))
            # bf16 matrix products round differently for other batch shapes
            self.assertLess(((chunked.float() - ref.float()).norm() / ref.float().norm()).item(), 1e-2)

    def test_gradients_match_autograd(self):
        params = [p for layer in self.layers for n, p in layer.named_parameters() if n.endswith("norm.weight")]
        x = self.x.clone().requires_grad_()
        h = x
        for layer in self.layers:
            h = layer(h, position_embeddings=self.pe)
        (h[0].float() * self.w).sum().backward()
        ref = [p.grad.clone() for p in params] + [x.grad.clone()]
        for p in params:
            p.grad = None

        def head(top):
            loss = (top[0].float() * self.w).sum()
            loss.backward()
            return float(loss)

        base = torch.cuda.memory_allocated()
        value, g = student.backward_layers(self.layers, self.pe, self.x, head, chunk=16)
        ours = [p.grad for p in params] + [g]
        for a, b in zip(ours, ref):
            self.assertLess(((a.float() - b.float()).norm() / b.float().norm()).item(), 2e-2)  # bf16 arithmetic
        self.assertLessEqual(torch.cuda.memory_allocated() - base, 2 * g.numel() * 4)  # no layer inputs left on the GPU


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestStreaming(unittest.TestCase):
    """Code words streamed from host memory one layer at a time (more GPU memory for long sequences) give the same
    forward values and gradients as resident codes."""

    def coded_layers(self):
        from nariq.encode import linear
        from nariq.encode.export import coded_record, coded_tensors
        cfg, layers = small_layers()
        for i, layer in enumerate(layers):
            w = layer.mlp.down_proj.weight.detach().float()
            c = linear.encode(w, 3, "rht", 64, "rht", 128, seed=i)
            t = {k: v.cuda() for k, v in coded_tensors("m", c).items()}
            layer.mlp.down_proj = student.CodedLinear(t, coded_record(c), "m")
        return cfg, layers

    def grad_pass(self, layers, pe, x, stream):
        if stream:
            for layer in layers:
                student.park_codes(layer)
        for layer in layers:
            for p in layer.parameters():
                p.grad = None
        w = torch.randn(x.shape[1], x.shape[2], device="cuda", generator=torch.Generator("cuda").manual_seed(2))

        def head(top):
            loss = (top[0].float() * w).sum()
            loss.backward()
            return float(loss)

        enter = (lambda l: student.enter_codes(l, "cuda")) if stream else None
        leave = student.leave_codes if stream else None
        value, g = student.backward_layers(layers, pe, x, head, chunk=16, enter=enter, leave=leave)
        grads = [layer.mlp.down_proj.m_s16.grad.clone() for layer in layers] + [g]
        return value, grads

    def test_streamed_codes_give_the_same_gradients(self):
        cfg, layers = self.coded_layers()
        rot = mq.Qwen3_5TextRotaryEmbedding(cfg).cuda()
        x = torch.randn(1, 40, 64, device="cuda").to(torch.bfloat16)
        pe = rot(x, torch.arange(40, device="cuda").view(1, 1, -1).expand(3, 1, 40))
        v1, g1 = self.grad_pass(layers, pe, x, stream=False)
        v2, g2 = self.grad_pass(layers, pe, x, stream=True)
        self.assertEqual(v1, v2)
        for a, b in zip(g1, g2):
            self.assertTrue(torch.equal(a, b))
        for layer in layers:  # codes back in pinned host memory after the pass
            self.assertFalse(layer.mlp.down_proj.words.is_cuda)
            self.assertTrue(layer.mlp.down_proj.words.is_pinned())


if __name__ == "__main__":
    unittest.main()
