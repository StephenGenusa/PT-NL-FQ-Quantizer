"""Scale and norm tuning (paper section 2, fourth change): every norm weight must move, and the step losses must keep
the 70:30 weighting of coding traces and general replies."""
import unittest

import numpy as np
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from nariq.encode import student, tune
from nariq.encode.calib import AGENT, GENERAL, Calib


class FakeCheckpoint:
    """BF16 tensors by name, as the real checkpoints store them."""

    def __init__(self, tensors):
        self.t = tensors

    def get(self, name, dtype=torch.float32, device="cpu"):
        t = self.t[name]
        return t.to(device=device, dtype=dtype or t.dtype)


def small_layers():
    cfg = Qwen3_5TextConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
                            linear_key_head_dim=16, linear_value_head_dim=16, vocab_size=128,
                            layer_types=["linear_attention", "full_attention"])
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    out = []
    for i in range(2):
        ref = mq.Qwen3_5DecoderLayer(cfg, i)
        tensors = {f"{student.PREFIX}layers.{i}.{n}": (p.detach() + 0.1 * torch.randn_like(p)).to(torch.bfloat16)
                   for n, p in ref.named_parameters()}
        with torch.device("meta"):
            layer = mq.Qwen3_5DecoderLayer(cfg, i)
        layer.load_state_dict(student.layer_state(FakeCheckpoint(tensors), i, layer, set(), "cuda"), assign=True)
        out.append(layer)
    return cfg, out


class TestNormTuning(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_every_norm_weight_takes_optimizer_steps(self):
        cfg, layers = small_layers()
        rot = mq.Qwen3_5TextRotaryEmbedding(cfg).cuda()
        x = torch.randn(1, 12, 64, device="cuda").to(torch.bfloat16)
        pe = rot(x, torch.arange(12, device="cuda").view(1, 1, -1).expand(3, 1, 12))
        norms = {f"{i}.{n}": p for i, layer in enumerate(layers) for n, p in layer.named_parameters()
                 if n.endswith("norm.weight")}
        self.assertEqual(len(norms), 7)  # 2 x (input, post-attention), the DeltaNet gated norm, q_norm, k_norm
        before = {n: p.detach().clone() for n, p in norms.items()}
        opt = torch.optim.Adam(list(norms.values()), lr=2e-5)  # the norm learning rate of tune.py
        for _ in range(3):
            h = x
            for layer in layers:
                h = layer(h, position_embeddings=pe)
            self.assertEqual(h.dtype, torch.bfloat16)
            h.float().pow(2).mean().backward()
            opt.step()
            opt.zero_grad()
        for n, p in norms.items():
            moved = (p.detach().float() != before[n].float()).float().mean().item()
            self.assertGreater(moved, 0.9, f"{n}: {moved:.1%} of the entries changed")

    def test_tuned_norms_export_without_bf16_rounding(self):
        from nariq.encode.export_final import plain_tensor
        stored = torch.tensor([0.25, -0.125, 0.5]).to(torch.bfloat16)
        tuned = stored.float() + 3e-5
        out = plain_tensor(student.PREFIX + "layers.0.input_layernorm.weight", stored, {"layers.0.input_layernorm.weight": tuned})
        self.assertTrue(torch.equal(out.float(), tuned))
        out = plain_tensor(student.PREFIX + "norm.weight", stored, {"norm_weight": tuned})
        self.assertTrue(torch.equal(out.float(), tuned))
        same = plain_tensor(student.PREFIX + "layers.0.linear_attn.A_log", stored, {})
        self.assertEqual(same.dtype, torch.bfloat16)


class TestMix(unittest.TestCase):
    def _check_schedule(self, n_agent: int, n_general: int, accum: int):
        from collections import Counter
        import random
        rng = np.random.default_rng(0)
        seqs, sources = [], []
        for _ in range(n_agent):  # long agent sessions with few model-written tokens
            n = int(rng.integers(3000, 6000))
            seqs.append((np.zeros(n, np.int32), (rng.random(n) < 0.1).astype(np.uint8)))
            sources.append(AGENT)
        for _ in range(n_general):  # short general replies
            n = int(rng.integers(200, 600))
            seqs.append((np.zeros(n, np.int32), (rng.random(n) < 0.7).astype(np.uint8)))
            sources.append(GENERAL)
        c = Calib.build(seqs, sources=sources)
        train = list(range(len(c)))
        w = c.mix_weights(train, 0.3)
        batches = tune.make_batches(train, c.sources, accum, 0.3, random.Random(0))
        counts = Counter(s for batch in batches for s in batch)
        tot = {AGENT: 0.0, GENERAL: 0.0}
        for batch in batches:
            # every Adam step must mix both sources (no pure-general steps normalized to full lr)
            self.assertTrue(any(c.sources[s] == AGENT for s in batch))
            self.assertTrue(any(c.sources[s] == GENERAL for s in batch))
            for s, scale in tune.step_scales(w, batch, len(batches), counts).items():
                tot[int(c.sources[s])] += scale * c.targets(s)
        share = tot[GENERAL] / (tot[AGENT] + tot[GENERAL])
        self.assertAlmostEqual(share, 0.3, places=6)
        self.assertAlmostEqual(tot[AGENT] + tot[GENERAL], len(batches), places=6)
        return share

    def test_step_scales_keep_the_70_30_objective(self):
        share = self._check_schedule(40, 160, accum=2)
        print(f"general share of the epoch's loss weight: {share:.4f}")
        # also when there are fewer general replies than steps (repeated general replies keep exact 70:30)
        self._check_schedule(20, 3, accum=2)


if __name__ == "__main__":
    unittest.main()
