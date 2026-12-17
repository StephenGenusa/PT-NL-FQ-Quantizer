"""CPU tests for Qwen3.5-2B compatibility (tied embeddings fallback + dynamic Hadamard block clamping)."""
from __future__ import annotations

import os
import unittest
from pathlib import Path

import torch

from nariq.encode import bands, qwen35
from nariq.encode.model_io import Checkpoint


from shared.paths import MODELS_DIR

QWEN35_2B = MODELS_DIR / "Qwen3.5-2B"


class TestQwen35SmallCompat(unittest.TestCase):
    def test_clamp_block_handles_non_power_of_two_and_small_dims(self):
        # 27B shapes stay identical to SIDES
        self.assertEqual(qwen35.sides_for("self_attn.k_proj", 1024, 5120), ("rhtp", 1024, "rht", 128))
        # 2B k_proj/v_proj (512 x 2048) clamp row block 1024 -> 512
        self.assertEqual(qwen35.sides_for("self_attn.k_proj", 512, 2048), ("rhtp", 512, "rht", 128))
        # Non-power-of-two smaller dim (384 = 3 * 128) clamps cleanly to 128
        self.assertEqual(qwen35.sides_for("self_attn.k_proj", 384, 2048), ("rhtp", 128, "rht", 128))
        # 'none' stays 0
        self.assertEqual(qwen35.sides_for("linear_attn.in_proj_a", 16, 2048), ("none", 0, "rht", 128))

    @unittest.skipUnless(QWEN35_2B.exists(), "local Qwen3.5-2B checkpoint not present")
    def test_real_qwen35_2b_checkpoint_shapes_and_tied_head(self):
        ck = Checkpoint(QWEN35_2B)
        tc = ck.text_config()
        self.assertTrue(tc.get("tie_word_embeddings"))
        # Tied lm_head resolves to embed_tokens without error
        head = ck.get("lm_head.weight", torch.bfloat16)
        emb = ck.get(qwen35.PREFIX + "embed_tokens.weight", torch.bfloat16)
        self.assertEqual(head.shape, emb.shape)
        self.assertTrue(torch.equal(head[:4], emb[:4]))
        # Vocab bands match exact 248320 vocab
        sizes = bands.band_sizes(head.shape[0])
        self.assertEqual(sum(n for n, _ in sizes), head.shape[0])
        # Every coded module's clamped block divides its real tensor shape
        for mod in qwen35.coded_modules(tc):
            w = ck.get(mod + ".weight", dtype=None)
            rk, rb, ck_, cb = qwen35.sides_for(qwen35.leaf_of(mod), w.shape[0], w.shape[1])
            if rb:
                self.assertEqual(w.shape[0] % rb, 0, f"{mod} rows {w.shape[0]} % {rb}")
                self.assertEqual(rb & (rb - 1), 0)
            if cb:
                self.assertEqual(w.shape[1] % cb, 0, f"{mod} cols {w.shape[1]} % {cb}")
                self.assertEqual(cb & (cb - 1), 0)


    def test_alloc_text_params_unties_tied_head(self):
        from pathlib import Path
        from nariq.encode import alloc
        model_dir = QWEN35_2B
        if not model_dir.exists():
            self.skipTest("local Qwen3.5-2B checkpoint not present")
        n_tied = alloc.text_params(model_dir, untie_head=False)
        n_untied = alloc.text_params(model_dir, untie_head=True)
        self.assertEqual(n_untied - n_tied, 248320 * 2048)


if __name__ == "__main__":
    unittest.main()
