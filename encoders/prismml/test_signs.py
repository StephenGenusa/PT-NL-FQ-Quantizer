"""Unit tests verifying self-contained Hadamard sign generation and zero external GGUF coupling."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from prismml import ptq_gptq, qat, tern as T


class TestSelfContainedSigns(unittest.TestCase):
    def test_no_hardcoded_reference_gguf(self):
        self.assertFalse(hasattr(T, "BONSAI"), "tern.py must not hardcode a reference GGUF path")

    def test_make_signs_deterministic_and_invertible(self):
        s1, blk1 = T.make_signs([512, 2048], blk=512, seed=42)
        s2, blk2 = T.make_signs([512, 2048], blk=512, seed=42)
        s3, _ = T.make_signs([512, 2048], blk=512, seed=99)

        self.assertEqual(blk1, 512)
        self.assertEqual(blk2, 512)
        self.assertEqual(set(s1.keys()), {512, 2048})
        for w in (512, 2048):
            self.assertEqual(tuple(s1[w].shape), (w,))
            self.assertEqual(s1[w].dtype, torch.float32)
            self.assertTrue(torch.all((s1[w] == 1.0) | (s1[w] == -1.0)))
            self.assertTrue(torch.equal(s1[w], s2[w]))
            self.assertFalse(torch.equal(s1[w], s3[w]))

            x = torch.randn(4, w)
            rt = T.unrotate(T.rotate(x, s1[w], blk1), s1[w], blk1)
            self.assertLess(float((rt - x).abs().max()), 1e-5)

    def test_manifest_roundtrip_and_signs_for_model(self):
        with tempfile.TemporaryDirectory() as d:
            plain_dir = Path(d) / "plain"
            rot_dir = Path(d) / "rot"
            plain_dir.mkdir()
            (plain_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_5_text"}))

            k_emb = T.EMBED
            k_lin = T.PRE + "layers.0.mlp.down_proj.weight"
            k_skip = T.PRE + "layers.0.linear_attn.in_proj_a.weight"
            tensors = {
                k_emb: torch.randn(16, 256),
                k_lin: torch.randn(256, 512),
                k_skip: torch.randn(16, 256),
            }
            save_file(tensors, str(plain_dir / "model.safetensors"))

            # Plain HF dir generates deterministic signs for ternary input widths only
            signs, blk = T.signs_for_model(str(plain_dir), blk=256, seed=7)
            self.assertEqual(blk, 256)
            self.assertEqual(set(signs.keys()), {256, 512})

            # Writing rotated checkpoint persists manifest; signs_for_model reads it back verbatim
            T.write_checkpoint(str(rot_dir), tensors, signs=signs, blk=blk, folded=[k_emb, k_lin], src=str(plain_dir))
            loaded, loaded_blk = T.load_manifest_signs(str(rot_dir))
            self.assertEqual(loaded_blk, 256)
            for w in (256, 512):
                self.assertTrue(torch.equal(loaded[w], signs[w]))

            auto_signs, auto_blk = T.signs_for_model(str(rot_dir), blk=128, seed=999)
            self.assertEqual(auto_blk, 256)
            for w in (256, 512):
                self.assertTrue(torch.equal(auto_signs[w], signs[w]))

    def test_ptq_cli_generates_signs_by_default(self):
        ap = ptq_gptq.build_parser()
        args = ap.parse_args([])
        self.assertEqual(args.signs_file, "")
        self.assertEqual(args.hadamard_block, 1024)
        self.assertEqual(args.sign_seed, 0)

    def test_qat_telemetry_without_ref(self):
        torch.manual_seed(0)
        sign = torch.ones(256)
        t = torch.zeros(16, 256, dtype=torch.int8)
        s = torch.ones(16, 2, dtype=torch.float32)
        mod = qat.TLinear(sign, 128, t, s)

        class DummyQ:
            t = 1
            mods = {T.PRE + "layers.0.mlp.up_proj.weight": mod}
            tt = torch.zeros(4, 256, dtype=torch.int8)
            ts = torch.ones(4, 2, dtype=torch.float32)

        tel = qat.Telemetry(DummyQ(), every=1)
        tel.see(T.PRE + "layers.0.mlp.up_proj.weight", t, s, t, s)
        row = tel.row()
        self.assertIn("up_proj", row)
        self.assertNotIn("agree_ref", row["up_proj"])


if __name__ == "__main__":
    unittest.main()
