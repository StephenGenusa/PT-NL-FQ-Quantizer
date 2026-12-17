"""The two-sided rule compares against the input-only codes, also when the module was re-encoded before (a second
budget on the same work directory); model_io refuses adapter settings the merge does not implement."""
import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from nariq.encode import linear, reencode
from nariq.encode.export import coded_record, coded_tensors
from nariq.encode.model_io import Checkpoint

MODULE = "model.language_model.layers.0.mlp.down_proj"


class FakeCk:
    def __init__(self, w):
        self.w = w

    def get(self, name, dtype=torch.float32, device="cpu"):
        return self.w.to(device=device, dtype=dtype)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTwoSided(unittest.TestCase):
    def test_second_run_compares_with_input_only_codes(self):
        torch.manual_seed(0)
        N, K = 256, 1024
        w = torch.randn(N, K)
        X = torch.randn(2048, K) @ (torch.randn(K, K) * 0.1 + torch.eye(K))
        G = torch.randn(2048, 8) @ torch.randn(8, N) + 0.3 * torch.randn(2048, N)  # correlated output gradients
        H_in, H_out = (X.T @ X / 2048).cuda(), (G.T @ G / 2048).cuda()
        with tempfile.TemporaryDirectory() as d:
            work = Path(d)
            cdir = work / "codes" / "w2"
            cdir.mkdir(parents=True)
            c1 = linear.encode(w.cuda(), 2, "rht", 128, "rht", 1024, H=H_in, seed=reencode.seed_of(MODULE))
            save_file(coded_tensors(MODULE, c1), str(cdir / f"{MODULE}.safetensors"))
            (cdir / f"{MODULE}.json").write_text(json.dumps({**coded_record(c1), "params": w.numel()}))
            first = reencode.two_sided(work, FakeCk(w), MODULE, 2, H_in, H_out, X[:512], G[:512])
            self.assertTrue(first["kept_two_sided"])
            second = reencode.two_sided(work, FakeCk(w), MODULE, 2, H_in, H_out, X[:512], G[:512])
            print(f"held-out two / one: first run {first['heldout_two_sided'] / first['heldout_one_sided']:.3f}, "
                  f"second run {second['heldout_two_sided'] / second['heldout_one_sided']:.3f}")
            self.assertAlmostEqual(second["heldout_one_sided"], first["heldout_one_sided"], delta=1e-6 * first["heldout_one_sided"])
            self.assertTrue(second["kept_two_sided"])
            self.assertTrue(json.loads((cdir / f"{MODULE}.json").read_text())["two_sided"])
            # restore: the work directory goes back to input-only codes
            self.assertEqual(reencode.restore(work), 1)
            self.assertFalse(json.loads((cdir / f"{MODULE}.json").read_text()).get("two_sided", False))
            self.assertFalse(any((cdir / "onesided").iterdir()))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestApply(unittest.TestCase):
    def test_apply_reads_the_yaqa_factors(self):
        """reencode apply: paired (X, G) rows from yaqa.py (exact Sketch A curvature), plus legacy unpaired fallback."""
        from safetensors.torch import save_file as save
        from nariq.encode import yaqa
        torch.manual_seed(0)
        N, K = 256, 1024
        w = torch.randn(N, K)
        X = torch.randn(2048, K) @ (torch.randn(K, K) * 0.1 + torch.eye(K))
        G = torch.randn(2048, 8) @ torch.randn(8, N) + 0.3 * torch.randn(2048, N)
        for paired in (True, False):
            with tempfile.TemporaryDirectory() as d:
                work = Path(d)
                cdir = work / "codes" / "w2"
                cdir.mkdir(parents=True)
                c1 = linear.encode(w.cuda(), 2, "rht", 128, "rht", 1024, H=(X.T @ X / 2048).cuda(), seed=reencode.seed_of(MODULE))
                save_file(coded_tensors(MODULE, c1), str(cdir / f"{MODULE}.safetensors"))
                (cdir / f"{MODULE}.json").write_text(json.dumps({**coded_record(c1), "params": w.numel()}))
                yaqa.FactorStore(work / "yaqa", "hin").add(MODULE, (X.T @ X).cuda(), 2048)
                yaqa.FactorStore(work / "yaqa", "hout").add(MODULE, (G.T @ G).cuda(), 2048)
                (work / "yaqa" / "heldout_g").mkdir()
                if paired:
                    save({"X": X[:512].to(torch.bfloat16), "G": G[:512].to(torch.bfloat16)},
                         str(work / "yaqa" / "heldout_g" / f"{MODULE}.safetensors"))
                else:
                    (work / "heldout").mkdir()
                    save({"mlp.down_proj": X[:512].to(torch.bfloat16)}, str(work / "heldout" / "layer0.safetensors"))
                    save({"G": G[:512].to(torch.bfloat16)}, str(work / "yaqa" / "heldout_g" / f"{MODULE}.safetensors"))
                out = work / "twosided.jsonl"
                n = reencode.apply(work, FakeCk(w), {MODULE: 2, "embed_tokens": 2}, out)
                self.assertEqual(n, 1)
                rec = json.loads(out.read_text())
                self.assertEqual((rec["module"], rec["bits"]), (MODULE, 2))
                self.assertTrue(rec["kept_two_sided"])
                self.assertEqual(reencode.apply(work, FakeCk(w), {MODULE: 2}, out), 0)


class TestAdapterChecks(unittest.TestCase):
    def test_unsupported_adapter_settings_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "m").mkdir()
            save_file({"a.weight": torch.zeros(4, 4)}, str(d / "m" / "model.safetensors"))
            (d / "m" / "config.json").write_text("{}")
            (d / "l").mkdir()
            save_file({"base_model.model.a.lora_A.weight": torch.zeros(2, 4),
                       "base_model.model.a.lora_B.weight": torch.zeros(4, 2)}, str(d / "l" / "adapter_model.safetensors"))
            base = {"peft_type": "LORA", "r": 2, "lora_alpha": 4}
            for bad in ({"rank_pattern": {"a": 4}}, {"alpha_pattern": {"a": 8}}, {"fan_in_fan_out": True},
                        {"lora_bias": True}, {"modules_to_save": ["lm_head"]}):
                (d / "l" / "adapter_config.json").write_text(json.dumps({**base, **bad}))
                with self.assertRaises(ValueError, msg=str(bad)):
                    Checkpoint(d / "m", d / "l")
            (d / "l" / "adapter_config.json").write_text(json.dumps({**base, "rank_pattern": {}, "modules_to_save": None}))
            self.assertEqual(Checkpoint(d / "m", d / "l").lora_scale, 2.0)


if __name__ == "__main__":
    unittest.main()
