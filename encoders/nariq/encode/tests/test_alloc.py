"""Width allocation as in the paper (section 2, eq. 2-3)."""
import itertools
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from nariq.encode import alloc


class TestAlloc(unittest.TestCase):
    def test_ratio_is_measured_trellis_mse(self):
        # paper: "a module's loss at 2 bits is predicted as about 3.9 times its loss at 3 bits"
        r = alloc.ratio({}, "m", 2, 3, "gaussian")
        print(f"r_2 / r_3 = {r:.2f}")
        self.assertAlmostEqual(r, 3.9, delta=0.1)
        self.assertEqual(alloc.DEFAULT_RATIO, "gaussian")

    def test_estimate_recovers_module_loss(self):
        """l_c = mean over k != c of 1/2 <G, W_c - W_k>, from per-sequence score sums over target positions."""
        rng = np.random.default_rng(0)
        true_l = {"a": 2e-4, "b": 5e-5}
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "scores.jsonl"
            n_per = 1000
            with p.open("w") as f:
                for s in range(400):
                    sc = {}
                    for m, l in true_l.items():
                        # per-sequence score sums: 2 l per target position plus noise, for k = 2 and 4 (c = 3)
                        sc[m] = {str(k): float(2 * l * n_per + rng.normal(0, 2 * l * n_per)) for k in (2, 4)}
                    f.write(json.dumps({"group": 0, "seq": s, "n": n_per, "scores": sc}) + "\n")
            est = alloc.estimates(p, {"a": 3, "b": 3}, {}, "gaussian")
        for m, l in true_l.items():
            mean, se = est[m]
            print(f"{m}: true {l:.3g} estimate {mean:.3g} +- {se:.2g}")
            self.assertLess(abs(mean - l), 4 * se)
            self.assertLess(se, 0.1 * l)

    def test_combine_inverse_variance_plus_two_se(self):
        out = alloc.combine([{"m": (1.0, 0.1)}, {"m": (2.0, 0.2)}], floor=1e-9)
        w1, w2 = 1 / 0.01, 1 / 0.04
        mean = (w1 * 1.0 + w2 * 2.0) / (w1 + w2)
        se = 1 / math.sqrt(w1 + w2)
        self.assertAlmostEqual(out["m"], mean + 2 * se, places=9)
        self.assertEqual(alloc.combine([{"m": (-5.0, 0.1)}], floor=1e-7)["m"], 1e-7)

    def test_knapsack_optimal_and_within_budget(self):
        rng = np.random.default_rng(3)
        mods = [f"m{i}" for i in range(6)]
        params = {m: int(rng.integers(1, 20)) * 1000 for m in mods}
        cost = {m: {k: float(rng.random() * 2.0 ** (-2 * k)) for k in (2, 3, 4, 5)} for m in mods}
        budget = sum(params.values()) * 3.0
        choice, total, used = alloc.knapsack(cost, params, budget, units=20000)
        best = min((sum(cost[m][k] for m, k in zip(mods, ks)), ks) for ks in itertools.product((2, 3, 4, 5), repeat=6)
                   if sum(params[m] * k for m, k in zip(mods, ks)) <= budget)
        self.assertLessEqual(used, budget)
        self.assertAlmostEqual(total, best[0], delta=1e-6 * best[0] + 1e-12)

    def test_allowed_widths_follow_the_paper(self):
        """Every encoded width is a candidate (the released lm_head bands reach 6 bits); linears and lm_head bands
        keep 2 bits or more, embedding bands may use 1 (paper section 2)."""
        import sys
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mods = {"lm_head.band00": (1, 2, 3, 4, 5, 6), "model.language_model.layers.0.mlp.up_proj": (1, 2, 3, 4, 5),
                    "embed_tokens.band15": (1, 2, 3)}
            for m, ks in mods.items():
                for k in ks:
                    (d / f"w{k}").mkdir(exist_ok=True)
                    (d / f"w{k}" / f"{m}.json").write_text(json.dumps({"bits": k, "params": 1000}))
            asg = {m: 3 for m in mods}
            (d / "asg.json").write_text(json.dumps(asg))
            with (d / "scores.jsonl").open("w") as f:
                for s in range(8):
                    sc = {m: {"2": 1.0 + 0.01 * s, "1": 1.0 + 0.01 * s} for m in mods}
                    sc["embed_tokens.band15"] = {"2": 1e-12 * (1 + s)}  # a band of tokens that never appear
                    f.write(json.dumps({"group": 0, "seq": s, "n": 100, "scores": sc}) + "\n")
            argv = ["alloc", "--codes", str(d), "--pass", str(d / "scores.jsonl"), str(d / "asg.json"),
                    "--budget-bits", str(1000 * (6 + 5 + 1)), "--out", str(d / "out.json")]
            with mock.patch.object(sys, "argv", argv):
                alloc.main()
            out = json.loads((d / "out.json").read_text())
        self.assertEqual(out, {"lm_head.band00": 6, "model.language_model.layers.0.mlp.up_proj": 5,
                               "embed_tokens.band15": 1})
        self.assertEqual(alloc.allowed_widths("model.language_model.layers.0.mlp.up_proj", (1, 2, 3)), [2, 3])
        self.assertEqual(alloc.allowed_widths("lm_head.band03", (1, 2, 6)), [2, 6])
        self.assertEqual(alloc.allowed_widths("embed_tokens.band03", (1, 2, 3), [2, 3]), [2, 3])

    def test_restart_skips_finished_records(self):
        """A restarted gradient pass appends to its output: records already there are not computed again (a duplicate
        would shrink the standard error of that sequence's estimates)."""
        from nariq.encode.gradpass import done_records
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "scores.jsonl"
            self.assertEqual(done_records(p, "group", "seq"), set())
            p.write_text(json.dumps({"group": 0, "seq": 3, "n": 1, "scores": {}}) + "\n"
                         + json.dumps({"module": "m", "bits": 3}) + "\n")
            self.assertEqual(done_records(p, "group", "seq"), {(0, 3)})
            self.assertEqual(done_records(p, "module"), {("m",)})

    def test_absent_and_sparse_embedding_bands(self):
        """An embedding band absent from some or all sequences keeps a finite SE and stays in the assignment."""
        import sys
        from unittest import mock
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            mods = {"lm_head.band00": (2, 3), "embed_tokens.band00": (1, 2, 3), "embed_tokens.band15": (1, 2, 3)}
            for m, ks in mods.items():
                for k in ks:
                    (d / f"w{k}").mkdir(exist_ok=True)
                    (d / f"w{k}" / f"{m}.json").write_text(json.dumps({"bits": k, "params": 1000}))
            asg = {m: 2 for m in mods}
            (d / "asg.json").write_text(json.dumps(asg))
            with (d / "scores.jsonl").open("w") as f:
                for s in range(8):
                    sc = {"lm_head.band00": {"3": 1.0 + 0.01 * s}}
                    if s == 0:  # sparse: appears in only one sequence
                        sc["embed_tokens.band00"] = {"1": 1e-3, "3": 1e-3}
                    # embed_tokens.band15 has zero tokens across all sequences
                    f.write(json.dumps({"group": 0, "seq": s, "n": 100, "scores": sc}) + "\n")
            recs = alloc.load_records(d)
            est = alloc.estimates(d / "scores.jsonl", asg, recs, "gaussian")
            self.assertTrue(math.isfinite(est["embed_tokens.band00"][1]))
            self.assertGreater(est["embed_tokens.band00"][1], 0.0)
            self.assertEqual(est["embed_tokens.band15"], (0.0, 0.0))
            argv = ["alloc", "--codes", str(d), "--pass", str(d / "scores.jsonl"), str(d / "asg.json"),
                    "--budget-bits", str(1000 * (3 + 1 + 1)), "--out", str(d / "out.json")]
            with mock.patch.object(sys, "argv", argv):
                alloc.main()
            out = json.loads((d / "out.json").read_text())
        self.assertEqual(out, {"lm_head.band00": 3, "embed_tokens.band00": 1, "embed_tokens.band15": 1})


if __name__ == "__main__":
    unittest.main()
