"""Calibration splits follow the paper (section 3.1): whole repositories go to one split; general data is a separate
source that only scale tuning mixes in, at a 70:30 loss weight."""
import unittest

import numpy as np

from nariq.encode.calib import AGENT, GENERAL, Calib


def toy():
    seqs, groups, sources = [], [], []
    rng = np.random.default_rng(0)
    for r in range(30):  # 30 repositories, 1-5 sessions each
        for _ in range(rng.integers(1, 6)):
            n = int(rng.integers(50, 200))
            seqs.append((rng.integers(0, 100, n).astype(np.int32), (rng.random(n) < 0.3).astype(np.uint8)))
            groups.append(f"repo{r}")
            sources.append(AGENT)
    for g in range(40):
        n = int(rng.integers(50, 200))
        seqs.append((rng.integers(0, 100, n).astype(np.int32), (rng.random(n) < 0.5).astype(np.uint8)))
        groups.append(f"general:{g}")
        sources.append(GENERAL)
    return Calib.build(seqs, groups=groups, sources=sources)


class TestCalib(unittest.TestCase):
    def test_roundtrip(self):
        import tempfile, os
        c = toy()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "c.npz")
            c.save(p)
            c2 = Calib.load(p)
        self.assertEqual(c2.groups, c.groups)
        np.testing.assert_array_equal(c2.sources, c.sources)
        np.testing.assert_array_equal(c2.ids, c.ids)

    def test_split_by_repository(self):
        c = toy()
        sp = c.split()
        sets = {k: {c.groups[i] for i in v} for k, v in sp.items()}
        self.assertFalse(sets["calibration"] & sets["development"])
        self.assertFalse(sets["calibration"] & sets["reserve"])
        self.assertFalse(sets["development"] & sets["reserve"])
        self.assertEqual(sum(len(v) for v in sp.values()), len(c))
        for k in ("development", "reserve"):  # every split gets some agent data
            self.assertTrue(any(c.sources[i] == AGENT for i in sp[k]))
        self.assertEqual(c.split(), sp)  # deterministic

    def test_mix_weights(self):
        c = toy()
        idx = c.split()["calibration"]
        w = c.mix_weights(idx, general_share=0.3)
        pos = {i: int(c.seq(i)[1][1:].sum()) for i in idx}
        agent = sum(w[i] * pos[i] for i in idx if c.sources[i] == AGENT)
        general = sum(w[i] * pos[i] for i in idx if c.sources[i] == GENERAL)
        self.assertAlmostEqual(general / (agent + general), 0.3, places=6)
        only_agent = c.mix_weights(idx, general_share=0.0)
        self.assertTrue(all(only_agent[i] == 0 for i in idx if c.sources[i] == GENERAL))

    def test_file_without_repository_groups_warns(self):
        import os, tempfile, warnings
        c = toy()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "old.npz")
            np.savez(p, ids=c.ids, mask=c.mask, offsets=c.offsets)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                Calib.load(p)
        self.assertTrue(any("splits are by sequence" in str(x.message) for x in w))

    def test_take_is_a_reproducible_token_capped_subset(self):
        c = toy()
        idx = c.split()["calibration"]
        self.assertEqual(c.take(idx, None), [int(i) for i in idx])
        sub = c.take(idx, 2000)
        self.assertEqual(sub, c.take(idx, 2000))
        self.assertTrue(set(sub) < set(idx))
        self.assertEqual(sub, sorted(sub))
        total = sum(len(c.seq(i)[0]) for i in sub)
        self.assertLessEqual(total, 2000)
        self.assertGreater(total, 1800)  # sequences are 50-200 tokens: the cap is nearly filled

    def test_take_does_not_prefer_short_sequences(self):
        # 20 long and 20 short sessions, a cap of half the tokens: a random subset includes both kinds equally often
        seqs = [(np.ones(n, np.int32), np.ones(n, np.uint8)) for n in [100] * 20 + [1] * 20]
        c = Calib.build(seqs)
        idx = list(range(40))
        long_rate = short_rate = 0.0
        for seed in range(200):
            sub = set(c.take(idx, 1010, seed))
            long_rate += sum(i < 20 for i in sub) / 20 / 200
            short_rate += sum(i >= 20 for i in sub) / 20 / 200
        self.assertLess(abs(long_rate - short_rate), 0.1, f"long {long_rate:.3f}, short {short_rate:.3f}")


if __name__ == "__main__":
    unittest.main()
