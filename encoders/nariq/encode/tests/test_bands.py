"""Band layouts follow the released Qwen3.8-27B files (headers in research/downloads/gguf_headers/)."""
import json
import unittest
from pathlib import Path

from nariq.encode import bands

HEADERS = Path(__file__).resolve().parents[3] / "research" / "downloads" / "gguf_headers"


@unittest.skipUnless(HEADERS.exists(), "release headers not downloaded")
class TestBands(unittest.TestCase):
    def setUp(self):
        self.meta = json.loads((HEADERS / "meta-2.0.json").read_text())
        self.rows = {t["name"]: t["shape"][1] for t in self.meta["tensors"] if 44 <= t["type"] <= 49}

    def test_head_bands_match_release(self):
        sizes = bands.band_sizes(248320)
        for b, (n, block) in enumerate(sizes):
            self.assertEqual(n, self.rows[f"output.band{b:02d}.weight"])
            self.assertEqual(self.meta["kv"][f"trellis.desc.output.band{b:02d}"][:3], [1, block, 1])

    def test_embedding_bands_match_release(self):
        sizes = bands.embed_band_sizes(248320)
        self.assertEqual(sizes, [self.rows[f"token_embd.band{b:02d}.weight"] for b in range(16)])
        self.assertEqual(sum(bands.embed_band_sizes(248320 + 32)), 248320 + 32)
        self.assertTrue(all(n % 16 == 0 for n in bands.embed_band_sizes(248320 + 32)))


if __name__ == "__main__":
    unittest.main()
