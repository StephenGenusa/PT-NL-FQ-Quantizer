"""The calibration generator samples as stated: llama-server's defaults (top-k 40, min-p 0.05) must not truncate the
distribution behind the settings the scripts name."""
import io
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1] / "calibgen"


def server_args() -> dict[str, str]:
    text = (HERE / "serve_generator.sh").read_text().replace("\\\n", " ")
    line = next(l for l in text.splitlines() if l.lstrip().startswith("exec "))
    toks = shlex.split(line)
    return {t: toks[i + 1] for i, t in enumerate(toks[:-1]) if t.startswith("--")}


class TestGenerator(unittest.TestCase):
    def test_agent_sampling_is_the_adapter_training_sampling(self):
        # pi sends no sampling parameters: the server's own settings are the whole sampler
        a = server_args()
        self.assertEqual(float(a["--temp"]), 0.8)
        self.assertEqual(float(a["--top-p"]), 1.0)
        self.assertEqual(int(a["--top-k"]), 0)
        self.assertEqual(float(a["--min-p"]), 0.0)

    def test_general_replies_set_every_truncation(self):
        from nariq.encode.calibgen import gen_general
        sent = []

        def fake(req, timeout=None):
            sent.append(json.loads(req.data))
            return io.BytesIO(json.dumps({"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]}).encode())

        with tempfile.TemporaryDirectory() as d, mock.patch("urllib.request.urlopen", fake):
            gen_general.generate_one({"prompt": "hi", "source": "s"}, Path(d), "http://x", 16)
        self.assertEqual(sent[0]["min_p"], 0.0)
        self.assertEqual(sent[0]["top_k"], 20)


if __name__ == "__main__":
    unittest.main()
