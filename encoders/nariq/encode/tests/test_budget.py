"""The cost model reproduces the tensor bytes of the released Qwen3.8-27B NariQ files (headers fetched by
research/scripts/gguf_header.py into research/downloads/gguf_headers/)."""
import json
import unittest
from pathlib import Path

from nariq.encode import budget

ROOT = Path(__file__).resolve().parents[3]
HEADERS = ROOT / "research" / "downloads" / "gguf_headers"
SIZES = {"2.0": 6753954304, "2.5": 8443119712, "3.0": 10123626592}
TEXT_PARAMS = 26895998464
# GGUF tensor name -> HF leaf (for the gather rules)
LEAF = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
        "attn_output": "self_attn.o_proj", "attn_qkv": "linear_attn.in_proj_qkv", "attn_gate": "linear_attn.in_proj_z",
        "ssm_alpha": "linear_attn.in_proj_a", "ssm_beta": "linear_attn.in_proj_b", "ssm_out": "linear_attn.out_proj",
        "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
BITS = {0: 32, 1: 16, 26: 32, 30: 16}


@unittest.skipUnless(HEADERS.exists(), "release headers not downloaded")
class TestBudget(unittest.TestCase):
    def test_matches_release(self):
        for b, size in SIZES.items():
            meta = json.loads((HEADERS / f"meta-{b}.json").read_text())
            dims, asg, plain, gathers = {}, {}, 0, 0
            for t in meta["tensors"]:
                n = t["name"]
                if 44 <= t["type"] <= 49:
                    K, N = t["shape"]
                    if n.startswith("blk."):
                        _, i, leaf, _ = n.split(".")
                        m = f"model.language_model.layers.{i}.{LEAF[leaf]}"
                    else:
                        m = n.replace("output.", "lm_head.").replace("token_embd.", "embed_tokens.")[: -len(".weight")]
                        m = m if m != "embed_tokens" else "embed_tokens"
                    dims[m], asg[m] = (K, N), t["type"] - 43
                elif n.endswith("vocab_gather"):
                    gathers += 1
                elif "trellis_" not in n:
                    plain += 1
                    shape = t["shape"]
                    count = 1
                    for d in shape:
                        count *= d
                    plain_params = plain_params + count if plain > 1 else count
            predicted = budget.file_bits(dims, asg, plain_params, gathers, 248320)
            align = 32
            actual = (size - ((meta["header_end"] + align - 1) // align * align)) * 8
            print(f"{b} bpw: predicted {predicted / TEXT_PARAMS:.5f} bpw, actual tensor data {actual / TEXT_PARAMS:.5f}")
            self.assertLess(abs(predicted - actual) / actual, 1e-4)
            paper = budget.paper_bits(dims, asg, plain_params)
            slack = (float(b) * TEXT_PARAMS - paper) / TEXT_PARAMS
            print(f"{b} bpw: budget convention uses {paper / TEXT_PARAMS:.5f} bpw, slack {slack:+.5f}")
            self.assertGreaterEqual(slack, 0.0)
            self.assertLess(slack, 0.0035)


if __name__ == "__main__":
    unittest.main()
