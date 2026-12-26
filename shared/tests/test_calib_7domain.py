"""Unit tests for shared/calib_7domain.py against FITQ 2.0 v5 7-domain corpora."""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from shared import calib_7domain as c7


class _SimpleChatMLTokenizer:
    """Minimal deterministic tokenizer supporting ChatML markers for offline tests."""

    pad_token_id = 0
    eos_token_id = 1
    chat_template = "chatml"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<eos>": 1,
            "<|im_start|>": 2,
            "<|im_end|>": 3,
            "assistant": 4,
            "user": 5,
            "system": 6,
            "tool": 7,
            "\n": 8,
        }

    def apply_chat_template(
        self,
        messages: list[dict],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
        tools=None,
    ) -> str:
        assert not tokenize
        parts = []
        for m in messages:
            parts.append(f"<|im_start|>{m['role']}\n{m.get('content', '')}<|im_end|>\n")
        return "".join(parts)

    def _tok_id(self, piece: str) -> int:
        if piece not in self._vocab:
            self._vocab[piece] = len(self._vocab)
        return self._vocab[piece]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        # Split cleanly around ChatML markers and newlines, then whitespace
        markers = ("<|im_start|>", "<|im_end|>", "\n")
        tokens: list[int] = []
        i = 0
        n = len(text)
        buf: list[str] = []

        def flush() -> None:
            if not buf:
                return
            for word in "".join(buf).split():
                tokens.append(self._tok_id(word))
            buf.clear()

        while i < n:
            matched = False
            for mk in markers:
                if text.startswith(mk, i):
                    flush()
                    tokens.append(self._tok_id(mk))
                    i += len(mk)
                    matched = True
                    break
            if not matched:
                buf.append(text[i])
                i += 1
        flush()
        return tokens


class TestCalib7DomainV5(unittest.TestCase):
    EXPECTED_V5_DOMAINS = {
        "agentic",
        "chat",
        "code",
        "multilingual",
        "raw_anchor",
        "stem",
        "structured",
    }

    def test_v5_calib_and_eval_cover_all_7_domains_deterministically(self) -> None:
        self.assertTrue(c7.DEFAULT_CALIB_GZ.is_file(), f"missing {c7.DEFAULT_CALIB_GZ}")
        self.assertTrue(c7.DEFAULT_EVAL_GZ.is_file(), f"missing {c7.DEFAULT_EVAL_GZ}")

        tok = _SimpleChatMLTokenizer()
        p1 = c7.build_dataset(c7.DEFAULT_CALIB_GZ, tok, n_seqs=28, seq_len=256, seed=42, split="calib")
        p2 = c7.build_dataset(c7.DEFAULT_CALIB_GZ, tok, n_seqs=28, seq_len=256, seed=42, split="calib")

        self.assertEqual(p1["input_ids"].shape, (28, 256))
        self.assertTrue(torch.equal(p1["input_ids"], p2["input_ids"]))
        self.assertTrue(torch.equal(p1["valid_mask"], p2["valid_mask"]))
        self.assertTrue(torch.equal(p1["kl_mask"], p2["kl_mask"]))

        self.assertEqual(set(p1["domains"]), self.EXPECTED_V5_DOMAINS)
        self.assertEqual(set(c7.CALIB_DOMAIN_WEIGHTS.keys()), self.EXPECTED_V5_DOMAINS)
        self.assertAlmostEqual(sum(c7.CALIB_DOMAIN_WEIGHTS.values()), 1.0, places=9)

        # No kl_mask outside valid_mask; position 0 never masked in; every row has >0 active tokens
        self.assertFalse(bool(((~p1["valid_mask"]) & p1["kl_mask"]).any()))
        self.assertTrue(bool((p1["kl_mask"].sum(dim=1) > 0).all()))
        self.assertTrue(bool((p1["kl_mask"][:, 0] == False).all()))

        # Raw anchor rows are plain text so all valid positions > 0 are in kl_mask
        raw_idxs = [i for i, d in enumerate(p1["domains"]) if d == "raw_anchor"]
        self.assertGreater(len(raw_idxs), 0)
        for idx in raw_idxs:
            v = p1["valid_mask"][idx]
            k = p1["kl_mask"][idx]
            expected = v.clone()
            expected[0] = False
            self.assertTrue(torch.equal(k, expected))

        # Eval split also covers all 7 v5 domains
        pe = c7.build_dataset(c7.DEFAULT_EVAL_GZ, tok, n_seqs=14, seq_len=256, seed=7, split="eval")
        self.assertEqual(pe["input_ids"].shape, (14, 256))
        self.assertEqual(set(pe["domains"]), self.EXPECTED_V5_DOMAINS)

    def test_save_nariq_npz_roundtrip(self) -> None:
        tok = _SimpleChatMLTokenizer()
        payload = c7.build_dataset(c7.DEFAULT_CALIB_GZ, tok, n_seqs=14, seq_len=128, seed=11, split="calib")
        with tempfile.TemporaryDirectory() as td:
            out_npz = Path(td) / "calib.npz"
            c7.save_nariq_npz(payload, out_npz)
            data = np.load(out_npz)
            self.assertEqual(len(data["offsets"]), 15)
            self.assertEqual(int(data["offsets"][0]), 0)
            self.assertEqual(int(data["offsets"][-1]), len(data["ids"]))
            self.assertEqual(len(data["mask"]), len(data["ids"]))
            self.assertEqual(len(data["sources"]), 14)
            self.assertEqual(len(data["groups"]), 14)
            # Both AGENT (0) and GENERAL (1) must be present
            self.assertEqual(set(data["sources"].tolist()), {0, 1})

    def test_legacy_long_context_jsonl_still_accepted(self) -> None:
        """Backward-compatibility: synthetic legacy JSONL using 'long_context' maps cleanly."""
        tok = _SimpleChatMLTokenizer()
        records = []
        legacy_doms = ("agentic", "chat", "code", "multilingual", "long_context", "stem", "structured")
        for idx, dom in enumerate(legacy_doms):
            body = " ".join(f"tok{j}" for j in range(90))
            records.append(
                {
                    "id": f"rec_{idx}",
                    "category": dom,
                    "sub_domain": dom,
                    "messages": [
                        {"role": "user", "content": "please answer carefully"},
                        {"role": "assistant", "content": body},
                    ],
                }
            )
        with tempfile.TemporaryDirectory() as td:
            gz = Path(td) / "legacy.jsonl.gz"
            with gzip.open(gz, "wt", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
            payload = c7.build_dataset(gz, tok, n_seqs=7, seq_len=128, seed=1, split="calib")
            self.assertEqual(payload["input_ids"].shape, (7, 128))
            self.assertEqual(set(payload["domains"]), self.EXPECTED_V5_DOMAINS)


if __name__ == "__main__":
    unittest.main()
