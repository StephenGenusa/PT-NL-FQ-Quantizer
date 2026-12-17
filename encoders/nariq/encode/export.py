"""Write a `native_trellis` checkpoint for conversion/trellis.py (see its docstring and nariq/FORMAT.md)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from .linear import Coded

PREFIXES = ("model.language_model.", "language_model.model.", "language_model.", "model.")
SIDE_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "vocab.json",
              "merges.txt", "special_tokens_map.json", "preprocessor_config.json", "video_preprocessor_config.json")


def record_key(module: str) -> str:
    for p in PREFIXES:
        if module.startswith(p):
            return module[len(p):]
    return module


def coded_tensors(prefix: str, c: Coded) -> dict[str, torch.Tensor]:
    """The export's tensors of a coded module (`<prefix>.trellis`, ...)."""
    t = {
        prefix + ".trellis": c.words.cpu().contiguous().view(torch.int16),
        prefix + ".block_scale": c.s16.cpu().half().contiguous(),
        prefix + ".su": c.su.cpu().float().contiguous(),
        prefix + ".sv": c.sv.cpu().float().contiguous(),
        prefix + ".row_scale": c.row_scale.cpu().float().contiguous(),
    }
    if c.rows.perm is not None:
        t[prefix + ".perm_rows"] = c.rows.perm.cpu().long().contiguous()
    if c.cols.perm is not None:
        t[prefix + ".perm_cols"] = c.cols.perm.cpu().long().contiguous()
    return t


def coded_record(c: Coded) -> dict:
    return {"bits": c.bits, "rows": c.rows.name if c.rows.perm is None else f"rhtp{c.rows.block}",
            "cols": c.cols.name if c.cols.perm is None else f"rhtp{c.cols.block}"}


class Exporter:
    def __init__(self, out_dir: str | Path, config: dict, src_dir: str | Path, shard_bytes: int = 2 << 30):
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=False)
        self.config = json.loads(json.dumps(config))
        self.src_dir = Path(src_dir)
        self.records: dict = {}
        self.bands: dict = {}
        self.pending: dict[str, torch.Tensor] = {}
        self.pending_bytes = 0
        self.shard_bytes = shard_bytes
        self.weight_map: dict[str, str] = {}
        self.n_shards = 0

    def _add(self, tensors: dict[str, torch.Tensor]):
        for name, t in tensors.items():
            if name in self.weight_map or name in self.pending:
                raise ValueError(f"duplicate tensor {name}")
            self.pending[name] = t
            self.pending_bytes += t.numel() * t.element_size()
        if self.pending_bytes >= self.shard_bytes:
            self._flush()

    def _flush(self):
        if not self.pending:
            return
        self.n_shards += 1
        fn = f"model-{self.n_shards:05d}.safetensors"
        save_file(self.pending, str(self.out / fn), metadata={"format": "pt"})
        for name in self.pending:
            self.weight_map[name] = fn
        self.pending, self.pending_bytes = {}, 0

    def add_plain(self, name: str, t: torch.Tensor):
        self._add({name: t.contiguous()})

    def add_coded(self, module: str, c: Coded):
        self.records[record_key(module)] = coded_record(c)
        self._add(coded_tensors(module, c))

    def add_banded(self, head: str, bands: list[tuple[int, Coded]], vocab_order: torch.Tensor, prefix: str = ""):
        """head: `lm_head` or `embed_tokens`; bands in band order, each (rows, coded); vocab_order[i] is the vocabulary
        row at banded position i."""
        name = "lm_head" if head == "lm_head" else prefix + "embed_tokens"
        recs = []
        for b, (n, c) in enumerate(bands):
            recs.append({"key": f"band{b:02d}", "n": n, "record": coded_record(c)})
            t = coded_tensors(f"{name}.band{b:02d}", c)
            self._add({k.replace(f".band{b:02d}.", f".band{b:02d}_"): v for k, v in t.items()})
        self._add({f"{name}.vocab_order": vocab_order.cpu().long().contiguous()})
        self.bands["lm_head" if head == "lm_head" else "embed_bands"] = {"vocab": int(vocab_order.numel()),
                                                                          "bands": recs}

    def finish(self, extra_quant: dict | None = None):
        self._flush()
        (self.out / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": self.weight_map}, indent=1))
        quant = {"quant_method": "native_trellis", "modules": self.records, **self.bands, **(extra_quant or {})}
        self.config["quantization_config"] = quant
        (self.out / "config.json").write_text(json.dumps(self.config, indent=2))
        for f in SIDE_FILES:
            if (self.src_dir / f).exists():
                shutil.copy(self.src_dir / f, self.out / f)
