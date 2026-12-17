"""Read HF safetensors checkpoints tensor by tensor, with an optional PEFT LoRA merged at read time."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open


class Checkpoint:
    def __init__(self, model_dir: str | Path, lora_dir: str | Path | None = None):
        self.dir = Path(model_dir)
        index = self.dir / "model.safetensors.index.json"
        if index.exists():
            self.weight_map = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.dir / "model.safetensors", "pt") as f:
                self.weight_map = {k: "model.safetensors" for k in f.keys()}
        self.config = json.loads((self.dir / "config.json").read_text())
        self._handles = {}
        self.lora = {}
        self.lora_scale = 0.0
        if lora_dir is not None:
            lora_dir = Path(lora_dir)
            cfg = json.loads((lora_dir / "adapter_config.json").read_text())
            if cfg.get("use_rslora") or cfg.get("use_dora") or cfg.get("peft_type") != "LORA":
                raise ValueError("only plain LoRA adapters are supported")
            # settings that change W + alpha/r B A; the merge does not implement them
            for key in ("rank_pattern", "alpha_pattern", "fan_in_fan_out", "lora_bias", "modules_to_save"):
                if cfg.get(key):
                    raise ValueError(f"LoRA adapter setting {key} = {cfg[key]!r} is not supported")
            self.lora_scale = cfg["lora_alpha"] / cfg["r"]
            with safe_open(lora_dir / "adapter_model.safetensors", "pt") as f:
                for k in f.keys():
                    base = k.removeprefix("base_model.model.")
                    module, part, _ = base.rsplit(".", 2)  # <module>.lora_A.weight
                    self.lora.setdefault(module + ".weight", {})[part] = f.get_tensor(k)
            missing = [k for k in self.lora if k not in self.weight_map]
            if missing:
                raise ValueError(f"LoRA targets missing from the base model: {missing[:4]}")

    def keys(self):
        return self.weight_map.keys()

    def _file(self, name):
        fn = self.weight_map[name]
        if fn not in self._handles:
            self._handles[fn] = safe_open(self.dir / fn, "pt")
        return self._handles[fn]

    def get(self, name: str, dtype=torch.float32, device="cpu") -> torch.Tensor:
        """The tensor with the LoRA merged (W + alpha/r B A) in fp32, cast to dtype (None: the stored dtype)."""
        if name == "lm_head.weight" and name not in self.weight_map and self.text_config().get("tie_word_embeddings"):
            for cand in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
                if cand in self.weight_map:
                    name = cand
                    break
        t = self._file(name).get_tensor(name)
        lo = self.lora.get(name)
        dtype = dtype or t.dtype
        if lo is None:
            return t.to(device=device, dtype=dtype)
        w = t.to(device=device, dtype=torch.float32)
        w += self.lora_scale * (lo["lora_B"].to(device, torch.float32) @ lo["lora_A"].to(device, torch.float32))
        return w.to(dtype)

    def text_config(self) -> dict:
        return self.config.get("text_config", self.config)
