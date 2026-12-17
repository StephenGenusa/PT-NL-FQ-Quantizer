"""Layer-by-layer execution of the Qwen3.5 text model: one decoder layer on the GPU at a time, the hidden states of the
whole calibration set in host memory. Used for input Hessians, sequential encoding and teacher outputs."""
from __future__ import annotations

import torch
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

from .calib import Calib
from .model_io import Checkpoint
from .qwen35 import PREFIX


def text_config(ck: Checkpoint) -> Qwen3_5TextConfig:
    cfg = Qwen3_5TextConfig(**ck.text_config())
    cfg._attn_implementation = "sdpa"
    return cfg


class Model:
    def __init__(self, ck: Checkpoint, device="cuda"):
        self.ck = ck
        self.cfg = text_config(ck)
        self.device = device
        self.rotary = mq.Qwen3_5TextRotaryEmbedding(self.cfg).to(device)

    def layer(self, i: int, overrides: dict[str, torch.Tensor] | None = None) -> mq.Qwen3_5DecoderLayer:
        """Decoder layer i in BF16 (LoRA merged); overrides maps a parameter name inside the layer to a tensor."""
        with torch.device("meta"):
            layer = mq.Qwen3_5DecoderLayer(self.cfg, i)
        sd = {}
        for name, p in layer.named_parameters():
            full = f"{PREFIX}layers.{i}.{name}"
            if overrides and name in overrides:
                sd[name] = overrides[name].to(self.device, p.dtype if p.dtype != torch.float32 else torch.bfloat16)
            else:
                # A_log, dt_bias and norms stay in their stored dtype; the LoRA merge runs on the GPU
                sd[name] = self.ck.get(full, dtype=None, device=self.device)
        layer.load_state_dict(sd, assign=True)
        return layer.eval()

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_embed"):
            self._embed = self.ck.get(PREFIX + "embed_tokens.weight", torch.bfloat16)  # host memory
        return self._embed[ids.cpu()]

    @property
    def norm_weight(self) -> torch.Tensor:
        if not hasattr(self, "_norm"):
            self._norm = self.ck.get(PREFIX + "norm.weight", torch.float32, self.device)
        return self._norm

    @property
    def lm_head(self) -> torch.Tensor:
        """BF16 output layer on the GPU (2.5 GB at 27B)."""
        if not hasattr(self, "_head"):
            self._head = self.ck.get("lm_head.weight", torch.bfloat16, self.device)
        return self._head

    def position_embeddings(self, n: int, x: torch.Tensor):
        pos = torch.arange(n, device=self.device).view(1, 1, -1).expand(3, 1, n)
        return self.rotary(x, pos)

    def run_layer(self, layer, x: torch.Tensor) -> torch.Tensor:
        """x [T, hidden] bf16 on the GPU, one sequence."""
        h = x.unsqueeze(0)
        with torch.no_grad():
            out = layer(h, position_embeddings=self.position_embeddings(h.shape[1], h))
        return out[0]


class Hidden:
    """Hidden states of the whole calibration set, [n_tokens, hidden] bf16 in pinned host memory."""

    def __init__(self, calib: Calib, hidden: int):
        self.calib = calib
        self.data = torch.empty((calib.n_tokens, hidden), dtype=torch.bfloat16, pin_memory=True)

    def get(self, i: int, device="cuda") -> torch.Tensor:
        a, b = self.calib.offsets[i], self.calib.offsets[i + 1]
        return self.data[a:b].to(device, non_blocking=True)

    def put(self, i: int, x: torch.Tensor):
        a, b = self.calib.offsets[i], self.calib.offsets[i + 1]
        self.data[a:b].copy_(x)


# linears that read the same input share one Hessian
GROUPS = {
    "linear_attn.in_proj_qkv": "linear_attn.in", "linear_attn.in_proj_z": "linear_attn.in",
    "linear_attn.in_proj_a": "linear_attn.in", "linear_attn.in_proj_b": "linear_attn.in",
    "linear_attn.out_proj": "linear_attn.out_proj",
    "self_attn.q_proj": "self_attn.in", "self_attn.k_proj": "self_attn.in", "self_attn.v_proj": "self_attn.in",
    "self_attn.o_proj": "self_attn.o_proj",
    "mlp.gate_proj": "mlp.in", "mlp.up_proj": "mlp.in", "mlp.down_proj": "mlp.down_proj",
}


class HessianHooks:
    """Accumulates H = sum x x^T / n for the input of each linear group of a layer while `active`; while `sampling`
    it instead keeps every `stride`-th input row (held-out statistics for the two-sided test), up to `max_rows`."""

    def __init__(self, layer: nn.Module, stride: int = 1, max_rows: int = 0):
        self.H: dict[str, torch.Tensor] = {}
        self.n: dict[str, int] = {}
        self.samples: dict[str, list[torch.Tensor]] = {}
        self.active, self.sampling = True, False
        self.stride, self.max_rows = stride, max_rows
        self.handles = []
        seen = set()
        for name, mod in layer.named_modules():
            g = GROUPS.get(name)
            if g is None or g in seen:
                continue
            seen.add(g)
            self.handles.append(mod.register_forward_pre_hook(self._hook(g)))

    def _hook(self, g):
        def fn(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1])
            if self.sampling and self.max_rows:
                have = sum(t.shape[0] for t in self.samples.get(g, []))
                if have < self.max_rows:
                    self.samples.setdefault(g, []).append(x[:: self.stride][: self.max_rows - have].to(torch.bfloat16).cpu())
            if not self.active:
                return
            x = x.float()
            if g not in self.H:
                self.H[g] = torch.zeros((x.shape[1], x.shape[1]), device=x.device)
                self.n[g] = 0
            self.H[g].addmm_(x.T, x)
            self.n[g] += x.shape[0]
        return fn

    def result(self) -> dict[str, torch.Tensor]:
        for h in self.handles:
            h.remove()
        return {g: self.H[g] / self.n[g] for g in self.H}

    def held_out(self) -> dict[str, torch.Tensor]:
        return {g: torch.cat(v) for g, v in self.samples.items() if v}
