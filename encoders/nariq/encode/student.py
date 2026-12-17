"""The coded (student) model: Qwen3.5 text layers whose linears decode trellis codes on the fly.

A CodedLinear computes y = P_out^T(post * H_r(W^ (H_c(pre * P_in x)))) with W^ = grid * s16, as the runtime does, so the
rotations act on activations only. s16, pre and post are trainable. The grid is decoded in forward and again in
backward (never stored). For width allocation, backward can also accumulate <dL/dW^, W^ - W^_k> against other widths'
codes (paper eq. 2): the side transforms are identical across widths, so this equals the score in the original basis.

The token embedding is a CodedEmbedding (its scales are tuned like every coded matrix's; its bands are scored for the
allocation at 2.0 bpw). Gradient passes go through Student.backward: layer inputs wait in host memory and one layer at
a time holds a graph, so the sequence length is not bounded by the number of layers.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from . import qwen35, trellis
from .linear import Side
from .model_io import Checkpoint
from .stream import text_config

PREFIX = qwen35.PREFIX


class _CodedMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, xr, s16, owner):
        W = owner.weight_hat(s16)
        ctx.save_for_backward(xr, s16)
        ctx.owner = owner
        return xr @ W.T

    @staticmethod
    def backward(ctx, gz):
        xr, s16 = ctx.saved_tensors
        o = ctx.owner
        G = trellis.decode(o.words, torch.ones_like(o.s16_init), o.bits)  # integer grid, bf16 exact
        W = G * s16.repeat_interleave(16).to(G.dtype)[None, :]
        gx = gz @ W
        g2 = gz.reshape(-1, gz.shape[-1]).float()
        x2 = xr.reshape(-1, xr.shape[-1]).float()
        gW = g2.T @ x2  # dL/dW^ [N, K]
        gs = None
        if ctx.needs_input_grad[1]:
            gs = (gW * G.float()).reshape(gW.shape[0], -1, 16).sum((0, 2))
        if o.alts:
            o.accumulate_scores(gW, W)
        if o.hout is not None and o.hout_active:  # output-side factor H_out = sum g g^T, rotated output basis
            if o.hout.is_cuda:
                o.hout.addmm_(g2.T, g2)
            elif o.hout_part is None:
                o.hout_part = g2.T @ g2
            else:
                o.hout_part.addmm_(g2.T, g2)
            o.hout_n += g2.shape[0]
        if o.g_stride:  # held-out output-gradient rows
            have = sum(t.shape[0] for t in o.g_rows)
            if have < o.g_max:
                o.g_rows.append(g2[:: o.g_stride][: o.g_max - have].to(torch.bfloat16).cpu())
        return gx, gs, None


def parse_side(name: str) -> tuple[str, int]:
    if name == "none":
        return "none", 0
    kind = "rhtp" if name.startswith("rhtp") else "rht"
    return kind, int(name[len(kind):])


class CodedLinear(nn.Module):
    """Trainable scales are multipliers on the encoder's values (m_* start at 1), so steps are relative."""

    def __init__(self, tensors: dict[str, torch.Tensor], rec: dict, prefix: str):
        super().__init__()
        rk, rb = parse_side(rec["rows"])
        ck, cb = parse_side(rec["cols"])
        self.bits = int(rec["bits"])
        self.register_buffer("words", tensors[prefix + ".trellis"].view(torch.int32).contiguous(), persistent=False)
        s16 = tensors[prefix + ".block_scale"].float()
        self.register_buffer("s16_init", s16.half(), persistent=False)
        self.register_buffer("s16_0", s16.clone(), persistent=False)
        self.register_buffer("pre_0", tensors[prefix + ".su"].float().clone(), persistent=False)
        self.register_buffer("post_0", (tensors[prefix + ".sv"] * tensors[prefix + ".row_scale"]).float().clone(),
                             persistent=False)
        self.m_s16 = nn.Parameter(torch.ones_like(self.s16_0))
        self.m_pre = nn.Parameter(torch.ones_like(self.pre_0))
        self.m_post = nn.Parameter(torch.ones_like(self.post_0))
        self.rows = Side(rk, rb, tensors.get(prefix + ".perm_rows"))
        self.cols = Side(ck, cb, tensors.get(prefix + ".perm_cols"))
        self.rec = rec
        self.alts: list[tuple[int, torch.Tensor, torch.Tensor]] = []  # (bits, words, s16) of other widths
        self.scores: dict[int, float] = {}
        self.hout: torch.Tensor | None = None
        self.hout_part: torch.Tensor | None = None
        self.hout_active = False
        self.hout_n = 0
        self.g_stride, self.g_max, self.g_rows = 0, 0, []

    def track_hout(self, host: bool = False):
        """Accumulate H_out on the GPU, or (`host`) in host memory: the GPU then holds only the part of the current
        backward call until flush_hout()."""
        N = self.post_0.numel()
        self.hout = torch.zeros((N, N), device="cpu" if host else self.words.device)
        self.hout_part, self.hout_n = None, 0

    def flush_hout(self):
        if self.hout_part is not None:
            self.hout.add_(self.hout_part.cpu())
            self.hout_part = None

    def release_hout(self):
        self.hout, self.hout_part, self.hout_n, self.g_stride, self.g_rows = None, None, 0, 0, []

    @property
    def s16(self):
        return self.s16_0 * self.m_s16

    @property
    def pre(self):
        return self.pre_0 * self.m_pre

    @property
    def post(self):
        return self.post_0 * self.m_post

    def weight_hat(self, s16: torch.Tensor) -> torch.Tensor:
        G = trellis.decode(self.words, torch.ones_like(self.s16_init), self.bits)
        return G * s16.repeat_interleave(16).to(G.dtype)[None, :]

    def accumulate_scores(self, gW: torch.Tensor, W: torch.Tensor):
        for k, words, s16 in self.alts:
            Wk = trellis.decode(words.to(gW.device, non_blocking=True), s16.to(gW.device), k)
            self.scores[k] = self.scores.get(k, 0.0) + float((gW * (W.float() - Wk.float())).sum())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dt = x.dtype
        xr = self.cols.forward(x.float(), self.pre).to(torch.bfloat16)
        z = _CodedMatmul.apply(xr, self.s16, self)
        return self.rows.inverse(z.float(), self.post).to(dt)

    def dense(self) -> torch.Tensor:
        """W [N, K] in the original basis (fp32), current scales."""
        with torch.no_grad():
            w = self.weight_hat(self.s16).float()
            w = self.cols.inverse(w, self.pre)
            return self.rows.inverse(w.T, self.post).T


class EmbedBand(nn.Module):
    """One coded embedding matrix (no row transform): the integer grid in host memory as int8, s16 / pre / post as
    trainable multipliers like CodedLinear."""

    def __init__(self, tensors: dict[str, torch.Tensor], rec: dict, prefix: str, device, chunk: int = 16384):
        super().__init__()
        if rec["rows"] != "none":
            raise ValueError("a coded embedding has no row transform")
        ck, cb = parse_side(rec["cols"])
        self.bits = int(rec["bits"])
        words = tensors[prefix + ".trellis"].view(torch.int32)
        n = 16 * words.shape[1]
        ones = torch.ones(words.shape[0], dtype=torch.float16, device=device)
        self.grid = torch.empty((n, 16 * words.shape[0]), dtype=torch.int8)  # host memory
        for a in range(0, n, chunk):  # row chunks: a whole-matrix decode of a 248320 x 5120 table takes 19 GiB
            w = words[:, a // 16:(a + chunk) // 16].to(device).contiguous()
            self.grid[a:a + chunk] = trellis.decode(w, ones, self.bits).to(torch.int8).cpu()
        self.register_buffer("s16_0", tensors[prefix + ".block_scale"].float().to(device), persistent=False)
        self.register_buffer("pre_0", tensors[prefix + ".su"].float().to(device), persistent=False)
        self.register_buffer("post_0", (tensors[prefix + ".sv"] * tensors[prefix + ".row_scale"]).float().to(device),
                             persistent=False)
        self.m_s16 = nn.Parameter(torch.ones_like(self.s16_0))
        self.m_pre = nn.Parameter(torch.ones_like(self.pre_0))
        self.m_post = nn.Parameter(torch.ones_like(self.post_0))
        perm = tensors.get(prefix + ".perm_cols")
        self.cols = Side(ck, cb, None if perm is None else perm.to(device))

    def rows(self, r: torch.Tensor) -> torch.Tensor:
        """Rows r (host indices) in the original basis, fp32 on the GPU: post * P_c^T(pre * H_c(grid * s16))."""
        dev = self.s16_0.device
        w = self.grid[r].to(dev).float() * (self.s16_0 * self.m_s16).repeat_interleave(16)
        w = self.cols.inverse(w, self.pre_0 * self.m_pre)
        return w * (self.post_0 * self.m_post)[r.to(dev)][:, None]


class CodedEmbedding(nn.Module):
    """Token embedding decoded from trellis codes: one matrix, or bands (`order`: banded position -> token)."""

    def __init__(self, parts: list[tuple[dict, dict, str]], order: torch.Tensor | None, device, chunk: int = 16384):
        super().__init__()
        self.bands = nn.ModuleList(EmbedBand(t, rec, prefix, device, chunk) for t, rec, prefix in parts)
        sizes = [b.grid.shape[0] for b in self.bands]
        self.starts = [sum(sizes[:b]) for b in range(len(sizes) + 1)]
        self.position = None  # token -> banded position (host)
        if order is not None:
            self.position = torch.empty(order.numel(), dtype=torch.long)
            self.position[order.long().cpu()] = torch.arange(order.numel())
        self.device = device
        self.alts: dict[int, list[tuple[int, EmbedBand]]] = {}  # band -> other widths (allocation scores)

    def _split(self, ids: torch.Tensor):
        pos = ids.cpu() if self.position is None else self.position[ids.cpu()]
        for b in range(len(self.bands)):
            sel = (pos >= self.starts[b]) & (pos < self.starts[b + 1])
            if sel.any():
                yield b, sel, pos[sel] - self.starts[b]

    def forward(self, ids: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
        out = torch.empty((ids.numel(), self.bands[0].grid.shape[1]), device=self.device, dtype=dtype)
        for b, sel, r in self._split(ids):
            out[sel.to(self.device)] = self.bands[b].rows(r).to(dtype)
        return out

    @torch.no_grad()
    def band_scores(self, ids: torch.Tensor, grad: torch.Tensor) -> dict[int, dict[int, float]]:
        """<G, W_c - W_k> of each band with alternatives: the sum over its tokens of g_t . (row_c - row_k)."""
        out = {}
        for b, sel, r in self._split(ids):
            if b not in self.alts:
                continue
            g = grad[sel.to(grad.device)].float()
            cur = self.bands[b].rows(r)
            out[b] = {k: float((g * (cur - alt.rows(r))).sum()) for k, alt in self.alts[b]}
        return out


class PlainEmbedding(nn.Module):
    """An uncoded (BF16) embedding table in host memory."""

    def __init__(self, table: torch.Tensor, device):
        super().__init__()
        self.table, self.device = table, device

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.table[ids.cpu()].to(self.device)


def load_module_codes(codes_dir: Path, module: str, k: int, device="cuda") -> tuple[dict, dict]:
    d = codes_dir / f"w{k}"
    return load_file(str(d / f"{module}.safetensors"), device=device), json.loads((d / f"{module}.json").read_text())


def mixer_block(layer, x: torch.Tensor, pe) -> torch.Tensor:
    """First half of a decoder layer (Qwen3_5DecoderLayer.forward): x + token mixer(norm(x)). Needs the whole sequence."""
    h = layer.input_layernorm(x)
    if layer.block_type == "linear_attention":
        h = layer.linear_attn(hidden_states=h, cache=None, attention_mask=None)
    else:
        h, _ = layer.self_attn(hidden_states=h, attention_mask=None, position_ids=None, cache=None,
                               position_embeddings=pe)
    return x + h


def mlp_block(layer, h: torch.Tensor) -> torch.Tensor:
    """Second half of a decoder layer: h + mlp(norm(h)). Position-wise, so it runs in position chunks."""
    return h + layer.mlp(layer.post_attention_layernorm(h))


def forward_layer(layer, x: torch.Tensor, pe, chunk: int = 4096) -> torch.Tensor:
    """One decoder layer, the MLP half in position chunks (its 17408-wide activations set the memory peak)."""
    h = mixer_block(layer, x, pe)
    return torch.cat([mlp_block(layer, h[:, a:a + chunk]) for a in range(0, h.shape[1], chunk)], dim=1)


def park_codes(layer: nn.Module):
    """Move the code words of a layer's coded linears to pinned host memory (layer streaming)."""
    for m in layer.modules():
        if isinstance(m, CodedLinear):
            if not hasattr(m, "_words_host"):
                m._words_host = m.words.cpu().pin_memory()
            m.words = m._words_host


def enter_codes(layer: nn.Module, device):
    for m in layer.modules():
        if isinstance(m, CodedLinear) and hasattr(m, "_words_host"):
            m.words = m._words_host.to(device, non_blocking=True)


def leave_codes(layer: nn.Module):
    for m in layer.modules():
        if isinstance(m, CodedLinear) and hasattr(m, "_words_host"):
            m.words = m._words_host


def backward_layers(layers, pe, x0: torch.Tensor, head, chunk: int = 4096, after_layer=None, enter=None, leave=None):
    """Backpropagate a loss on the last layer's output through `layers` without holding the graph of more than one
    layer: the layer inputs wait in host memory, each layer is recomputed for its backward, and the MLP half runs in
    position chunks. head(top) receives the output [1, T, hidden] as a leaf, calls backward on its loss and returns
    a value. Returns (that value, gradient at x0). Parameter gradients accumulate as with autograd. after_layer(layer)
    runs when a layer's backward is complete. enter(layer) / leave(layer) bracket every use of a layer (streaming its
    code words from host memory)."""
    enter = enter or (lambda layer: None)
    leave = leave or (lambda layer: None)
    xs, h = [], x0.detach()
    with torch.no_grad():
        for layer in layers:
            xs.append(h.cpu())
            enter(layer)
            h = forward_layer(layer, h, pe, chunk)
            leave(layer)
    top = h.requires_grad_()
    value = head(top)
    g = top.grad
    del top, h
    for layer in reversed(layers):
        x = xs.pop().to(g.device).requires_grad_()
        enter(layer)
        hm = mixer_block(layer, x, pe)
        gh = torch.empty_like(g)
        for a in range(0, g.shape[1], chunk):
            hc = hm[:, a:a + chunk].detach().requires_grad_()
            mlp_block(layer, hc).backward(g[:, a:a + chunk])
            gh[:, a:a + chunk] = hc.grad
        hm.backward(gh)
        g = x.grad
        if after_layer is not None:
            after_layer(layer)
        leave(layer)
    return value, g


def layer_state(ck, i: int, layer: nn.Module, skip: set[str], device) -> dict[str, torch.Tensor]:
    """The plain parameters of decoder layer i (everything but the coded modules in `skip`). Norm weights are fp32:
    they are tuned, and a BF16 parameter rounds an optimizer step of 2e-5 away."""
    sd = {}
    for name, _ in list(layer.named_parameters()):
        full = f"{PREFIX}layers.{i}.{name}"
        if full[: -len(".weight")] in skip:
            continue
        t = ck.get(full, dtype=None)
        sd[name] = (t.float() if name.endswith("norm.weight") else t).to(device)
    return sd


def pass_bytes(max_len: int) -> float:
    """GPU memory a gradient pass needs above the resident model for a max_len-token sequence, plus 1 GiB of margin.
    Measured on the streamed slice student (independent of depth): tuning, with every scale and norm taking
    gradients, 3.7 GiB + 0.55 GiB per 1000 tokens (24576 tokens fit a 24 GB card, 28672 do not); a score pass
    1.1 GiB + 0.39 GiB per 1000 tokens. The tuning figure is used."""
    return (4.7 + 0.553 * max_len / 1000) * 2 ** 30


class Student(nn.Module):
    """All decoder layers, coded linears at the widths of `assignment` {module: bits}. stream_layers: keep the code
    words in pinned host memory and copy each layer's to the GPU while it runs (None: only when the resident codes
    leave less free GPU memory than a gradient pass on max_len tokens needs)."""

    def __init__(self, ck: Checkpoint, codes_dir: Path, assignment: dict[str, int], device="cuda",
                 stream_layers: bool | None = None, max_len: int = 16384):
        super().__init__()
        self.cfg = text_config(ck)
        self.device = device
        self.rotary = mq.Qwen3_5TextRotaryEmbedding(self.cfg).to(device)
        self.layers = nn.ModuleList()
        self.coded: dict[str, CodedLinear] = {}
        for i in range(self.cfg.num_hidden_layers):
            with torch.device("meta"):
                layer = mq.Qwen3_5DecoderLayer(self.cfg, i)
            mods = {m for m in qwen35.layer_modules(i, self.cfg.layer_types[i]) if m in assignment}
            sd = layer_state(ck, i, layer, mods, device)
            for module in mods:
                leaf = qwen35.leaf_of(module)
                t, rec = load_module_codes(Path(codes_dir), module, assignment[module], device)
                cl = CodedLinear(t, rec, module)
                parent = layer.get_submodule(leaf.split(".")[0])
                setattr(parent, leaf.split(".")[1], cl)
                self.coded[module] = cl
            layer.load_state_dict(sd, assign=True, strict=False)
            self.layers.append(layer)
        self.norm_weight = nn.Parameter(ck.get(PREFIX + "norm.weight", torch.float32, device))
        self.eps = self.cfg.rms_norm_eps
        codes_dir = Path(codes_dir)
        self.embed = self._embedding(ck, codes_dir, assignment, device)
        self.embed_grad: torch.Tensor | None = None  # gradient at the embedding output of the last backward()
        self.mlp_chunk = 4096
        self.head_bands = nn.ModuleList()
        if any(m.startswith("lm_head.band") for m in assignment):
            meta = json.loads((codes_dir.parent / "lm_head_bands.json").read_text())
            for b, band in enumerate(meta["bands"]):
                name = f"lm_head.{band['key']}"
                t, rec = load_module_codes(codes_dir, name, assignment[name], device)
                self.head_bands.append(CodedLinear(t, rec, name))
                self.coded[name] = self.head_bands[-1]
            order = torch.as_tensor(meta["vocab_order"])
            gather = torch.empty_like(order)
            gather[order] = torch.arange(order.numel())
            self.register_buffer("vocab_gather", gather.to(device), persistent=False)  # vocab id -> banded column
            self.lm_head = None
        else:
            self.lm_head = ck.get("lm_head.weight", torch.bfloat16, device)
        if stream_layers is None:
            stream_layers = torch.cuda.mem_get_info()[0] < pass_bytes(max_len) + 2.6 * 2 ** 30  # + the teacher lm_head
        self.stream = bool(stream_layers)
        if self.stream:
            for layer in self.layers:
                park_codes(layer)
            torch.cuda.empty_cache()

    def _enter(self, layer):
        if self.stream:
            enter_codes(layer, self.device)

    def _leave(self, layer):
        if self.stream:
            leave_codes(layer)

    @staticmethod
    def _embedding(ck, codes_dir: Path, assignment, device) -> nn.Module:
        if "embed_tokens" in assignment:
            t, rec = load_module_codes(codes_dir, "embed_tokens", assignment["embed_tokens"], "cpu")
            return CodedEmbedding([(t, rec, "embed_tokens")], None, device)
        if any(m.startswith("embed_tokens.band") for m in assignment):
            meta = json.loads((codes_dir.parent / "embed_bands.json").read_text())
            parts = []
            for band in meta["bands"]:
                name = f"embed_tokens.{band['key']}"
                t, rec = load_module_codes(codes_dir, name, assignment[name], "cpu")
                parts.append((t, rec, name))
            return CodedEmbedding(parts, torch.as_tensor(meta["vocab_order"]), device)
        return PlainEmbedding(ck.get(PREFIX + "embed_tokens.weight", torch.bfloat16), device)

    def norm_parameters(self):
        return [p for n, p in self.named_parameters() if n.endswith("norm.weight") or n == "norm_weight"]

    def scale_parameters(self):
        bands = list(self.coded.values()) + list(getattr(self.embed, "bands", []))
        return [p for c in bands for p in (c.m_s16, c.m_pre, c.m_post)]

    def _positions(self, x: torch.Tensor):
        n = x.shape[1]
        return self.rotary(x, torch.arange(n, device=self.device).view(1, 1, -1).expand(3, 1, n))

    def final_norm(self, x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * (1.0 + self.norm_weight)).to(torch.bfloat16)  # Qwen3.5 RMSNorm scales by (1 + w)

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        """Final hidden states [T, hidden] (after the last norm), no gradients."""
        x = self.embed(ids).unsqueeze(0)
        pe = self._positions(x)
        for layer in self.layers:
            self._enter(layer)
            x = forward_layer(layer, x, pe, self.mlp_chunk)
            self._leave(layer)
        return self.final_norm(x[0])

    def backward(self, ids: torch.Tensor, head):
        """Backpropagate a loss on the final hidden states into every tunable parameter. head(h) receives them
        [T, hidden] with a graph, calls backward on its loss and returns a value, which this returns. The gradient at
        the embedding output stays in `embed_grad` (embedding band scores)."""
        def flush(module):
            for m in module.modules():
                if isinstance(m, CodedLinear):
                    m.flush_hout()

        def top_head(top):
            value = head(self.final_norm(top[0]))
            flush(self.head_bands)
            return value

        x0 = self.embed(ids).unsqueeze(0)
        value, g = backward_layers(self.layers, self._positions(x0), x0, top_head, self.mlp_chunk, flush,
                                   self._enter, self._leave)
        self.embed_grad = g[0]
        if x0.requires_grad:
            x0.backward(g)
        return value

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        if self.lm_head is not None:
            return (h @ self.lm_head.T).float()
        banded = torch.cat([b(h) for b in self.head_bands], dim=-1).float()
        return banded[:, self.vocab_gather]


def full_kl(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Per-position KL(teacher || student) over the whole vocabulary (paper eq. 1)."""
    lt = torch.log_softmax(teacher_logits.float(), -1)
    lq = torch.log_softmax(student_logits.float(), -1)
    return (lt.exp() * (lt - lq)).sum(-1)


class Teacher:
    """BF16 teacher at the target positions: final hidden states (read lazily) and the BF16 lm_head, so the full
    teacher distribution is exact."""

    def __init__(self, path: Path, calib, ck: Checkpoint, device="cuda"):
        from safetensors import safe_open
        self.f = safe_open(str(path), "pt")
        pos = self.f.get_tensor("positions").long()
        self.vocab_p = self.f.get_tensor("vocab_p")
        self._head, self._ck = None, ck  # read on first use: the sampled-label pass does not need it (2.5 GB)
        self.calib = calib
        self.device = device
        starts = torch.as_tensor(calib.offsets[:-1])
        seq = torch.searchsorted(starts, pos, right=True) - 1
        self.rows = {}
        bounds = torch.searchsorted(seq, torch.arange(len(calib) + 1))
        for s in range(len(calib)):
            a, b = int(bounds[s]), int(bounds[s + 1])
            if b > a:
                self.rows[s] = (a, b, pos[a:b] - starts[s])  # rows [a, b) of the arrays, local positions

    def get(self, s: int):
        a, b, local = self.rows[s]
        h = self.f.get_slice("hidden")[a:b].to(self.device)
        return local.to(self.device), h

    @property
    def head(self) -> torch.Tensor:
        if self._head is None:
            self._head = self._ck.get("lm_head.weight", torch.bfloat16, self.device)
        return self._head

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return (h @ self.head.T).float()


def sequence_kl(model: Student, teacher: Teacher, s: int, chunk: int = 512) -> tuple[torch.Tensor, int]:
    """Sum of KL over the target positions of sequence s and their count (no grad)."""
    ids, _ = teacher.calib.seq(s)
    local, th = teacher.get(s)
    h = model.hidden(torch.as_tensor(ids, dtype=torch.long))
    hs = h[local]
    total = 0.0
    for a in range(0, hs.shape[0], chunk):
        total = total + full_kl(model.logits(hs[a:a + chunk]), teacher.logits(th[a:a + chunk])).sum()
    return total, int(hs.shape[0])
