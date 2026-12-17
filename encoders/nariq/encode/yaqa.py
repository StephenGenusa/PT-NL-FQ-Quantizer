"""YAQA Sketch A Kronecker factors on the BF16 model (YAQA section 3.2.1 and its hessian_llama/custom_linear_A.py;
NariQ l.70-71: "input- and output-side statistics ... as in YAQA", l.86: the Hessian at BF16).

For every coded module (layer linears and lm_head bands) the per-token Hessian E[x x^T kron g g^T] of the masked loss
is approximated by H_out kron H_in through power iteration: iteration 0 is the LDLQ Hessian H_in = E[x x^T]
(sequential.py); odd iterations set H_out = E[g g^T (x^T H_in x)] / ||H_in||_F^2, even iterations set
H_in = E[x x^T (g^T H_out g)] / ||H_out||_F^2. x is the module input, g the output gradient of sum -log p(y) with y
sampled from the BF16 model's own distribution (the real Fisher) at the model-written target positions (NariQ eq. 1),
the same labels in every iteration (YAQA seeds them per batch).

The BF16 model does not fit a 24 GB GPU, so a pass runs one layer at a time over a batch of sessions: forward, keeping
every layer's inputs (host memory, or a file on disk when they do not fit), then backward from the top, recomputing
each layer and accumulating the factors of its modules as soon as its backward is done. Batches are as large as the
activation budget allows; layers stay on the GPU while the cache budget allows (a larger card loads each layer once).
Results do not depend on either budget.

  python -m nariq.encode.yaqa --model M --lora L --calib C --work W

Writes W/yaqa/{hin,hout}/<module>.safetensors (block-lower-triangular fp32 sums and their row counts; each iteration
accumulates into <module>.part.safetensors and swaps them in when it finishes, so a restart keeps the earlier factors),
W/yaqa/heldout_g/<module>.safetensors (paired input and output-gradient rows {"X", "G"} of development sessions for the
two-sided test; lm_head bands sampled over target positions) and W/yaqa/state.json. Iterations stop once the factor
just updated agrees with its previous version (cosine >= --tol on every probe module), after at least --min-iters and
at most --max-iters; the first iteration also reports how well two halves of the data agree.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from . import qwen35
from .stream import GROUPS
from .student import mixer_block, mlp_block

import contextlib
import os
from collections import defaultdict

PROFILE = defaultdict(float)  # seconds per section when YAQA_PROFILE is set


@contextlib.contextmanager
def section(name: str):
    if not os.environ.get("YAQA_PROFILE"):
        yield
        return
    torch.cuda.synchronize()
    t0 = time.time()
    yield
    torch.cuda.synchronize()
    PROFILE[name] += time.time() - t0


LABEL_CHUNK = 256  # target rows per sampling call: labels do not depend on how a pass chunks its work


def accumulate(acc: torch.Tensor, a: torch.Tensor, b: torch.Tensor, F: torch.Tensor):
    """acc += a^T diag(w) a with w_t = b_t^T F b_t / ||F||_F^2 (one Sketch A update; a, b rows of the two sides)."""
    a, b, F = a.to(acc.dtype), b.to(acc.dtype), F.to(acc.dtype)
    w = ((b @ F) * b).sum(1) / F.pow(2).sum()
    acc.addmm_((a * w[:, None]).T, a)


def pack_symmetric(A: torch.Tensor, block: int = 1024) -> torch.Tensor:
    """The block-lower triangle of a symmetric matrix, row block after row block (about half the storage)."""
    n = A.shape[0]
    return torch.cat([A[a:min(a + block, n), :min(a + block, n)].reshape(-1) for a in range(0, n, block)])


def unpack_symmetric(p: torch.Tensor, n: int, block: int = 1024, device=None) -> torch.Tensor:
    out = torch.empty((n, n), dtype=p.dtype, device=device or p.device)
    o = 0
    for a in range(0, n, block):
        b = min(a + block, n)
        blk = p[o:o + (b - a) * b].view(b - a, b).to(out.device)
        out[a:b, :b] = blk
        out[:a, a:b] = blk[:, :a].T
        o += (b - a) * b
    return out


def sample_labels(logits: torch.Tensor, seed: int, seq: int, start: int = 0) -> torch.Tensor:
    """Labels y ~ softmax(logits) for target rows start.. of a sequence, one generator per LABEL_CHUNK rows
    (start must be a multiple of LABEL_CHUNK)."""
    assert start % LABEL_CHUNK == 0
    out = []
    for a in range(0, logits.shape[0], LABEL_CHUNK):
        gen = torch.Generator(device=logits.device).manual_seed(seed * 1_000_003 + seq * 4099 + (start + a) // LABEL_CHUNK)
        p = torch.softmax(logits[a:a + LABEL_CHUNK].float(), -1)
        out.append(torch.multinomial(p, 1, generator=gen).squeeze(1))
    return torch.cat(out)


def all_modules(cfg, bands_meta: dict | None = None) -> dict[str, tuple[int, int]]:
    """{module: (input size, output size)} of every module that gets Kronecker factors."""
    out = {}
    for i in range(cfg.num_hidden_layers):
        with torch.device("meta"):
            layer = mq.Qwen3_5DecoderLayer(cfg, i)
        for name, mod in layer.named_modules():
            if name in GROUPS:
                out[f"{qwen35.PREFIX}layers.{i}.{name}"] = (mod.in_features, mod.out_features)
    for band in (bands_meta or {}).get("bands", []):
        out[f"lm_head.{band['key']}"] = (cfg.hidden_size, band["n"])
    return out


class ActStore:
    """Inputs of every layer for one batch of sequences: [layers, tokens, hidden] in host memory, or in a file."""

    def __init__(self, n_layers: int, n_tokens: int, hidden: int, dtype, path: Path | None):
        self.path = path
        if path is None:
            self.data = torch.empty((n_layers, n_tokens, hidden), dtype=dtype)
        else:
            npdt = {torch.bfloat16: np.uint16, torch.float32: np.float32}[dtype]
            path.parent.mkdir(parents=True, exist_ok=True)
            mm = np.memmap(path, dtype=npdt, mode="w+", shape=(n_layers, n_tokens, hidden))
            t = torch.from_numpy(mm)
            self.data = t.view(torch.bfloat16) if dtype == torch.bfloat16 else t
            self._mm = mm

    def close(self):
        self.data = None
        if self.path is not None:
            del self._mm
            self.path.unlink(missing_ok=True)


def store_bytes_per_token(n_layers: int, hidden: int, segment: int, elem: int = 2) -> tuple[int, int]:
    """(checkpoint + segment store, host buffers) bytes per token of a batch: the inputs of every segment-th layer
    and of one segment's layers; the running hidden states and the boundary gradients."""
    return (-(-n_layers // segment) + segment) * hidden * elem, 2 * hidden * elem


class FactorPass:
    """One pass over `seqs` of calib through the BF16 model of `src` (stream.Model: cfg, layer(i), embed(ids),
    norm_weight, lm_head), accumulating one Sketch A factor of every module in `modules`."""

    def __init__(self, src, calib, seqs, modules: dict[str, tuple[int, int]], bands_meta: dict | None, seed: int = 0,
                 mlp_chunk: int = 4096, act_bytes: float = 32 * 2 ** 30, store_dir: Path | None = None,
                 cache_bytes: float = 0, split: set[str] = frozenset(), device="cuda", segment: int = 8,
                 host_bytes: float | None = None):
        self.src, self.calib, self.seqs, self.modules = src, calib, list(seqs), modules
        self.seed, self.chunk, self.store_dir, self.device = seed, mlp_chunk, store_dir, device
        self.cache_bytes, self.cache = cache_bytes, {}
        self.split = split
        self._sizes = {}
        self.cfg = src.cfg
        self.rotary = mq.Qwen3_5TextRotaryEmbedding(self.cfg).to(device)
        self.bands = []
        if bands_meta:
            order = torch.as_tensor(bands_meta["vocab_order"])
            o = 0
            for band in bands_meta["bands"]:
                self.bands.append((f"lm_head.{band['key']}", order[o:o + band["n"]].to(device)))
                o += band["n"]
        L, h = self.cfg.num_hidden_layers, self.cfg.hidden_size
        probe = src.embed(torch.zeros(1, dtype=torch.long))
        self.dtype = probe.dtype
        self.segment = max(1, min(segment, L))
        per_token, per_host = store_bytes_per_token(L, h, self.segment, probe.element_size())
        cap = act_bytes / per_token
        if host_bytes is not None:
            cap = min(cap, host_bytes / per_host)
        self.batches, cur, used = [], [], 0
        for s in self.seqs:
            n = calib.seq(s)[0].shape[0]
            if cur and used + n > cap:
                self.batches.append(cur)
                cur, used = [], 0
            cur.append(s)
            used += n
        if cur:
            self.batches.append(cur)
        # GPU memory a backward step needs besides the layer: the BF16 lm_head, one layer's factors (the sums and the
        # fixed factor of every module), activations of the longest sequence (about 0.45 MB per token), margin
        per_layer = {}
        for m, (n_in, n_out) in modules.items():
            if ".layers." in m:
                key = m.split(".layers.")[1].split(".")[0]
                per_layer[key] = per_layer.get(key, 0) + 4 * (n_in * n_in + n_out * n_out)
        longest = max((calib.seq(s)[0].shape[0] for s in self.seqs), default=0)
        head = self.cfg.vocab_size * h * 2
        self.reserve = head + max(per_layer.values(), default=0) + 0.45e6 * longest + 2 * 2 ** 30

    # layers: kept on the GPU within the cache budget, otherwise loaded for each use
    def _layer(self, i: int):
        if i in self.cache:
            self.cache[i] = self.cache.pop(i)  # most recently used last
            return self.cache[i]
        with section("load layer"):
            layer = self.src.layer(i)
        if self.cache_bytes > 0:
            size = sum(p.numel() * p.element_size() for p in layer.parameters())
            free = torch.cuda.mem_get_info()[0] if str(self.device).startswith("cuda") else 0
            if size + sum(self._sizes.values()) <= self.cache_bytes and free > self.reserve:
                self.cache[i] = layer
                self._sizes[i] = size
        return layer

    def _make_room(self, keep: int):
        """Evict cached layers (least recently used first) until the free GPU memory covers the reserve."""
        while str(self.device).startswith("cuda") and torch.cuda.mem_get_info()[0] < self.reserve:
            victims = [j for j in self.cache if j != keep]
            if not victims:
                return
            del self.cache[victims[0]]
            del self._sizes[victims[0]]
            torch.cuda.empty_cache()

    def _pe(self, n: int, x):
        return self.rotary(x, torch.arange(n, device=self.device).view(1, 1, -1).expand(3, 1, n))

    def _final(self, h: torch.Tensor) -> torch.Tensor:
        x = h.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.cfg.rms_norm_eps)
        return x * (1.0 + self.src.norm_weight.float())  # Qwen3.5 RMSNorm scales by (1 + w)

    def run(self, update: str, fixed, sink):
        """update "out": accumulate H_out with the fixed H_in = fixed(module); "in": H_in with fixed H_out.
        sink(module, sum, rows[, part]) receives each batch's sums (part = sequence parity for modules in split)."""
        assert update in ("out", "in")
        self._mode, self._fixed_fn, self._sink = update, fixed, sink
        self._go()

    def collect_rows(self, stride: int, max_rows: int, band_stride: int | None = None) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Every stride-th paired (input, output-gradient) row of every module, up to max_rows each (held-out statistics)."""
        self._mode, self._rows, self._xrows, self._stride, self._max = "rows", {}, {}, stride, max_rows
        self._band_stride = band_stride or stride
        self._seen = {}
        self._go()
        return {m: (torch.cat(self._xrows[m]).float(), torch.cat(self._rows[m]).float()) for m in self._rows}

    def _go(self):
        tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False  # YAQA: fp32 sums, TF32 was not accurate enough
        try:
            for bi, batch in enumerate(self.batches):
                t0 = time.time()
                self._batch(batch, bi)
                n = sum(self.calib.seq(s)[0].shape[0] for s in batch)
                if PROFILE:
                    print("  " + ", ".join(f"{k} {v:.0f}s" for k, v in sorted(PROFILE.items(), key=lambda kv: -kv[1])),
                          flush=True)
                print(f"  batch {bi + 1}/{len(self.batches)}: {len(batch)} sequences, {n} tokens, "
                      f"{time.time() - t0:.0f}s", flush=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
            self.cache, self._sizes = {}, {}

    def _forward_layer(self, i: int, batch, offs, cur: torch.Tensor):
        """Layer i over every sequence of the batch, in place in cur [tokens, hidden] (host memory)."""
        layer = self._layer(i)
        with torch.no_grad():
            for j in range(len(batch)):
                x = cur[offs[j]:offs[j + 1]].to(self.device)[None]
                with section("forward"):
                    hm = mixer_block(layer, x, self._pe(x.shape[1], x))
                    y = torch.cat([mlp_block(layer, hm[:, c:c + self.chunk]) for c in range(0, x.shape[1], self.chunk)], 1)
                cur[offs[j]:offs[j + 1]] = y[0].cpu()

    def _batch(self, batch, bi):
        """Forward keeping every segment-th layer input (checkpoints), head, then per segment from the top: recompute
        the segment's layer inputs from its checkpoint and run its backward layer by layer."""
        L, c = self.cfg.num_hidden_layers, self.segment
        lens = [self.calib.seq(s)[0].shape[0] for s in batch]
        offs = np.concatenate([[0], np.cumsum(lens)])
        T, h = int(offs[-1]), self.cfg.hidden_size
        n_seg = -(-L // c)
        disk = None if self.store_dir is None else self.store_dir
        ckpt = ActStore(n_seg, T, h, self.dtype, None if disk is None else disk / f"ckpt{bi}.bin")
        seg = ActStore(c, T, h, self.dtype, None if disk is None else disk / f"seg{bi}.bin")
        cur = torch.empty((T, h), dtype=self.dtype)
        try:
            for j, s in enumerate(batch):
                cur[offs[j]:offs[j + 1]] = self.src.embed(torch.as_tensor(self.calib.seq(s)[0], dtype=torch.long))
            for i in range(L):
                if i % c == 0:
                    ckpt.data[i // c].copy_(cur)
                self._forward_layer(i, batch, offs, cur)
            grads = torch.empty((T, h), dtype=self.dtype)  # bf16 between layers, as the layer backward casts it
            heads = []
            for j, s in enumerate(batch):
                with section("head"):
                    g, hd = self._head(s, cur[offs[j]:offs[j + 1]])
                grads[offs[j]:offs[j + 1]] = g.to(self.dtype)
                heads.append(hd)
            with section("bands"):
                self._bands(batch, heads)
            for k in reversed(range(n_seg)):
                lo, hi = k * c, min(L, (k + 1) * c)
                cur.copy_(ckpt.data[k])
                for i in range(lo, hi):
                    seg.data[i - lo].copy_(cur)
                    if i + 1 < hi:
                        self._forward_layer(i, batch, offs, cur)
                for i in reversed(range(lo, hi)):
                    self._backward_layer(i, batch, seg.data[i - lo], offs, grads)
        finally:
            ckpt.close()
            seg.close()

    def _head(self, s: int, h_top: torch.Tensor):
        """Gradient at the top of the layers of sum -log p(y) over the target positions, y sampled from BF16; keeps
        what the lm_head bands need (their inputs, the log normalizer, the labels)."""
        ids, mask = self.calib.seq(s)
        target = torch.as_tensor(mask[1:], dtype=torch.bool, device=self.device)
        h = h_top.to(self.device).requires_grad_()
        xt = self._final(h)[:-1][target]
        W = self.src.lm_head
        gx = torch.empty_like(xt)
        lse = torch.empty(xt.shape[0], device=self.device)
        ys = torch.empty(xt.shape[0], dtype=torch.long, device=self.device)
        with torch.no_grad():
            for a in range(0, xt.shape[0], LABEL_CHUNK):
                logits = (xt[a:a + LABEL_CHUNK].to(W.dtype) @ W.T).float()
                y = sample_labels(logits, self.seed, s, a)
                lse[a:a + LABEL_CHUNK] = torch.logsumexp(logits, -1)
                p = torch.softmax(logits, -1)
                p[torch.arange(len(y), device=self.device), y] -= 1.0
                gx[a:a + LABEL_CHUNK] = (p.to(W.dtype) @ W).float()
                ys[a:a + LABEL_CHUNK] = y
        if xt.shape[0]:
            xt.backward(gx)
        g = h.grad if h.grad is not None else torch.zeros_like(h, dtype=torch.float32)
        return g.float().cpu(), (xt.detach().to(W.dtype), lse, ys, s)

    def _bands(self, batch, heads):
        if not self.bands:
            return
        W = self.src.lm_head
        for name, cols in self.bands:
            if self._mode != "rows":
                F = self._fixed_fn(name).to(self.device).float()
                accs = {}
            Wb = W[cols]
            inv = torch.full((W.shape[0],), -1, dtype=torch.long, device=self.device)
            inv[cols] = torch.arange(len(cols), device=self.device)
            for xt, lse, ys, s in heads:
                part = s % 2 if name in self.split else None
                for a in range(0, xt.shape[0], LABEL_CHUNK):
                    x = xt[a:a + LABEL_CHUNK]
                    g = torch.exp((x @ Wb.T).float() - lse[a:a + LABEL_CHUNK, None])
                    yb = inv[ys[a:a + LABEL_CHUNK]]
                    hit = yb >= 0
                    g[torch.nonzero(hit).squeeze(1), yb[hit]] -= 1.0
                    self._take(name, x.float(), g, part, accs if self._mode != "rows" else None,
                               F if self._mode != "rows" else None)
            if self._mode != "rows":
                self._flush(accs)

    def _take(self, name, x, g, part, accs, F):
        if self._mode == "rows":
            stride = self._band_stride if name.startswith("lm_head.") else self._stride
            seen = self._seen.get(name, 0)
            have = sum(t.shape[0] for t in self._rows.get(name, []))
            first = (-seen) % stride
            cap = max(0, self._max - have)
            rows = g[first::stride][:cap]
            if rows.shape[0]:
                self._rows.setdefault(name, []).append(rows.to(torch.bfloat16).cpu())
                self._xrows.setdefault(name, []).append(x[first::stride][:cap].to(torch.bfloat16).cpu())
            self._seen[name] = seen + g.shape[0]
            return
        a, b = (g, x) if self._mode == "out" else (x, g)
        key = (name, part)
        if key not in accs:
            accs[key] = [torch.zeros((a.shape[1], a.shape[1]), device=self.device), 0]
        with section("accumulate"):
            accumulate(accs[key][0], a, b, F)
        accs[key][1] += a.shape[0]

    def _flush(self, accs):
        for (name, part), (acc, n) in accs.items():
            if part is None:
                self._sink(name, acc, n)
            else:
                self._sink(name, acc, n, part)
        accs.clear()

    def _backward_layer(self, i, batch, xs, offs, grads):
        layer = self._layer(i)
        self._make_room(i)
        mods = {}
        for name, mod in layer.named_modules():
            if name in GROUPS:
                full = f"{qwen35.PREFIX}layers.{i}.{name}"
                if full in self.modules:
                    mods[full] = mod
        with section("fixed factors"):
            fixed = {m: self._fixed_fn(m).to(self.device).float() for m in mods} if self._mode != "rows" else {}
        accs = {}
        part = [None]
        handles = []
        for full, mod in mods.items():
            def hook(m, inp, out, full=full):
                if not out.requires_grad:
                    return
                xin = inp[0].detach()

                def on_grad(g, xin=xin):
                    with torch.no_grad():
                        p = part[0] if full in self.split else None
                        self._take(full, xin.reshape(-1, xin.shape[-1]).float(), g.reshape(-1, g.shape[-1]).float(),
                                   p, accs, fixed.get(full))
                out.register_hook(on_grad)
            handles.append(mod.register_forward_hook(hook))
        try:
            for j, s in enumerate(batch):
                part[0] = s % 2
                a, b = int(offs[j]), int(offs[j + 1])
                x = xs[a:b].to(self.device)[None].requires_grad_()
                g = grads[a:b].to(self.device)[None].to(x.dtype)
                with section("backward mixer recompute"):
                    hm = mixer_block(layer, x, self._pe(x.shape[1], x))
                gh = torch.empty_like(g)
                with section("backward mlp (incl. accumulate)"):
                    for c in range(0, g.shape[1], self.chunk):
                        hc = hm[:, c:c + self.chunk].detach().requires_grad_()
                        mlp_block(layer, hc).backward(g[:, c:c + self.chunk])
                        gh[:, c:c + self.chunk] = hc.grad
                with section("backward mixer (incl. accumulate)"):
                    hm.backward(gh)
                grads[a:b] = x.grad[0].to(grads.dtype).cpu()
        finally:
            for hd in handles:
                hd.remove()
        if self._mode != "rows":
            with section("write factors"):
                self._flush(accs)


class FactorStore:
    """Sums of one factor kind ("hin" or "hout") per module, block-lower-triangular fp32, with their row counts."""

    def __init__(self, root: Path, kind: str, staged: bool = False):
        self.dir = root / kind
        self.dir.mkdir(parents=True, exist_ok=True)
        self.staged = staged  # accumulate into *.part.safetensors and swap atomically on commit() so restarts keep t-2
        self.fresh: set[str] = set()  # written in the current iteration (the first write replaces the old sum)

    def path(self, m: str) -> Path:
        return self.dir / f"{m}.safetensors"

    def _stage_path(self, m: str) -> Path:
        return self.dir / f"{m}.part.safetensors" if self.staged else self.path(m)

    def add(self, m: str, acc: torch.Tensor, n: int):
        p = self._stage_path(m)
        if m in self.fresh and p.exists():
            d = load_file(str(p), device=str(acc.device))
            packed, rows = d["sum"] + pack_symmetric(acc), int(d["rows"]) + n
        else:
            packed, rows = pack_symmetric(acc), n
        save_file({"sum": packed.cpu(), "rows": torch.tensor([rows]), "n": torch.tensor([acc.shape[0]])}, str(p))
        self.fresh.add(m)

    def commit(self):
        if not self.staged:
            return
        for m in self.fresh:
            self._stage_path(m).replace(self.path(m))

    def get(self, m: str, size: int | None = None, device="cuda") -> torch.Tensor:
        d = load_file(str(self.path(m)), device=device)
        return unpack_symmetric(d["sum"], int(d["n"])) / int(d["rows"])

    def has(self, m: str) -> bool:
        return self.path(m).exists()


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a * b).sum() / (a.norm() * b.norm()).clamp_min(1e-30))


def probe_modules(modules: dict, n_layers: int) -> set[str]:
    """Modules whose factors are compared between iterations and between data halves: five layers and two bands."""
    layers = {0, n_layers // 4, n_layers // 2, 3 * n_layers // 4, n_layers - 1}
    out = {m for m in modules if ".layers." in m and int(m.split(".layers.")[1].split(".")[0]) in layers}
    bands = sorted(m for m in modules if m.startswith("lm_head."))
    return out | set(bands[:1] + bands[-1:])


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--work", required=True, help="sequential.py work dir (hessians/, heldout/, lm_head_bands.json)")
    ap.add_argument("--max-tokens", type=int, default=0, help="seeded subset of the calibration sessions (0: all)")
    ap.add_argument("--min-iters", type=int, default=3)
    ap.add_argument("--max-iters", type=int, default=6)
    ap.add_argument("--tol", type=float, default=0.99, help="cosine between successive factors that ends the iterations")
    ap.add_argument("--heldout-rows", type=int, default=2048)
    ap.add_argument("--act-gb", type=float, help="memory for the layer inputs of a batch (default: from free host memory "
                                                 "and disk)")
    ap.add_argument("--cache-gb", type=float, help="GPU memory for keeping layers loaded (default: what is free)")
    ap.add_argument("--segment", type=int, default=8, help="layers between activation checkpoints")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def _stat(path: Path, key: str) -> float:
    for line in path.read_text().splitlines() if path.exists() else []:
        k, _, v = line.partition(" ")
        if k == key:
            return float(v)
    return 0.0


def _cgroup_free(root: Path) -> float | None:
    """Cgroup limit less the working set (usage without reclaimable page cache), or None when unlimited."""
    v2, v1 = root / "sys/fs/cgroup", root / "sys/fs/cgroup/memory"
    if (v2 / "memory.max").exists():
        lim, use, inactive = v2 / "memory.max", v2 / "memory.current", _stat(v2 / "memory.stat", "inactive_file")
    elif (v1 / "memory.limit_in_bytes").exists():
        lim, use = v1 / "memory.limit_in_bytes", v1 / "memory.usage_in_bytes"
        inactive = _stat(v1 / "memory.stat", "total_inactive_file")
    else:
        return None
    text = lim.read_text().strip()
    if text == "max" or float(text) >= 2 ** 62:  # v1 reports "unlimited" as a page-rounded 2^63
        return None
    return max(float(text) - max(float(use.read_text()) - inactive, 0.0), 0.0)


def available_host_bytes(root: Path = Path("/")) -> float:
    """MemAvailable, capped by the cgroup limit (a container's /proc/meminfo shows the whole host)."""
    host = 0.0
    for line in (root / "proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            host = float(line.split()[1]) * 1024
            break
    cg = _cgroup_free(root)
    return host if cg is None else min(host, cg)


def budgets(a, work: Path, n_tokens: int, per_token: int, per_host: int) -> tuple[float, Path | None, float, float]:
    """(store bytes, store dir or None for host memory, host buffer bytes, layer cache bytes). The stores go to host
    memory when everything fits there, else to a file under the work dir (up to half its free space, 200 GiB)."""
    host = 0.5 * available_host_bytes()
    if a.act_gb is not None:
        act = a.act_gb * 2 ** 30
        store = None if act + n_tokens * per_host <= host else work / "yaqa" / "acts"
    elif n_tokens * (per_token + per_host) <= host:
        act, store = n_tokens * per_token, None
    else:
        free = shutil.disk_usage(work).free
        act, store = min(0.5 * free, 200 * 2 ** 30), work / "yaqa" / "acts"
    host_bytes = host if store is not None else host - act
    if a.cache_gb is not None:
        cache = a.cache_gb * 2 ** 30
    else:
        cache = float(torch.cuda.mem_get_info()[0])  # FactorPass caches a layer only while its reserve stays free
    return act, store, host_bytes, cache


def main():
    from .calib import AGENT, Calib
    from .model_io import Checkpoint
    from .sequential import load_hessians
    from .stream import Model

    import os
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # read at the first CUDA allocation
    a = parser().parse_args()
    work = Path(a.work)
    root = work / "yaqa"
    root.mkdir(exist_ok=True)
    ck = Checkpoint(a.model, a.lora)
    src = Model(ck)
    calib = Calib.load(a.calib)
    sp = calib.split()
    train = calib.take([s for s in sp["calibration"] if calib.sources[s] == AGENT], a.max_tokens or None, a.seed)
    dev = [s for s in sp["development"] if calib.sources[s] == AGENT]
    bp = work / "lm_head_bands.json"
    bands_meta = json.loads(bp.read_text()) if bp.exists() else None
    modules = all_modules(src.cfg, bands_meta)
    L = src.cfg.num_hidden_layers
    probes = probe_modules(modules, L)
    n_tokens = sum(calib.seq(s)[0].shape[0] for s in train)
    per_token, per_host = store_bytes_per_token(L, src.cfg.hidden_size, a.segment)
    act, store_dir, host_bytes, cache = budgets(a, work, n_tokens, per_token, per_host)
    print(f"{len(modules)} modules; {len(train)} calibration sessions, {n_tokens} tokens; {len(dev)} development "
          f"sessions; layer inputs {act / 2 ** 30:.0f} GiB in {'host memory' if store_dir is None else store_dir} "
          f"(segments of {a.segment} layers), host buffers up to {host_bytes / 2 ** 30:.0f} GiB; "
          f"layer cache {cache / 2 ** 30:.0f} GiB", flush=True)
    state_path = root / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"done": [], "cosines": {}}
    stores = {"in": FactorStore(root, "hin", staged=True), "out": FactorStore(root, "hout", staged=True)}
    hcache = {}

    def h1(m):  # iteration 0: the LDLQ Hessian of the module's input group
        key = "lm_head" if m.startswith("lm_head.") else f"layer{m.split('.layers.')[1].split('.')[0]}"
        if key not in hcache:
            hcache.clear()
            hcache[key] = load_hessians(work / "hessians" / f"{key}.safetensors", "cuda")  # shared by a group
        return hcache[key]["lm_head" if key == "lm_head" else GROUPS[qwen35.leaf_of(m)]]

    for t in range(1, a.max_iters + 1):
        if t in state["done"]:
            continue
        update = "out" if t % 2 else "in"
        side = 0 if update == "in" else 1
        target = stores[update]
        prev = {m: target.get(m, modules[m][side], "cpu") for m in probes if target.has(m)} if t > 2 else {}
        halves = {}
        target.fresh = set()

        def fixed(m):
            if update == "out":
                return h1(m) if t == 1 else stores["in"].get(m, modules[m][0])
            return stores["out"].get(m, modules[m][1])

        def sink(m, acc, n, part=None):
            target.add(m, acc, n)
            if part is not None:
                h = halves.setdefault(m, [0, 0, 0, 0])
                h[part] = h[part] + acc.cpu() if isinstance(h[part], torch.Tensor) else acc.cpu().clone()
                h[2 + part] += n

        t0 = time.time()
        print(f"iteration {t}: H_{update} given H_{'in' if update == 'out' else 'out'}", flush=True)
        p = FactorPass(src, calib, train, modules, bands_meta, a.seed, act_bytes=act, store_dir=store_dir,
                       cache_bytes=cache, split=probes if t == 1 else set(), segment=a.segment, host_bytes=host_bytes)
        print(f"  {len(p.batches)} batches", flush=True)
        p.run(update, fixed, sink)
        target.commit()
        rec = {"seconds": round(time.time() - t0)}
        if prev:
            cs = [cosine(target.get(m, modules[m][side], "cpu"), prev[m]) for m in prev]
            rec["cos_previous"] = {"min": min(cs), "median": float(np.median(cs))}
        if halves:
            cs = [cosine(h[0] / h[2], h[1] / h[3]) for h in halves.values() if h[2] and h[3]]
            if cs:
                rec["cos_halves"] = {"min": min(cs), "median": float(np.median(cs))}
        state["done"].append(t)
        state["cosines"][str(t)] = rec
        state_path.write_text(json.dumps(state, indent=1))
        print(f"iteration {t} done: {rec}", flush=True)
        if t >= a.min_iters and rec.get("cos_previous", {}).get("min", 0) >= a.tol:
            break
    # paired held-out (X, G) rows of the development sessions (exact per-token Sketch A curvature test in reencode.py)
    if dev and not (root / "heldout_g" / "done").exists():
        dev_rows = sum(calib.seq(s)[0].shape[0] for s in dev)
        dev_targets = sum(calib.targets(s) for s in dev)
        p = FactorPass(src, calib, dev, modules, bands_meta, a.seed + 1, act_bytes=act, store_dir=store_dir,
                       cache_bytes=cache, segment=a.segment, host_bytes=host_bytes)
        pairs = p.collect_rows(max(1, dev_rows // a.heldout_rows), a.heldout_rows,
                               band_stride=max(1, dev_targets // a.heldout_rows))
        (root / "heldout_g").mkdir(exist_ok=True)
        for m, (x, g) in pairs.items():
            save_file({"X": x.to(torch.bfloat16), "G": g.to(torch.bfloat16)},
                      str(root / "heldout_g" / f"{m}.safetensors"))
        (root / "heldout_g" / "done").touch()
    print("done", flush=True)


if __name__ == "__main__":
    main()
