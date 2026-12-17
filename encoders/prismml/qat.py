# Quantization-aware training (QAT) for rotated group-128 ternary (PTQ1_0) models.
#
# Supports:
#   - Quantizer modes: threshold (round(clip(L/s, -1, 1))), keep86 (top-86), keep86_floor (top-86 union |L|>=0.5s)
#   - Scale modes: lsq (trainable FP32 per-group scales with STE gradient, FP16-snapped in forward) or recompute
#   - Warmup modes: --freeze-trits-steps (align scales + floats first), --anneal-steps (progressive FP->ternary)
#   - Initializers: standard HF checkpoint (--init) or pre-rotated PTQ checkpoint (--init-rotated)
#   - Teacher KL: precomputed hidden states (--teacher) or live teacher model (--live-teacher)
#   - Periodic checkpointing & exact resume (--save-every, --resume), held-out eval (--heldout), CPU or CUDA.
#
#   CPU self-test:
#     CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/qat.py --self-test
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tern as T
import ptq_gptq as P

CHUNK = 512  # positions per head chunk: ~0.5 GB of FP32 logits


def quantize_latent(L, scale_in, quant_mode, scale_mode):
    """Compute (trits int8 [rows, n_in], scales fp32 [rows, n_groups] fp16-snapped) from rotated latent L.
    For scale_mode == 'recompute', scales are recomputed from L; for 'lsq', scale_in is kept (clamped >=0, fp16-snapped)."""
    rows, n_in = L.shape
    g = L.reshape(-1, T.G)
    a = g.abs()
    live = a.amax(dim=1) >= T.DEAD

    if scale_mode == "recompute":
        if quant_mode == "keep86":
            return T.keep86(L)
        t, s = P.fit_ternary_group(g, mode="optimal")
        if quant_mode == "keep86_floor":
            mask86 = torch.zeros_like(g, dtype=torch.bool).scatter_(1, a.topk(T.KEEP, dim=1).indices, True)
            t = torch.where((t == 0) & mask86 & (s > 0).unsqueeze(1), torch.sign(g).to(torch.int8), t)
            nnz = (t != 0).sum(dim=1).float()
            s = torch.where(nnz > 0, (g * t.float()).sum(dim=1) / nnz.clamp_min(1.0), torch.zeros_like(s))
            s = torch.where(live, s.half().float(), torch.zeros_like(s))
            t = torch.where((s > 0).unsqueeze(1), t, torch.zeros_like(t))
        return t.reshape(rows, n_in), s.reshape(rows, -1)

    # scale_mode == "lsq": use learned scale_in (clamped positive, fp16-snapped in forward)
    s_flat = scale_in.reshape(-1).clamp_min(0.0).half().float()
    s_flat = torch.where(live & (s_flat > 0), s_flat, torch.zeros_like(s_flat))
    inv_s = torch.where(s_flat > 0, 1.0 / s_flat.clamp_min(1e-12), torch.zeros_like(s_flat)).unsqueeze(1)

    if quant_mode == "keep86":
        mask = torch.zeros_like(g, dtype=torch.bool).scatter_(1, a.topk(T.KEEP, dim=1).indices, True)
        t = (torch.sign(g) * mask).to(torch.int8)
    elif quant_mode == "keep86_floor":
        t_thr = torch.clamp(torch.round(g * inv_s), -1.0, 1.0).to(torch.int8)
        mask86 = torch.zeros_like(g, dtype=torch.bool).scatter_(1, a.topk(T.KEEP, dim=1).indices, True)
        t = torch.where((t_thr == 0) & mask86, torch.sign(g).to(torch.int8), t_thr)
    else:  # threshold
        t = torch.clamp(torch.round(g * inv_s), -1.0, 1.0).to(torch.int8)

    t = torch.where((s_flat > 0).unsqueeze(1), t, torch.zeros_like(t))
    return t.reshape(rows, n_in), s_flat.reshape(rows, -1)


class STE(torch.autograd.Function):
    # Forward: quantized weight (or progressive blend (1-lam)*L + lam*Q when lam < 1).
    # Backward: accumulates latent weight gradient (owner.gacc) and optional per-group scale gradient (owner.sgacc).
    @staticmethod
    def forward(ctx, dummy, trits, scales, owner, lam, latent_dev):
        ctx.owner = owner
        ctx.lam = lam
        ctx.save_for_backward(trits)
        wq = (trits.view(-1, T.G).to(scales.dtype) * scales.view(-1, 1)).view(trits.shape)
        if lam < 1.0 and latent_dev is not None:
            return latent_dev.mul(1.0 - lam).add_(wq, alpha=lam)
        return wq

    @staticmethod
    def backward(ctx, g):
        (trits,) = ctx.saved_tensors
        o = ctx.owner
        gf = g.float()
        if not o.freeze_trits:
            if o.gacc is None:
                o.gacc = gf.clone()
            else:
                o.gacc.add_(gf)
        if o.train_scales:
            # d/ds (lam * s * t) = lam * sum_group(g * t)
            sg = (gf.view(-1, T.G) * trits.view(-1, T.G).float()).sum(dim=1).view(o.scales.shape)
            if ctx.lam < 1.0:
                sg.mul_(ctx.lam)
            if o.sgacc is None:
                o.sgacc = sg
            else:
                o.sgacc.add_(sg)
        return g.new_zeros(()), None, None, None, None, None


class TLinear(nn.Module):
    def __init__(self, sign, blk, trits, scales, train_scales=False):
        super().__init__()
        self.sign, self.blk = sign, blk
        self.register_buffer("trits", trits)
        self.register_buffer("scales", scales)
        self.dummy = nn.Parameter(torch.zeros((), device=trits.device))
        self.train_scales = train_scales
        self.freeze_trits = False
        self.lam = 1.0
        self.latent_ref = None  # optional host/device latent reference used only when lam < 1.0
        self.gacc = None
        self.sgacc = None

    def forward(self, x):
        xr = T.fwht(x.float() * self.sign, self.blk)
        ldev = self.latent_ref.to(self.scales.device, non_blocking=True) if (self.lam < 1.0 and self.latent_ref is not None) else None
        w = STE.apply(self.dummy, self.trits, self.scales, self, self.lam, ldev)
        if torch.is_autocast_enabled():
            return F.linear(xr, w)
        return F.linear(xr, w).to(x.dtype)


def set_module(root, name, mod):
    parts = name.split(".")
    for p in parts[:-1]:
        root = getattr(root, p)
    setattr(root, parts[-1], mod)


def load_model(src, layers=0):
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(src)
    tc = getattr(cfg, "text_config", cfg)
    if layers:
        tc.num_hidden_layers, tc.layer_types = layers, tc.layer_types[:layers]
    return AutoModelForCausalLM.from_pretrained(src, config=cfg, dtype=torch.float32)


def kind_of(key):
    return "token_embd" if key == T.EMBED else key.split(".")[-2]


def clamp_continuous_to_trits(w_rot, trits, scales, margin=0.05):
    """Project continuous rotated BF16 weights into the exact quantization bins of PTQ (trits, scales).
    Guarantees quantize_latent(L, scales, 'threshold', 'lsq') == (trits, scales) at step 0 while
    preserving sub-bin BF16 positions so trits adapt smoothly instead of stalling at bin centers."""
    g_w = w_rot.reshape(-1, T.G)
    g_t = trits.reshape(-1, T.G)
    s = scales.reshape(-1, 1)
    lo_pos = (0.5 + margin) * s
    hi_zero = (0.5 - margin) * s
    out = torch.where(
        g_t > 0,
        torch.maximum(g_w, lo_pos),
        torch.where(g_t < 0, torch.minimum(g_w, -lo_pos), torch.clamp(g_w, -hi_zero, hi_zero)),
    )
    out = torch.where(s > 0, out, torch.zeros_like(out))
    return out.reshape(w_rot.shape)


class Qat:
    def __init__(
        self,
        model,
        signs,
        blk,
        fixed=None,
        amp=True,
        dev="cuda",
        pin=True,
        quant_mode="threshold",
        scale_mode="lsq",
        init_rotated=False,
        continuous_src=None,
    ):
        self.dev = torch.device(dev)
        self.blk = blk
        self.amp = amp and (self.dev.type == "cuda")
        self.fixed = fixed is not None
        self.quant_mode = quant_mode
        self.scale_mode = scale_mode
        self.train_scales = (not self.fixed) and (scale_mode == "lsq")
        self.sign = {w: s.to(self.dev) for w, s in signs.items()}
        self.lat, self.m, self.v, self.mods = {}, {}, {}, {}
        self.slat, self.sm, self.sv = {}, {}, {}  # FP32 scale latents + Adam moments when scale_mode == 'lsq'
        self.dead_mask = {}
        self.lam = 1.0
        self.freeze_trits = False

        use_pin = pin and (self.dev.type == "cuda")
        hold = (lambda x: x.cpu().pin_memory()) if use_pin else (lambda x: x.cpu())

        cont_base = T.base_tensors(continuous_src) if (continuous_src and fixed is None and init_rotated) else None

        def init_one(w_data, sign, key=None):
            lr_ = w_data.to(self.dev).float()
            if not init_rotated:
                lr_ = T.rotate(lr_, sign, blk)
            # Initialize scales cleanly from optimal or keep86
            init_qmode = "keep86" if quant_mode == "keep86" else "optimal"
            t, s = quantize_latent(lr_, None, "keep86" if init_qmode == "keep86" else quant_mode, "recompute")
            if cont_base is not None and key in cont_base:
                w_cont = T.rotate(cont_base[key].to(self.dev).float(), sign, blk)
                lr_ = clamp_continuous_to_trits(w_cont, t, s)
            return lr_, t, s

        for name, lin in list(model.named_modules()):
            if not (isinstance(lin, nn.Linear) and name.startswith("model.layers.")) or name.endswith(("in_proj_a", "in_proj_b")):
                continue
            assert lin.bias is None
            key = T.PRE + name[len("model."):] + ".weight"
            sign = self.sign[lin.weight.shape[1]]
            if fixed is None:
                lr_, t, s = init_one(lin.weight.data, sign, key=key)
                self.lat[key] = hold(lr_)
                self.dead_mask[key] = (s == 0).cpu()
                if self.train_scales:
                    self.slat[key] = hold(s.clone())
            else:
                t, s = (x.to(self.dev) for x in fixed[key])
            mod = TLinear(sign, blk, t, s, train_scales=self.train_scales)
            if fixed is None:
                mod.latent_ref = self.lat[key]
            self.mods[key] = mod
            set_module(model, name, mod)

        w = model.model.embed_tokens.weight.data
        self.hidden = w.shape[1]
        if fixed is None:
            chunks = []
            for i in range(0, w.shape[0], 32768):
                c = w[i:i + 32768].to(self.dev).float()
                chunks.append((c if init_rotated else T.rotate(c, self.sign[self.hidden], blk)).cpu())
            lr_ = torch.cat(chunks, dim=0)
            self.lat[T.EMBED] = hold(lr_)
            # Chunked init quantization for large vocab
            tt_list, ts_list, lc_list = [], [], []
            cont_emb = cont_base[T.EMBED] if (cont_base is not None and T.EMBED in cont_base) else None
            for i in range(0, lr_.shape[0], 32768):
                ti, si = quantize_latent(lr_[i:i + 32768].to(self.dev), None, quant_mode, "recompute")
                tt_list.append(ti.cpu())
                ts_list.append(si.cpu())
                if cont_emb is not None:
                    wc = T.rotate(cont_emb[i:i + 32768].to(self.dev).float(), self.sign[self.hidden], blk)
                    lc_list.append(clamp_continuous_to_trits(wc, ti, si).cpu())
            if lc_list:
                lr_ = torch.cat(lc_list, dim=0)
                self.lat[T.EMBED] = hold(lr_)
            self.tt = torch.cat(tt_list, dim=0).to(self.dev)
            self.ts = torch.cat(ts_list, dim=0).to(self.dev)
            del cont_base, cont_emb
            self.dead_mask[T.EMBED] = (self.ts == 0).cpu()
            if self.train_scales:
                self.slat[T.EMBED] = hold(self.ts.clone())
        else:
            self.tt, self.ts = (x.to(self.dev) for x in fixed[T.EMBED])

        model.model.embed_tokens = nn.Embedding(1, 1)
        model.lm_head = nn.Identity()
        self.model = model.to(self.dev)
        if self.dev.type == "cuda":
            self.model.gradient_checkpointing_enable()
        self.model.config.use_cache = False
        self.model.train()
        self.floats = [(n, p) for n, p in self.model.named_parameters() if not n.endswith(".dummy") and "embed_tokens" not in n]
        for n, p in self.model.named_parameters():
            p.requires_grad_(not n.endswith("embed_tokens.weight"))
        for k, x in self.lat.items():
            self.m[k], self.v[k] = hold(torch.zeros_like(x)), hold(torch.zeros_like(x))
        for k, x in self.slat.items():
            self.sm[k], self.sv[k] = hold(torch.zeros_like(x)), hold(torch.zeros_like(x))
        self.wd = None
        self.t = 0
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def set_stage(self, freeze_trits=False, lam=1.0):
        # Preserve L / s ratio across freeze_trits -> unfreeze so trained LSQ scale shifts do not cause a mass trit shock
        if freeze_trits and not self.freeze_trits and self.train_scales:
            self._frozen_s0 = {k: self.slat[k].clone() for k in self.slat}
        elif (not freeze_trits) and self.freeze_trits and self.train_scales and getattr(self, "_frozen_s0", None):
            for k, s0 in self._frozen_s0.items():
                s_now = self.slat[k]
                ratio = torch.where(s0 > 0, s_now / s0.clamp_min(1e-12), torch.ones_like(s0))
                self.lat[k].view(-1, T.G).mul_(ratio.view(-1, 1))
            self._frozen_s0 = None
        self.freeze_trits = freeze_trits
        self.lam = lam
        for m in self.mods.values():
            m.freeze_trits = freeze_trits
            m.lam = lam
        self.wd = None

    # ---- forward and backward ----
    def table(self):
        if self.wd is None:
            wq = T.dense(self.tt, self.ts)
            if self.lam < 1.0 and T.EMBED in self.lat:
                ldev = self.lat[T.EMBED].to(self.dev)
                wq = ldev.mul(1.0 - self.lam).add_(wq, alpha=self.lam)
            self.wd = wq.requires_grad_(not self.fixed)
        return self.wd

    def hidden_states(self, x):
        emb = T.fwht(self.table()[x], self.blk) * self.sign[self.hidden]
        if self.amp:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return self.model.model(inputs_embeds=emb[None]).last_hidden_state[0]
        return self.model.model(inputs_embeds=emb[None]).last_hidden_state[0]

    def logits(self, h):
        return T.fwht(h.float() * self.sign[self.hidden], self.blk) @ self.table().T

    def step(self, npr, ids, teacher=None, ce_w=1.0, kl_w=0.0, chunk=CHUNK):
        """Backward of the summed loss over the scored tokens of one conversation. Returns (CE sum, KL sum)."""
        x = torch.tensor(ids, device=self.dev)
        h = self.hidden_states(x)
        hd = h.detach().float().requires_grad_(True)
        ce_t = kl_t = 0.0
        for s0 in range(npr - 1, len(ids) - 1, chunk):
            e = min(len(ids) - 1, s0 + chunk)
            ls = F.log_softmax(self.logits(hd[s0:e]), dim=-1)
            loss = None
            if ce_w != 0.0:
                ce = F.nll_loss(ls, x[s0 + 1:e + 1], reduction="sum")
                loss = ce_w * ce
                ce_t += ce.item()
            else:
                with torch.no_grad():
                    ce_t += F.nll_loss(ls, x[s0 + 1:e + 1], reduction="sum").item()
            if teacher is not None and kl_w != 0.0:
                t_hid, t_head = teacher
                lt = F.log_softmax((t_hid[s0 - (npr - 1):e - (npr - 1)].to(self.dev, dtype=t_head.dtype) @ t_head.T).float(), dim=-1)
                kl = (lt.exp() * (lt - ls)).sum()
                loss = (kl_w * kl) if loss is None else (loss + kl_w * kl)
                kl_t += kl.item()
            if loss is not None:
                loss.backward()
        h.backward(hd.grad.to(h.dtype))
        return ce_t, kl_t

    @torch.no_grad()
    def score(self, npr, ids, chunk=CHUNK):
        x = torch.tensor(ids, device=self.dev)
        self.model.eval()
        h = self.hidden_states(x)
        self.model.train()
        for s0 in range(npr - 1, len(ids) - 1, chunk):
            e = min(len(ids) - 1, s0 + chunk)
            yield F.log_softmax(self.logits(h[s0:e]), dim=-1)

    @torch.no_grad()
    def eval_heldout(self, convs, chunk=CHUNK):
        ce_tot = 0.0
        tok_tot = 0
        for _, npr, ids in convs:
            x = torch.tensor(ids, device=self.dev)
            pos = npr - 1
            for ls in self.score(npr, ids, chunk=chunk):
                e = pos + ls.shape[0]
                ce_tot += F.nll_loss(ls, x[pos + 1:e + 1], reduction="sum").item()
                tok_tot += ls.shape[0]
                pos = e
        mean_ce = ce_tot / max(tok_tot, 1)
        return tok_tot, mean_ce, math.exp(min(mean_ce, 50.0))

    # ---- update ----
    def grads(self):
        g = {k: m.gacc for k, m in self.mods.items()}
        g[T.EMBED] = None if (self.wd is None or self.freeze_trits) else self.wd.grad
        return g

    def scale_grads(self):
        if not self.train_scales:
            return {}
        sg = {k: m.sgacc for k, m in self.mods.items()}
        if self.wd is not None and self.wd.grad is not None:
            eg = (self.wd.grad.float().view(-1, T.G) * self.tt.view(-1, T.G).float()).sum(dim=1).view(self.ts.shape)
            if self.lam < 1.0:
                eg.mul_(self.lam)
            sg[T.EMBED] = eg
        else:
            sg[T.EMBED] = None
        return sg

    def update(self, ntok, lr, lr_table, float_opt, lr_scale=1e-4, clip=1.0, telem=None, b1=0.9, b2=0.999, eps=1e-8):
        """One Adam update of latents (unless freeze_trits), scales (if lsq), and float tensors, then re-quantize."""
        g = self.grads()
        sg = self.scale_grads()

        # Zero gradients in dead groups
        for k, gk in g.items():
            sc = self.ts if k == T.EMBED else self.mods[k].scales
            if gk is not None and bool((sc == 0).any()):
                gk.view(-1, T.G).mul_(sc.view(-1, 1) != 0)
        for k, sgk in sg.items():
            sc = self.ts if k == T.EMBED else self.mods[k].scales
            if sgk is not None and bool((sc == 0).any()):
                sgk.mul_(sc != 0)

        def _sq_norm_f64(x):
            flat = x.reshape(-1)
            tot = 0.0
            for i in range(0, flat.numel(), 16_777_216):
                tot += float(flat[i:i + 16_777_216].float().pow(2).sum(dtype=torch.float64).item())
            return tot

        sq = sum(_sq_norm_f64(x) for x in g.values() if x is not None)
        sq += sum(_sq_norm_f64(x) for x in sg.values() if x is not None)
        for n, p in self.floats:
            if p.grad is not None:
                p.grad /= ntok
                sq += _sq_norm_f64(p.grad) * ntok * ntok

        norm = math.sqrt(sq) / ntok
        c = (min(1.0, clip / max(norm, 1e-30)) if clip > 0 else 1.0) / ntok
        for n, p in self.floats:
            if p.grad is not None:
                p.grad *= c * ntok
        float_opt.step()
        float_opt.zero_grad(set_to_none=True)

        self.t += 1
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t

        for k in self.lat:
            gk = g.get(k)
            sgk = sg.get(k)
            if gk is None and sgk is None:
                continue

            # Clear module references early so GPU memory is reclaimed before host->device transfer
            if k == T.EMBED:
                self.wd = None
            else:
                self.mods[k].gacc = None
                self.mods[k].sgacc = None
            g[k] = None
            if k in sg:
                sg[k] = None

            old_t, old_s = (self.tt, self.ts) if k == T.EMBED else (self.mods[k].trits, self.mods[k].scales)

            # Update FP32 per-group scales if lsq
            new_s_lat = None
            if self.train_scales and sgk is not None:
                S = self.slat[k].to(self.dev, non_blocking=True)
                sm = self.sm[k].to(self.dev, non_blocking=True)
                sv = self.sv[k].to(self.dev, non_blocking=True)
                sgk = sgk * c
                sm.mul_(b1).add_(sgk, alpha=1.0 - b1)
                sv.mul_(b2).addcmul_(sgk, sgk, value=1.0 - b2)
                S.addcdiv_(sm, (sv / bc2).sqrt_().add_(eps), value=-lr_scale / bc1)
                S.clamp_min_(0.0)
                if bool(self.dead_mask[k].any()):
                    S.masked_fill_(self.dead_mask[k].to(self.dev), 0.0)
                self.slat[k].copy_(S)
                self.sm[k].copy_(sm)
                self.sv[k].copy_(sv)
                new_s_lat = S
                del sm, sv, sgk

            if self.freeze_trits:
                # Only scales change; keep trits fixed (zero any group whose scale rounded to 0)
                s = new_s_lat.half().float() if new_s_lat is not None else old_s
                t = torch.where(
                    (s.view(-1, 1) > 0),
                    old_t.view(-1, T.G),
                    torch.zeros_like(old_t.view(-1, T.G)),
                ).view(old_t.shape)
                if new_s_lat is not None:
                    del new_s_lat
            elif self.lat[k].shape[0] > 32768:
                # Chunked Adam + quantize for large tied embedding table to keep peak VRAM low
                n_rows = self.lat[k].shape[0]
                t_parts, s_parts = [], []
                s_src = new_s_lat if new_s_lat is not None else (self.slat[k] if self.train_scales else None)
                step_lr = lr_table if k == T.EMBED else lr
                for r0 in range(0, n_rows, 32768):
                    r1 = min(n_rows, r0 + 32768)
                    Lc = self.lat[k][r0:r1].to(self.dev, non_blocking=True)
                    mc = self.m[k][r0:r1].to(self.dev, non_blocking=True)
                    vc = self.v[k][r0:r1].to(self.dev, non_blocking=True)
                    if gk is not None:
                        gkc = gk[r0:r1] * c
                        mc.mul_(b1).add_(gkc, alpha=1.0 - b1)
                        vc.mul_(b2).addcmul_(gkc, gkc, value=1.0 - b2)
                        Lc.addcdiv_(mc, (vc / bc2).sqrt_().add_(eps), value=-step_lr / bc1)
                        del gkc
                    sc_in = s_src[r0:r1].to(self.dev) if s_src is not None else None
                    tc, sc_q = quantize_latent(Lc, sc_in, self.quant_mode, self.scale_mode)
                    self.lat[k][r0:r1].copy_(Lc)
                    self.m[k][r0:r1].copy_(mc)
                    self.v[k][r0:r1].copy_(vc)
                    t_parts.append(tc)
                    s_parts.append(sc_q)
                    del Lc, mc, vc, sc_in
                if gk is not None:
                    del gk
                if new_s_lat is not None:
                    del new_s_lat
                t = torch.cat(t_parts, dim=0)
                s = torch.cat(s_parts, dim=0)
            else:
                L = self.lat[k].to(self.dev, non_blocking=True)
                m = self.m[k].to(self.dev, non_blocking=True)
                v = self.v[k].to(self.dev, non_blocking=True)
                if gk is not None:
                    gk = gk * c
                    m.mul_(b1).add_(gk, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(gk, gk, value=1.0 - b2)
                    step_lr = lr_table if k == T.EMBED else lr
                    L.addcdiv_(m, (v / bc2).sqrt_().add_(eps), value=-step_lr / bc1)
                    del gk
                s_in = new_s_lat if new_s_lat is not None else (self.slat[k].to(self.dev) if self.train_scales else None)
                t, s = quantize_latent(L, s_in, self.quant_mode, self.scale_mode)
                self.lat[k].copy_(L)
                self.m[k].copy_(m)
                self.v[k].copy_(v)
                del L, m, v
                if new_s_lat is not None:
                    del new_s_lat

            if telem is not None:
                telem.see(k, old_t, old_s, t, s)
            if k == T.EMBED:
                self.tt, self.ts = t, s
            else:
                self.mods[k].trits, self.mods[k].scales = t, s
            del old_t, old_s

        return norm

    # ---- export & checkpointing ----
    def export(self, out_dir, signs, src=T.BASE_DIR):
        tens = {}
        for n, p in self.floats:
            tens[T.PRE + n[len("model."):]] = p.detach().float().cpu()
        for k, mod in self.mods.items():
            tens[k] = T.dense(mod.trits, mod.scales).cpu()
        tens[T.EMBED] = T.dense(self.tt, self.ts).cpu()
        T.write_checkpoint(out_dir, tens, signs, self.blk, list(self.mods) + [T.EMBED], src=src)

    def save_state(self, path, float_opt, meta=None):
        tmp = path + ".tmp"
        trits = {k: m.trits.cpu() for k, m in self.mods.items()}
        trits[T.EMBED] = self.tt.cpu()
        scales = {k: m.scales.cpu() for k, m in self.mods.items()}
        scales[T.EMBED] = self.ts.cpu()
        payload = dict(
            lat={k: v.cpu() for k, v in self.lat.items()},
            m={k: v.cpu() for k, v in self.m.items()},
            v={k: v.cpu() for k, v in self.v.items()},
            slat={k: v.cpu() for k, v in self.slat.items()},
            sm={k: v.cpu() for k, v in self.sm.items()},
            sv={k: v.cpu() for k, v in self.sv.items()},
            trits=trits,
            scales=scales,
            dead_mask={k: v.cpu() for k, v in self.dead_mask.items()},
            t=self.t,
            quant_mode=self.quant_mode,
            scale_mode=self.scale_mode,
            floats={n: p.detach().cpu() for n, p in self.floats},
            opt=float_opt.state_dict(),
            meta=meta or {},
        )
        torch.save(payload, tmp)
        os.replace(tmp, path)

    def load_state(self, path, float_opt):
        st = torch.load(path, map_location="cpu", weights_only=False)
        saved_trits = st.get("trits")
        saved_scales = st.get("scales")
        saved_dead = st.get("dead_mask", {})
        for k in self.lat:
            self.lat[k].copy_(st["lat"][k])
            self.m[k].copy_(st["m"][k])
            self.v[k].copy_(st["v"][k])
            if k in saved_dead:
                self.dead_mask[k] = saved_dead[k].cpu()
            if self.train_scales and k in st.get("slat", {}):
                self.slat[k].copy_(st["slat"][k])
                self.sm[k].copy_(st["sm"][k])
                self.sv[k].copy_(st["sv"][k])
            if saved_trits is not None and saved_scales is not None and k in saved_trits:
                t = saved_trits[k].to(self.dev)
                s = saved_scales[k].to(self.dev)
            else:
                s_in = self.slat[k].to(self.dev) if self.train_scales else None
                t, s = quantize_latent(self.lat[k].to(self.dev), s_in, self.quant_mode, self.scale_mode)
            if k == T.EMBED:
                self.tt, self.ts, self.wd = t, s, None
            else:
                self.mods[k].trits, self.mods[k].scales = t, s
        self.t = st["t"]
        with torch.no_grad():
            for n, p in self.floats:
                p.copy_(st["floats"][n].to(p.device))
        float_opt.load_state_dict(st["opt"])
        return st.get("meta", {})


class Telemetry:
    def __init__(self, q, every, ref_trits=None):
        self.every, self.q = every, q
        self.init = {k: (t.cpu(), s.cpu()) for k, (t, s) in self.snapshot(q).items()}
        self.ref = ref_trits
        self.reset()

    @staticmethod
    def snapshot(q):
        d = {k: (m.trits, m.scales) for k, m in q.mods.items()}
        d[T.EMBED] = (q.tt, q.ts)
        return d

    def reset(self):
        self.acc = {}

    def see(self, k, old_t, old_s, t, s):
        a = self.acc.setdefault(
            kind_of(k),
            dict(n=0, flip=0, signflip=0, d_init=0, sign_init=0, back=0, agree_ref=0, n_full=0, scale_ratio=0.0, groups=0, nnz_sum=0, nnz_g=0),
        )
        ch = old_t != t
        a["n"] += t.numel()
        a["flip"] += int(ch.sum())
        a["signflip"] += int(((old_t * t) < 0).sum())
        if self.q.t % self.every == 0:
            it, is_ = (x.to(t.device) for x in self.init[k])
            di = it != t
            a["n_full"] += t.numel()
            a["d_init"] += int(di.sum())
            a["sign_init"] += int(((it * t) < 0).sum())
            a["back"] += int((ch & ~di).sum())
            live = is_ != 0
            if live.any():
                a["scale_ratio"] += float((s[live] / is_[live]).sum())
                a["groups"] += int(live.sum())
                a["nnz_sum"] += int((t.view(-1, T.G)[live.view(-1)] != 0).sum())
                a["nnz_g"] += int(live.sum())
            if self.ref is not None:
                a["agree_ref"] += int((self.ref[k].to(t.device) == t).sum())

    def row(self):
        out = {}
        for kind, a in self.acc.items():
            r = dict(flip=a["flip"] / max(a["n"], 1), signflip=a["signflip"] / max(a["n"], 1))
            if a["n_full"]:
                r.update(
                    from_start=a["d_init"] / a["n_full"],
                    sign_from_start=a["sign_init"] / a["n_full"],
                    back_to_start=a["back"] / max(a["flip"], 1),
                    scale_over_start=a["scale_ratio"] / max(a["groups"], 1),
                    mean_nnz=a["nnz_sum"] / max(a["nnz_g"], 1),
                )
                if self.ref is not None:
                    r["agree_ref"] = a["agree_ref"] / a["n_full"]
            out[kind] = r
        self.reset()
        return out


def self_test():
    """CPU-only verification of STE latent + LSQ scale gradients, freeze_trits, anneal, and save/resume."""
    torch.manual_seed(123)
    blk = 128
    d = 256
    sign = torch.where(torch.randn(d) >= 0, 1.0, -1.0)
    w_raw = torch.randn(64, d) * 0.05
    w_rot = T.rotate(w_raw, sign, blk)
    t, s = quantize_latent(w_rot, None, "threshold", "recompute")

    # 1. Verify STE latent & LSQ scale gradients against FP64 autograd
    mod = TLinear(sign, blk, t.clone(), s.clone(), train_scales=True)
    x = torch.randn(4, 16, d)
    y = mod(x)
    loss = (y.float() ** 2).mean()
    loss.backward()

    # FP64 reference
    xr64 = T.fwht(x.double() * sign.double(), blk)
    s64 = s.double().clone().requires_grad_(True)
    L64 = w_rot.double().clone().requires_grad_(True)
    wq64 = (t.double().view(-1, T.G) * s64.view(-1, 1)).view(t.shape)
    w_ste64 = L64 + (wq64 - L64).detach() + (wq64 - wq64.detach())
    # Note: above gives d/dL = 1 and d/ds = t; verify directly:
    y64 = F.linear(xr64, w_ste64)
    loss64 = (y64 ** 2).mean()
    loss64.backward()

    err_g = float((mod.gacc.double() - L64.grad).norm() / L64.grad.norm())
    err_sg = float((mod.sgacc.double() - s64.grad).norm() / s64.grad.norm())
    print(f"CPU STE grad check: latent rel_err={err_g:.2e}  scale rel_err={err_sg:.2e}")
    assert err_g < 1e-5, f"latent grad mismatch: {err_g}"
    assert err_sg < 1e-5, f"scale grad mismatch: {err_sg}"

    # 2. Verify progressive annealing (lam=0 equals exact rotated FP, lam=1 equals quantized)
    mod.latent_ref = w_rot.clone()
    mod.lam = 0.0
    y_fp = mod(x)
    y_ref_fp = F.linear(x.float(), w_raw.float())
    err_fp = float((y_fp.detach() - y_ref_fp).norm() / y_ref_fp.norm())
    print(f"CPU anneal lam=0 vs unrotated FP linear rel_err={err_fp:.2e}")
    assert err_fp < 1e-5, f"anneal lam=0 mismatch: {err_fp}"

    # 3. Verify keep86_floor invariant: >= 86 non-zeros on every live group
    t_fl, s_fl = quantize_latent(w_rot, s * 0.7, "keep86_floor", "lsq")
    nnz_fl = (t_fl.view(-1, T.G) != 0).sum(dim=1)
    assert int(nnz_fl.min()) >= 86, f"keep86_floor violated: min nnz={int(nnz_fl.min())}"
    print(f"CPU keep86_floor nnz: min={int(nnz_fl.min())} max={int(nnz_fl.max())}")

    # 4. End-to-end 1-layer tiny Qwen3.5 CPU slice: verify freeze_trits, lsq update, and save/resume parity
    m1 = load_model(T.BASE_DIR, layers=1)
    v_small = 512
    w_e = m1.model.embed_tokens.weight.data[:v_small].clone()
    m1.model.embed_tokens = nn.Embedding.from_pretrained(w_e, freeze=False)
    m1.lm_head = nn.Linear(w_e.shape[1], v_small, bias=False)
    m1.lm_head.weight = m1.model.embed_tokens.weight
    signs, b_real = T.signs_for_model(T.BASE_DIR, blk=T.DEFAULT_HADAMARD_BLOCK, seed=0)

    q = Qat(m1, signs, b_real, amp=False, dev="cpu", pin=False, quant_mode="threshold", scale_mode="lsq")
    fopt = torch.optim.Adam([p for _, p in q.floats], lr=1e-4)
    ids = [10, 20, 30, 40, 50, 60, 70, 80]

    # Step 1 with freeze_trits=True: trits & latents must not move; scales & floats must move
    q.set_stage(freeze_trits=True, lam=1.0)
    lat_before = {k: v.clone() for k, v in q.lat.items()}
    s_before = {k: v.clone() for k, v in q.slat.items()}
    q.step(3, ids, chunk=32)
    q.update(5, 1e-4, 3e-5, fopt, lr_scale=1e-3, clip=0.0)
    lat_diff = max(float((q.lat[k] - lat_before[k]).abs().max()) for k in q.lat)
    s_diff = max(float((q.slat[k] - s_before[k]).abs().max()) for k in q.slat)
    print(f"CPU freeze_trits check: max_lat_diff={lat_diff:.2e}  max_scale_diff={s_diff:.2e}")
    assert lat_diff == 0.0 and s_diff > 0.0, "freeze_trits failed"

    # Step 2 save/resume parity
    state_path = os.path.join(HERE, "_selftest_state.pt")
    q.set_stage(freeze_trits=False, lam=1.0)
    q.save_state(state_path, fopt, meta={"conv": 1})
    q.step(3, ids, chunk=32)
    q.update(5, 1e-4, 3e-5, fopt, lr_scale=1e-3, clip=1.0)
    after_a = {k: v.clone() for k, v in q.lat.items()}
    s_after_a = {k: v.clone() for k, v in q.slat.items()}

    m2 = load_model(T.BASE_DIR, layers=1)
    w_e2 = m2.model.embed_tokens.weight.data[:v_small].clone()
    m2.model.embed_tokens = nn.Embedding.from_pretrained(w_e2, freeze=False)
    m2.lm_head = nn.Linear(w_e2.shape[1], v_small, bias=False)
    m2.lm_head.weight = m2.model.embed_tokens.weight
    q2 = Qat(m2, signs, b_real, amp=False, dev="cpu", pin=False, quant_mode="threshold", scale_mode="lsq")
    fopt2 = torch.optim.Adam([p for _, p in q2.floats], lr=1e-4)
    meta = q2.load_state(state_path, fopt2)
    os.remove(state_path)
    assert meta["conv"] == 1
    q2.set_stage(freeze_trits=False, lam=1.0)
    q2.step(3, ids, chunk=32)
    q2.update(5, 1e-4, 3e-5, fopt2, lr_scale=1e-3, clip=1.0)

    max_res_lat = max(float((q2.lat[k] - after_a[k]).abs().max()) for k in q2.lat)
    max_res_s = max(float((q2.slat[k] - s_after_a[k]).abs().max()) for k in q2.slat)
    print(f"CPU resume parity check: max_lat_diff={max_res_lat:.2e}  max_scale_diff={max_res_s:.2e}")
    assert max_res_lat < 1e-6 and max_res_s < 1e-6, "resume parity failed"
    print("qat.py CPU self-test PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--init", default=T.BASE_DIR, help="Hugging Face checkpoint whose weights become the latents")
    ap.add_argument("--init-rotated", action="store_true", help="set when --init is already rotated (e.g., ptq_gptq output)")
    ap.add_argument("--init-continuous-from", default="", help="optional FP BF16 dir whose rotated weights fill PTQ bins when --init-rotated is set")
    ap.add_argument("--out", default="")
    ap.add_argument("--tokens", type=float, default=3e6)
    ap.add_argument("--hours", type=float, default=2.3)
    ap.add_argument("--maxlen", type=int, default=8192)
    ap.add_argument("--maxscored", type=int, default=0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--lr-table", type=float, default=1e-5)
    ap.add_argument("--lr-scale", type=float, default=1e-4)
    ap.add_argument("--lr-float", type=float, default=1e-5)
    ap.add_argument("--schedule", choices=("cosine", "flat"), default="cosine")
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--quant-mode", choices=("threshold", "keep86", "keep86_floor"), default="threshold")
    ap.add_argument("--scale-mode", choices=("lsq", "recompute"), default="lsq")
    ap.add_argument("--freeze-trits-steps", type=int, default=0, help="updates to tune only scales+floats before unfreezing trits")
    ap.add_argument("--anneal-steps", type=int, default=0, help="updates to ramp quantization lambda from 0 to 1")
    ap.add_argument("--rows", type=int, default=2500)
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--ce", type=float, default=1.0, help="weight of cross-entropy on the text")
    ap.add_argument("--kl", type=float, default=0.0, help="weight of KL from teacher")
    ap.add_argument("--teacher", default="", help="directory written by teach.py")
    ap.add_argument("--live-teacher", default="", help="HF checkpoint directory for live BF16 teacher KL")
    ap.add_argument("--heldout", default="", help="convs.txt file for periodic held-out perplexity")
    ap.add_argument("--heldout-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=0, help="save resumable state every N updates")
    ap.add_argument("--resume", default="", help="path to saved state.pt to resume from")
    ap.add_argument("--telemetry", type=int, default=10)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--max-updates", type=int, default=0, help="stop after this many updates (0: no limit)")
    ap.add_argument("--no-export", action="store_true")
    ap.add_argument("--force", action="store_true", help="ignore preflight checks")
    ap.add_argument("--hadamard-block", type=int, default=T.DEFAULT_HADAMARD_BLOCK)
    ap.add_argument("--sign-seed", type=int, default=0)
    ap.add_argument("--signs-file", default="", help="optional checkpoint dir or GGUF with Hadamard signs; empty auto-loads manifest or generates seeded signs")
    ap.add_argument("--bench", type=int, default=0, help="run this many conversations, longest first, with one update, and exit")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    import data as D

    torch.manual_seed(a.seed)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    data = D.load(a.rows, a.seed, a.maxlen, a.maxscored)
    heldout_convs = D.read_convs(a.heldout) if a.heldout else None
    if a.signs_file:
        signs, blk = (
            T.load_manifest_signs(a.signs_file)
            if os.path.isdir(a.signs_file)
            else T.read_signs(a.signs_file)
        )
    else:
        signs, blk = T.signs_for_model(a.init, blk=a.hadamard_block, seed=a.sign_seed)
    ref = None

    q = Qat(
        load_model(a.init),
        signs,
        blk,
        amp=not a.no_amp,
        dev=a.device,
        quant_mode=a.quant_mode,
        scale_mode=a.scale_mode,
        init_rotated=a.init_rotated,
        continuous_src=a.init_continuous_from or None,
    )
    fopt = torch.optim.Adam([p for n, p in q.floats], lr=a.lr_float, betas=(0.9, 0.999), weight_decay=0.0)
    tel = Telemetry(q, a.telemetry, ref)

    teacher = None
    live_teacher = None
    if a.teacher:
        idx = json.load(open(os.path.join(a.teacher, "index.json")))
        assert idx["rows"] == a.rows and idx["seed"] == a.seed and idx["maxlen"] == a.maxlen and idx["maxscored"] == a.maxscored
        hs = np.memmap(os.path.join(a.teacher, "hidden.f16"), dtype=np.float16, mode="r").reshape(-1, q.hidden)
        from safetensors import safe_open
        with safe_open(os.path.join(idx["teacher"], "model.safetensors"), "pt") as f:
            head = f.get_tensor(T.EMBED).float().to(q.dev)
        teacher = (idx["spans"], hs, head)
    elif a.live_teacher:
        from transformers import AutoModelForCausalLM
        live_teacher = AutoModelForCausalLM.from_pretrained(a.live_teacher, dtype=torch.bfloat16).to(q.dev).eval()
        for p in live_teacher.parameters():
            p.requires_grad_(False)

    start_conv = 0
    seen = 0
    if a.resume:
        meta = q.load_state(a.resume, fopt)
        start_conv = int(meta.get("conv", 0))
        seen = int(meta.get("seen", 0))
        print(f"resumed from {a.resume}: update={q.t} conv={start_conv} seen={seen}", flush=True)

    print(
        f"ternary tensors {len(q.lat)}, latent weights {sum(x.numel() for x in q.lat.values())}, "
        f"float tensors {len(q.floats)} ({sum(p.numel() for n, p in q.floats)} vals), "
        f"quant={a.quant_mode} scale={a.scale_mode} init_rotated={a.init_rotated}",
        flush=True,
    )

    def one(k):
        npr, ids = data[k]
        th = None
        if teacher:
            o, n = teacher[0][k]
            assert n == len(ids) - npr
            th = (torch.from_numpy(np.ascontiguousarray(teacher[1][o:o + n])), teacher[2])
        elif live_teacher is not None:
            with torch.no_grad():
                x_t = torch.tensor(ids, device=q.dev)[None]
                h_t = live_teacher.model(input_ids=x_t).last_hidden_state[0, npr - 1:len(ids) - 1].detach()
                head_t = live_teacher.model.embed_tokens.weight.detach()
            th = (h_t, head_t)
        return q.step(npr, ids, th, a.ce, a.kl, chunk=a.chunk)

    if a.bench:
        order = sorted(range(len(data) if not teacher else len(teacher[0])), key=lambda k: -len(data[k][1]))[:a.bench]
        for k in order:
            if q.dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            ce, kl = one(k)
            if q.dev.type == "cuda":
                torch.cuda.synchronize()
            n = len(data[k][1]) - data[k][0]
            dt = time.time() - t0
            peak = (torch.cuda.max_memory_allocated() / 2 ** 30) if q.dev.type == "cuda" else 0.0
            print(f"len {len(data[k][1])} ce {ce / n:.4f} kl {kl / n:.4f} {dt:.2f}s {len(data[k][1]) / dt:.0f} tok/s peak {peak:.1f} GB", flush=True)
        t0 = time.time()
        norm = q.update(sum(len(data[k][1]) - data[k][0] for k in order), a.lr, a.lr_table, fopt, lr_scale=a.lr_scale, clip=a.clip, telem=tel)
        if q.dev.type == "cuda":
            torch.cuda.synchronize()
        print(f"update {time.time() - t0:.2f}s grad norm {norm:.3f}", flush=True)
        print(json.dumps(tel.row()), flush=True)
        return

    os.makedirs(a.out, exist_ok=True)
    mode_log = "a" if a.resume else "w"
    log = open(os.path.join(a.out, "train-log.tsv"), mode_log)
    tlog = open(os.path.join(a.out, "telemetry.jsonl"), mode_log)
    hlog = open(os.path.join(a.out, "heldout.tsv"), mode_log) if heldout_convs else None

    t0, ce_s, kl_s, n_s = time.time(), 0.0, 0.0, 0
    limit = len(data) if not teacher else len(teacher[0])
    last_k = start_conv
    for k in range(start_conv, limit):
        frac = max(seen / a.tokens, (time.time() - t0) / (a.hours * 3600))
        if frac >= 1.0 or (a.max_updates and q.t >= a.max_updates):
            break
        # Stage controls (freeze trits warmup / progressive quantization ramp)
        freeze_now = (a.freeze_trits_steps > 0) and (q.t < a.freeze_trits_steps)
        lam_now = min(1.0, (q.t + 1) / a.anneal_steps) if a.anneal_steps > 0 else 1.0
        q.set_stage(freeze_trits=freeze_now, lam=lam_now)

        n = len(data[k][1]) - data[k][0]
        ce, kl = one(k)
        ce_s += ce
        kl_s += kl
        n_s += n
        seen += n
        last_k = k + 1

        if (k + 1) % a.accum == 0:
            warm_mult = min(1.0, (q.t + 1) / max(a.warmup, 1))
            decay_mult = 1.0 if a.schedule == "flat" else 0.5 * (1.0 + math.cos(math.pi * min(frac, 1.0)))
            sc = warm_mult * decay_mult
            for gr in fopt.param_groups:
                gr["lr"] = a.lr_float * sc
            norm = q.update(n_s, a.lr * sc, a.lr_table * sc, fopt, lr_scale=a.lr_scale * sc, clip=a.clip, telem=tel)
            el = time.time() - t0
            log.write(f"{q.t}\t{k + 1}\t{seen}\t{el:.0f}\t{ce_s / n_s:.4f}\t{kl_s / n_s:.4f}\t{sc:.4f}\t{norm:.4f}\n")
            log.flush()
            row = tel.row()
            if q.t % a.telemetry == 0:
                tlog.write(json.dumps(dict(update=q.t, tokens=seen, lam=lam_now, freeze=freeze_now, kinds=row)) + "\n")
                tlog.flush()
                up = row.get("up_proj", {})
                print(
                    f"update {q.t} conv {k + 1} tokens {seen} {el / 60:.1f} min ce {ce_s / n_s:.4f} kl {kl_s / n_s:.4f} "
                    f"grad {norm:.2f} lr x{sc:.3f} {seen / max(el, 1e-3):.0f} tok/s | "
                    f"up_proj flip {up.get('flip', 0):.5f} from_start {up.get('from_start', float('nan')):.4f} "
                    f"nnz {up.get('mean_nnz', float('nan')):.1f}",
                    flush=True,
                )
            if heldout_convs and a.heldout_every and (q.t % a.heldout_every == 0):
                htok, hce, hppl = q.eval_heldout(heldout_convs, chunk=a.chunk)
                print(f"heldout at update {q.t}: {htok} tokens, cross-entropy {hce:.4f}, perplexity {hppl:.3f}", flush=True)
                hlog.write(f"{q.t}\t{seen}\t{htok}\t{hce:.6f}\t{hppl:.4f}\n")
                hlog.flush()
            if a.save_every and (q.t % a.save_every == 0):
                q.save_state(os.path.join(a.out, "state.pt"), fopt, meta=dict(conv=k + 1, seen=seen))
                print(f"saved state at update {q.t}", flush=True)
            ce_s, kl_s, n_s = 0.0, 0.0, 0

    print(f"stopped: {q.t} updates, {last_k} conversations, {seen} scored tokens, {(time.time() - t0) / 3600:.2f} h", flush=True)
    if a.save_every:
        q.save_state(os.path.join(a.out, "state.pt"), fopt, meta=dict(conv=last_k, seen=seen))
    if a.no_export:
        return
    q.export(os.path.join(a.out, "ckpt"), signs, src=T.BASE_DIR if a.init_rotated else a.init)
    print("exported", os.path.join(a.out, "ckpt"), flush=True)


if __name__ == "__main__":
    main()
