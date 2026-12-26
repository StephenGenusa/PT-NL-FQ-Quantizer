# Phase A1: Rotated-basis ternary GPTQ / two-sided Kronecker LDLQ + optimal FP16 scale solver for PTQ1_0.
#
# Collects layer-by-layer input Hessians H_in = E[x_r^T x_r] in the Hadamard-rotated basis,
# optionally computes single-pass sampled-label Fisher H_out = E[g_y g_y^T] (--twosided),
# runs block-128 GPTQ or exact two-sided Kronecker LDLQ with optimal ternary scales (or keep-86),
# and writes a snapped rotated FP32 checkpoint + hadamard_packing.json ready for pack.sh.
#
# Single-pass reverse Cholesky, live-only Hessian prep, two-sided Kronecker LDLQ,
# sampled-label Fisher H_out, and activation-weighted gamma_H energy-preserving scales
# adapted from FITQ by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0 License).
#
#   CPU self-test:
#     CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/ptq_gptq.py --self-test
#   1-layer real Qwen3.5-2B CPU two-sided check:
#     CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/ptq_gptq.py --test-real-layer
#   Full 2B run (GPU or CPU):
#     .venv/bin/python encoders/prismml/ptq_gptq.py --out "$QUANT_WORK_ROOT/track_a/ptq-gptq" --twosided --device cuda
import argparse
import math
import os
import shutil
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tern as T


def fit_ternary_group(w_g, mode="optimal", iters=4):
    """Per-row optimal ternary quantization of one group of G=128 rotated weights.
    Returns (trits int8 [rows, G], scales fp32 [rows] already rounded to fp16)."""
    if mode == "keep86":
        t, s = T.keep86(w_g)
        return t, s.squeeze(1)

    # Optimal free-ternary: minimize ||w - s * t||_2^2 over t in {-1, 0, +1}, s >= 0.
    # Vectorized grid init over alpha * mean(|w|) avoids local minima, then alternating LSQ.
    a = w_g.abs()
    amax = a.amax(dim=1)
    live = amax >= T.DEAD
    mean_a = a.mean(dim=1, keepdim=True).clamp_min(1e-12)
    alphas = torch.linspace(0.6, 1.8, 13, device=w_g.device, dtype=w_g.dtype)
    best_err = torch.full((w_g.shape[0],), float("inf"), device=w_g.device, dtype=w_g.dtype)
    best_s = torch.zeros(w_g.shape[0], device=w_g.device, dtype=w_g.dtype)

    for alpha in alphas:
        s0 = (alpha * mean_a).squeeze(1)
        t0 = torch.clamp(torch.round(w_g / s0.unsqueeze(1)), -1.0, 1.0)
        nnz = t0.abs().sum(dim=1)
        s1 = torch.where(nnz > 0, (w_g * t0).sum(dim=1) / nnz.clamp_min(1.0), torch.zeros_like(s0))
        err = (w_g - s1.unsqueeze(1) * t0).pow(2).sum(dim=1)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_s = torch.where(better, s1, best_s)

    s = best_s
    for _ in range(iters):
        t = torch.clamp(torch.round(w_g / s.clamp_min(1e-12).unsqueeze(1)), -1.0, 1.0)
        nnz = t.abs().sum(dim=1)
        s = torch.where(nnz > 0, (w_g * t).sum(dim=1) / nnz.clamp_min(1.0), torch.zeros_like(s))

    s = s.half().float()
    s = torch.where(live, s, torch.zeros_like(s))
    t = torch.where(
        (s > 0).unsqueeze(1),
        torch.clamp(torch.round(w_g / s.clamp_min(1e-12).unsqueeze(1)), -1.0, 1.0),
        torch.zeros_like(w_g),
    ).to(torch.int8)
    # Zero out groups whose rounded trits are all zero
    s = torch.where((t != 0).any(dim=1), s, torch.zeros_like(s))
    return t, s


def prepare_hessian(H, damp=0.01):
    """Symmetrize H, decouple dead channels (diag <= 0), normalize by live-only mean diag, add relative damping."""
    Hd = H.double().clone()
    Hd = (Hd + Hd.T).mul_(0.5)
    diag = torch.diagonal(Hd)
    dead = diag <= 0
    live = ~dead
    if bool(dead.any()):
        Hd[dead, :] = 0.0
        Hd[:, dead] = 0.0
    mean_live = float(diag[live].mean().item()) if bool(live.any()) else 1.0
    if mean_live > 0:
        Hd.div_(mean_live)
    if bool(dead.any()):
        Hd[dead, dead] = 1.0
    Hd.diagonal().add_(damp)
    return Hd, dead


def _hinv_onepass_fp64(Hd):
    """Single-pass FP64 reverse Cholesky + triangular solve: U = J @ inv(chol(J H J)) @ J.
    Mathematically identical to upper Cholesky of H^-1 (~2x faster than 3-pass chol->inv->chol)."""
    n = Hd.shape[0]
    Hrev = Hd.flip(-2, -1)
    Lrev = torch.linalg.cholesky(Hrev)
    eye = torch.eye(n, dtype=torch.float64, device=Hd.device)
    Urev = torch.linalg.solve_triangular(Lrev, eye, upper=False)
    return Urev.flip(-2, -1)


def cholesky_hinv(H, damp=0.01):
    """Compute upper-triangular Cholesky factor U of H^{-1} (H^{-1} = U^T U) in FP64 with adaptive damping."""
    n = H.shape[0]
    d = damp
    for _ in range(8):
        Hd, dead = prepare_hessian(H, damp=d)
        try:
            U = _hinv_onepass_fp64(Hd)
            return U.float(), dead
        except RuntimeError:
            d *= 4.0
    _, dead = prepare_hessian(H, damp=damp)
    return torch.eye(n, dtype=torch.float32, device=H.device), dead


def _gptq_rows_precomputed(W_in, H_f32, Hinv_u, mode="optimal", h_scale_refit=True):
    """Run column-wise block-128 ternary GPTQ on W_in [rows, n_in] given precomputed Hinv_u."""
    dev = W_in.device
    n_out, n_in = W_in.shape
    n_groups = n_in // T.G
    W = W_in.float().clone()
    trits = torch.zeros((n_out, n_in), dtype=torch.int8, device=dev)
    scales = torch.zeros((n_out, n_groups), dtype=torch.float32, device=dev)

    for g in range(n_groups):
        i0 = g * T.G
        i1 = i0 + T.G
        W_g = W[:, i0:i1].clone()
        W_g_orig = W_g.clone()

        row_live = W_g.abs().amax(dim=1) >= T.DEAD
        _, s_g = fit_ternary_group(W_g, mode=mode)
        s_g = torch.where(row_live, s_g, torch.zeros_like(s_g))

        L_gg = Hinv_u[i0:i1, i0:i1]
        Err = torch.zeros_like(W_g)
        t_g = torch.zeros((n_out, T.G), dtype=torch.int8, device=dev)

        if mode == "keep86":
            for j in range(T.G):
                w_j = W_g[:, j]
                d_j = L_gg[j, j]
                q_t = torch.where(s_g > 0, torch.clamp(torch.round(w_j / s_g.clamp_min(1e-12)), -1.0, 1.0), torch.zeros_like(w_j))
                q_j = q_t * s_g
                err_j = (w_j - q_j) / d_j
                Err[:, j] = err_j
                if j + 1 < T.G:
                    W_g[:, j + 1:] -= err_j.unsqueeze(1) * L_gg[j, j + 1:].unsqueeze(0)
            t_g, s_g_2d = T.keep86(W_g)
            s_g = torch.where(row_live, s_g_2d.squeeze(1), torch.zeros_like(s_g))
            t_g = torch.where((s_g > 0).unsqueeze(1), t_g, torch.zeros_like(t_g))
            if i1 < n_in:
                Q_g = t_g.float() * s_g.unsqueeze(1)
                Err = torch.linalg.solve_triangular(L_gg.T, (W_g_orig - Q_g).T, upper=False).T
        else:
            for j in range(T.G):
                w_j = W_g[:, j]
                d_j = L_gg[j, j]
                q_t = torch.where(s_g > 0, torch.clamp(torch.round(w_j / s_g.clamp_min(1e-12)), -1.0, 1.0), torch.zeros_like(w_j))
                q_j = q_t * s_g
                t_g[:, j] = q_t.to(torch.int8)
                err_j = (w_j - q_j) / d_j
                Err[:, j] = err_j
                if j + 1 < T.G:
                    W_g[:, j + 1:] -= err_j.unsqueeze(1) * L_gg[j, j + 1:].unsqueeze(0)

            if h_scale_refit:
                H_gg = H_f32[i0:i1, i0:i1]
                tf = t_g.float()
                Ht = tf @ H_gg
                num = (W_g_orig * Ht).sum(dim=1)
                den = (tf * Ht).sum(dim=1)
                s_new = torch.where((den > 1e-12) & (num > 0) & row_live, num / den.clamp_min(1e-12), s_g)
                s_new = s_new.half().float()
                s_new = torch.where((t_g != 0).any(dim=1) & row_live, s_new, torch.zeros_like(s_new))
                diff_old = W_g_orig - tf * s_g.unsqueeze(1)
                diff_new = W_g_orig - tf * s_new.unsqueeze(1)
                err_old = ((diff_old @ H_gg) * diff_old).sum(dim=1)
                err_new = ((diff_new @ H_gg) * diff_new).sum(dim=1)
                s_g = torch.where(err_new <= err_old, s_new, s_g)
                if i1 < n_in:
                    Q_g = tf * s_g.unsqueeze(1)
                    Err = torch.linalg.solve_triangular(L_gg.T, (W_g_orig - Q_g).T, upper=False).T

        trits[:, i0:i1] = t_g
        scales[:, g] = s_g
        if i1 < n_in:
            W[:, i1:] -= Err @ Hinv_u[i0:i1, i1:]

    return trits, scales


@torch.no_grad()
def apply_energy_preserving_scales(w_rot, trits, scales, H=None, *, mode="h", max_gamma=1.50):
    """Undo least-squares amplitude shrinkage by scaling live FP16 group scales by
    gamma = clamp(sqrt(E_W / E_Q), 1.0, max_gamma) in activation space H (mode='h') or Frobenius space (mode='frob').
    Adapted from FITQ 2.0.1 by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0 License).
    Returns (scales_out fp32-snapped-to-fp16, gamma_applied float)."""
    eff_mode = str(mode or "off").strip().lower()
    if eff_mode in ("off", "0", "false", "no", "none"):
        return scales, 1.0
    q_rot = T.dense(trits, scales)
    if eff_mode in ("h", "hessian", "1", "true", "on") and H is not None:
        Hd = H.to(device=w_rot.device, dtype=torch.float64)
        Hd = (Hd + Hd.T).mul_(0.5)
        wd = w_rot.double()
        qd = q_rot.double()
        e_w = float(((wd @ Hd) * wd).sum().item())
        e_q = float(((qd @ Hd) * qd).sum().item())
    else:
        e_w = float(w_rot.double().pow(2).sum().item())
        e_q = float(q_rot.double().pow(2).sum().item())
    if not (math.isfinite(e_w) and math.isfinite(e_q) and e_w > 0.0 and e_q > 0.0):
        return scales, 1.0
    g = math.sqrt(e_w / e_q)
    if not math.isfinite(g) or g <= 1.0:
        return scales, 1.0
    gamma = min(float(max_gamma), g)
    f16_max = float(torch.finfo(torch.float16).max)
    live = (scales > 0.0) & torch.isfinite(scales)
    s_cand = (scales.double() * gamma).clamp(max=f16_max).half().float()
    scales_out = torch.where(live, s_cand, scales)
    return scales_out, gamma


def gptq_ternary(w_rot, H, mode="optimal", damp=0.01, h_scale_refit=True, energy_preserve="off", max_gamma=1.50):
    """One-sided rotated-basis block-128 ternary GPTQ on w_rot [n_out, n_in] with H [n_in, n_in]."""
    dev = w_rot.device
    assert w_rot.shape[1] % T.G == 0
    H_dev = H.to(dev)
    Hinv_u, dead_cols = cholesky_hinv(H_dev, damp=damp)
    W = w_rot.float().clone()
    if bool(dead_cols.any()):
        W[:, dead_cols] = 0.0
    trits, scales = _gptq_rows_precomputed(W, H_dev.float(), Hinv_u, mode=mode, h_scale_refit=h_scale_refit)
    if str(energy_preserve or "off").strip().lower() not in ("off", "0", "false", "no", "none"):
        scales, _ = apply_energy_preserving_scales(
            W, trits, scales, H=H_dev, mode=energy_preserve, max_gamma=max_gamma,
        )
    return trits, scales


def _gptq_tile_batch(W_b, H_b, L_b, mode="optimal", h_scale_refit=True):
    """Batched block-128 column GPTQ over B tiles of shape [B, tr, 128] with per-tile L_b [B, 128, 128] and H_b [B, 128, 128]."""
    B, tr, G = W_b.shape
    dev = W_b.device
    W_cur = W_b.clone()
    W_orig = W_b.clone()
    flat = W_cur.reshape(B * tr, G)
    row_live = flat.abs().amax(dim=1) >= T.DEAD
    _, s_flat = fit_ternary_group(flat, mode=mode)
    s_g = torch.where(row_live, s_flat, torch.zeros_like(s_flat)).reshape(B, tr)
    row_live_b = row_live.reshape(B, tr)
    t_g = torch.zeros((B, tr, G), dtype=torch.int8, device=dev)

    if mode == "keep86":
        for j in range(G):
            w_j = W_cur[:, :, j]
            d_j = L_b[:, j, j].unsqueeze(1)
            q_t = torch.where(s_g > 0, torch.clamp(torch.round(w_j / s_g.clamp_min(1e-12)), -1.0, 1.0), torch.zeros_like(w_j))
            err_j = (w_j - q_t * s_g) / d_j
            if j + 1 < G:
                W_cur[:, :, j + 1:] -= err_j.unsqueeze(2) * L_b[:, j, j + 1:].unsqueeze(1)
        t_flat, s_flat2 = T.keep86(W_cur.reshape(B * tr, G))
        s_g = torch.where(row_live, s_flat2.squeeze(1), torch.zeros_like(s_flat)).reshape(B, tr)
        t_g = torch.where((s_g > 0).unsqueeze(2), t_flat.reshape(B, tr, G), torch.zeros_like(t_g))
    else:
        for j in range(G):
            w_j = W_cur[:, :, j]
            d_j = L_b[:, j, j].unsqueeze(1)
            q_t = torch.where(s_g > 0, torch.clamp(torch.round(w_j / s_g.clamp_min(1e-12)), -1.0, 1.0), torch.zeros_like(w_j))
            t_g[:, :, j] = q_t.to(torch.int8)
            err_j = (w_j - q_t * s_g) / d_j
            if j + 1 < G:
                W_cur[:, :, j + 1:] -= err_j.unsqueeze(2) * L_b[:, j, j + 1:].unsqueeze(1)
        if h_scale_refit:
            tf = t_g.float()
            Ht = torch.bmm(tf, H_b)
            num = (W_orig * Ht).sum(dim=2)
            den = (tf * Ht).sum(dim=2)
            s_new = torch.where((den > 1e-12) & (num > 0) & row_live_b, num / den.clamp_min(1e-12), s_g)
            s_new = s_new.half().float()
            s_new = torch.where((t_g != 0).any(dim=2) & row_live_b, s_new, torch.zeros_like(s_new))
            diff_old = W_orig - tf * s_g.unsqueeze(2)
            diff_new = W_orig - tf * s_new.unsqueeze(2)
            err_old = (torch.bmm(diff_old, H_b) * diff_old).sum(dim=2)
            err_new = (torch.bmm(diff_new, H_b) * diff_new).sum(dim=2)
            s_g = torch.where(err_new <= err_old, s_new, s_g)

    Q_b = t_g.float() * s_g.unsqueeze(2)
    return t_g, s_g, Q_b


def gptq_ternary_twosided(
    w_rot, H_in, H_out, mode="optimal", damp_in=0.01, damp_out=0.01, h_scale_refit=True,
    row_block=16, energy_preserve="off", max_gamma=1.50,
):
    """Anti-diagonal wavefront two-sided Kronecker ternary LDLQ minimizing tr(H_out (W - Q) H_in (W - Q)^T).
    With H_in^-1 = U_in^T U_in and H_out^-1 = U_out^T U_out, tiles (r, c) on anti-diagonal r + c = d are independent."""
    dev = w_rot.device
    n_out, n_in = w_rot.shape
    assert n_in % T.G == 0 and H_out.shape == (n_out, n_out)

    Hin_dev = H_in.to(dev)
    Hout_dev = H_out.to(dev)
    U_in, dead_cols = cholesky_hinv(Hin_dev, damp=damp_in)
    U_out, _ = cholesky_hinv(Hout_dev, damp=damp_out)
    H_in_f32 = Hin_dev.float()

    W = w_rot.float().clone()
    if bool(dead_cols.any()):
        W[:, dead_cols] = 0.0

    nc = n_in // T.G
    # Pick largest row_block dividing n_out (fall back cleanly if n_out not divisible)
    tr = row_block
    while tr > 1 and (n_out % tr) != 0:
        tr //= 2
    nr = n_out // tr

    # Pre-slice diagonal blocks of U_in, H_in, and U_out for batched wavefront lookup
    U_in_diag = torch.stack([U_in[c * T.G:(c + 1) * T.G, c * T.G:(c + 1) * T.G] for c in range(nc)], dim=0)
    H_in_diag = torch.stack([H_in_f32[c * T.G:(c + 1) * T.G, c * T.G:(c + 1) * T.G] for c in range(nc)], dim=0)
    U_out_diag = torch.stack([U_out[r * tr:(r + 1) * tr, r * tr:(r + 1) * tr] for r in range(nr)], dim=0)

    F_buf = torch.zeros_like(W)
    trits = torch.zeros((n_out, n_in), dtype=torch.int8, device=dev)
    scales = torch.zeros((n_out, nc), dtype=torch.float32, device=dev)

    for diag in range(nr + nc - 1):
        r_lo = max(0, diag - (nc - 1))
        r_hi = min(nr - 1, diag)
        rs = list(range(r_lo, r_hi + 1))
        cs = [diag - r for r in rs]
        B = len(rs)

        # Gather all independent target tiles X_rc = W_rc - F_rc on this anti-diagonal
        X_tiles = torch.stack([W[r * tr:(r + 1) * tr, c * T.G:(c + 1) * T.G] - F_buf[r * tr:(r + 1) * tr, c * T.G:(c + 1) * T.G] for r, c in zip(rs, cs)], dim=0)
        c_idx = torch.tensor(cs, dtype=torch.long, device=dev)
        r_idx = torch.tensor(rs, dtype=torch.long, device=dev)
        L_b = U_in_diag.index_select(0, c_idx)
        H_b = H_in_diag.index_select(0, c_idx)
        Uo_b = U_out_diag.index_select(0, r_idx)

        t_b, s_b, Q_b = _gptq_tile_batch(X_tiles, H_b, L_b, mode=mode, h_scale_refit=h_scale_refit)
        D_b = X_tiles - Q_b  # [B, tr, G]

        # Exact normalized tile error: E_rc = (U_out[r,r]^T)^-1 D_rc U_in[c,c]^-1
        tmp = torch.linalg.solve_triangular(Uo_b.transpose(-1, -2), D_b, upper=False)
        E_b = torch.linalg.solve_triangular(L_b.transpose(-1, -2), tmp.transpose(-1, -2), upper=False).transpose(-1, -2)

        for idx_i, (r, c) in enumerate(zip(rs, cs)):
            r0, r1 = r * tr, (r + 1) * tr
            c0, c1 = c * T.G, (c + 1) * T.G
            trits[r0:r1, c0:c1] = t_b[idx_i]
            scales[r0:r1, c] = s_b[idx_i]
            if r1 < n_out or c1 < n_in:
                EU = E_b[idx_i] @ U_in[c0:c1, c0:]  # [tr, n_in - c0]
                if c1 < n_in:
                    F_buf[r0:r1, c1:].addmm_(Uo_b[idx_i].T, EU[:, T.G:])
                if r1 < n_out:
                    F_buf[r1:, c0:].addmm_(U_out[r0:r1, r1:].T, EU)

    if str(energy_preserve or "off").strip().lower() not in ("off", "0", "false", "no", "none"):
        scales, _ = apply_energy_preserving_scales(
            W, trits, scales, H=Hin_dev, mode=energy_preserve, max_gamma=max_gamma,
        )
    return trits, scales


def load_calib_seqs(convs_path, max_seqs, max_len, seqs_pt=""):
    if seqs_pt:
        payload = torch.load(seqs_pt, map_location="cpu", weights_only=True)
        ids = payload["input_ids"] if isinstance(payload, dict) else payload
        valid = payload.get("valid_mask") if isinstance(payload, dict) else None
        seqs = []
        for i in range(min(int(ids.shape[0]), max_seqs)):
            row = ids[i]
            if valid is not None:
                row = row[valid[i].bool()]
            seqs.append(row[:max_len].tolist())
        return seqs
    import data as D
    if convs_path:
        raw = D.read_convs(convs_path)
        seqs = [ids[:max_len] for _, _, ids in raw[:max_seqs]]
    else:
        raw = D.load(max(max_seqs * 2, 64), seed=20261204, maxlen=max_len, quiet=True)
        seqs = [ids[:max_len] for _, ids in raw[:max_seqs]]
    return seqs


def _drop_pos0(x, skip_pos0):
    if skip_pos0 and x.ndim == 3 and x.shape[1] > 1:
        return x[:, 1:, :]
    return x


@torch.no_grad()
def sampled_grad(logits, gen_seed, grad_block=4096):
    """Unbiased Fisher logit gradient: softmax(logits) - one_hot(y), y ~ softmax(logits)."""
    T_len, dev = logits.shape[0], logits.device
    gen = torch.Generator(device=dev).manual_seed(int(gen_seed))
    out_g = torch.empty_like(logits)
    ce_sum = 0.0
    for b0 in range(0, T_len, grad_block):
        b1 = min(T_len, b0 + grad_block)
        probs = torch.softmax(logits[b0:b1].float(), dim=-1)
        y = torch.multinomial(probs, 1, generator=gen)[:, 0]
        ar = torch.arange(probs.shape[0], device=dev)
        ce_sum += float(-torch.log(probs[ar, y].clamp_min(1e-30)).sum().item())
        probs[ar, y] -= 1.0
        out_g[b0:b1] = probs.to(logits.dtype)
    return out_g, ce_sum


def _head_sampled_grads(hiddens_final, norm, lm_head_weight, dev, seed=0, grad_block=4096):
    """Compute dL/dh_final on CPU via sampled-label Fisher at the output head."""
    norm = norm.to(dev)
    for p in norm.parameters():
        p.requires_grad_(False)
    head_w = lm_head_weight.to(dev).float()
    grads_out = []
    tot_ce = 0.0
    tot_tok = 0
    for r, h_cpu in enumerate(hiddens_final):
        x = h_cpu.to(dev).float().detach().requires_grad_(True)
        with torch.enable_grad():
            hn = norm(x)
            # Compute head gradient in token blocks to keep peak VRAM small on 150k+ vocab
            g_hn = torch.empty_like(hn)
            T_len = hn.shape[0]
            for b0 in range(0, T_len, grad_block):
                b1 = min(T_len, b0 + grad_block)
                logits = F.linear(hn[b0:b1].detach(), head_w)
                g_log, ce_b = sampled_grad(logits, gen_seed=seed * 1000003 + r * 997 + b0, grad_block=grad_block)
                g_hn[b0:b1] = g_log @ head_w
                tot_ce += ce_b
                tot_tok += b1 - b0
            (g_x,) = torch.autograd.grad(hn, x, grad_outputs=g_hn)
        grads_out.append(g_x.detach().to(torch.bfloat16).cpu())
    norm.to("cpu")
    del head_w
    return grads_out, tot_ce / max(tot_tok, 1)


def _layer_backward_stats(layer, targets, hiddens_in, grads_out, rotary, sign_dev, blk, dev, skip_pos0=True, need_hin=True):
    """Recompute one layer with autograd to accumulate Fisher H_out (and optional rotated H_in) and return prev grads."""
    for p in layer.parameters():
        p.requires_grad_(False)
    H_out_acc = {nm: torch.zeros((m.out_features, m.out_features), dtype=torch.float64, device=dev) for nm, m in targets.items()}
    N_out = {nm: 0 for nm in targets}
    H_in_acc = {nm: torch.zeros((m.in_features, m.in_features), dtype=torch.float64, device=dev) for nm, m in targets.items()} if need_hin else None
    N_in = {nm: 0 for nm in targets} if need_hin else None

    hooks = []
    for nm, mod in targets.items():
        sv = sign_dev[mod.in_features] if need_hin else None

        def make_fwd(name, s_vec):
            def _fwd(_m, inp, out):
                if need_hin:
                    x0 = _drop_pos0(inp[0].detach().float(), skip_pos0).reshape(-1, s_vec.numel())
                    xr = T.fwht(x0 * s_vec, blk)
                    H_in_acc[name].add_(xr.double().T @ xr.double())
                    N_in[name] += xr.shape[0]
                if out.requires_grad:
                    def _bwd(g):
                        g0 = _drop_pos0(g.detach().float(), skip_pos0).reshape(-1, g.shape[-1])
                        H_out_acc[name].add_(g0.double().T @ g0.double())
                        N_out[name] += g0.shape[0]
                    out.register_hook(_bwd)
            return _fwd

        hooks.append(mod.register_forward_hook(make_fwd(nm, sv)))

    grads_prev = []
    try:
        for h_cpu, g_cpu in zip(hiddens_in, grads_out):
            x = h_cpu.unsqueeze(0).to(dev).float().detach().requires_grad_(True)
            g = g_cpu.unsqueeze(0).to(dev).float()
            pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
            with torch.enable_grad():
                pos_emb = rotary(x, pos)
                out = layer(x, position_embeddings=pos_emb)
                if isinstance(out, tuple):
                    out = out[0]
                (gx,) = torch.autograd.grad(out, x, grad_outputs=g)
            grads_prev.append(gx[0].detach().to(torch.bfloat16).cpu())
    finally:
        for hk in hooks:
            hk.remove()

    H_out = {nm: (H_out_acc[nm] / max(N_out[nm], 1)).float() for nm in targets}
    H_in = {nm: (H_in_acc[nm] / max(N_in[nm], 1)).float() for nm in targets} if need_hin else None
    return H_in, H_out, grads_prev


def _target_linears(layer):
    targets = {}
    for sub_name, mod in layer.named_modules():
        if isinstance(mod, nn.Linear) and not sub_name.endswith(("in_proj_a", "in_proj_b")):
            targets[sub_name] = mod
    return targets


def _repair_row_outliers_inplace(W, max_ratio):
    norms = torch.linalg.norm(W, dim=1)
    med = float(norms.median().item())
    cap = max_ratio * max(med, 1e-12)
    mask = norms > cap
    if bool(mask.any()):
        scales = torch.where(mask, cap / norms.clamp_min(1e-12), torch.ones_like(norms))
        W.mul_(scales[:, None])
        return int(mask.sum().item())
    return 0


def _quantize_layer_targets(l_idx, layer, targets, H_in_map, H_out_map, sign_dev, blk, args, out_tensors, folded_names):
    layer_rel_errs = []
    for name, mod in targets.items():
        hf_key = f"{T.PRE}layers.{l_idx}.{name}.weight"
        s_vec = sign_dev[mod.in_features]
        H_in = H_in_map[name]
        w_src = mod.weight.data.float().clone()
        if args.repair_row_outliers > 0.0:
            n_rep = _repair_row_outliers_inplace(w_src, args.repair_row_outliers)
            if n_rep > 0:
                print(f"  repaired {n_rep} outlier row(s) in L{l_idx}.{name} (cap={args.repair_row_outliers}x med)", flush=True)
        w_rot = T.rotate(w_src, s_vec, blk)
        if H_out_map is not None:
            H_out = H_out_map[name]
            tr, sc = gptq_ternary_twosided(
                w_rot, H_in, H_out, mode=args.mode, damp_in=args.damp, damp_out=args.damp_out,
                h_scale_refit=not args.no_hrefit, row_block=args.row_block,
                energy_preserve=args.energy_preserve,
            )
            w_q_rot = T.dense(tr, sc)
            diff = (w_rot - w_q_rot).double()
            H_out_d = H_out.double()
            H_in_d = H_in.double()
            err_h = float(((H_out_d @ diff) * (diff @ H_in_d)).sum().item())
            ref_h = float(((H_out_d @ w_rot.double()) * (w_rot.double() @ H_in_d)).sum().item())
        else:
            tr, sc = gptq_ternary(
                w_rot, H_in, mode=args.mode, damp=args.damp, h_scale_refit=not args.no_hrefit,
                energy_preserve=args.energy_preserve,
            )
            w_q_rot = T.dense(tr, sc)
            diff = w_rot - w_q_rot
            err_h = float(((diff @ H_in) * diff).sum().item())
            ref_h = float(((w_rot @ H_in) * w_rot).sum().item())
        layer_rel_errs.append(err_h / max(ref_h, 1e-12))
        out_tensors[hf_key] = w_q_rot.cpu()
        folded_names.append(hf_key)
        if args.propagate:
            mod.weight.data.copy_(T.unrotate(w_q_rot, s_vec, blk))
    for p_name, p in layer.named_parameters():
        hf_key = f"{T.PRE}layers.{l_idx}.{p_name}"
        if hf_key not in out_tensors:
            out_tensors[hf_key] = p.detach().float().cpu()
    return sum(layer_rel_errs) / max(len(layer_rel_errs), 1)


@torch.no_grad()
def run_ptq(args):
    from transformers import AutoModelForCausalLM

    dev = torch.device(args.device)
    t0 = time.time()
    if args.signs_file:
        signs, blk = (
            T.load_manifest_signs(args.signs_file)
            if os.path.isdir(args.signs_file)
            else T.read_signs(args.signs_file)
        )
    else:
        signs, blk = T.signs_for_model(args.src, blk=args.hadamard_block, seed=args.sign_seed)
    seqs = load_calib_seqs(args.convs, args.calib_seqs, args.max_len, seqs_pt=args.seqs_pt)
    tot_toks = sum(len(s) for s in seqs)
    skip_pos0 = not args.no_skip_pos0
    print(
        f"ptq_gptq: device={dev} mode={args.mode} twosided={args.twosided} skip_pos0={skip_pos0} "
        f"damp={args.damp} damp_out={args.damp_out} propagate={args.propagate} seqs={len(seqs)} tokens={tot_toks}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(args.src, dtype=torch.float32)
    model.eval()
    lm = model.model
    n_layers = len(lm.layers) if args.max_layers <= 0 else min(args.max_layers, len(lm.layers))

    embed_w = lm.embed_tokens.weight.data
    hidden_dim = embed_w.shape[1]
    hiddens = [embed_w[torch.tensor(s, dtype=torch.long)].to(torch.bfloat16).cpu() for s in seqs]

    rotary = lm.rotary_emb.to(dev)
    sign_dev = {w: s.to(dev) for w, s in signs.items()}
    out_tensors = {}
    folded_names = []

    if args.twosided and not args.propagate:
        # 1. Forward pass storing boundary inputs (BF16 on CPU)
        boundary_in = [None] * n_layers
        for l_idx in range(n_layers):
            layer = lm.layers[l_idx].to(dev)
            boundary_in[l_idx] = hiddens
            next_h = []
            for h_cpu in hiddens:
                x = h_cpu.unsqueeze(0).to(dev).float()
                pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
                pos_emb = rotary(x, pos)
                out = layer(x, position_embeddings=pos_emb)
                if isinstance(out, tuple):
                    out = out[0]
                next_h.append(out[0].detach().to(torch.bfloat16).cpu())
            hiddens = next_h
            layer.to("cpu")
            if dev.type == "cuda":
                torch.cuda.empty_cache()
        print(f"forward boundary pass ({n_layers} layers) done in {time.time() - t0:.1f}s", flush=True)

        # 2. Sampled-label Fisher head gradient
        grads_cur, mean_ce = _head_sampled_grads(hiddens, lm.norm, embed_w, dev, seed=args.seed)
        print(f"head sampled-label Fisher pass done (sampled CE={mean_ce:.4f}, {time.time() - t0:.1f}s)", flush=True)

        # 3. Reverse pass: capture H_in + H_out, quantize immediately, free memory
        for l_idx in range(n_layers - 1, -1, -1):
            lt0 = time.time()
            layer = lm.layers[l_idx].to(dev)
            targets = _target_linears(layer)
            H_in_map, H_out_map, grads_cur = _layer_backward_stats(
                layer, targets, boundary_in[l_idx], grads_cur, rotary, sign_dev, blk, dev,
                skip_pos0=skip_pos0, need_hin=True,
            )
            boundary_in[l_idx] = None
            mean_rel = _quantize_layer_targets(
                l_idx, layer, targets, H_in_map, H_out_map, sign_dev, blk, args, out_tensors, folded_names,
            )
            layer.to("cpu")
            del H_in_map, H_out_map
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            print(f"layer {l_idx:2d}/{n_layers}  mean Kron-rel-err {mean_rel:.4f}  ({time.time()-lt0:.1f}s)", flush=True)
    else:
        hout_tmp = ""
        if args.twosided:
            # Propagating two-sided: compute clean-FP Fisher H_out to disk first, then forward-quantize
            hout_tmp = os.path.join(args.out, "_hout_tmp")
            os.makedirs(hout_tmp, exist_ok=True)
            boundary_in = [None] * n_layers
            h_fp = list(hiddens)
            for l_idx in range(n_layers):
                layer = lm.layers[l_idx].to(dev)
                boundary_in[l_idx] = h_fp
                next_h = []
                for h_cpu in h_fp:
                    x = h_cpu.unsqueeze(0).to(dev).float()
                    pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
                    pos_emb = rotary(x, pos)
                    out = layer(x, position_embeddings=pos_emb)
                    if isinstance(out, tuple):
                        out = out[0]
                    next_h.append(out[0].detach().to(torch.bfloat16).cpu())
                h_fp = next_h
                layer.to("cpu")
            grads_cur, mean_ce = _head_sampled_grads(h_fp, lm.norm, embed_w, dev, seed=args.seed)
            print(f"head sampled-label Fisher pass done (sampled CE={mean_ce:.4f}, {time.time() - t0:.1f}s)", flush=True)
            for l_idx in range(n_layers - 1, -1, -1):
                layer = lm.layers[l_idx].to(dev)
                targets = _target_linears(layer)
                _, H_out_map, grads_cur = _layer_backward_stats(
                    layer, targets, boundary_in[l_idx], grads_cur, rotary, sign_dev, blk, dev,
                    skip_pos0=skip_pos0, need_hin=False,
                )
                boundary_in[l_idx] = None
                torch.save({k: v.cpu() for k, v in H_out_map.items()}, os.path.join(hout_tmp, f"layer_{l_idx:03d}.pt"))
                layer.to("cpu")
                del H_out_map
                if dev.type == "cuda":
                    torch.cuda.empty_cache()

        for l_idx in range(n_layers):
            lt0 = time.time()
            layer = lm.layers[l_idx].to(dev)
            targets = _target_linears(layer)
            H_acc = {name: torch.zeros((mod.in_features, mod.in_features), dtype=torch.float64, device=dev) for name, mod in targets.items()}
            N_acc = {name: 0 for name in targets}

            hooks = []
            for name, mod in targets.items():
                s_vec = sign_dev[mod.in_features]

                def make_hook(nm, sv):
                    def _hook(_m, inp, _out):
                        x0 = _drop_pos0(inp[0].detach().float(), skip_pos0).reshape(-1, sv.numel())
                        xr = T.fwht(x0 * sv, blk)
                        H_acc[nm].add_(xr.double().T @ xr.double())
                        N_acc[nm] += xr.shape[0]
                    return _hook

                hooks.append(mod.register_forward_hook(make_hook(name, s_vec)))

            next_hiddens_fp = []
            for h_cpu in hiddens:
                x = h_cpu.unsqueeze(0).to(dev).float()
                pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
                pos_emb = rotary(x, pos)
                out = layer(x, position_embeddings=pos_emb)
                if isinstance(out, tuple):
                    out = out[0]
                if not args.propagate:
                    next_hiddens_fp.append(out[0].detach().to(torch.bfloat16).cpu())

            for hk in hooks:
                hk.remove()

            H_in_map = {nm: (H_acc[nm] / max(N_acc[nm], 1)).float() for nm in targets}
            H_out_map = None
            if hout_tmp:
                p_ho = os.path.join(hout_tmp, f"layer_{l_idx:03d}.pt")
                H_out_map = {k: v.to(dev) for k, v in torch.load(p_ho, map_location="cpu", weights_only=True).items()}
                os.remove(p_ho)

            mean_rel = _quantize_layer_targets(
                l_idx, layer, targets, H_in_map, H_out_map, sign_dev, blk, args, out_tensors, folded_names,
            )

            if args.propagate:
                next_hiddens = []
                for h_cpu in hiddens:
                    x = h_cpu.unsqueeze(0).to(dev).float()
                    pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
                    pos_emb = rotary(x, pos)
                    out = layer(x, position_embeddings=pos_emb)
                    if isinstance(out, tuple):
                        out = out[0]
                    next_hiddens.append(out[0].detach().to(torch.bfloat16).cpu())
                hiddens = next_hiddens
            else:
                hiddens = next_hiddens_fp

            layer.to("cpu")
            del H_acc, H_in_map, H_out_map
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            tag = "Kron-rel-err" if args.twosided else "H-rel-err"
            print(f"layer {l_idx:2d}/{n_layers}  mean {tag} {mean_rel:.4f}  ({time.time()-lt0:.1f}s)", flush=True)

        if hout_tmp and os.path.isdir(hout_tmp):
            shutil.rmtree(hout_tmp, ignore_errors=True)

    # 3. Final norm + tied embed_tokens / lm_head
    norm = lm.norm.to(dev)
    out_tensors[T.PRE + "norm.weight"] = norm.weight.detach().float().cpu()
    s_emb = signs[hidden_dim].to(dev)
    H_lm = torch.zeros((hidden_dim, hidden_dim), dtype=torch.float64, device=dev)
    n_lm = 0
    for h_cpu in hiddens:
        hn = norm(h_cpu.to(dev).float()).float()
        if skip_pos0 and hn.shape[0] > 1:
            hn = hn[1:]
        xr = T.fwht(hn * s_emb, blk)
        H_lm.add_(xr.double().T @ xr.double())
        n_lm += xr.shape[0]
    H_lm = (H_lm / max(n_lm, 1)).float()
    norm.to("cpu")

    # Quantize tied embedding/head in chunks of 32768 rows
    emb_out = []
    for r0 in range(0, embed_w.shape[0], 32768):
        chunk = embed_w[r0:r0 + 32768].to(dev).float()
        wr = T.rotate(chunk, s_emb, blk)
        if args.embed_gptq:
            tr, sc = gptq_ternary(wr, H_lm, mode=args.mode, damp=args.damp, h_scale_refit=not args.no_hrefit)
        else:
            tr, sc = fit_ternary_group(wr.reshape(-1, T.G), mode=args.mode)
            tr = tr.reshape(wr.shape)
            sc = sc.reshape(wr.shape[0], -1)
        emb_out.append(T.dense(tr, sc).cpu())
    out_tensors[T.EMBED] = torch.cat(emb_out, dim=0)
    folded_names.append(T.EMBED)

    T.write_checkpoint(args.out, out_tensors, signs, blk, folded_names, src=args.src)
    print(f"wrote snapped checkpoint to {args.out} in {time.time() - t0:.1f}s", flush=True)


def self_test():
    """CPU-only verification of fit_ternary_group, gptq_ternary, dead groups, and PTQ1_0 snapping."""
    torch.manual_seed(42)
    n_out, n_in = 64, 512
    blk = 512
    sign = torch.where(torch.randn(n_in) >= 0, 1.0, -1.0)

    # Correlated activations (strong eigenvalue spread like real transformer inputs)
    latent = torch.randn(1024, 32)
    proj = torch.randn(32, n_in) * 2.0
    X = latent @ proj + 0.15 * torch.randn(1024, n_in)
    Xr = T.fwht(X * sign, blk)
    H = (Xr.double().T @ Xr.double() / Xr.shape[0]).float()

    W = torch.randn(n_out, n_in) * 0.05
    W[0].zero_()
    W[1] = 1e-10  # dead row (< 1e-7)
    Wr = T.rotate(W, sign, blk)

    # 1. Compare naive keep86 vs optimal RTN vs GPTQ (keep86) vs GPTQ (optimal)
    def h_mse(w_ref, w_q):
        d = w_ref - w_q
        return float(((d @ H) * d).sum().item())

    t_k86, s_k86 = T.keep86(Wr)
    e_k86 = h_mse(Wr, T.dense(t_k86, s_k86))

    t_opt, s_opt = fit_ternary_group(Wr.reshape(-1, T.G), mode="optimal")
    t_opt = t_opt.reshape(Wr.shape)
    s_opt = s_opt.reshape(n_out, -1)
    e_opt = h_mse(Wr, T.dense(t_opt, s_opt))

    t_gk, s_gk = gptq_ternary(Wr, H, mode="keep86", damp=0.01)
    e_gk = h_mse(Wr, T.dense(t_gk, s_gk))

    t_go_nr, s_go_nr = gptq_ternary(Wr, H, mode="optimal", damp=0.01, h_scale_refit=False)
    e_go_nr = h_mse(Wr, T.dense(t_go_nr, s_go_nr))

    t_go, s_go = gptq_ternary(Wr, H, mode="optimal", damp=0.01, h_scale_refit=True)
    e_go = h_mse(Wr, T.dense(t_go, s_go))

    print(f"H-weighted error: keep86_RTN={e_k86:.4f}  opt_RTN={e_opt:.4f}  gptq_keep86={e_gk:.4f}  gptq_opt_norefit={e_go_nr:.4f}  gptq_opt={e_go:.4f}")
    assert e_opt < e_k86, f"expected opt_RTN ({e_opt}) < keep86_RTN ({e_k86})"
    assert e_gk < e_k86, f"expected gptq_keep86 ({e_gk}) < keep86_RTN ({e_k86})"
    assert e_go < e_opt, f"expected gptq_opt ({e_go}) < opt_RTN ({e_opt})"
    assert e_go <= e_go_nr * 1.001, f"expected hrefit ({e_go}) <= norefit ({e_go_nr})"

    # 2. Check dead rows remain exact zero
    assert (t_go[:2] == 0).all() and (s_go[:2] == 0).all(), "dead rows must stay zero"
    assert (t_gk[:2] == 0).all() and (s_gk[:2] == 0).all(), "dead rows must stay zero in keep86"

    # 3. Verify PTQ1_0 snapping contract (quantize_row_ptq1_0_ref recovers exact trits & FP16 scale)
    wq = T.dense(t_go, s_go).reshape(-1, T.G)
    amax = wq.abs().amax(dim=1)
    s_flat = s_go.reshape(-1)
    assert torch.equal(amax, s_flat), "group amax must equal FP16 scale for exact PTQ1_0 packing"
    live = s_flat > 0
    re_t = torch.round(wq[live] / s_flat[live].unsqueeze(1)).to(torch.int8)
    assert torch.equal(re_t, t_go.reshape(-1, T.G)[live]), "PTQ1_0 round(x/amax) must recover exact trits"

    # 4. Check nnz stats on optimal vs keep86
    nnz_opt = (t_go[2:].reshape(-1, T.G) != 0).sum(dim=1).float()
    nnz_k86 = (t_gk[2:].reshape(-1, T.G) != 0).sum(dim=1)
    assert (nnz_k86 == 86).all(), "keep86 GPTQ must preserve 86 non-zeros on live groups"
    print(f"nnz/128: optimal mean={nnz_opt.mean():.1f} (min={int(nnz_opt.min())}, max={int(nnz_opt.max())}), keep86=86 exact")

    # 5. Verify single-pass FP64 reverse Cholesky matches 3-pass stock Cholesky
    Hd, _ = prepare_hessian(H, damp=0.01)
    u_fast = _hinv_onepass_fp64(Hd)
    u_stock = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True)
    chol_err = float((u_fast - u_stock).norm() / u_stock.norm())
    print(f"one-pass reverse Cholesky vs 3-pass stock FP64 rel_err={chol_err:.2e}")
    assert chol_err < 1e-11, f"reverse Cholesky mismatch: {chol_err}"

    # 6. Verify exact two-sided Kronecker LDLQ lowers tr(H_out Delta H_in Delta^T) on correlated H_out
    G_lat = torch.randn(512, 8)
    G_proj = torch.randn(8, n_out) * 2.0
    G_out = G_lat @ G_proj + 0.1 * torch.randn(512, n_out)
    H_out = (G_out.double().T @ G_out.double() / G_out.shape[0]).float()

    def kron_loss(w_ref, w_q):
        d = (w_ref - w_q).double()
        return float(((H_out.double() @ d) * (d @ H.double())).sum().item())

    t_2s, s_2s = gptq_ternary_twosided(Wr, H, H_out, mode="optimal", damp_in=0.01, damp_out=0.01)
    k_rtn = kron_loss(Wr, T.dense(t_k86, s_k86))
    k_1s = kron_loss(Wr, T.dense(t_go, s_go))
    k_2s = kron_loss(Wr, T.dense(t_2s, s_2s))
    print(f"Kronecker tr(H_out Delta H_in Delta^T): keep86_RTN={k_rtn:.2f}  one_sided_GPTQ={k_1s:.2f}  two_sided_LDLQ={k_2s:.2f}")
    assert k_2s < k_1s, f"expected two-sided ({k_2s}) < one-sided ({k_1s})"
    wq2 = T.dense(t_2s, s_2s).reshape(-1, T.G)
    assert torch.equal(wq2.abs().amax(dim=1), s_2s.reshape(-1)), "two-sided output must snap exact for PTQ1_0"
    print("ptq_gptq self-test PASSED")


def test_real_layer(src=T.BASE_DIR, signs_file="", hadamard_block=T.DEFAULT_HADAMARD_BLOCK, sign_seed=0, device="cuda"):
    """1-layer canary test on real Qwen3.5-2B verifying Fisher H_out, pos-0 guard, and 2-sided vs 1-sided gain."""
    from transformers import AutoModelForCausalLM

    t0 = time.time()
    dev = torch.device(device)
    signs, blk = T.read_signs(signs_file) if signs_file else T.signs_for_model(src, blk=hadamard_block, seed=sign_seed)
    sign_dev = {w: s.to(dev) for w, s in signs.items()}
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    model.eval()
    lm = model.model
    embed_w = lm.embed_tokens.weight.data

    torch.manual_seed(123)
    seqs = [torch.randint(100, 50000, (64,)).tolist() for _ in range(4)]
    h0 = [embed_w[torch.tensor(s, dtype=torch.long)].to(torch.bfloat16) for s in seqs]

    layer = lm.layers[0].to(dev)
    rotary = lm.rotary_emb.to(dev)
    h1 = []
    with torch.no_grad():
        for h_cpu in h0:
            x = h_cpu.unsqueeze(0).to(dev).float()
            pos = torch.arange(x.shape[1], device=dev).unsqueeze(0)
            out = layer(x, position_embeddings=rotary(x, pos))
            if isinstance(out, tuple):
                out = out[0]
            h1.append(out[0].detach().to(torch.bfloat16).cpu())

    grads1, ce = _head_sampled_grads(h1, lm.norm, embed_w, dev, seed=7, grad_block=64)
    assert all(torch.isfinite(g).all() for g in grads1), "non-finite head gradients"
    targets = _target_linears(layer)
    H_in_map, H_out_map, grads0 = _layer_backward_stats(
        layer, targets, h0, grads1, rotary, sign_dev, blk, dev, skip_pos0=True, need_hin=True,
    )
    assert all(torch.isfinite(g).all() for g in grads0), "non-finite layer-0 input gradients"

    for nm, ho in H_out_map.items():
        assert torch.isfinite(ho).all(), f"non-finite H_out on {nm}"
        sym_err = float((ho - ho.T).abs().max().item())
        assert sym_err < 1e-4 * max(float(ho.abs().max().item()), 1.0), f"asymmetric H_out on {nm}: {sym_err}"
        assert float(ho.diagonal().min().item()) >= -1e-6, f"negative diag on {nm}"

    nm = "linear_attn.out_proj"
    mod = targets[nm]
    s_vec = sign_dev[mod.in_features]
    w_rot = T.rotate(mod.weight.data.float(), s_vec, blk)
    H_in = H_in_map[nm]
    H_out = H_out_map[nm]

    t_q = time.time()
    t1, s1 = gptq_ternary(w_rot, H_in, mode="optimal", damp=0.01)
    dt1 = time.time() - t_q
    t_q = time.time()
    t2, s2 = gptq_ternary_twosided(w_rot, H_in, H_out, mode="optimal", damp_in=0.01, damp_out=0.01)
    dt2 = time.time() - t_q
    q1 = T.dense(t1, s1)
    q2 = T.dense(t2, s2)

    def kron_err(wq):
        d = (w_rot - wq).double()
        return float(((H_out.double() @ d) * (d @ H_in.double())).sum().item())

    k1 = kron_err(q1)
    k2 = kron_err(q2)
    print(f"real Qwen3.5-2B L0.{nm} dev={dev} (sampled CE={ce:.3f}, total={time.time()-t0:.1f}s, 1s={dt1:.2f}s, 2s={dt2:.2f}s): Kron_1sided={k1:.6e}  Kron_2sided={k2:.6e}  ratio={k1/max(k2,1e-30):.2f}x", flush=True)
    assert k2 < k1, f"expected 2-sided ({k2}) < 1-sided ({k1}) on real L0.{nm}"
    wq2_g = q2.reshape(-1, T.G)
    assert torch.equal(wq2_g.abs().amax(dim=1), s2.reshape(-1)), "real L0 two-sided output must snap exact for PTQ1_0"
    print("ptq_gptq real 1-layer test PASSED", flush=True)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--test-real-layer", action="store_true")
    ap.add_argument("--src", default=T.BASE_DIR)
    ap.add_argument("--signs-file", default="", help="optional existing GGUF or checkpoint dir with hadamard_packing.json; empty generates seeded signs")
    ap.add_argument("--hadamard-block", type=int, default=T.DEFAULT_HADAMARD_BLOCK)
    ap.add_argument("--sign-seed", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--convs", default="", help="optional klscore convs.txt file; defaults to training rows")
    ap.add_argument("--seqs-pt", default="", help="optional .pt file with input_ids (+ valid_mask) from calib_7domain.py")
    ap.add_argument("--calib-seqs", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--mode", choices=("optimal", "keep86"), default="optimal")
    ap.add_argument("--twosided", action="store_true", help="collect single-pass sampled-label Fisher H_out and run 2-sided Kronecker LDLQ")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--damp-out", type=float, default=0.01)
    ap.add_argument("--row-block", type=int, default=32, help="wavefront row block size for 2-sided LDLQ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-layers", type=int, default=0, help="optional layer limit for fast tests (0 = all)")
    ap.add_argument("--no-skip-pos0", action="store_true", help="disable position-0 attention-sink exclusion")
    ap.add_argument("--repair-row-outliers", type=float, default=0.0, help="clip weight rows with norm > ratio * median before PTQ (0 = off)")
    ap.add_argument("--propagate", action="store_true", help="propagate quantized activations to next layer")
    ap.add_argument("--embed-gptq", action="store_true", help="also apply lm_head Hessian GPTQ to tied embedding")
    ap.add_argument("--no-hrefit", action="store_true")
    ap.add_argument(
        "--energy-preserve",
        choices=("off", "h", "frob"),
        default="off",
        help="FITQ 2.0.1 activation-weighted (h) or Frobenius (frob) output-energy scale refit (+0 B)",
    )
    ap.add_argument("--device", default="cpu")
    return ap


def main():
    a = build_parser().parse_args()
    if a.self_test:
        self_test()
        return
    if a.test_real_layer:
        test_real_layer(
            src=a.src,
            signs_file=a.signs_file,
            hadamard_block=a.hadamard_block,
            sign_seed=a.sign_seed,
            device=a.device,
        )
        return
    assert a.out, "--out is required unless --self-test or --test-real-layer is set"
    run_ptq(a)


if __name__ == "__main__":
    main()
