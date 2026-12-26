"""Encode one linear layer into NariQ trellis codes (rotations, scales, one-sided LDLQ).

Decoder (nariq/FORMAT.md): W = P_out diag(post) T_r^T (grid * s16) T_c diag(pre) P_in, with T = normalised block
Hadamard (symmetric, its own inverse). Here W is [N, K] (rows = outputs), post = sv * row_scale, pre = su.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
import torch

from . import codec, trellis

CB_SIGMA = float(np.std(codec.codebook_values().astype(np.float64)))  # about 36.9 grid units
# grid units per unit RMS of the rotated block: the MSE optimum on unit Gaussians at each width (tests/test_linear); 1.0
# cost 4-5% (k = 4) and 11-12% (k = 5) of Hessian-weighted error on real slice modules under LDLQ
SCALE_FACTOR = {1: 1.10, 2: 0.95, 3: 0.95, 4: 0.90, 5: 0.90, 6: 0.85}


def fwht(x: torch.Tensor, block: int) -> torch.Tensor:
    """Normalised Sylvester Hadamard over the last dim, in blocks (ggml_trellis_rht)."""
    shape = x.shape
    n = shape[-1]
    y = x.reshape(-1, n // block, block)
    h = 1
    while h < block:
        y = y.reshape(-1, n // block, block // (2 * h), 2, h)
        a, b = y[..., 0, :], y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return (y.reshape(shape) * block ** -0.5)


@dataclass
class Side:
    """One side of a coded linear: `none`, `rht<b>` or `rhtp<b>`."""
    kind: str
    block: int = 0
    perm: torch.Tensor | None = None  # (P v)[i] = v[perm[i]]

    @property
    def name(self) -> str:
        return "none" if self.kind == "none" else f"{self.kind}{self.block}"

    def forward(self, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        """H (scale * P v) over the last dim; scale is in the permuted (coded) order."""
        if self.perm is not None:
            x = x[..., self.perm]
        if scale is not None:
            x = x * scale
        return x if self.kind == "none" else fwht(x, self.block)

    def inverse(self, x: torch.Tensor, scale: torch.Tensor | None = None) -> torch.Tensor:
        """P^T (scale * H v) over the last dim: the adjoint of forward."""
        if self.kind != "none":
            x = fwht(x, self.block)
        if scale is not None:
            x = x * scale
        if self.perm is not None:
            y = torch.empty_like(x)
            y[..., self.perm] = x
            x = y
        return x


def make_side(kind: str, n: int, block: int, gen: torch.Generator, device) -> Side:
    if kind == "none":
        return Side("none")
    perm = torch.randperm(n, generator=gen).to(device) if kind == "rhtp" else None
    return Side(kind, block, perm)


@dataclass
class Coded:
    bits: int
    words: torch.Tensor          # [K/16, N/16, 8 bits] int32
    s16: torch.Tensor            # [K/16] fp16
    su: torch.Tensor             # [K]
    sv: torch.Tensor             # [N]
    row_scale: torch.Tensor      # [N]
    rows: Side
    cols: Side
    extra: dict = field(default_factory=dict)

    def grid(self) -> torch.Tensor:
        """Integer grid [N, K] (rotated basis)."""
        states = codec.unpack_states(self.words.reshape(-1, self.words.shape[-1]), self.bits)
        g = trellis.codebook(self.words.device)[states.long()]
        return codec.matrix_from_tiles(g.reshape(self.words.shape[0], self.words.shape[1], 256))

    def dense(self) -> torch.Tensor:
        """W [N, K] in the original basis, fp32."""
        w = self.grid() * self.s16.float().repeat_interleave(16)[None, :]
        w = self.cols.inverse(w, self.su)                          # each row: P^T diag(su) H row
        return self.rows.inverse(w.T, self.sv * self.row_scale).T  # each column likewise with post


def block_ldl(H: torch.Tensor, b: int = 16) -> torch.Tensor:
    """Unit block-lower-triangular L with H = L D L^T (blocks of b), factored in FP64."""
    n = H.shape[0]
    m = n // b
    out_dtype = H.dtype
    L = torch.linalg.cholesky(H.double())
    # Solve L[:, col_m] @ DL[m]^-1 via batched upper-triangular solve on transposes
    DL = torch.diagonal(L.reshape(m, b, m, b), dim1=0, dim2=2).permute(2, 0, 1)  # [m, b, b] lower
    L_cols = L.reshape(n, m, b).permute(1, 2, 0)  # [m, b, n]
    L_scaled = torch.linalg.solve_triangular(DL.transpose(-1, -2), L_cols, upper=True)
    L = L_scaled.permute(2, 0, 1).reshape(n, n)
    Lb = L.view(m, b, m, b).permute(0, 2, 1, 3)
    idx = torch.arange(m, device=H.device)
    Lb[idx, idx] = torch.eye(b, device=H.device, dtype=torch.float64)
    return L.to(out_dtype).contiguous()


def ldlq(wt: torch.Tensor, L: torch.Tensor | None, scale: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Block LDLQ over input blocks, last to first. wt [K, N] rotated weights (transposed), scale [K/16] per input
    block. Returns codes as ring states [K/16, N/16, 256] and the reconstruction wt_q [K, N]."""
    K, N = wt.shape
    kt, nt = K // 16, N // 16
    wq = torch.zeros_like(wt)
    states = torch.empty((kt, nt, 256), dtype=torch.int32, device=wt.device)
    comp = torch.zeros_like(wt) if L is not None else None
    for bi in range(kt - 1, -1, -1):
        a, b = 16 * bi, 16 * bi + 16
        rows = wt[a:b]
        if L is not None:
            rows = rows + comp[a:b]
        tiles = rows.reshape(16, nt, 16).permute(1, 2, 0)  # [nt, out 16, in 16] -> tile matrix [row=out, col=in]
        tiles = tiles.reshape(nt, 256)[:, torch.as_tensor(codec.RING, device=wt.device)]
        s, recon = trellis.quantize_tiles(tiles / scale[bi], k)
        states[bi] = s
        inv = torch.empty(256, dtype=torch.long, device=wt.device)
        inv[torch.as_tensor(codec.RING, device=wt.device)] = torch.arange(256, device=wt.device)
        q = (recon[:, inv] * scale[bi]).reshape(nt, 16, 16).permute(2, 0, 1).reshape(16, N)
        wq[a:b] = q
        if L is not None and a > 0:
            err = wt[a:b] - q
            comp[:a] += L[a:b, :a].T @ err
    return states, wq


def ldlq2(wt: torch.Tensor, Lk: torch.Tensor, Ln: torch.Tensor, scale: torch.Tensor, k: int):
    """Two-sided block LDLQ (YAQA objective tr(E^T H_in E H_out), E [K, N]): tiles along anti-diagonals from the far
    corner; the input of tile (a, c) is W + (Lk'^T E Ln')[a, c] over the tiles already quantized (as exllamav3
    ldlq_2hess). Lk, Ln unit block-lower factors of H_in [K, K] and H_out [N, N]."""
    K, N = wt.shape
    kt, nt = K // 16, N // 16
    dev = wt.device
    ring = torch.as_tensor(codec.RING, device=dev)
    inv = torch.empty(256, dtype=torch.long, device=dev)
    inv[ring] = torch.arange(256, device=dev)
    F = torch.zeros_like(wt)
    wq = torch.zeros_like(wt)
    states = torch.empty((kt, nt, 256), dtype=torch.int32, device=dev)
    W4, Q4, F4 = wt.view(kt, 16, nt, 16), wq.view(kt, 16, nt, 16), F.view(kt, 16, nt, 16)
    ar = torch.arange(16, device=dev)
    for s in range(kt + nt - 2, -1, -1):
        a = torch.arange(max(0, s - (nt - 1)), min(kt - 1, s) + 1, device=dev)
        c = s - a
        tiles = (W4[a, :, c, :] + F4[a, :, c, :])  # (T, 16 in, 16 out)
        tiles = tiles.transpose(1, 2).reshape(-1, 256)[:, ring] / scale[a][:, None]
        st, recon = trellis.quantize_tiles(tiles, k)
        q = (recon[:, inv] * scale[a][:, None]).reshape(-1, 16, 16).transpose(1, 2)
        Q4[a, :, c, :] = q
        states[a, c] = st
        if s > 0:
            dE = W4[a, :, c, :] - q
            rows = (a[:, None] * 16 + ar).flatten()
            cols = c[:, None] * 16 + ar
            k_hi = int(a.max()) * 16 + 16
            n_hi = int(c.max()) * 16 + 16
            right = torch.bmm(dE, Ln[cols][:, :, :n_hi])
            F[:k_hi, :n_hi].addmm_(Lk[rows, :k_hi].T, right.reshape(-1, n_hi))
    return states, wq


def prepare_hessian(H: torch.Tensor, sigma_reg: float) -> torch.Tensor:
    """Symmetrize in FP64, decouple dead channels (diag <= 0), normalize by live-only mean diag, add sigma_reg.
    Dead-channel handling adapted from FITQ by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0)."""
    Hd = H.double().clone()
    Hd = (Hd + Hd.T).mul_(0.5)
    diag = torch.diagonal(Hd)
    dead = diag <= 0
    live = ~dead
    if bool(dead.any()):
        Hd[dead, :] = 0.0
        Hd[:, dead] = 0.0
    mean_live = float(diag[live].mean().item()) if bool(live.any()) else 1.0
    if mean_live > 1e-30:
        Hd.div_(mean_live)
    if bool(dead.any()):
        Hd[dead, dead] = 1.0
    Hd.diagonal().add_(sigma_reg)
    return Hd


def regularized_ldl(H: torch.Tensor, sigma_reg: float, retries: int = 10) -> torch.Tensor:
    """FP64 block LDL factor of live-normalized H + sigma_reg I. Retries with +2 sigma_reg damping if not PD."""
    out_dtype = H.dtype
    Hd = prepare_hessian(H, sigma_reg)
    for attempt in range(retries + 1):
        try:
            return block_ldl(Hd).to(out_dtype)
        except torch.linalg.LinAlgError:
            if attempt == retries:
                raise
            print(f"regularized_ldl: not positive definite, more damping (retry {attempt + 1} of {retries})", flush=True)
            Hd.diagonal().add_(2.0 * sigma_reg * Hd.diagonal().mean())


@torch.no_grad()
def apply_energy_preserving_row_scale(
    w: torch.Tensor,
    coded: Coded,
    H: torch.Tensor | None = None,
    *,
    mode: str = "h",
    max_gamma: float = 1.50,
    f32_min: float = 1.1754944e-38,
) -> tuple[Coded, float]:
    """Scale FP32 row_scale by gamma = clamp(sqrt(E_W / E_Q), 1.0, max_gamma) to undo least-squares shrink.

    In activation-weighted mode (mode='h' with H supplied), uses E_M = tr(M H M^T) so anisotropic projections
    never overshoot active directions while restoring E[||Q x||^2] == E[||W x||^2] (+0 B storage/runtime).
    Adapted from FITQ 2.0.1 by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0 License).
    """
    eff_mode = str(mode or "off").strip().lower()
    if eff_mode in ("off", "0", "false", "no", "none"):
        return coded, 1.0
    q = coded.dense()
    if eff_mode in ("h", "hessian", "1", "true", "on") and H is not None:
        Hd = H.to(device=w.device, dtype=torch.float64)
        Hd = (Hd + Hd.T).mul_(0.5)
        wd = w.double()
        qd = q.double()
        e_w = float(((wd @ Hd) * wd).sum().item())
        e_q = float(((qd @ Hd) * qd).sum().item())
    else:
        e_w = float(w.double().pow(2).sum().item())
        e_q = float(q.double().pow(2).sum().item())
    if not (math.isfinite(e_w) and math.isfinite(e_q) and e_w > 0.0 and e_q > 0.0):
        return coded, 1.0
    g = math.sqrt(e_w / e_q)
    if not math.isfinite(g) or g <= 1.0:
        return coded, 1.0
    gamma = min(float(max_gamma), g)
    rs = coded.row_scale
    rs64 = rs.double()
    rs_cand = (rs64 * gamma).float()
    valid = (rs64 > 0.0) & torch.isfinite(rs_cand) & (rs_cand >= float(f32_min))
    if not bool(valid.any()):
        return coded, 1.0
    coded.row_scale = torch.where(valid, rs_cand, rs)
    return coded, gamma


def encode(w: torch.Tensor, k: int, rows_kind: str, rows_block: int, cols_kind: str, cols_block: int,
           H: torch.Tensor | None = None, seed: int = 0, sigma_reg: float = 0.025,
           H_out: torch.Tensor | None = None, energy_preserve: str = "off", max_gamma: float = 1.50) -> Coded:
    """w [N, K] fp32 on the GPU; H [K, K] input Hessian (original basis) or None for plain MSE. H_out [N, N]: output
    factor in the rotated output basis (where the student's coded matmul produces its outputs) for two-sided LDLQ."""
    N, K = w.shape
    dev = w.device
    gen = torch.Generator().manual_seed(seed)
    su = (torch.randint(0, 2, (K,), generator=gen) * 2 - 1).float().to(dev)
    sv = (torch.randint(0, 2, (N,), generator=gen) * 2 - 1).float().to(dev)
    rows = make_side(rows_kind, N, rows_block, gen, dev)
    cols = make_side(cols_kind, K, cols_block, gen, dev)
    row_scale = w.pow(2).mean(1).sqrt().clamp_min(1e-12)
    if rows.perm is not None:
        row_scale = row_scale[rows.perm]  # side scales are stored in the coded order
    # W^ = H_r diag(1/post) P_r W P_c^T diag(1/su) H_c (su is +-1)
    wr = cols.forward(w, su)
    wr = rows.forward(wr.T, 1.0 / (sv * row_scale)).T
    rms = wr.pow(2).reshape(N, K // 16, 16).mean((0, 2)).sqrt().clamp_min(1e-12)
    scale = (rms / (SCALE_FACTOR[k] * CB_SIGMA)).half().float()
    L = None
    if H is not None:
        Hr = cols.forward(cols.forward(H.float(), su).T, su).T  # input Hessian in the rotated basis
        L = regularized_ldl(Hr, sigma_reg)
    if H_out is not None:
        Lk = L if L is not None else torch.eye(K, device=dev)
        Lk = Lk.clone()
        Lk.diagonal().fill_(1.0)
        Ln = regularized_ldl(H_out.float(), sigma_reg)
        states, _ = ldlq2(wr.T.contiguous(), Lk, Ln, scale, k)
    else:
        states, _ = ldlq(wr.T.contiguous(), L, scale, k)
    words = codec.pack_states(states.reshape(-1, 256), k).reshape(K // 16, N // 16, 8 * k)
    coded = Coded(k, words, scale.half(), su, sv, row_scale, rows, cols)
    if str(energy_preserve or "off").strip().lower() not in ("off", "0", "false", "no", "none"):
        coded, _ = apply_energy_preserving_row_scale(w, coded, H=H, mode=energy_preserve, max_gamma=max_gamma)
    return coded


def encode_rowwise(w: torch.Tensor, k: int, cols_kind: str, cols_block: int, seed: int = 0, chunk: int = 16384,
                   device="cuda") -> Coded:
    """encode() for a matrix with no row transform (embeddings), in row chunks: w [N, K] may stay in host memory.
    The s16 scales are shared by all rows, so they come from the whole matrix before any chunk is quantized."""
    N, K = w.shape
    gen = torch.Generator().manual_seed(seed)
    su = (torch.randint(0, 2, (K,), generator=gen) * 2 - 1).float().to(device)
    sv = (torch.randint(0, 2, (N,), generator=gen) * 2 - 1).float()
    rows = Side("none")
    cols = make_side(cols_kind, K, cols_block, gen, device)
    row_scale = w.float().pow(2).mean(1).sqrt().clamp_min(1e-12)
    post = (sv * row_scale).to(device)
    ss = torch.zeros(K // 16, device=device, dtype=torch.float64)
    for a in range(0, N, chunk):
        wr = cols.forward(w[a:a + chunk].to(device).float(), su) / post[a:a + chunk, None]
        ss += wr.pow(2).reshape(-1, K // 16, 16).sum((0, 2)).double()
    rms = (ss / (N * 16)).sqrt().float().clamp_min(1e-12)
    scale = (rms / (SCALE_FACTOR[k] * CB_SIGMA)).half().float()
    words = torch.empty((K // 16, N // 16, 8 * k), dtype=torch.int32)
    for a in range(0, N, chunk):
        wr = cols.forward(w[a:a + chunk].to(device).float(), su) / post[a:a + chunk, None]
        st, _ = ldlq(wr.T.contiguous(), None, scale, k)
        n = wr.shape[0]
        words[:, a // 16:(a + n) // 16] = codec.pack_states(st.reshape(-1, 256), k).reshape(K // 16, n // 16, 8 * k).cpu()
    return Coded(k, words.to(device), scale.half(), su, sv.to(device), row_scale.to(device), rows, cols)
