"""NariQ trellis codec: codebook, tile ring order and code packing (nariq/FORMAT.md, ggml/src/ggml-trellis.cpp).

A tile holds 256 weights as a circular stream of 256 k-bit chunks. Weight p (ring order) reads state s_p, the 16-bit
window that ends with chunk p, so s_{p+1} = ((s_p << k) | c_{p+1}) & 0xFFFF and chunk p is s_p's low k bits.
"""
from __future__ import annotations

import numpy as np
import torch

MUL = 0x83DCD12D
GRID_MAX = 126


def codebook_values() -> np.ndarray:
    """Integer grid value of each of the 65536 states, in [-126, 126]."""
    x = (np.arange(65536, dtype=np.uint64) * MUL) & 0xFFFFFFFF
    v = sum((x >> s) & 63 for s in (2, 10, 18, 26))
    return (v.astype(np.int32) - 126).astype(np.int16)


def ring_to_tile() -> np.ndarray:
    """Index row * 16 + col (row: output, col: input inside the tile) of each ring position p."""
    idx = np.empty(256, dtype=np.int64)
    for p in range(256):
        a, j = p >> 3, p & 7
        row = (a >> 2) + 8 * ((j >> 2) & 1)
        col = 2 * (a & 3) + (j & 1) + 8 * ((j >> 1) & 1)
        idx[p] = row * 16 + col
    assert len(set(idx.tolist())) == 256
    return idx


RING = ring_to_tile()


def pack_states(states: torch.Tensor, k: int) -> torch.Tensor:
    """Pack ring states [T, 256] into the tile streams [T, 8 k] uint32-as-int32 (stream bit q = bit 31 - q % 32 of word q / 32)."""
    t = states.shape[0]
    chunks = (states.to(torch.int64) & ((1 << k) - 1))
    shifts = torch.arange(k - 1, -1, -1, device=states.device)
    bits = ((chunks.unsqueeze(-1) >> shifts) & 1).reshape(t, 256 * k)  # MSB of each chunk first
    bits = bits.reshape(t, 8 * k, 32)
    weights = (1 << torch.arange(31, -1, -1, device=states.device, dtype=torch.int64))
    words = (bits * weights).sum(-1)
    return ((words ^ 0x80000000) - 0x80000000).to(torch.int32)  # same bits, signed


def unpack_states(words: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of pack_states: the 256 ring states of each tile stream [T, 8 k]."""
    nw = 8 * k
    w = words.to(torch.int64) & 0xFFFFFFFF
    pos = torch.arange(256, device=words.device) * k
    wi, off = pos // 32, pos % 32
    pair = (w[:, wi] << 32) | w[:, (wi + 1) % nw]
    chunks = (pair >> (64 - off - k)) & ((1 << k) - 1)  # [T, 256]
    s = torch.zeros_like(chunks)
    for j in range((16 + k - 1) // k):  # the window ending at chunk p spans the last ceil(16 / k) chunks
        s |= torch.roll(chunks, j, dims=1) << (j * k)
    return (s & 0xFFFF).to(torch.int32)


def states_consistent(states: torch.Tensor, k: int) -> bool:
    """True if every tile's states form one circular stream."""
    s = states.to(torch.int64)
    nxt = torch.roll(s, -1, dims=1)
    return bool(((nxt >> k) == (s & ((1 << (16 - k)) - 1))).all())


def tiles_from_matrix(w: torch.Tensor) -> torch.Tensor:
    """W [N, K] (rows = outputs) -> tiles [K/16, N/16, 256] in ring order."""
    n, kk = w.shape
    t = w.reshape(n // 16, 16, kk // 16, 16).permute(2, 0, 1, 3).reshape(kk // 16, n // 16, 256)
    return t[..., torch.as_tensor(RING, device=w.device)]


def matrix_from_tiles(t: torch.Tensor) -> torch.Tensor:
    """Inverse of tiles_from_matrix."""
    kt, nt, _ = t.shape
    inv = torch.empty(256, dtype=torch.long, device=t.device)
    inv[torch.as_tensor(RING, device=t.device)] = torch.arange(256, device=t.device)
    m = t[..., inv].reshape(kt, nt, 16, 16).permute(1, 2, 0, 3)
    return m.reshape(nt * 16, kt * 16)
