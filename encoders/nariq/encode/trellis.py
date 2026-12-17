"""Tail-biting trellis quantization of 256-weight tiles (CUDA Viterbi in csrc/viterbi.cu)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import torch

from . import codec

HERE = Path(__file__).resolve().parent


@lru_cache
def _ext():
    from torch.utils.cpp_extension import load
    build = HERE / "build"
    build.mkdir(exist_ok=True)
    return load(name="nariq_viterbi", sources=[str(HERE / "csrc" / "viterbi.cu")], build_directory=str(build),
                extra_cuda_cflags=["-O3"], verbose=False)


@lru_cache
def codebook(device) -> torch.Tensor:
    return torch.as_tensor(codec.codebook_values(), device=device).float()


def _batch(k: int) -> int:
    # backpointers take 256 * 2^(16-k) bytes per tile
    per_tile = 256 * (1 << (16 - k)) + 4 * 65536 + 4 * (1 << (16 - k))
    return max(64, min(4096, (1536 << 20) // per_tile))


def _run(targets: torch.Tensor, constraint: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    ext = _ext()
    T = targets.shape[0]
    states = torch.empty((T, 256), dtype=torch.int32, device=targets.device)
    err = torch.empty(T, dtype=torch.float32, device=targets.device)
    bs = _batch(k)
    nb = min(bs, T)
    cost = torch.empty(nb * 65536, dtype=torch.float32, device=targets.device)
    mbuf = torch.empty(nb << (16 - k), dtype=torch.float32, device=targets.device)
    back = torch.empty((nb * 256) << (16 - k), dtype=torch.uint8, device=targets.device)
    for a in range(0, T, bs):
        b = min(T, a + bs)
        ext.viterbi(targets[a:b], constraint[a:b], k, cost, mbuf, back, states[a:b], err[a:b])
    return states, err


def quantize_tiles(targets: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """targets [T, 256] float in grid units (ring order) -> (states [T, 256] int32 forming circular streams,
    reconstruction [T, 256] float). A first pass on the sequence rotated by half picks the wrap-around state; the
    second pass is constrained to it."""
    targets = targets.contiguous().float()
    T = targets.shape[0]
    free = torch.full((T,), -1, dtype=torch.int32, device=targets.device)
    rot, _ = _run(torch.roll(targets, -128, dims=1).contiguous(), free, k)
    wrap = rot[:, 127] & ((1 << (16 - k)) - 1)  # s_255 of the rotated pass
    states, _ = _run(targets, wrap.to(torch.int32).contiguous(), k)
    recon = codebook(targets.device)[states.long()]
    return states, recon


def decode(words: torch.Tensor, s16: torch.Tensor, k: int) -> torch.Tensor:
    """Codes [K/16, N/16, 8 k] int32 -> grid * s16 as [N, K] bf16 (rotated basis), on the GPU."""
    return _ext().decode(words.contiguous(), s16.contiguous().half(), k)
