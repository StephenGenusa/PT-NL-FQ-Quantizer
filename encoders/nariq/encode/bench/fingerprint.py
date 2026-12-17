"""Viterbi fingerprint: sha256 of the trellis states for fixed CPU-seeded inputs at widths 2-6 (compare across GPUs
and kernel builds; identical hashes mean identical encodes)."""
import hashlib

import numpy as np
import torch

from nariq.encode import codec, trellis

sigma = float(np.std(codec.codebook_values().astype(np.float64)))
g = torch.Generator().manual_seed(1234)
x = torch.randn(4096, 256, generator=g)
for k in (2, 3, 4, 5, 6):
    states, recon = trellis.quantize_tiles((x * sigma).cuda(), k)
    h = hashlib.sha256(states.cpu().numpy().astype(np.int32).tobytes()).hexdigest()[:16]
    print(f"fingerprint k={k} states {h} recon_sum {recon.double().sum().item():.6f}", flush=True)
