"""Viterbi fingerprint: the trellis states for fixed CPU-seeded inputs at widths 2-6 must equal the reference (the same
on the RTX 4090, A100 and RTX PRO 6000, original and launch-bounded kernel). Exits non-zero on any difference."""
import hashlib
import sys

import numpy as np
import torch

from nariq.encode import codec, trellis

EXPECTED = {2: ("7c75b7b4448b81e1", 32801.0), 3: ("4e76a5acf329aade", 43279.0), 4: ("50a9c7a7298b6960", 39868.0),
            5: ("a58acfd5df07eeac", 42403.0), 6: ("067e97a20639d1cd", 41997.0)}

sigma = float(np.std(codec.codebook_values().astype(np.float64)))
x = torch.randn(4096, 256, generator=torch.Generator().manual_seed(1234))
bad = 0
for k, (h_ref, s_ref) in EXPECTED.items():
    states, recon = trellis.quantize_tiles((x * sigma).cuda(), k)
    h = hashlib.sha256(states.cpu().numpy().astype(np.int32).tobytes()).hexdigest()[:16]
    s = recon.double().sum().item()
    ok = h == h_ref and s == s_ref
    bad += not ok
    print(f"k={k} states {h} recon_sum {s:.6f} {'ok' if ok else 'MISMATCH'}", flush=True)
print(torch.cuda.get_device_name(), "fingerprint", "ok" if not bad else "FAILED")
sys.exit(1 if bad else 0)
