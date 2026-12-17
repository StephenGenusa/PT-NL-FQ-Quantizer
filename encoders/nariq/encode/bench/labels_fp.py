"""YAQA label-sampling fingerprint: sha256 of sample_labels for fixed CPU-seeded logits (differs across GPUs if
torch.multinomial on a CUDA generator depends on the device)."""
import hashlib

import torch

from nariq.encode import yaqa

g = torch.Generator().manual_seed(4321)
logits = (torch.randn(4 * yaqa.LABEL_CHUNK, 248320, generator=g) * 3).to(torch.bfloat16)
for seq in (0, 1, 2):
    y = yaqa.sample_labels(logits.cuda(), seed=0, seq=seq)
    print(f"labels seq={seq} {hashlib.sha256(y.cpu().numpy().tobytes()).hexdigest()[:16]} "
          f"sum {int(y.sum())}", torch.cuda.get_device_name(), flush=True)
