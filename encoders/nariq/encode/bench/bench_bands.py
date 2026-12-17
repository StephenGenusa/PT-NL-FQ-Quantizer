"""lm_head band layout (lm_head_bands.json, as bands.head writes it) plus the encode time of band 0 at widths 2-6.
  python bench_bands.py MODEL LORA WORK"""
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

from nariq.encode import linear
from nariq.encode.bands import band_sizes
from nariq.encode.model_io import Checkpoint
from nariq.encode.sequential import load_hessians

ck, work = Checkpoint(sys.argv[1], sys.argv[2]), Path(sys.argv[3])
W = ck.get("lm_head.weight", torch.float32)
vocab_p = safe_open(str(work / "teacher.safetensors"), "pt").get_tensor("vocab_p")
order = torch.argsort(vocab_p, descending=True)
H = load_hessians(work / "hessians" / "lm_head.safetensors")["lm_head"]
sizes = band_sizes(W.shape[0])
n, rb = sizes[0]
w = W[order[:n]].cuda()
for k in (2, 3, 4, 5, 6):
    torch.cuda.synchronize(); t0 = time.time()
    linear.encode(w, k, "rht", rb, "rht", 128, H=H, seed=1000)
    torch.cuda.synchronize()
    print(f"band00 rows {n} width {k}: {time.time() - t0:.1f}s", flush=True)
meta = {"vocab_order": order.tolist(), "bands": [{"key": f"band{b:02d}", "n": m} for b, (m, _) in enumerate(sizes)]}
(work / "lm_head_bands.json").write_text(json.dumps(meta))
print(f"{len(sizes)} bands", flush=True)
