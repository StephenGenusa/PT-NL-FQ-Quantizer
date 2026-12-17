"""Peak GPU memory of a KL gradient pass through a streamed student at several sequence lengths (the session cap).

  MODE=tune|scores python -m nariq.encode.measure_cap WORK MODEL ASSIGNMENT N1 N2 ...
"""
import json
import os
import sys
import time
from pathlib import Path

import torch

from nariq.encode.model_io import Checkpoint
from nariq.encode.student import Student, full_kl

work, model_dir, asg_path = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
ck = Checkpoint(model_dir)
model = Student(ck, work / "codes", json.loads(asg_path.read_text()), stream_layers=True)
for p in model.parameters():
    p.requires_grad_(False)
MODE = os.environ.get("MODE", "tune")
for p in (model.scale_parameters() + model.norm_parameters()) if MODE == "tune" else []:
    p.requires_grad_(True)  # tuning: every scale and norm takes gradients
V, H = model.cfg.vocab_size, model.cfg.hidden_size
teacher_head = torch.empty(V, H, dtype=torch.bfloat16, device="cuda")  # the BF16 teacher lm_head
torch.cuda.synchronize()
resident = torch.cuda.memory_allocated()
print(f"resident (slice student streamed + teacher head): {resident / 2**30:.2f} GiB; "
      f"layer code words on GPU: {sum(m.words.is_cuda for m in model.coded.values() if hasattr(m, '_words_host'))}", flush=True)
for n in [int(x) for x in sys.argv[4:]]:
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    ids = torch.randint(0, V, (n,))
    tgt = torch.rand(n) < 0.3
    th = torch.randn(int(tgt.sum()), H, device="cuda").to(torch.bfloat16)
    def head(h):
        hs = h[tgt.cuda()]
        hd = hs.detach().requires_grad_()
        for a in range(0, hd.shape[0], 512):
            with torch.no_grad():
                tl = (th[a:a + 512] @ teacher_head.T).float()
            full_kl(model.logits(hd[a:a + 512]), tl).sum().backward()
        hs.backward(hd.grad)
        return 0.0
    t0 = time.time()
    try:
        model.backward(ids, head)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()
        print(f"{n} tokens: peak {peak / 2**30:.2f} GiB, above resident {(peak - resident) / 2**30:.2f} GiB, "
              f"{time.time() - t0:.1f}s", flush=True)
    except torch.OutOfMemoryError:
        print(f"{n} tokens: OOM", flush=True)
        break
    del th
    for p in model.parameters():
        p.grad = None
