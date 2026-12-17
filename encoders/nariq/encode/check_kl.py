"""End-to-end gate: the KL of a produced GGUF to the BF16 GGUF, measured by the fork's llama-perplexity, must agree with
the KL of the student to the BF16 teacher measured by this encoder on the same tokens and positions.

check_compat.py only proves that a file loads and gives a finite perplexity. This check fails when the export, the
converter or the runtime changes the weights the encoder evaluated (scales on the wrong side, a lost gather, tuned
values that did not reach the file).

  1. llama-perplexity on the BF16 GGUF saves its log-probabilities for --chunks chunks of --ctx tokens of --text.
  2. llama-perplexity on the produced GGUF reports the mean KL to them (positions ctx / 2 .. ctx - 2 of each chunk).
  3. The encoder computes the same mean with the layer-streamed BF16 teacher and the student (codes, widths, tuned).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import os
import subprocess
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

from shared.paths import LLAMA_BIN_DIR, LLAMA_CPP_DIR


def run(cmd: list[str]) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    if r.returncode:
        raise SystemExit(f"{' '.join(cmd)} failed:\n{(r.stdout + r.stderr)[-2000:]}")
    return r.stdout + r.stderr


def read_tokens(path: Path) -> np.ndarray:
    """The evaluation tokens [n_chunk, n_ctx] of a llama-perplexity log-probability file."""
    with path.open("rb") as f:
        if f.read(8) != b"_logits_":
            raise SystemExit(f"{path}: not a log-probability file")
        n_ctx, _, n_chunk = struct.unpack("<Iii", f.read(12))
        return np.frombuffer(f.read(4 * n_ctx * n_chunk), dtype=np.int32).reshape(n_chunk, n_ctx).copy()


def llama_kl(exe: Path, base: Path, gguf: Path, text: Path, ctx: int, chunks: int, ngl: int, kld: Path) -> float:
    common = ["-c", str(ctx), "-b", str(ctx), "-ngl", str(ngl), "--kl-divergence-base", str(kld)]
    run([str(exe), "-m", str(base), "-f", str(text), "--chunks", str(chunks), *common])
    out = run([str(exe), "-m", str(gguf), "--kl-divergence", *common])
    m = re.search(r"Mean\s+KLD:\s+([-0-9.eE]+)", out)
    if not m:
        raise SystemExit(f"no mean KLD in the llama-perplexity output:\n{out[-2000:]}")
    return float(m.group(1))


def bos_token(base: Path) -> int | None:
    """The BOS id if the runtime prepends it to every chunk, else None."""
    fields = gguf.GGUFReader(base).fields
    add = fields.get("tokenizer.ggml.add_bos_token")
    if add is None or not bool(add.contents()):
        return None
    return int(fields["tokenizer.ggml.bos_token_id"].contents())


@torch.no_grad()
def encoder_kl(a, tokens: np.ndarray) -> float:
    from .model_io import Checkpoint
    from .qwen35 import PREFIX
    from .stream import Model
    from .student import Student, full_kl
    from .tune import load_tuned
    ck = Checkpoint(a.model, a.lora)
    M = Model(ck)
    ids = [torch.as_tensor(t, dtype=torch.long) for t in tokens]
    xs = [M.embed(t).cuda() for t in ids]
    for i in range(M.cfg.num_hidden_layers):  # BF16 teacher, one layer on the GPU at a time
        layer = M.layer(i)
        xs = [M.run_layer(layer, x) for x in xs]
        del layer
    norm = ck.get(PREFIX + "norm.weight", torch.float32, "cuda")
    head = ck.get("lm_head.weight", torch.bfloat16, "cuda")
    first = tokens.shape[1] // 2
    teacher = []
    for x in xs:
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + M.cfg.rms_norm_eps) * (1.0 + norm)
        teacher.append((x[first:-1].to(torch.bfloat16) @ head.T).float().cpu())
    del xs, M
    model = Student(ck, Path(a.work) / "codes", json.loads(Path(a.assignment).read_text()))
    if a.tuned:
        load_tuned(model, Path(a.tuned))
    total, n = 0.0, 0
    for t, tl in zip(ids, teacher):
        h = model.hidden(t)[first:-1]
        total += float(full_kl(model.logits(h), tl.cuda()).sum())
        n += h.shape[0]
    return total / n


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--base-gguf", type=Path, required=True, help="BF16 GGUF of the same model")
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--work", required=True)
    ap.add_argument("--assignment", required=True)
    ap.add_argument("--tuned")
    ap.add_argument("--bin", type=Path, default=LLAMA_BIN_DIR)
    ap.add_argument("--text", type=Path, default=LLAMA_CPP_DIR / "README.md")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--chunks", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--tol", type=float, default=0.1, help="allowed relative difference of the two KL values")
    return ap


def main():
    a = parser().parse_args()
    with tempfile.TemporaryDirectory() as d:
        kld = Path(d) / "base.kld"
        runtime = llama_kl(a.bin / "llama-perplexity", a.base_gguf, a.gguf, a.text, a.ctx, a.chunks, a.ngl, kld)
        tokens = read_tokens(kld)
    bos = bos_token(a.base_gguf)
    if bos is not None:
        tokens[:, 0] = bos
    ours = encoder_kl(a, tokens)
    rel = abs(runtime - ours) / max(ours, 1e-12)
    print(f"KL to BF16 over {tokens.shape[0]} x {tokens.shape[1] - 1 - tokens.shape[1] // 2} positions: llama.cpp {runtime:.6f}, "
          f"encoder {ours:.6f}, relative difference {rel:.1%}")
    if rel > a.tol:
        raise SystemExit(f"the file does not reproduce the encoder's KL within {a.tol:.0%}")


if __name__ == "__main__":
    main()
