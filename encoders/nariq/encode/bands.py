"""Output layer and token embedding (paper section 2, third change).

lm_head: rows ranked by mean teacher probability, cut into 16 bands, each band encoded at every width with the lm_head
input Hessian; each band is a separate module of the allocation (2-bit floor). Embedding: one 2-bit matrix (no row
transform), or (2.0 bpw) 16 bands ranked by input token frequency, encoded without a Hessian (row lookups).

Band sizes follow the released files. lm_head: 1940 blocks of 128 rows, every fourth band one block larger and rotated
in 256-row blocks. Embedding (2.0 bpw): 16 equal bands of 15520 rows.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from . import linear
from .calib import Calib
from .model_io import Checkpoint
from .sequential import load_hessians, proxy_error
from .export import coded_record, coded_tensors
from safetensors.torch import save_file

PREFIX = "model.language_model."


def band_sizes(n_rows: int, n_bands: int = 16) -> list[tuple[int, int]]:
    """(rows, row block) per band."""
    units = n_rows // 128
    if units * 128 != n_rows:
        raise ValueError("vocabulary not a multiple of 128")
    base, extra = divmod(units, n_bands)
    sizes = []
    big = set(range(n_bands - 1, -1, -n_bands // max(extra, 1))[:extra]) if extra else set()
    for b in range(n_bands):
        u = base + (1 if b in big else 0)
        sizes.append((u * 128, 256 if u % 2 == 0 and b in big else 128))
    assert sum(s for s, _ in sizes) == n_rows
    return sizes


def embed_band_sizes(n_rows: int, n_bands: int = 16) -> list[int]:
    """Rows per embedding band: equal bands of whole 16-row tiles (16 x 15520 in the released 2.0 bpw file); no row
    transform, so no 128-row blocks."""
    tiles = n_rows // 16
    if tiles * 16 != n_rows:
        raise ValueError("vocabulary not a multiple of 16")
    base, extra = divmod(tiles, n_bands)
    return [16 * (base + (1 if b < extra else 0)) for b in range(n_bands)]


def save(out: Path, name: str, c: linear.Coded, extra: dict):
    out.mkdir(parents=True, exist_ok=True)
    save_file(coded_tensors(name, c), str(out / f"{name}.safetensors"))
    (out / f"{name}.json").write_text(json.dumps({**coded_record(c), **extra}))


def head(ck: Checkpoint, work: Path, widths: list[int]):
    W = ck.get("lm_head.weight", torch.float32)
    from safetensors import safe_open
    vocab_p = safe_open(str(work / "teacher.safetensors"), "pt").get_tensor("vocab_p")  # calibration agent targets
    order = torch.argsort(vocab_p, descending=True)  # banded position -> vocabulary row
    H = load_hessians(work / "hessians" / "lm_head.safetensors")["lm_head"]
    start = 0
    meta = {"vocab_order": order.tolist(), "bands": []}
    for b, (n, rb) in enumerate(band_sizes(W.shape[0])):
        rows = order[start:start + n]
        w = W[rows].cuda()
        name = f"lm_head.band{b:02d}"
        for k in widths:
            c = linear.encode(w, k, "rht", rb, "rht", 128, H=H, seed=1000 + b)
            err, ref = proxy_error(c, w, H)
            save(work / "codes" / f"w{k}", name, c, {"proxy_err": err, "proxy_ref": ref, "params": w.numel(),
                                                    "mass": float(vocab_p[rows].sum())})
            print(f"{name} rows {n} block {rb} {k}-bit rel {err / ref:.4f}", flush=True)
        meta["bands"].append({"key": f"band{b:02d}", "n": n})
        start += n
    (work / "lm_head_bands.json").write_text(json.dumps(meta))


def embed(ck: Checkpoint, work: Path, calib: Calib, widths: list[int], banded: bool):
    E = ck.get(PREFIX + "embed_tokens.weight", torch.float32)
    if not banded:
        c = linear.encode_rowwise(E, widths[0], "rht", 128, seed=999)
        save(work / "codes" / f"w{widths[0]}", "embed_tokens", c, {"params": E.numel()})
        return
    from .calib import AGENT
    idx = [i for i in calib.split()["calibration"] if calib.sources[i] == AGENT]
    ids = np.concatenate([calib.seq(i)[0] for i in idx])
    freq = np.bincount(ids, minlength=E.shape[0]).astype(np.float64)  # how often each token appears in the input
    order = torch.as_tensor(np.argsort(-freq, kind="stable"))
    start = 0
    meta = {"vocab_order": order.tolist(), "bands": []}
    for b, n in enumerate(embed_band_sizes(E.shape[0])):
        rows = order[start:start + n]
        w = E[rows].cuda()
        f = torch.as_tensor(freq[rows.numpy()], device="cuda").float()
        name = f"embed_tokens.band{b:02d}"
        for k in widths:
            c = linear.encode_rowwise(w, k, "rht", 128, seed=2000 + b)
            e = c.dense() - w
            # error weighted by how often each row is read
            save(work / "codes" / f"w{k}", name, c, {"proxy_err": float(((e ** 2).sum(1) * (f + 1)).sum()),
                                                    "proxy_ref": float(((w ** 2).sum(1) * (f + 1)).sum()),
                                                    "params": w.numel()})
        meta["bands"].append({"key": f"band{b:02d}", "n": n})
        start += n
    (work / "embed_bands.json").write_text(json.dumps(meta))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("head", "embed", "embed-bands"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--work", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--widths", type=int, nargs="+")
    return ap


def main():
    a = parser().parse_args()
    ck = Checkpoint(a.model, a.lora)
    work = Path(a.work)
    if a.what == "head":
        head(ck, work, a.widths or [2, 3, 4, 5, 6])
    elif a.what == "embed":
        embed(ck, work, None, a.widths or [2], banded=False)
    else:
        embed(ck, work, Calib.load(a.calib), a.widths or [1, 2, 3], banded=True)


if __name__ == "__main__":
    main()
