"""Export the first n layers of a model twice: merged BF16 and trellis-coded (plain MSE rounding), for format checks."""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import torch

from . import linear, qwen35
from .export import Exporter
from .model_io import Checkpoint


def slice_config(config: dict, n: int) -> dict:
    c = json.loads(json.dumps(config))
    tc = c.get("text_config", c)
    tc["num_hidden_layers"] = n
    tc["layer_types"] = tc["layer_types"][:n]
    tc["mtp_num_hidden_layers"] = 0
    return c


def keep(name: str, n: int) -> bool:
    if name.startswith("mtp.") or ".visual." in name or name.startswith("model.visual"):
        return False
    if ".layers." in name:
        return int(name.split(".layers.")[1].split(".")[0]) < n
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--lora")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--bits", type=int, default=3)
    a = ap.parse_args()
    ck = Checkpoint(a.model, a.lora)
    cfg = slice_config(ck.config, a.layers)
    coded = set(m + ".weight" for m in qwen35.coded_modules(cfg.get("text_config", cfg)))
    names = [k for k in ck.keys() if keep(k, a.layers)]
    ref = Exporter(Path(a.out) / "bf16", cfg, a.model)
    trl = Exporter(Path(a.out) / f"trellis{a.bits}", cfg, a.model)
    for name in names:
        t = ck.get(name, torch.bfloat16)
        ref.add_plain(name, t)
        if name in coded:
            module = name[: -len(".weight")]
            leaf = qwen35.leaf_of(module)
            rk, rb, ckind, cb = qwen35.SIDES[leaf]
            bits = qwen35.FIXED_BITS.get(leaf, a.bits)
            c = linear.encode(t.float().cuda(), bits, rk, rb, ckind, cb, seed=zlib.crc32(module.encode()))
            w = t.float().cuda()
            rel = float(((c.dense() - w) ** 2).sum() / (w ** 2).sum())
            print(f"{module:<55} {bits} bits rel err {rel:.4f}", flush=True)
            trl.add_coded(module, c)
        else:
            trl.add_plain(name, t)
    ref.finish()
    trl.finish()


if __name__ == "__main__":
    main()
