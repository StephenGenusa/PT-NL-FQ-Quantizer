"""Write the merged (base + LoRA) text model as BF16 safetensors, for building a generator GGUF."""
from __future__ import annotations

import argparse

import torch

from .export import Exporter
from .model_io import Checkpoint


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--lora")
    ap.add_argument("--layers", type=int, help="keep only the first n decoder layers (test slices)")
    return ap


def main():
    a = parser().parse_args()
    ck = Checkpoint(a.model, a.lora)
    config = ck.config
    if a.layers:
        from .slice_export import slice_config
        config = slice_config(config, a.layers)
    ex = Exporter(a.out, config, a.model, shard_bytes=4 << 30)
    for name in ck.keys():
        if name.startswith("mtp.") or ".visual." in name or name.startswith("model.visual"):
            continue
        if a.layers and ".layers." in name and int(name.split(".layers.")[1].split(".")[0]) >= a.layers:
            continue
        ex.add_plain(name, ck.get(name, dtype=None if name not in ck.lora else torch.bfloat16))
    ex._flush()
    ex.finish()
    # finish() adds an empty quantization_config; a plain merged model has none
    import json, pathlib
    p = pathlib.Path(a.out) / "config.json"
    c = json.loads(p.read_text())
    c.pop("quantization_config", None)
    p.write_text(json.dumps(c, indent=2))


if __name__ == "__main__":
    main()
