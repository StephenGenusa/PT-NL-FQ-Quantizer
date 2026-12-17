"""Assemble the final native_trellis checkpoint: coded modules at their assigned widths (with tuned scales), banded
lm_head, coded or banded embedding, and every other text tensor (with tuned norms). Convert it with
convert_hf_to_gguf.py --no-mtp."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import qwen35
from .export import Exporter
from .linear import Coded, Side
from .model_io import Checkpoint
from .student import load_module_codes, parse_side

PREFIX = qwen35.PREFIX


def coded_from(t: dict, rec: dict, name: str, tuned: dict, tkey: str | None) -> Coded:
    rk, rb = parse_side(rec["rows"])
    ck, cb = parse_side(rec["cols"])
    s16 = t[name + ".block_scale"].float()
    su = t[name + ".su"].float()
    post = (t[name + ".sv"] * t[name + ".row_scale"]).float()
    if tkey is not None and tkey + ".m_s16" in tuned:
        s16 = s16 * tuned[tkey + ".m_s16"]
        su = su * tuned[tkey + ".m_pre"]
        post = post * tuned[tkey + ".m_post"]
    return Coded(int(rec["bits"]), t[name + ".trellis"].view(torch.int32), s16.half(), su, post, torch.ones_like(post),
                 Side(rk, rb, t.get(name + ".perm_rows")), Side(ck, cb, t.get(name + ".perm_cols")))


def tuned_key(module: str, n_layers: int) -> str | None:
    """Parameter path of a module inside Student (layers.<i>.<leaf>, head_bands.<b> or embed.bands.<b>)."""
    if module.startswith(PREFIX + "layers."):
        return module[len(PREFIX):]
    if module.startswith("lm_head.band"):
        return f"head_bands.{int(module[len('lm_head.band'):])}"
    if module == "embed_tokens":
        return "embed.bands.0"
    if module.startswith("embed_tokens.band"):
        return f"embed.bands.{int(module[len('embed_tokens.band'):])}"
    return None


def plain_tensor(name: str, t: torch.Tensor, tuned: dict) -> torch.Tensor:
    """An uncoded tensor of the export: the tuned value where tuning changed it (norm weights), kept in fp32 (the
    GGUF stores norm weights as F32; BF16 would round the tuning away)."""
    key = name[len(PREFIX):] if name.startswith(PREFIX) else name
    if key in tuned:
        return tuned[key].float()
    if name == PREFIX + "norm.weight" and "norm_weight" in tuned:
        return tuned["norm_weight"].float()
    return t


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--work", required=True)
    ap.add_argument("--assignment", required=True)
    ap.add_argument("--tuned")
    ap.add_argument("--out", required=True)
    return ap


def main():
    a = parser().parse_args()
    work = Path(a.work)
    codes = work / "codes"
    ck = Checkpoint(a.model, a.lora)
    asg = json.loads(Path(a.assignment).read_text())
    tuned = load_file(a.tuned) if a.tuned else {}
    n_layers = ck.text_config()["num_hidden_layers"]
    cfg_out = json.loads(json.dumps(ck.config))
    if any(m.startswith("lm_head.band") for m in asg):
        cfg_out["tie_word_embeddings"] = False
        if "text_config" in cfg_out:
            cfg_out["text_config"]["tie_word_embeddings"] = False
    ex = Exporter(a.out, cfg_out, a.model)
    coded = {m for m in asg if m.startswith(PREFIX)}
    for name in ck.keys():
        if name.startswith("mtp.") or ".visual." in name or name.startswith("model.visual"):
            continue
        if name == "lm_head.weight" and any(m.startswith("lm_head.band") for m in asg):
            continue
        if name == PREFIX + "embed_tokens.weight" and any(m.startswith("embed_tokens") for m in asg):
            continue
        module = name[: -len(".weight")] if name.endswith(".weight") else None
        if module in coded:
            t, rec = load_module_codes(codes, module, asg[module], "cpu")
            ex.add_coded(module, coded_from(t, rec, module, tuned, tuned_key(module, n_layers)))
            continue
        ex.add_plain(name, plain_tensor(name, ck.get(name, dtype=None), tuned))
    for head, meta_file, prefix in (("lm_head", "lm_head_bands.json", ""), ("embed_tokens", "embed_bands.json", PREFIX)):
        names = sorted(m for m in asg if m.startswith(head + ".band"))
        if not names:
            continue
        meta = json.loads((work / meta_file).read_text())
        bands = []
        for b, band in enumerate(meta["bands"]):
            name = f"{head}.{band['key']}"
            t, rec = load_module_codes(codes, name, asg[name], "cpu")
            bands.append((band["n"], coded_from(t, rec, name, tuned, tuned_key(name, n_layers))))
        ex.add_banded(head, bands, torch.as_tensor(meta["vocab_order"]), prefix=prefix)
    if "embed_tokens" in asg:
        t, rec = load_module_codes(codes, "embed_tokens", asg["embed_tokens"], "cpu")
        ex.add_coded(PREFIX + "embed_tokens", coded_from(t, rec, "embed_tokens", tuned, tuned_key("embed_tokens", n_layers)))
    ex.finish()


if __name__ == "__main__":
    main()
