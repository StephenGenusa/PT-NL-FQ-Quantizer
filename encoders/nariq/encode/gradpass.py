"""Score passes on the coded (student) model at an assignment {module: bits} (width allocation, paper eq. 2).

For each calibration-split agent session and module, record
  S_k = <dL/dW, W_c - W_k> against the module's other encoded widths, L the exact masked KL to the BF16 teacher.
  Writes <out>.jsonl: one line per sequence {"group", "seq", "n", "loss", "scores": {module: {k: S_k}}}. With --groups
  G the alternative codes are held in host memory for 1/G of the layers at a time (G passes). Embedding bands (2.0 bpw)
  are scored in the first pass from the gradient of the embedding output.

Two-sided rounding has its own passes on the BF16 model: yaqa.py (factors) and reencode.py apply.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import qwen35
from .calib import AGENT, Calib
from .model_io import Checkpoint
from .student import CodedEmbedding, EmbedBand, Student, Teacher, full_kl, load_module_codes


def backward_kl(model: Student, teacher: Teacher, s: int, scale: float, chunk: int = 512) -> tuple[float, int]:
    """Backpropagate scale * sum KL of sequence s (exact, full vocabulary), chunking the vocabulary projection."""
    ids, _ = teacher.calib.seq(s)
    local, th = teacher.get(s)

    def head(h):
        hs = h[local]
        hd = hs.detach().requires_grad_()
        total = 0.0
        for a in range(0, hd.shape[0], chunk):
            with torch.no_grad():
                tl = teacher.logits(th[a:a + chunk])
            loss = full_kl(model.logits(hd[a:a + chunk]), tl).sum()
            (loss * scale).backward()
            total += float(loss.detach())
        hs.backward(hd.grad)
        return total

    return model.backward(torch.as_tensor(ids, dtype=torch.long), head), int(local.numel())


def attach_alts(model: Student, codes_dir: Path, assignment: dict[str, int], widths: list[int], modules: set[str]):
    for m, cl in model.coded.items():
        cl.alts, cl.scores = [], {}
        if m not in modules or m.split(".")[-1] in ("in_proj_a", "in_proj_b"):
            continue
        for k in widths:
            if k == assignment[m] or not (codes_dir / f"w{k}" / f"{m}.json").exists():
                continue
            t, _ = load_module_codes(codes_dir, m, k, device="cpu")
            cl.alts.append((k, t[m + ".trellis"].view(torch.int32).pin_memory(), t[m + ".block_scale"].half()))


def attach_embed_alts(model: Student, codes_dir: Path, assignment: dict[str, int], widths: list[int]) -> list[str]:
    """Other widths of the embedding bands (2.0 bpw: the bands are modules of the allocation). Returns band names."""
    if not isinstance(model.embed, CodedEmbedding) or model.embed.position is None:
        return []
    names = sorted(m for m in assignment if m.startswith("embed_tokens.band"))
    for b, m in enumerate(names):
        alts = []
        for k in widths:
            if k != assignment[m] and (codes_dir / f"w{k}" / f"{m}.json").exists():
                alts.append((k, EmbedBand(*load_module_codes(codes_dir, m, k, "cpu"), m, model.device)))
        if alts:
            model.embed.alts[b] = alts
    return names


def done_records(path: Path, *keys: str) -> set[tuple]:
    """The records an earlier, interrupted run already wrote to a .jsonl output (a restart skips them)."""
    if not path.exists():
        return set()
    return {tuple(r[k] for k in keys) for r in map(json.loads, path.open()) if all(k in r for k in keys)}


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--work", required=True, help="sequential.py work dir (codes/, teacher.safetensors)")
    ap.add_argument("--assignment", required=True, help="JSON {module: bits}")
    ap.add_argument("--widths", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="use a seeded subset of the calibration sessions with at most this many tokens (0: all; pass "
                         "300000 on a 24 GB GPU)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stream-layers", choices=("auto", "on", "off"), default="auto",
                    help="stream code words from host memory one layer at a time (auto: when the longest sequence "
                         "would not fit next to resident codes)")
    ap.add_argument("--fact-group", default="", help="optional calibration group name for factual fortification sequences")
    ap.add_argument("--fact-share", type=float, default=0.0, help="total sensitivity weight share for --fact-group sequences")
    return ap


def main():
    a = parser().parse_args()
    work = Path(a.work)
    ck = Checkpoint(a.model, a.lora)
    calib = Calib.load(a.calib)
    sp = calib.split()
    assignment = json.loads(Path(a.assignment).read_text())
    model = Student(ck, work / "codes", assignment,
                    stream_layers={"auto": None, "on": True, "off": False}[a.stream_layers],
                    max_len=int(np.diff(calib.offsets).max()))
    print(f"code words {'streamed from host memory' if model.stream else 'resident on the GPU'}", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    teacher = Teacher(work / "teacher.safetensors", calib, ck)
    train = [s for s in sp["calibration"] if calib.sources[s] == AGENT and s in teacher.rows]
    train = calib.take(train, a.max_tokens or None)
    seq_weight: dict[int, float] = {}
    if a.fact_group and a.fact_share > 0.0:
        fact_s = [s for s in train if calib.groups[s] == a.fact_group]
        base_s = [s for s in train if calib.groups[s] != a.fact_group]
        n_fact = sum(calib.targets(s) for s in fact_s)
        n_base = sum(calib.targets(s) for s in base_s)
        if n_fact > 0 and n_base > 0:
            w_f = (a.fact_share / n_fact) / ((1.0 - a.fact_share) / n_base)
            for s in fact_s:
                seq_weight[s] = float(w_f)
    done = done_records(Path(a.out), "group", "seq")
    out = Path(a.out).open("a")
    n_layers = model.cfg.num_hidden_layers
    for g in range(a.groups):
        layers = range(g * n_layers // a.groups, (g + 1) * n_layers // a.groups)
        mods = {m for i in layers for m in qwen35.layer_modules(i, model.cfg.layer_types[i])}
        if g == a.groups - 1:
            mods |= {m for m in model.coded if m.startswith("lm_head.band")}
        attach_alts(model, work / "codes", assignment, a.widths, mods)
        embed_bands = attach_embed_alts(model, work / "codes", assignment, a.widths) if g == 0 else []
        for s in train:
            if (g, s) in done:
                continue
            t0 = time.time()
            loss, n = backward_kl(model, teacher, s, scale=1.0)
            scores = {m: dict(cl.scores) for m, cl in model.coded.items() if cl.scores}
            if embed_bands:
                ids = torch.as_tensor(calib.seq(s)[0], dtype=torch.long)
                for b, sk in model.embed.band_scores(ids, model.embed_grad).items():
                    scores[embed_bands[b]] = sk
            for cl in model.coded.values():
                cl.scores = {}
            rec = {"group": g, "seq": s, "n": n, "loss": loss, "scores": scores}
            if s in seq_weight:
                rec["weight"] = seq_weight[s]
            out.write(json.dumps(rec) + "\n")
            out.flush()
            print(f"group {g} seq {s}: kl {loss / max(n, 1):.5f} over {n} positions, {time.time() - t0:.1f}s",
                  flush=True)
        if embed_bands:
            model.embed.alts = {}


if __name__ == "__main__":
    main()
