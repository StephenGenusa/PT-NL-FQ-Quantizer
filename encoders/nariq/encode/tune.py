"""Scale and norm tuning (paper section 2, fourth change), and KL evaluation.

With codes and widths fixed, train every coded matrix's s16 / pre / post (as multipliers) and every norm weight to
minimize the masked KL to the BF16 teacher on the calibration split: coding-agent traces and general replies weighted
70:30 (paper section 2). `eval` reports the KL on the development split (whole repositories never trained on), agent
and general separately; `--split reserve` reports the reserve split, kept for the final report.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .calib import AGENT, GENERAL, Calib
from .gradpass import backward_kl
from .model_io import Checkpoint
from .student import Student, Teacher, sequence_kl


def tunable(model: Student) -> dict[str, torch.nn.Parameter]:
    return {n: p for n, p in model.named_parameters() if n.endswith(("m_s16", "m_pre", "m_post", "norm.weight"))
            or n == "norm_weight"}


def load_tuned(model: Student, path: Path):
    state = load_file(str(path), device=model.device)
    params = tunable(model)
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t)


@torch.no_grad()
def evaluate(model: Student, teacher: Teacher, seqs: list[int]) -> dict[str, float]:
    tot = {AGENT: [0.0, 0], GENERAL: [0.0, 0]}
    for s in seqs:
        kl, c = sequence_kl(model, teacher, s)
        src = int(teacher.calib.sources[s])
        tot[src][0] += float(kl)
        tot[src][1] += c
    return {name: (v[0] / v[1] if v[1] else float("nan")) for name, v in (("agent", tot[AGENT]), ("general", tot[GENERAL]))}


def make_batches(train: list[int], sources, accum: int, general_share: float, rng: random.Random) -> list[list[int]]:
    """Stratify each optimizer step so every Adam step mixes agent and general sessions (no pure-general steps)."""
    agent = [s for s in train if sources[s] == AGENT]
    general = [s for s in train if sources[s] == GENERAL]
    rng.shuffle(agent)
    rng.shuffle(general)
    if not agent or not general or general_share <= 0.0 or general_share >= 1.0:
        active = general if (not agent or general_share >= 1.0) else agent
        return [active[b:b + accum] for b in range(0, len(active), accum)]
    n_steps = max(1, (len(agent) + accum - 1) // accum)
    batches = []
    for i in range(n_steps):
        ba = agent[i * len(agent) // n_steps:(i + 1) * len(agent) // n_steps]
        if len(general) >= n_steps:
            bg = general[i * len(general) // n_steps:(i + 1) * len(general) // n_steps]
        else:
            bg = [general[i % len(general)]]
        batches.append(ba + bg)
    return batches


def step_scales(weights: dict[int, float], batch: list[int], n_steps: int,
                counts: dict[int, int] | None = None) -> dict[int, float]:
    """Loss scale of each sequence of one optimizer step. The mix weights sum to 1 over the calibration split's
    targets (70:30), so scaling by n_steps / counts[s] makes every step an unbiased estimate of the 70:30 objective."""
    if counts is None:
        return {s: weights[s] * n_steps for s in batch}
    return {s: weights[s] * n_steps / counts[s] for s in batch}


def fmt(r: dict[str, float]) -> str:
    return f"agent {r['agent']:.6f}, general {r['general']:.6f}"


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("tune", "eval"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--assignment", required=True)
    ap.add_argument("--tuned", help="tuned state to load (eval) or to write (tune)")
    ap.add_argument("--split", default="development", choices=("development", "reserve"))
    ap.add_argument("--general-share", type=float, default=0.3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--norm-lr", type=float, default=2e-5)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--accum", type=int, default=2, help="agent sessions per optimizer step (general replies stratified across steps)")
    ap.add_argument("--max-tokens", type=int, default=0,
                    help="tune on a seeded subset of the calibration split of this many tokens (0: all; pass 300000 on 24 GB)")
    ap.add_argument("--stream-layers", choices=("auto", "on", "off"), default="auto",
                    help="stream code words from host memory one layer at a time (auto: when the longest sequence "
                         "would not fit next to resident codes)")
    ap.add_argument("--fact-group", default="", help="optional calibration group name for factual fortification sequences")
    ap.add_argument("--fact-share", type=float, default=0.0, help="total KL weight share for --fact-group sequences")
    return ap


def main():
    a = parser().parse_args()
    work = Path(a.work)
    ck = Checkpoint(a.model, a.lora)
    calib = Calib.load(a.calib)
    model = Student(ck, work / "codes", json.loads(Path(a.assignment).read_text()),
                    stream_layers={"auto": None, "on": True, "off": False}[a.stream_layers],
                    max_len=int(np.diff(calib.offsets).max()))
    print(f"code words {'streamed from host memory' if model.stream else 'resident on the GPU'}", flush=True)
    teacher = Teacher(work / "teacher.safetensors", calib, ck)
    sp = calib.split()
    train = calib.take([s for s in sp["calibration"] if s in teacher.rows], a.max_tokens or None)
    held = [s for s in sp[a.split] if s in teacher.rows]
    fact_seqs = [s for s in train if a.fact_group and calib.groups[s] == a.fact_group]
    base_train = [s for s in train if s not in set(fact_seqs)]
    if fact_seqs and a.fact_share > 0.0:
        base_w = calib.mix_weights(base_train, a.general_share)
        weights = {s: w * (1.0 - a.fact_share) for s, w in base_w.items()}
        n_fact_tok = sum(calib.targets(s) for s in fact_seqs)
        wf = a.fact_share / max(n_fact_tok, 1)
        for s in fact_seqs:
            weights[s] = wf
    else:
        weights = calib.mix_weights(train, a.general_share)
    for p in model.parameters():
        p.requires_grad_(False)
    params = tunable(model)
    if a.cmd == "eval":
        if a.tuned:
            load_tuned(model, Path(a.tuned))
        print(f"{a.split} KL: {fmt(evaluate(model, teacher, held))} over {len(held)} sequences")
        return
    for p in params.values():
        p.requires_grad_(True)
    scales = [p for n, p in params.items() if n.endswith(("m_s16", "m_pre", "m_post"))]
    norms = [p for n, p in params.items() if not n.endswith(("m_s16", "m_pre", "m_post"))]
    opt = torch.optim.Adam([{"params": scales, "lr": a.lr}, {"params": norms, "lr": a.norm_lr}])
    print(f"{a.split} KL before: {fmt(evaluate(model, teacher, held))}", flush=True)
    rng = random.Random(0)
    step = 0
    for epoch in range(a.epochs):
        batches = make_batches(base_train if (fact_seqs and a.fact_share > 0.0) else train, calib.sources, a.accum, a.general_share, rng)
        if fact_seqs and a.fact_share > 0.0:
            f_shuf = fact_seqs[:]
            rng.shuffle(f_shuf)
            n_steps = len(batches)
            for i in range(n_steps):
                bf = f_shuf[i * len(f_shuf) // n_steps : (i + 1) * len(f_shuf) // n_steps]
                batches[i] = batches[i] + bf
        counts = Counter(s for batch in batches for s in batch)
        for batch in batches:
            sc = step_scales(weights, batch, len(batches), counts)
            t0, loss = time.time(), 0.0
            for s in batch:
                l, _ = backward_kl(model, teacher, s, scale=sc[s])
                loss += l * sc[s]
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            print(f"epoch {epoch} step {step}: train KL {loss:.6f} ({time.time() - t0:.0f}s)", flush=True)
        print(f"{a.split} KL after epoch {epoch}: {fmt(evaluate(model, teacher, held))}", flush=True)
        save_file({n: p.detach().cpu().contiguous() for n, p in params.items()}, a.tuned)


if __name__ == "__main__":
    main()
