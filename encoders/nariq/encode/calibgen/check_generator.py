"""How far the calibration generator (sampling at temperature T, top-p 1) is from BF16 on the agent sessions it wrote,
measured with the BF16 teacher of a sequential.py work dir (teacher.safetensors). General replies use different
sampling parameters and are skipped.

At every model-written target y, with p_T the BF16 distribution at temperature T: if the generator were BF16, the
surprisal -log p_T(y) would average to the entropy H(p_T). The excess mean(-log p_T(y) - H(p_T)) estimates
KL(q_T || p_T) + H(q_T) - H(p_T), about the generator's divergence from BF16; its z score uses the per-position
variance of the surprisal under p_T. Also observed against expected rates of the BF16 top-1 token and of tokens BF16
gives under 1e-3, and the most surprising targets with context (artifacts cluster, a diffuse shift does not).
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from ..calib import AGENT, Calib
from ..model_io import Checkpoint
from ..student import Teacher


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--tokenizer")
    ap.add_argument("--show", type=int, default=25)
    ap.add_argument("--out", required=True, help="JSON summary")
    return ap


def main():
    a = parser().parse_args()
    calib = Calib.load(a.calib)
    teacher = Teacher(Path(a.work) / "teacher.safetensors", calib, Checkpoint(a.model, a.lora))
    tot = {"n": 0, "excess": 0.0, "var": 0.0, "nll": 0.0, "top1_obs": 0.0, "top1_exp": 0.0,
           "rare_obs": 0.0, "rare_exp": 0.0}
    per_seq, worst = [], []
    for s in sorted(teacher.rows):
        if calib.sources[s] != AGENT:
            continue
        ids, _ = calib.seq(s)
        local, h = teacher.get(s)
        y = torch.as_tensor(ids, device="cuda").long()[local + 1]
        acc = {k: 0.0 for k in tot}
        for c in range(0, h.shape[0], 512):
            z = teacher.logits(h[c:c + 512])
            yc = y[c:c + 512]
            lp = torch.log_softmax(z, -1)
            lt = torch.log_softmax(z / a.temp, -1)
            pt = lt.exp()
            sur = -lt.gather(1, yc[:, None]).squeeze(1)
            ent = -(pt * lt).sum(-1)
            var = (pt * lt.square()).sum(-1) - ent.square()
            rare = pt < 1e-3
            top = lt.argmax(-1)
            acc["n"] += yc.numel()
            acc["excess"] += float((sur - ent).sum())
            acc["var"] += float(var.sum())
            acc["nll"] += float(-lp.gather(1, yc[:, None]).sum())
            acc["top1_obs"] += float((top == yc).sum())
            acc["top1_exp"] += float(pt.gather(1, top[:, None]).sum())
            acc["rare_obs"] += float(rare.gather(1, yc[:, None]).sum())
            acc["rare_exp"] += float((pt * rare).sum())
            for i in torch.topk(sur - ent, min(a.show, yc.numel())).indices.tolist():
                worst.append((float(sur[i] - ent[i]), float(lp[i, yc[i]].exp()), s, int(local[c + i]) + 1))
        for k in tot:
            tot[k] += acc[k]
        per_seq.append({"seq": s, "targets": int(acc["n"]), "excess": acc["excess"] / acc["n"],
                        "z": acc["excess"] / math.sqrt(acc["var"])})
    n = tot["n"]
    summary = {"targets": int(n), "temp": a.temp,
               "excess_nats_per_token": tot["excess"] / n, "excess_se": math.sqrt(tot["var"]) / n,
               "z": tot["excess"] / math.sqrt(tot["var"]), "bf16_nll": tot["nll"] / n,
               "top1_observed": tot["top1_obs"] / n, "top1_expected": tot["top1_exp"] / n,
               "rare_observed": tot["rare_obs"] / n, "rare_expected": tot["rare_exp"] / n, "per_seq": per_seq}
    worst.sort(reverse=True)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
    shown = []
    for ex, p, s, t in worst[:a.show]:
        ids, _ = calib.seq(s)
        r = {"excess": round(ex, 2), "p_bf16": p, "seq": s, "pos": t}
        if tok:
            r["context"] = tok.decode(ids[max(0, t - 12):t])
            r["token"] = tok.decode(ids[t:t + 1])
        shown.append(r)
    summary["most_surprising"] = shown
    Path(a.out).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k not in ("most_surprising",)}, indent=1))
    for r in shown:
        print(r)


if __name__ == "__main__":
    main()
