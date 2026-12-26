"""Sequential pass over the decoder layers (stages 1-3 of nariq/encode/DESIGN.md).

For each layer: run the BF16 teacher stream through it, collect the input Hessians on the student stream (inputs that
already went through quantized layers) over the calibration-split agent sessions only (paper section 2: the rounding
statistics come from the agent traces; general data enters only scale tuning), encode every linear at each requested width, then run the student stream
through the layer quantized at the propagation width. At the end: teacher top-k log-probs at the masked positions,
the mean teacher probability of every vocabulary row (lm_head band ranking) and the lm_head input Hessian.

Work directory layout:
  hessians/layer<i>.safetensors   fp32 H / mean(diag H) per input group, plus the scale
  codes/w<k>/<module>.safetensors coded tensors as export.coded_tensors writes them
  codes/w<k>/<module>.json        record and proxy errors
  heldout/layer<i>.safetensors    input rows sampled on development-split agent sessions (two-sided test fallback)
  teacher.safetensors             teacher final hidden state at every target position (exact full-vocabulary KL with
                                  the BF16 lm_head), mean vocab probabilities on the calibration split
  state.json                      next layer and buffer checkpoints
"""
from __future__ import annotations

import argparse
import json
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from . import linear, qwen35
from .calib import AGENT, Calib
from .export import coded_record, coded_tensors
from .model_io import Checkpoint
from .stream import GROUPS, HessianHooks, Hidden, Model

PREFIX = qwen35.PREFIX


def save_hessians(path: Path, H: dict[str, torch.Tensor]):
    out = {}
    for g, h in H.items():
        s = h.diagonal().mean().clamp_min(1e-30)
        out[g] = (h / s).float().cpu()  # fp32: fp16 rounding of outlier rows can exceed the damping
        out[g + ".scale"] = s.reshape(1).cpu()
    save_file(out, str(path))


def load_hessians(path: Path, device="cuda") -> dict[str, torch.Tensor]:
    d = load_file(str(path))
    return {g: d[g].to(device).float() * d[g + ".scale"].to(device) for g in d if not g.endswith(".scale")}


def proxy_error(c: linear.Coded, w: torch.Tensor, H: torch.Tensor) -> tuple[float, float]:
    """(tr(E H E^T), tr(W H W^T)) of the coded weight against w."""
    e = c.dense() - w
    return float((e @ H * e).sum()), float((w @ H * w).sum())


def encode_module(module: str, w: torch.Tensor, H: torch.Tensor, k: int, out: Path,
                  energy_preserve: str = "off") -> linear.Coded:
    leaf = qwen35.leaf_of(module)
    rk, rb, ck_, cb = qwen35.sides_for(leaf, w.shape[0], w.shape[1])
    c = linear.encode(w, k, rk, rb, ck_, cb, H=H, seed=zlib.crc32(module.encode()), energy_preserve=energy_preserve)
    err, ref = proxy_error(c, w, H)
    out.mkdir(parents=True, exist_ok=True)
    save_file(coded_tensors(module, c), str(out / f"{module}.safetensors"))
    rec = {**coded_record(c), "proxy_err": err, "proxy_ref": ref, "params": w.numel()}
    (out / f"{module}.json").write_text(json.dumps(rec))
    return c


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lora")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--widths", type=int, nargs="*", default=[2, 3, 4, 5])
    ap.add_argument("--propagate", type=int, default=3, help="width whose reconstruction feeds the next layer")
    ap.add_argument("--stats", choices=("student", "teacher"), default="teacher",
                    help="inputs of the Hessians: the BF16 stream (default; paper l.86, QTIP, YAQA; no propagation, one "
                         "hidden-state buffer) or the quantized stream (GPTQ, EXL3)")
    ap.add_argument("--layers", type=int, help="stop after this many layers (tests)")
    ap.add_argument("--checkpoint-every", type=int, default=8)
    ap.add_argument("--heldout-rows", type=int, default=2048, help="input rows kept per group from development sessions")
    ap.add_argument("--finish-only", action="store_true", help="recompute the teacher outputs from saved buffers")
    ap.add_argument("--skip-modules", nargs="*", default=[], help="module names to keep plain BF16 (not trellis-coded)")
    ap.add_argument("--energy-preserve", choices=("off", "h", "frob"), default="off",
                    help="FITQ 2.0.1 activation-weighted (h) or Frobenius (frob) output-energy row_scale refit (+0 B)")
    return ap


def main():
    a = parser().parse_args()

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    ck = Checkpoint(a.model, a.lora)
    M = Model(ck)
    calib = Calib.load(a.calib)
    n_layers = a.layers or M.cfg.num_hidden_layers
    encode = bool(a.widths)
    state_path = work / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {"next": 0}

    T = Hidden(calib, M.cfg.hidden_size)
    S = Hidden(calib, M.cfg.hidden_size) if encode and a.stats == "student" else T
    if state["next"] == 0:
        for s in range(len(calib)):
            T.put(s, M.embed(torch.as_tensor(calib.seq(s)[0], dtype=torch.long)))
        if S is not T:
            S.data.copy_(T.data)
    else:
        T.data.copy_(torch.load(work / "buf_teacher.pt", mmap=True, weights_only=True))
        if S is not T:
            S.data.copy_(torch.load(work / "buf_student.pt", mmap=True, weights_only=True))
    print(f"{len(calib)} sequences, {calib.n_tokens} tokens; starting at layer {state['next']}", flush=True)
    calib_agent, dev_agent, stride = roles(calib, a.heldout_rows)
    if a.finish_only:
        finish(M, ck, calib, T, S, work, calib_agent, dev_agent, stride, a.heldout_rows)
        return

    layer_types = M.cfg.layer_types
    for i in range(state["next"], n_layers):
        t0 = time.time()
        layer = M.layer(i)
        hooks = HessianHooks(layer, stride=stride, max_rows=a.heldout_rows)
        for s in range(len(calib)):
            hooks.active, hooks.sampling = s in calib_agent, s in dev_agent
            if not (hooks.active or hooks.sampling or S is T):
                continue
            x = S.get(s)
            y = M.run_layer(layer, x)
            if S is T:
                T.put(s, y)
        H = hooks.result()
        (work / "hessians").mkdir(exist_ok=True)
        save_hessians(work / "hessians" / f"layer{i}.safetensors", H)
        (work / "heldout").mkdir(exist_ok=True)
        save_file(hooks.held_out(), str(work / "heldout" / f"layer{i}.safetensors"))
        if encode:
            if S is not T:
                for s in range(len(calib)):  # teacher stream through the BF16 layer
                    T.put(s, M.run_layer(layer, T.get(s)))
            overrides = {}
            skip_mods = set(a.skip_modules)
            for module in qwen35.layer_modules(i, layer_types[i]):
                if module in skip_mods:
                    continue
                leaf = qwen35.leaf_of(module)
                w = ck.get(module + ".weight", torch.float32, "cuda")
                widths = [qwen35.FIXED_BITS[leaf]] if leaf in qwen35.FIXED_BITS else a.widths
                for k in widths:
                    done = work / "codes" / f"w{k}" / f"{module}.json"
                    if done.exists():
                        c = None
                    else:
                        c = encode_module(module, w, H[GROUPS[leaf]], k, work / "codes" / f"w{k}",
                                          energy_preserve=a.energy_preserve)
                    if S is not T and k == (widths[0] if len(widths) == 1 else a.propagate):
                        if c is None:
                            c = load_coded(work / "codes" / f"w{k}", module, k)
                        overrides[leaf + ".weight"] = c.dense().to(torch.bfloat16)
                del w
            del layer
            if S is not T:
                qlayer = M.layer(i, overrides)
                for s in range(len(calib)):
                    S.put(s, M.run_layer(qlayer, S.get(s)))
                del qlayer
        torch.cuda.synchronize()
        state["next"] = i + 1
        if (i + 1) % a.checkpoint_every == 0 or i + 1 == n_layers:
            torch.save(T.data, work / "buf_teacher.pt")
            if S is not T:
                torch.save(S.data, work / "buf_student.pt")
            state_path.write_text(json.dumps(state))
        print(f"layer {i} {layer_types[i]} done in {time.time() - t0:.0f}s", flush=True)

    if n_layers == M.cfg.num_hidden_layers:
        finish(M, ck, calib, T, S, work, calib_agent, dev_agent, stride, a.heldout_rows)


def roles(calib: Calib, heldout_rows: int) -> tuple[set[int], set[int], int]:
    """Calibration-split agent sessions (statistics), development-split agent sessions (held-out samples) and the
    row stride that spreads `heldout_rows` samples over the development tokens."""
    sp = calib.split()
    calib_agent = {i for i in sp["calibration"] if calib.sources[i] == AGENT}
    dev_agent = {i for i in sp["development"] if calib.sources[i] == AGENT}
    dev_tokens = sum(len(calib.seq(i)[0]) for i in dev_agent)
    return calib_agent, dev_agent, max(1, dev_tokens // max(heldout_rows, 1))


def head_rows(xs: torch.Tensor, mask) -> torch.Tensor:
    """Rows of the final hidden states that enter the lm_head statistics: the positions whose next token is
    model-written. The loss (paper eq. 1) reads the lm_head nowhere else."""
    return xs[:-1][torch.as_tensor(np.asarray(mask[1:]), dtype=torch.bool, device=xs.device)]


def load_coded(d: Path, module: str, k: int) -> linear.Coded:
    t = load_file(str(d / f"{module}.safetensors"), device="cuda")
    rec = json.loads((d / f"{module}.json").read_text())
    from .student import parse_side
    rk, rb = parse_side(rec["rows"])
    ck_, cb = parse_side(rec["cols"])
    rows = linear.Side(rk, rb, t.get(module + ".perm_rows"))
    cols = linear.Side(ck_, cb, t.get(module + ".perm_cols"))
    return linear.Coded(rec["bits"], t[module + ".trellis"].view(torch.int32), t[module + ".block_scale"],
                        t[module + ".su"], t[module + ".sv"], t[module + ".row_scale"], rows, cols)


def finish(M: Model, ck: Checkpoint, calib: Calib, T: Hidden, S: Hidden, work: Path, calib_agent: set[int],
           dev_agent: set[int], stride: int, heldout_rows: int):
    """Teacher final hidden states at every target position (all sequences; the full teacher distribution is
    recomputed with the BF16 lm_head when needed), the mean teacher probability of every vocabulary row over the
    calibration agent targets (lm_head bands), and the lm_head input Hessian / held-out rows from the student stream
    at the target positions."""
    norm = ck.get(PREFIX + "norm.weight", torch.float32, "cuda")
    head = ck.get("lm_head.weight", torch.bfloat16, "cuda")
    eps = M.cfg.rms_norm_eps

    def final(x):
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
        return (x * (1.0 + norm)).to(torch.bfloat16)  # Qwen3.5 RMSNorm scales by (1 + w)

    hidden, pos = [], []
    vocab_p = torch.zeros(head.shape[0], device="cuda", dtype=torch.float64)
    H = torch.zeros((head.shape[1], head.shape[1]), device="cuda")
    n_h, n_vocab, nll, n_nll, held = 0, 0, 0.0, 0, []
    head_stride = max(1, sum(calib.targets(s) for s in dev_agent) // max(heldout_rows, 1))
    for s in range(len(calib)):
        tok, mask = calib.seq(s)
        target = torch.as_tensor(mask[1:], dtype=torch.bool, device="cuda")  # predicting token t + 1 at position t
        if s in calib_agent or s in dev_agent:
            xs = head_rows(final(S.get(s)), mask)
            if s in calib_agent:
                H.addmm_(xs.float().T, xs.float())
                n_h += xs.shape[0]
            elif sum(h.shape[0] for h in held) < heldout_rows:
                held.append(xs[::head_stride].cpu())
        xt = final(T.get(s))[:-1][target]
        if xt.shape[0] == 0:
            continue
        hidden.append(xt.cpu())
        pos.append(torch.nonzero(target).squeeze(1).cpu() + int(calib.offsets[s]))
        nxt = torch.as_tensor(tok[1:], device="cuda")[target].long()
        for c0 in range(0, xt.shape[0], 1024):
            lp = torch.log_softmax((xt[c0:c0 + 1024] @ head.T).float(), -1)
            if s in calib_agent:
                vocab_p += lp.exp().sum(0).double()
                n_vocab += lp.shape[0]
            nll -= float(lp.gather(1, nxt[c0:c0 + 1024, None]).sum())
            n_nll += lp.shape[0]
    save_file({"hidden": torch.cat(hidden), "positions": torch.cat(pos),
               "vocab_p": (vocab_p / max(n_vocab, 1)).float().cpu()}, str(work / "teacher.safetensors"))
    (work / "hessians").mkdir(exist_ok=True)
    save_hessians(work / "hessians" / "lm_head.safetensors", {"lm_head": H / max(n_h, 1)})
    (work / "heldout").mkdir(exist_ok=True)
    if held:
        save_file({"lm_head": torch.cat(held)[:heldout_rows]}, str(work / "heldout" / "lm_head.safetensors"))
    print(f"teacher: {n_nll} target positions, ppl {torch.tensor(nll / max(n_nll, 1)).exp():.3f}", flush=True)


if __name__ == "__main__":
    main()
