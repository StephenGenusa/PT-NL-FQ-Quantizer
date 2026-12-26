"""Two-sided rounding (paper section 2): "We retain input-only rounding unless two-sided rounding lowers held-out
curvature-weighted error by at least 5%".

two_sided() encodes one module with its YAQA Kronecker factors H_in, H_out (Sketch A on the BF16 model, yaqa.py) at
YAQA's damping (0.01 on both factors after unit-mean-diagonal scaling, its quantize_finetune_llama.py default) and
compares it with the module's input-only codes on held-out rows (development-split repositories). With paired rows
(yaqa.py heldout_g {"X", "G"}) the error is the per-token curvature mean_t (g_t^T E x_t)^2
(fisher.paired_heldout_error). Without X (a heldout_g written before paired rows) it falls back to tr(E^T H_out E H_in)
estimated as ||G E X^T||^2 / (n m) with X from sequential.py heldout/; there G is rotated into the coded module's
output basis. The better code is kept; kept two-sided codes replace codes/w<k>/<module>.* and the input-only files
move to codes/w<k>/onesided/. A later call on the same module compares with the saved input-only codes again.

  reencode.py apply --model M --lora L --work W --assignment A --out O.jsonl   every module at its assigned width
  reencode.py restore --work W   puts all input-only codes back (before the score passes of another budget, so every
                                 width is scored on the same kind of codes)
"""
from __future__ import annotations

import argparse
import json
import shutil
import zlib
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from . import linear, qwen35
from .export import coded_tensors
from .fisher import heldout_error, paired_heldout_error
from .sequential import load_hessians
from .stream import GROUPS
from .student import load_module_codes, parse_side


def coded_of(t: dict, rec: dict, name: str, k: int) -> linear.Coded:
    rk, rb = parse_side(rec["rows"])
    ck, cb = parse_side(rec["cols"])
    return linear.Coded(k, t[name + ".trellis"].view(torch.int32), t[name + ".block_scale"], t[name + ".su"],
                        t[name + ".sv"], t[name + ".row_scale"], linear.Side(rk, rb, t.get(name + ".perm_rows")),
                        linear.Side(ck, cb, t.get(name + ".perm_cols")))


TWO_SIDED_SIGMA_REG = 0.01  # YAQA; input-only rounding keeps exllamav3's 0.025


def rotate_rows(c: linear.Coded, G: torch.Tensor) -> torch.Tensor:
    """Output-gradient rows [R, N] from the original output basis into the coded module's rotated one: the weight is
    P^T D R^T W_rot (D = diag(sv * row_scale)), so g_rot = R D P g keeps g^T E x."""
    return c.rows.forward(G, c.sv * c.row_scale)


def rotate_factor(c: linear.Coded, H: torch.Tensor) -> torch.Tensor:
    """An output-side factor E[g g^T] [N, N] into the rotated basis: R D P H P^T D R^T."""
    return rotate_rows(c, rotate_rows(c, H).T).T


def rotated_error(c: linear.Coded, w: torch.Tensor) -> torch.Tensor:
    """Error with rows in the rotated output basis (where H_out and G live) and columns in the original input basis
    (where H_in and X live)."""
    return c.rows.forward((c.dense() - w).T, 1.0 / (c.sv * c.row_scale)).T


def inputs_of(work: Path, module: str) -> tuple[str, str, str]:
    """(Hessian file key, group in it, held-out file key) of a module."""
    if module.startswith("lm_head.band"):
        return "lm_head", "lm_head", "lm_head"
    layer = int(module.split(".layers.")[1].split(".")[0])
    return f"layer{layer}", GROUPS[qwen35.leaf_of(module)], f"layer{layer}"


def module_weight(ck, work: Path, module: str) -> torch.Tensor:
    if module.startswith("lm_head.band"):
        meta = json.loads((work / "lm_head_bands.json").read_text())
        b = int(module[len("lm_head.band"):])
        start = sum(x["n"] for x in meta["bands"][:b])
        rows = torch.as_tensor(meta["vocab_order"][start:start + meta["bands"][b]["n"]])
        return ck.get("lm_head.weight", torch.float32)[rows].cuda()
    return ck.get(module + ".weight", torch.float32, "cuda")


def seed_of(module: str) -> int:
    if module.startswith("lm_head.band"):
        return 1000 + int(module[len("lm_head.band"):])
    return zlib.crc32(module.encode())


def two_sided(work: Path, ck, module: str, k: int, H_in: torch.Tensor, H_out: torch.Tensor, X_ho: torch.Tensor,
              G_ho: torch.Tensor, min_gain: float = 0.05, sigma_reg: float = TWO_SIDED_SIGMA_REG,
              paired: bool = False, energy_preserve: str = "off") -> dict:
    """H_in [K, K], X_ho in the original input basis; H_out [N, N], G_ho in the original output basis. When paired is
    True, (X_ho, G_ho) are matched per-token dev rows and the gate measures exact Sketch A curvature mean (g^T E x)^2."""
    d = work / "codes" / f"w{k}"
    back = d / "onesided"
    again = (back / f"{module}.json").exists()  # re-encoded by an earlier run: the rule still compares with input-only
    t = load_file(str((back if again else d) / f"{module}.safetensors"), device="cuda")
    rec = json.loads(((back if again else d) / f"{module}.json").read_text())
    c1 = coded_of(t, rec, module, k)
    w = module_weight(ck, work, module)
    c2 = linear.encode(w, k, c1.rows.kind, c1.rows.block, c1.cols.kind, c1.cols.block, H=H_in, seed=seed_of(module),
                       H_out=rotate_factor(c1, H_out.cuda().float()), sigma_reg=sigma_reg,
                       energy_preserve=energy_preserve)
    X = X_ho.cuda().float()
    if paired:
        G = G_ho.cuda().float()
        e1, e2 = paired_heldout_error(c1.dense() - w, G, X), paired_heldout_error(c2.dense() - w, G, X)
    else:
        G = rotate_rows(c1, G_ho.cuda().float())
        e1, e2 = heldout_error(rotated_error(c1, w), G, X), heldout_error(rotated_error(c2, w), G, X)
    keep = e2 < (1 - min_gain) * e1
    if keep:
        back.mkdir(exist_ok=True)
        if not again:
            for ext in (".safetensors", ".json"):
                shutil.move(str(d / f"{module}{ext}"), str(back / f"{module}{ext}"))
        save_file(coded_tensors(module, c2), str(d / f"{module}.safetensors"))
        (d / f"{module}.json").write_text(json.dumps({**rec, "two_sided": True}))
    elif again:
        for ext in (".safetensors", ".json"):
            shutil.move(str(back / f"{module}{ext}"), str(d / f"{module}{ext}"))
    return {"heldout_one_sided": e1, "heldout_two_sided": e2, "kept_two_sided": bool(keep)}


def apply(work: Path, ck, assignment: dict[str, int], out: Path, min_gain: float = 0.05,
          sigma_reg: float = TWO_SIDED_SIGMA_REG, energy_preserve: str = "off") -> int:
    """two_sided() for every module of the assignment that has YAQA factors (yaqa.py), appending one record per module
    to out; modules already in out are skipped. Returns the number of modules done now."""
    from .gradpass import done_records
    from .yaqa import FactorStore
    s_in, s_out = FactorStore(work / "yaqa", "hin"), FactorStore(work / "yaqa", "hout")
    done = done_records(out, "module")
    xs, n = {}, 0
    with out.open("a") as f:
        for m, k in assignment.items():
            if m.startswith("embed_tokens") or (m,) in done or not (s_in.has(m) and s_out.has(m)):
                continue
            gp = work / "yaqa" / "heldout_g" / f"{m}.safetensors"
            if not gp.exists():
                print(f"{m}: no held-out rows, input-only codes kept", flush=True)
                continue
            gd = load_file(str(gp))
            if "X" in gd:
                X_ho, paired = gd["X"], True
            else:
                _, group, xkey = inputs_of(work, m)
                if xkey not in xs:
                    xs.clear()
                    xs[xkey] = load_file(str(work / "heldout" / f"{xkey}.safetensors"))
                if group not in xs[xkey]:
                    print(f"{m}: no held-out rows, input-only codes kept", flush=True)
                    continue
                X_ho, paired = xs[xkey][group], False
            r = two_sided(work, ck, m, k, s_in.get(m), s_out.get(m), X_ho, gd["G"], min_gain, sigma_reg,
                          paired=paired, energy_preserve=energy_preserve)
            f.write(json.dumps({"module": m, "bits": k, **r}) + "\n")
            f.flush()
            n += 1
            print(f"{m.replace(qwen35.PREFIX, ''):<45} {k}-bit held-out two/one "
                  f"{r['heldout_two_sided'] / max(r['heldout_one_sided'], 1e-30):.3f} "
                  f"{'two-sided' if r['kept_two_sided'] else 'input-only'}", flush=True)
    return n


def restore(work: Path) -> int:
    """Put the input-only codes back (before the gradient passes of another budget). Returns the number of modules."""
    n = 0
    for back in sorted((work / "codes").glob("w*/onesided")):
        for p in sorted(back.glob("*.json")):
            for ext in (".safetensors", ".json"):
                shutil.move(str(back / (p.stem + ext)), str(back.parent / (p.stem + ext)))
            n += 1
    return n


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("apply", "restore"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--model")
    ap.add_argument("--lora")
    ap.add_argument("--assignment", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--min-gain", type=float, default=0.05)
    ap.add_argument("--sigma-reg", type=float, default=TWO_SIDED_SIGMA_REG)
    ap.add_argument("--energy-preserve", choices=("off", "h", "frob"), default="off",
                    help="FITQ 2.0.1 activation-weighted (h) or Frobenius (frob) output-energy row_scale refit (+0 B)")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    if a.cmd == "restore":
        print(f"{restore(a.work)} modules restored to input-only codes")
    else:
        from .model_io import Checkpoint
        n = apply(a.work, Checkpoint(a.model, a.lora), json.loads(a.assignment.read_text()), a.out, a.min_gain,
                  a.sigma_reg, energy_preserve=a.energy_preserve)
        recs = [json.loads(l) for l in a.out.open()]
        kept = sum(r["kept_two_sided"] for r in recs)
        print(f"{n} modules re-encoded now; {kept} of {len(recs)} use two-sided codes")
