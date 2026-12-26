"""Width allocation (paper section 2, eq. 3).

Per-module loss at its current width c: l_c = mean over k != c of 1/2 <G, W_c - W_k> (gradient pass scores). Other
widths: l_k = l_c * r_k / r_c, r_k the trellis code's measured MSE at width k on unit Gaussians (the paper's r_k;
`--ratio module` uses the module's own Hessian-weighted encoding error instead). Estimates from several passes are
rescaled to one width and combined by inverse variance; the allocation uses mean + 2 standard errors with a small
positive floor, then solves the multiple-choice knapsack min sum l_{m,k} s.t. C_fixed + sum n_m k_m <= B N by dynamic programming.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

# trellis MSE on unit Gaussians as this encoder reaches it (tests/test_linear.py); the paper's r_k
GAUSSIAN_MSE = {1: 0.2721, 2: 0.06849, 3: 0.01736, 4: 0.004447, 5: 0.001151, 6: 0.000302}
DEFAULT_RATIO = "gaussian"
REF = 3  # common width for combining estimates


def load_records(codes: Path) -> dict[str, dict[int, dict]]:
    recs = defaultdict(dict)
    for d in sorted(codes.glob("w*")):
        k = int(d.name[1:])
        for p in d.glob("*.json"):
            recs[p.stem][k] = json.loads(p.read_text())
    return recs


def ratio(recs, m, k, c, mode) -> float:
    if mode == "module" and k in recs[m] and c in recs[m] and recs[m][c]["proxy_err"] > 0:
        return recs[m][k]["proxy_err"] / recs[m][c]["proxy_err"]
    return GAUSSIAN_MSE[k] / GAUSSIAN_MSE[c]


def project_shrink_kl_curve(
    kl_ref: float,
    ref_width: int = REF,
    *,
    shrink_kl: float | None = None,
    energy_preserving: bool = False,
    widths: list[int] | tuple[int, ...] | None = None,
    mse_map: dict[int, float] = GAUSSIAN_MSE,
) -> dict[int, float]:
    """Project measured KL at ref_width across candidate bit widths using FITQ 2.0.1 orthogonal shrink-KL pricing.

    When shrink_kl (K_l = 0.5 * E[<g, y_layer>^2]) is provided:
      - Least-squares Q = (1 - m) W + N (energy_preserving=False):
        D(w) = F_noise * m * (1 - m) + max(K_l, F_noise) * m^2
      - Energy-preserving Q' = Q / sqrt(1 - m) (energy_preserving=True):
        D(w) = F_noise * m + K_l * (1 - sqrt(1 - m))^2
    When shrink_kl is None, reduces identically to kl_ref * mse_map[w] / mse_map[ref_width].
    Adapted from FITQ 2.0.1 by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0 License).
    """
    base = max(0.0, float(kl_ref))
    m_ref = max(float(mse_map[ref_width]), 1e-18)
    f_noise = base / m_ref
    sk_val: float | None = None
    if shrink_kl is not None:
        sk_f = float(shrink_kl)
        if not math.isfinite(sk_f):
            raise ValueError(f"non-finite shrink_kl: {shrink_kl!r}")
        sk_val = max(0.0, sk_f) if energy_preserving else max(f_noise, max(0.0, sk_f))
    cand = sorted(mse_map.keys()) if widths is None else sorted(widths)
    curve: dict[int, float] = {}
    run: float | None = None
    for k in cand:
        mk = min(1.0, max(0.0, float(mse_map[k])))
        if sk_val is None:
            v = base * (mk / m_ref)
        elif energy_preserving:
            c_eff = 1.0 - math.sqrt(max(0.0, 1.0 - mk))
            v = f_noise * mk + sk_val * (c_eff * c_eff)
        else:
            v = f_noise * mk * (1.0 - mk) + sk_val * (mk * mk)
        run = v if run is None else min(run, v)
        curve[k] = max(0.0, run)
    return curve


def allowed_widths(module: str, encoded, widths=None) -> list[int]:
    """K_m of eq. 3: the encoded widths (optionally only those in `widths`), from 2 bits for every linear layer and
    lm_head band; the embedding's bands may use 1 bit (paper section 2)."""
    low = 1 if module.startswith("embed_tokens") else 2
    return sorted(k for k in encoded if k >= low and (widths is None or k in widths))


def estimates(scores_path: Path, assignment: dict[str, int], recs, mode: str) -> dict[str, tuple[float, float]]:
    """{module: (mean, standard error)} of the loss rescaled to width REF, from one gradient pass."""
    per = defaultdict(list)  # module -> per-sequence l_c values (sums over the sequence's positions)
    total_n = 0
    seqs = set()
    with scores_path.open() as f:
        for line in f:
            r = json.loads(line)
            seqs.add(r["seq"])
            if r.get("group", 0) == 0:
                total_n += r["n"]
            for m, sk in r["scores"].items():
                vals = [0.5 * v for v in sk.values()]
                per[m].append(r.get("weight", 1.0) * sum(vals) / len(vals))
    n_seq = len(seqs)
    # Embedding bands absent from a sequence (or the whole subset) have zero loss on those sequences; pad so SE and asg keep them.
    for m in assignment:
        if m.startswith("embed_tokens.band") and m not in per and len(allowed_widths(m, recs.get(m, ()))) > 1:
            per[m] = []
    out = {}
    for m, v in per.items():
        pad = v + [0.0] * max(0, n_seq - len(v))
        arr = np.asarray(pad, dtype=np.float64) / max(total_n, 1) * max(len(pad), 1)
        c = assignment[m]
        f = ratio(recs, m, REF, c, mode)
        out[m] = (float(arr.mean()) * f, float(arr.std(ddof=1) / math.sqrt(len(arr))) * f if len(arr) > 1 else math.inf)
    return out


def combine(ests: list[dict[str, tuple[float, float]]], floor: float) -> dict[str, float]:
    out = {}
    for m in set().union(*ests):
        pairs = [e[m] for e in ests if m in e and math.isfinite(e[m][1]) and e[m][1] > 0]
        if not pairs:
            pairs = [e[m] for e in ests if m in e]
            mean, se = pairs[0][0], 0.0
        else:
            w = np.asarray([1 / s ** 2 for _, s in pairs])
            mean = float((w * np.asarray([x for x, _ in pairs])).sum() / w.sum())
            se = float(1 / math.sqrt(w.sum()))
        out[m] = max(mean + 2 * se, floor)
    return out


def _dp(cost, params, mods, unit, units):
    INF = float("inf")
    dp = np.full(units + 1, INF)
    dp[0] = 0.0
    choice = np.zeros((len(mods), units + 1), dtype=np.int8)
    for i, m in enumerate(mods):
        new = np.full(units + 1, INF)
        arg = np.zeros(units + 1, dtype=np.int8)
        for k, l in sorted(cost[m].items()):
            w = int(round(params[m] * k / unit))
            if w > units:
                continue
            cand = np.full(units + 1, INF)
            cand[w:] = dp[: units + 1 - w] + l
            better = cand < new
            new[better] = cand[better]
            arg[better] = k
        dp, choice[i] = new, arg
    feasible = np.nonzero(np.isfinite(dp))[0]
    best = dp[feasible].min()
    end = feasible[dp[feasible] <= best * (1 + 1e-12)].max()  # the fullest of the optimal allocations
    out, b = {}, end
    for i in range(len(mods) - 1, -1, -1):
        k = int(choice[i, b])
        out[mods[i]] = k
        b -= int(round(params[mods[i]] * k / unit))
    return out, float(best)


def knapsack(cost: dict[str, dict[int, float]], params: dict[str, int], budget_bits: float, units: int = 200000):
    """Multiple-choice knapsack by dynamic programming over a discretized budget, then an exact-cost check (paper):
    if the exact cost of the chosen widths exceeds the budget, the discretized budget shrinks and the DP reruns."""
    mods = sorted(cost)
    unit = budget_bits / units
    target = units + len(mods)  # per-item rounding can add up to half a unit each; the exact check enforces the limit
    for _ in range(64):
        out, best = _dp(cost, params, mods, unit, target)  # dp arrays sized to target
        used = sum(params[m] * out[m] for m in mods)
        if used <= budget_bits:
            return out, best, used
        target -= max(1, int(math.ceil((used - budget_bits) / unit)))
    raise AssertionError("knapsack: no allocation passes the exact-cost check")


def initial(codes: Path, width: int, head_width: int, embed: str | None, keep_plain: set[str] | None = None) -> dict[str, int]:
    """A starting assignment: every layer module at `width` (fixed-width modules at theirs), lm_head bands at
    `head_width`, and the embedding (`embed`: None keeps it BF16, "2" one coded matrix, "bands:<k>" bands at k)."""
    from . import qwen35
    recs = load_records(codes)
    skip = keep_plain or set()
    out = {}
    for m, by_k in recs.items():
        if m in skip:
            continue
        if m.startswith("lm_head.band"):
            out[m] = head_width
        elif m.startswith("embed_tokens"):
            continue
        else:
            fixed = qwen35.FIXED_BITS.get(qwen35.leaf_of(m))
            out[m] = fixed if fixed else width
    if embed and embed.startswith("bands:"):
        for m in recs:
            if m.startswith("embed_tokens.band"):
                out[m] = int(embed.split(":")[1])
    elif embed:
        out["embed_tokens"] = int(embed)
    return out


def dims_from_codes(codes: Path) -> dict[str, tuple[int, int]]:
    """(K, N) of every encoded module, from the shape of its trellis tensor [K/16, N/16, 16 k]."""
    from safetensors import safe_open
    out = {}
    for d in sorted(codes.glob("w*")):
        for p in d.glob("*.safetensors"):
            if p.stem in out:
                continue
            with safe_open(str(p), "pt") as f:
                kt, nt, _ = f.get_slice(p.stem + ".trellis").get_shape()
            out[p.stem] = (16 * kt, 16 * nt)
    return out


def text_params(model_dir: Path, untie_head: bool = False) -> int:
    """Parameters of the text model (everything but the vision tower and the MTP block).
    When untie_head=True and lm_head.weight is absent (tied embeddings), counts the untied lm_head rows."""
    import struct
    total = 0
    has_head = False
    embed_n = 0
    for p in sorted(model_dir.glob("*.safetensors")):
        with p.open("rb") as f:
            h = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for k, v in h.items():
            if k == "__metadata__" or k.startswith("mtp.") or "visual" in k:
                continue
            n = math.prod(v["shape"])
            total += n
            if k == "lm_head.weight":
                has_head = True
            elif k.endswith("embed_tokens.weight"):
                embed_n = n
    if untie_head and not has_head and embed_n > 0:
        total += embed_n
    return total


def budget_for(bpw: float, model_dir: Path, codes: Path, modules: list[str], fixed: dict[str, int]):
    """Bits available to the allocated modules' codes: B N minus the width-independent part and the fixed modules."""
    from . import budget
    dims = dims_from_codes(codes)
    coded = set(modules) | set(fixed)
    untie_head = any(m.startswith("lm_head.") for m in coded)
    n_text = text_params(model_dir, untie_head=untie_head)
    plain = n_text - sum(dims[m][0] * dims[m][1] for m in coded)
    assert plain >= 0, f"negative plain params ({plain}): coded params exceed text_params ({n_text})"
    fixed_part = budget.paper_bits(dims, {m: 0 for m in coded}, plain) + sum(dims[m][0] * dims[m][1] * k
                                                                             for m, k in fixed.items())
    return bpw * n_text - fixed_part, dims, n_text, plain


def parser(cmd: str | None = None) -> argparse.ArgumentParser:
    if cmd == "init":
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--codes", type=Path, required=True)
        ap.add_argument("--width", type=int, default=3)
        ap.add_argument("--head-width", type=int, default=3)
        ap.add_argument("--embed")
        ap.add_argument("--keep-plain", nargs="*", default=[], help="modules to exclude from coding (kept plain BF16)")
        ap.add_argument("--out", type=Path, required=True)
        return ap
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--codes", type=Path, required=True)
    ap.add_argument("--pass", dest="passes", nargs=2, action="append", metavar=("SCORES", "ASSIGNMENT"), required=True)
    ap.add_argument("--bpw", type=float, help="target bits per text parameter (paper's B); sets the budget exactly")
    ap.add_argument("--model", type=Path, help="model directory (text parameter count), with --bpw")
    ap.add_argument("--budget-bits", type=float, help="bits available to the allocated modules' codes (tests)")
    ap.add_argument("--widths", type=int, nargs="+", help="restrict the candidate widths (default: every encoded width)")
    ap.add_argument("--ratio", choices=("module", "gaussian"), default=DEFAULT_RATIO)
    ap.add_argument("--floor", type=float, default=1e-7)
    ap.add_argument("--fixed", type=Path, help="JSON {module: bits} kept out of the allocation")
    ap.add_argument("--shrink-kl", type=Path, help="optional JSON {module: K_l} for FITQ 2.0.1 shrink-KL curve pricing")
    ap.add_argument("--energy-preserving", action="store_true",
                    help="use energy-preserving gamma_H shrink-KL curve (pair with --shrink-kl)")
    ap.add_argument("--out", type=Path, required=True)
    return ap


def main():
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "init":
        a = parser("init").parse_args()
        a.out.write_text(json.dumps(initial(a.codes, a.width, a.head_width, a.embed, set(a.keep_plain)), indent=1, sort_keys=True))
        return
    a = parser().parse_args()
    recs = load_records(a.codes)
    ests = [estimates(Path(s), json.loads(Path(asg).read_text()), recs, a.ratio) for s, asg in a.passes]
    loss_ref = combine(ests, a.floor)
    fixed = json.loads(a.fixed.read_text()) if a.fixed else {}
    shrink_map = json.loads(a.shrink_kl.read_text()) if a.shrink_kl else {}
    params = {m: next(iter(recs[m].values()))["params"] for m in recs}
    cost = {}
    for m, l in loss_ref.items():
        if m in fixed:
            continue
        ks = allowed_widths(m, recs[m], a.widths)
        if m in shrink_map and a.ratio == "gaussian":
            cost[m] = project_shrink_kl_curve(
                l, REF, shrink_kl=float(shrink_map[m]), energy_preserving=a.energy_preserving, widths=ks,
            )
        else:
            cost[m] = {k: l * ratio(recs, m, k, REF, a.ratio) for k in ks}
    if a.bpw is not None:
        budget, dims, n_text, plain = budget_for(a.bpw, a.model, a.codes, list(cost), fixed)
    else:
        budget = a.budget_bits - sum(params[m] * k for m, k in fixed.items())
    choice, total, used = knapsack(cost, params, budget)
    choice.update(fixed)
    if a.bpw is not None:  # exact-cost check of the whole file under the budget convention
        from . import budget as B
        bits = B.paper_bits(dims, choice, plain)
        if bits > a.bpw * n_text:
            raise AssertionError(f"allocation uses {bits / n_text:.5f} bpw > {a.bpw}")
        print(f"exact cost: {bits / n_text:.5f} bpw (budget convention), file tensor data "
              f"{B.file_bits(dims, choice, plain, sum(1 for h in ('lm_head', 'embed_tokens.band') if any(m.startswith(h) for m in choice)), 248320) / n_text:.5f} bpw")
    a.out.write_text(json.dumps(choice, indent=1, sort_keys=True))
    hist = defaultdict(int)
    for m, k in choice.items():
        hist[k] += params[m]
    print(f"predicted loss {total:.6g}; bits used {used:.4g} of {budget:.4g}; "
          + ", ".join(f"{k}-bit {v / sum(hist.values()):.1%}" for k, v in sorted(hist.items())))


if __name__ == "__main__":
    main()
