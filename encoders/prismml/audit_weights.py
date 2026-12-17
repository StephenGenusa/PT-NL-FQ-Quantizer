# Pre-quantization CPU weight anomaly audit (adapted from platos_key.wsp Part A).
# Scans every 1D/2D language-model tensor in a Hugging Face safetensors checkpoint for:
#   - row / column norm outliers (max/p99, max/median)
#   - 1D norm weight outliers (accounting for Qwen3.5's 1+w RMSNorm convention)
#   - low stable rank (spectral concentration / rank-1 spikes)
#   - near-zero / dead rows (which need explicit zero-masking in PTQ/QAT)
#
#   CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/audit_weights.py "$MODELS_DIR/Qwen3.5-2B"
import argparse
import json
import math
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tern as T


def inspect_tensor(w, name, svd_max_dim=64, near_zero_rel_tol=1e-3, is_one_plus_norm=False):
    wf = w.detach().float()
    if is_one_plus_norm:
        wf = wf + 1.0
    shape = list(wf.shape)
    frob = float(torch.linalg.norm(wf).item())
    rms = float(math.sqrt(float((wf * wf).mean().item()))) if wf.numel() else 0.0
    max_abs = float(wf.abs().max().item()) if wf.numel() else 0.0

    if wf.ndim == 1:
        abs_w = wf.abs()
        med = float(abs_w.median().item())
        p99 = float(torch.quantile(torch.sort(abs_w).values[:-1], 0.99).item()) if abs_w.numel() >= 3 else max_abs
        top_idx = int(abs_w.argmax().item()) if abs_w.numel() else None
        near_zero = int((abs_w < near_zero_rel_tol * max(med, 1e-12)).sum().item())
        return dict(
            name=name, shape=shape, frob=round(frob, 4), rms=round(rms, 6), max_abs=round(max_abs, 6),
            row_max_to_p99=round(max_abs / max(p99, 1e-12), 4),
            row_max_to_med=round(max_abs / max(med, 1e-12), 4),
            top_row=top_idx, near_zero_rows=near_zero,
        )

    w2 = wf.reshape(wf.shape[0], -1)
    rn = torch.linalg.norm(w2, dim=1)
    cn = torch.linalg.norm(w2, dim=0)
    r_max, r_med = float(rn.max().item()), float(rn.median().item())
    r_p99 = float(torch.quantile(torch.sort(rn).values[:-1], 0.99).item()) if rn.numel() >= 3 else r_max
    c_max, c_med = float(cn.max().item()), float(cn.median().item())
    c_p99 = float(torch.quantile(torch.sort(cn).values[:-1], 0.99).item()) if cn.numel() >= 3 else c_max
    near_zero = int((rn < near_zero_rel_tol * max(r_med, 1e-12)).sum().item())
    near_zero_cols = int((cn < near_zero_rel_tol * max(c_med, 1e-12)).sum().item())

    min_dim = min(w2.shape[0], w2.shape[1])
    if min_dim <= svd_max_dim:
        svals = torch.linalg.svdvals(w2)
    else:
        torch.manual_seed(0)
        _, svals, _ = torch.svd_lowrank(w2, q=min(svd_max_dim, min_dim), niter=2)
    s1 = float(svals[0].item()) if svals.numel() else 0.0
    s2 = float(svals[1].item()) if svals.numel() > 1 else 0.0
    stable_rank = (frob * frob) / max(s1 * s1, 1e-12)

    return dict(
        name=name, shape=shape, frob=round(frob, 4), rms=round(rms, 6), max_abs=round(max_abs, 6),
        s1=round(s1, 4), s1_over_s2=round(s1 / max(s2, 1e-12), 3), stable_rank=round(stable_rank, 2),
        row_max_to_p99=round(r_max / max(r_p99, 1e-12), 4),
        row_max_to_med=round(r_max / max(r_med, 1e-12), 4),
        col_max_to_p99=round(c_max / max(c_p99, 1e-12), 4),
        col_max_to_med=round(c_max / max(c_med, 1e-12), 4),
        top_row=int(rn.argmax().item()), top_col=int(cn.argmax().item()),
        near_zero_rows=near_zero, near_zero_cols=near_zero_cols,
    )


def detect_anomalies(reports, row_thr=4.0, col_thr=4.0, norm_thr=6.0, min_sr=4.0, spike_thr=3.0):
    out = []
    for r in reports:
        if len(r["shape"]) == 1:
            if r["row_max_to_p99"] >= norm_thr:
                out.append((r["row_max_to_p99"], "norm_weight_outlier", r["name"],
                            f"1D max/p99={r['row_max_to_p99']:.2f}x (max/med={r['row_max_to_med']:.2f}x) at idx={r['top_row']}"))
            continue
        if r["row_max_to_p99"] >= row_thr:
            out.append((r["row_max_to_p99"], "row_outlier", r["name"],
                        f"row max/p99={r['row_max_to_p99']:.2f}x (max/med={r['row_max_to_med']:.2f}x) at row={r['top_row']}"))
        if r["col_max_to_p99"] >= col_thr:
            out.append((r["col_max_to_p99"], "col_outlier", r["name"],
                        f"col max/p99={r['col_max_to_p99']:.2f}x (max/med={r['col_max_to_med']:.2f}x) at col={r['top_col']}"))
        if min(r["shape"]) >= 16 and r["stable_rank"] < min_sr:
            out.append((min_sr / max(r["stable_rank"], 1e-6), "low_stable_rank", r["name"],
                        f"stable_rank={r['stable_rank']:.2f} (< {min_sr})"))
        if min(r["shape"]) >= 16 and r["s1_over_s2"] >= spike_thr:
            out.append((r["s1_over_s2"], "spectral_spike", r["name"],
                        f"s1/s2={r['s1_over_s2']:.2f}x (s1={r['s1']}, stable_rank={r['stable_rank']})"))
        if r["near_zero_rows"] > 0:
            out.append((float(r["near_zero_rows"]), "near_zero_rows", r["name"],
                        f"{r['near_zero_rows']}/{r['shape'][0]} near-zero rows"))
        if r["near_zero_cols"] > 0:
            out.append((float(r["near_zero_cols"]), "near_zero_cols", r["name"],
                        f"{r['near_zero_cols']}/{r['shape'][1]} near-zero cols"))
    out.sort(key=lambda x: x[0], reverse=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir", nargs="?", default=T.BASE_DIR)
    ap.add_argument("--json-out", default="")
    a = ap.parse_args()

    tens = T.base_tensors(a.model_dir)
    one_plus_suffixes = ("input_layernorm.weight", "post_attention_layernorm.weight",
                         "q_norm.weight", "k_norm.weight", "norm.weight")
    reports = []
    for k in sorted(tens):
        w = tens[k]
        if w.ndim not in (1, 2):
            continue
        is_1p = w.ndim == 1 and k.endswith(one_plus_suffixes) and "linear_attn.norm.weight" not in k
        reports.append(inspect_tensor(w, k, is_one_plus_norm=is_1p))

    anomalies = detect_anomalies(reports)
    print(f"Audited {len(reports)} language-model tensors in {a.model_dir}; flagged {len(anomalies)} anomalies:\n")
    by_kind = {}
    for sev, kind, name, detail in anomalies:
        by_kind.setdefault(kind, []).append((sev, name, detail))
    for kind, items in sorted(by_kind.items()):
        print(f"=== {kind} ({len(items)}) ===")
        for sev, name, detail in items[:15]:
            short = name.replace(T.PRE, "")
            print(f"  {short:48s} {detail}")
        if len(items) > 15:
            print(f"  ... (+{len(items) - 15} more)")
        print()

    if a.json_out:
        with open(a.json_out, "w") as f:
            json.dump(dict(model=a.model_dir, audited=len(reports), anomalies=anomalies, reports=reports), f, indent=2)
        print(f"Saved full audit to {a.json_out}")


if __name__ == "__main__":
    main()
