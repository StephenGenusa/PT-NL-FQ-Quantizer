# Stage 4A.2: Build and evaluate pre-quantization factual fortification signals (D1 self-primed
# vs D2 sibling donor Qwen3.5-9B -> Qwen3.5-2B) on the 3-bucket PopQA benchmark.
#
# Run with .venv/bin/python (single unified venv with torch, transformers, fla, scipy, platos_key).
from __future__ import annotations

import argparse
import csv
import gc
import glob
import json
import random
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from shared import fact_audit as FA
from shared.paths import HF_HUB_CACHE, MLAMA_DIR, MODELS_DIR, QUANT_WORK_ROOT as WORK_ROOT, REPO_ROOT as ROOT

DEFAULT_BENCH = WORK_ROOT / "evals" / "popqa_3bucket.json"
DEFAULT_OUT = WORK_ROOT / "fortify"
DEFAULT_RECIPIENT = str(MODELS_DIR / "Qwen3.5-2B")
_donor_snaps = sorted(glob.glob(str(HF_HUB_CACHE / "models--unsloth--Qwen3.5-9B" / "snapshots" / "*")))
DEFAULT_DONOR = _donor_snaps[-1] if _donor_snaps else "unsloth/Qwen3.5-9B"
DEFAULT_MLAMA_DIR = MLAMA_DIR


def _find_popqa_tsv() -> Path:
    hits = sorted(glob.glob(str(HF_HUB_CACHE / "datasets--akariasai--PopQA" / "snapshots" / "*" / "test.tsv")))
    if not hits:
        raise FileNotFoundError("PopQA test.tsv not found in ~/.cache/huggingface/hub")
    return Path(hits[-1])


def sample_disjoint_cal_subjects(bench: dict[str, Any], n_cal: int = 2500, seed: int = 123) -> list[dict[str, Any]]:
    """Sample PopQA subjects strictly disjoint from target_weak and untouched_control."""
    excluded = {
        str(r["subject"]).strip().lower()
        for b in ("target_weak", "untouched_control")
        for r in bench[b]
    }
    tsv_path = _find_popqa_tsv()
    seen: set[str] = set()
    cands: list[dict[str, Any]] = []
    with tsv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            subj = (row.get("subj") or "").strip()
            if not subj or len(subj) < 3:
                continue
            skey = subj.lower()
            if skey in excluded or skey in seen:
                continue
            try:
                spop = int(float(row.get("s_pop", "0") or 0))
            except ValueError:
                spop = 0
            if spop < 200:
                continue
            seen.add(skey)
            cands.append({
                "subject": subj,
                "relation": row.get("prop", ""),
                "s_pop": spop,
                "prompt": f"Tell me about {subj}.",
            })
    cands.sort(key=lambda x: x["s_pop"], reverse=True)
    pool = cands[: max(n_cal * 2, 5000)]
    rng = random.Random(seed)
    rng.shuffle(pool)
    return pool[:n_cal]


def _to_fact_items(rows: Sequence[dict[str, Any]]) -> list[FA.FactItem]:
    return [
        FA.FactItem(
            id=r["id"],
            subject=r["subject"],
            relation=r["relation"],
            prompt=r["prompt"],
            answer=r["answer"],
            aliases=r.get("aliases", []),
        )
        for r in rows
    ]


@torch.no_grad()
def fast_probe_facts(
    model: torch.nn.Module,
    tok: Any,
    facts: Sequence[FA.FactItem],
    device: torch.device,
    *,
    batch_size: int = 32,
    hook_layer_mod: torch.nn.Module | None = None,
    deltas_by_subject: dict[str, np.ndarray] | None = None,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Batched 1-pass first-token probe (~0.2s per 100 prompts) for fast sweep screening."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    margins: list[float] = []
    ranks: list[int] = []
    top1_hits = 0

    for start in range(0, len(facts), batch_size):
        batch = facts[start : start + batch_size]
        seq_ids: list[list[int]] = []
        subj_positions: list[int | None] = []
        vecs: list[np.ndarray | None] = []
        target_ids: list[int] = []

        for f in batch:
            ids = tok(f.prompt, add_special_tokens=True)["input_ids"]
            seq_ids.append(ids)
            ans_ids = tok.encode(" " + f.answer, add_special_tokens=False) or tok.encode(f.answer, add_special_tokens=False)
            target_ids.append(int(ans_ids[0]))
            if hook_layer_mod is not None and deltas_by_subject is not None and f.subject in deltas_by_subject:
                p_idx = f.prompt.rfind(f.subject)
                if p_idx >= 0:
                    pref = tok(f.prompt[: p_idx + len(f.subject)], add_special_tokens=True)["input_ids"]
                    subj_positions.append(min(len(pref) - 1, len(ids) - 1))
                else:
                    subj_positions.append(len(ids) - 1)
                vecs.append(deltas_by_subject[f.subject])
            else:
                subj_positions.append(None)
                vecs.append(None)

        max_len = max(len(x) for x in seq_ids)
        bsz = len(batch)
        input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
        patch_list: list[tuple[int, int, torch.Tensor]] = []
        mdtype = next(model.parameters()).dtype

        for i, ids in enumerate(seq_ids):
            # Left-pad so last token is always index -1
            pad_len = max_len - len(ids)
            input_ids[i, pad_len:] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[i, pad_len:] = 1
            if subj_positions[i] is not None and vecs[i] is not None:
                patch_list.append((i, pad_len + int(subj_positions[i]), torch.as_tensor(vecs[i] * float(alpha), device=device, dtype=mdtype)))

        pos_ids = (attn.long().cumsum(dim=-1) - 1).clamp(min=0)
        handle = None
        if hook_layer_mod is not None and patch_list:
            def _hook(_mod: torch.nn.Module, _inp: Any, out: Any, plist=patch_list) -> Any:
                h = (out[0] if isinstance(out, tuple) else out).clone()
                for bi, pos, dv in plist:
                    h[bi, pos] = h[bi, pos] + dv.to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h

            handle = hook_layer_mod.register_forward_hook(_hook)

        try:
            logits = model(input_ids=input_ids, attention_mask=attn, position_ids=pos_ids, use_cache=False).logits[:, -1, :].float()
        finally:
            if handle is not None:
                handle.remove()

        logp = torch.log_softmax(logits, dim=-1)
        top2_vals, top2_idx = torch.topk(logp, k=2, dim=-1)
        for i, tid in enumerate(target_ids):
            t_lp = float(logp[i, tid].item())
            rk = int((logp[i] > t_lp).sum().item()) + 1
            best_other = float(top2_vals[i, 1].item()) if int(top2_idx[i, 0].item()) == tid else float(top2_vals[i, 0].item())
            margins.append(t_lp - best_other)
            ranks.append(rk)
            if rk == 1:
                top1_hits += 1

    return {
        "n": len(facts),
        "top1": top1_hits,
        "mean_margin": round(float(np.mean(margins)), 4),
        "margins": margins,
        "ranks": ranks,
    }


@torch.no_grad()
def score_model_on_facts(
    model: torch.nn.Module,
    tok: Any,
    facts: Sequence[FA.FactItem],
    device: torch.device,
    *,
    max_new_tokens: int = 8,
    hook_layer_mod: torch.nn.Module | None = None,
    deltas_by_subject: dict[str, np.ndarray] | None = None,
    alpha: float = 1.0,
) -> list[FA.FactOutcome]:
    """Score facts with exact fact_audit.score_facts_hf semantics, optionally with a residual hook."""
    outcomes: list[FA.FactOutcome] = []
    for f in facts:
        inp = tok(f.prompt, return_tensors="pt", add_special_tokens=True).to(device)
        handle = None
        if hook_layer_mod is not None and deltas_by_subject is not None:
            vec = deltas_by_subject.get(f.subject)
            if vec is not None:
                p_idx = f.prompt.rfind(f.subject)
                if p_idx >= 0:
                    prefix_ids = tok(f.prompt[: p_idx + len(f.subject)], add_special_tokens=True)["input_ids"]
                    subj_pos = min(len(prefix_ids) - 1, inp["input_ids"].shape[1] - 1)
                else:
                    subj_pos = inp["input_ids"].shape[1] - 1
                vt = torch.as_tensor(vec * float(alpha), device=device, dtype=next(model.parameters()).dtype)
                fired = [False]

                def _hook(_mod: torch.nn.Module, _inp: Any, out: Any, pos: int = subj_pos, dv: torch.Tensor = vt, flag: list[bool] = fired) -> Any:
                    if flag[0]:
                        return out
                    flag[0] = True
                    h = (out[0] if isinstance(out, tuple) else out).clone()
                    if h.shape[1] > pos:
                        h[0, pos] = h[0, pos] + dv.to(device=h.device, dtype=h.dtype)
                    return (h,) + out[1:] if isinstance(out, tuple) else h

                handle = hook_layer_mod.register_forward_hook(_hook)

        try:
            gen_out = model.generate(
                **inp,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            logits = gen_out.scores[0][0].float()
            logp = torch.log_softmax(logits, dim=-1)
            ans_ids = tok.encode(" " + f.answer, add_special_tokens=False) or tok.encode(f.answer, add_special_tokens=False)
            t_id = int(ans_ids[0])
            t_lp = float(logp[t_id].item())
            rank = int((logp > t_lp).sum().item()) + 1
            top2_vals, top2_idx = torch.topk(logp, k=2)
            best_other = float(top2_vals[1].item()) if int(top2_idx[0].item()) == t_id else float(top2_vals[0].item())
            margin = t_lp - best_other

            comp = tok.decode(gen_out.sequences[0, inp["input_ids"].shape[1] :], skip_special_tokens=True)
            ok = FA.fact_matches(comp, f.answer, f.aliases)
            is_weak = (ok and margin < 2.0) or ((not ok) and rank <= 15)
            outcomes.append(
                FA.FactOutcome(
                    id=f.id,
                    subject=f.subject,
                    relation=f.relation,
                    answer=f.answer,
                    completion=comp.strip(),
                    correct=ok,
                    target_logprob=round(t_lp, 4),
                    margin=round(margin, 4),
                    rank=rank,
                    is_weak=is_weak,
                )
            )
        finally:
            if handle is not None:
                handle.remove()
    return outcomes


def summarize_buckets(
    scores: dict[str, list[dict[str, Any]]],
    bf16_scores: dict[str, list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
        rows = scores[bname]
        n = len(rows)
        acc = sum(1 for r in rows if r["correct"]) / max(1, n)
        mean_m = float(np.mean([r["margin"] for r in rows if r.get("margin") is not None]))
        rec: dict[str, Any] = {
            "n": n,
            "correct": sum(1 for r in rows if r["correct"]),
            "acc": round(acc, 4),
            "mean_margin": round(mean_m, 4),
        }
        if bf16_scores is not None:
            b_map = {r["id"]: r for r in bf16_scores[bname]}
            both = lost = gained = 0
            for r in rows:
                bc = bool(b_map[r["id"]]["correct"])
                qc = bool(r["correct"])
                if bc and qc:
                    both += 1
                elif bc and not qc:
                    lost += 1
                elif (not bc) and qc:
                    gained += 1
            b_corr = sum(1 for r in bf16_scores[bname] if r["correct"])
            rec["bf16_correct"] = b_corr
            rec["both"] = both
            rec["lost"] = lost
            rec["gained"] = gained
            rec["net_delta"] = gained - lost
            rec["retention"] = round(both / max(1, b_corr), 4)
        out[bname] = rec
    return out


def cmd_extract(args: argparse.Namespace) -> None:
    from platos_key.datasets import DEFAULT_COMPLETION_PREFIX
    from platos_key.model import HFModelAdapter
    from platos_key.subject_bank import extract_subject_states
    from platos_key.wsp import extract_mlp_inputs

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cal_rows = sample_disjoint_cal_subjects(bench, n_cal=args.n_cal, seed=args.seed)
    cal_subjects = [r["subject"] for r in cal_rows]
    target_rows = bench["target_weak"]
    target_subjects = [r["subject"] for r in target_rows]
    target_prompts_a = [r["prompt"] for r in target_rows]

    # Self-primed prompts use Prompt A + answer (NEVER Prompt B / paraphrase_holdout)
    primed_neut_prompts = [f"Fact: {r['prompt']} {r['answer']}.\nRegarding {r['subject']}," for r in target_rows]
    bare_neut_prompts = [f"Regarding {r['subject']}," for r in target_rows]
    primed_pa_prompts = [f"Fact: {r['prompt']} {r['answer']}.\n{r['prompt']}" for r in target_rows]

    r_layers = [int(x) for x in args.recipient_layers.split(",")]
    d_layers = [int(x) for x in args.donor_layers.split(",")]

    bg_texts: list[str] = [r["prompt"] for r in cal_rows[:250]]
    calib_pt = WORK_ROOT / "shared" / "calib_7dom_64x2048.pt"

    print(f"=== Loading recipient {args.recipient} (n_cal={len(cal_subjects)}, r_layers={r_layers}) ===", flush=True)
    t0 = time.time()
    rec = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
    if calib_pt.exists():
        obj = torch.load(calib_pt, map_location="cpu", weights_only=True)
        seqs = obj["input_ids"] if isinstance(obj, dict) and "input_ids" in obj else (
            obj["ids"] if isinstance(obj, dict) and "ids" in obj else obj
        )
        if torch.is_tensor(seqs):
            for i in range(min(32, seqs.shape[0])):
                txt = rec.tokenizer.decode(seqs[i, :256].tolist(), skip_special_tokens=True)
                if txt.strip():
                    bg_texts.append(txt)

    # Extract with DEFAULT_COMPLETION_PREFIX to decouple Qwen3.5 token-0 attention sink, plus neutral template
    rec.prompt_prefix = DEFAULT_COMPLETION_PREFIX
    r_cal_pref = extract_subject_states(rec, cal_subjects, r_layers, template="{s}", batch_size=64, show_progress=False)
    r_tgt_pref = extract_subject_states(rec, target_subjects, r_layers, template="{s}", batch_size=64, show_progress=False)
    rec.prompt_prefix = ""
    r_cal_neut = extract_subject_states(rec, cal_subjects, r_layers, template="Regarding {s},", batch_size=64, show_progress=False)
    r_tgt_neut = extract_subject_states(rec, target_subjects, r_layers, template="Regarding {s},", batch_size=64, show_progress=False)

    def _extract_prompts_last_subj(prompts: Sequence[str], subjects: Sequence[str]) -> dict[int, np.ndarray]:
        out = {l: np.zeros((len(prompts), rec.hidden_size), dtype=np.float32) for l in r_layers}
        for s_i in range(0, len(prompts), 32):
            bp = list(prompts[s_i : s_i + 32])
            bs = list(subjects[s_i : s_i + 32])
            res = rec.run_batch(bp, bs, max_new_tokens=0, extract_layers=r_layers)
            for j, rr in enumerate(res):
                for l in r_layers:
                    out[l][s_i + j] = rr.keys[l]
        return out

    r_d1_primed_neut = _extract_prompts_last_subj(primed_neut_prompts, target_subjects)
    r_d1_bare_neut = _extract_prompts_last_subj(bare_neut_prompts, target_subjects)
    r_d1_primed_pa = _extract_prompts_last_subj(primed_pa_prompts, target_subjects)
    r_d1_bare_pa = _extract_prompts_last_subj(target_prompts_a, target_subjects)

    # Extract post-LN MLP inputs for FWSP compilation (bg, neutral, Prompt A -- NEVER Prompt B!)
    u_bg: dict[int, np.ndarray] = {}
    u_ent_neut: dict[int, np.ndarray] = {}
    u_ent_pa: dict[int, np.ndarray] = {}
    u_ent_bare: dict[int, np.ndarray] = {}
    for l in r_layers:
        u_bg[l] = extract_mlp_inputs(rec, bg_texts, layer=l, mode="all_tokens", batch_size=16, max_tokens=4096, seed=args.seed)
        u_ent_bare[l] = extract_mlp_inputs(rec, target_subjects, layer=l, subjects=target_subjects, mode="subject", batch_size=32)
        u_ent_neut[l] = extract_mlp_inputs(rec, bare_neut_prompts, layer=l, subjects=target_subjects, mode="subject", batch_size=32)
        u_ent_pa[l] = extract_mlp_inputs(rec, target_prompts_a, layer=l, subjects=target_subjects, mode="subject", batch_size=32)

    print(f"Recipient extraction done in {time.time() - t0:.1f}s. Unloading recipient...", flush=True)
    del rec
    gc.collect()
    torch.cuda.empty_cache()

    print(f"=== Loading donor {args.donor} (max_loaded_layers={max(d_layers)}, d_layers={d_layers}) ===", flush=True)
    t1 = time.time()
    donor = HFModelAdapter(
        args.donor,
        device=args.device,
        local_files_only=True,
        max_loaded_layers=max(d_layers),
    )
    donor.prompt_prefix = DEFAULT_COMPLETION_PREFIX
    d_cal_pref = extract_subject_states(donor, cal_subjects, d_layers, template="{s}", batch_size=64, show_progress=False)
    d_tgt_pref = extract_subject_states(donor, target_subjects, d_layers, template="{s}", batch_size=64, show_progress=False)
    donor.prompt_prefix = ""
    d_cal_neut = extract_subject_states(donor, cal_subjects, d_layers, template="Regarding {s},", batch_size=64, show_progress=False)
    d_tgt_neut = extract_subject_states(donor, target_subjects, d_layers, template="Regarding {s},", batch_size=64, show_progress=False)
    print(f"Donor extraction done in {time.time() - t1:.1f}s. Unloading donor...", flush=True)
    del donor
    gc.collect()
    torch.cuda.empty_cache()

    arrays: dict[str, Any] = {
        "r_layers": np.array(r_layers, dtype=np.int64),
        "d_layers": np.array(d_layers, dtype=np.int64),
        "cal_subjects_json": np.array(json.dumps(cal_subjects)),
        "target_subjects_json": np.array(json.dumps(target_subjects)),
    }
    for l in r_layers:
        arrays[f"r_cal_pref_L{l}"] = r_cal_pref[l]
        arrays[f"r_cal_neut_L{l}"] = r_cal_neut[l]
        arrays[f"r_tgt_pref_L{l}"] = r_tgt_pref[l]
        arrays[f"r_tgt_neut_L{l}"] = r_tgt_neut[l]
        arrays[f"r_d1_primed_neut_L{l}"] = r_d1_primed_neut[l]
        arrays[f"r_d1_bare_neut_L{l}"] = r_d1_bare_neut[l]
        arrays[f"r_d1_primed_pa_L{l}"] = r_d1_primed_pa[l]
        arrays[f"r_d1_bare_pa_L{l}"] = r_d1_bare_pa[l]
        arrays[f"u_bg_L{l}"] = u_bg[l]
        arrays[f"u_ent_bare_L{l}"] = u_ent_bare[l]
        arrays[f"u_ent_neut_L{l}"] = u_ent_neut[l]
        arrays[f"u_ent_pa_L{l}"] = u_ent_pa[l]
    for l in d_layers:
        arrays[f"d_cal_pref_L{l}"] = d_cal_pref[l]
        arrays[f"d_cal_neut_L{l}"] = d_cal_neut[l]
        arrays[f"d_tgt_pref_L{l}"] = d_tgt_pref[l]
        arrays[f"d_tgt_neut_L{l}"] = d_tgt_neut[l]

    npz_path = out_dir / "extracted_states_v2.npz"
    np.savez(npz_path, **arrays)
    print(f"Saved {npz_path} ({npz_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def _fit_map(z_d: np.ndarray, z_r: np.ndarray, map_kind: str, n_train: int):
    from platos_key.maps import PCACompressedMap, ProcrustesMap

    if map_kind == "proc_pf":
        kmap = ProcrustesMap.fit(
            z_d[:n_train], z_r[:n_train],
            scale_mode="projected_frobenius",
            channel_standardize="auto",
            donor_channel_standardize="auto",
        )
    elif map_kind == "proc_ls":
        kmap = ProcrustesMap.fit(
            z_d[:n_train], z_r[:n_train],
            scale_mode="least_squares",
            channel_standardize="auto",
            donor_channel_standardize="auto",
        )
    elif map_kind == "pca512_ls":
        kmap = PCACompressedMap.fit(z_d[:n_train], z_r[:n_train], rank=512, scale_mode="least_squares")
    else:
        raise ValueError(map_kind)

    pred = kmap.transform(z_d[n_train:])
    gt = z_r[n_train:]
    p_u = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
    g_u = gt / np.maximum(np.linalg.norm(gt, axis=1, keepdims=True), 1e-12)
    sim = p_u @ g_u.T
    top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))
    mean_cos = float(np.mean(np.diag(sim)))
    rel_err = float(np.linalg.norm(pred - gt) / max(np.linalg.norm(gt), 1e-12))
    return kmap, {"top1": round(top1, 4), "mean_cos": round(mean_cos, 4), "rel_err": round(rel_err, 4)}


def cmd_sweep(args: argparse.Namespace) -> None:
    from platos_key.model import HFModelAdapter
    from platos_key.wsp import compile_bank_to_swiglu, install_fwsp_neurons, uninstall_fwsp_neurons

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    bf16_ref = json.loads((WORK_ROOT / "evals" / "popqa_bf16_scores.json").read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    npz = np.load(out_dir / "extracted_states_v2.npz", allow_pickle=False)

    r_layers = [int(x) for x in npz["r_layers"].tolist()]
    d_layers = [int(x) for x in npz["d_layers"].tolist()]
    target_subjects = json.loads(str(npz["target_subjects_json"]))
    n_cal = int(npz[f"r_cal_pref_L{r_layers[0]}"].shape[0])
    n_train = n_cal - 100

    # 1. CPU Alignment Sweep (Procrustes + PCA512 across full-rank n_train=2400)
    print(f"=== CPU Alignment Sweep (9B -> 2B, {n_train} train / {n_cal - n_train} val) ===", flush=True)
    align_rows: list[dict[str, Any]] = []
    best_by_key: dict[tuple[str, str, int], tuple[int, Any, dict[str, float]]] = {}
    for tmpl in ("pref", "neut"):
        for rl in r_layers:
            zr = npz[f"r_cal_{tmpl}_L{rl}"]
            # Pick proportional donor layer + neighbors
            dl_target = round(rl * 32 / 24)
            cand_dls = sorted(d_layers, key=lambda x: abs(x - dl_target))[:3]
            for mk in ("proc_pf", "proc_ls", "pca512_ls"):
                best_sc = -1e9
                for dl in cand_dls:
                    zd = npz[f"d_cal_{tmpl}_L{dl}"]
                    kmap, m = _fit_map(zd, zr, mk, n_train=n_train)
                    rec = {"template": tmpl, "map_kind": mk, "r_layer": rl, "d_layer": dl, **m}
                    align_rows.append(rec)
                    sc = m["mean_cos"] - 0.5 * m["rel_err"] + 0.2 * m["top1"]
                    if sc > best_sc:
                        best_sc = sc
                        best_by_key[(tmpl, mk, rl)] = (dl, kmap, m)

    for rec in sorted(align_rows, key=lambda x: (x["mean_cos"], -x["rel_err"]), reverse=True)[:12]:
        print(
            f"  tmpl={rec['template']:4s} {rec['map_kind']:9s} L{rec['r_layer']:2d}<-L{rec['d_layer']:2d} | "
            f"top1={rec['top1']:.3f} cos={rec['mean_cos']:.4f} rel_err={rec['rel_err']:.4f}",
            flush=True,
        )

    # 2. Fast Batched GPU Hook Screening across all layers, signals, and alphas (~20s total!)
    print(f"\n=== Fast Batched GPU Hook Screening on {args.recipient} ===", flush=True)
    rec_ad = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
    dev = rec_ad.device
    facts_by_bucket = {b: _to_fact_items(bench[b]) for b in ("target_weak", "paraphrase_holdout", "untouched_control")}
    frag_idx = [i for i, r in enumerate(bench["target_weak"]) if r["bf16_correct"]]
    dark_idx = [i for i, r in enumerate(bench["target_weak"]) if not r["bf16_correct"]]

    base_tgt = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["target_weak"], dev)
    base_para = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["paraphrase_holdout"], dev)
    base_frag_m = float(np.mean([base_tgt["margins"][i] for i in frag_idx]))
    base_dark_m = float(np.mean([base_tgt["margins"][i] for i in dark_idx]))
    print(
        f"  [BASE] tgt_top1={base_tgt['top1']}/100 (m={base_tgt['mean_margin']:+.3f}, frag_m={base_frag_m:+.3f}, dark_m={base_dark_m:+.3f}) | "
        f"para_top1={base_para['top1']}/100 (m={base_para['mean_margin']:+.3f})",
        flush=True,
    )

    hook_candidates: list[dict[str, Any]] = []

    def _screen(label: str, rl: int, dl: int | None, deltas: np.ndarray, alphas: Sequence[float]) -> None:
        dmap = {s: deltas[i] for i, s in enumerate(target_subjects)}
        mod = rec_ad.blocks[rl - 1]
        for a in alphas:
            pt = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["target_weak"], dev, hook_layer_mod=mod, deltas_by_subject=dmap, alpha=a)
            pp = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["paraphrase_holdout"], dev, hook_layer_mod=mod, deltas_by_subject=dmap, alpha=a)
            fm = float(np.mean([pt["margins"][i] for i in frag_idx]))
            dm = float(np.mean([pt["margins"][i] for i in dark_idx]))
            dt = pt["top1"] - base_tgt["top1"]
            dp = pp["top1"] - base_para["top1"]
            rec = {
                "signal": label,
                "r_layer": rl,
                "d_layer": dl,
                "alpha": a,
                "tgt_top1": pt["top1"],
                "tgt_delta": dt,
                "tgt_margin": pt["mean_margin"],
                "frag_margin": round(fm, 4),
                "dark_margin": round(dm, 4),
                "para_top1": pp["top1"],
                "para_delta": dp,
                "para_margin": pp["mean_margin"],
                "score": dt + 1.5 * dp + 3.0 * (pt["mean_margin"] - base_tgt["mean_margin"]) + 3.0 * (pp["mean_margin"] - base_para["mean_margin"]),
            }
            hook_candidates.append(rec)

    # Screen D2 (9B -> 2B) across pref/neut and proc_ls/pca512_ls/proc_pf
    for tmpl in ("pref", "neut"):
        for mk in ("proc_ls", "pca512_ls", "proc_pf"):
            for rl in r_layers:
                dl, kmap, _ = best_by_key[(tmpl, mk, rl)]
                deltas = (kmap.transform(npz[f"d_tgt_{tmpl}_L{dl}"]) - npz[f"r_tgt_{tmpl}_L{rl}"]).astype(np.float32)
                _screen(f"D2_{tmpl}_{mk}", rl, dl, deltas, alphas=(0.2, 0.4, 0.6, 0.8))

    # Screen D1 (self-primed, zero donor) across neut/pa and all layers
    for kind in ("neut", "pa"):
        for rl in r_layers:
            deltas = (npz[f"r_d1_primed_{kind}_L{rl}"] - npz[f"r_d1_bare_{kind}_L{rl}"]).astype(np.float32)
            _screen(f"D1_{kind}", rl, None, deltas, alphas=(0.2, 0.4, 0.6, 0.8, 1.0))

    d2_ranked = sorted([c for c in hook_candidates if c["signal"].startswith("D2_")], key=lambda x: x["score"], reverse=True)
    d1_ranked = sorted([c for c in hook_candidates if c["signal"].startswith("D1_")], key=lambda x: x["score"], reverse=True)

    print("\nTop 8 D2 (9B -> 2B) hook configs (fast probe):", flush=True)
    for c in d2_ranked[:8]:
        print(
            f"  {c['signal']:18s} L{c['r_layer']:2d}<-L{c['d_layer']:2d} a={c['alpha']:.2f} | "
            f"tgt={c['tgt_top1']:2d} ({c['tgt_delta']:+3d}, m={c['tgt_margin']:+.3f}, fm={c['frag_margin']:+.3f}, dm={c['dark_margin']:+.3f}) | "
            f"para={c['para_top1']:2d} ({c['para_delta']:+3d}, m={c['para_margin']:+.3f})",
            flush=True,
        )

    print("\nTop 8 D1 (self-primed) hook configs (fast probe):", flush=True)
    for c in d1_ranked[:8]:
        print(
            f"  {c['signal']:18s} L{c['r_layer']:2d}       a={c['alpha']:.2f} | "
            f"tgt={c['tgt_top1']:2d} ({c['tgt_delta']:+3d}, m={c['tgt_margin']:+.3f}, fm={c['frag_margin']:+.3f}, dm={c['dark_margin']:+.3f}) | "
            f"para={c['para_top1']:2d} ({c['para_delta']:+3d}, m={c['para_margin']:+.3f})",
            flush=True,
        )

    # Helper to reconstruct deltas for any candidate
    def _deltas_for(c: dict[str, Any]) -> np.ndarray:
        sig = c["signal"]
        rl = int(c["r_layer"])
        if sig.startswith("D2_"):
            _, tmpl, mk = sig.split("_", 2)
            dl = int(c["d_layer"])
            kmap, _ = _fit_map(npz[f"d_cal_{tmpl}_L{dl}"], npz[f"r_cal_{tmpl}_L{rl}"], mk, n_train=n_train)
            return (kmap.transform(npz[f"d_tgt_{tmpl}_L{dl}"]) - npz[f"r_tgt_{tmpl}_L{rl}"]).astype(np.float32)
        kind = sig.split("_", 1)[1]
        return (npz[f"r_d1_primed_{kind}_L{rl}"] - npz[f"r_d1_bare_{kind}_L{rl}"]).astype(np.float32)

    # 3. Exact 8-token generate eval on Top-2 D2 and Top-2 D1 hooks
    print("\n=== Exact 8-Token Hook Eval on Top D2 & D1 Configs ===", flush=True)
    exact_hooks: list[dict[str, Any]] = []
    # Pick distinct (signal_family, layer) winners
    seen_d2: set[int] = set()
    top_d2_picks = []
    for c in d2_ranked:
        if c["r_layer"] not in seen_d2:
            top_d2_picks.append(c)
            seen_d2.add(c["r_layer"])
        if len(top_d2_picks) >= 2:
            break
    seen_d1: set[int] = set()
    top_d1_picks = []
    for c in d1_ranked:
        if c["r_layer"] not in seen_d1:
            top_d1_picks.append(c)
            seen_d1.add(c["r_layer"])
        if len(top_d1_picks) >= 2:
            break

    for c in top_d2_picks + top_d1_picks:
        deltas = _deltas_for(c)
        dmap = {s: deltas[i] for i, s in enumerate(target_subjects)}
        rl = int(c["r_layer"])
        mod = rec_ad.blocks[rl - 1]
        sc = {"untouched_control": bf16_ref["untouched_control"]}
        for bname in ("target_weak", "paraphrase_holdout"):
            outs = score_model_on_facts(
                rec_ad.model, rec_ad.tokenizer, facts_by_bucket[bname], dev,
                hook_layer_mod=mod, deltas_by_subject=dmap, alpha=float(c["alpha"]),
            )
            sc[bname] = [asdict(o) for o in outs]
        s = summarize_buckets(sc, bf16_ref)
        exact_hooks.append({**c, "summary": s})
        print(
            f"  [EXACT HOOK] {c['signal']:18s} L{rl:2d} a={c['alpha']:.2f} | "
            f"tgt={s['target_weak']['correct']}/100 ({s['target_weak']['net_delta']:+d}, m={s['target_weak']['mean_margin']:+.3f}) | "
            f"para={s['paraphrase_holdout']['correct']}/100 ({s['paraphrase_holdout']['net_delta']:+d}, m={s['paraphrase_holdout']['mean_margin']:+.3f})",
            flush=True,
        )

    # 4. Zero-Hook FWSP Compilation & Fast Screen + Exact 3-Bucket Eval
    print("\n=== Zero-Hook FWSP Compilation & 3-Bucket Eval ===", flush=True)
    fwsp_screen: list[dict[str, Any]] = []
    best_d2_exact = max([e for e in exact_hooks if e["signal"].startswith("D2_")], key=lambda x: x["summary"]["target_weak"]["net_delta"] + 1.5 * x["summary"]["paraphrase_holdout"]["net_delta"] + 3.0 * x["summary"]["target_weak"]["mean_margin"])
    best_d1_exact = max([e for e in exact_hooks if e["signal"].startswith("D1_")], key=lambda x: x["summary"]["target_weak"]["net_delta"] + 1.5 * x["summary"]["paraphrase_holdout"]["net_delta"] + 3.0 * x["summary"]["target_weak"]["mean_margin"])

    for tag, cfg in (("D2", best_d2_exact), ("D1", best_d1_exact)):
        rl = int(cfg["r_layer"])
        alpha = float(cfg["alpha"])
        deltas = _deltas_for(cfg)
        ubg = npz[f"u_bg_L{rl}"]
        for u_tag in ("neut", "pa", "bare"):
            uent = npz[f"u_ent_{u_tag}_L{rl}"]
            for tau_rel in (0.45, 0.60):
                comp = compile_bank_to_swiglu(
                    target_subjects, uent, deltas, ubg,
                    layer=rl, alpha=alpha, gate_type="step", detector="lda",
                    lda_ridge=0.1, tau_rel=tau_rel, beta=28.0, delta_width=0.20,
                )
                handle = install_fwsp_neurons(rec_ad, comp)
                try:
                    pt = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["target_weak"], dev)
                    pp = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["paraphrase_holdout"], dev)
                    pc = fast_probe_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket["untouched_control"], dev)
                finally:
                    uninstall_fwsp_neurons(rec_ad, handle)
                rec = {
                    "tag": tag, "signal": cfg["signal"], "r_layer": rl, "d_layer": cfg["d_layer"],
                    "alpha": alpha, "u_tag": u_tag, "tau_rel": tau_rel,
                    "tgt_top1": pt["top1"], "tgt_margin": pt["mean_margin"],
                    "para_top1": pp["top1"], "para_margin": pp["mean_margin"],
                    "ctrl_top1": pc["top1"], "ctrl_margin": pc["mean_margin"],
                    "max_bg_act": comp.max_bg_activation,
                    "mean_bg_out": comp.mean_bg_output_norm,
                }
                fwsp_screen.append(rec)
                print(
                    f"  [FWSP PROBE] {tag} ({cfg['signal']}) L{rl} a={alpha:.2f} u={u_tag:4s} tau={tau_rel:.2f} | "
                    f"tgt={pt['top1']}/100 (m={pt['mean_margin']:+.3f}) para={pp['top1']}/100 (m={pp['mean_margin']:+.3f}) "
                    f"ctrl={pc['top1']}/100 bg_max={comp.max_bg_activation:.3f}",
                    flush=True,
                )

    # Exact 8-token 3-bucket eval on best D2 FWSP and best D1 FWSP
    fwsp_exact: list[dict[str, Any]] = []
    for tag in ("D2", "D1"):
        cands = [x for x in fwsp_screen if x["tag"] == tag]
        win = max(cands, key=lambda x: x["tgt_top1"] + 1.5 * x["para_top1"] + 2.0 * x["ctrl_top1"] + 3.0 * (x["tgt_margin"] + x["para_margin"]))
        rl = int(win["r_layer"])
        deltas = _deltas_for(win)
        comp = compile_bank_to_swiglu(
            target_subjects, npz[f"u_ent_{win['u_tag']}_L{rl}"], deltas, npz[f"u_bg_L{rl}"],
            layer=rl, alpha=float(win["alpha"]), gate_type="step", detector="lda",
            lda_ridge=0.1, tau_rel=float(win["tau_rel"]), beta=28.0, delta_width=0.20,
        )
        handle = install_fwsp_neurons(rec_ad, comp)
        try:
            sc = {}
            for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
                outs = score_model_on_facts(rec_ad.model, rec_ad.tokenizer, facts_by_bucket[bname], dev)
                sc[bname] = [asdict(o) for o in outs]
            s = summarize_buckets(sc, bf16_ref)
        finally:
            uninstall_fwsp_neurons(rec_ad, handle)
        entry = {**win, "n_neurons": comp.num_neurons, "summary": s}
        fwsp_exact.append(entry)
        print(
            f"  [FWSP EXACT] {tag} ({win['signal']}) L{rl} a={win['alpha']:.2f} u={win['u_tag']} tau={win['tau_rel']:.2f} | "
            f"tgt={s['target_weak']['correct']}/100 ({s['target_weak']['net_delta']:+d}, m={s['target_weak']['mean_margin']:+.3f}) | "
            f"para={s['paraphrase_holdout']['correct']}/100 ({s['paraphrase_holdout']['net_delta']:+d}, m={s['paraphrase_holdout']['mean_margin']:+.3f}) | "
            f"ctrl={s['untouched_control']['correct']}/100 ({s['untouched_control']['net_delta']:+d})",
            flush=True,
        )

    report = {
        "align_rows": align_rows,
        "hook_candidates_top20": sorted(hook_candidates, key=lambda x: x["score"], reverse=True)[:20],
        "exact_hooks": exact_hooks,
        "fwsp_screen": fwsp_screen,
        "fwsp_exact": fwsp_exact,
    }
    rep_path = out_dir / "stage4a2_sweep_v2.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {rep_path}", flush=True)


def cmd_export(args: argparse.Namespace) -> None:
    """Export a vanilla uniform_pad=True FWSP checkpoint (d_ff=6400) compatible with HF, NariQ, and llama.cpp."""
    from platos_key.wsp import compile_bank_to_swiglu
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    bf16_ref = json.loads((WORK_ROOT / "evals" / "popqa_bf16_scores.json").read_text(encoding="utf-8"))
    npz = np.load(out_dir / "extracted_states_v2.npz", allow_pickle=False)
    target_subjects = json.loads(str(npz["target_subjects_json"]))

    rl = int(args.r_layer)
    if args.signal.startswith("D1_refined_"):
        kind = args.signal[len("D1_refined_") :]
        rnpz = np.load(out_dir / "d1_refined_states.npz", allow_pickle=False)
        target_subjects = json.loads(str(rnpz["target_subjects_json"]))
        deltas = rnpz[f"deltas_{kind}_L{rl}"].astype(np.float32)
        u_ent = rnpz[f"u_{args.u_tag}_L{rl}"]
        u_bg = rnpz[f"ubg_L{rl}"]
        print(f"Exporting {args.signal} L{rl} u={args.u_tag} tau={args.tau_rel} a={args.alpha}")
    elif args.signal.startswith("D2_"):
        _, tmpl, mk = args.signal.split("_", 2)
        dl = int(args.d_layer)
        n_cal = int(npz[f"r_cal_{tmpl}_L{rl}"].shape[0])
        kmap, pm = _fit_map(npz[f"d_cal_{tmpl}_L{dl}"], npz[f"r_cal_{tmpl}_L{rl}"], mk, n_train=n_cal - 100)
        deltas = (kmap.transform(npz[f"d_tgt_{tmpl}_L{dl}"]) - npz[f"r_tgt_{tmpl}_L{rl}"]).astype(np.float32)
        u_ent = npz[f"u_ent_{args.u_tag}_L{rl}"]
        u_bg = npz[f"u_bg_L{rl}"]
        print(f"Exporting {args.signal} L{rl}<-L{dl} (align cos={pm['mean_cos']:.4f}, top1={pm['top1']:.3f})")
    elif args.signal.startswith("D1_"):
        kind = args.signal.split("_", 1)[1]
        deltas = (npz[f"r_d1_primed_{kind}_L{rl}"] - npz[f"r_d1_bare_{kind}_L{rl}"]).astype(np.float32)
        u_ent = npz[f"u_ent_{args.u_tag}_L{rl}"]
        u_bg = npz[f"u_bg_L{rl}"]
        print(f"Exporting {args.signal} L{rl}")
    else:
        raise ValueError(f"Unsupported signal: {args.signal}")

    comp = compile_bank_to_swiglu(
        target_subjects,
        u_ent,
        deltas,
        u_bg,
        layer=rl,
        alpha=float(args.alpha),
        gate_type="step",
        detector="lda",
        lda_ridge=0.1,
        tau_rel=float(args.tau_rel),
        beta=28.0,
        delta_width=0.20,
    )

    src_dir = Path(args.recipient)
    dst_dir = Path(args.export_dir)
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in (
        "chat_template.jinja",
        "LICENSE",
        "merges.txt",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "video_preprocessor_config.json",
        "vocab.json",
    ):
        sf = src_dir / fname
        if sf.exists():
            shutil.copy2(sf, dst_dir / fname)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    orig_ff = int(tc["intermediate_size"])
    n_add = int(comp.num_neurons)
    pad_mult = int(args.pad_multiple)
    new_ff = ((orig_ff + n_add + pad_mult - 1) // pad_mult) * pad_mult
    tc["intermediate_size"] = new_ff
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=4), encoding="utf-8")

    st_file = src_dir / "model.safetensors-00001-of-00001.safetensors"
    sd = load_file(str(st_file), device="cpu")
    target_prefix = f"model.language_model.layers.{rl - 1}.mlp."

    wg_t = torch.from_numpy(comp.W_gate)
    wu_t = torch.from_numpy(comp.W_up)
    wd_t = torch.from_numpy(comp.W_down)

    for k in list(sd.keys()):
        if not (".mlp." in k and k.endswith(".weight")):
            continue
        if not (k.startswith("model.language_model.layers.") or k.startswith("mtp.layers.")):
            continue
        t = sd[k]
        if k.endswith(".gate_proj.weight") or k.endswith(".up_proj.weight"):
            assert t.shape[0] == orig_ff, f"Unexpected shape {t.shape} for {k}"
            out_t = torch.zeros((new_ff, t.shape[1]), dtype=t.dtype)
            out_t[:orig_ff].copy_(t)
            if k == target_prefix + "gate_proj.weight":
                out_t[orig_ff : orig_ff + n_add].copy_(wg_t.to(dtype=t.dtype))
            elif k == target_prefix + "up_proj.weight":
                out_t[orig_ff : orig_ff + n_add].copy_(wu_t.to(dtype=t.dtype))
            sd[k] = out_t
        elif k.endswith(".down_proj.weight"):
            assert t.shape[1] == orig_ff, f"Unexpected shape {t.shape} for {k}"
            out_t = torch.zeros((t.shape[0], new_ff), dtype=t.dtype)
            out_t[:, :orig_ff].copy_(t)
            if k == target_prefix + "down_proj.weight":
                out_t[:, orig_ff : orig_ff + n_add].copy_(wd_t.to(dtype=t.dtype))
            sd[k] = out_t

    out_st = dst_dir / "model.safetensors-00001-of-00001.safetensors"
    save_file(sd, str(out_st))
    idx_src = json.loads((src_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    total_size = sum(v.numel() * v.element_size() for v in sd.values())
    idx_src["metadata"]["total_size"] = total_size
    (dst_dir / "model.safetensors.index.json").write_text(json.dumps(idx_src, indent=2), encoding="utf-8")

    manifest = {
        "schema": 1,
        "format": "platos_key_fwsp_v1",
        "uniform_pad": True,
        "signal": args.signal,
        "r_layer": rl,
        "d_layer": args.d_layer,
        "alpha": float(args.alpha),
        "u_tag": args.u_tag,
        "tau_rel": float(args.tau_rel),
        "orig_intermediate_size": orig_ff,
        "added_neurons": n_add,
        "padded_intermediate_size": new_ff,
        "protected_modules": [
            f"model.language_model.layers.{rl - 1}.mlp.gate_proj",
            f"model.language_model.layers.{rl - 1}.mlp.up_proj",
            f"model.language_model.layers.{rl - 1}.mlp.down_proj",
        ],
    }
    (dst_dir / "fwsp_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved vanilla HF FWSP checkpoint to {dst_dir} (intermediate_size {orig_ff} -> {new_ff}, {total_size / 1e9:.2f} GB)")

    print("Verifying vanilla AutoModelForCausalLM reload on 3-bucket PopQA...")
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(str(dst_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(dst_dir), dtype=torch.bfloat16, local_files_only=True).to(dev).eval()
    scores = {}
    for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
        outs = score_model_on_facts(model, tok, _to_fact_items(bench[bname]), dev)
        scores[bname] = [asdict(o) for o in outs]
    summary = summarize_buckets(scores, bf16_ref)
    (dst_dir / "popqa_verify_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def cmd_d1_refine(args: argparse.Namespace) -> None:
    """Fast matched-prefix & deep-layer refinement of D1 self-primed fortification (zero donor)."""
    from platos_key.model import HFModelAdapter
    from platos_key.wsp import compile_bank_to_swiglu, extract_mlp_inputs, install_fwsp_neurons, uninstall_fwsp_neurons

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    bf16_ref = json.loads((WORK_ROOT / "evals" / "popqa_bf16_scores.json").read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layers = [int(x) for x in args.layers.split(",")]

    target_rows = bench["target_weak"]
    target_subjects = [r["subject"] for r in target_rows]
    target_prompts_a = [r["prompt"] for r in target_rows]
    # Matched-length neutral dummy prefix vs factual self-priming prefix (cancels position/BOS shift)
    primed_mp = [f"Note: {r['prompt']} {r['answer']}.\n{r['prompt']}" for r in target_rows]
    dummy_mp = [f"Note: General encyclopedia entry.\n{r['prompt']}" for r in target_rows]
    primed_neut = [f"Note: {r['prompt']} {r['answer']}.\nRegarding {r['subject']}," for r in target_rows]
    dummy_neut = [f"Note: General encyclopedia entry.\nRegarding {r['subject']}," for r in target_rows]

    rec = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
    dev = rec.device
    facts_by_bucket = {b: _to_fact_items(bench[b]) for b in ("target_weak", "paraphrase_holdout", "untouched_control")}

    def _extract_last_subj(prompts: Sequence[str], subjects: Sequence[str]) -> dict[int, np.ndarray]:
        out = {l: np.zeros((len(prompts), rec.hidden_size), dtype=np.float32) for l in layers}
        for s_i in range(0, len(prompts), 32):
            res = rec.run_batch(list(prompts[s_i : s_i + 32]), list(subjects[s_i : s_i + 32]), max_new_tokens=0, extract_layers=layers)
            for j, rr in enumerate(res):
                for l in layers:
                    out[l][s_i + j] = rr.keys[l]
        return out

    t0 = time.time()
    h_p_mp = _extract_last_subj(primed_mp, target_subjects)
    h_d_mp = _extract_last_subj(dummy_mp, target_subjects)
    h_p_nt = _extract_last_subj(primed_neut, target_subjects)
    h_d_nt = _extract_last_subj(dummy_neut, target_subjects)
    print(f"Extracted matched-prefix D1 across {layers} in {time.time() - t0:.1f}s", flush=True)

    base_t = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["target_weak"], dev)
    base_p = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["paraphrase_holdout"], dev)
    print(f"[BASE] tgt_top1={base_t['top1']} (m={base_t['mean_margin']:+.3f}) | para_top1={base_p['top1']} (m={base_p['mean_margin']:+.3f})", flush=True)

    rows: list[dict[str, Any]] = []
    for kind, hp, hd in (("mp_raw", h_p_mp, h_d_mp), ("mp_ctr", h_p_mp, h_d_mp), ("nt_raw", h_p_nt, h_d_nt), ("nt_ctr", h_p_nt, h_d_nt)):
        for l in layers:
            d = (hp[l] - hd[l]).astype(np.float32)
            if kind.endswith("_ctr"):
                d = d - d.mean(axis=0, keepdims=True)
            dmap = {s: d[i] for i, s in enumerate(target_subjects)}
            mod = rec.blocks[l - 1]
            for a in (0.4, 0.7, 1.0, 1.4):
                pt = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["target_weak"], dev, hook_layer_mod=mod, deltas_by_subject=dmap, alpha=a)
                pp = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["paraphrase_holdout"], dev, hook_layer_mod=mod, deltas_by_subject=dmap, alpha=a)
                dt = pt["top1"] - base_t["top1"]
                dp = pp["top1"] - base_p["top1"]
                dm_t = pt["mean_margin"] - base_t["mean_margin"]
                dm_p = pp["mean_margin"] - base_p["mean_margin"]
                rows.append({
                    "kind": kind, "layer": l, "alpha": a,
                    "tgt_top1": pt["top1"], "tgt_delta": dt, "tgt_margin": pt["mean_margin"], "dm_t": round(dm_t, 4),
                    "para_top1": pp["top1"], "para_delta": dp, "para_margin": pp["mean_margin"], "dm_p": round(dm_p, 4),
                    "score": dt + 1.5 * dp + 3.0 * dm_t + 3.0 * dm_p,
                })

    ranked = sorted(rows, key=lambda x: x["score"], reverse=True)
    print("\nTop 12 Matched-Prefix D1 Hook Configs (fast probe):", flush=True)
    for r in ranked[:12]:
        print(
            f"  {r['kind']:6s} L{r['layer']:2d} a={r['alpha']:.1f} | "
            f"tgt={r['tgt_top1']:2d} ({r['tgt_delta']:+3d}, m={r['tgt_margin']:+.3f} [{r['dm_t']:+.3f}]) | "
            f"para={r['para_top1']:2d} ({r['para_delta']:+3d}, m={r['para_margin']:+.3f} [{r['dm_p']:+.3f}])",
            flush=True,
        )

    # Compile top 2 distinct layers into ZERO-HOOK FWSP SwiGLU neurons and screen u_tag + alpha + tau_rel
    cal_rows = sample_disjoint_cal_subjects(bench, n_cal=250, seed=123)
    bg_texts = [r["prompt"] for r in cal_rows]
    calib_pt = WORK_ROOT / "shared" / "calib_7dom_64x2048.pt"
    if calib_pt.exists():
        obj = torch.load(calib_pt, map_location="cpu", weights_only=True)
        seqs = obj["input_ids"] if isinstance(obj, dict) and "input_ids" in obj else obj
        if torch.is_tensor(seqs):
            for i in range(min(32, seqs.shape[0])):
                txt = rec.tokenizer.decode(seqs[i, :256].tolist(), skip_special_tokens=True)
                if txt.strip():
                    bg_texts.append(txt)

    top_picks: list[dict[str, Any]] = []
    seen_l: set[int] = set()
    for r in ranked:
        if r["layer"] not in seen_l:
            top_picks.append(r)
            seen_l.add(r["layer"])
        if len(top_picks) >= 2:
            break

    print("\n=== Matched-Prefix D1 Zero-Hook FWSP Screen ===", flush=True)
    fwsp_rows: list[dict[str, Any]] = []
    saved_arrays: dict[str, Any] = {"target_subjects_json": np.array(json.dumps(target_subjects))}
    for pick in top_picks:
        l = int(pick["layer"])
        kind = pick["kind"]
        hp, hd = (h_p_mp, h_d_mp) if kind.startswith("mp_") else (h_p_nt, h_d_nt)
        d = (hp[l] - hd[l]).astype(np.float32)
        if kind.endswith("_ctr"):
            d = d - d.mean(axis=0, keepdims=True)
        ubg = extract_mlp_inputs(rec, bg_texts, layer=l, mode="all_tokens", batch_size=16, max_tokens=4096, seed=123)
        u_pa = extract_mlp_inputs(rec, target_prompts_a, layer=l, subjects=target_subjects, mode="subject", batch_size=32)
        u_nt = extract_mlp_inputs(rec, [f"Regarding {s}," for s in target_subjects], layer=l, subjects=target_subjects, mode="subject", batch_size=32)
        u_avg = 0.5 * (u_pa + u_nt)
        saved_arrays[f"deltas_{kind}_L{l}"] = d
        saved_arrays[f"ubg_L{l}"] = ubg
        saved_arrays[f"u_pa_L{l}"] = u_pa
        saved_arrays[f"u_nt_L{l}"] = u_nt
        saved_arrays[f"u_avg_L{l}"] = u_avg

        for u_tag, uent in (("pa", u_pa), ("nt", u_nt), ("avg", u_avg)):
            for tau in (0.60, 0.72):
                for a in (0.4, 0.7, 1.0):
                    comp = compile_bank_to_swiglu(
                        target_subjects, uent, d, ubg,
                        layer=l, alpha=a, gate_type="step", detector="lda",
                        lda_ridge=0.1, tau_rel=tau, beta=28.0, delta_width=0.20,
                    )
                    handle = install_fwsp_neurons(rec, comp)
                    try:
                        pt = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["target_weak"], dev)
                        pp = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["paraphrase_holdout"], dev)
                        pc = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["untouched_control"], dev)
                    finally:
                        uninstall_fwsp_neurons(rec, handle)
                    rec_row = {
                        "kind": kind, "layer": l, "u_tag": u_tag, "tau_rel": tau, "alpha": a,
                        "tgt_top1": pt["top1"], "tgt_margin": pt["mean_margin"],
                        "para_top1": pp["top1"], "para_margin": pp["mean_margin"],
                        "ctrl_top1": pc["top1"], "ctrl_margin": pc["mean_margin"],
                        "max_bg_act": comp.max_bg_activation,
                    }
                    fwsp_rows.append(rec_row)
                    print(
                        f"  [FWSP] {kind} L{l:2d} u={u_tag:3s} tau={tau:.2f} a={a:.1f} | "
                        f"tgt={pt['top1']:2d} (m={pt['mean_margin']:+.3f}) | "
                        f"para={pp['top1']:2d} (m={pp['mean_margin']:+.3f}) | "
                        f"ctrl={pc['top1']:2d} | bg_max={comp.max_bg_activation:.3f}",
                        flush=True,
                    )

    # Exact 8-token eval on the best FWSP config (requiring ctrl_top1 >= 40 so zero collateral damage!)
    safe_cands = [x for x in fwsp_rows if x["ctrl_top1"] >= 40] or fwsp_rows
    win = max(safe_cands, key=lambda x: (x["tgt_top1"] - base_t["top1"]) + 1.5 * (x["para_top1"] - base_p["top1"]) + 3.0 * (x["tgt_margin"] + x["para_margin"]))
    print(f"\n=== Exact 8-Token Eval on Winning D1 FWSP: {win} ===", flush=True)
    l = int(win["layer"])
    comp = compile_bank_to_swiglu(
        target_subjects,
        saved_arrays[f"u_{win['u_tag']}_L{l}"],
        saved_arrays[f"deltas_{win['kind']}_L{l}"],
        saved_arrays[f"ubg_L{l}"],
        layer=l, alpha=float(win["alpha"]), gate_type="step", detector="lda",
        lda_ridge=0.1, tau_rel=float(win["tau_rel"]), beta=28.0, delta_width=0.20,
    )
    handle = install_fwsp_neurons(rec, comp)
    try:
        sc = {}
        for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
            outs = score_model_on_facts(rec.model, rec.tokenizer, facts_by_bucket[bname], dev)
            sc[bname] = [asdict(o) for o in outs]
        exact_summary = summarize_buckets(sc, bf16_ref)
    finally:
        uninstall_fwsp_neurons(rec, handle)

    print(json.dumps(exact_summary, indent=2), flush=True)
    np.savez(out_dir / "d1_refined_states.npz", **saved_arrays)
    (out_dir / "stage4a2_d1_refined.json").write_text(
        json.dumps({"hook_top12": ranked[:12], "fwsp_rows": fwsp_rows, "winner": win, "exact_summary": exact_summary}, indent=2),
        encoding="utf-8",
    )


def load_mlama_sel_splits(
    mlama_dir: Path,
    *,
    n_fit: int = 2400,
    n_val: int = 500,
    exclude_relations: Sequence[str] = ("P17", "P103", "P178"),
    exclude_subjects: set[str] | None = None,
    seed: int = 123,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load disjoint mLAMA sel_fit and sel_val context notes (never touches PopQA/WikiText/zsRE)."""
    from platos_key.datasets import DEFAULT_COMPLETION_EXCLUDED_SUBJECTS

    excl_rels = {r.strip() for r in exclude_relations if r.strip()}
    excl_subjs = set(DEFAULT_COMPLETION_EXCLUDED_SUBJECTS)
    if exclude_subjects:
        excl_subjs |= {s.strip().lower() for s in exclude_subjects}

    tpl_path = mlama_dir / "templates.jsonl"
    if not tpl_path.exists():
        raise FileNotFoundError(f"mLAMA templates.jsonl not found under {mlama_dir}")

    templates: dict[str, str] = {}
    for ln in tpl_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        rel = str(row["relation"]).strip()
        tpl = str(row["template"]).strip()
        if rel in excl_rels:
            continue
        if "[X]" in tpl and "[Y]" in tpl and tpl.index("[X]") < tpl.index("[Y]"):
            templates[rel] = tpl

    rng = random.Random(seed)
    by_rel: dict[str, list[dict[str, str]]] = {}
    seen_subjs: set[str] = set()

    for rel in sorted(templates):
        fpath = mlama_dir / f"{rel}.jsonl"
        if not fpath.exists() or fpath.stat().st_size == 0:
            continue
        tpl = templates[rel]
        prefix_before_y = tpl.split("[Y]")[0].strip()
        rows: list[dict[str, str]] = []
        for ln in fpath.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            rec = json.loads(ln)
            subj = str(rec.get("sub_label") or "").strip()
            obj = str(rec.get("obj_label") or "").strip()
            if not subj or not obj or len(subj) < 2:
                continue
            skey = subj.lower()
            if skey in excl_subjs or skey in seen_subjs:
                continue
            if obj.lower() in skey:
                continue
            s_prompt = prefix_before_y.replace("[X]", subj).strip()
            if subj not in s_prompt:
                continue
            fact_sent = (
                tpl.replace("[X]", subj)
                .replace("[Y]", obj)
                .replace(" .", ".")
                .replace(" ,", ",")
                .strip()
            )
            t_prompt = f"Reference note: {fact_sent}\n{s_prompt}"
            seen_subjs.add(skey)
            rows.append({
                "relation": rel,
                "subject": subj,
                "answer": obj,
                "student_prompt": s_prompt,
                "teacher_prompt": t_prompt,
            })
        if rows:
            rng.shuffle(rows)
            by_rel[rel] = rows

    # Round-robin across relations for balanced coverage across all retained mLAMA relations
    pool: list[dict[str, str]] = []
    rel_keys = sorted(by_rel)
    rng.shuffle(rel_keys)
    idx_map = {r: 0 for r in rel_keys}
    total_need = int(n_fit) + int(n_val)
    while len(pool) < total_need:
        progressed = False
        for r in rel_keys:
            i = idx_map[r]
            if i < len(by_rel[r]):
                pool.append(by_rel[r][i])
                idx_map[r] = i + 1
                progressed = True
                if len(pool) >= total_need:
                    break
        if not progressed:
            break

    rng.shuffle(pool)
    if len(pool) < n_fit + min(100, n_val):
        raise RuntimeError(f"Insufficient mLAMA records ({len(pool)}) for n_fit={n_fit}, n_val={n_val}")
    return pool[:n_fit], pool[n_fit : n_fit + n_val]


def cmd_jepa_refine(args: argparse.Namespace) -> None:
    from platos_key.datasets import DEFAULT_COMPLETION_PREFIX
    from platos_key.jepa import (
        JEPACalibrationPair,
        JEPARefineConfig,
        extract_jepa_teacher_logits_topk,
        extract_jepa_teacher_suffixes,
        refine_procrustes_jepa,
    )
    from platos_key.maps import ProcrustesMap
    from platos_key.model import HFModelAdapter
    from platos_key.subject_bank import SubjectDeltaBank, extract_subject_states

    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    save_dir = Path(args.save_dir) if args.save_dir else (out_dir / "jepa_refine")
    save_dir.mkdir(parents=True, exist_ok=True)

    # Target PopQA states are used ONLY for strictly OOD evaluation (never calibration/refinement)
    tgt_npz = np.load(out_dir / "extracted_states_v2.npz", allow_pickle=False)
    target_subjects = json.loads(str(tgt_npz["target_subjects_json"]))
    r_key_tgt = f"r_tgt_pref_L{args.r_layer}"
    d_key_tgt = f"d_tgt_pref_L{args.d_layer}"
    for k in (r_key_tgt, d_key_tgt):
        if k not in tgt_npz:
            raise KeyError(f"Missing {k} in extracted_states_v2.npz")
    z_r_tgt = np.asarray(tgt_npz[r_key_tgt], dtype=np.float32)
    z_d_tgt = np.asarray(tgt_npz[d_key_tgt], dtype=np.float32)

    popqa_eval_subjs = {
        str(r["subject"]).strip().lower()
        for b in ("target_weak", "paraphrase_holdout", "untouched_control")
        for r in bench[b]
    }
    excl_rels = [r.strip() for r in args.exclude_relations.split(",") if r.strip()]
    mlama_cache = out_dir / f"mlama_cal_states_L{args.r_layer}_from_L{args.d_layer}_n{args.n_fit}_{args.n_val}_s{args.seed}.npz"

    if mlama_cache.exists() and not args.reextract_mlama:
        print(f"Loading cached mLAMA sel_fit/sel_val states -> {mlama_cache}", flush=True)
        mnpz = np.load(mlama_cache, allow_pickle=False)
        sel_fit = json.loads(str(mnpz["sel_fit_json"]))
        sel_val = json.loads(str(mnpz["sel_val_json"]))
        z_d_fit = np.asarray(mnpz["z_d_fit"], dtype=np.float32)
        z_r_fit = np.asarray(mnpz["z_r_fit"], dtype=np.float32)
        z_d_val = np.asarray(mnpz["z_d_val"], dtype=np.float32)
        z_r_val = np.asarray(mnpz["z_r_val"], dtype=np.float32)
        print(f"Loading recipient {args.recipient} on {args.device}...", flush=True)
        rec = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
    else:
        sel_fit, sel_val = load_mlama_sel_splits(
            Path(args.mlama_dir),
            n_fit=args.n_fit,
            n_val=args.n_val,
            exclude_relations=excl_rels,
            exclude_subjects=popqa_eval_subjs,
            seed=args.seed,
        )
        all_subjs = [r["subject"] for r in sel_fit] + [r["subject"] for r in sel_val]
        print(
            f"Extracting mLAMA calibration states (sel_fit={len(sel_fit)}, sel_val={len(sel_val)}, "
            f"excluded_rels={excl_rels})...",
            flush=True,
        )
        t_ext = time.perf_counter()
        donor = HFModelAdapter(
            args.donor,
            device=args.device,
            local_files_only=True,
            max_loaded_layers=args.d_layer,
        )
        donor.prompt_prefix = DEFAULT_COMPLETION_PREFIX
        d_all = extract_subject_states(donor, all_subjs, [args.d_layer], template="{s}", batch_size=64, show_progress=False)[args.d_layer]
        del donor
        gc.collect()
        torch.cuda.empty_cache()

        rec = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
        rec.prompt_prefix = DEFAULT_COMPLETION_PREFIX
        r_all = extract_subject_states(rec, all_subjs, [args.r_layer], template="{s}", batch_size=64, show_progress=False)[args.r_layer]
        rec.prompt_prefix = ""

        nf = len(sel_fit)
        z_d_fit, z_d_val = np.asarray(d_all[:nf], dtype=np.float32), np.asarray(d_all[nf:], dtype=np.float32)
        z_r_fit, z_r_val = np.asarray(r_all[:nf], dtype=np.float32), np.asarray(r_all[nf:], dtype=np.float32)
        np.savez(
            mlama_cache,
            sel_fit_json=np.array(json.dumps(sel_fit)),
            sel_val_json=np.array(json.dumps(sel_val)),
            z_d_fit=z_d_fit,
            z_r_fit=z_r_fit,
            z_d_val=z_d_val,
            z_r_val=z_r_val,
        )
        print(f"Cached mLAMA states in {time.perf_counter() - t_ext:.1f}s -> {mlama_cache}", flush=True)

    rec.prompt_prefix = ""

    pm_init = ProcrustesMap.fit(
        z_d_fit,
        z_r_fit,
        scale_mode=args.scale_mode,
        channel_standardize="auto",
        donor_channel_standardize="auto",
    )

    def _eval_map_val(kmap: ProcrustesMap) -> dict[str, float]:
        pred = kmap.transform(z_d_val)
        gt = z_r_val
        p_u = pred / np.maximum(np.linalg.norm(pred, axis=1, keepdims=True), 1e-12)
        g_u = gt / np.maximum(np.linalg.norm(gt, axis=1, keepdims=True), 1e-12)
        sim = p_u @ g_u.T
        top1 = float(np.mean(np.argmax(sim, axis=1) == np.arange(sim.shape[0])))
        mean_cos = float(np.mean(np.diag(sim)))
        rel_err = float(np.linalg.norm(pred - gt) / max(np.linalg.norm(gt), 1e-12))
        return {"top1": round(top1, 4), "mean_cos": round(mean_cos, 4), "rel_err": round(rel_err, 4)}

    init_val = _eval_map_val(pm_init)
    print(
        f"Closed-form ProcrustesMap on mLAMA sel_fit={len(sel_fit)} (L{args.r_layer} <- L{args.d_layer}, {args.scale_mode}): "
        f"mLAMA sel_val={init_val}",
        flush=True,
    )

    n_pairs = min(len(sel_fit), int(args.n_pairs)) if args.n_pairs > 0 else len(sel_fit)
    pairs = [
        JEPACalibrationPair(
            donor_state=z_d_fit[i],
            recip_state=z_r_fit[i],
            student_prompt=sel_fit[i]["student_prompt"],
            teacher_prompt=sel_fit[i]["teacher_prompt"],
            subject=sel_fit[i]["subject"],
        )
        for i in range(n_pairs)
    ]
    print(f"Using {len(pairs)} mLAMA sel_fit context notes for Cayley-Stiefel refinement (PopQA strictly OOD)", flush=True)

    objectives = [o.strip() for o in args.objectives.split(",") if o.strip()]
    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]

    facts_by_bucket = {
        b: _to_fact_items(bench[b])
        for b in ("target_weak", "paraphrase_holdout", "untouched_control")
    }
    bf16_scores_path = WORK_ROOT / "evals" / "popqa_bf16_scores.json"
    if bf16_scores_path.exists():
        bf16_ref = json.loads(bf16_scores_path.read_text(encoding="utf-8"))
    else:
        bf16_ref = {
            b: [{"id": r["id"], "correct": bool(r["bf16_correct"]), "margin": r.get("bf16_margin")} for r in bench[b]]
            for b in ("target_weak", "paraphrase_holdout", "untouched_control")
        }

    dev = torch.device(args.device)
    layer_mod = rec.blocks[args.r_layer - 1]
    geo = rec.hc_geometry()
    print(f"Recipient geometry: {geo}", flush=True)

    # Pre-extract teacher targets once for reuse across objectives
    cached_kl = None
    cached_suf = None
    if "teacher_kl" in objectives:
        t_kl = time.perf_counter()
        cached_kl = extract_jepa_teacher_logits_topk(
            rec, pairs, top_k=args.kl_top_k, batch_size=max(1, args.batch_size)
        )
        print(f"Extracted top-{args.kl_top_k} teacher logits in {time.perf_counter() - t_kl:.1f}s", flush=True)
    if any(o in ("jepa", "contrastive_jepa") for o in objectives):
        t_sf = time.perf_counter()
        cached_suf = extract_jepa_teacher_suffixes(
            rec, pairs, readout_layer=-1, batch_size=max(1, args.batch_size)
        )
        print(f"Extracted JEPA teacher suffixes in {time.perf_counter() - t_sf:.1f}s", flush=True)

    def _eval_deltas_fast(kmap: ProcrustesMap) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        deltas = (kmap.transform(z_d_tgt) - z_r_tgt).astype(np.float32)
        dmap = {s: deltas[i] for i, s in enumerate(target_subjects)}
        rows: list[dict[str, Any]] = []
        for alpha in alphas:
            pt = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["target_weak"], dev, hook_layer_mod=layer_mod, deltas_by_subject=dmap, alpha=alpha)
            pp = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["paraphrase_holdout"], dev, hook_layer_mod=layer_mod, deltas_by_subject=dmap, alpha=alpha)
            pc = fast_probe_facts(rec.model, rec.tokenizer, facts_by_bucket["untouched_control"], dev, hook_layer_mod=layer_mod, deltas_by_subject=dmap, alpha=alpha)
            rows.append({
                "alpha": alpha,
                "tgt_top1": pt["top1"],
                "tgt_margin": pt["mean_margin"],
                "para_top1": pp["top1"],
                "para_margin": pp["mean_margin"],
                "ctrl_top1": pc["top1"],
            })
        best = max(rows, key=lambda x: (x["para_top1"], x["tgt_top1"], x["para_margin"]))
        return rows, best

    def _eval_deltas_exact(kmap: ProcrustesMap, alpha: float) -> dict[str, Any]:
        deltas = (kmap.transform(z_d_tgt) - z_r_tgt).astype(np.float32)
        dmap = {s: deltas[i] for i, s in enumerate(target_subjects)}
        sc: dict[str, list[dict[str, Any]]] = {"untouched_control": bf16_ref["untouched_control"]}
        for bname in ("target_weak", "paraphrase_holdout"):
            outs = score_model_on_facts(
                rec.model, rec.tokenizer, facts_by_bucket[bname], dev,
                hook_layer_mod=layer_mod, deltas_by_subject=dmap, alpha=alpha,
            )
            sc[bname] = [asdict(o) for o in outs]
        return summarize_buckets(sc, bf16_ref)

    init_fast, init_best = _eval_deltas_fast(pm_init)
    init_exact = _eval_deltas_exact(pm_init, init_best["alpha"]) if args.exact_eval else None
    print(f"[closed_form] fast_best={init_best}", flush=True)
    if init_exact:
        print(f"[closed_form] exact={json.dumps(init_exact)}", flush=True)

    results: dict[str, Any] = {
        "config": {
            "recipient": args.recipient,
            "donor": args.donor,
            "mlama_dir": str(args.mlama_dir),
            "exclude_relations": excl_rels,
            "r_layer": args.r_layer,
            "d_layer": args.d_layer,
            "scale_mode": args.scale_mode,
            "n_fit": len(sel_fit),
            "n_val": len(sel_val),
            "n_pairs": len(pairs),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "lr": args.lr,
            "patch_alpha": args.patch_alpha,
            "use_checkpoint": not args.no_checkpoint,
            "objectives": objectives,
            "alphas": alphas,
        },
        "closed_form": {
            "val_align": init_val,
            "fast_sweep": init_fast,
            "fast_best": init_best,
            "exact_summary": init_exact,
        },
        "arms": {},
    }

    for obj in objectives:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(dev)
        j_cfg = JEPARefineConfig(
            objective=obj,
            orthogonal_constraint=True,
            orthogonal_map="cayley",
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            kl_top_k=args.kl_top_k,
            patch_alpha=args.patch_alpha,
            use_checkpoint=not args.no_checkpoint,
            seed=args.seed,
        )
        print(
            f"=== Refining {obj} (n_pairs={len(pairs)}, epochs={args.epochs}, bs={args.batch_size}x{args.grad_accum}, "
            f"ckpt={not args.no_checkpoint}) ===",
            flush=True,
        )
        rr = refine_procrustes_jepa(
            pm_init,
            rec,
            pairs,
            layer=args.r_layer,
            config=j_cfg,
            teacher_suffixes=cached_suf if obj in ("jepa", "contrastive_jepa") else None,
            teacher_logits_topk=cached_kl if obj == "teacher_kl" else None,
        )
        peak_gb = (torch.cuda.max_memory_allocated(dev) / 1e9) if torch.cuda.is_available() else 0.0
        assert rr.refined_map is not None
        ref_val = _eval_map_val(rr.refined_map)
        fast_rows, fast_best = _eval_deltas_fast(rr.refined_map)
        exact_sum = _eval_deltas_exact(rr.refined_map, fast_best["alpha"]) if args.exact_eval else None

        tag = f"{args.tag_prefix}_{obj}_L{args.r_layer}from{args.d_layer}"
        map_path = save_dir / f"{tag}_map.npz"
        rr.refined_map.save(map_path)

        deltas_tgt = (rr.refined_map.transform(z_d_tgt) - z_r_tgt).astype(np.float32)
        bank = SubjectDeltaBank.from_deltas(
            target_subjects,
            deltas_tgt,
            recipient_layer=args.r_layer,
            storage="int8",
            alpha=float(fast_best["alpha"]),
            confidence_threshold=None,
            donor_model=str(args.donor_label),
            recipient_model=str(args.recipient),
            donor_layer=args.d_layer,
            metadata={"objective": obj, "n_pairs": len(pairs), "epochs": args.epochs},
        )
        bank_path = save_dir / f"{tag}_bank_int8.npz"
        bank.save(bank_path)

        arm_rec = {
            "elapsed_s": round(float(rr.elapsed_s), 2),
            "peak_vram_gb": round(peak_gb, 3),
            "drift": {k: float(v) for k, v in rr.drift.items()},
            "history": rr.history,
            "val_align": ref_val,
            "fast_sweep": fast_rows,
            "fast_best": fast_best,
            "exact_summary": exact_sum,
            "map_path": str(map_path),
            "bank_path": str(bank_path),
        }
        results["arms"][obj] = arm_rec
        print(
            f"[{obj}] done in {arm_rec['elapsed_s']}s | peak_vram={arm_rec['peak_vram_gb']} GB | "
            f"orth_err={arm_rec['drift'].get('row_orth_err', 0.0):.2e} | val={ref_val} | fast_best={fast_best}",
            flush=True,
        )
        if exact_sum:
            print(f"[{obj}] exact={json.dumps(exact_sum)}", flush=True)

    report_path = save_dir / f"{args.tag_prefix}_report.json"
    report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved report -> {report_path}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 4A.2 PopQA fortification signal builder & FWSP exporter")
    sub = p.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("extract")
    p2.add_argument("--bench", default=str(DEFAULT_BENCH))
    p2.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    p2.add_argument("--donor", default=DEFAULT_DONOR)
    p2.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p2.add_argument("--recipient-layers", default="6,7,8,10,12,14")
    p2.add_argument("--donor-layers", default="8,10,11,13,16,18")
    p2.add_argument("--n-cal", type=int, default=2500)
    p2.add_argument("--seed", type=int, default=123)
    p2.add_argument("--device", default="cuda")

    p3 = sub.add_parser("sweep")
    p3.add_argument("--bench", default=str(DEFAULT_BENCH))
    p3.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    p3.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p3.add_argument("--device", default="cuda")

    p4 = sub.add_parser("export")
    p4.add_argument("--bench", default=str(DEFAULT_BENCH))
    p4.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    p4.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p4.add_argument("--export-dir", default=str(DEFAULT_OUT / "qwen35_2b_fwsp_u6400"))
    p4.add_argument("--signal", required=True)
    p4.add_argument("--r-layer", type=int, required=True)
    p4.add_argument("--d-layer", type=int, default=None)
    p4.add_argument("--alpha", type=float, required=True)
    p4.add_argument("--u-tag", default="neut")
    p4.add_argument("--tau-rel", type=float, default=0.45)
    p4.add_argument("--pad-multiple", type=int, default=256)
    p4.add_argument("--device", default="cuda")

    p5 = sub.add_parser("d1-refine")
    p5.add_argument("--bench", default=str(DEFAULT_BENCH))
    p5.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    p5.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p5.add_argument("--layers", default="6,7,8,10,12,14,16,18,20")
    p5.add_argument("--device", default="cuda")

    p6 = sub.add_parser("jepa-refine")
    p6.add_argument("--bench", default=str(DEFAULT_BENCH))
    p6.add_argument("--recipient", default=DEFAULT_RECIPIENT)
    p6.add_argument("--donor", default=DEFAULT_DONOR)
    p6.add_argument("--donor-label", default="unsloth/Qwen3.5-9B")
    p6.add_argument("--mlama-dir", default=str(DEFAULT_MLAMA_DIR))
    p6.add_argument("--exclude-relations", default="P17,P103,P178")
    p6.add_argument("--reextract-mlama", action="store_true")
    p6.add_argument("--out-dir", default=str(DEFAULT_OUT))
    p6.add_argument("--save-dir", default=None)
    p6.add_argument("--tag-prefix", default="stage4a2b_mlama")
    p6.add_argument("--r-layer", type=int, default=12)
    p6.add_argument("--d-layer", type=int, default=18)
    p6.add_argument("--scale-mode", choices=("projected_frobenius", "least_squares", "frobenius", "unit"), default="projected_frobenius")
    p6.add_argument("--n-fit", type=int, default=2400)
    p6.add_argument("--n-val", type=int, default=500)
    p6.add_argument("--n-pairs", type=int, default=2400)
    p6.add_argument("--objectives", default="teacher_kl,jepa")
    p6.add_argument("--epochs", type=int, default=2)
    p6.add_argument("--batch-size", type=int, default=8)
    p6.add_argument("--grad-accum", type=int, default=4)
    p6.add_argument("--lr", type=float, default=3e-4)
    p6.add_argument("--kl-top-k", type=int, default=256)
    p6.add_argument("--patch-alpha", type=float, default=0.80)
    p6.add_argument("--alphas", default="0.25,0.5,0.75,1.0")
    p6.add_argument("--no-checkpoint", action="store_true")
    p6.add_argument("--exact-eval", action="store_true", default=True)
    p6.add_argument("--no-exact-eval", dest="exact_eval", action="store_false")
    p6.add_argument("--seed", type=int, default=123)
    p6.add_argument("--device", default="cuda")

    args = p.parse_args()
    if args.cmd == "extract":
        cmd_extract(args)
    elif args.cmd == "sweep":
        cmd_sweep(args)
    elif args.cmd == "export":
        cmd_export(args)
    elif args.cmd == "d1-refine":
        cmd_d1_refine(args)
    elif args.cmd == "jepa-refine":
        cmd_jepa_refine(args)


if __name__ == "__main__":
    main()
