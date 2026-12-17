# Verify how well a BF16-calibrated platos-key v0.9.1 teacher_kl SubjectDeltaBank transfers
# onto quantized IQ4_XS and IQ3_M GGUF weights (residual drift, OOD PopQA, OOD mLAMA_val, PPL).
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F

import gguf
import gguf.quants as gq
from platos_key.datasets import DEFAULT_COMPLETION_PREFIX
from platos_key.maps import ProcrustesMap
from platos_key.model import HFModelAdapter
from platos_key.subject_bank import SubjectDeltaBank, extract_subject_states

from shared import fact_audit as FA
from shared.paths import QUANT_WORK_ROOT as WORK_ROOT, REPO_ROOT as ROOT


def _gguf_to_hf_key(name: str) -> str | None:
    if name == "token_embd.weight":
        return "model.embed_tokens.weight"
    if not name.startswith("blk."):
        return None
    parts = name.split(".")
    if len(parts) < 3:
        return None
    idx = parts[1]
    rest = ".".join(parts[2:])
    mapping = {
        "attn_q.weight": f"model.layers.{idx}.self_attn.q_proj.weight",
        "attn_k.weight": f"model.layers.{idx}.self_attn.k_proj.weight",
        "attn_v.weight": f"model.layers.{idx}.self_attn.v_proj.weight",
        "attn_output.weight": f"model.layers.{idx}.self_attn.o_proj.weight",
        "attn_qkv.weight": f"model.layers.{idx}.linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": f"model.layers.{idx}.linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": f"model.layers.{idx}.linear_attn.in_proj_a.weight",
        "ssm_beta.weight": f"model.layers.{idx}.linear_attn.in_proj_b.weight",
        "ssm_out.weight": f"model.layers.{idx}.linear_attn.out_proj.weight",
        "ffn_gate.weight": f"model.layers.{idx}.mlp.gate_proj.weight",
        "ffn_up.weight": f"model.layers.{idx}.mlp.up_proj.weight",
        "ffn_down.weight": f"model.layers.{idx}.mlp.down_proj.weight",
    }
    return mapping.get(rest)


@torch.no_grad()
def load_dequantized_gguf_into_model(model: torch.nn.Module, gguf_path: Path) -> dict[str, Any]:
    """Dequantize every quantized 2D weight tensor from GGUF into the PyTorch model in-place."""
    reader = gguf.GGUFReader(str(gguf_path))
    sd = model.state_dict()
    loaded = 0
    min_cos = 1.0
    worst_name = ""

    for t in reader.tensors:
        hf_key = _gguf_to_hf_key(t.name)
        if hf_key is None or hf_key not in sd:
            continue
        if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16, gguf.GGMLQuantizationType.BF16):
            continue
        arr = np.squeeze(gq.dequantize(t.data, t.tensor_type))
        target = sd[hf_key]
        if tuple(arr.shape) != tuple(target.shape):
            if tuple(arr.T.shape) == tuple(target.shape):
                arr = arr.T
            else:
                raise ValueError(f"Shape mismatch for {t.name} -> {hf_key}: gguf={arr.shape}, hf={tuple(target.shape)}")

        w_new = torch.from_numpy(np.ascontiguousarray(arr)).to(device=target.device, dtype=torch.float32)
        w_ref = target.detach().float()
        cos = float(F.cosine_similarity(w_new.flatten(), w_ref.flatten(), dim=0).item())
        if cos < min_cos:
            min_cos = cos
            worst_name = t.name
        if cos < 0.90:
            raise RuntimeError(f"Unexpected low cosine ({cos:.4f}) loading {t.name} -> {hf_key}; check layout/permutation!")
        target.copy_(w_new.to(dtype=target.dtype))
        loaded += 1

    # Sync tied lm_head if tied
    if getattr(model.config, "tie_word_embeddings", False) and hasattr(model, "lm_head"):
        model.lm_head.weight.copy_(sd["model.embed_tokens.weight"])

    return {"loaded_tensors": loaded, "min_weight_cos": round(min_cos, 5), "worst_tensor": worst_name}


@torch.no_grad()
def eval_ppl_7dom(model: torch.nn.Module, tok: Any, eval_txt: Path, device: torch.device, max_chunks: int = 32, seq_len: int = 512) -> float:
    text = eval_txt.read_text(encoding="utf-8")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    n_chunks = min(max_chunks, len(ids) // seq_len)
    nll_sum = 0.0
    tok_cnt = 0
    for c in range(n_chunks):
        chunk = torch.tensor([ids[c * seq_len : (c + 1) * seq_len]], dtype=torch.long, device=device)
        logits = model(input_ids=chunk, use_cache=False).logits[:, :-1, :].float()
        targets = chunk[:, 1:]
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
        nll_sum += float(loss.item())
        tok_cnt += int(targets.numel())
    return round(math.exp(nll_sum / max(1, tok_cnt)), 4)


@torch.no_grad()
def score_facts_batched(
    model: torch.nn.Module,
    tok: Any,
    rows: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    prompt_key: str = "prompt",
    layer_mod: torch.nn.Module | None = None,
    bank: SubjectDeltaBank | None = None,
    alpha: float = 0.75,
    gate_p1_thresh: float | None = None,
    baseline_p1: Sequence[float] | None = None,
    batch_size: int = 32,
) -> tuple[dict[str, Any], list[float]]:
    """Fast batched first-token exact/top1 + margin evaluator with optional SubjectDeltaBank hook."""
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    mdtype = next(model.parameters()).dtype

    # Pre-build subject lookup from int8 bank (dequantized exactly as served)
    bank_map: dict[str, np.ndarray] = {}
    if bank is not None:
        for s in bank.subjects:
            v = bank.lookup(s)
            if v is not None:
                bank_map[s.strip().lower()] = np.asarray(v, dtype=np.float32)

    hits = 0
    margins: list[float] = []
    p1_list: list[float] = []
    fired_cnt = 0

    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        seq_ids: list[list[int]] = []
        target_tids: list[int] = []
        patch_specs: list[tuple[int, int, np.ndarray]] = []

        for bi, r in enumerate(chunk):
            pr = str(r[prompt_key])
            subj = str(r["subject"])
            ans = str(r["answer"])
            ids = tok(pr, add_special_tokens=True)["input_ids"]
            seq_ids.append(ids)
            a_ids = tok.encode(" " + ans, add_special_tokens=False) or tok.encode(ans, add_special_tokens=False)
            target_tids.append(int(a_ids[0]))

            if layer_mod is not None and bank_map:
                vec = bank_map.get(subj.strip().lower())
                if vec is not None:
                    should_fire = True
                    if gate_p1_thresh is not None and baseline_p1 is not None:
                        should_fire = float(baseline_p1[start + bi]) < float(gate_p1_thresh)
                    if should_fire:
                        p_idx = pr.rfind(subj)
                        if p_idx >= 0:
                            pref = tok(pr[: p_idx + len(subj)], add_special_tokens=True)["input_ids"]
                            spos = min(len(pref) - 1, len(ids) - 1)
                        else:
                            spos = len(ids) - 1
                        patch_specs.append((bi, spos, vec))
                        fired_cnt += 1

        mlen = max(len(x) for x in seq_ids)
        bsz = len(chunk)
        inp = torch.full((bsz, mlen), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((bsz, mlen), dtype=torch.long, device=device)
        plist: list[tuple[int, int, torch.Tensor]] = []
        for bi, ids in enumerate(seq_ids):
            pl = mlen - len(ids)
            inp[bi, pl:] = torch.tensor(ids, dtype=torch.long, device=device)
            attn[bi, pl:] = 1
        for bi, spos, vec in patch_specs:
            pl = mlen - len(seq_ids[bi])
            plist.append((bi, pl + spos, torch.as_tensor(vec * float(alpha), device=device, dtype=mdtype)))

        pos = (attn.long().cumsum(dim=-1) - 1).clamp(min=0)
        handle = None
        if layer_mod is not None and plist:
            def _hook(_mod: torch.nn.Module, _inp: Any, out: Any, pl=plist) -> Any:
                h = (out[0] if isinstance(out, tuple) else out).clone()
                for bi, sp, dv in pl:
                    h[bi, sp] = h[bi, sp] + dv.to(device=h.device, dtype=h.dtype)
                return (h,) + out[1:] if isinstance(out, tuple) else h

            handle = layer_mod.register_forward_hook(_hook)

        try:
            logits = model(input_ids=inp, attention_mask=attn, position_ids=pos, use_cache=False, logits_to_keep=1).logits[:, -1, :].float()
        finally:
            if handle is not None:
                handle.remove()

        logp = F.log_softmax(logits, dim=-1)
        probs_max = logp.exp().max(dim=-1).values
        top2_vals, top2_idx = torch.topk(logp, k=2, dim=-1)
        for bi, tid in enumerate(target_tids):
            tlp = float(logp[bi, tid].item())
            rk = int((logp[bi] > tlp).sum().item()) + 1
            best_other = float(top2_vals[bi, 1].item()) if int(top2_idx[bi, 0].item()) == tid else float(top2_vals[bi, 0].item())
            margins.append(tlp - best_other)
            p1_list.append(float(probs_max[bi].item()))
            if rk == 1:
                hits += 1

    n = len(rows)
    return {
        "n": n,
        "top1": hits,
        "top1_acc": round(hits / max(1, n), 4),
        "mean_margin": round(float(np.mean(margins)), 4),
        "fired": fired_cnt,
    }, p1_list


def main() -> None:
    p = argparse.ArgumentParser(description="Verify BF16-calibrated platos-key bank transfer onto IQ4_XS and IQ3_M GGUFs")
    p.add_argument("--recipient", default=str(ROOT / "models" / "Qwen3.5-2B"))
    p.add_argument("--map-path", default=str(WORK_ROOT / "fortify" / "jepa_refine" / "full2400_mlama_teacher_kl_L12from18_map.npz"))
    p.add_argument("--mlama-cache", default=str(WORK_ROOT / "fortify" / "mlama_cal_states_L12_from_L18_n2400_500_s123.npz"))
    p.add_argument("--popqa-states", default=str(WORK_ROOT / "fortify" / "extracted_states_v2.npz"))
    p.add_argument("--popqa-bench", default=str(WORK_ROOT / "evals" / "popqa_3bucket.json"))
    p.add_argument("--eval-7dom", default=str(ROOT / "scratch" / "hf_qwen4" / "inputs" / "eval_7dom.txt"))
    p.add_argument("--iq4-gguf", default=str(WORK_ROOT / "fortify" / "local_std_gguf_ablation" / "model_b0_stock_IQ4_XS.gguf"))
    p.add_argument("--iq3-gguf", default=str(WORK_ROOT / "fortify" / "local_std_gguf_ablation" / "model_b0_stock_IQ3_M.gguf"))
    p.add_argument("--r-layer", type=int, default=12)
    p.add_argument("--d-layer", type=int, default=18)
    p.add_argument("--alphas", default="0.5,0.75,1.0")
    p.add_argument("--gate-thresh", type=float, default=0.50)
    p.add_argument("--out-json", default=str(WORK_ROOT / "fortify" / "jepa_refine" / "bank_on_quant_gguf_report.json"))
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    dev = torch.device(args.device)
    kmap = ProcrustesMap.load(args.map_path)
    print(f"Loaded refined teacher_kl ProcrustesMap: {kmap.d_in} -> {kmap.d_out}", flush=True)

    mnpz = np.load(args.mlama_cache, allow_pickle=False)
    sel_val = json.loads(str(mnpz["sel_val_json"]))
    val_subjs = [r["subject"] for r in sel_val]
    z_d_val = np.asarray(mnpz["z_d_val"], dtype=np.float32)
    z_r_val_bf16 = np.asarray(mnpz["z_r_val"], dtype=np.float32)

    pnpz = np.load(args.popqa_states, allow_pickle=False)
    popqa_subjs = json.loads(str(pnpz["target_subjects_json"]))
    z_d_popqa = np.asarray(pnpz[f"d_tgt_pref_L{args.d_layer}"], dtype=np.float32)
    z_r_popqa_bf16 = np.asarray(pnpz[f"r_tgt_pref_L{args.r_layer}"], dtype=np.float32)

    popqa_bench = json.loads(Path(args.popqa_bench).read_text(encoding="utf-8"))
    eval_7dom = Path(args.eval_7dom)

    # Combined subject list for a single unified int8 SubjectDeltaBank (500 OOD mLAMA_val + 100 OOD PopQA)
    all_bank_subjs = val_subjs + popqa_subjs
    z_d_all = np.concatenate([z_d_val, z_d_popqa], axis=0)
    z_r_all_bf16 = np.concatenate([z_r_val_bf16, z_r_popqa_bf16], axis=0)
    mapped_all = np.asarray(kmap.transform(z_d_all), dtype=np.float32)
    deltas_bf16 = (mapped_all - z_r_all_bf16).astype(np.float32)

    bank_bf16 = SubjectDeltaBank.from_deltas(
        all_bank_subjs,
        deltas_bf16,
        recipient_layer=args.r_layer,
        storage="int8",
        alpha=0.75,
        confidence_threshold=args.gate_thresh,
        donor_model="Qwen3.5-9B",
        recipient_model="Qwen3.5-2B",
        donor_layer=args.d_layer,
    )
    print(f"Built unified int8 SubjectDeltaBank: {len(bank_bf16.subjects)} subjects at L{args.r_layer}", flush=True)

    alphas = [float(x) for x in args.alphas.split(",") if x.strip()]
    report: dict[str, Any] = {"config": vars(args), "models": {}}

    model_specs = [
        ("BF16", None),
        ("IQ4_XS", Path(args.iq4_gguf)),
        ("IQ3_M", Path(args.iq3_gguf)),
    ]

    for mtag, gpath in model_specs:
        print(f"\n================ Evaluating {mtag} ================", flush=True)
        rec = HFModelAdapter(args.recipient, device=args.device, local_files_only=True)
        load_meta = None
        if gpath is not None:
            load_meta = load_dequantized_gguf_into_model(rec.model, gpath)
            print(f"[{mtag}] Loaded GGUF weights: {load_meta}", flush=True)

        layer_mod = rec.blocks[args.r_layer - 1]
        ppl = eval_ppl_7dom(rec.model, rec.tokenizer, eval_7dom, dev, max_chunks=32, seq_len=512)

        # Measure exact L12 residual drift vs BF16 on all 600 subjects
        rec.prompt_prefix = DEFAULT_COMPLETION_PREFIX
        z_r_cur = extract_subject_states(rec, all_bank_subjs, [args.r_layer], template="{s}", batch_size=64, show_progress=False)[args.r_layer]
        rec.prompt_prefix = ""
        z_r_cur = np.asarray(z_r_cur, dtype=np.float32)
        u_cur = z_r_cur / np.maximum(np.linalg.norm(z_r_cur, axis=1, keepdims=True), 1e-12)
        u_bf = z_r_all_bf16 / np.maximum(np.linalg.norm(z_r_all_bf16, axis=1, keepdims=True), 1e-12)
        resid_cos = float(np.mean(np.sum(u_cur * u_bf, axis=1)))
        resid_rel_l2 = float(np.linalg.norm(z_r_cur - z_r_all_bf16) / max(np.linalg.norm(z_r_all_bf16), 1e-12))
        print(f"[{mtag}] 7-dom PPL={ppl} | L{args.r_layer} resid vs BF16: cos={resid_cos:.5f}, rel_l2={resid_rel_l2:.5f}", flush=True)

        # Baseline (unhooked) scores + baseline p1 for uncertainty gating
        base_mlama, p1_mlama = score_facts_batched(rec.model, rec.tokenizer, sel_val, dev, prompt_key="student_prompt")
        base_tgt, p1_tgt = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["target_weak"], dev, prompt_key="prompt")
        base_para, p1_para = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["paraphrase_holdout"], dev, prompt_key="prompt")
        base_ctrl, p1_ctrl = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["untouched_control"], dev, prompt_key="prompt")
        print(
            f"[{mtag} BASE] mLAMA_val={base_mlama['top1']}/500 ({base_mlama['top1_acc']:.3f}) | "
            f"PopQA tgt={base_tgt['top1']} para={base_para['top1']} ctrl={base_ctrl['top1']}",
            flush=True,
        )

        # Also build quant-recalibrated delta bank (same BF16 Q map, subtracting z_quant instead of z_bf16)
        banks_to_test: list[tuple[str, SubjectDeltaBank]] = [("bf16_bank", bank_bf16)]
        if gpath is not None:
            deltas_q = (mapped_all - z_r_cur).astype(np.float32)
            bank_q = SubjectDeltaBank.from_deltas(
                all_bank_subjs,
                deltas_q,
                recipient_layer=args.r_layer,
                storage="int8",
                alpha=0.75,
                confidence_threshold=args.gate_thresh,
                donor_model="Qwen3.5-9B",
                recipient_model=f"Qwen3.5-2B-{mtag}",
                donor_layer=args.d_layer,
            )
            banks_to_test.append(("qdelta_bank", bank_q))

        arms_out: dict[str, Any] = {}
        for btag, bobj in banks_to_test:
            for mode, gth in (("ung", None), ("pwr", args.gate_thresh)):
                best_row = None
                sweep_rows = []
                for alpha in alphas:
                    rm, _ = score_facts_batched(rec.model, rec.tokenizer, sel_val, dev, prompt_key="student_prompt", layer_mod=layer_mod, bank=bobj, alpha=alpha, gate_p1_thresh=gth, baseline_p1=p1_mlama)
                    rt, _ = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["target_weak"], dev, prompt_key="prompt", layer_mod=layer_mod, bank=bobj, alpha=alpha, gate_p1_thresh=gth, baseline_p1=p1_tgt)
                    rp, _ = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["paraphrase_holdout"], dev, prompt_key="prompt", layer_mod=layer_mod, bank=bobj, alpha=alpha, gate_p1_thresh=gth, baseline_p1=p1_para)
                    rc, _ = score_facts_batched(rec.model, rec.tokenizer, popqa_bench["untouched_control"], dev, prompt_key="prompt", layer_mod=layer_mod, bank=bobj, alpha=alpha, gate_p1_thresh=gth, baseline_p1=p1_ctrl)
                    row = {
                        "alpha": alpha,
                        "mlama_val": rm,
                        "popqa_tgt": rt,
                        "popqa_para": rp,
                        "popqa_ctrl": rc,
                    }
                    sweep_rows.append(row)
                    if best_row is None or (rm["top1"], rt["top1"], rp["top1"]) > (best_row["mlama_val"]["top1"], best_row["popqa_tgt"]["top1"], best_row["popqa_para"]["top1"]):
                        best_row = row
                assert best_row is not None
                kname = f"{btag}_{mode}"
                arms_out[kname] = {"best": best_row, "sweep": sweep_rows}
                for rw in sweep_rows:
                    print(
                        f"[{mtag} +{kname:15s} a={rw['alpha']:.2f}] "
                        f"mLAMA_val={rw['mlama_val']['top1']:3d}/500 ({rw['mlama_val']['top1'] - base_mlama['top1']:+3d}) | "
                        f"PopQA tgt={rw['popqa_tgt']['top1']:2d} ({rw['popqa_tgt']['top1'] - base_tgt['top1']:+3d}) "
                        f"para={rw['popqa_para']['top1']:2d} ({rw['popqa_para']['top1'] - base_para['top1']:+3d}) "
                        f"ctrl={rw['popqa_ctrl']['top1']:2d} ({rw['popqa_ctrl']['top1'] - base_ctrl['top1']:+2d})",
                        flush=True,
                    )

        report["models"][mtag] = {
            "load_meta": load_meta,
            "eval_7dom_ppl": ppl,
            "resid_vs_bf16": {"cos": round(resid_cos, 5), "rel_l2": round(resid_rel_l2, 5)},
            "baseline": {
                "mlama_val": base_mlama,
                "popqa_tgt": base_tgt,
                "popqa_para": base_para,
                "popqa_ctrl": base_ctrl,
            },
            "arms": arms_out,
        }
        del rec
        gc.collect()
        torch.cuda.empty_cache()

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved report -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
