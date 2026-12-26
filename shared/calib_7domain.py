# Shared 7-domain leak-disjoint calibration & eval loader for Track A (PTQ1_0/QAT) and Track B (NariQ).
#
# Reads FITQ's SPDX-audited, benchmark-decontaminated 7-domain corpora (default_calib.jsonl.gz /
# default_eval.jsonl.gz), applies the target HF tokenizer chat template with single-doc right-padding
# (zero cross-doc seam contamination) and assistant-only kl_mask, and exports both:
#   - .pt  (input_ids, valid_mask, kl_mask, domains, sub_domains) for Track A ptq_gptq.py / qat.py
#   - .npz (ids, mask, offsets, sources, groups) compatible with NariQ nariq/encode/calib.py
#
# Corpora format, chat normalization, and multi-template assistant KL masking adapted from
# FITQ by Morrowmake (https://github.com/Morrowmake/fitq, Apache-2.0 License).
from __future__ import annotations

import argparse
import gzip
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from shared.paths import FITQ_DIR, MODELS_DIR

FITQ_TEXT_DIR = FITQ_DIR / "fitq" / "text"
DEFAULT_CALIB_GZ = FITQ_TEXT_DIR / "default_calib.jsonl.gz"
DEFAULT_EVAL_GZ = FITQ_TEXT_DIR / "default_eval.jsonl.gz"

# FITQ 2.0 v5 7-domain calibration weights (raw_anchor replaces legacy long_context;
# long-context chat/code/SWE records live in sub_domains long_* under agentic/code/chat).
CALIB_DOMAIN_WEIGHTS = {
    "agentic": 0.20,
    "code": 0.16,
    "chat": 0.15,
    "multilingual": 0.14,
    "stem": 0.13,
    "raw_anchor": 0.12,
    "structured": 0.10,
}
EVAL_DOMAIN_WEIGHTS = {k: 1.0 / 7.0 for k in CALIB_DOMAIN_WEIGHTS}
DOMAIN_ALIASES = {"long_context": "raw_anchor"}

# Agentic/coding domains (and long_* sub-domains) map to NariQ AGENT (0); broader domains map to GENERAL (1)
AGENT_DOMAINS = {"agentic", "code"}

# (detect_markers, asst_open_markers, stop_close_markers, next_turn_close_markers)
_CHAT_MARKER_FAMILIES = (
    (("<|im_start|>", "<|im_end|>"), ("<|im_start|>assistant\n", "<|im_start|>assistant"), ("<|im_end|>",), ("<|im_start|>",)),
    (("<|start_header_id|>", "<|eot_id|>"), ("<|start_header_id|>assistant<|end_header_id|>\n\n", "<|start_header_id|>assistant<|end_header_id|>\n", "<|start_header_id|>assistant<|end_header_id|>"), ("<|eot_id|>", "<|eom_id|>"), ("<|start_header_id|>",)),
    (("<start_of_turn>", "<end_of_turn>"), ("<start_of_turn>model\n", "<start_of_turn>model"), ("<end_of_turn>",), ("<start_of_turn>",)),
    (("<|assistant|>", "<|user|>"), ("<|assistant|>\n", "<|assistant|>"), ("<|end|>", "<|endoftext|>"), ("<|user|>", "<|system|>", "<|tool|>")),
    (("[INST]", "[/INST]"), ("[/INST]",), ("</s>",), ("[INST]",)),
)


def _normalize_tool_calls(tc: list[Any]) -> list[Any]:
    out = []
    for item in tc:
        if not isinstance(item, dict):
            out.append(item)
            continue
        item_c = dict(item)
        fn = item_c.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            raw_args = fn["arguments"].strip()
            if raw_args.startswith("{"):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        fn_c = dict(fn)
                        fn_c["arguments"] = parsed
                        item_c["function"] = fn_c
                except json.JSONDecodeError:
                    pass
        out.append(item_c)
    return out


def _normalize_messages(msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    norm = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        raw_c = m.get("content")
        if isinstance(raw_c, list):
            parts = [x.get("text", "") if isinstance(x, dict) else str(x) for x in raw_c]
            content = "\n".join(p for p in parts if p)
        else:
            content = "" if raw_c is None else str(raw_c)
        entry: dict[str, Any] = {"role": str(m.get("role") or "user").strip() or "user", "content": content}
        for rk in ("reasoning_content", "thinking", "reasoning"):
            rv = m.get(rk)
            if isinstance(rv, str) and rv.strip():
                entry["reasoning_content"] = rv
                break
        tc = m.get("tool_calls")
        if isinstance(tc, list) and tc:
            entry["tool_calls"] = _normalize_tool_calls(tc)
        for mk in ("name", "tool_call_id"):
            mv = m.get(mk)
            if isinstance(mv, str) and mv.strip():
                entry[mk] = mv.strip()
        if entry["content"].strip() or "reasoning_content" in entry or "tool_calls" in entry:
            norm.append(entry)
    # Collapse consecutive leading system messages
    if len(norm) > 1 and norm[0]["role"] == "system":
        i = 0
        sys_parts = []
        while i < len(norm) and norm[i]["role"] == "system":
            if norm[i]["content"].strip():
                sys_parts.append(norm[i]["content"].strip())
            i += 1
        if i > 1:
            norm = ([{"role": "system", "content": "\n\n".join(sys_parts)}] if sys_parts else []) + norm[i:]
    return norm


def _render_record(obj: dict[str, Any], tok: Any) -> tuple[str, bool]:
    """Render one JSONL record to text; returns (rendered_text, is_chat)."""
    msgs = obj.get("messages")
    if isinstance(msgs, list) and msgs:
        norm = _normalize_messages(msgs)
        if not norm:
            return "", False
        tools = obj.get("tools")
        if isinstance(tools, str) and tools.strip().startswith("["):
            try:
                tools = json.loads(tools)
            except json.JSONDecodeError:
                tools = None
        if not isinstance(tools, list) or not tools:
            tools = None
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            for kw in ({"tools": tools} if tools else {}, {}):
                try:
                    rendered = tok.apply_chat_template(norm, tokenize=False, add_generation_prompt=False, **kw)
                    if isinstance(rendered, str) and rendered.strip():
                        return rendered, True
                except Exception:
                    continue
        # Fallback ChatML rendering if tokenizer has no chat template
        parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in norm]
        return "".join(parts), True
    txt = obj.get("text") or obj.get("content") or ""
    return str(txt), False


def _encode_marker(tok: Any, text: str) -> tuple[int, ...] | None:
    try:
        ids = tok.encode(text, add_special_tokens=False)
        return tuple(int(x) for x in ids) if ids else None
    except Exception:
        return None


def _find_subseq(seq: list[int], pat: tuple[int, ...], start: int) -> int:
    m = len(pat)
    end = len(seq) - m + 1
    p0 = pat[0]
    for i in range(start, end):
        if seq[i] == p0 and tuple(seq[i:i + m]) == pat:
            return i
    return -1


def infer_assistant_mask(ids: list[int], tok: Any, is_chat: bool) -> list[bool]:
    """Token-level boolean mask: True on assistant-written tokens (+ turn stop token) for chat, all non-pos0 for text."""
    n = len(ids)
    if n == 0:
        return []
    if not is_chat:
        return [i > 0 for i in range(n)]

    for detect, opens, stops, nexts in _CHAT_MARKER_FAMILIES:
        det_pats = [p for s in detect if (p := _encode_marker(tok, s))]
        if not any(_find_subseq(ids, p, 0) >= 0 for p in det_pats):
            continue
        open_pats = sorted({p for s in opens if (p := _encode_marker(tok, s))}, key=len, reverse=True)
        stop_pats = sorted({p for s in stops if (p := _encode_marker(tok, s))}, key=len, reverse=True)
        next_pats = sorted({p for s in nexts if (p := _encode_marker(tok, s))}, key=len, reverse=True)
        if not open_pats:
            continue

        mask = [False] * n
        pos = 0
        while pos < n:
            best_open = -1
            best_open_len = 0
            for op in open_pats:
                idx = _find_subseq(ids, op, pos)
                if idx >= 0 and (best_open < 0 or idx < best_open or (idx == best_open and len(op) > best_open_len)):
                    best_open = idx
                    best_open_len = len(op)
            if best_open < 0:
                break
            start_asst = best_open + best_open_len
            best_end = n
            include_end = False
            for sp in stop_pats:
                idx = _find_subseq(ids, sp, start_asst)
                if idx >= 0 and idx + len(sp) <= best_end:
                    best_end = idx + len(sp)
                    include_end = True
            for npat in next_pats:
                idx = _find_subseq(ids, npat, start_asst)
                if idx >= 0 and idx < best_end:
                    best_end = idx
                    include_end = False
            for i in range(start_asst, best_end):
                mask[i] = True
            pos = best_end if (include_end or best_end > start_asst) else start_asst + 1

        if any(mask):
            mask[0] = False
            return mask

    # Fallback if markers were not recognized: keep non-pos0 tokens
    return [i > 0 for i in range(n)]


def _window_single_doc(ids: list[int], mask: list[bool], seq_len: int) -> tuple[list[int], list[bool]]:
    """Extract one contiguous window of length <= seq_len guaranteed to retain assistant tokens when present."""
    n = len(ids)
    if n <= seq_len:
        return ids, mask
    # If prefix already has enough assistant tokens, keep prefix; else center around the first assistant span
    prefix_asst = sum(mask[:seq_len])
    min_asst = max(8, min(64, seq_len // 8))
    if prefix_asst >= min_asst:
        return ids[:seq_len], mask[:seq_len]
    asst_positions = [i for i, m in enumerate(mask) if m]
    if not asst_positions:
        return ids[:seq_len], mask[:seq_len]
    first_a = asst_positions[0]
    start = max(0, min(first_a - seq_len // 3, n - seq_len))
    return ids[start:start + seq_len], mask[start:start + seq_len]


def build_dataset(
    gz_path: Path,
    tok: Any,
    *,
    n_seqs: int = 128,
    seq_len: int = 2048,
    seed: int = 42,
    split: str = "calib",
    min_tokens: int = 64,
) -> dict[str, Any]:
    """Load, balance across 7 domains, tokenize with single-doc right-padding and assistant kl_mask."""
    weights = CALIB_DOMAIN_WEIGHTS if split == "calib" else EVAL_DOMAIN_WEIGHTS
    by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in weights}
    with gzip.open(gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            obj = json.loads(line)
            raw_dom = str(obj.get("category") or obj.get("domain") or "")
            dom = DOMAIN_ALIASES.get(raw_dom, raw_dom)
            if dom in by_dom:
                by_dom[dom].append(obj)

    rng = random.Random(seed)
    for dom in by_dom:
        rng.shuffle(by_dom[dom])

    # Compute exact integer per-domain quotas summing to n_seqs
    doms = sorted(weights.keys())
    raw_q = [weights[d] * n_seqs for d in doms]
    quotas = {d: int(q) for d, q in zip(doms, raw_q)}
    rem = n_seqs - sum(quotas.values())
    for d in sorted(doms, key=lambda x: weights[x] * n_seqs - quotas[x], reverse=True)[:rem]:
        quotas[d] += 1

    pad_id = tok.pad_token_id
    if pad_id is None:
        pad_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    rows_ids: list[list[int]] = []
    rows_valid: list[list[bool]] = []
    rows_kl: list[list[bool]] = []
    rows_dom: list[str] = []
    rows_sub: list[str] = []
    rows_rec_id: list[str] = []

    for dom in doms:
        want = quotas[dom]
        got = 0
        for obj in by_dom[dom]:
            if got >= want:
                break
            text, is_chat = _render_record(obj, tok)
            if not text.strip():
                continue
            ids = tok.encode(text, add_special_tokens=False)
            if len(ids) < min_tokens:
                continue
            mask = infer_assistant_mask(ids, tok, is_chat=is_chat)
            ids_w, mask_w = _window_single_doc(ids, mask, seq_len)
            if not any(mask_w):
                continue
            L = len(ids_w)
            pad_n = seq_len - L
            rows_ids.append(ids_w + [int(pad_id)] * pad_n)
            rows_valid.append([True] * L + [False] * pad_n)
            rows_kl.append(mask_w + [False] * pad_n)
            rows_dom.append(dom)
            rows_sub.append(str(obj.get("sub_domain") or dom))
            rows_rec_id.append(str(obj.get("id") or f"{dom}_{got}"))
            got += 1

    # Deterministic interleaved shuffle so partial slices stay domain-balanced
    order = list(range(len(rows_ids)))
    rng.shuffle(order)
    rows_ids = [rows_ids[i] for i in order]
    rows_valid = [rows_valid[i] for i in order]
    rows_kl = [rows_kl[i] for i in order]
    rows_dom = [rows_dom[i] for i in order]
    rows_sub = [rows_sub[i] for i in order]
    rows_rec_id = [rows_rec_id[i] for i in order]

    return {
        "input_ids": torch.tensor(rows_ids, dtype=torch.int64),
        "valid_mask": torch.tensor(rows_valid, dtype=torch.bool),
        "kl_mask": torch.tensor(rows_kl, dtype=torch.bool),
        "domains": rows_dom,
        "sub_domains": rows_sub,
        "record_ids": rows_rec_id,
        "meta": {
            "source": str(gz_path),
            "split": split,
            "seq_len": seq_len,
            "seed": seed,
            "pad_id": int(pad_id),
            "n_seqs": len(rows_ids),
        },
    }


def save_nariq_npz(payload: dict[str, Any], out_npz: Path) -> None:
    """Export single-doc sequences (unpadded valid spans) to NariQ nariq/encode/calib.py .npz format."""
    ids_t = payload["input_ids"]
    valid_t = payload["valid_mask"]
    kl_t = payload["kl_mask"]
    doms = payload["domains"]
    subs = payload.get("sub_domains") or doms
    rids = payload["record_ids"]

    seq_ids = []
    seq_masks = []
    offsets = [0]
    sources = []
    groups = []
    for i in range(ids_t.shape[0]):
        v = valid_t[i]
        s_id = ids_t[i][v].numpy().astype(np.int32)
        s_mk = kl_t[i][v].numpy().astype(np.uint8)
        seq_ids.append(s_id)
        seq_masks.append(s_mk)
        offsets.append(offsets[-1] + int(s_id.shape[0]))
        is_agent = doms[i] in AGENT_DOMAINS or str(subs[i]).startswith("long_")
        sources.append(0 if is_agent else 1)
        groups.append(f"{doms[i]}:{rids[i]}")

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_npz,
        ids=np.concatenate(seq_ids) if seq_ids else np.zeros((0,), dtype=np.int32),
        mask=np.concatenate(seq_masks) if seq_masks else np.zeros((0,), dtype=np.uint8),
        offsets=np.asarray(offsets, dtype=np.int64),
        sources=np.asarray(sources, dtype=np.uint8),
        groups=np.asarray(groups, dtype=str),
    )


def self_test(model_dir: str = str(MODELS_DIR / "Qwen3.5-2B")) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    p1 = build_dataset(DEFAULT_CALIB_GZ, tok, n_seqs=21, seq_len=512, seed=42, split="calib")
    p2 = build_dataset(DEFAULT_CALIB_GZ, tok, n_seqs=21, seq_len=512, seed=42, split="calib")
    assert torch.equal(p1["input_ids"], p2["input_ids"]), "dataset build is not deterministic"
    assert torch.equal(p1["kl_mask"], p2["kl_mask"]), "kl_mask build is not deterministic"
    assert torch.equal(p1["valid_mask"], p2["valid_mask"]), "valid_mask build is not deterministic"

    dom_counts: dict[str, int] = {}
    for d in p1["domains"]:
        dom_counts[d] = dom_counts.get(d, 0) + 1
    assert set(dom_counts.keys()) == set(CALIB_DOMAIN_WEIGHTS.keys()), f"missing domains: {dom_counts}"
    # Every row must have valid_mask contiguous from 0 (single-doc right-padded) and kl_mask subset of valid_mask
    assert bool(((~p1["valid_mask"]) & p1["kl_mask"]).any()) is False, "kl_mask active on padded positions"
    assert bool((p1["kl_mask"].sum(dim=1) > 0).all()), "every row must have > 0 active kl_mask tokens"
    assert bool((p1["kl_mask"][:, 0] == False).all()), "position 0 must not be in kl_mask"

    pe = build_dataset(DEFAULT_EVAL_GZ, tok, n_seqs=14, seq_len=512, seed=7, split="eval")
    eval_doms = set(pe["domains"])
    assert eval_doms == set(EVAL_DOMAIN_WEIGHTS.keys()), f"missing eval domains: {eval_doms}"

    asst_frac = float(p1["kl_mask"].float().sum() / p1["valid_mask"].float().sum())
    print(f"calib_7domain self-test: 7/7 domains={dom_counts}, valid_toks={int(p1['valid_mask'].sum())}, kl_mask_frac={asst_frac:.3f}")
    print("calib_7domain self-test PASSED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model", default=str(MODELS_DIR / "Qwen3.5-2B"))
    ap.add_argument("--split", choices=("calib", "eval"), default="calib")
    ap.add_argument("--n-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-pt", default="")
    ap.add_argument("--out-npz", default="")
    a = ap.parse_args()
    if a.self_test:
        self_test(model_dir=a.model)
        return
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    gz = DEFAULT_CALIB_GZ if a.split == "calib" else DEFAULT_EVAL_GZ
    payload = build_dataset(gz, tok, n_seqs=a.n_seqs, seq_len=a.seq_len, seed=a.seed, split=a.split)
    if a.out_pt:
        out_p = Path(a.out_pt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, out_p)
        print(f"wrote {out_p} ({payload['input_ids'].shape}, valid={int(payload['valid_mask'].sum())}, kl={int(payload['kl_mask'].sum())})")
    if a.out_npz:
        out_n = Path(a.out_npz)
        save_nariq_npz(payload, out_n)
        print(f"wrote {out_n} (NariQ Calib npz)")


if __name__ == "__main__":
    main()
