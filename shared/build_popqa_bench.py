# Stage 4A.1: Build a 3-bucket PopQA long-tail factual benchmark (target_weak / paraphrase_holdout /
# untouched_control) mined uniquely on a source BF16 model, and score unfortified GGUFs on all 3 buckets.
#
# Reads locally cached akariasai/PopQA test.tsv (zero network needed).
# Output JSONs live in QuantEncodingWork/evals/.
from __future__ import annotations

import argparse
import csv
import glob
import json
import random
import re
import subprocess
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from shared import fact_audit as FA
from shared.paths import HF_HUB_CACHE, QUANT_WORK_ROOT, REPO_ROOT as ROOT

DEFAULT_OUT_DIR = QUANT_WORK_ROOT / "evals"

# (template_A_mining, template_B_paraphrase_holdout) -- strictly distinct phrasings per relation
TEMPLATES: dict[str, tuple[str, str]] = {
    "capital": ("The capital of {subj} is", "{subj}'s capital city is"),
    "capital of": ("{subj} is the capital of", "The territory whose capital is {subj} is"),
    "author": ("{subj} was written by", "The author of {subj} is"),
    "director": ("The film {subj} was directed by", "The director of {subj} is"),
    "composer": ("The music for {subj} was composed by", "{subj}'s composer is"),
    "country": ("{subj} is located in the country of", "The country containing {subj} is"),
    "place of birth": ("{subj} was born in", "The birthplace of {subj} is"),
    "sport": ("{subj} is known for the sport of", "The sport associated with {subj} is"),
    "occupation": ("{subj} worked as a", "The profession of {subj} is"),
    "religion": ("{subj} followed the religion of", "The religion practiced by {subj} is"),
}


def find_popqa_tsv() -> Path:
    hits = sorted(glob.glob(str(HF_HUB_CACHE / "datasets--akariasai--PopQA" / "snapshots" / "*" / "test.tsv")))
    if not hits:
        raise FileNotFoundError("PopQA test.tsv not found in ~/.cache/huggingface/hub")
    return Path(hits[-1])


def _clean_aliases(raw_obj: str, raw_possible: str) -> list[str]:
    ans_list: list[str] = []
    try:
        parsed = json.loads(raw_possible)
        if isinstance(parsed, list):
            ans_list = [str(x).strip() for x in parsed if str(x).strip()]
    except Exception:
        pass
    seen = {raw_obj.strip().lower()}
    aliases = []
    for a in ans_list:
        low = a.lower()
        if low not in seen and len(a) >= 2:
            seen.add(low)
            aliases.append(a)
    return aliases


def _answer_in_subject(subj: str, answer: str) -> bool:
    s = subj.lower()
    a = answer.lower().strip()
    return len(a) >= 3 and a in s


def sample_popqa_pool(tsv_path: Path, pool_size: int = 600, seed: int = 42) -> list[dict[str, Any]]:
    """Sample a balanced medium-to-long-tail PopQA pool with unique subjects and dual templates."""
    by_rel: dict[str, list[dict[str, Any]]] = {r: [] for r in TEMPLATES}
    seen_subj: set[str] = set()
    with tsv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            rel = row.get("prop", "")
            if rel not in TEMPLATES:
                continue
            subj = (row.get("subj") or "").strip()
            obj = (row.get("obj") or "").strip()
            if not subj or not obj or _answer_in_subject(subj, obj):
                continue
            skey = subj.lower()
            if skey in seen_subj:
                continue
            try:
                spop = int(float(row.get("s_pop", "0") or 0))
            except ValueError:
                spop = 0
            # Focus on medium-to-long-tail (s_pop >= 500) so BF16 has meaningful trained signal to audit
            if spop < 500:
                continue
            seen_subj.add(skey)
            aliases = _clean_aliases(obj, row.get("possible_answers", "[]"))
            ta, tb = TEMPLATES[rel]
            by_rel[rel].append({
                "id": f"popqa_{row['id']}",
                "subject": subj,
                "relation": rel,
                "answer": obj,
                "aliases": aliases,
                "s_pop": spop,
                "prompt": ta.format(subj=subj),
                "paraphrase": tb.format(subj=subj),
            })

    rng = random.Random(seed)
    # Sort each relation by descending popularity, stratify top/mid/tail to get a rich SNR spectrum
    out: list[dict[str, Any]] = []
    per_rel = max(1, pool_size // len(TEMPLATES))
    for rel in sorted(TEMPLATES):
        items = by_rel[rel]
        items.sort(key=lambda x: x["s_pop"], reverse=True)
        # Take top 3*per_rel then sample uniformly to span strong + weak + dark-memory bands
        cand = items[: max(per_rel * 3, 120)]
        rng.shuffle(cand)
        out.extend(cand[:per_rel])

    rng.shuffle(out)
    return out[:pool_size]


def mine_bf16_pool(model_dir: str, pool: list[dict[str, Any]], device: str = "cuda") -> list[dict[str, Any]]:
    """Score Prompt A on BF16 model to measure exact margin, rank, and greedy correctness."""
    facts_a = [
        FA.FactItem(
            id=r["id"], subject=r["subject"], relation=r["relation"],
            prompt=r["prompt"], answer=r["answer"], aliases=r["aliases"],
        )
        for r in pool
    ]
    outcomes = FA.score_facts_hf(
        model_dir, facts_a, device=device, max_new_tokens=8,
        weak_margin_thresh=2.0, weak_rank_max=15,
    )
    out_map = {o.id: o for o in outcomes}
    enriched = []
    for r in pool:
        o = out_map[r["id"]]
        rec = dict(r)
        rec["bf16_correct"] = o.correct
        rec["bf16_completion"] = o.completion
        rec["bf16_logprob"] = o.target_logprob
        rec["bf16_margin"] = o.margin
        rec["bf16_rank"] = o.rank
        rec["bf16_is_weak"] = o.is_weak
        enriched.append(rec)
    return enriched


def build_three_buckets(
    enriched: list[dict[str, Any]],
    n_target: int = 100,
    n_control: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Partition mined PopQA pool into target_weak (100), paraphrase_holdout (same 100), untouched_control (100)."""
    rng = random.Random(seed)
    # Fragile known (correct with small margin < 2.5) + dark memories (wrong but rank <= 15)
    fragile_known = [r for r in enriched if r["bf16_correct"] and (r["bf16_margin"] is not None and r["bf16_margin"] < 2.5)]
    dark_mem = [r for r in enriched if (not r["bf16_correct"]) and (r["bf16_rank"] is not None and r["bf16_rank"] <= 15)]
    strong_known = [r for r in enriched if r["bf16_correct"] and (r["bf16_margin"] is not None and r["bf16_margin"] >= 2.5)]
    unknown = [r for r in enriched if (not r["bf16_correct"]) and (r["bf16_rank"] is None or r["bf16_rank"] > 15)]

    fragile_known.sort(key=lambda r: float(r["bf16_margin"]))
    dark_mem.sort(key=lambda r: int(r["bf16_rank"]))
    rng.shuffle(strong_known)
    rng.shuffle(unknown)

    # Target bucket: ~60% fragile known (so unfortified 2.5 bpw loses many of them) + ~40% dark memories (below SNR in BF16!)
    want_frag = min(len(fragile_known), int(round(0.6 * n_target)))
    want_dark = min(len(dark_mem), n_target - want_frag)
    target = fragile_known[:want_frag] + dark_mem[:want_dark]
    used_ids = {r["id"] for r in target}

    # Top up target if needed from remaining fragile/dark/lowest-margin strong
    rem_pool = [r for r in (fragile_known[want_frag:] + dark_mem[want_dark:] + strong_known) if r["id"] not in used_ids]
    if len(target) < n_target:
        extra = rem_pool[: n_target - len(target)]
        target.extend(extra)
        used_ids.update(r["id"] for r in extra)

    # Control bucket: completely disjoint subjects, balanced across remaining known (strong + fragile) + dark
    rem_known = [r for r in (strong_known + fragile_known) if r["id"] not in used_ids]
    rem_dark = [r for r in dark_mem if r["id"] not in used_ids]
    rng.shuffle(rem_known)
    rng.shuffle(rem_dark)
    c_known = min(len(rem_known), int(round(0.75 * n_control)))
    c_dark = min(len(rem_dark), n_control - c_known)
    control = rem_known[:c_known] + rem_dark[:c_dark]
    used_ctrl = {r["id"] for r in control}
    if len(control) < n_control:
        fill = [r for r in (rem_known[c_known:] + rem_dark[c_dark:] + unknown) if r["id"] not in used_ids and r["id"] not in used_ctrl]
        control.extend(fill[: n_control - len(control)])

    # Paraphrase holdout uses the exact same 100 target entities with strictly alternate Prompt B
    paraphrase = []
    for r in target:
        p = dict(r)
        p["id"] = r["id"] + "_para"
        p["orig_id"] = r["id"]
        p["prompt"] = r["paraphrase"]
        paraphrase.append(p)

    return {
        "meta": {
            "pool_size": len(enriched),
            "pool_bf16_correct": sum(r["bf16_correct"] for r in enriched),
            "pool_fragile_known": len(fragile_known),
            "pool_dark_mem": len(dark_mem),
            "pool_strong_known": len(strong_known),
            "n_target": len(target),
            "n_paraphrase": len(paraphrase),
            "n_control": len(control),
            "target_bf16_correct": sum(r["bf16_correct"] for r in target),
            "control_bf16_correct": sum(r["bf16_correct"] for r in control),
        },
        "target_weak": target,
        "paraphrase_holdout": paraphrase,
        "untouched_control": control,
    }


def _to_fact_items(rows: list[dict[str, Any]]) -> list[FA.FactItem]:
    return [
        FA.FactItem(
            id=r["id"], subject=r["subject"], relation=r["relation"],
            prompt=r["prompt"], answer=r["answer"], aliases=r["aliases"],
        )
        for r in rows
    ]


def score_buckets_hf(model_dir: str, bench: dict[str, Any], device: str = "cuda") -> dict[str, list[dict[str, Any]]]:
    res = {}
    for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
        outs = FA.score_facts_hf(model_dir, _to_fact_items(bench[bname]), device=device, max_new_tokens=8)
        res[bname] = [asdict(o) for o in outs]
    return res


def score_buckets_gguf(gguf: Path, server_bin: Path, bench: dict[str, Any], port: int = 8093) -> dict[str, list[dict[str, Any]]]:
    cmd = [str(server_bin), "-m", str(gguf), "-ngl", "99", "-c", "4096", "--port", str(port), "--no-webui"]
    # Never use stderr=PIPE without draining (64 KB pipe buffer deadlocks llama-server over 300 requests)
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    try:
        ready = False
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (rc={proc.returncode})")
            try:
                with urllib.request.urlopen(f"{url}/health", timeout=2.0) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("llama-server health timeout")
        res = {}
        for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
            outs = FA.score_facts_llama_server(url, _to_fact_items(bench[bname]), max_new_tokens=8)
            res[bname] = [asdict(o) for o in outs]
        return res
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def summarize_against_base(base_scores: dict[str, list[dict[str, Any]]], quant_scores: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    out = {}
    for bname in ("target_weak", "paraphrase_holdout", "untouched_control"):
        b_out = [FA.FactOutcome(**d) for d in base_scores[bname]]
        q_out = [FA.FactOutcome(**d) for d in quant_scores[bname]]
        d = FA.diff_outcomes(b_out, q_out)
        out[bname] = {
            "base_acc": d["base_accuracy"],
            "quant_acc": d["quant_accuracy"],
            "retention": d["retention_rate"],
            "both": d["both"],
            "lost": d["a_only_lost_count"],
            "gained": d["b_only_gained_count"],
        }
    return out


def self_test() -> None:
    tsv = find_popqa_tsv()
    pool = sample_popqa_pool(tsv, pool_size=120, seed=42)
    assert len(pool) == 120
    subjs = {r["subject"].lower() for r in pool}
    assert len(subjs) == 120, "duplicate subjects in pool"
    assert all(r["prompt"] != r["paraphrase"] for r in pool), "prompt and paraphrase must differ"
    # Synthetic mining check
    fake = []
    for i, r in enumerate(pool):
        c = dict(r)
        if i < 30:
            c.update(bf16_correct=True, bf16_margin=0.6, bf16_rank=1, bf16_is_weak=True)
        elif i < 55:
            c.update(bf16_correct=False, bf16_margin=-0.5, bf16_rank=4, bf16_is_weak=True)
        elif i < 100:
            c.update(bf16_correct=True, bf16_margin=5.0, bf16_rank=1, bf16_is_weak=False)
        else:
            c.update(bf16_correct=False, bf16_margin=-4.0, bf16_rank=50, bf16_is_weak=False)
        fake.append(c)
    b = build_three_buckets(fake, n_target=40, n_control=40, seed=42)
    t_subjs = {r["subject"].lower() for r in b["target_weak"]}
    c_subjs = {r["subject"].lower() for r in b["untouched_control"]}
    assert t_subjs.isdisjoint(c_subjs), "target_weak and untouched_control must have disjoint subjects"
    assert len(b["paraphrase_holdout"]) == 40
    print(f"build_popqa_bench self-test PASS: pool={len(pool)}, target={len(b['target_weak'])}, control={len(b['untouched_control'])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--mine", action="store_true", help="mine BF16 model and write 3-bucket benchmark + BF16 baseline")
    ap.add_argument("--model", default=str(ROOT / "models" / "Qwen3.5-2B"))
    ap.add_argument("--pool-size", type=int, default=600)
    ap.add_argument("--n-target", type=int, default=100)
    ap.add_argument("--n-control", type=int, default=100)
    ap.add_argument("--bench-json", default=str(DEFAULT_OUT_DIR / "popqa_3bucket.json"))
    ap.add_argument("--base-scores", default=str(DEFAULT_OUT_DIR / "popqa_bf16_scores.json"))
    ap.add_argument("--score-gguf", default="", help="score a GGUF against --bench-json and --base-scores")
    ap.add_argument("--score-hf", default="", help="score an HF model against --bench-json and --base-scores")
    ap.add_argument("--server-bin", default=str(ROOT / "build" / "bin" / "llama-server"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--port", type=int, default=8093)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    if a.self_test:
        self_test()
        return

    bench_p = Path(a.bench_json)
    base_p = Path(a.base_scores)
    bench_p.parent.mkdir(parents=True, exist_ok=True)

    if a.mine:
        tsv = find_popqa_tsv()
        pool = sample_popqa_pool(tsv, pool_size=a.pool_size, seed=42)
        t0 = time.time()
        enriched = mine_bf16_pool(a.model, pool, device=a.device)
        bench = build_three_buckets(enriched, n_target=a.n_target, n_control=a.n_control, seed=42)
        bench_p.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
        print(f"mined {len(pool)} PopQA facts in {time.time()-t0:.1f}s: {json.dumps(bench['meta'])}", flush=True)
        # Also score BF16 on all 3 buckets (including paraphrase_holdout!)
        bf16_scores = score_buckets_hf(a.model, bench, device=a.device)
        base_p.write_text(json.dumps(bf16_scores, indent=2) + "\n", encoding="utf-8")
        for bk in ("target_weak", "paraphrase_holdout", "untouched_control"):
            acc = sum(d["correct"] for d in bf16_scores[bk]) / max(len(bf16_scores[bk]), 1)
            print(f"  BF16 {bk:20s}: acc={acc:.3f} ({sum(d['correct'] for d in bf16_scores[bk])}/{len(bf16_scores[bk])})", flush=True)
        return

    bench = json.loads(bench_p.read_text(encoding="utf-8"))
    base_scores = json.loads(base_p.read_text(encoding="utf-8"))
    if a.score_gguf:
        scores = score_buckets_gguf(Path(a.score_gguf), Path(a.server_bin), bench, port=a.port)
    elif a.score_hf:
        scores = score_buckets_hf(a.score_hf, bench, device=a.device)
    else:
        raise SystemExit("Specify --self-test, --mine, --score-gguf, or --score-hf")

    summary = summarize_against_base(base_scores, scores)
    tag = a.tag or Path(a.score_gguf or a.score_hf).stem
    out_raw = bench_p.parent / f"popqa_{tag}_scores.json"
    out_sum = bench_p.parent / f"popqa_{tag}_summary.json"
    out_raw.write_text(json.dumps(scores, indent=2) + "\n", encoding="utf-8")
    out_sum.write_text(json.dumps({"tag": tag, "summary": summary}, indent=2) + "\n", encoding="utf-8")
    print(
        f"[{tag}] "
        f"target_weak={summary['target_weak']['quant_acc']:.3f}(ret {summary['target_weak']['retention']:.3f}, -{summary['target_weak']['lost']}/+{summary['target_weak']['gained']}) | "
        f"paraphrase={summary['paraphrase_holdout']['quant_acc']:.3f}(ret {summary['paraphrase_holdout']['retention']:.3f}, -{summary['paraphrase_holdout']['lost']}/+{summary['paraphrase_holdout']['gained']}) | "
        f"control={summary['untouched_control']['quant_acc']:.3f}(ret {summary['untouched_control']['retention']:.3f}, -{summary['untouched_control']['lost']}/+{summary['untouched_control']['gained']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
