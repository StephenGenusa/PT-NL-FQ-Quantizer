# Factual-retention & weak-knowledge ("dark memory") audit harness for quantization evaluation.
#
# Adapts weak-knowledge detection and before/after factual diffing patterns (both / a_only lost /
# b_only gained / per-relation breakdown / dark-memory survival) to compare a source BF16 model
# against quantized llama.cpp GGUFs (PTQ1_0, PQ2_0, Q2_0, native_trellis) via llama-server or HF.
from __future__ import annotations

import argparse
import json
import re
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass
class FactItem:
    id: str
    subject: str
    relation: str
    prompt: str
    answer: str
    aliases: list[str]


@dataclass
class FactOutcome:
    id: str
    subject: str
    relation: str
    answer: str
    completion: str
    correct: bool
    target_logprob: float | None = None
    margin: float | None = None
    rank: int | None = None
    is_weak: bool = False


# Built-in multi-relation factual probe battery spanning common + long-tail facts (zero benchmark overlap)
BUILTIN_FACTS: list[dict[str, Any]] = [
    {"id": "cap_01", "subject": "France", "relation": "capital", "prompt": "The capital of France is", "answer": "Paris", "aliases": []},
    {"id": "cap_02", "subject": "Kazakhstan", "relation": "capital", "prompt": "The capital of Kazakhstan is", "answer": "Astana", "aliases": ["Nur-Sultan"]},
    {"id": "cap_03", "subject": "Burkina Faso", "relation": "capital", "prompt": "The capital of Burkina Faso is", "answer": "Ouagadougou", "aliases": []},
    {"id": "cap_04", "subject": "Bhutan", "relation": "capital", "prompt": "The capital of Bhutan is", "answer": "Thimphu", "aliases": []},
    {"id": "cap_05", "subject": "Suriname", "relation": "capital", "prompt": "The capital of Suriname is", "answer": "Paramaribo", "aliases": []},
    {"id": "cap_06", "subject": "Eritrea", "relation": "capital", "prompt": "The capital of Eritrea is", "answer": "Asmara", "aliases": []},
    {"id": "cap_07", "subject": "Malawi", "relation": "capital", "prompt": "The capital of Malawi is", "answer": "Lilongwe", "aliases": []},
    {"id": "cap_08", "subject": "Kyrgyzstan", "relation": "capital", "prompt": "The capital of Kyrgyzstan is", "answer": "Bishkek", "aliases": []},
    {"id": "sci_01", "subject": "Tungsten", "relation": "element_symbol", "prompt": "The chemical symbol for tungsten is", "answer": "W", "aliases": []},
    {"id": "sci_02", "subject": "Antimony", "relation": "element_symbol", "prompt": "The chemical symbol for antimony is", "answer": "Sb", "aliases": []},
    {"id": "sci_03", "subject": "Mercury", "relation": "element_symbol", "prompt": "The chemical symbol for mercury is", "answer": "Hg", "aliases": []},
    {"id": "sci_04", "subject": "Tin", "relation": "element_symbol", "prompt": "The chemical symbol for tin is", "answer": "Sn", "aliases": []},
    {"id": "sci_05", "subject": "Chandrasekhar limit", "relation": "physics", "prompt": "The Chandrasekhar limit for a white dwarf is approximately 1.4 times the mass of the", "answer": "Sun", "aliases": ["solar"]},
    {"id": "sci_06", "subject": "Avogadro", "relation": "physics", "prompt": "The SI unit of electrical conductance is the", "answer": "siemens", "aliases": ["Siemens"]},
    {"id": "sci_07", "subject": "Mitosis", "relation": "biology", "prompt": "The enzyme that synthesizes RNA from a DNA template is RNA", "answer": "polymerase", "aliases": []},
    {"id": "sci_08", "subject": "Planck", "relation": "physics", "prompt": "The powerhouse organelle of eukaryotic cells that generates most ATP is the", "answer": "mitochondrion", "aliases": ["mitochondria"]},
    {"id": "aut_01", "subject": "The Master and Margarita", "relation": "author", "prompt": "The novel The Master and Margarita was written by Mikhail", "answer": "Bulgakov", "aliases": []},
    {"id": "aut_02", "subject": "Ficciones", "relation": "author", "prompt": "The short story collection Ficciones was written by Jorge Luis", "answer": "Borges", "aliases": []},
    {"id": "aut_03", "subject": "Invisible Cities", "relation": "author", "prompt": "The novel Invisible Cities was written by Italo", "answer": "Calvino", "aliases": []},
    {"id": "aut_04", "subject": "The Tin Drum", "relation": "author", "prompt": "The novel The Tin Drum was written by Gunter", "answer": "Grass", "aliases": []},
    {"id": "aut_05", "subject": "Pedro Paramo", "relation": "author", "prompt": "The novel Pedro Paramo was written by Juan", "answer": "Rulfo", "aliases": []},
    {"id": "aut_06", "subject": "The Leopard", "relation": "author", "prompt": "The novel The Leopard was written by Giuseppe Tomasi di", "answer": "Lampedusa", "aliases": []},
    {"id": "hist_01", "subject": "Treaty of Westphalia", "relation": "year", "prompt": "The Peace of Westphalia ended the Thirty Years War in the year", "answer": "1648", "aliases": []},
    {"id": "hist_02", "subject": "Magna Carta", "relation": "year", "prompt": "The Magna Carta was sealed at Runnymede in the year", "answer": "1215", "aliases": []},
    {"id": "hist_03", "subject": "Battle of Lepanto", "relation": "year", "prompt": "The naval Battle of Lepanto took place in the year", "answer": "1571", "aliases": []},
    {"id": "hist_04", "subject": "Treaty of Tordesillas", "relation": "year", "prompt": "The Treaty of Tordesillas was signed in the year", "answer": "1494", "aliases": []},
    {"id": "cs_01", "subject": "Dijkstra", "relation": "cs", "prompt": "The time complexity of binary search on a sorted array of n elements is O(log", "answer": "n", "aliases": []},
    {"id": "cs_02", "subject": "TCP", "relation": "cs", "prompt": "The default TCP port number for HTTPS is", "answer": "443", "aliases": []},
    {"id": "cs_03", "subject": "POSIX", "relation": "cs", "prompt": "In Unix systems, the process ID of the initial init or systemd process is", "answer": "1", "aliases": []},
    {"id": "cs_04", "subject": "IEEE 754", "relation": "cs", "prompt": "In IEEE 754 single-precision float32, the exponent field uses", "answer": "8", "aliases": ["eight"]},
    {"id": "geo_01", "subject": "Danube", "relation": "geography", "prompt": "The longest river in South America is the", "answer": "Amazon", "aliases": []},
    {"id": "geo_02", "subject": "Lake Baikal", "relation": "geography", "prompt": "The deepest freshwater lake on Earth is Lake", "answer": "Baikal", "aliases": []},
]


def load_facts(path: str | Path | None = None) -> list[FactItem]:
    if path is None or str(path) == "":
        raw = BUILTIN_FACTS
    else:
        raw = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    out = []
    for i, r in enumerate(raw):
        out.append(FactItem(
            id=str(r.get("id", f"fact_{i:04d}")),
            subject=str(r.get("subject", "")),
            relation=str(r.get("relation", "general")),
            prompt=str(r["prompt"]),
            answer=str(r["answer"]),
            aliases=[str(a) for a in r.get("aliases", [])],
        ))
    return out


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def fact_matches(completion: str, answer: str, aliases: Sequence[str] = ()) -> bool:
    comp = _norm_text(completion)
    if not comp:
        return False
    for cand in [answer, *aliases]:
        c = _norm_text(cand)
        if not c:
            continue
        # Match as leading word/token prefix with boundary check so "1" does not match "1648"
        if re.match(rf"^[\"'(\[]?{re.escape(c)}(?:$|[\s.,;:!?)\"'/\]-])", comp):
            return True
    return False


def score_facts_hf(
    model_dir: str,
    facts: Sequence[FactItem],
    *,
    device: str = "cuda",
    max_new_tokens: int = 8,
    weak_margin_thresh: float = 1.0,
    weak_rank_max: int = 10,
) -> list[FactOutcome]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device(device)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dt, local_files_only=True).to(dev).eval()

    outcomes: list[FactOutcome] = []
    with torch.no_grad():
        for f in facts:
            inp = tok(f.prompt, return_tensors="pt", add_special_tokens=True).to(dev)
            logits = model(**inp).logits[0, -1].float()
            logp = torch.log_softmax(logits, dim=-1)

            # First target token (with leading space, matching English continuation)
            ans_ids = tok.encode(" " + f.answer, add_special_tokens=False) or tok.encode(f.answer, add_special_tokens=False)
            t_id = int(ans_ids[0])
            t_lp = float(logp[t_id].item())
            rank = int((logp > t_lp).sum().item()) + 1
            # Best competing token logprob
            top2_vals, top2_idx = torch.topk(logp, k=2)
            best_other = float(top2_vals[1].item()) if int(top2_idx[0].item()) == t_id else float(top2_vals[0].item())
            margin = t_lp - best_other

            gen = model.generate(
                **inp, max_new_tokens=max_new_tokens, do_sample=False,
                pad_token_id=tok.eos_token_id,
            )
            comp = tok.decode(gen[0, inp["input_ids"].shape[1]:], skip_special_tokens=True)
            ok = fact_matches(comp, f.answer, f.aliases)
            is_weak = (ok and margin < weak_margin_thresh) or ((not ok) and rank <= weak_rank_max)
            outcomes.append(FactOutcome(
                id=f.id, subject=f.subject, relation=f.relation, answer=f.answer,
                completion=comp.strip(), correct=ok, target_logprob=round(t_lp, 4),
                margin=round(margin, 4), rank=rank, is_weak=is_weak,
            ))
    return outcomes


def score_facts_llama_server(
    server_url: str,
    facts: Sequence[FactItem],
    *,
    max_new_tokens: int = 8,
    timeout: float = 30.0,
) -> list[FactOutcome]:
    base = server_url.rstrip("/")
    url = f"{base}/completion"
    outcomes: list[FactOutcome] = []
    for f in facts:
        body = json.dumps({
            "prompt": f.prompt,
            "n_predict": max_new_tokens,
            "temperature": 0.0,
            "top_k": 1,
            "stop": ["\n", "."],
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        comp = str(data.get("content", "")).strip()
        ok = fact_matches(comp, f.answer, f.aliases)
        outcomes.append(FactOutcome(
            id=f.id, subject=f.subject, relation=f.relation, answer=f.answer,
            completion=comp, correct=ok,
        ))
    return outcomes


def diff_outcomes(base: Sequence[FactOutcome], quant: Sequence[FactOutcome]) -> dict[str, Any]:
    """Exact factual retention & anti-hallucination diff between baseline (A) and quantized (B)."""
    b_map = {o.id: o for o in base}
    q_map = {o.id: o for o in quant}
    ids = [o.id for o in base if o.id in q_map]

    both, a_only, b_only, neither = [], [], [], []
    weak_base_ok, weak_retained = 0, 0
    by_rel: dict[str, dict[str, int]] = {}

    for fid in ids:
        oa = b_map[fid]
        ob = q_map[fid]
        rel = by_rel.setdefault(oa.relation, {"n": 0, "both": 0, "a_only": 0, "b_only": 0, "neither": 0})
        rel["n"] += 1
        if oa.correct and ob.correct:
            both.append(fid)
            rel["both"] += 1
        elif oa.correct and not ob.correct:
            a_only.append({"id": fid, "subject": oa.subject, "relation": oa.relation, "answer": oa.answer, "base_comp": oa.completion, "quant_comp": ob.completion, "base_margin": oa.margin, "was_weak": oa.is_weak})
            rel["a_only"] += 1
        elif (not oa.correct) and ob.correct:
            b_only.append(fid)
            rel["b_only"] += 1
        else:
            neither.append(fid)
            rel["neither"] += 1

        if oa.correct and oa.is_weak:
            weak_base_ok += 1
            if ob.correct:
                weak_retained += 1

    base_correct = len(both) + len(a_only)
    quant_correct = len(both) + len(b_only)
    n_total = len(ids)
    retention = len(both) / max(base_correct, 1)
    weak_ret = (weak_retained / weak_base_ok) if weak_base_ok > 0 else None

    return {
        "n_facts": n_total,
        "base_accuracy": round(base_correct / max(n_total, 1), 4),
        "quant_accuracy": round(quant_correct / max(n_total, 1), 4),
        "both": len(both),
        "a_only_lost_count": len(a_only),
        "b_only_gained_count": len(b_only),
        "neither": len(neither),
        "retention_rate": round(retention, 4),
        "weak_base_correct": weak_base_ok,
        "weak_retained": weak_retained,
        "weak_retention_rate": round(weak_ret, 4) if weak_ret is not None else None,
        "relation_summary": by_rel,
        "lost_facts": a_only,
    }


def self_test() -> None:
    facts = load_facts(None)
    assert len(facts) == len(BUILTIN_FACTS) and len(facts) >= 30
    assert fact_matches("Paris, the largest city", "Paris")
    assert fact_matches(" 1648.", "1648")
    assert not fact_matches("1648", "1"), "numeric boundary check failed"
    assert fact_matches("Nur-Sultan (now Astana)", "Astana", ["Nur-Sultan"])

    # Synthetic A vs B diff check
    base = [
        FactOutcome("f1", "France", "capital", "Paris", "Paris", True, -0.05, 5.2, 1, False),
        FactOutcome("f2", "Bhutan", "capital", "Thimphu", "Thimphu", True, -0.90, 0.4, 1, True),
        FactOutcome("f3", "Eritrea", "capital", "Asmara", "Asmara", True, -1.10, 0.2, 1, True),
        FactOutcome("f4", "Tin", "element_symbol", "Sn", "Ti", False, -2.50, -0.8, 3, True),
        FactOutcome("f5", "Suriname", "capital", "Paramaribo", "Georgetown", False, -6.0, -4.0, 25, False),
    ]
    quant = [
        FactOutcome("f1", "France", "capital", "Paris", "Paris", True),
        FactOutcome("f2", "Bhutan", "capital", "Thimphu", "Kathmandu", False),  # lost weak fact
        FactOutcome("f3", "Eritrea", "capital", "Asmara", "Asmara", True),     # retained weak fact
        FactOutcome("f4", "Tin", "element_symbol", "Sn", "Sn", True),          # gained
        FactOutcome("f5", "Suriname", "capital", "Paramaribo", "Lima", False), # neither
    ]
    rep = diff_outcomes(base, quant)
    assert rep["both"] == 2 and rep["a_only_lost_count"] == 1 and rep["b_only_gained_count"] == 1 and rep["neither"] == 1
    assert rep["weak_base_correct"] == 2 and rep["weak_retained"] == 1 and rep["weak_retention_rate"] == 0.5
    assert rep["lost_facts"][0]["id"] == "f2" and rep["lost_facts"][0]["was_weak"] is True
    assert rep["relation_summary"]["capital"]["a_only"] == 1
    assert rep["relation_summary"]["element_symbol"]["b_only"] == 1
    print(f"fact_audit self-test: facts={len(facts)}, synthetic retention={rep['retention_rate']}, weak_ret={rep['weak_retention_rate']}")
    print("fact_audit self-test PASSED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--facts", default="", help="optional JSONL fact file; defaults to built-in 32-fact battery")
    ap.add_argument("--hf-model", default="", help="score a Hugging Face model directory")
    ap.add_argument("--server-url", default="", help="score a running llama-server URL (e.g. http://127.0.0.1:8080)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="", help="write scored outcomes JSON")
    ap.add_argument("--diff-base", default="", help="baseline outcomes JSON to diff against")
    ap.add_argument("--diff-quant", default="", help="quantized outcomes JSON to diff against")
    a = ap.parse_args()
    if a.self_test:
        self_test()
        return
    if a.diff_base and a.diff_quant:
        base = [FactOutcome(**d) for d in json.loads(Path(a.diff_base).read_text(encoding="utf-8"))]
        quant = [FactOutcome(**d) for d in json.loads(Path(a.diff_quant).read_text(encoding="utf-8"))]
        rep = diff_outcomes(base, quant)
        print(json.dumps(rep, indent=2))
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        return

    facts = load_facts(a.facts or None)
    if a.hf_model:
        outcomes = score_facts_hf(a.hf_model, facts, device=a.device)
    elif a.server_url:
        outcomes = score_facts_llama_server(a.server_url, facts)
    else:
        raise SystemExit("Specify --self-test, --hf-model, --server-url, or --diff-base/--diff-quant")

    n_ok = sum(o.correct for o in outcomes)
    n_weak = sum(o.is_weak for o in outcomes)
    print(f"scored {len(outcomes)} facts: correct={n_ok}/{len(outcomes)} ({100.0*n_ok/len(outcomes):.1f}%), weak/dark={n_weak}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps([asdict(o) for o in outcomes], indent=2) + "\n", encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
