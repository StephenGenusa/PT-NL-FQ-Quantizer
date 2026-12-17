"""General-data part of the calibration mix (paper: math, science, chat, code and long-document replies, 30%).

  gen_general.py prompts --out prompts.jsonl --per-source 120     # prompts from public datasets (datasets-server API)
  gen_general.py generate --prompts prompts.jsonl --logs DIR --server http://127.0.0.1:8080 --workers 2

`generate` writes one proxy-format JSONL per prompt into DIR, so calibgen/to_calib.py turns them into sequences.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import urllib.parse
import urllib.request
from pathlib import Path

# (name, dataset, config, split, field picker)
SOURCES = [
    ("math", "openai/gsm8k", "main", "train", lambda r: r["question"]),
    ("math-hard", "EleutherAI/hendrycks_math", "algebra", "train", lambda r: r["problem"]),
    ("science", "allenai/sciq", "default", "train",
     lambda r: f"{r['question']}\nExplain your reasoning, then give the answer."),
    ("chat", "HuggingFaceH4/ultrachat_200k", "default", "train_sft", lambda r: r["prompt"]),
    ("code", "ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", lambda r: r["problem"]),
    ("long-doc", "ccdv/govreport-summarization", "document", "train",
     lambda r: f"Summarize the following report in a few paragraphs.\n\n{r['report'][:60000]}"),
]


def rows(dataset, config, split, n):
    out, offset = [], 0
    while len(out) < n:
        q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split, "offset": offset,
                                    "length": min(100, n - len(out))})
        data = json.load(urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{q}", timeout=120))
        batch = [r["row"] for r in data.get("rows", [])]
        if not batch:
            break
        out += batch
        offset += len(batch)
    return out


def prompts(out: Path, per_source: int):
    with out.open("w") as f:
        for name, ds, cfg, split, pick in SOURCES:
            try:
                rs = rows(ds, cfg, split, per_source)
            except Exception as e:  # noqa: BLE001 - a missing source must not stop the others
                print(f"{name}: {ds} failed: {e}")
                continue
            for r in rs:
                f.write(json.dumps({"source": name, "prompt": pick(r)}) + "\n")
            print(f"{name}: {len(rs)} prompts from {ds}")


def generate_one(p: dict, logs: Path, server: str, max_tokens: int):
    sid = hashlib.sha1(p["prompt"].encode()).hexdigest()[:16]
    path = logs / f"g-{sid}.jsonl"
    if path.exists():
        return
    req = {"model": "local", "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": max_tokens,
           "temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0}
    r = urllib.request.Request(f"{server}/v1/chat/completions", data=json.dumps(req).encode(),
                               headers={"Content-Type": "application/json"})
    msg = json.load(urllib.request.urlopen(r, timeout=3600))["choices"][0]
    rec = {"content": msg["message"].get("content") or "", "tool_calls": [], "finish_reason": msg.get("finish_reason")}
    path.write_text(json.dumps({"request": req, "response": rec, "source": p["source"]}) + "\n")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("prompts")
    a1.add_argument("--out", type=Path, required=True)
    a1.add_argument("--per-source", type=int, default=120)
    a2 = sub.add_parser("generate")
    a2.add_argument("--prompts", type=Path, required=True)
    a2.add_argument("--logs", type=Path, required=True)
    a2.add_argument("--server", default="http://127.0.0.1:8080")
    a2.add_argument("--workers", type=int, default=2)
    a2.add_argument("--max-tokens", type=int, default=8192)
    return ap


def main():
    a = parser().parse_args()
    if a.cmd == "prompts":
        prompts(a.out, a.per_source)
        return
    a.logs.mkdir(parents=True, exist_ok=True)
    ps = [json.loads(l) for l in a.prompts.open()]
    with cf.ThreadPoolExecutor(a.workers) as pool:
        for i, f in enumerate(cf.as_completed([pool.submit(generate_one, p, a.logs, a.server, a.max_tokens) for p in ps])):
            try:
                f.result()
            except Exception as e:  # noqa: BLE001
                print(f"failed: {e}")
            if i % 20 == 0:
                print(f"{i + 1}/{len(ps)}", flush=True)


if __name__ == "__main__":
    main()
