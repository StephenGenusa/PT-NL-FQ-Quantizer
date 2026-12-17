"""Turn proxy logs (one JSONL per agent session) into a calibration set (nariq/encode/calib.py).

Each session becomes one sequence: its last request's messages plus the final reply, rendered with the model's chat
template and the request's tools (thinking off, as served). The mask marks the tokens of every assistant turn, i.e. the
text the model wrote, including its end-of-turn token. Agent sessions on a repository of the evaluation benchmarks
(benchmark_repos.txt) are dropped, as the paper removes every repository shared with DeepSWE (section 3.1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ..calib import AGENT, GENERAL, Calib

BENCHMARK_REPOS = Path(__file__).resolve().parent / "benchmark_repos.txt"


def repo_key(name: str) -> str:
    """owner/name, lower case, of a task repository ("Masterminds__squirrel") or a URL path ("Masterminds/squirrel")."""
    return name.replace("__", "/", 1).lower()


def load_repos(path) -> set[str]:
    """Repositories of a list file: lines "<benchmark> <owner/name>", # comments."""
    out = set()
    for line in Path(path).read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            out.add(repo_key(line.split()[-1]))
    return out


def assistant_message(resp: dict) -> dict:
    m = {"role": "assistant", "content": resp.get("content") or ""}
    if resp.get("tool_calls"):
        m["tool_calls"] = resp["tool_calls"]
    return m


def normalize(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):  # OpenAI content parts
            m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))
        for tc in m.get("tool_calls") or []:
            f = tc.get("function", {})
            if isinstance(f.get("arguments"), str):
                try:
                    f["arguments"] = json.loads(f["arguments"])
                except ValueError:
                    pass
        out.append(m)
    return out


def render(tok, messages, tools, **kw) -> str:
    return tok.apply_chat_template(messages, tools=tools or None, tokenize=False, enable_thinking=False, **kw)


def session_sequence(tok, calls: list[dict], max_len: int) -> tuple[np.ndarray, np.ndarray] | None:
    last = calls[-1]
    messages = normalize(last["request"]["messages"] + [assistant_message(last["response"])])
    tools = last["request"].get("tools")
    text = render(tok, messages, tools)
    spans = []
    for j, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prefix = render(tok, messages[:j], tools, add_generation_prompt=True)
        upto = render(tok, messages[: j + 1], tools)
        # the template may render history differently from the generation prompt; match on the common prefix
        k = 0
        while k < min(len(prefix), len(upto)) and prefix[k] == upto[k]:
            k += 1
        if not text.startswith(upto):
            return None
        spans.append((k, len(upto)))
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    ids = np.asarray(enc["input_ids"], np.int32)
    mask = np.zeros(len(ids), np.uint8)
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if any(s <= a and b <= e for s, e in spans) and b > a:
            mask[t] = 1
    if max_len > 0 and len(ids) > max_len:
        ids, mask = ids[:max_len], mask[:max_len]
    return (ids, mask) if mask.any() else None


def sessions(logs: Path, exclude: set[str] = frozenset()) -> list[tuple[Path, str, int]]:
    """(log file, group, source) of every session in a log directory: agent sessions are grouped by repository
    (done.jsonl maps sessions to task names), except those on a repository in exclude; a general reply is its own
    group."""
    names = {}
    if (logs / "done.jsonl").exists():
        for line in (logs / "done.jsonl").open():
            r = json.loads(line)
            if "session" in r:
                names[r["session"]] = r["name"].split(".")[0]
    out = []
    for p in sorted(list(logs.glob("*.jsonl")) + list((logs / "sessions").glob("*.jsonl"))):
        if p.name == "done.jsonl":
            continue
        if p.stem in names:
            if repo_key(names[p.stem]) in exclude:
                continue
            out.append((p, names[p.stem], AGENT))
        elif p.stem.startswith("g-"):
            out.append((p, "general:" + p.stem[2:], GENERAL))
    return out


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--logs", type=Path, nargs="+", required=True, help="agent and/or general log directories")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--max-len", type=int, default=0,
                    help="truncate sessions to this many tokens (0: no truncation; pass 24576 on a 24 GB GPU)")
    ap.add_argument("--exclude-repos", default=str(BENCHMARK_REPOS), help="repositories whose sessions are dropped")
    return ap


def main():
    a = parser().parse_args()
    exclude = load_repos(a.exclude_repos) if a.exclude_repos else set()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    seqs, groups, sources, skipped, truncated = [], [], [], 0, 0
    for d in a.logs:
        for p, group, source in sessions(d, exclude):
            calls = [json.loads(l) for l in p.open()]
            s = session_sequence(tok, calls, a.max_len) if calls else None
            if s is None:
                skipped += 1
                continue
            truncated += a.max_len > 0 and len(s[0]) == a.max_len
            seqs.append(s)
            groups.append(group)
            sources.append(source)
    c = Calib.build(seqs, groups, sources)
    c.save(a.out)
    n_mask = int(c.mask.sum())
    lens = np.diff(c.offsets)
    print(f"{len(c)} sequences ({int((c.sources == AGENT).sum())} agent, {int((c.sources == GENERAL).sum())} general), "
          f"{c.n_tokens} tokens, {n_mask} model-written ({n_mask / max(c.n_tokens, 1):.1%}); length median "
          f"{int(np.median(lens)) if len(lens) else 0}, max {int(lens.max()) if len(lens) else 0}; {skipped} skipped, "
          f"{truncated} truncated at {a.max_len}")


if __name__ == "__main__":
    main()
