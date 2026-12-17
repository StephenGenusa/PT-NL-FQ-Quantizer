# Score gen-<tag>.jsonl files from run_eval.py and classify failures.
#   .venv/bin/python eval/objective/score.py base quant_tag
import collections, json, os, random, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ifeval_lib"))
import utils as ife  # noqa: E402
from langdetect import DetectorFactory  # noqa: E402

DetectorFactory.seed = 0   # langdetect samples n-grams at random; unseeded, IFEval scores drift by an item or two

NUM = re.compile(r"-?\$?\d[\d,]*\.?\d*")


def to_num(s):
    try:
        return float(s.replace(",", "").replace("$", "").rstrip("."))
    except ValueError:
        return None


def gsm(r):
    # returns (category, correct)
    c = (r.get("content") or "").strip()
    if r.get("error"):
        return "request error", False
    if r["finish"] == "length":
        return ("ran out of budget while thinking" if not c else "ran out of budget in the answer"), False
    if not c:
        return "stopped with an empty answer", False
    m = re.findall(r"ANSWER:\s*\**\s*(" + NUM.pattern + ")", c)
    marked = bool(m)
    if not m:
        m = NUM.findall(c)
    v = to_num(m[-1]) if m else None
    if v is None:
        return "no number in the answer", False
    if abs(v - float(r["gold"])) < 1e-6:
        return ("correct" if marked else "correct, format not followed"), True
    return ("wrong number" if marked else "wrong number, format not followed"), False


def ifeval(r):
    c = (r.get("content") or "").strip()
    if r.get("error"):
        return "request error", False, False, []
    if r["finish"] == "length":
        cat = "ran out of budget while thinking" if not c else "ran out of budget in the answer"
    elif not c:
        cat = "stopped with an empty answer"
    else:
        cat = None
    inp = ife.InputExample(key=r["key"], instruction_id_list=r["instruction_id_list"], prompt=r["prompt"], kwargs=r["kwargs"])
    # the library drops kwargs whose value is falsy (0 included) and then draws that parameter at random
    random.seed(r["key"])
    strict = ife.test_instruction_following_strict(inp, c)
    random.seed(r["key"])
    loose = ife.test_instruction_following_loose(inp, c)
    if cat is None:
        cat = "correct" if strict.follow_all_instructions else "instruction not followed"
    failed = [i for i, ok in zip(r["instruction_id_list"], strict.follow_instruction_list) if not ok]
    return cat, bool(strict.follow_all_instructions), bool(loose.follow_all_instructions), failed


def load(tag):
    return {json.loads(l)["id"]: json.loads(l) for l in open(os.path.join(HERE, f"gen-{tag}.jsonl"))}


def main():
    tags = sys.argv[1:]
    res = {}
    for tag in tags:
        rows = load(tag)
        out = {}
        for i, r in rows.items():
            if r["task"] == "gsm8k":
                cat, ok = gsm(r); loose, failed = ok, []
            else:
                cat, ok, loose, failed = ifeval(r)
            u = r.get("usage") or {}
            out[i] = dict(task=r["task"], cat=cat, ok=ok, loose=loose, failed=failed, finish=r["finish"],
                          tokens=u.get("completion_tokens", 0), think_chars=len(r.get("reasoning") or ""),
                          answer_chars=len(r.get("content") or ""))
        res[tag] = out
        for task in ("gsm8k", "ifeval"):
            v = [x for x in out.values() if x["task"] == task]
            n = len(v)
            if not n:
                continue
            toks = sorted(x["tokens"] for x in v)
            print(f"\n== {tag} / {task}: n={n}  strict {sum(x['ok'] for x in v) / n:.1%}"
                  + (f"  loose {sum(x['loose'] for x in v) / n:.1%}" if task == "ifeval" else "")
                  + f"  | completion tokens median {toks[n // 2]}, mean {sum(toks) / n:.0f}, total {sum(toks)}")
            for cat, k in collections.Counter(x["cat"] for x in v).most_common():
                print(f"   {k:4d} {k / n:6.1%}  {cat}")
            fin = [x for x in v if x["finish"] == "stop" and x["answer_chars"]]
            print(f"   of the {len(fin)} that finished with an answer: {sum(x['ok'] for x in fin) / max(len(fin), 1):.1%} correct")
    if len(tags) == 2:
        a, b = (res[t] for t in tags)
        for task in ("gsm8k", "ifeval"):
            ids = [i for i in a if i in b and a[i]["task"] == task]
            if not ids:
                continue
            t = collections.Counter((a[i]["ok"], b[i]["ok"]) for i in ids)
            print(f"\n== paired {task}: n={len(ids)}  both right {t[(True, True)]}, only {tags[0]} {t[(True, False)]}, "
                  f"only {tags[1]} {t[(False, True)]}, neither {t[(False, False)]}")
            x = collections.Counter(a[i]["cat"] for i in ids if b[i]["ok"] and not a[i]["ok"])
            print(f"   where only {tags[1]} is right, {tags[0]} failed by: {dict(x)}")
            x = collections.Counter(b[i]["cat"] for i in ids if a[i]["ok"] and not b[i]["ok"])
            print(f"   where only {tags[0]} is right, {tags[1]} failed by: {dict(x)}")
            fin = [i for i in ids if all(r[i]["finish"] == "stop" and r[i]["answer_chars"] for r in (a, b))]
            print(f"   on the {len(fin)} items where both finished with an answer: {tags[0]} {sum(a[i]['ok'] for i in fin) / max(len(fin), 1):.1%}, "
                  f"{tags[1]} {sum(b[i]['ok'] for i in fin) / max(len(fin), 1):.1%}")
    json.dump(res, open(os.path.join(HERE, "scores.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
