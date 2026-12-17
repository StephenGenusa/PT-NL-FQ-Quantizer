# Run a model served by llama-server on fixed samples of GSM8K and IFEval.
# Sampling settings: thinking on, temperature 1.0, top-p 0.95, top-k 20, 16,384-token cap.
#
#   .venv/bin/python eval/objective/run_eval.py --tag base --port 8089 [--n 300]
import argparse, json, os, random, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "evaldata")
GSM_SUFFIX = ("\n\nSolve this step by step. Finish with a line of the form \"ANSWER: <number>\" "
              "giving only the final numeric answer.")


def items(n, seed=20261202):
    rng = random.Random(seed)
    t = pq.read_table(os.path.join(DATA, "gsm8k", "test.parquet")).to_pylist()
    g = [dict(id=f"gsm8k-{i}", task="gsm8k", prompt=r["question"] + GSM_SUFFIX,
              gold=r["answer"].split("####")[-1].strip().replace(",", "")) for i, r in enumerate(t)]
    f = [json.loads(l) for l in open(os.path.join(DATA, "ifeval", "ifeval_input_data.jsonl"))]
    f = [dict(id=f"ifeval-{r['key']}", task="ifeval", prompt=r["prompt"], key=r["key"],
              instruction_id_list=r["instruction_id_list"], kwargs=r["kwargs"]) for r in f]
    return rng.sample(g, min(n, len(g))) + rng.sample(f, min(n, len(f)))


def call(port, prompt, max_tokens):
    body = dict(messages=[dict(role="user", content=prompt)], temperature=1.0, top_p=0.95, top_k=20, min_p=0.0,
                max_tokens=max_tokens, stream=False, cache_prompt=False)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=7200))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=16384)
    a = ap.parse_args()
    out = os.path.join(HERE, f"gen-{a.tag}.jsonl")
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [it for it in items(a.n) if it["id"] not in done]
    lock, t0, k = threading.Lock(), time.time(), [0]
    f = open(out, "a")

    def work(it):
        for attempt in range(3):
            try:
                r = call(a.port, it["prompt"], a.max_tokens)
                break
            except Exception as e:
                r = dict(error=str(e)[:200])
                time.sleep(5)
        m = (r.get("choices") or [{}])[0]
        msg = m.get("message") or {}
        rec = dict(it, content=msg.get("content"), reasoning=msg.get("reasoning_content"), finish=m.get("finish_reason"),
                   usage=r.get("usage"), timings=r.get("timings"), error=r.get("error"))
        with lock:
            f.write(json.dumps(rec) + "\n"); f.flush(); k[0] += 1
            if k[0] % 50 == 0:
                print(f"{a.tag}: {k[0]}/{len(todo)} in {time.time() - t0:.0f}s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(work, todo))
    print(f"{a.tag}: done {len(todo)} new, {len(done)} cached, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
