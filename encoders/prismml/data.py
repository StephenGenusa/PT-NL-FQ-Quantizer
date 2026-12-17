# Training conversations from the 9B-written corpus, tokenized as in scratch/candB/train.py:
# chat template applied, thinking markers intact, the 400 rows of klclean/prep.py held out.
import json
import os
import random

from transformers import AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
MODEL = os.path.join(ROOT, "models/Qwen3.5-2B")
from shared.paths import REPO_ROOT as _REPO_ROOT

CORPUS = os.environ.get(
    "PRISMML_CORPUS",
    str(_REPO_ROOT / "data" / "openperfectblend_100k_Qwen3.5-9B_think_train.jsonl"),
)


def load(rows, seed, maxlen, maxscored=0, quiet=False):
    # returns a shuffled list of (n_prompt, token ids). Position i >= n_prompt - 1 predicts a scored token.
    tok = AutoTokenizer.from_pretrained(MODEL)
    held = set(random.Random(20261203).sample(range(86200), 400))
    rng = random.Random(seed)
    pick = set(rng.sample([i for i in range(86200) if i not in held], rows))

    def encode(prompt, reasoning, answer):
        u = [{"role": "user", "content": prompt}]
        head = tok.apply_chat_template(u, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        full = tok.apply_chat_template(u + [{"role": "assistant", "content": answer, "reasoning_content": reasoning}], tokenize=False)
        assert full.startswith(head)
        full = full[:full.rindex("<|im_end|>") + len("<|im_end|>")]
        h = tok(head, add_special_tokens=False)["input_ids"]
        return len(h), h + tok(full[len(head):], add_special_tokens=False)["input_ids"]

    data, too_long, bad, over = [], 0, 0, 0
    with open(CORPUS) as f:
        for i, line in enumerate(f):
            if i not in pick:
                continue
            m = json.loads(line)["messages"]
            if len(m) != 2 or m[0]["role"] != "user" or not (m[1].get("reasoning_content") or "").strip() or not (m[1]["content"] or "").strip():
                bad += 1
                continue
            npr, ids = encode(m[0]["content"], m[1]["reasoning_content"].strip(), m[1]["content"].strip())
            if len(ids) > maxlen:        # dropped whole, so that every training conversation contains its stop
                too_long += 1
                continue
            if maxscored and len(ids) - npr > maxscored:
                over += 1
                continue
            data.append((npr, ids))
    rng.shuffle(data)
    if not quiet:
        print(f"{len(data)} conversations, {sum(len(d[1]) - d[0] for d in data)} scored tokens available, "
              f"{too_long} over {maxlen} tokens dropped, {over} over {maxscored} assistant tokens dropped, "
              f"{bad} not single-turn with reasoning", flush=True)
    return data


def read_convs(path):
    # the token arrays klscore reads: "<id> <n_prompt> <tok> ..."
    out = []
    for line in open(path):
        p = line.split()
        out.append((p[0], int(p[1]), [int(x) for x in p[2:]]))
    return out
