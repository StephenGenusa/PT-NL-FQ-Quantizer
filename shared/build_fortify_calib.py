# Build augmented NariQ calibration .npz combining 7-domain calibration with target_weak Prompt A facts.
# Strictly excludes paraphrase_holdout (Prompt B) and untouched_control; leaves dev/reserve splits identical.
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from nariq.encode.calib import AGENT, Calib
from shared.paths import MODELS_DIR, QUANT_WORK_ROOT, REPO_ROOT as ROOT


def find_cal_group(base_name: str = "popqa_fortify_cal") -> str:
    """Find a deterministic group string whose Calib.split() hash lands in 'calibration'."""
    for i in range(1000):
        g = base_name if i == 0 else f"{base_name}_{i}"
        h = int.from_bytes(hashlib.sha256(("nariq" + g).encode()).digest()[:8], "little") / 2**64
        if h < 0.8:
            return g
    raise RuntimeError("Could not find calibration group hash")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-calib", default=str(QUANT_WORK_ROOT / "shared" / "calib_7dom_256x2048.npz"))
    ap.add_argument("--bench", default=str(QUANT_WORK_ROOT / "evals" / "popqa_3bucket.json"))
    ap.add_argument("--model", default=str(MODELS_DIR / "Qwen3.5-2B"))
    ap.add_argument("--out", default=str(QUANT_WORK_ROOT / "fortify" / "calib_7dom_plus_popqa_a.npz"))
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = Calib.load(args.base_calib)
    sp_before = base.split()
    bench = json.loads(Path(args.bench).read_text(encoding="utf-8"))

    cal_group = find_cal_group("popqa_fortify_cal")
    fact_seqs: list[tuple[np.ndarray, np.ndarray]] = []
    for r in bench["target_weak"]:
        p_ids = tok.encode(r["prompt"], add_special_tokens=True)
        a_ids = tok.encode(" " + r["answer"] + ".", add_special_tokens=False)
        if not a_ids:
            continue
        ids = np.asarray(p_ids + a_ids, dtype=np.int32)
        mask = np.zeros(len(ids), dtype=np.uint8)
        mask[len(p_ids) :] = 1
        fact_seqs.append((ids, mask))

    fact_cal = Calib.build(fact_seqs, groups=[cal_group] * len(fact_seqs), sources=[AGENT] * len(fact_seqs))
    merged = Calib.concat([base, fact_cal])
    sp_after = merged.split()

    assert sp_after["development"] == sp_before["development"], "Development split changed!"
    assert sp_after["reserve"] == sp_before["reserve"], "Reserve split changed!"
    assert len(sp_after["calibration"]) == len(sp_before["calibration"]) + len(fact_seqs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.save(out_path)
    print(f"Saved {out_path}")
    print(f"  fact_group={cal_group!r}, fact_seqs={len(fact_seqs)}, fact_targets={sum(fact_cal.targets(i) for i in range(len(fact_cal)))}")
    print(f"  splits: cal={len(sp_after['calibration'])}, dev={len(sp_after['development'])}, reserve={len(sp_after['reserve'])} (dev/res identical to base)")


if __name__ == "__main__":
    main()
