# Unified GGUF evaluator: scores any llama.cpp GGUF (PTQ1_0 / Q2_0 / native_trellis) on:
#   1. Exact KL(BF16 || Q) and PPL on convs12.txt via klscore (for PrismML/stock GGUFs)
#   2. Factual retention & dark-memory survival via llama-server + fact_audit.py
#
# Writes compact JSON summary to --out (recommended: QuantEncodingWork/evals/<tag>.json).
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
import urllib.request
from pathlib import Path
import sys

from shared import fact_audit as FA
from shared.paths import KLSCORE_BIN, LLAMA_BIN_DIR, MODELS_DIR, QUANT_WORK_ROOT, REPO_ROOT as ROOT

DEFAULT_BF16_GGUF = MODELS_DIR / "Qwen3.5-2B-BF16.gguf"
import os
DEFAULT_CONVS = Path(os.environ.get("PRISMML_CONVS", str(ROOT / "research" / "prismml" / "convs12.txt")))
DEFAULT_KLSCORE = KLSCORE_BIN
DEFAULT_SERVER = LLAMA_BIN_DIR / "llama-server"
DEFAULT_BASE_FACTS = QUANT_WORK_ROOT / "evals" / "facts_qwen35_2b_bf16.json"


def run_klscore(gguf: Path, bf16_gguf: Path, convs: Path, klscore_bin: Path, tsv_out: Path) -> dict:
    tsv_out.parent.mkdir(parents=True, exist_ok=True)
    with tsv_out.open("w", encoding="utf-8") as fh:
        res = subprocess.run(
            [str(klscore_bin), str(bf16_gguf), str(gguf), str(convs)],
            stdout=fh, stderr=subprocess.PIPE, text=True, check=False,
        )
    if res.returncode != 0:
        raise RuntimeError(f"klscore failed (rc={res.returncode}): {res.stderr[-500:]}")
    n = 0
    sum_lpa = 0.0
    sum_lpb = 0.0
    sum_kl = 0.0
    agree = 0
    for line in tsv_out.read_text(encoding="utf-8").splitlines():
        parts = line.split("\t")
        if len(parts) < 8:
            continue
        lpa = float(parts[3])
        lpb = float(parts[4])
        kl = float(parts[5])
        if not (math.isfinite(lpa) and math.isfinite(lpb) and math.isfinite(kl)):
            continue
        sum_lpa += lpa
        sum_lpb += lpb
        sum_kl += kl
        if parts[6] == parts[7]:
            agree += 1
        n += 1
    if n == 0:
        raise RuntimeError(f"klscore produced 0 valid rows in {tsv_out}")
    return {
        "tokens": n,
        "bf16_ppl": round(math.exp(-sum_lpa / n), 4),
        "quant_ppl": round(math.exp(-sum_lpb / n), 4),
        "mean_kl": round(sum_kl / n, 5),
        "top1_agree": round(agree / n, 4),
    }


def run_fact_server(gguf: Path, server_bin: Path, base_facts_json: Path, port: int = 8091) -> dict:
    cmd = [
        str(server_bin), "-m", str(gguf), "-ngl", "99", "-c", "4096",
        "--port", str(port), "--no-webui",
    ]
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
        facts = FA.load_facts(None)
        quant_out = FA.score_facts_llama_server(url, facts)
        base_out = [FA.FactOutcome(**d) for d in json.loads(base_facts_json.read_text(encoding="utf-8"))]
        return FA.diff_outcomes(base_out, quant_out)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf", help="path to quantized GGUF")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", default=str(QUANT_WORK_ROOT / "evals"))
    ap.add_argument("--server-bin", default=str(DEFAULT_SERVER))
    ap.add_argument("--klscore-bin", default=str(DEFAULT_KLSCORE))
    ap.add_argument("--skip-klscore", action="store_true")
    ap.add_argument("--skip-facts", action="store_true")
    ap.add_argument("--port", type=int, default=8091)
    a = ap.parse_args()

    gguf = Path(a.gguf)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"tag": a.tag, "gguf": str(gguf), "size_mb": round(gguf.stat().st_size / (1024 * 1024), 2)}

    if not a.skip_klscore:
        report["convs12"] = run_klscore(gguf, DEFAULT_BF16_GGUF, DEFAULT_CONVS, Path(a.klscore_bin), out_dir / f"{a.tag}.kl.tsv")
    if not a.skip_facts and DEFAULT_BASE_FACTS.exists():
        report["facts"] = run_fact_server(gguf, Path(a.server_bin), DEFAULT_BASE_FACTS, port=a.port)

    out_json = out_dir / f"{a.tag}.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    c12 = report.get("convs12", {})
    fc = report.get("facts", {})
    print(
        f"[{a.tag}] size={report['size_mb']} MB | "
        f"convs12 PPL={c12.get('quant_ppl')} (bf16={c12.get('bf16_ppl')}) KL={c12.get('mean_kl')} agree={c12.get('top1_agree')} | "
        f"facts acc={fc.get('quant_accuracy')} ret={fc.get('retention_rate')} lost={fc.get('a_only_lost_count')} weak_ret={fc.get('weak_retention_rate')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
