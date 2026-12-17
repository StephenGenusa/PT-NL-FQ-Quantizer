"""Compatibility gate: a produced GGUF must load and run in the NariQ fork exactly as released files do.

Checks, in order (any failure exits non-zero):
  1. format: trellis.version 1, coded types TRL1..TRL6 only, every descriptor accepted by the fork's
     ggml_trellis_desc_supported, side tensors of the right type and shape, gathers that are permutations, band layout.
     This reuses the fork's own validator (nariq/decode_reference.py: Decoder.inputs and tensor_plan).
  2. runtime: for each --bin directory, llama-perplexity loads the file and produces a finite perplexity
     (--ngl 0 runs the CPU trellis ops; --ngl 99 the CUDA ones).
"""
from __future__ import annotations

import argparse
import math
import re
import os
import subprocess
from pathlib import Path

import gguf
from nariq import decode_reference as ref

from shared.paths import LLAMA_BIN_DIR, LLAMA_CPP_DIR


def check_format(path: Path, library: Path) -> int:
    reader = gguf.GGUFReader(path)
    ver = reader.fields.get("trellis.version")
    if ver is None or int(ver.contents()) != 1:
        raise SystemExit(f"{path}: trellis.version must be 1")
    dec = ref.Decoder(reader, library)
    coded = [t for t in reader.tensors if t.tensor_type in ref.TRL]
    if not coded:
        raise SystemExit(f"{path}: no coded tensors")
    for t in coded:
        dec.inputs(t)  # raises on any descriptor, side tensor or gather problem
    ref.tensor_plan(dec)  # band layout and gathers
    return len(coded)


def check_runtime(path: Path, bin_dir: Path, text: Path, ngl: int) -> float:
    exe = bin_dir / "llama-perplexity"
    r = subprocess.run([str(exe), "-m", str(path), "-f", str(text), "-c", "512", "--chunks", "4", "-ngl", str(ngl)],
                       capture_output=True, text=True, timeout=3600)
    m = re.search(r"Final estimate: PPL = ([0-9.]+|nan|inf)", r.stdout + r.stderr)
    if r.returncode or not m or not math.isfinite(float(m.group(1))):
        tail = (r.stdout + r.stderr)[-2000:]
        raise SystemExit(f"{exe} failed on {path} (ngl {ngl}):\n{tail}")
    return float(m.group(1))


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--library", type=Path, default=LLAMA_BIN_DIR / "libggml-base.so")
    ap.add_argument("--bin", type=Path, action="append", default=[], help="fork binary directory (repeatable)")
    ap.add_argument("--text", type=Path, default=LLAMA_CPP_DIR / "README.md")
    ap.add_argument("--ngl", type=int, nargs="+", default=[0, 99])
    return ap


def main():
    a = parser().parse_args()
    n = check_format(a.gguf, a.library)
    print(f"format ok: {n} coded tensors")
    for b in a.bin:
        for ngl in a.ngl:
            print(f"runtime ok: {b} ngl {ngl}: ppl {check_runtime(a.gguf, b, a.text, ngl):.3f}", flush=True)


if __name__ == "__main__":
    main()
