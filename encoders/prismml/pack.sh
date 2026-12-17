#!/bin/bash
# Pack a rotated checkpoint directory (with hadamard_packing.json) -> FP32 GGUF -> PTQ1_0 GGUF.
#   encoders/prismml/pack.sh <checkpoint dir> <out.gguf>
# Float tensors stay FP32. The temporary FP32 GGUF is removed afterwards.
set -e
cd "$(dirname "$0")/../.."
dir=$1; out=$2; tmp=${out%.gguf}-F32.gguf
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}
LLAMA_BIN=${LLAMA_BIN_DIR:-$LLAMA_CPP_DIR/build/bin}
PY=${PYTHON:-$ROOT/.venv/bin/python}
"$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$dir" --outtype f32 --no-mtp --outfile "$tmp" > "${out%.gguf}.convert.log" 2>&1
"$LLAMA_BIN/llama-quantize" --token-embedding-type ptq1_0 --tensor-type ssm_alpha=f32 --tensor-type ssm_beta=f32 \
    "$tmp" "$out" PTQ1_0 > "${out%.gguf}.quantize.log" 2>&1
rm -f "$tmp"
ls -l "$out"
