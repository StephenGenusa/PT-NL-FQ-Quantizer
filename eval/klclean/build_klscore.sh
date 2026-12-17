#!/usr/bin/env bash
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}
LLAMA_BIN_DIR=${LLAMA_BIN_DIR:-$LLAMA_CPP_DIR/build/bin}

g++ -O3 -std=c++17 "$HERE/klscore.cpp"     -I"$LLAMA_CPP_DIR/include"     -I"$LLAMA_CPP_DIR/ggml/include"     -L"$LLAMA_BIN_DIR"     -Wl,-rpath,"$LLAMA_BIN_DIR"     -lllama -lggml -lggml-base     -o "$HERE/klscore"

echo "Built $HERE/klscore against $LLAMA_CPP_DIR"
