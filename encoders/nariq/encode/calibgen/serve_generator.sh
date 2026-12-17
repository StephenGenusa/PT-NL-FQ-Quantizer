#!/usr/bin/env bash
# Generator for the calibration agent runs: the merged model (Q5_K_M) in one slot with the largest context that fits
# a 24 GB GPU next to the weights (98304; 131072 does not fit), bound to the Docker bridge only: agent containers
# reach it through calibgen/proxy.py. Sampling is the adapter's training sampling (temperature 0.8, top-p 1.0) with
# the server's default top-k 40 and min-p 0.05 turned off: pi sends no sampling parameters.
# Usage: serve_generator.sh MODEL.gguf [CTX]
set -euo pipefail
here=$(cd "$(dirname "$0")/../../.." && pwd)
LLAMA_BIN=${LLAMA_BIN_DIR:-${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}/build/bin}
exec "$LLAMA_BIN/llama-server" -m "$1" --host 172.17.0.1 --port 8080 -ngl 99 -c "${2:-98304}" -np 1 \
    -fa on -ctk q8_0 -ctv q8_0 --jinja --chat-template-kwargs '{"enable_thinking": false}' --alias qwen3.8-pi \
    --temp 0.8 --top-p 1.0 --top-k 0 --min-p 0.0 --no-webui
