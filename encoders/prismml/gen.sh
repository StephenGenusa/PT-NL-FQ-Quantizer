#!/bin/sh
# Generation gate on one GGUF: <n> GSM8K and <n> IFEval items. From the repo root.
#   encoders/prismml/gen.sh <model.gguf> <tag> [n=300]
set -u
M=$1; TAG=$2; N=${3:-300}
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
LLAMA_BIN=${LLAMA_BIN_DIR:-${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}/build/bin}
PY=${PYTHON:-$ROOT/.venv/bin/python}
"$LLAMA_BIN/llama-server" -m "$M" -ngl 99 -np 16 -c 327680 --port 8089 --reasoning on --reasoning-format deepseek \
    --no-webui > "$ROOT/encoders/prismml/server-$TAG.log" 2>&1 &
SPID=$!
i=0; until curl -sf http://127.0.0.1:8089/health > /dev/null; do sleep 1; i=$((i+1)); [ $i -gt 120 ] && { echo "server failed"; kill $SPID; exit 1; }; done
"$PY" "$ROOT/eval/objective/run_eval.py" --tag "$TAG" --n "$N"
kill $SPID; wait $SPID 2>/dev/null
"$PY" "$ROOT/eval/objective/score.py" "$TAG" > "$ROOT/encoders/prismml/score-$TAG.txt" 2>&1
echo DONE $TAG
