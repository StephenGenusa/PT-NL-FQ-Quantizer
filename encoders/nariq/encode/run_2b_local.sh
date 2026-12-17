#!/usr/bin/env bash
# End-to-end local NariQ build on Qwen3.5-2B (1x RTX 4090, 24 GB VRAM) for 3.0 and 2.5 bpw.
# All large work files and GGUFs go to QuantEncodingWork/track_b/qwen35_2b (project dir stays clean).
# Resumable via done/<step> markers.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}
LLAMA_BIN=${LLAMA_BIN_DIR:-$LLAMA_CPP_DIR/build/bin}
PY=${PYTHON:-$ROOT/.venv/bin/python}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}
BASE=${BASE:-$MODELS_DIR/Qwen3.5-2B}
BASE_GGUF=${BASE_GGUF:-$MODELS_DIR/Qwen3.5-2B-BF16.gguf}
WORK_ROOT=${QUANT_WORK_ROOT:-$ROOT/work}
WORK=${1:-$WORK_ROOT/track_b/qwen35_2b}
CAL=${CAL:-$WORK_ROOT/shared/calib_7dom_256x2048.npz}
BPWS=${BPWS:-"3.0 2.5"}

export CCACHE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/.triton_cache}
export NARIQ_GGML_BASE=$LLAMA_BIN/libggml-base.so
export NARIQ_TEST_LIBRARY=$LLAMA_BIN/libggml-base.so

W=$WORK/encode
RUN=$WORK/run
DONE=$RUN/done
LOGS=$RUN/logs
mkdir -p "$W" "$DONE" "$LOGS"

TOKFILES="chat_template.jinja config.json generation_config.json merges.txt preprocessor_config.json tokenizer_config.json tokenizer.json video_preprocessor_config.json vocab.json"
copy_tok() { for f in $TOKFILES; do [ -f "$1/$f" ] || [ ! -f "$BASE/$f" ] || cp "$BASE/$f" "$1/"; done; }
log() { echo "$(date -Is) $*" | tee -a "$RUN/progress.log"; }
step() {
    local name=$1; shift
    [ -f "$DONE/$name" ] && { log "skip $name (done)"; return 0; }
    log "begin $name"
    local t0=$SECONDS
    if ! "$@" > "$LOGS/$name.log" 2>&1; then
        log "FAILED $name after $((SECONDS - t0))s (tail of $LOGS/$name.log):"
        tail -n 30 "$LOGS/$name.log"
        exit 1
    fi
    touch "$DONE/$name"
    log "end $name ($((SECONDS - t0))s)"
}

cd "$ROOT"

# --- Shared statistics (all budgets) ---
step 01-sequential "$PY" -m nariq.encode.sequential --model "$BASE" --calib "$CAL" --work "$W"
step 02-bands-head "$PY" -m nariq.encode.bands head --model "$BASE" --work "$W"
step 03-bands-embed "$PY" -m nariq.encode.bands embed --model "$BASE" --work "$W"
step 04-yaqa "$PY" -m nariq.encode.yaqa --model "$BASE" --calib "$CAL" --work "$W" --min-iters 2 --max-iters 4 --segment 6

fixed_json() {
    "$PY" - "$W" "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
from nariq.encode.alloc import load_records
recs = load_records(Path(sys.argv[1]) / "codes")
asg = json.loads(Path(sys.argv[2]).read_text())
Path(sys.argv[3]).write_text(json.dumps({m: k for m, k in asg.items() if len(recs[m]) == 1}, indent=1, sort_keys=True))
PY
}

# --- Per-budget allocation, two-sided rounding, 70:30 tuning, export & gates ---
for B in $BPWS; do
    O=$RUN/b$B
    mkdir -p "$O"
    A=(--codes "$W/codes")
    G=(--work "$W" --assignment "$O/asg.json")
    T=(--tuned "$O/tuned.safetensors")

    step "b$B-01-restore" "$PY" -m nariq.encode.reencode restore --work "$W"
    step "b$B-02-init" "$PY" -m nariq.encode.alloc init "${A[@]}" --width 3 --head-width 3 --embed 2 --out "$O/asg0.json"
    step "b$B-03-fixed" fixed_json "$O/asg0.json" "$O/fixed.json"
    step "b$B-04-scores0" "$PY" -m nariq.encode.gradpass --model "$BASE" --calib "$CAL" --work "$W" --assignment "$O/asg0.json" --out "$O/scores0.jsonl"
    step "b$B-05-alloc1" "$PY" -m nariq.encode.alloc "${A[@]}" --pass "$O/scores0.jsonl" "$O/asg0.json" --bpw "$B" --model "$BASE" --fixed "$O/fixed.json" --out "$O/asg1.json"
    step "b$B-06-scores1" "$PY" -m nariq.encode.gradpass --model "$BASE" --calib "$CAL" --work "$W" --assignment "$O/asg1.json" --out "$O/scores1.jsonl"
    step "b$B-07-alloc2" "$PY" -m nariq.encode.alloc "${A[@]}" --pass "$O/scores0.jsonl" "$O/asg0.json" --pass "$O/scores1.jsonl" "$O/asg1.json" --bpw "$B" --model "$BASE" --fixed "$O/fixed.json" --out "$O/asg.json"
    step "b$B-08-eval-onesided" "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL" "${G[@]}"
    step "b$B-09-twosided" "$PY" -m nariq.encode.reencode apply --model "$BASE" "${G[@]}" --out "$O/twosided.jsonl"
    step "b$B-10-eval-twosided" "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL" "${G[@]}"
    step "b$B-11-tune" "$PY" -m nariq.encode.tune tune --model "$BASE" --calib "$CAL" "${G[@]}" --tuned "$O/tuned.safetensors"
    step "b$B-12-eval-tuned" "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL" "${G[@]}" "${T[@]}"
    step "b$B-13-eval-reserve" "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL" "${G[@]}" "${T[@]}" --split reserve

    export_ckpt() {
        rm -rf "$O/export"
        "$PY" -m nariq.encode.export_final --model "$BASE" "${G[@]}" "${T[@]}" --out "$O/export"
        copy_tok "$O/export"
    }
    step "b$B-14-export" export_ckpt

    F=$WORK/nariq-2b-$B.gguf
    step "b$B-15-convert" "$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$O/export" --outtype bf16 --no-mtp --outfile "$F"
    step "b$B-16-compat-cpu" "$PY" -m nariq.encode.check_compat "$F" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 0
    step "b$B-16-compat-cuda" "$PY" -m nariq.encode.check_compat "$F" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 99
    step "b$B-17-kl-cuda" "$PY" -m nariq.encode.check_kl "$F" --base-gguf "$BASE_GGUF" --model "$BASE" "${G[@]}" "${T[@]}" --bin "$LLAMA_BIN"
    step "b$B-18-facts" "$PY" "$ROOT/shared/score_gguf.py" "$F" --tag "nariq_2b_$B" --skip-klscore --server-bin "$LLAMA_BIN/llama-server"
    log "budget $B COMPLETE: $F"
done
log "ALL BUDGETS COMPLETE"
