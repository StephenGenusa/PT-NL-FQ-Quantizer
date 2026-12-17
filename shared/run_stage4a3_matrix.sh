#!/usr/bin/env bash
# Stage 4A.3: Fortification Matrix (M1 vs M3 vs M2) on Track B NariQ 2.5 bpw (Qwen3.5-2B).
#
#   M1 (0 MB overhead): Curvature & bit-alloc + scale-tuning factual protection (Prompt A only)
#   M3 (0 MB overhead): FWSP-fortified BF16 teacher -> unfortified 2.5 bpw student KL distillation
#   M2 (1 plain MLP):   FWSP pre-quant splice (d_ff=6400, layers.7.mlp plain BF16, 23 layers 2.5 bpw)
#
# All large outputs go to QuantEncodingWork/fortify/stage4a3/. Resumable via done/<step> markers.
set -euo pipefail

MODE=${1:-m1m3} # m1m3 | m2 | all

ROOT=$(cd "$(dirname "$0")/.." && pwd)
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
LLAMA_CPP_DIR=${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}
LLAMA_BIN=${LLAMA_BIN_DIR:-$LLAMA_CPP_DIR/build/bin}
PY=${PYTHON:-$ROOT/.venv/bin/python}
MODELS_DIR=${MODELS_DIR:-$ROOT/models}
BASE=${BASE:-$MODELS_DIR/Qwen3.5-2B}
BASE_GGUF=${BASE_GGUF:-$MODELS_DIR/Qwen3.5-2B-BF16.gguf}
WORK_ROOT=${QUANT_WORK_ROOT:-$ROOT/work}
FWSP_MODEL=$WORK_ROOT/fortify/qwen35_2b_fwsp_u6400
STAGE3_W=$WORK_ROOT/track_b/qwen35_2b/encode
CAL_FORT=$WORK_ROOT/fortify/calib_7dom_plus_popqa_a.npz
CAL_BASE=$WORK_ROOT/shared/calib_7dom_256x2048.npz
BENCH=$WORK_ROOT/evals/popqa_3bucket.json

OUT=$WORK_ROOT/fortify/stage4a3
DONE=$OUT/done
LOGS=$OUT/logs
mkdir -p "$OUT" "$DONE" "$LOGS"

export CCACHE_DISABLE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$ROOT/.triton_cache}
export NARIQ_GGML_BASE=$LLAMA_BIN/libggml-base.so
export NARIQ_TEST_LIBRARY=$LLAMA_BIN/libggml-base.so

TOKFILES="chat_template.jinja config.json generation_config.json merges.txt preprocessor_config.json tokenizer_config.json tokenizer.json video_preprocessor_config.json vocab.json"
copy_tok() { local src=$1 dst=$2; for f in $TOKFILES; do [ -f "$dst/$f" ] || [ ! -f "$src/$f" ] || cp "$src/$f" "$dst/"; done; }
log() { echo "$(date -Is) $*" | tee -a "$OUT/progress.log"; }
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

fixed_json() {
    "$PY" - "$1" "$2" "$3" <<'PY'
import json, sys
from pathlib import Path
from nariq.encode.alloc import load_records
recs = load_records(Path(sys.argv[1]) / "codes")
asg = json.loads(Path(sys.argv[2]).read_text())
Path(sys.argv[3]).write_text(json.dumps({m: k for m, k in asg.items() if len(recs[m]) == 1}, indent=1, sort_keys=True))
PY
}

eval_gguf_full() {
    local tag=$1 gguf=$2 port=$3
    log "scoring $tag ($gguf)"
    "$LLAMA_BIN/llama-perplexity" -m "$gguf" -f "$ROOT/README.md" -c 512 -ngl 99 > "$LOGS/${tag}-ppl.log" 2>&1
    grep -E "Final estimate" "$LOGS/${tag}-ppl.log" | tail -n 1 | tee -a "$OUT/progress.log"
    "$PY" "$ROOT/shared/build_popqa_bench.py" \
        --bench-json "$BENCH" --score-gguf "$gguf" --tag "$tag" --port "$port" \
        --server-bin "$LLAMA_BIN/llama-server" | tee -a "$OUT/progress.log"
}

cd "$ROOT"

# ==============================================================================
# M1: Curvature / Bit-Alloc + Scale-Tuning Factual Protection (0 MB overhead)
# ==============================================================================
if [[ "$MODE" == "m1m3" || "$MODE" == "all" ]]; then
    M1=$OUT/m1
    mkdir -p "$M1/work" "$M1/run"
    if [ ! -d "$M1/work/codes" ]; then
        log "copying Stage 3.2 codes into M1 work dir..."
        cp -a "$STAGE3_W/codes" "$M1/work/codes"
        ln -sf "$STAGE3_W/lm_head_bands.json" "$M1/work/lm_head_bands.json"
        ln -sf "$STAGE3_W/yaqa" "$M1/work/yaqa"
    fi

    step m1-01-restore "$PY" -m nariq.encode.reencode restore --work "$M1/work"
    step m1-02-teacher "$PY" -m nariq.encode.sequential --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --widths
    step m1-03-init "$PY" -m nariq.encode.alloc init --codes "$M1/work/codes" --width 3 --head-width 3 --embed 2 --out "$M1/run/asg0.json"
    step m1-04-fixed fixed_json "$M1/work" "$M1/run/asg0.json" "$M1/run/fixed.json"
    step m1-05-scores0 "$PY" -m nariq.encode.gradpass --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --assignment "$M1/run/asg0.json" --fact-group popqa_fortify_cal --fact-share 0.15 --out "$M1/run/scores0.jsonl"
    step m1-06-alloc1 "$PY" -m nariq.encode.alloc --codes "$M1/work/codes" --pass "$M1/run/scores0.jsonl" "$M1/run/asg0.json" --bpw 2.5 --model "$BASE" --fixed "$M1/run/fixed.json" --out "$M1/run/asg1.json"
    step m1-07-scores1 "$PY" -m nariq.encode.gradpass --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --assignment "$M1/run/asg1.json" --fact-group popqa_fortify_cal --fact-share 0.15 --out "$M1/run/scores1.jsonl"
    step m1-08-alloc2 "$PY" -m nariq.encode.alloc --codes "$M1/work/codes" --pass "$M1/run/scores0.jsonl" "$M1/run/asg0.json" --pass "$M1/run/scores1.jsonl" "$M1/run/asg1.json" --bpw 2.5 --model "$BASE" --fixed "$M1/run/fixed.json" --out "$M1/run/asg.json"
    step m1-09-twosided "$PY" -m nariq.encode.reencode apply --model "$BASE" --work "$M1/work" --assignment "$M1/run/asg.json" --out "$M1/run/twosided.jsonl"
    step m1-10-tune "$PY" -m nariq.encode.tune tune --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --assignment "$M1/run/asg.json" --fact-group popqa_fortify_cal --fact-share 0.15 --tuned "$M1/run/tuned.safetensors"
    step m1-11-eval-dev "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --assignment "$M1/run/asg.json" --tuned "$M1/run/tuned.safetensors"
    step m1-12-eval-res "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL_FORT" --work "$M1/work" --assignment "$M1/run/asg.json" --tuned "$M1/run/tuned.safetensors" --split reserve

    m1_export() {
        rm -rf "$M1/run/export"
        "$PY" -m nariq.encode.export_final --model "$BASE" --work "$M1/work" --assignment "$M1/run/asg.json" --tuned "$M1/run/tuned.safetensors" --out "$M1/run/export"
        copy_tok "$BASE" "$M1/run/export"
    }
    step m1-13-export m1_export
    F_M1=$OUT/nariq-2b-2.5-m1.gguf
    step m1-14-convert "$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$M1/run/export" --outtype bf16 --no-mtp --outfile "$F_M1"
    step m1-15-compat-cpu "$PY" -m nariq.encode.check_compat "$F_M1" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 0
    step m1-15-compat-cuda "$PY" -m nariq.encode.check_compat "$F_M1" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 99
    step m1-16-kl "$PY" -m nariq.encode.check_kl "$F_M1" --base-gguf "$BASE_GGUF" --model "$BASE" --work "$M1/work" --assignment "$M1/run/asg.json" --tuned "$M1/run/tuned.safetensors" --bin "$LLAMA_BIN"
    step m1-17-eval eval_gguf_full nariq_2b_2.5_m1 "$F_M1" 8094

    # ==============================================================================
    # M3: FWSP-Fortified BF16 Teacher -> Unfortified 2.5 bpw Student (0 MB overhead)
    # ==============================================================================
    M3=$OUT/m3
    mkdir -p "$M3/work" "$M3/run"
    ln -sfn "$M1/work/codes" "$M3/work/codes"
    ln -sfn "$M1/work/lm_head_bands.json" "$M3/work/lm_head_bands.json"
    cp -f "$M1/run/asg.json" "$M3/run/asg.json"

    step m3-01-teacher "$PY" -m nariq.encode.sequential --model "$FWSP_MODEL" --calib "$CAL_FORT" --work "$M3/work" --widths
    step m3-02-tune "$PY" -m nariq.encode.tune tune --model "$BASE" --calib "$CAL_FORT" --work "$M3/work" --assignment "$M3/run/asg.json" --fact-group popqa_fortify_cal --fact-share 0.15 --tuned "$M3/run/tuned.safetensors"
    step m3-03-eval-dev "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL_FORT" --work "$M3/work" --assignment "$M3/run/asg.json" --tuned "$M3/run/tuned.safetensors"
    step m3-04-eval-res "$PY" -m nariq.encode.tune eval --model "$BASE" --calib "$CAL_FORT" --work "$M3/work" --assignment "$M3/run/asg.json" --tuned "$M3/run/tuned.safetensors" --split reserve

    m3_export() {
        rm -rf "$M3/run/export"
        "$PY" -m nariq.encode.export_final --model "$BASE" --work "$M3/work" --assignment "$M3/run/asg.json" --tuned "$M3/run/tuned.safetensors" --out "$M3/run/export"
        copy_tok "$BASE" "$M3/run/export"
    }
    step m3-05-export m3_export
    F_M3=$OUT/nariq-2b-2.5-m3.gguf
    step m3-06-convert "$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$M3/run/export" --outtype bf16 --no-mtp --outfile "$F_M3"
    step m3-07-compat-cpu "$PY" -m nariq.encode.check_compat "$F_M3" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 0
    step m3-07-compat-cuda "$PY" -m nariq.encode.check_compat "$F_M3" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 99
    step m3-08-kl "$PY" -m nariq.encode.check_kl "$F_M3" --base-gguf "$BASE_GGUF" --model "$BASE" --work "$M3/work" --assignment "$M3/run/asg.json" --tuned "$M3/run/tuned.safetensors" --bin "$LLAMA_BIN"
    step m3-09-eval eval_gguf_full nariq_2b_2.5_m3 "$F_M3" 8095
fi

# ==============================================================================
# M2: FWSP Pre-Quant Splice (d_ff=6400) + 1 Protected Plain BF16 MLP Layer (L8)
# ==============================================================================
if [[ "$MODE" == "m2" || "$MODE" == "all" ]]; then
    M2=$OUT/m2
    mkdir -p "$M2/work" "$M2/run"
    PROT_MODS=(
        model.language_model.layers.7.mlp.gate_proj
        model.language_model.layers.7.mlp.up_proj
        model.language_model.layers.7.mlp.down_proj
    )

    # Pre-populate non-MLP codes (attention/GDN/embed/lm_head) from Stage 3.2 so sequential only encodes 23 MLPs
    m2_seed_codes() {
        for wdir in w2 w3 w4 w5 w6; do
            [ -d "$STAGE3_W/codes/$wdir" ] || continue
            mkdir -p "$M2/work/codes/$wdir"
            for f in "$STAGE3_W/codes/$wdir"/*; do
                bn=$(basename "$f")
                [ "$bn" = "orig" ] && continue
                [[ "$bn" == *".mlp."* ]] && continue
                if [ -f "$STAGE3_W/codes/$wdir/orig/$bn" ]; then
                    cp -a "$STAGE3_W/codes/$wdir/orig/$bn" "$M2/work/codes/$wdir/$bn"
                else
                    cp -a "$f" "$M2/work/codes/$wdir/$bn"
                fi
            done
        done
        cp -f "$STAGE3_W/lm_head_bands.json" "$M2/work/lm_head_bands.json"
    }
    step m2-01-seed m2_seed_codes
    step m2-02-sequential "$PY" -m nariq.encode.sequential --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --skip-modules "${PROT_MODS[@]}"
    step m2-03-init "$PY" -m nariq.encode.alloc init --codes "$M2/work/codes" --width 3 --head-width 3 --embed 2 --keep-plain "${PROT_MODS[@]}" --out "$M2/run/asg0.json"
    step m2-04-fixed fixed_json "$M2/work" "$M2/run/asg0.json" "$M2/run/fixed.json"
    step m2-05-scores0 "$PY" -m nariq.encode.gradpass --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --assignment "$M2/run/asg0.json" --out "$M2/run/scores0.jsonl"
    # Coded layers at ~2.50 bpw + 1 plain BF16 MLP layer (+0.26 bpw on 2B -> 2.76 bpw total)
    step m2-06-alloc1 "$PY" -m nariq.encode.alloc --codes "$M2/work/codes" --pass "$M2/run/scores0.jsonl" "$M2/run/asg0.json" --bpw 2.76 --model "$FWSP_MODEL" --fixed "$M2/run/fixed.json" --out "$M2/run/asg1.json"
    step m2-07-scores1 "$PY" -m nariq.encode.gradpass --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --assignment "$M2/run/asg1.json" --out "$M2/run/scores1.jsonl"
    step m2-08-alloc2 "$PY" -m nariq.encode.alloc --codes "$M2/work/codes" --pass "$M2/run/scores0.jsonl" "$M2/run/asg0.json" --pass "$M2/run/scores1.jsonl" "$M2/run/asg1.json" --bpw 2.76 --model "$FWSP_MODEL" --fixed "$M2/run/fixed.json" --out "$M2/run/asg.json"
    step m2-09-tune "$PY" -m nariq.encode.tune tune --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --assignment "$M2/run/asg.json" --tuned "$M2/run/tuned.safetensors"
    step m2-10-eval-dev "$PY" -m nariq.encode.tune eval --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --assignment "$M2/run/asg.json" --tuned "$M2/run/tuned.safetensors"
    step m2-11-eval-res "$PY" -m nariq.encode.tune eval --model "$FWSP_MODEL" --calib "$CAL_BASE" --work "$M2/work" --assignment "$M2/run/asg.json" --tuned "$M2/run/tuned.safetensors" --split reserve

    m2_export() {
        rm -rf "$M2/run/export"
        "$PY" -m nariq.encode.export_final --model "$FWSP_MODEL" --work "$M2/work" --assignment "$M2/run/asg.json" --tuned "$M2/run/tuned.safetensors" --out "$M2/run/export"
        copy_tok "$FWSP_MODEL" "$M2/run/export"
    }
    step m2-12-export m2_export
    F_M2=$OUT/nariq-2b-2.5-m2.gguf
    step m2-13-convert "$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$M2/run/export" --outtype bf16 --no-mtp --outfile "$F_M2"
    step m2-14-compat-cpu "$PY" -m nariq.encode.check_compat "$F_M2" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 0
    step m2-14-compat-cuda "$PY" -m nariq.encode.check_compat "$F_M2" --library "$LLAMA_BIN/libggml-base.so" --bin "$LLAMA_BIN" --ngl 99
    step m2-15-eval eval_gguf_full nariq_2b_2.5_m2 "$F_M2" 8096
fi

log "STAGE 4A.3 ($MODE) COMPLETE"
