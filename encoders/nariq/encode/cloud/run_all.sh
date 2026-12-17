#!/usr/bin/env bash
# End-to-end NariQ run on a VM prepared by setup.sh: BF16 generator -> calibration set -> encode -> GGUF + gates.
# Every step leaves WORK/run/done/<step> on success and is skipped on a rerun, so after a failure or reboot just run
# it again (the long steps also resume inside: run_tasks, gen_general, sequential, gradpass, yaqa).
#   run_all.sh WORK            run (detach with: nohup run_all.sh WORK > WORK/run/driver.log 2>&1 &)
#   run_all.sh WORK status     finished steps and the progress log
#   DRY=1 run_all.sh WORK      print the steps without running them
# Settings (env): BPWS ("3.0"; also 2.5 / 2.0), SLOTS (default: 4 on >=92 GB GPUs, 2 on 80 GB GPUs), CTX (131072 per slot),
#   MAX_LEN (default: 131072 on >=92 GB GPUs, 98304 on 80 GB GPUs; 0: no truncation),
#   MAX_TOKENS (default: 0, all calibration sessions for gradpass/tune),
#   CONTINUE_AFTER_YAQA1 (0: stop after the first YAQA iteration so cos_halves can be checked; 1: go on).
set -euo pipefail
WORK=$(realpath -m "$1")
. "$WORK/env.sh"
vram_mb=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 || echo 96000)
if [ -z "${SLOTS:-}" ]; then
    # 50 GiB BF16 weights + 4 * 131072 F16 KV cache (32 GiB) + state (~85 GiB) needs > 80 GB VRAM
    if [ "${vram_mb:-0}" -ge 92000 ] 2>/dev/null; then SLOTS=4; else SLOTS=2; fi
fi
if [ -z "${MAX_LEN:-}" ]; then
    # Student pass with streamed codes fits ~131K on 96 GB and ~98K on 80 GB (student.py pass_bytes)
    if [ "${vram_mb:-0}" -ge 92000 ] 2>/dev/null; then MAX_LEN=131072; else MAX_LEN=98304; fi
fi
BPWS=${BPWS:-3.0}; CTX=${CTX:-131072}; MAX_TOKENS=${MAX_TOKENS:-0}; CONTINUE_AFTER_YAQA1=${CONTINUE_AFTER_YAQA1:-0}
CALIB_ARGS=(--max-len "$MAX_LEN")
PASS_ARGS=(--max-tokens "$MAX_TOKENS")
RUN=$WORK/run; DONE=$RUN/done; LOGS=$RUN/logs; mkdir -p "$DONE" "$LOGS"
W=$WORK/encode                                 # sequential / bands / yaqa work dir, shared by every budget
CAL=$WORK/calib/calib.npz
MERGED=$WORK/models/merged-bf16; MERGED_GGUF=$WORK/models/merged-bf16.gguf
CG=$WORK/calibgen
TOKFILES="chat_template.jinja config.json generation_config.json merges.txt preprocessor_config.json
tokenizer_config.json tokenizer.json video_preprocessor_config.json vocab.json"
cd "$REPO"

if [ "${2:-}" = status ]; then
    ls -tr "$DONE"; echo; tail -n 20 "$RUN/progress.log" 2>/dev/null
    [ -f "$W/yaqa/state.json" ] && $PY -c "import json,sys; print('yaqa', json.load(open(sys.argv[1]))['cosines'])" "$W/yaqa/state.json"
    exit 0
fi

log() { [ "${DRY:-0}" = 1 ] && { echo "[log] $*"; return 0; }; echo "$(date -Is) $*" | tee -a "$RUN/progress.log"; }
run_cmd() { if [ "${DRY:-0}" = 1 ]; then echo "[$STEP] $*"; return 0; fi; "$@"; }
step() {  # step NAME CMD...: run once, output to LOGS/NAME.log
    local name=$1; shift
    [ -f "$DONE/$name" ] && return 0
    if [ "${DRY:-0}" = 1 ]; then
        echo "[$name] $*"
        STEP=$name
        [ "$(type -t "$1")" = function ] && "$@"
        return 0
    fi
    log "begin $name"
    local t0=$SECONDS
    if ! "$@" > "$LOGS/$name.log" 2>&1; then
        log "FAILED $name after $((SECONDS - t0)) s (see $LOGS/$name.log)"; tail -n 20 "$LOGS/$name.log"; exit 1
    fi
    touch "$DONE/$name"; log "end $name ($((SECONDS - t0)) s)"
}
copy_tok() { for f in $TOKFILES; do [ -f "$1/$f" ] || [ ! -f "$BASE/$f" ] || cp "$BASE/$f" "$1/"; done; }

# --- generator: the merged model in BF16 (KV cache F16), the adapter's sampling, thinking off ----------------------
merge() {
    [ "${DRY:-0}" = 1 ] || rm -rf "$MERGED"
    run_cmd $PY -m nariq.encode.merge_export "$BASE" "$MERGED" --lora "$LORA" && { [ "${DRY:-0}" = 1 ] || copy_tok "$MERGED"; }
    run_cmd $PY convert_hf_to_gguf.py "$MERGED" --outtype bf16 --no-mtp --outfile "$MERGED_GGUF"
}
SERVER=""
gen_up() {
    [ "${DRY:-0}" = 1 ] && return 0
    build-cuda/bin/llama-server -m "$MERGED_GGUF" --host 172.17.0.1 --port 8080 -ngl 99 -c $((SLOTS * CTX)) -np "$SLOTS" \
        -fa on --jinja --chat-template-kwargs '{"enable_thinking": false}' --alias qwen3.8-pi \
        --temp 0.8 --top-p 1.0 --top-k 0 --min-p 0.0 --no-webui > "$LOGS/generator.log" 2>&1 &
    SERVER=$!
    for _ in $(seq 1 180); do curl -sf http://172.17.0.1:8080/health > /dev/null && return 0
        kill -0 "$SERVER" 2> /dev/null || break; sleep 5; done
    echo "generator did not start (see $LOGS/generator.log)"; return 1
}
gen_down() { [ -n "$SERVER" ] && kill "$SERVER" 2> /dev/null && wait "$SERVER" 2> /dev/null; SERVER=""; return 0; }
trap gen_down EXIT
agent_tasks() {
    gen_up || return 1
    run_cmd $PY -m nariq.encode.calibgen.run_tasks run --tasks "$CG/scale800-tasks.jsonl" --logs "$CG/agent-logs" \
        --upstream http://172.17.0.1:8080 --workers "$SLOTS" --limit 220
    local rc=$?; gen_down; return $rc
}
general() {
    gen_up || return 1
    run_cmd $PY -m nariq.encode.calibgen.gen_general generate --prompts "$CG/general-prompts.jsonl" --logs "$CG/general-logs" \
        --server http://172.17.0.1:8080 --workers "$SLOTS"
    local rc=$?; gen_down; return $rc
}
docker info > /dev/null 2>&1 || [ "${DRY:-0}" = 1 ] || { echo "docker is not usable by $USER (log in again after setup.sh)"; exit 1; }

step 01-merge merge
step 02-agent-tasks agent_tasks
step 03-general general
mkdir -p "$WORK/calib"
step 04-calib $PY -m nariq.encode.calibgen.to_calib "$CAL" --logs "$CG/agent-logs" "$CG/general-logs" --tokenizer "$BASE" "${CALIB_ARGS[@]}"

# --- statistics shared by every budget -------------------------------------------------------------------------------
M=(--model "$BASE" --lora "$LORA")
step 05-sequential $PY -m nariq.encode.sequential "${M[@]}" --calib "$CAL" --work "$W"
step 06-check-generator $PY -m nariq.encode.calibgen.check_generator "${M[@]}" --calib "$CAL" --work "$W" \
    --tokenizer "$BASE" --out "$RUN/check_generator.json"
step 07-bands-head $PY -m nariq.encode.bands head "${M[@]}" --work "$W"
case " $BPWS " in *" 3.0 "*|*" 2.5 "*) step 08-bands-embed $PY -m nariq.encode.bands embed "${M[@]}" --work "$W" ;; esac
case " $BPWS " in *" 2.0 "*) step 08-bands-embed-bands $PY -m nariq.encode.bands embed-bands "${M[@]}" --work "$W" --calib "$CAL" ;; esac
step 09-yaqa-1 $PY -m nariq.encode.yaqa "${M[@]}" --calib "$CAL" --work "$W" --min-iters 1 --max-iters 1
if [ "$CONTINUE_AFTER_YAQA1" != 1 ] && [ ! -f "$DONE/10-yaqa" ] && [ "${DRY:-0}" != 1 ]; then
    log "paused after YAQA iteration 1: check cos_halves, then rerun with CONTINUE_AFTER_YAQA1=1"
    $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['cosines'])" "$W/yaqa/state.json"
    exit 0
fi
step 10-yaqa $PY -m nariq.encode.yaqa "${M[@]}" --calib "$CAL" --work "$W"

# --- one budget: two allocation rounds, two-sided rounding, tuning, export, gates ------------------------------------
fixed_json() {  # modules with a single encoded width stay at it (ssm_alpha / ssm_beta at 5 bits, a one-width embedding)
    [ "${DRY:-0}" = 1 ] && return 0
    $PY - "$W" "$1" "$2" <<'PY'
import json, sys
from pathlib import Path
from nariq.encode.alloc import load_records
recs = load_records(Path(sys.argv[1]) / "codes")
asg = json.loads(Path(sys.argv[2]).read_text())
Path(sys.argv[3]).write_text(json.dumps({m: k for m, k in asg.items() if len(recs[m]) == 1}, indent=1, sort_keys=True))
PY
}
for B in $BPWS; do
    O=$RUN/b$B; mkdir -p "$O"
    case $B in 2.0) EMBED=bands:2 ;; *) EMBED=2 ;; esac
    A=(--codes "$W/codes")
    step "b$B-01-restore" $PY -m nariq.encode.reencode restore --work "$W"
    step "b$B-02-init" $PY -m nariq.encode.alloc init "${A[@]}" --width 3 --head-width 3 --embed "$EMBED" --out "$O/asg0.json"
    step "b$B-03-fixed" fixed_json "$O/asg0.json" "$O/fixed.json"
    step "b$B-04-scores0" $PY -m nariq.encode.gradpass "${M[@]}" --calib "$CAL" --work "$W" \
        --assignment "$O/asg0.json" "${PASS_ARGS[@]}" --out "$O/scores0.jsonl"
    step "b$B-05-alloc1" $PY -m nariq.encode.alloc "${A[@]}" --pass "$O/scores0.jsonl" "$O/asg0.json" \
        --bpw "$B" --model "$BASE" --fixed "$O/fixed.json" --out "$O/asg1.json"
    step "b$B-06-scores1" $PY -m nariq.encode.gradpass "${M[@]}" --calib "$CAL" --work "$W" \
        --assignment "$O/asg1.json" "${PASS_ARGS[@]}" --out "$O/scores1.jsonl"
    step "b$B-07-alloc2" $PY -m nariq.encode.alloc "${A[@]}" --pass "$O/scores0.jsonl" "$O/asg0.json" \
        --pass "$O/scores1.jsonl" "$O/asg1.json" --bpw "$B" --model "$BASE" --fixed "$O/fixed.json" --out "$O/asg.json"
    G=(--work "$W" --assignment "$O/asg.json")
    step "b$B-08-eval-onesided" $PY -m nariq.encode.tune eval "${M[@]}" --calib "$CAL" "${G[@]}"
    step "b$B-09-twosided" $PY -m nariq.encode.reencode apply "${M[@]}" "${G[@]}" --out "$O/twosided.jsonl"
    step "b$B-10-eval-twosided" $PY -m nariq.encode.tune eval "${M[@]}" --calib "$CAL" "${G[@]}"
    step "b$B-11-tune" $PY -m nariq.encode.tune tune "${M[@]}" --calib "$CAL" "${G[@]}" "${PASS_ARGS[@]}" --tuned "$O/tuned.safetensors"
    T=(--tuned "$O/tuned.safetensors")
    step "b$B-12-eval-tuned" $PY -m nariq.encode.tune eval "${M[@]}" --calib "$CAL" "${G[@]}" "${T[@]}"
    step "b$B-13-eval-reserve" $PY -m nariq.encode.tune eval "${M[@]}" --calib "$CAL" "${G[@]}" "${T[@]}" --split reserve
    export_ckpt() {
        [ "${DRY:-0}" = 1 ] || rm -rf "$O/export"
        run_cmd $PY -m nariq.encode.export_final "${M[@]}" "${G[@]}" "${T[@]}" --out "$O/export" && \
            { [ "${DRY:-0}" = 1 ] || copy_tok "$O/export"; }
    }
    step "b$B-14-export" export_ckpt
    F=$O/nariq-$B.gguf
    step "b$B-15-convert" $PY convert_hf_to_gguf.py "$O/export" --outtype bf16 --no-mtp --outfile "$F"
    step "b$B-16-compat" $PY -m nariq.encode.check_compat "$F" --bin build-cpu/bin --bin build-cuda/bin \
        --bin "$RELEASE_BIN" --ngl 0 99
    step "b$B-17-kl-cuda" $PY -m nariq.encode.check_kl "$F" --base-gguf "$MERGED_GGUF" "${M[@]}" "${G[@]}" "${T[@]}" \
        --bin build-cuda/bin
    step "b$B-18-kl-release" $PY -m nariq.encode.check_kl "$F" --base-gguf "$MERGED_GGUF" "${M[@]}" "${G[@]}" "${T[@]}" \
        --bin "$RELEASE_BIN"
    log "budget $B done: $F"
done
log "all done"
