#!/usr/bin/env bash
# Stage timings for the 3.0 bpw estimate: bench.sh MODEL LORA CALIB OUT
#  S1 Hessian pass over all layers (BF16 stats, no encode) + finish
#  SB lm_head band layout + band 0 encode at widths 2-6
#  S2 encode of layers 0-3 (3 linear-attention + 1 full-attention) at widths 2-5
#  S3 one YAQA iteration (H_out given H_in) over the whole calibration split (run before S2)
set -euo pipefail
M=$1; L=$2; C=$3; OUT=$4
PY=${PY:-python}
mkdir -p "$OUT"
stamp() { echo "=== $(date +%s) $*"; }
stamp start
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
free -g | head -2; nproc; df -h "$OUT" | tail -1
stamp S1 begin
$PY -m nariq.encode.sequential --model "$M" --lora "$L" --calib "$C" --work "$OUT/w1" --widths
stamp S1 end
stamp SB begin
$PY "$(dirname "$0")/bench_bands.py" "$M" "$L" "$OUT/w1"
stamp SB end
stamp S3 begin
YAQA_PROFILE=1 $PY -m nariq.encode.yaqa --model "$M" --lora "$L" --calib "$C" --work "$OUT/w1" --min-iters 1 --max-iters 1
stamp S3 end
stamp S2 begin
$PY -m nariq.encode.sequential --model "$M" --lora "$L" --calib "$C" --work "$OUT/w2" --layers 4 --widths 2 3 4 5
stamp S2 end
du -sh "$OUT"/w1/* "$OUT"/w2/* 2>/dev/null
stamp done
