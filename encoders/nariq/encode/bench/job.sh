#!/usr/bin/env bash
# HF Jobs entry: /bench is the private dataset repo (code, calibration, bench scripts), read-only.
set -euo pipefail
stamp() { echo "=== $(date +%s) $*"; }
stamp job start
df -h / /tmp | tail -2
R=/tmp/run; mkdir -p $R
cp -r /bench/code/nariq $R/
cp /bench/bench.sh /bench/bench_bands.py /bench/fingerprint.py $R/
export PYTHONPATH=$R HF_XET_HIGH_PERFORMANCE=1
cd $R
pip install -q --no-cache-dir --break-system-packages "transformers==5.24.1" "flash-linear-attention==0.6.0" "fla-core==0.6.0" \
    "safetensors==0.8.0" einops jinja2 sentencepiece gguf ninja "huggingface_hub>=2.4"
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"
stamp pip done
hf download Qwen/Qwen3.8-27B --local-dir $R/base --quiet
hf download harness-hub/Qwen3.8-27B-pi-adapted --local-dir $R/lora --quiet
du -sh $R/base $R/lora
stamp download done
python -c "from nariq.encode import trellis; trellis._ext(); print('viterbi built')"
stamp build done
python $R/fingerprint.py
stamp fingerprint done
bash $R/bench.sh $R/base $R/lora /bench/calib26.npz $R/out
