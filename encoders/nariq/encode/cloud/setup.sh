#!/usr/bin/env bash
# Fresh GPU VM for the end-to-end NariQ run (calibration generation needs Docker, so a full VM, not a container).
# Needs: Ubuntu 22.04 or 24.04, x86_64, sudo, an NVIDIA driver 570 or newer, a GPU with >= 80 GB (96 GB recommended for
#   4 generator slots at 131K context), >= 64 GB RAM (192-256 GB recommended: YAQA writes layer inputs that do not fit
#   in half the host memory to disk, which is slower).
# Usage: setup.sh PACK.tar WORK      (PACK from pack.sh; WORK on a disk with >= 800 GB free, 1 TB recommended)
#   env: REPO (default ~/nari-llama.cpp), HF_TOKEN (if a model download needs it)
# Writes WORK/env.sh (sourced by run_all.sh). Safe to rerun: finished steps are skipped.
set -euo pipefail
PACK=$(realpath "$1"); WORK=$(realpath -m "$2")
REPO=${REPO:-$HOME/nari-llama.cpp}
TAG=b12431-nariv0
RELEASE_URL=https://github.com/nari-labs/nari-llama.cpp/releases/download/$TAG
BIN=$HOME/.cache/nari-llama.cpp/bin/$TAG
say() { echo "=== $(date -Is) $*"; }

say checks
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader
drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
[ "$drv" -ge 570 ] || { echo "setup.sh: NVIDIA driver $drv < 570"; exit 1; }
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)   # e.g. 12.0
mkdir -p "$WORK"
free_gb=$(( $(df --output=avail -B1G "$WORK" | tail -1) ))
[ "$free_gb" -ge 800 ] || { echo "setup.sh: $free_gb GB free on $WORK, need 800"; exit 1; }
root_gb=$(( $(df --output=avail -B1G / | tail -1) ))
[ "$root_gb" -ge 60 ] || { echo "setup.sh: $root_gb GB free on / (Docker task images), need 60"; exit 1; }
free -g | head -2; nproc

say packages
sudo apt-get update -q
sudo apt-get install -y -q build-essential cmake git curl ca-certificates python3-venv tar
command -v docker > /dev/null || sudo apt-get install -y -q docker.io
sudo systemctl enable --now docker
id -nG | grep -qw docker || { sudo usermod -aG docker "$USER"; echo "setup.sh: added $USER to the docker group (log in again before run_all.sh)"; }
if ! command -v /usr/local/cuda-12.8/bin/nvcc > /dev/null; then
    . /etc/os-release
    curl -fsSL -o /tmp/cuda-keyring.deb \
        "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb"
    sudo dpkg -i /tmp/cuda-keyring.deb && sudo apt-get update -q && sudo apt-get install -y -q cuda-toolkit-12-8
fi
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:$PATH
# agent containers reach the generator on the Docker bridge (172.17.0.1:8080) through the logging proxy
if command -v ufw > /dev/null && sudo ufw status | grep -q "Status: active"; then
    sudo ufw allow in on docker0 to 172.17.0.1 port 8080 proto tcp
fi

say repository
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
tar -xf "$PACK" -C "$T"
cat "$T/REVISION"
read -r BRANCH REV < "$T/REVISION"
[ -d "$REPO/.git" ] || git clone -q -b "$BRANCH" "$T/nariq.bundle" "$REPO"
[ "$(git -C "$REPO" rev-parse HEAD)" = "$REV" ] || { echo "setup.sh: $REPO is not at $REV"; exit 1; }
mkdir -p "$REPO/research/downloads" "$WORK/calibgen"
tar -xf "$T/gguf_headers.tar" -C "$REPO/research/downloads"
cp -n "$T/scale800-tasks.jsonl" "$T/general-prompts.jsonl" "$WORK/calibgen/"

say python
PY=$REPO/.venv-nariq/bin/python
if [ ! -x "$PY" ]; then
    python3 -m venv "$WORK/uvboot" && "$WORK/uvboot/bin/pip" install -q "uv>=0.8,<1"
    UV=$WORK/uvboot/bin/uv
    $UV python install 3.13
    $UV venv --python 3.13 "$REPO/.venv-nariq"
    $UV pip install --python "$PY" -r "$REPO/nariq/encode/cloud/requirements.txt" \
        --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    $UV pip install --python "$PY" -e "$REPO/gguf-py"
fi
$PY -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name())"

say fork builds
cd "$REPO"
[ -x build-cpu/bin/llama-perplexity ] || {
    cmake -S . -B build-cpu -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=OFF -DLLAMA_CURL=OFF
    cmake --build build-cpu -j"$(nproc)"; }
[ -x build-cuda/bin/llama-server ] || {
    cmake -S . -B build-cuda -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="${CAP/./}"
    cmake --build build-cuda -j"$(nproc)"; }

say release binaries $TAG
if [ ! -x "$BIN/llama-perplexity" ]; then
    D=$HOME/.cache/nari-llama.cpp/downloads; mkdir -p "$D"
    curl -fsSL --retry 5 -o "$D/SHA256SUMS-$TAG" "$RELEASE_URL/SHA256SUMS"
    for a in "nari-llama.cpp-$TAG-bin-linux-cuda-12.8-x64" "cudart-nari-llama.cpp-$TAG-linux-cuda-12.8-x64"; do
        curl -fL --retry 5 -C - -o "$D/$a.tar.gz" "$RELEASE_URL/$a.tar.gz"
        grep "  $a.tar.gz\$" "$D/SHA256SUMS-$TAG" | (cd "$D" && sha256sum -c -)
    done
    rm -rf "$BIN.part" && mkdir -p "$BIN.part"
    for a in "nari-llama.cpp-$TAG-bin-linux-cuda-12.8-x64" "cudart-nari-llama.cpp-$TAG-linux-cuda-12.8-x64"; do
        tar -xzf "$D/$a.tar.gz" -C "$BIN.part" --strip-components=1
    done
    mv "$BIN.part" "$BIN"
fi
"$BIN/llama-server" --version 2>&1 | tail -1

say env.sh
cat > "$WORK/env.sh" <<EOF
export REPO=$REPO WORK=$WORK PY=$PY RELEASE_BIN=$BIN
export CUDA_HOME=/usr/local/cuda-12.8 PATH=/usr/local/cuda-12.8/bin:\$PATH TORCH_CUDA_ARCH_LIST=$CAP
export HF_HOME=$WORK/hf-home HF_XET_HIGH_PERFORMANCE=1 PYTHONPATH=$REPO
export BASE=$WORK/models/Qwen3.8-27B LORA=$WORK/models/pi-adapter
EOF
. "$WORK/env.sh"

say models
mkdir -p "$WORK/models"
"$REPO/.venv-nariq/bin/hf" download Qwen/Qwen3.8-27B --local-dir "$BASE" --quiet
"$REPO/.venv-nariq/bin/hf" download harness-hub/Qwen3.8-27B-pi-adapted --local-dir "$LORA" --quiet
du -sh "$BASE" "$LORA"

say viterbi kernel, fingerprint, tests
$PY -c "from nariq.encode import trellis; trellis._ext(); print('viterbi built')"
$PY "$REPO/nariq/encode/cloud/fingerprint.py"
$PY -m unittest discover -s nariq/encode/tests -t . 2>&1 | tail -4
say setup finished
