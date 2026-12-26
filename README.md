# PT-NL-FQ-Quantizer

Open-source sub-3-bit LLM quantization, pre-quantization factual fortification, and evaluation toolkit targeting a single unified `llama.cpp` runtime ([StephenGenusa/llama.cpp `unified`](https://github.com/StephenGenusa/llama.cpp)).

## What This Repository Is

Three notable sub-3-bit quantization ecosystems target `llama.cpp`-class local inference:

- **PT -- PrismML Ternary (`PTQ1_0` / `PQ2_0`, ~1.76 bpw):** PrismML released fast ternary inference decoders and quantized Bonsai models, but did not release its encoder.
- **NL -- Nari Labs NariQ (`native_trellis`, 2.0-3.0 bpw):** Nari Labs released a technical report (arXiv `2611.26157`), trellis decoders (`TRL1`-`TRL6`), and quantized models, but did not release its encoder.
- **FQ -- Morrowmake FITQ 2.0 (`fq0p5`-`fq6`, 0.5-6.0+ bpw):** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (`v2.0.1`) released an open trellis encoder, sharded `safetensors` v2 format specification, conformance vectors, fused Fisher sensitivity + `H_out`, `+0 B` `gamma_H` / healing, and SPDX-audited v5 7-domain calibration corpora.

**PT-NL-FQ-Quantizer** brings all three together in one workspace:
1. **Clean-room encoders for PrismML (`encoders/prismml/`) and NariQ (`encoders/nariq/`)** reconstructed strictly from public papers, format specs, and MIT-licensed `llama.cpp` decoders -- plus **FITQ (`submodules/fitq/`)** as a git submodule.
2. **Pre-quantization factual fortification (`shared/` + `submodules/platos-key-for-humans/`)** to identify a model's fragile / below-SNR ("dark memory") facts before quantization and preserve them under aggressive 1.76-2.5 bit compression.
3. **A single target runtime & verification harness (`eval/` + `shared/`)**: every produced GGUF runs in [StephenGenusa/llama.cpp (`unified`)](https://github.com/StephenGenusa/llama.cpp) and is gated on CPU/CUDA format parity, `llama.cpp <-> encoder` KL parity, perplexity, throughput, and a 3-bucket factual retention benchmark (`target_weak`, unseen `paraphrase_holdout`, and disjoint `untouched_control`).

> **Disclaimer:** This is an independent open-source project implementing format-compatible quantization encoders from publicly available papers, format specifications, and permissively licensed decoders. It is not affiliated with, sponsored by, or endorsed by PrismML, Nari Labs, Morrowmake, or Google. No model weights or third-party datasets are redistributed in this repository.

---

## Quantization Tracks & Current Status

| Track | Format / GGUF Types | Target bpw | Encoder Contents | Status |
|---|---|---:|---|---|
| **PT** (`encoders/prismml/`) | PrismML Ternary (`PTQ1_0`, `PQ2_0`) | ~1.76 | Rotated group-128 GPTQ/LDLQ PTQ (`ptq_gptq.py`, `+0 B` `gamma_H` `--energy-preserve h`) + LSQ/STE QAT with live BF16 teacher KL (`qat.py`) + static weight auditor (`audit_weights.py`) | End-to-end verified on `Qwen3.5-2B` (PTQ floor `26.02` PPL with `gamma_H` vs `30.93` plain + 3M-tok QAT pilot; `keep86_floor` & fortification transfer in progress) |
| **NL** (`encoders/nariq/`) | NariQ (`native_trellis`, `TRL1`-`TRL6`) | 2.0 / 2.5 / 3.0 | CUDA Viterbi trellis encoder (`csrc/viterbi.cu`), YAQA two-sided rounding, `+0 B` `gamma_H` row scales (`--energy-preserve h`), masked-KL & `K_l` shrink-KL bit allocation (`alloc.py --shrink-kl`), banded `lm_head`/embeddings, 70:30 scale/norm tuning, CPU/CUDA `check_compat` & `check_kl` | End-to-end verified on `Qwen3.5-2B` at `3.0` and `2.5 bpw`, including `0 MB`-overhead factual fortification (`M1`/`M3`) and `gamma_H` (`-0.69%` untuned dev KL) |
| **FQ** (`submodules/fitq/`) | FITQ 2.0 (`fq0p5`-`fq6`, sharded `safetensors`) | 0.5-6.0+ | Upstream `Morrowmake/fitq` (`v2.0.1`) submodule (CUDA/ROCm/Metal encoder, `check_spec_20.py`, v5 7-domain SPDX-audited corpora, fused Fisher + `H_out`, `gamma_H` scales, `+0 B` `fitq heal`) | Integrated as submodule at `v2.0.1`; `check_spec_20.py` 19/19 + Container v2 PASS; note unified `llama.cpp` `convert_fitq_to_gguf.py` currently targets FITQ v1 (`.fitq`, upstream branch `v1`) |

Current end-to-end coverage targets dense `Qwen3.5` models first; scaling to `Qwen3.5-4B`/`9B`/`27B` and additional dense families (`Llama-3`, `Qwen3`, etc.) is tracked in [ROADMAP.md](ROADMAP.md).

---

## Five-Layer Shared Pipeline & Measured Results

All tracks share a 5-layer workflow (`shared/`):
1. **Weight Audit (`encoders/prismml/audit_weights.py`)**: Detects dead channels, low-stable-rank projections, and row/column outliers before encoding.
2. **Below-SNR Fortification (`shared/build_popqa_bench.py`, `shared/fortify_popqa.py`)**: Mines model-specific fragile and dark-memory facts on PopQA, builds zero-hook FWSP or Cayley-Stiefel teacher fortification via [platos-key-for-humans](https://github.com/StephenGenusa/platos-key-for-humans), and distills into the quantized student.
3. **Leak-Disjoint Calibration (`shared/calib_7domain.py`)**: Builds `.pt` (Track A) and `.npz` (Track B) calibration/eval tensors from FITQ 2.0's strictly commercial-permissive v5 7-domain corpora (`agentic`, `chat`, `code`, `multilingual`, `raw_anchor`, `stem`, `structured`) with single-document padding and assistant-only KL masks.
4. **Second-Order Quantization (`encoders/{prismml,nariq}/`, `submodules/fitq/`)**: FP64 reverse Cholesky / `block_ldl`, live-only dead-channel Hessian prep, trellis / ternary rounding, `+0 B` activation-weighted `gamma_H` output-energy row scales (`--energy-preserve h`), `K_l` shrink-KL bit allocation (`alloc.py --shrink-kl`), and scale/norm tuning.
5. **Unified Gate (`shared/score_gguf.py`, `eval/klclean/klscore`, `nariq.encode.check_{compat,kl}`)**: Verifies CPU/CUDA compatibility, `llama.cpp <-> encoder` KL parity, perplexity, and 3-bucket factual retention.

### Headline `Qwen3.5-2B` Results (1x RTX 4090, 300-Fact 3-Bucket PopQA)

| Model / Arm | bpw | Size | `target_weak` (100) | `paraphrase_holdout` (100 unseen) | `untouched_control` (100 disjoint) | `check_kl` |
|---|---:|---:|---|---|---|---:|
| `Qwen3.5-2B` BF16 (source) | 16.00 | 3,707 MiB | 60.0% (ref) | 23.0% (ref) | 41.0% (ref) | 0.000 |
| NariQ `3.0 bpw` (unfortified) | 3.00 | 861 MiB | 33.0% (50.0% ret) | 19.0% (60.9% ret) | 36.0% (87.8% ret) | 0.046 |
| NariQ `2.5 bpw` (unfortified) | 2.50 | 718 MiB | 29.0% (45.0% ret) | 13.0% (52.2% ret) | 30.0% (70.7% ret) | 0.091 |
| **NariQ `2.5 bpw` + M1 (factual calib/alloc/tune)** | **2.50** | **729 MB** | **46.0%** (73.3% ret) | **18.0%** (52.2% ret) | **40.0%** (92.7% ret) | 0.097 |
| **NariQ `2.5 bpw` + M3 (FWSP-teacher KL, 0 MB overhead)** | **2.50** | **729 MB** | **52.0%** (78.3% ret) | **25.0%** (60.9% ret) | **42.0%** (92.7% ret) | 0.097 |

Full cross-track benchmark tables (including `PTQ1_0` throughput/PPL/KL and ongoing Stage 4-5 milestones) live in [ROADMAP.md](ROADMAP.md).

---

## Repository Layout

```text
PT-NL-FQ-Quantizer/
├── encoders/
│   ├── prismml/          # PT: rotated group-128 PTQ (ptq_gptq.py), QAT (qat.py), audit, packing scripts
│   └── nariq/            # NL: native_trellis encoder (encode/, csrc/viterbi.cu, tests/, calibgen/, cloud/)
├── submodules/
│   ├── fitq/             # FQ: Morrowmake/fitq submodule (encoder, spec, 7-domain corpora)
│   └── platos-key-for-humans/  # Factual fortification & activation-patching toolkit submodule
├── shared/               # 5-layer shared pipeline (paths, 7-domain calib, PopQA bench, fortify, score_gguf)
├── eval/
│   ├── klclean/          # klscore.cpp exact per-token KL scorer + build_klscore.sh
│   └── objective/        # GSM8K / IFEval generation & scoring helpers
├── licenses/             # Preserved upstream MIT, Apache-2.0, CC-BY-4.0 licenses & NOTICE files
├── pyproject.toml        # Single-venv package layout (maps nariq, prismml, shared)
├── .env.example          # Template for local path overrides (.env is gitignored)
├── ROADMAP.md            # Detailed milestones, FITQ harvest matrix, and benchmark tables
├── LICENSE               # Apache License 2.0
└── NOTICE                # Consolidated third-party attributions & trademark disclaimer
```

---

## Requirements & Setup

### Prerequisites
- Linux with an NVIDIA CUDA GPU (tested on RTX 4090 / CUDA 13.2, Python 3.12, `uv`, `g++`, `ninja`)
- Unified `llama.cpp` built with CUDA and shared libraries (`-DBUILD_SHARED_LIBS=ON` so `libggml-base.so` is available for trellis format validation):
  ```bash
  git clone -b unified https://github.com/StephenGenusa/llama.cpp ~/Projects/llama.cpp
  cmake -S ~/Projects/llama.cpp -B ~/Projects/llama.cpp/build \
      -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_CUDA=ON -DLLAMA_BUILD_TESTS=ON
  cmake --build ~/Projects/llama.cpp/build -j
  ```

### Install Into One `.venv`

```bash
git clone --recurse-submodules https://github.com/StephenGenusa/PT-NL-FQ-Quantizer
cd PT-NL-FQ-Quantizer
cp .env.example .env  # set LLAMA_CPP_DIR, QUANT_WORK_ROOT, MODELS_DIR (.env is gitignored)

uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
    -e . \
    -e submodules/fitq \
    -e submodules/platos-key-for-humans \
    -e "${LLAMA_CPP_DIR:-$HOME/Projects/llama.cpp}/gguf-py"

bash eval/klclean/build_klscore.sh
```

`shared/paths.py` and the shell drivers automatically load `.env` (if present). All packages (`nariq`, `prismml`, `shared`, `fitq`, `platos_key`, `gguf`) resolve cleanly from `.venv` without `PYTHONPATH` hacks.

### Environment Variables (`.env` or Shell)

| Variable | Default | Purpose |
|---|---|---|
| `LLAMA_CPP_DIR` | `$HOME/Projects/llama.cpp` | Unified `llama.cpp` checkout (`convert_hf_to_gguf.py`, `gguf-py`, headers) |
| `LLAMA_BIN_DIR` | `$LLAMA_CPP_DIR/build/bin` | Compiled `llama-*` binaries and `libggml-base.so` |
| `QUANT_WORK_ROOT` | `./work` | Scratch/output root for checkpoints, Hessians, GGUFs, and eval dumps |
| `MODELS_DIR` | `./models` | Local BF16 Hugging Face checkpoints and reference GGUFs |
| `HF_HUB_CACHE` | `$HOME/.cache/huggingface/hub` | Local Hugging Face cache for models and datasets |

---

## Quick-Start Examples

### 1. Build Leak-Disjoint 7-Domain Calibration Data (Shared)
```bash
.venv/bin/python shared/calib_7domain.py \
    --model "$MODELS_DIR/Qwen3.5-2B" \
    --split calib --n-seqs 256 --seq-len 2048 \
    --out-pt "$QUANT_WORK_ROOT/shared/calib_7dom_256x2048.pt" \
    --out-npz "$QUANT_WORK_ROOT/shared/calib_7dom_256x2048.npz"
```

### 2. Encode with Track A -- PrismML Ternary (`PTQ1_0`)
```bash
# PTQ floor (rotated group-128 GPTQ + FITQ 2.0.1 +0 B gamma_H energy-preserving scales)
.venv/bin/python encoders/prismml/ptq_gptq.py \
    --src "$MODELS_DIR/Qwen3.5-2B" \
    --seqs-pt "$QUANT_WORK_ROOT/shared/calib_7dom_256x2048.pt" \
    --propagate --embed-gptq --energy-preserve h --device cuda \
    --out "$QUANT_WORK_ROOT/track_a/ptq_ckpt"

# Pack checkpoint -> PTQ1_0 GGUF via unified llama.cpp
bash encoders/prismml/pack.sh \
    "$QUANT_WORK_ROOT/track_a/ptq_ckpt" \
    "$QUANT_WORK_ROOT/track_a/qwen35_2b_ptq1_0.gguf"

# Optional QAT refinement with live BF16 teacher KL
.venv/bin/python encoders/prismml/qat.py \
    --init "$QUANT_WORK_ROOT/track_a/ptq_ckpt" --init-rotated \
    --init-continuous-from "$MODELS_DIR/Qwen3.5-2B" \
    --live-teacher "$MODELS_DIR/Qwen3.5-2B" \
    --quant-mode keep86_floor --scale-mode lsq --schedule flat --tokens 6e6 \
    --out "$QUANT_WORK_ROOT/track_a/qat_run"
```

### 3. Encode with Track B -- NariQ (`native_trellis`, 3.0 & 2.5 bpw)
```bash
bash encoders/nariq/encode/run_2b_local.sh "$QUANT_WORK_ROOT/track_b/qwen35_2b"
```
This runs sequential encoding, `lm_head` banding, YAQA two-sided rounding, masked-KL bit allocation, 70:30 scale/norm tuning, GGUF export via `$LLAMA_CPP_DIR/convert_hf_to_gguf.py`, CPU+CUDA `check_compat`, `check_kl`, and factual scoring. Pass `--energy-preserve h` to `sequential.py` / `reencode.py` for FITQ 2.0.1 `+0 B` `gamma_H` row scales, and `--shrink-kl <json> [--energy-preserving]` to `alloc.py` for orthogonal shrink-KL bit allocation.

*(Optional)* Third-party calibration prompt lists for `encoders/nariq/encode/calibgen/` are not bundled in git; regenerate them locally with:
```bash
.venv/bin/python encoders/nariq/encode/calibgen/gen_general.py prompts --out encoders/nariq/encode/calibgen/general-prompts.jsonl
.venv/bin/python encoders/nariq/encode/calibgen/run_tasks.py fetch --out encoders/nariq/encode/calibgen/scale800-tasks.jsonl
```

### 4. Encode with Track C -- FITQ 2.0
```bash
.venv/bin/fitq plan "$MODELS_DIR/Qwen3.5-2B"
.venv/bin/fitq convert "$MODELS_DIR/Qwen3.5-2B" --out "$QUANT_WORK_ROOT/track_c/qwen35_2b_fitq2"
# Note: unified llama.cpp convert_fitq_to_gguf.py currently reads FITQ v1 (.fitq) checkpoints
# (FITQ v1 is preserved upstream on branch origin/v1; FITQ 2.0 outputs sharded safetensors + fitq_manifest.json).
```

### 5. Pre-Quantization Factual Fortification & 3-Bucket Gate
```bash
# Mine model-specific 3-bucket PopQA benchmark
.venv/bin/python shared/build_popqa_bench.py --model "$MODELS_DIR/Qwen3.5-2B"

# Run Stage 4A.3 fortified NariQ matrix (M1 / M2 / M3)
bash shared/run_stage4a3_matrix.sh m1
bash shared/run_stage4a3_matrix.sh m3
```

---

## Verification & Self-Tests

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/ptq_gptq.py --self-test
CUDA_VISIBLE_DEVICES="" .venv/bin/python encoders/prismml/qat.py --self-test
.venv/bin/pytest shared/tests/test_calib_7domain.py encoders/prismml/test_energy_preserve.py encoders/nariq/encode/tests
.venv/bin/python submodules/fitq/check_spec_20.py
.venv/bin/python submodules/fitq/reader2/fitq_golden.py --check submodules/fitq/vectors_v2/EXPECTED.json
```

---

## Licensing & Attribution

This repository is licensed under the **Apache License, Version 2.0** ([LICENSE](LICENSE)). Required third-party licenses and attribution notices are consolidated in [NOTICE](NOTICE) and preserved in [licenses/](licenses/):

- [Morrowmake/fitq](https://github.com/Morrowmake/fitq) -- Apache-2.0 (code), CC-BY-4.0 (spec/vectors), SPDX-audited corpora
- [nari-labs/nari-llama.cpp](https://github.com/nari-labs/nari-llama.cpp) -- MIT (`decode_reference.py`, `compare_logits.py`, `encoders/nariq/tests/`)
- [turboderp-org/exllamav3](https://github.com/turboderp-org/exllamav3) -- MIT (trellis tile/packing layout referenced by NariQ)
- [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) & [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) -- MIT
- [StephenGenusa/platos-key-for-humans](https://github.com/StephenGenusa/platos-key-for-humans) -- MIT (submodule)
- Google Research IFEval (`eval/objective/ifeval_lib/`) -- Apache-2.0 (Copyright 2023 The Google Research Authors)
